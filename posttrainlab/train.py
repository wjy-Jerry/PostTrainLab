"""Run native CUDA SFT, NF4 SFT or DPO and preserve Trainer evidence."""
import json
import math
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

from .data import conversation, preference_rows, read_split
from .masking import assistant_example


def checkpoint_id(model_path):
    from hashlib import file_digest

    with (Path(model_path) / "model.safetensors").open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def train(args):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback, set_seed,
    )
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    config = json.loads(Path(args.config).read_text())
    protocol = json.loads(Path(args.protocol).read_text())
    weight_sha = checkpoint_id(args.model)
    if weight_sha != protocol["weight_sha256"]:
        raise ValueError(f"Model SHA256 differs from the frozen protocol: {weight_sha}")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("A CUDA GPU with native BF16 is required")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    set_seed(config["seed"])
    torch.cuda.reset_peak_memory_stats()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model_options = {"dtype": torch.bfloat16, "device_map": {"": 0}, "local_files_only": True}
    method = config["method"]
    if method == "qlora":
        model_options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    model = AutoModelForCausalLM.from_pretrained(args.model, **model_options)
    model.config.use_cache = False
    rules = {
        "output_dir": str(output), "seed": config["seed"], "data_seed": config["seed"],
        "gradient_checkpointing": True, "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "bf16": True, "lr_scheduler_type": "cosine", "warmup_steps": 5,
        "learning_rate": config["learning_rate"], "max_steps": config["max_steps"],
        "per_device_train_batch_size": config["batch_size"], "per_device_eval_batch_size": 2,
        "gradient_accumulation_steps": config["accumulation"], "save_strategy": "steps",
        "eval_strategy": "steps", "save_steps": config["save_steps"], "eval_steps": config["save_steps"],
        "logging_steps": 5, "load_best_model_at_end": True, "metric_for_best_model": "eval_loss",
        "include_num_input_tokens_seen": True, "optim": "adamw_torch", "report_to": ["tensorboard"],
        "max_length": config["max_length"],
    }

    class StopAfter(TrainerCallback):
        def on_step_end(self, trainer_args, state, control, **kwargs):
            if state.global_step == args.stop_after:
                control.should_save = True
                control.should_training_stop = True
            return control

    training, validation = (read_split(args.data, split) for split in ("train", "validation"))
    token_lengths = {}
    if method == "dpo":
        if not args.adapter:
            raise ValueError("DPO requires --adapter pointing to a trained SFT policy")
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=True)
        model.load_adapter(args.adapter, adapter_name="reference", is_trainable=False)
        rows = [list(preference_rows(partition)) for partition in (training, validation)]
        trainer_args = DPOConfig(**rules, beta=config["beta"], ref_adapter_name="reference",
                                 model_adapter_name="default", logging_first_step=True)
        trainer = DPOTrainer(model=model, args=trainer_args, train_dataset=Dataset.from_list(rows[0]),
                             eval_dataset=Dataset.from_list(rows[1]), processing_class=tokenizer)
        token_lengths["preference_pairs"] = [len(split) for split in rows]
    else:
        if method == "qlora":
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
        elif method != "sft":
            raise ValueError(f"Unsupported training method: {method}")
        model = get_peft_model(model, LoraConfig(
            r=config["rank"], lora_alpha=config["rank"] * 2, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM",
        ))
        rows = [[assistant_example(tokenizer, conversation(row), config["max_length"]) for row in split]
                for split in (training, validation)]
        for name, split in zip(("train", "validation"), rows):
            lengths = [len(row["input_ids"]) for row in split]
            token_lengths[name] = {"min": min(lengths), "max": max(lengths),
                                   "mean": sum(lengths) / len(lengths),
                                   "supervised_tokens": sum(sum(row["completion_mask"]) for row in split)}
        trainer_args = SFTConfig(**rules, dataset_kwargs={"skip_prepare_dataset": True},
                                 completion_only_loss=True, packing=False)
        trainer = SFTTrainer(model=model, args=trainer_args, train_dataset=Dataset.from_list(rows[0]),
                             eval_dataset=Dataset.from_list(rows[1]), processing_class=tokenizer)
    if args.stop_after:
        trainer.add_callback(StopAfter())
    model.print_trainable_parameters()
    train_result = trainer.train(resume_from_checkpoint=args.resume)
    model.set_adapter("default")
    trainer.model.save_pretrained(output / "adapter", selected_adapters=["default"], safe_serialization=True)
    scores = trainer.evaluate()
    if method != "dpo":
        scores["masked_perplexity"] = math.exp(min(100, scores["eval_loss"]))
    trainable, total = model.get_nb_trainable_parameters()
    usage = subprocess.run(
        ["nvidia-smi", "--query-gpu=driver_version,memory.total", "--format=csv,noheader"],
        capture_output=True, text=True, check=False,
    )
    report = {"config": config, "base_revision": protocol["revision"], "weight_sha256": weight_sha,
              "dataset_manifest": json.loads((Path(args.data) / "manifest.json").read_text()),
              "trainable_parameters": trainable, "peft_reported_parameters": total,
              "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
              "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
              "gpu": torch.cuda.get_device_name(), "driver_and_total": usage.stdout.strip(),
              "device_dtype": "bfloat16", "platform": platform.platform(), "cuda": torch.version.cuda,
              "versions": {name: version(name) for name in
                           ("torch", "transformers", "peft", "trl", "accelerate", "datasets", "bitsandbytes")},
              "training": train_result.metrics, "validation": scores, "token_lengths": token_lengths,
              "adapter_bytes": (output / "adapter" / "adapter_model.safetensors").stat().st_size,
              "log_history": trainer.state.log_history, "best_step": trainer.state.best_global_step,
              "completed_steps": trainer.state.global_step, "resumed": bool(args.resume)}
    (output / f"metrics-step-{trainer.state.global_step}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
