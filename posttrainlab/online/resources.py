"""Single-GPU backend comparison on one frozen SFT microbenchmark."""
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path

import torch

from .corpus import append_jsonl, digest
from .models import completion_stats, policy_for
from .objectives import masked_mean
from .training import finish_step, param_vector, supervised_rows, trainable


def gpu_check(device):
    if device.type != "cuda":
        raise ValueError("GPU preflight requires CUDA")
    torch.manual_seed(17)
    probe = {}
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            continue
        layer = torch.nn.Linear(64, 32, device=device)
        opt = torch.optim.SGD(layer.parameters(), lr=0.1)
        before = layer.weight.detach().clone()
        sample = torch.randn(16, 64, device=device)
        with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
            output = layer(sample)
            loss = output.float().square().mean()
        loss.backward()
        opt.step()
        probe[str(dtype)] = {"output_dtype": str(output.dtype), "loss": loss.item(),
                             "weight_delta_l2": (layer.weight.detach() - before).norm().item()}
    smi = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
    query = subprocess.run([smi, "--query-gpu=name,driver_version,memory.total",
                            "--format=csv,noheader"], check=False, capture_output=True, text=True) if os.path.exists(smi) else None
    return {"probes": probe, "visible_devices": torch.cuda.device_count(),
            "driver_query": query.stdout.strip() if query else None,
            "nvcc": shutil.which("nvcc")}


def ds_config(backend, batch, accum):
    stage = int(backend[4])
    zero = {"stage": stage}
    if stage == 3:
        zero.update({"stage3_param_persistence_threshold": 0,
                     "stage3_gather_16bit_weights_on_model_save": True})
    if backend.endswith("offload"):
        zero["offload_optimizer"] = {"device": "cpu", "pin_memory": False}
        if stage == 3:
            zero["offload_param"] = {"device": "cpu", "pin_memory": False}
    return {"train_micro_batch_size_per_gpu": batch, "gradient_accumulation_steps": accum,
            "gradient_clipping": 1.0, "bf16": {"enabled": True}, "zero_optimization": zero,
            "zero_allow_untested_optimizer": True, "zero_force_ds_cpu_optimizer": False,
            "steps_per_print": 100000}


def resources(args, cfg, tok, tasks, device):
    if device.type != "cuda" or int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Resource comparison uses exactly one CUDA process")
    batch, accum = cfg["offline_batch"], cfg.get("resource_accumulation", 2)
    steps = cfg.get("resource_steps", 8)
    rows, _ = supervised_rows(tasks, [], tok)
    if min(batch, accum, steps) < 1 or batch > len(rows):
        raise ValueError("Invalid resource benchmark dimensions")
    model = policy_for(args.model, device, train=True, rank=cfg["rank"],
                       checkpointing=cfg.get("resource_checkpointing", True))
    params = trainable(model)
    before = param_vector(params).clone()
    optimizer = torch.optim.AdamW(params, lr=cfg["sft_lr"])
    backend, engine, accelerator, settings = args.backend, None, None, None
    ds_runtime_sha256 = None
    if backend == "accelerate":
        from accelerate import Accelerator
        accelerator = Accelerator(gradient_accumulation_steps=accum, mixed_precision="bf16")
        model, optimizer = accelerator.prepare(model, optimizer)
    elif backend.startswith("zero"):
        import deepspeed
        import torch.distributed as dist

        settings = ds_config(backend, batch, accum)
        ds_runtime_sha256 = digest(Path(deepspeed.__file__).parent / "git_version_info.py")
        os.environ.setdefault("LOCAL_RANK", "0")
        # A single local rendezvous for DeepSpeed's required process group.
        rendezvous = "file://" + str((args.output / "rendezvous").resolve())
        dist.init_process_group("nccl", init_method=rendezvous, rank=0, world_size=1)
        engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=settings,
                                               dist_init_required=False)
        model = engine

    torch.cuda.synchronize()
    start = time.perf_counter()
    tokens, count, losses = 0, 0, []
    for micro in range(steps * accum):
        selected = [rows[(micro * batch + i) % len(rows)] for i in range(batch)]
        prompts, completions = ([row[k] for row in selected] for k in ("prefix", "chosen_ids"))
        with accelerator.accumulate(model) if accelerator else torch.enable_grad():
            lp, mask, _, _ = completion_stats(model, prompts, completions, tok.pad_token_id, device)
            loss = -masked_mean(lp, mask)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite resource benchmark loss")
            boundary = (micro + 1) % accum == 0
            if engine:
                engine.backward(loss)
                if engine.is_gradient_accumulation_boundary() != boundary:
                    raise RuntimeError("DeepSpeed accumulation boundary mismatch")
                engine.step()
            elif accelerator:
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(params, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            else:
                (loss / accum).backward()
                if boundary:
                    finish_step(optimizer, params)
            tokens += sum(len(p) + len(c) for p, c in zip(prompts, completions, strict=True))
            losses.append(loss.detach())
            if boundary:
                count += 1
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    if engine and settings["zero_optimization"]["stage"] == 3:
        with deepspeed.zero.GatheredParameters(params):
            delta = (param_vector(params) - before).norm().item()
    else:
        delta = (param_vector(params) - before).norm().item()
    if not delta > 0 or count != steps:
        raise RuntimeError("Resource benchmark did not observe all optimizer updates")
    loss_values = torch.stack(losses).float().cpu().tolist()
    append_jsonl(args.output / "metrics.jsonl",
                 [{"micro_step": i, "loss": value} for i, value in enumerate(loss_values, 1)])
    if engine:
        dist.destroy_process_group()
    if platform.system() == "Linux":
        import resource
        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    else:
        peak_rss = None
    return {"backend": backend, "world_size": 1, "timed_seconds": seconds, "unpadded_input_tokens": tokens,
            "tokens_per_second": tokens / seconds, "optimizer_steps": count, "accumulation": accum,
            "checkpointing": cfg.get("resource_checkpointing", True), "parameter_delta_l2": delta,
            "process_peak_rss_kib": peak_rss, "deepspeed_config": settings,
            "deepspeed_runtime_detection_sha256": ds_runtime_sha256}
