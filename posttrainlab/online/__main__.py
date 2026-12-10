"""Entry point for auditable, CPU-opt-in, single-device experiments."""
import argparse
import json
import platform
import random
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .corpus import audit_legacy, digest, write_json


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["audit", "reward", "sft", "dpo", "ppo", "grpo", "evaluate", "compare",
                                       "gpu-check", "resources", "ad-data", "ad-japanese"])
    cli.add_argument("--root", default=".")
    cli.add_argument("--model")
    cli.add_argument("--preferences")
    cli.add_argument("--config", default="configs/online/smollm135.json")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--adapter")
    cli.add_argument("--reward")
    cli.add_argument("--reward-config", help="Report from reward training when the head width differs")
    cli.add_argument("--against")
    cli.add_argument("--candidate")
    cli.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    cli.add_argument("--backend", choices=["torch", "accelerate", "zero2", "zero2-offload", "zero3", "zero3-offload"],
                     default="torch")
    cli.add_argument("--label")
    cli.add_argument("--ad-manifest")
    cli.add_argument("--ad-prepared")
    return cli


def require(args, *names):
    for name in names:
        if not getattr(args, name):
            raise SystemExit(f"{args.stage} requires --{name.replace('_', '-')}")


def environment(torch, device):
    versions = {}
    for key in ("torch", "transformers", "peft", "accelerate", "deepspeed"):
        try:
            versions[key] = version(key)
        except PackageNotFoundError:
            versions[key] = None
    return {"python": platform.python_version(), "platform": platform.platform(), "versions": versions,
            "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "gpu_memory_bytes": torch.cuda.get_device_properties(device).total_memory
            if device.type == "cuda" else None, "cuda_build": torch.version.cuda}


def main():
    args = parser().parse_args()
    if args.stage == "audit":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, audit_legacy(args.root))
        return
    if args.stage == "compare":
        require(args, "against", "candidate")
        from .statistics import compare
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, compare(args.against, args.candidate))
        return
    if args.stage == "ad-data":
        from .ads import prepare
        require(args, "ad_manifest")
        prepare(args.ad_manifest, args.output)
        return

    if args.stage == "ad-japanese":
        from .ads import prepare_japanese
        require(args, "preferences")
        prepare_japanese(args.preferences, args.output)
        return

    import torch
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. CPU requires explicit --device cpu.")
    if args.stage == "gpu-check":
        from .resources import gpu_check
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, {**environment(torch, device), **gpu_check(device)})
        return
    require(args, "model")
    from .corpus import SMOL_REVISION, preference_splits, task_rows
    from .models import tokenizer_for
    from .config import read_config
    cfg = read_config(args.config)
    expected = {"HuggingFaceTB/SmolLM2-135M-Instruct": SMOL_REVISION,
                "HuggingFaceTB/SmolLM2-360M-Instruct": "a10cc1512eabd3dde888204e902eca88bddb4951"}
    if expected.get(cfg["model"]) != cfg["revision"]:
        raise ValueError("This protocol expects a frozen SmolLM2 checkpoint")
    if cfg["model"].endswith("360M-Instruct") and args.stage != "reward":
        raise ValueError("The 360M checkpoint is configured for the reward model ablation")
    model_sha = digest(Path(args.model) / "model.safetensors")
    if cfg["weight_sha256"] != model_sha:
        raise ValueError("Model weights differ from the frozen protocol")
    if args.reward_config:
        reward_report = json.loads(Path(args.reward_config).read_text(encoding="utf-8"))
        if reward_report["model_sha256"] != model_sha:
            raise ValueError("Reward head was fitted on a different base")
        cfg["rm_width"] = reward_report["config"]["rm_width"]
    args.output.mkdir(parents=True, exist_ok=False)
    tok = tokenizer_for(args.model)
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    report = {"stage": args.stage, "config": cfg, "model_sha256": model_sha,
              "tokenizer_sha256": {name: digest(Path(args.model) / name)
                                   for name in ("tokenizer.json", "tokenizer_config.json")},
              "environment": environment(torch, device)}
    for role, path in (("adapter", Path(args.adapter) / "adapter_model.safetensors" if args.adapter else None),
                       ("reward", Path(args.reward) if args.reward else None)):
        if path:
            report[f"{role}_sha256"] = digest(path)
    data = {}
    if args.ad_prepared:
        if args.preferences or args.stage not in {"sft", "dpo", "reward", "evaluate"}:
            raise ValueError("Ad training uses its own data and supervised, DPO or reward objectives")
        from .ads import encode_prepared
        data, report["ad_manifest"] = encode_prepared(args.ad_prepared, tok, cfg["max_preference_tokens"])
    elif args.stage in {"reward", "sft", "dpo", "ppo"} or args.preferences:
        require(args, "preferences")
        data, report["preference_manifest"] = preference_splits(
            args.preferences, tok, cfg["preference_limits"], cfg["max_preference_tokens"])
    tasks = {split: task_rows(split, cfg[f"task_{split}"]) for split in ("train", "test")}
    from .corpus import identity
    report["task_sha256"] = {split: identity(rows) for split, rows in tasks.items()}
    if args.stage == "reward":
        from .reward import train_reward
        result = train_reward(args, cfg, tok, data, device, args.output)
    elif args.stage in {"sft", "dpo", "ppo", "grpo"}:
        from .training import train
        if args.stage != "sft":
            require(args, "adapter")
        if args.stage == "ppo":
            require(args, "reward")
        result = train(args, cfg, tok, data, tasks["train"], device)
    elif args.stage == "resources":
        from .resources import resources
        result = resources(args, cfg, tok, tasks["train"], device)
    else:
        from .evaluation import evaluate
        result = evaluate(args, cfg, tok, data.get("test", []), tasks["test"], device)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        report["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        report["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
    report["elapsed_seconds"] = time.perf_counter() - started
    report.update(result)
    write_json(args.output / "report.json", report)
    print({key: report[key] for key in ("stage", "elapsed_seconds")}, flush=True)


if __name__ == "__main__":
    main()
