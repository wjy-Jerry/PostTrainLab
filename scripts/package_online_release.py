"""Build prerelease assets from checked-in evidence and validate training provenance."""
import argparse
import json
import math
import zipfile
from pathlib import Path

from posttrainlab.online.corpus import digest

PRIMARY = {"rm17": ("reward", "reward.pt"), "sft17": ("sft", "adapter/adapter_model.safetensors"),
           "dpo17": ("dpo", "adapter/adapter_model.safetensors"), "ppo17": ("ppo", "value.pt"),
           "grpo17": ("grpo", "adapter/adapter_model.safetensors")}


def verify(experiments):
    for name, (stage, weights) in PRIMARY.items():
        path = experiments / name
        report = json.loads((path / "report.json").read_text(encoding="utf-8"))
        assert report["stage"] == stage and report["environment"]["device"] == "cuda", name
        assert report["optimizer_steps"] > 0 and report["cuda_peak_allocated_bytes"] > 0, name
        delta = report.get("policy_delta_l2", report.get("reward_head_delta_l2"))
        assert math.isfinite(delta) and delta > 0, name
        assert all((path / file).stat().st_size > 0 for file in (weights, "optimizer.pt", "metrics.jsonl")), name
        for file, checksum in report.get("outputs_sha256", {}).items():
            assert digest(path / file) == checksum, (name, file)
        if stage in {"ppo", "grpo"}:
            assert len((path / "rollouts.jsonl").read_text(encoding="utf-8").splitlines()) > 0, name
            assert report["reference_trainable"] == 0, name
        if stage == "ppo":
            assert report["value_delta_l2"] > 0 and report["reward_trainable"] == 0, name
    expected_ids = None
    for name in ("base", "sft17", "dpo17", "ppo17", "grpo17"):
        rows = (experiments / f"eval-{name}" / "task.jsonl").read_text(encoding="utf-8").splitlines()
        ids = {json.loads(row)["id"] for row in rows}
        assert len(ids) == len(rows) == 36, name
        if expected_ids is None:
            expected_ids = ids
        assert ids == expected_ids, name
    assert (experiments / "legacy-audit.json").is_file()
    assert (experiments / "paired-comparisons.json").is_file()


def archive(paths, root, target):
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in paths:
            entry = zipfile.ZipInfo(path.relative_to(root).as_posix())
            entry.external_attr = 0o100644 << 16
            data = path.read_bytes()
            if path.suffix in {".md", ".txt", ".json", ".jsonl"} or path.name == "LICENSE":
                data = data.replace(b"\r\n", b"\n")
            bundle.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    with zipfile.ZipFile(target) as bundle:
        if bundle.testzip() is not None:
            raise ValueError(f"Corrupt archive {target}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--root", type=Path, default=Path("."))
    args = cli.parse_args()
    root = args.root
    experiments = root / "experiments" / "online"
    verify(experiments)
    args.output.mkdir(parents=True, exist_ok=True)
    data = sorted(path for path in experiments.rglob("*") if path.is_file())
    docs = sorted((root / "docs").glob("online-*.md"))
    licenses = [root / "LICENSE", root / "licenses" / "HH-RLHF-MIT.txt",
                root / "licenses" / "SmolLM2-APACHE-2.0.txt"]
    weights = [p for p in data if p.suffix in {".pt", ".safetensors"} or p.name == "adapter_config.json"]
    evidence = [p for p in data if p not in weights and p.name != "README.md"]
    outputs = [args.output / f"posttrainlab-v0.2.0-rc.1-{label}.zip" for label in ("evidence", "checkpoints")]
    archive(evidence + docs + licenses, root, outputs[0])
    archive(weights + licenses, root, outputs[1])
    (args.output / "SHA256SUMS.txt").write_text(
        "".join(f"{digest(file)}  {file.name}\n" for file in outputs), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
