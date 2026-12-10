# Reproduce v0.2.0-rc.1

The historical Qwen/BF16 LoRA, QLoRA and DPO reproduction instructions are in
[reproduce.md](reproduce.md). The new SmolLM2 experiments use a separate environment.
The primary hardware is a single RTX 4060 Laptop under Ubuntu/WSL2. Run commands
from the repository root.

## Setup and primary experiment

The measured environment used PyTorch 2.1.2+cu121, Transformers 4.49.0,
PEFT 0.15.2 and Accelerate 1.15.0. The suggested Python 3.11 environment can install
the project, while the recorded WSL dependencies ran the modules directly on
Python 3.10.21. Do not install the historical `train` extra into this environment.

```bash
python3.11 -m venv .venv-online
source .venv-online/bin/activate
python -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -e '.[online,test]' accelerate==1.15.0
python scripts/fetch_online.py models/online-inputs
python -m pytest -q
bash scripts/reproduce_online.sh models/online-inputs runtime/online17
```

The run aborts when CUDA is unavailable. It uses BF16 frozen weights on a GPU with
native BF16, FP32 trainable heads and adapter weights, a frozen reference for
online methods and an independently frozen reward model for PPO. Use a fresh output
directory for each stage. Reports record selected pair IDs, hashes, seeds, software,
CUDA allocator peaks, elapsed time and parameter changes. PyTorch checkpoint files
retain optimizer and RNG state for analysis. Automatic mid-run resume is outside
this release. Use `--device cpu` for explicit CPU experiments and label them accordingly.

The canonical configuration fixes training steps and limits. The evaluation uses
36 independently worded math, JSON and tool-action cases plus 96 held-out
helpfulness prompts. Each run keeps raw generation and score traces.

## Ablations and single-GPU resource tests

`configs/online/` contains variations of the primary protocol. For example:

```bash
input=models/online-inputs
runs=runtime/online17
online() { python -m posttrainlab.online "$@"; }
online reward --model "$input/smollm" --preferences "$input/hh" \
  --config configs/online/rm-small.json --output runtime/rm-small
online ppo --model "$input/smollm" --preferences "$input/hh" \
  --adapter "$runs/sft17/adapter" --reward "$runs/rm17/reward.pt" \
  --config configs/online/ppo-highkl.json --output runtime/ppo-highkl
online grpo --model "$input/smollm" --adapter "$runs/sft17/adapter" \
  --config configs/online/grpo-smallgroup.json --output runtime/grpo-smallgroup
online evaluate --model "$input/smollm" --preferences "$input/hh" \
  --adapter runtime/grpo-smallgroup/adapter --reward "$runs/rm17/reward.pt" \
  --output runtime/eval-grpo-smallgroup
online compare --against "$runs/eval-sft17/task.jsonl" \
  --candidate runtime/eval-grpo-smallgroup/task.jsonl --output runtime/compare-grpo-smallgroup.json
```

To reproduce the backbone-size comparison, download the second pinned checkpoint
with `python scripts/fetch_online.py models/online-inputs --smollm360` and run the
reward stage with `--model models/online-inputs/smollm360 --config configs/online/rm-360m.json`.

Run resource benchmarks sequentially and close other GPU jobs to measure throughput.
The default uses eight optimizer updates, two microbatches per update,
activation checkpointing and BF16 frozen weights. The DeepSpeed arms use one rank,
NCCL and explicit ZeRO configuration. Install DeepSpeed separately with compatible
PyTorch, CUDA toolkit and compiler for extension builds. Use
[`ds_report`](https://www.deepspeed.ai/tutorials/advanced-install/) to check optional ops.

```bash
for arm in torch accelerate zero2 zero2-offload zero3 zero3-offload; do
  python -m posttrainlab.online resources --backend "$arm" \
    --model models/online-inputs/smollm --output "runtime/resources-$arm"
done
```

For the matched activation checkpointing ablation, repeat the eager PyTorch
benchmark with `--config configs/online/resources-no-checkpoint.json` and a
fresh output path.

The measured DeepSpeed compatibility path uses 0.17.6. The WSL host had the
NVIDIA driver and PyTorch CUDA runtime. Its optional extension probe required a
toolkit that was unavailable. In a dedicated environment, the following applies the
same documented compatibility guard. It changes the import-time treatment of
optional operations when the CUDA toolkit is missing. It leaves ZeRO, training
and optimizer code intact. The benchmark uses PyTorch AdamW, including for CPU
optimizer offload.

```bash
python -m pip install wheel hjson==3.1.0 py-cpuinfo==9.0.0 "pydantic>=2"
CUDA_VISIBLE_DEVICES="" DS_ACCELERATOR=cpu DS_BUILD_OPS=0   python -m pip install --no-build-isolation deepspeed==0.17.6
python -m scripts.patch_deepspeed_runtime
```

## Advertising copy

Chinese or English copy requires a human-label export with a permission record.
The entry point joins votes by product ID against the frozen AdCreativeForge
catalog, freezes product facts, checks cross-partition product and text leakage,
and scores held-out outputs against automated fact checks. These checks cover
declared literals and numeric claims. A human review is required for semantic
claims they cannot detect.

An export manifest supplies `catalog`, `labels`, `catalog_sha256`,
`labels_sha256`, `language` (`en` or `zh`), `copy_license`
and `training_permission_reference`. The AdCreativeForge catalog JSONL supplies
`product_id`, `split`, optionally `group_id`, and `facts`. Each label row
supplies `id`, `product_id`, `split` (`train` or `test`), `brief`,
`language`, `chosen`, `rejected`, `provenance: "human"`, `votes`,
`judges`, and optional `required_literals` and `forbidden_literals`.

```bash
online ad-data --ad-manifest /path/to/approved-export.json --output runtime/ad-copy
online sft --model "$input/smollm" --ad-prepared runtime/ad-copy --output runtime/ad-sft
online dpo --model "$input/smollm" --ad-prepared runtime/ad-copy \
  --adapter runtime/ad-sft/adapter --output runtime/ad-dpo
online reward --model "$input/smollm" --ad-prepared runtime/ad-copy --output runtime/ad-rm
online evaluate --model "$input/smollm" --ad-prepared runtime/ad-copy \
  --adapter runtime/ad-dpo/adapter --reward runtime/ad-rm/reward.pt --output runtime/ad-eval
```

For the separate noncommercial Japanese study, install `pyarrow`, run
`python scripts/fetch_online.py models/online-inputs --japanese`, and prepare
the human-vote subset with
`online ad-japanese --preferences models/online-inputs/ad-jp --output runtime/ad-jp`.
Use the same `sft`, `dpo` and `reward` commands with that directory in a separate
workspace. Keep text and weights local under the project's noncommercial protocol.
See the [CyberAgent dataset card](https://huggingface.co/datasets/cyberagent/AdParaphrase-v2.0)
and the [AdCreativeForge catalog data card](https://github.com/wjy-Jerry/AdCreativeForge/blob/130179a24a44bfc058945da9bd41717d253f93e6/docs/V02_DATA_CARD.md).
