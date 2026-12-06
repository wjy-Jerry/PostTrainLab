# Reproduce the experiments

Use WSL2 with a CUDA-capable Windows driver, Python 3.12 and an isolated virtual
environment. The measured run used Windows driver 572.83, Ubuntu 24.04, PyTorch
2.8.0+cu128, Transformers 4.57.6, Accelerate 1.10.1, PEFT 0.17.1, TRL 0.24.0
and bitsandbytes 0.48.2. The CPU CI commands run without a GPU or model files.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[train,serve,test]'
posttrainlab data audit
python -m pytest -q
hf download Qwen/Qwen2.5-0.5B-Instruct \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 --local-dir models/qwen
sha256sum models/qwen/model.safetensors
```

The checkpoint must match [the frozen protocol](../configs/protocol.json).
The independent synthetic test set was frozen at commit
[`f9209ce`](https://github.com/wjy-Jerry/PostTrainLab/commit/f9209ce).

## Train and resume

```bash
posttrainlab train --model models/qwen --config configs/sft.json \
  --output checkpoints/sft --stop-after 20
posttrainlab train --model models/qwen --config configs/sft.json \
  --output checkpoints/sft --resume checkpoints/sft/checkpoint-20
posttrainlab train --model models/qwen --config configs/qlora.json --output checkpoints/qlora
posttrainlab train --model models/qwen --config configs/dpo.json --output checkpoints/dpo \
  --adapter checkpoints/sft/adapter
for variant in sft-seed31 sft-rank4; do
  posttrainlab train --model models/qwen --config "configs/$variant.json" --output "checkpoints/$variant"
done
tensorboard --logdir checkpoints
```

`adapter/` is exported from the lowest-validation-loss checkpoint. Each run
records version metadata, input lengths, trainable parameters, CUDA allocator
watermarks, training history and validation metrics in `metrics-step-*.json`.

## Evaluate

```bash
for method in zero-shot few-shot constrained; do
  posttrainlab evaluate --model models/qwen --method "$method" --output runtime/tool-eval
done
for method in sft qlora dpo sft-seed31 sft-rank4; do
  posttrainlab evaluate --model models/qwen --method "$method" --output runtime/tool-eval \
    --adapter "checkpoints/$method/adapter"
done

python -m pip install nltk==3.9.2 immutabledict==4.2.2 langdetect==1.0.9
python -m nltk.downloader punkt_tab
bash scripts/fetch_ifeval.sh runtime/ifeval-source
python -m posttrainlab.ifeval --model models/qwen --method zero-shot \
  --upstream runtime/ifeval-source --output runtime/ifeval
for method in sft qlora dpo; do
  python -m posttrainlab.ifeval --model models/qwen --method "$method" \
    --upstream runtime/ifeval-source --output runtime/ifeval --adapter "checkpoints/$method/adapter"
done
```

Use the frozen seed, protocol, and model revision when comparing runs. Evaluation always
loads the same BF16 base. CUDA kernel and software differences can change exact results.
IFEval results describe a fixed 24-example subset with the original strict and loose
scorers and a 384-token limit. They are subset scores and cannot be compared directly
with full leaderboard results.

## Integration and export

```bash
export MODEL_DIR="$PWD/models/qwen" ADAPTER_DIR="$PWD/checkpoints/sft/adapter"
export MODELSERVE_DIR=/path/to/ModelServe AGENTFORGE_DIR=/path/to/AgentForge
export AGENTGUARD_DIR=/path/to/AgentGuard
python -m pip install "$MODELSERVE_DIR" openai python-dotenv
bash examples/run_integration.sh
posttrainlab merge --model "$MODEL_DIR" --adapter "$ADAPTER_DIR" --output models/merged-sft
```

The runner launches only loopback services and shuts down its own processes.
It profiles base and SFT through the same ModelServe route and runs a guarded tool
demo through AgentForge. All runtime state is written beneath `runtime/integration`.
Raw outputs use JSON or JSONL. Run
`python -m pip install matplotlib && python scripts/plot_results.py` to regenerate
the checked-in performance figures.

For a GGUF round trip, use llama.cpp checkout
`a105b192467c08611c1a00aec4f322bb947275ee` with its converter dependencies
and a matching CUDA build.

```bash
python /path/to/llama.cpp/convert_hf_to_gguf.py models/merged-sft \
  --outtype f16 --outfile models/posttrainlab-sft-f16.gguf
llama-quantize models/posttrainlab-sft-f16.gguf models/posttrainlab-sft-q4_k_m.gguf Q4_K_M 4
llama-completion -m models/posttrainlab-sft-q4_k_m.gguf -p 'The numerical sequence is 1, 2, 3,' \
  -c 256 -n 16 -ngl 99 -no-cnv --no-display-prompt --temp 0
```

The separate 1.5B NF4 smoke uses `configs/1p5b-probe.json` together with
`--protocol configs/protocol-1p5b-probe.json` and its pinned base snapshot.
It is a compatibility probe of four optimizer steps.
