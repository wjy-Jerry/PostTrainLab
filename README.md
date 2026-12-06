# PostTrainLab

Reproducible post-training, tool-use evaluation, and guarded Agent execution on
a single RTX 4060 Laptop GPU. PostTrainLab trains Qwen2.5-0.5B-Instruct with BF16
LoRA, NF4 QLoRA and DPO, then serves a trained adapter through ModelServe.

[![CPU validation](https://github.com/wjy-Jerry/PostTrainLab/actions/workflows/ci.yml/badge.svg)](https://github.com/wjy-Jerry/PostTrainLab/actions/workflows/ci.yml)
[Release and adapters](https://github.com/wjy-Jerry/PostTrainLab/releases/tag/v0.1.0-rc.1) ·
[Experiment report](docs/experiments.md) · [Data card](data/CARD.md) ·
[Model card](docs/MODEL_CARD.md)

## Measured results

| Method | First-turn schema compliance | End-to-end tool task success |
| --- | ---: | ---: |
| Zero-shot | 30/40 | 4/40 |
| Few-shot | 18/40 | 3/40 |
| Constrained decoding | 40/40 | 7/40 |
| BF16 LoRA SFT | 36/40 | 31/40 |
| NF4 QLoRA SFT | 40/40 | 40/40 |
| SFT + DPO | 31/40 | 24/40 |

![Measured schema and task success rates](docs/assets/tool-evaluation.png)

NF4 QLoRA reduced peak CUDA allocation from 2.46 GiB to 1.99 GiB in training.
All adapters were evaluated on the same BF16 base. DPO's held-out validation
preference accuracy reached 100% on 44 pairs, while task success fell by seven
cases relative to SFT. Results describe these controlled synthetic tasks.

## Architecture

```mermaid
flowchart LR
    A["Synthetic scenarios"] --> B["Group split, schema checks and SHA-256 freeze"]
    B --> C["SFT LoRA / NF4 QLoRA"]
    C --> D["Best SFT checkpoint"]
    D --> E["DPO with frozen reference"]
    B --> F["Held-out trajectory scoring"]
    C --> F
    E --> F
    D --> G["Transformers + PEFT on CUDA"]
    G --> H["ModelServe OpenAI-compatible / SSE"]
    H --> I["AgentForge request and Agent tool loop"]
    I --> J["AgentGuard authorization and audit"]
    J --> K["Local execution and terminal result"]
```

Training and validation contain 300 and 20 cases respectively. The frozen test
contains 40 cases in separate tool families. Its rubric checks parse validity,
schema, tool selection and arguments, refusal behavior and terminal task success.
The IFEval subset measures instruction following independently of the tool protocol.

The live demo resolves warehouse aisle `113` to `WA-116`, calls the second tool,
and returns `348`. AgentGuard denies a call from an untrusted document source.
The local SSE profile measured median first text at 129.6 ms for the base and
191.3 ms for the LoRA adapter. [Live trace and profile](experiments/integration).

## Start

```bash
git clone https://github.com/wjy-Jerry/PostTrainLab.git
cd PostTrainLab
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
posttrainlab data audit
python -m pytest -q
```

[Reproduce CUDA training, evaluation and inference](docs/reproduce.md). The
integration runner starts the PostTrainLab CUDA backend and the ModelServe gateway
on loopback, then exercises the same route through AgentForge and AgentGuard. It
records real generated actions, tool results and policy events.

## Evidence

- [Training metrics and raw histories](experiments/training)
- [Tool evaluation summaries and generations](experiments/tool-eval)
- [IFEval subset summaries and generations](experiments/ifeval)
- [Serving measurements and Agent execution trace](experiments/integration)
- [Research and job mapping](docs/research.md) ·
  [Bilingual résumé material and trade-offs](docs/career.md) ·
  [80 interview questions](docs/interview.md)

## Scope

The public CI workflow validates data and Python behavior on CPU. GPU evidence comes
from native WSL2 CUDA runs. The system has a single-device backend, greedy generation
and a deliberately small synthetic tool domain. Policy checks remain in AgentGuard.
Online RL training and full BFCL leaderboard evaluation are outside this release.

Code is MIT. Generated scenario data is CC0. The Qwen base and published adapters
use Apache-2.0. [Licenses](LICENSE) · [Qwen terms](licenses/Qwen2.5-APACHE-2.0.txt).
