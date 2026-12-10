# PostTrainLab

Reproducible post-training, preference learning, and tool-use evaluation on a
single RTX 4060 Laptop GPU. The v0.2 prerelease adds Bradley–Terry reward modeling,
PPO with human preference rewards, and GRPO with deterministic verification. The
historical Qwen2.5 LoRA, NF4 QLoRA, DPO, export and serving evidence remains available.

[![CPU validation](https://github.com/wjy-Jerry/PostTrainLab/actions/workflows/ci.yml/badge.svg)](https://github.com/wjy-Jerry/PostTrainLab/actions/workflows/ci.yml)
[Online report](docs/online-report.md) · [Reproduce](docs/online-reproduce.md) ·
[Model and data cards](docs/online-cards.md) · [Source-level interview questions](docs/online-interview.md)

## v0.2.0-rc.1

```mermaid
flowchart LR
    HH[Anthropic human preference pairs] --> RM[Bradley–Terry reward model]
    HH --> SFT[SmolLM2 supervised adapter]
    TS[Train verifier tasks] --> SFT
    SFT --> DPO[DPO with frozen SFT reference]
    SFT --> PPO[PPO policy and value head]
    SFT --> GRPO[GRPO policy and grouped rollouts]
    RM --> PPO
    TS --> V[Exact deterministic verifier]
    V --> GRPO
    SFT --> E[Independent tasks and helpfulness evaluation]
    DPO --> E
    PPO --> E
    GRPO --> E
```

| Policy, seed 17 | Independent verifier tasks | Mean helpfulness reward |
| --- | ---: | ---: |
| SmolLM2-135M base | 3/36 | -0.220 |
| SFT | 1/36 | -0.550 |
| DPO | 1/36 | -0.395 |
| PPO | 5/36 | -0.303 |
| GRPO | 1/36 | -0.248 |

The reward head ranked 66 of 96 held-out helpfulness pairs correctly and
42 of 96 harmlessness pairs. PPO's four extra verifier successes came from
JSON extraction. The two-candidate GRPO ablation passed 5/36, including
four tool-action cases. These controlled tasks probe transfer on a small model.

The online runs share a pinned SmolLM2-135M backbone, a frozen task protocol and
paired evaluation. Read the [experiment report](docs/online-report.md) for measured
results, uncertainty, ablations and failure cases. Use the
[release page](https://github.com/wjy-Jerry/PostTrainLab/releases/tag/v0.2.0-rc.1)
for the primary adapter weights, optimizer state, and raw evidence archives.

## v0.1.0-rc.1 measured results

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

## v0.1 training and serving architecture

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

## Experimental scope

The public CI workflow validates data and Python behavior on CPU. GPU evidence comes
from native WSL2 CUDA runs. The system has a single-device backend, greedy generation
and a deliberately small synthetic tool domain. Policy checks remain in AgentGuard.
The v0.2 online tests use small-model, single-device experiments. The toolkit covers
controlled studies under fixed token budgets. Full BFCL leaderboard evaluation
remains outside the experimental scope.

[v0.1 release and original adapters](https://github.com/wjy-Jerry/PostTrainLab/releases/tag/v0.1.0-rc.1).

Code is MIT. Historical generated scenario data is CC0. The Qwen base and published adapters
use Apache-2.0. [Licenses](LICENSE) · [Qwen terms](licenses/Qwen2.5-APACHE-2.0.txt).
