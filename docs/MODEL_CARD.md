---

[v0.2.0-rc.1 SmolLM2 and reward model card](online-cards.md#model)
license: apache-2.0
base_model: Qwen/Qwen2.5-0.5B-Instruct
library_name: peft
pipeline_tag: text-generation
---

# PostTrainLab tool-use adapters

Adapter-only Safetensors for Qwen2.5-0.5B-Instruct, revision
`7ae557604adf67be50417f59c2c2f167def9a775`. This revision's
`model.safetensors` SHA-256 is
`fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`.
The [upstream model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) documents the base.
The release publishes delta weights with the Qwen license and keeps original base and
merged model weights outside the repository. PEFT loads an adapter with the base
snapshot and its accompanying tokenizer.

| Variant | Training |
| --- | --- |
| SFT | BF16 base, rank-16 LoRA, 60 steps with resume at step 20 |
| QLoRA | NF4 double-quantized base, BF16 compute, rank-16 LoRA, 60 steps |
| SFT + DPO | LoRA preference optimization against the frozen SFT reference |

These adapters model a JSON text protocol for catalog tools. The local tool evaluation
uses disjoint synthetic families, and the release includes failures and raw generations.
IFEval uses the official scorer on a predeclared subset within a fixed generation budget.
See [the experiment report](experiments.md) for measured results and the
[dataset card](../data/CARD.md) for provenance.

Intended use is local experimentation and reproducible post-training. A string that
passes the model's preferred schema may still contain incorrect parameters or
unauthorized actions. Tool calls require independent schema checks, authorization,
execution limits and audit. The dataset is English and synthetic. The release makes
no safety, multilingual, online-RL or production workload accuracy claims.

[Apache-2.0 base and adapter license](../licenses/Qwen2.5-APACHE-2.0.txt).
[MIT repository code license](../LICENSE).
