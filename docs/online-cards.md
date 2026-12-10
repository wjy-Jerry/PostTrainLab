# v0.2.0-rc.1 model and data cards

## Model

The principal policy uses HuggingFaceTB SmolLM2-135M-Instruct at revision
`12fd25f77366fa6b3b4b768ec3050bf629380bac`. LoRA trains rank-8 query and value
projections on a frozen backbone. The reward model pools the last non-padding
token of that backbone and trains a LayerNorm and scalar head.
The PPO value head reads the current policy hidden representation before the
sampled action. PPO keeps separate frozen SFT reference and reward instances.

The intended use is local study of small-model post-training and controlled
comparison of optimization behavior. These checkpoints are research models.
Single-turn exact matching gives no guarantee of useful reasoning, correct
external actions, accurate ad copy or performance on real agent workflows.

The upstream SmolLM2 weights are Apache-2.0. The existing Qwen models and
adapters remain documented in the [historical model card](MODEL_CARD.md).
[SmolLM2 model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)

## Data

| Corpus | Partitions and use | Rights and limitations |
| --- | --- | --- |
| Anthropic HH-RLHF | Helpful-base train for fitted reward and SFT/DPO/PPO. Held-out helpful and harmless partitions for reward accuracy and transfer. | MIT. Existing human choices reflect the data collection rubric. Conversation content can be sensitive. |
| PostTrainLab verifier tasks | 36 public reproducible train cases and 36 differently worded held-out cases. Tool names, keys and identifier ranges differ across train and test. | Original code and generated fixtures. Controlled additions, strict JSON extraction and one-turn tool syntax. |
| Historical tool and IFEval evaluation | Frozen v0.1 evidence retained and audited per case. | See the historical data card and third-party notices. |
| AdParaphrase v2.0 `pt` | Separate local Japanese preference research using strong human vote agreement, frozen source partitions and normalized content checks. | CC BY-NC-SA 4.0. Text and fitted checkpoints remain in the local research workspace. This task measures paraphrase preference. |
| AdCreativeForge catalog copy | Reusable adapter for separately licensed human votes and grouped product facts. | ABO metadata rights are separate from rights to ad text and preference labels. See the input license review in the reproduction guide. |

HH-RLHF uses revision `c72f5cee8eb7b4d2ea5617657f4430d5e333af07`. Pairs share the
full context preceding the final assistant response. Opening requests group
records across partitions, with held-out partitions given priority. Length
filtering avoids truncating either response. This restricts the target
population to shorter pairs. No original Anthropic pair text is packaged.

[Anthropic HH-RLHF](https://github.com/anthropics/hh-rlhf) ·
[CyberAgent AdParaphrase-v2.0](https://huggingface.co/datasets/cyberagent/AdParaphrase-v2.0) ·
[Historical data card](../data/CARD.md)
