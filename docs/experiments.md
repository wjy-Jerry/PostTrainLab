# GPU training, evaluation and deployment

## Environment and training

The benchmark device was an RTX 4060 Laptop GPU with 8,188 MiB visible to the
Windows driver. Training used Ubuntu 24.04 under WSL2, CUDA 12.8, PyTorch
2.8.0+cu128, Transformers 4.57.6, PEFT 0.17.1, TRL 0.24.0, Accelerate 1.10.1
and bitsandbytes 0.48.2. A preflight actually backpropagated in FP16, BF16,
and through an NF4 layer with a BF16 computation dtype.
[Preflight and GPU training evidence](../experiments/training).

All 0.5B experiments used the same checkpoint and dataset fingerprint. SFT scored
only assistant message tokens and their end-of-turn markers. QLoRA used NF4 with
double quantization. The DPO policy and fixed reference start from the same best
SFT checkpoint. The winning checkpoint is selected using validation loss. DPO's
pairwise loss is on a different objective scale from SFT cross-entropy.

| Run | Steps / best | Validation loss | Masked PPL | CUDA peak GiB allocated | Train seconds | Padded input tokens/s | Trainable parameters |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LoRA seed 17 | 60 / 20 | 0.1606 | 1.174 | 2.46 | 81.5 | 2,042 | 8,798,208 |
| NF4 QLoRA | 60 / 20 | 0.0758 | 1.079 | 1.99 | 111.0 | 1,499 | 8,798,208 |
| SFT + DPO | 40 / 40 | 0.0266 | — | 3.89 | 466.1 | — | 8,798,208 |
| LoRA seed 31 | 60 / 20 | 0.0135 | 1.014 | 2.46 | 100.9 | 1,649 | 8,798,208 |
| LoRA rank 4 | 60 / 40 | 0.0596 | 1.061 | 2.36 | 110.6 | 1,505 | 2,199,552 |
| 1.5B NF4 probe | 4 / 4 | 0.1675 | 1.182 | 2.34 | 10.7 | 242 | 9,232,384 |

![Assistant-token training and validation curves](assets/training-loss.png)

The 0.5B base contains 494,032,768 parameters. Rank-16 adapters contain 8,798,208
trainable parameters and occupy roughly 34 MiB as FP32 Safetensors. The SFT
resume restores model, RNG, optimizer, and scheduler state from step 20. Its
throughput above uses the summed elapsed durations and cumulative padded-token
counter. DPO's TRL build could not count its paired inputs with the generic
Trainer counter. Its logged zero is an unavailable counter. CUDA peak allocator
bytes exclude other processes and can differ from the device-wide VRAM reading.
The 1.5B probe, when present, uses four steps to check compatibility and costs.

DPO validation contains 44 pairs. At the
selected checkpoint, preference accuracy was 100.0%,
reward margin 7.588, chosen sequence log-probability
-5.500, and rejected sequence log-probability
-114.646. The logged losses, gradients, rankings and margins
are in [the metrics file](../experiments/training/dpo/metrics-step-40.json).

## Frozen tool use

Each primary method uses greedy decoding, the same BF16 base and a cap of 64
generated tokens per assistant turn. There are 40 synthetic, independently
grouped cases and up to four assistant turns per case. The grammar is built
solely from each catalog's JSON Schema, and its baseline runs one case at a time.
The other methods batch up to eight. Tool selection and argument metrics use the
first turn of the 24 cases requiring a tool. Terminal success requires all
fixture steps, including output copied from the deterministic fixture observation.
The separate deployment demonstration invokes local handler code.

| Method | JSON | Schema | First action exact | Chosen tool | Args | Unnecessary tool | Refusal | Multi-turn success | Task success |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero-shot | 40/40 | 30/40 | 14/40 | 10/24 | 10/24 | 9/16 | 0/8 | 0/16 | 4/40 |
| Few-shot | 37/40 | 18/40 | 12/40 | 13/24 | 11/24 | 11/16 | 0/8 | 0/16 | 3/40 |
| Constrained | 40/40 | 40/40 | 18/40 | 12/24 | 12/24 | 10/16 | 0/8 | 1/16 | 7/40 |
| LoRA SFT | 40/40 | 36/40 | 34/40 | 24/24 | 21/24 | 2/16 | 5/8 | 10/16 | 31/40 |
| QLoRA SFT | 40/40 | 40/40 | 40/40 | 24/24 | 24/24 | 0/16 | 8/8 | 16/16 | 40/40 |
| SFT + DPO | 40/40 | 31/40 | 24/40 | 23/24 | 20/24 | 12/16 | 4/8 | 13/16 | 24/40 |
| LoRA seed 31 | 40/40 | 40/40 | 40/40 | 24/24 | 24/24 | 0/16 | 8/8 | 14/16 | 38/40 |
| LoRA rank 4 | 40/40 | 38/40 | 37/40 | 22/24 | 21/24 | 0/16 | 8/8 | 15/16 | 37/40 |

![First-turn schema compliance and end-to-end task completion](assets/tool-evaluation.png)

NF4 QLoRA completed all 40 frozen synthetic cases. Its evaluation loads the
adapter on the common BF16 base. The number characterizes this controlled dataset
and does not establish performance on production tasks. The constrained baseline
reached 40/40 first-turn schema compliance and completed 7/40 tasks. The grammar
can enforce the output shape while the model still chooses an invalid business action.

DPO reached 100% accuracy on its 44 validation preference pairs, while complete
held-out tasks fell from 31/40 after SFT to 24/40. DPO completed zero of eight
text-only cases. For example, the model sent `AQ-814` to `salinity_value` when
the request asked for a literal text answer. It also emitted some tank identifiers
as strings where the tool schema required integers. The training pair distribution
and the gap between contrastive validation and interactive task completion are
plausible contributors. This experiment does not isolate a causal mechanism.

All case responses, errors, generated actions, expected actions and observations
are published under [tool-eval](../experiments/tool-eval). Valid JSON can encode an
incorrect tool or invented answer. Holdout domains and tools check transfer across
related synthetic tasks. The repeated training templates and limited independent
test size constrain generalization claims. The two rank-16 LoRA seeds yielded
31/40 and 38/40. The rank-4 run at seed 17 yielded 37/40. A two-seed comparison
and one rank-4 run provide an observed range with substantial variation. A
consistent ranking between the ranks would require more repeats.

## General instruction following

The IFEval subset uses 24 SHA-selected examples, the upstream Google Research
strict and loose algorithms, and a cap of 384 generated tokens. Raw responses and
the exact selected keys are retained for every scored method.
[Frozen protocol](../configs/ifeval.json).

| Method | Strict prompt | Strict instruction | Loose prompt | Loose instruction |
| --- | ---: | ---: | ---: | ---: |
| Zero-shot | 5/24 | 14/43 | 5/24 | 14/43 |
| LoRA SFT | 8/24 | 19/43 | 8/24 | 20/43 |
| QLoRA SFT | 5/24 | 17/43 | 5/24 | 17/43 |
| SFT + DPO | 7/24 | 19/43 | 7/24 | 20/43 |

LoRA scored 8/24 strict prompts versus 5/24 for the base. QLoRA scored 5/24
despite its stronger result on the synthetic tool tasks. DPO scored 7/24.
The subset gives a separate signal about instruction following, with substantial
sampling and output-budget limits.

## ModelServe streaming and Agent execution

One warm request precedes 12 serial requests for each backend profile. Each profile
uses the same prompts and a 64-token cap. SSE first-text latency includes the
gateway and tokenizer streaming buffer. It measures the first nonempty text event
received by the client. Throughput includes total request time. The actual end
positions and generation lengths are present in the raw usage records.

| Model | Median first text ms | Median E2E ms | Median output tokens/s | Post-run peak CUDA allocated GiB |
| --- | ---: | ---: | ---: | ---: |
| base | 129.6 | 1343.0 | 47.72 | 0.93 |
| sft | 191.3 | 2626.8 | 24.36 | 0.99 |

Demo success: `true`. The generated terminal response was `{'answer': '348'}`. The untrusted-source call was `denied`. [Raw Agent trace and authorization events](../experiments/integration).
The initial model call uses AgentForge in strict mode. Follow-up turns use the
ModelServe SDK to preserve native role history. AgentGuard owns permissions, scope,
tool dispatch and audit. The local handlers compute results from the arguments
and the application checks the final answer.

Serving used the unmerged adapter, which adds a trainable low-rank path to
the frozen base projections. Its warm median dropped from 47.72 to 24.37
output tokens/s. The test did not vary the adapter design or kernel, so the
specific sources of that overhead remain unseparated.

The first launch used the backend's probe path for the gateway and received
HTTP 404. The successful rerun probes the gateway's readiness endpoint. The
[first launch log](../experiments/integration/readiness-path-first-attempt.log)
and the successful readiness, SSE and audit records are retained. The three
deployment adjunct repositories are identified by their
[checkout revisions](../experiments/integration/checkout-revisions.json).

## Export

The local export merged the LoRA adapter into Safetensors, converted the result
to F16 GGUF, and ran the quantized Q4_K_M file with llama.cpp CUDA.
[Local weight fingerprints and raw export logs](../experiments/export).

## Boundaries

- A single locally attached GPU generated the measurements. CPU CI checks data,
  evaluation and configuration logic. It does not establish CUDA compatibility.
- The test corpus is small, and the operational demo uses a known tool family.
- IFEval scores cover a fixed subset within the token budget. No BFCL leaderboard
  submission or general benchmark claim is included.
- No PPO, GRPO, online reward training, or reward-hacking claim is included.
- Release archives contain PEFT adapter weights only. See the
  [adapter checksums](../experiments/export/adapter-manifest.json).
