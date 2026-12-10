# PostTrainLab v0.2.0-rc.1 experiment report

The core experiments ran on one NVIDIA GeForce RTX 4060 Laptop GPU under WSL2. The hardware probe made FP32, FP16 and BF16 updates and detected 8,188 MiB of device memory. The primary policy run used SmolLM2-135M-Instruct, rank-8 LoRA and an independent greedy evaluation. The training runtime was PyTorch 2.1.2+cu121 with driver 572.83. Reports retain resolved configuration, data and model hashes, run environment and optimizer-step evidence.
[GPU probe](../experiments/online/gpu-check.json) · [Reproduce](online-reproduce.md)

## Historical Qwen2.5 audit

On the original frozen tool suite, DPO fell from 31/40 to 24/40. The paired case bootstrap delta was -17.5 [-37.5, +2.5] percentage points (95% interval). Resampling the four held-out families gives -17.5 [-35.0, +2.5] points. All eight direct-answer cases changed from success to failure, while multi-turn chains improved from 3/8 to 6/8. This concentration is consistent with the distribution of training pairs and the asymmetry of the synthetic negatives.

The old preference construction produced 732 training pairs, including 648 from tool lookup, chain and retry scenarios, 72 direct cases and 12 refusal cases. Among the 12 unnecessary-tool negatives, 6 violated the schema. Direct-answer negatives merely appended extra text. They offered no direct target for avoiding a plausible but unnecessary tool call on this task family. The held-out preference margin rose from 7.036 to 7.588 at beta 0.1 as ranking accuracy rose from 42/44 to 44/44. That margin came mostly from suppressing rejected sequences. These archived results support a distribution-mismatch hypothesis. They cannot isolate the causal effect of beta or label design on the historical adapter.
[Audit and paired changes](../experiments/online/legacy-audit.json) · [Historical experiment](experiments.md)

## Human preference reward modeling

The frozen encoder pools the last completion token. A small scalar head learns Bradley–Terry preferences. The base run used 384 helpfulness pairs. The helpfulness and harmlessness held-outs each contained 96 pairs. Split assignment prioritizes held-outs and groups normalized opening prompts. Both responses have to fit the same token budget.

| Run | Train pairs | Trainable head parameters | Train accuracy | Helpful accuracy | Harmless accuracy | Helpful reward margin |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| rm17 | 384 | 38,145 | 76.8% | 68.8% | 43.8% | +0.577 |
| rm-small | 96 | 38,145 | 81.2% | 57.3% | 50.0% | +0.272 |
| rm-linear | 384 | 1,729 | 70.6% | 63.5% | 46.9% | +0.335 |
| rm-seed31 | 384 | 38,145 | 76.8% | 68.8% | 44.8% | +0.517 |
| rm-360m | 384 | 63,489 | 79.9% | 68.8% | 55.2% | +0.665 |
| rm-low-lr | 384 | 38,145 | 74.0% | 66.7% | 44.8% | +0.386 |

For the primary reward head, helpfulness accuracy was 80.7% when the chosen answer was longer and 48.6% when it was shorter. The length-margin Pearson correlation was 0.478. The higher training accuracy and weak transfer call for treating this head as a narrow proxy. Harmlessness changes the label objective and prompt distribution, so that result alone does not identify overfitting. The 96-pair ablation uses the same epoch count and therefore fewer updates. Scaling to 360M keeps the head width fixed while increasing the input feature size and total trainable head parameters.

On 36 independent verifier prompts with four sampled responses each, selecting the highest reward raised the mean reward from -1.057 to -0.075, while verification moved from 11.8% for a random candidate to 5.6% for the reward-selected candidate. The paired difference was -6.2 [-14.6, +2.8] points. The verifier oracle was 33.3%. This shows how reward optimization can favor responses that score well on the proxy while losing independent task correctness. The interval and sample size limit inferences about the size of that effect.
[Pair scores](../experiments/online/rm17) · [Four-candidate traces](../experiments/online/eval-sft17/best-of-four.jsonl)

## PPO, DPO and GRPO

PPO starts from the trained SFT adapter. It samples on-policy completions, stores behavior log probabilities, scores terminal responses with the frozen reward model, and trains the policy and a scalar value head using GAE and clipped losses. The frozen SFT reference supplies an explicit KL regularizer. The logs retain actor and value loss, old-policy and reference KL estimates, entropy, clipping, raw reward and shaped reward. GRPO replaces the value head with rewards standardized within each prompt group. Its verifier scores an exact integer, a strict JSON object, or a simulated tool-action signature. Tool cases are one-turn selection and argument tests. No tools are executed in this benchmark. DPO is a separate offline comparison using held-out useful-answer preferences.
[PPO training](../experiments/online/ppo17) · [GRPO training](../experiments/online/grpo17)

| Model | Math | JSON | Tool action | Total | Helpful reward mean | Task delta vs. same-seed SFT, pp [95%] |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| base | 0/12 | 0/12 | 3/12 | 3/36 | -0.220 | +5.6 [-5.6, +16.7] |
| sft17 | 1/12 | 0/12 | 0/12 | 1/36 | -0.550 | — |
| dpo17 | 1/12 | 0/12 | 0/12 | 1/36 | -0.395 | +0.0 [+0.0, +0.0] |
| ppo17 | 1/12 | 4/12 | 0/12 | 5/36 | -0.303 | +11.1 [+2.8, +22.2] |
| grpo17 | 1/12 | 0/12 | 0/12 | 1/36 | -0.248 | +0.0 [+0.0, +0.0] |
| ppo-highkl | 1/12 | 5/12 | 0/12 | 6/36 | -0.394 | +13.9 [+2.8, +25.0] |
| ppo-length | 1/12 | 0/12 | 0/12 | 1/36 | -0.309 | +0.0 [+0.0, +0.0] |
| grpo-smallgroup | 1/12 | 0/12 | 4/12 | 5/36 | -0.505 | +11.1 [+2.8, +22.2] |
| grpo-nokl | 1/12 | 0/12 | 0/12 | 1/36 | -0.455 | +0.0 [+0.0, +0.0] |
| grpo-short | 1/12 | 0/12 | 0/12 | 1/36 | -0.373 | +0.0 [+0.0, +0.0] |
| dpo-beta003 | 1/12 | 0/12 | 0/12 | 1/36 | -0.543 | +0.0 [+0.0, +0.0] |
| dpo-beta03 | 1/12 | 0/12 | 0/12 | 1/36 | -0.348 | +0.0 [+0.0, +0.0] |
| sft31 | 1/12 | 0/12 | 0/12 | 1/36 | -0.948 | +0.0 [+0.0, +0.0] |
| ppo31 | 1/12 | 0/12 | 0/12 | 1/36 | -0.991 | +0.0 [+0.0, +0.0] |
| grpo31 | 1/12 | 0/12 | 10/12 | 11/36 | -1.120 | +27.8 [+13.9, +41.7] |

Primary PPO completed 72 optimizer steps with a policy L2 update of 0.4526 and a value-head update of 0.1256. On independent helpfulness prompts its reward changed by +0.247 [-0.032, +0.528]. On independent verifier tasks the paired change was +11.1 [+2.8, +22.2] percentage points. The two measurements concern different prompt distributions. The paired bootstrap resamples prompt IDs inside the frozen suite. It does not capture the variation across model seeds or new task families. Small samples and score-proxy bias limit claims about human-perceived helpfulness and task transfer. The four additional exact successes all came from JSON extraction. The higher-KL run passed six tasks. The length-penalty run passed one, while retaining a higher helpfulness reward point estimate than SFT. These nominal differences come from one ablation seed. At seed 31, PPO and SFT both passed one of 36 tasks, so the seed-17 gain did not reproduce.

Primary GRPO completed 144 optimizer steps with a policy L2 update of 0.6016. The task success point estimate was unchanged relative to SFT. Differences across sizes and token caps also change the number of candidate tokens and update minibatches. The two-candidate arm solved four held-out tool-action cases in this seed. Its constant-reward fraction was higher than the four-candidate arm's. Its advantage estimates and number of update minibatches both changed.

| GRPO run | Samples / group | Train generation cap | KL | Constant-reward groups | Mean rollout reward | Mean tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| grpo17 | 4 | 32 | 0.02 | 29/36 | 0.750 | 8.3 |
| grpo-smallgroup | 2 | 32 | 0.02 | 31/36 | 0.764 | 8.4 |
| grpo-nokl | 4 | 32 | 0.00 | 29/36 | 0.750 | 8.3 |
| grpo-short | 4 | 20 | 0.02 | 29/36 | 0.750 | 8.2 |
| grpo31 | 4 | 32 | 0.02 | 22/36 | 0.778 | 7.4 |

A zero-variance group contributes no verifier advantage. With KL enabled, it can still update the policy through regularization. Tests group on shared prompts and retain all responses, including capped and invalid completions.

| DPO run | Beta | Held-out preference accuracy | Held-out implicit reward margin |
| --- | ---: | ---: | ---: |
| dpo-beta003 | 0.03 | 57.3% | +0.005 |
| dpo17 | 0.10 | 53.1% | +0.006 |
| dpo-beta03 | 0.30 | 64.6% | +0.045 |

The DPO comparison varies beta while holding data, SFT initialization and optimization settings fixed. Its margins incorporate beta by definition. Check preference accuracy and independently scored task outcomes alongside their magnitude. The Qwen2.5 archive and the SmolLM2 beta study use different models and distributions.
[Matched deltas and bootstrap intervals](../experiments/online/paired-comparisons.json)

## Compute and DeepSpeed

The resource test is one GPU and one rank. PyTorch supplies the eager baseline and Accelerate handles the same training loop's placement, mixed precision and gradient accumulation. DeepSpeed ZeRO-2 partitions optimizer and gradient states in distributed settings. Stage 3 additionally partitions parameters and can offload parameters. Stage 2 and Stage 3 can move optimizer work to CPU. FSDP uses distributed sharding and can offload its parameters. PEFT limits trainable parameters and optimizer memory independently of those sharding decisions. A one-rank measurement cannot estimate multiple-rank scaling.
[DeepSpeed ZeRO](https://www.deepspeed.ai/tutorials/zero/) · [FSDP and DeepSpeed](https://huggingface.co/docs/accelerate/en/concept_guides/fsdp_and_deepspeed) · [DeepSpeed with PEFT](https://huggingface.co/docs/peft/en/accelerate/deepspeed)

| Backend | CUDA allocated peak GiB | Input tokens/s | Process peak RSS GiB | Optimizer updates | Status |
| --- | ---: | ---: | ---: | ---: | --- |
| torch | 0.33 | 518.7 | 1.39 | 8 | CUDA completed |
| accelerate | 0.35 | 882.4 | 1.36 | 8 | CUDA completed |
| zero2 | 1.22 | 805.2 | 1.72 | 8 | CUDA completed |
| zero2-offload | 1.22 | 842.7 | 1.67 | 8 | CUDA completed |
| zero3 | 1.26 | 212.6 | 1.76 | 8 | CUDA completed |
| zero3-offload | 1.25 | 198.8 | 1.95 | 8 | CUDA completed |
| torch-no-checkpoint | 0.52 | 721.1 | 1.41 | 8 | CUDA completed |

CUDA peaks include model setup and optimizer allocation. Throughput covers the synchronized update loop and uses unpadded input tokens. RSS is peak memory for the training process. The different mixed precision backends can retain different dtypes for trainable parameters. The short benchmark captures setup choices and kernel overhead, with limited applicability to larger jobs. Offloaded optimizers use PyTorch AdamW. DeepSpeed 0.19.9 imported but failed on the PyTorch 2.1.2 backward-hook API. The measured 0.17.6 compatibility path skips unavailable optional CUDA ops at import. See reproduction for the isolated patch. Eager checkpointing lowered the allocator peak from 0.52 to 0.33 GiB in this benchmark and reduced observed throughput from 721 to 519 input tokens/s. The ZeRO variants used 1.22–1.26 GiB, above the eager run's peak. ZeRO-3 CPU offload reached 199 tokens/s versus 213 tokens/s for the non-offloaded ZeRO-3 arm. These short single-rank measurements report observed costs for a small LoRA workload.

## AdCreativeForge

The shared copy-training entry points use an authorized human vote export, catalog facts, product group splits and independent evaluation. The licensed catalog facts do not carry rights to human copy labels. I found no approved high-quality Chinese/English copy-label export in the sources reviewed, so there is no claim of Chinese or English domain training. The Japanese AdParaphrase protocol uses strong human preference votes and isolated local artifacts. Its model outputs and weight files are excluded from this release.

- ad-jp-rm completed 192 CUDA optimizer updates. Held-out preference accuracy was 74.0% on 96 pairs.
- ad-jp-sft completed 72 CUDA optimizer updates.
- ad-jp-dpo completed 36 CUDA optimizer updates. Held-out preference accuracy was 57.3% on 96 pairs.

[Input authorization and reproduction](online-reproduce.md#advertising-copy) · [Data cards](online-cards.md)
