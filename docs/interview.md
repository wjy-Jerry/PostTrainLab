# Interview questions

Each source question points to a file in this release. Use the archived experiment
outputs when discussing numerical results or failure cases.

## 50 questions tied to the source

| # | Question | Where to start |
| ---: | --- | --- |
| 1 | What problem does splitting randomly by row create when several prompts share a domain and template? | [FAMILIES](../posttrainlab/data.py) |
| 2 | Which disjoint keys does the dataset audit require, and where could leakage still occur? | [audit](../posttrainlab/data.py) |
| 3 | How does the auditor normalize prompts and calculate trigram Jaccard? | [normalized and shingles](../posttrainlab/data.py) |
| 4 | Why does the receipt number range differ across splits? | [build_case](../posttrainlab/data.py) |
| 5 | Why do refusal cases appear once per family while executable trajectories have variants? | [records](../posttrainlab/data.py) |
| 6 | How can you detect an accidentally re-frozen or edited test split from an archived result? | [read_split](../posttrainlab/data.py), [manifest](../data/manifest.json) |
| 7 | Why do JSONL files declare LF endings for Git? | [Git attributes](../.gitattributes) |
| 8 | Describe the stale-ID retry state and the behavior on an incorrect corrected argument. | [build_case](../posttrainlab/data.py), [Scenario](../posttrainlab/protocol.py) |
| 9 | How does a tool observation enter the chat template and who supplies its content? | [conversation](../posttrainlab/data.py) |
| 10 | Why do DPO chosen and rejected messages need the same prompt history? | [preference_rows](../posttrainlab/data.py) |
| 11 | Which preference negatives teach semantic behavior and which can also teach formatting? | [preference_rows](../posttrainlab/data.py) |
| 12 | How do you keep the known data quality limitations visible in public documentation? | [Dataset card](../data/CARD.md) |
| 13 | Why does the strict parser reject duplicate keys and nonfinite numeric constants? | [parse](../posttrainlab/protocol.py) |
| 14 | How are extra argument properties and an unknown tool rejected? | [object_schema and wire_schema](../posttrainlab/protocol.py) |
| 15 | Why compare canonical serialized values instead of treating Python's bool and int as equivalent? | [Scenario.execute](../posttrainlab/protocol.py) |
| 16 | What can be lost by accepting one exact expected trajectory per fixture? | [Scenario](../posttrainlab/protocol.py) |
| 17 | How do assistant-token boundaries survive native template changes? | [assistant_example](../posttrainlab/masking.py) |
| 18 | Which parts of the chat get zero loss weight, and why include the end-of-turn token? | [assistant_example](../posttrainlab/masking.py) |
| 19 | How does masking handle multiple assistant spans and over-budget examples? | [assistant_example](../posttrainlab/masking.py) |
| 20 | Why is the input token count different from the supervised token count? | [trainer and mask statistics](../posttrainlab/train.py) |
| 21 | Where do you establish before training that the local model file has the frozen hash? | [checkpoint_id](../posttrainlab/train.py) |
| 22 | Why pin both BF16 support and the backend version in the evidence? | [train](../posttrainlab/train.py) |
| 23 | Why target both attention projections and feed-forward projections for LoRA? | [LoraConfig](../posttrainlab/train.py) |
| 24 | Which storage dtype and compute dtype are used for QLoRA? | [BitsAndBytesConfig](../posttrainlab/train.py) |
| 25 | How many examples per full optimizer update are configured, and how might an epoch tail differ? | [SFT configuration](../configs/sft.json) |
| 26 | What training state is recovered when resuming from step 20? | [trainer.train](../posttrainlab/train.py) |
| 27 | Why can `adapter/` come from an earlier checkpoint while training finishes at step 60? | [load_best_model_at_end](../posttrainlab/train.py) |
| 28 | What is the difference between cached training metrics and metrics recomputed on the best checkpoint? | [train report](../posttrainlab/train.py) |
| 29 | What causes Trainer's post-resume input-token rate to overstate the rate in early logs? | [train report](../posttrainlab/train.py) |
| 30 | How are policy and reference adapters initialized for DPO? | [DPOTrainer setup](../posttrainlab/train.py) |
| 31 | Which DPO metrics track pair ordering and the policy-reference change in log-probability? | [DPO metrics](../posttrainlab/train.py) |
| 32 | Why evaluate all adapters on a BF16 base for the primary comparison? | [Generator](../posttrainlab/inference.py) |
| 33 | Where does the constrained baseline get its grammar, and what held-out values are excluded? | [evaluate](../posttrainlab/evaluate.py) |
| 34 | What does left padding accomplish for batched causal generation? | [Generator.inputs](../posttrainlab/inference.py) |
| 35 | Why do you slice generated output starting at the padded prompt width? | [Generator.generate](../posttrainlab/inference.py) |
| 36 | How is multi-turn task success stricter than first-turn exact match? | [CaseResult and summarize](../posttrainlab/evaluate.py) |
| 37 | What is the denominator of the tool argument accuracy and unnecessary tool call metrics? | [summarize](../posttrainlab/evaluate.py) |
| 38 | How does the evaluator surface a valid JSON object containing an incorrect business decision? | [score_turn](../posttrainlab/evaluate.py) |
| 39 | How does IFEval sample selection stay identical across methods and reruns? | [IFEval wrapper](../posttrainlab/ifeval.py), [protocol](../configs/ifeval.json) |
| 40 | Why compare both prompt-level and instruction-level IFEval strict scores? | [IFEval wrapper](../posttrainlab/ifeval.py) |
| 41 | How is GPU generation serialized at the backend, and what is the latency trade-off? | [create_app](../posttrainlab/serve.py) |
| 42 | How does the backend provide first usable text before generation finishes? | [stream](../posttrainlab/serve.py) |
| 43 | Where is actual token usage measured and exposed to ModelServe? | [usage](../posttrainlab/serve.py) |
| 44 | Why is the profile's first-text latency distinct from a CUDA token timestamp? | [stream_profile](../examples/stream_profile.py) |
| 45 | Which serving conditions are shared for the base and SFT comparison? | [run_integration](../examples/run_integration.sh) |
| 46 | How does the AgentForge integration detect fallback to a synthetic response? | [Agent demo](../examples/agent_demo.py) |
| 47 | Who supplies the AgentGuard scope and authority, and where is the authorization decision made? | [Agent demo](../examples/agent_demo.py) |
| 48 | What proves that the untrusted document request was denied and did not dispatch a tool? | [Agent demo](../examples/agent_demo.py), raw audit JSON |
| 49 | How does safe merging alter the storage and the ability to swap adapters? | [Generator.export](../posttrainlab/inference.py) |
| 50 | Which checks can the CPU workflow prove, and where is GPU evidence published? | [CI workflow](../.github/workflows/ci.yml), [experiment report](experiments.md) |

## 30 training and alignment questions

1. Derive the trainable parameter count of a rank-(r) LoRA update for a matrix with dimensions (d_{out}) by (d_{in}).
2. How do LoRA rank, alpha and target-module selection interact with memory and adaptation capacity?
3. Why can one LoRA factor be initialized to zero while the other uses a random initializer?
4. How can LoRA be combined with an existing weight at inference, and how could low-precision rounding affect it?
5. Why are frozen base weights still involved in backpropagation when training adapters in earlier layers?
6. What numeric distribution motivates NF4, and how is it distinct from uniform INT4?
7. What does QLoRA double quantization quantize?
8. What happens to activation and optimizer memory when base weights are quantized?
9. How can dequantization make QLoRA slower per step even when it saves memory?
10. Compare FP16 and BF16 range, precision, and susceptibility to overflow during training.
11. Explain shifted-token cross entropy in a causal language model.
12. How would you verify assistant-only loss masking for a four-turn conversation?
13. Why can a low masked perplexity coincide with a low end-to-end task success rate?
14. How do padding, sequence packing and variable-length sequences affect throughput and loss averaging?
15. What does gradient checkpointing recompute, and what happens to training wall time?
16. When can accumulation differ numerically from a larger physical batch?
17. What causes validation loss to rise while training loss falls on repeated templates?
18. Which state must be restored for training to resume reproducibly from an optimizer step?
19. How could one isolate the quality effect of NF4 training from NF4 inference?
20. Write the DPO objective in terms of chosen and rejected log-probability ratios.
21. What does the DPO reference policy control and why should it stay frozen?
22. How does beta change the preference objective's sensitivity to policy-reference separation?
23. Why can preference accuracy rise while tool arguments and task completion worsen?
24. How can preference-pair length and templated negatives bias a DPO comparison?
25. Compare DPO, PPO and GRPO in their use of sampled outputs, a reward signal and a learned value function.
26. How does GRPO estimate a relative advantage, and what if all responses in a group receive the same reward?
27. Describe a format-only reward that an agent can satisfy without accomplishing its task.
28. How can you measure catastrophic forgetting using an independent external task and several training seeds?
29. What can grammar-constrained decoding guarantee, and which correctness properties still require an evaluator?
30. Why should Agent tool authorization remain enforceable when the model emits a syntactically valid tool request?
