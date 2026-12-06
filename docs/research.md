# Research and engineering decisions

## Hiring signals

| Primary posting | Work relevant to this project |
| --- | --- |
| [NVIDIA LLM Reinforcement Learning Framework Intern, 2027, JR2027624](https://nvidia.wd5.myworkdayjobs.com/en-US/NVIDIAExternalCareerSite/job/LLM-Reinforcement-Learning-Framework-Intern---2027_JR2027624) | Post-training infrastructure and reproducible training on GPUs |
| [NVIDIA Reinforcement Learning Intern, 2027, JR2029243-1](https://nvidia.wd5.myworkdayjobs.com/en-US/NVIDIAExternalCareerSite/job/Reinforcement-Learning-Intern---2027_JR2029243-1) | Reinforcement learning implementation and experimental evaluation |
| [Microsoft student and research internships](https://careers.microsoft.com/v2/global/en/students?r44b=no) | Copilot post-training, synthetic data, controlled experiments and LLM evaluation |

These public descriptions informed the portfolio priorities. The training platform uses
a single consumer GPU, which constrains the size of model and experiment sweep.

## Implementation references

- [Transformers Qwen2 source](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/qwen2/modeling_qwen2.py)
  and the [Qwen2.5-0.5B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct).
  Reuse the tokenizer's native chat boundaries and train on explicit assistant spans.
- [LoRA paper](https://arxiv.org/abs/2106.09685) and
  [PEFT adapter layer](https://github.com/huggingface/peft/blob/v0.17.1/src/peft/tuners/lora/layer.py).
  Keep the original matrices frozen and train residual low-rank matrices.
- [QLoRA paper](https://arxiv.org/abs/2305.14314) and
  [bitsandbytes layer implementation](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0.48.2/bitsandbytes/nn/modules.py).
  Measure NF4 double-quantized training alongside BF16 LoRA. Both adapters load onto
  the same BF16 base for the controlled evaluation.
- [TRL SFTTrainer](https://github.com/huggingface/trl/blob/v0.24.0/trl/trainer/sft_trainer.py),
  [TRL DPOTrainer](https://github.com/huggingface/trl/blob/v0.24.0/trl/trainer/dpo_trainer.py) and
  [Accelerate](https://github.com/huggingface/accelerate/blob/v1.10.1/src/accelerate/accelerator.py).
  Reuse integration for accumulation, checkpointing, device handling, and metrics.
  [DPO](https://arxiv.org/abs/2305.18290) compares preferences against a fixed reference.
  [DeepSeekMath](https://arxiv.org/abs/2402.03300) introduces GRPO. PPO and GRPO belong to
  a separate online sampling and reward experiment, with format-only reward hacking as a risk.
- [LLaMA-Factory SFT workflow](https://github.com/hiyouga/LLaMA-Factory/blob/main/src/llamafactory/train/sft/workflow.py)
  and [Unsloth loader](https://github.com/unslothai/unsloth/blob/main/unsloth/models/loader.py).
  These provide alternative training paths. The direct TRL stack makes token masking,
  a fixed DPO reference and evidence collection explicit in this repository.
- [IFEval paper](https://arxiv.org/abs/2311.07911),
  [original scorer](https://github.com/google-research/google-research/tree/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval)
  and [lm-evaluation-harness task implementation](https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks/ifeval).
  Reuse the original scorer with a fixed subset and report prompt- and instruction-level scores.
- [Berkeley Function Calling Leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html).
  Its distinction between call correctness and executable outcomes informed the
  local rubric. BFCL scores require BFCL data and its official scoring protocol.
