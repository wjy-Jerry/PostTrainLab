# PostTrainLab v0.2.0-rc.1

This prerelease adds actual WSL2 CUDA experiments for Bradley–Terry human
preference reward modeling, PPO and verifier-driven GRPO on a single RTX 4060
Laptop. The primary checkpoint and optimizer archive contains measured weights
and state. The evidence archive contains raw rollouts, held-out generations,
paired comparisons, runtime metadata, cards and the technical report.

- [Technical report](https://github.com/wjy-Jerry/PostTrainLab/blob/v0.2.0-rc.1/docs/online-report.md)
- [Reproduction commands](https://github.com/wjy-Jerry/PostTrainLab/blob/v0.2.0-rc.1/docs/online-reproduce.md)
- [Model and data cards](https://github.com/wjy-Jerry/PostTrainLab/blob/v0.2.0-rc.1/docs/online-cards.md)
- [Historical v0.1.0-rc.1 release](https://github.com/wjy-Jerry/PostTrainLab/releases/tag/v0.1.0-rc.1)

The reward model scored 66/96 on held-out helpfulness pairs. On the controlled
36-case verifier suite, the original 135M base passed 3, SFT passed 1, PPO
passed 5, and primary GRPO passed 1. The two-candidate GRPO ablation passed 5.
Evaluation also covered 96 independent helpfulness prompts. It supports local comparisons under the
frozen protocol. It provides limited evidence about production capability.
See the report for uncertainty, single-GPU DeepSpeed coverage and the separate
noncommercial Japanese preference study.
