# PostTrainLab v0.2.0-rc.1

This prerelease adds actual WSL2 CUDA experiments for Bradley–Terry human
preference reward modeling, PPO and verifier-driven GRPO on a single RTX 4060
Laptop. The primary checkpoint and optimizer archive contains measured weights
and state. The evidence archive contains raw rollouts, held-out generations,
paired comparisons, runtime metadata, cards and the technical report.

- [Technical report](docs/online-report.md)
- [Reproduction commands](docs/online-reproduce.md)
- [Model and data cards](docs/online-cards.md)
- [Historical v0.1.0-rc.1 release](https://github.com/wjy-Jerry/PostTrainLab/releases/tag/v0.1.0-rc.1)

The controlled evaluation covers 36 synthetic math, JSON and tool-action cases
and 96 independent helpfulness prompts. It supports local comparisons under the
frozen protocol. It provides limited evidence about production capability.
See the report for uncertainty, single-GPU DeepSpeed coverage and the separate
noncommercial Japanese preference study.
