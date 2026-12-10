# Experiment evidence

Each directory records a completed CUDA run or evaluation. Files named
`report.json` contain the resolved configuration, provenance and measured
metrics. Training traces are stored in `metrics.jsonl`; PPO and GRPO also keep
`rollouts.jsonl`. The primary weights, optimizer states and policy RNG snapshots
are available in the prerelease checkpoint archive. Resource failures have an
explicit status in the summary and retain their diagnostic tail.

[Technical report](../../docs/online-report.md) ·
[Reproduction](../../docs/online-reproduce.md) ·
[Data and model cards](../../docs/online-cards.md)
