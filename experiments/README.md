# Experiment artifacts

This directory contains the measured records referenced by the experiment report.
JSONL files preserve each model generation and the per-case score. Training records
retain step history, model and dataset fingerprints, and CUDA memory measurements.
The archive includes errors and unsuccessful model outputs.

- `training/` contains Trainer metrics and console logs, including the original
  stop-and-resume segments. Absolute scratch paths in console logs are shortened.
- `tool-eval/` contains per-method summaries and full model outputs on the frozen
  synthetic test.
- `ifeval/` contains scores produced by the upstream scorer on the pinned subset.
- `integration/` contains health snapshots, gateway measurements and Agent audit
  events. Service files include no credentials or policy secrets.
- `export/` contains conversion logs and artifact checksums. Model weights are
  kept outside Git and adapter weights ship through the Release.

Measurements cover this one device, software stack, dataset and generation budget.
Model quality and latency can change under another tokenizer revision, kernel or
hardware configuration.
