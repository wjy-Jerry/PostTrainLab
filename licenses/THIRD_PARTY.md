# Third-party notices

- Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct are Apache-2.0 upstream models.
  The release adapters are published under Apache-2.0 with the model card and
  license. This Git repository contains no base or merged weights.
  [Qwen model sources](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct).
- The Google Research Authors' IFEval prompts in the archived evaluation
  outputs retain their upstream Apache-2.0 terms. The local runner fetches
  the pinned scorer separately and checks the source dataset SHA-256.
  [Pinned upstream source and data](https://github.com/google-research/google-research/tree/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval).
- The project installs Transformers, PEFT, TRL, Datasets, Accelerate,
  bitsandbytes, PyTorch, lm-format-enforcer and optional scoring dependencies
  as separate upstream distributions. Their code is governed by each package's
  own license.

The [Apache-2.0 license text](Qwen2.5-APACHE-2.0.txt) covers the Apache-licensed
artifacts above. The PostTrainLab code is MIT and its independent synthetic
scenarios use CC0-1.0.

## v0.2 online experiments

- [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) and
  [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct)
  are Apache-2.0. The repository includes the license text.
- [Anthropic HH-RLHF](https://github.com/anthropics/hh-rlhf) is MIT.
  The repository includes the original copyright and license.
- [CyberAgent AdParaphrase-v2.0](https://huggingface.co/datasets/cyberagent/AdParaphrase-v2.0)
  is CC BY-NC-SA 4.0. The isolated Japanese research publishes aggregate
  metrics and keeps original text and fitted weights local.
