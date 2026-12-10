# Source-level interview questions

1. **Reward modeling** — In `online/objectives.py`, derive the Bradley–Terry
   gradient with respect to each score. Why does adding the same constant to
   both leave the likelihood invariant? Explain the difference between
   a fitted reward margin, an explicit target margin, and calibrated quality.
2. **DPO** — In `online/training.py`, trace the order of paired examples and the
   completion-token sum. What changes when beta changes at fixed learning rate?
   Explain why nearly perfect pair rankings on easy negatives can coexist with
   lower held-out agent success.
3. **PPO** — Locate the four roles in `online/training.py` and the exact position
   of the value estimate in `online/models.py`. Why must generation and the
   recomputed behavior log-probability describe the same stochastic distribution?
   Derive GAE over a padded completion and identify the terminal reward.
4. **RLHF** — Contrast the old policy snapshot in a PPO rollout with the frozen
   SFT reference. Identify the two KL diagnostics and explain how clipping the
   likelihood ratio changes the optimization. Which outcome would demonstrate
   reward improvement without a task gain?
5. **GRPO and RLVR** — In `group_advantages`, compute the advantages for
   rewards `[1, 0, 0, 1]` and then `[1, 1, 1, 1]`. Explain where gradient can
   still originate in a constant-reward group when reference KL is enabled.
   Describe the practical trade-off of greater group size under an 8 GB limit.
6. **Deterministic tool evaluation** — Walk through `online/corpus.py` for
   duplicate JSON keys, a floating-point identifier, and a valid call to the
   incorrect tool. Which checks rely on the explicit fixture and which enforce
   representation? Discuss independent templates and paired bootstrapping.
7. **DeepSpeed** — In `online/resources.py`, identify which states Stage 2 and
   Stage 3 partition and where the CPU offload config applies. Why gather
   ZeRO-3 parameter shards before measuring a parameter update? Predict how a
   single rank and PCIe transfers affect this benchmark.
8. **PEFT and memory** — Trace the value head gradient and the frozen reference.
   Which memory categories are reduced by LoRA, gradient accumulation,
   checkpointing, and BF16? How do allocator peak and process RSS differ?
9. **Advertising** — Explain how product-based splits and majority votes in
   `online/ads.py` constrain claims. Why does a Japanese paraphrase preference
   result provide limited evidence for grounded Chinese and English advertising?

# Résumé language

- **EN** — Built a reproducible single-GPU LLM post-training lab on WSL2 and RTX
  4060, with human-preference Bradley–Terry reward training, token-masked PPO,
  verifier-driven GRPO, shared SFT/DPO baselines and paired held-out evaluation.
  Preserved raw rollouts, optimizer states and parameter-change evidence.
- **中文** — 在 WSL2 与 RTX 4060 单卡上实现可复现的大模型后训练平台，完成
  Bradley–Terry 人类偏好奖励建模、带 token mask 的 PPO、确定性验证驱动的
  GRPO 和共享 SFT/DPO 基线，保留训练轨迹、优化器状态及独立评估证据。
