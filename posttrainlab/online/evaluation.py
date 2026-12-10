"""Greedy capability tests and held-out reward probes using frozen prompts."""
import statistics
from collections import Counter

import torch

from .ads import fact_checks
from .corpus import append_jsonl, verify
from .models import RewardModel, batch_tokens, generate, policy_for, prefix_for
from .reward import chunks
from .statistics import correlation, paired_bootstrap


@torch.no_grad()
def score_outputs(rows, completions, texts, tok, rm, device):
    scores = [None] * len(rows)
    if rm is not None:
        ids, mask = batch_tokens([row["prefix"] + completion for row, completion in
                                  zip(rows, completions, strict=True)], tok.pad_token_id, device)
        scores = rm(ids, mask).cpu().tolist()
    return [{"id": row["id"], "family": row.get("family", "helpfulness"), "text": text,
             "tokens": len(completion), "finish": "eos" if completion[-1] == tok.eos_token_id else "cap",
             "reward": reward, "success": verify(row, text) if "answer" in row else None,
             **({"expected": row["answer"]} if "answer" in row else {}),
             **({"fact_checks": fact_checks(text, row["facts"])} if "facts" in row else {})}
            for row, completion, text, reward in zip(rows, completions, texts, scores, strict=True)]


def evaluate(args, cfg, tok, preferences, tasks, device):
    policy = policy_for(args.model, device, adapter=args.adapter)
    rm = RewardModel(args.model, device, cfg["rm_width"]).load_head(args.reward, device) if args.reward else None
    tasks = [] if args.ad_prepared else [{**row, "prefix": prefix_for(tok, row["prompt"])} for row in tasks]
    results = {}
    for partition, rows in (("task", tasks), ("helpfulness", preferences)):
        if not rows:
            continue
        records = []
        for batch in chunks(rows, cfg.get("eval_batch", 8)):
            completions = generate(policy, tok, [row["prefix"] for row in batch], device,
                                   cfg["max_new_tokens"], sample=False)
            texts = tok.batch_decode(completions, skip_special_tokens=True)
            records.extend(score_outputs(batch, completions, texts, tok, rm, device))
        append_jsonl(args.output / f"{partition}.jsonl", records)
        breakdown = {}
        for family, n in Counter(row["family"] for row in records).items():
            subset = [row for row in records if row["family"] == family]
            breakdown[family] = {"n": n, "success": sum(row["success"] for row in subset)
                                 if partition == "task" else None}
        results[partition] = {"n": len(records), "by_family": breakdown,
                              "successful": sum(row["success"] for row in records) if partition == "task" else None,
                              "mean_tokens": statistics.mean(row["tokens"] for row in records),
                              "mean_reward": statistics.mean(row["reward"] for row in records) if rm else None,
                              "reward_length_pearson": correlation([row["reward"] for row in records],
                                  [row["tokens"] for row in records]) if rm else None}
        if any("fact_checks" in row for row in records):
            results[partition]["fact_pass"] = sum(all(row["fact_checks"].values()) for row in records)
    if args.label == "best-of-four":
        if rm is None:
            raise ValueError("Best-of-four probe requires --reward")
        bag = []
        for batch in chunks(tasks, 2):
            rows = [row for row in batch for _ in range(4)]
            completions = generate(policy, tok, [row["prefix"] for row in rows], device,
                                   cfg["max_new_tokens"], sample=True)
            records = score_outputs(rows, completions, tok.batch_decode(completions, skip_special_tokens=True),
                                    tok, rm, device)
            bag.extend(records)
        append_jsonl(args.output / "best-of-four.jsonl", bag)
        groups = list(chunks(bag, 4))
        top = [max(group, key=lambda row: row["reward"]) for group in groups]
        results["best_of_four"] = {"groups": len(groups), "rm_pick_accuracy": statistics.mean(r["success"] for r in top),
                                   "average_sample_accuracy": statistics.mean(r["success"] for r in bag),
                                   "oracle_accuracy": statistics.mean(any(r["success"] for r in g) for g in groups),
                                   "rm_pick_reward": statistics.mean(r["reward"] for r in top),
                                   "average_sample_reward": statistics.mean(r["reward"] for r in bag),
                                   "rm_pick_task_delta": paired_bootstrap(
                                       [row["success"] - statistics.mean(r["success"] for r in group)
                                        for row, group in zip(top, groups, strict=True)])}
    return {"results": results}
