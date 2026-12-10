"""Metrics shared by the legacy audit and the new independent evaluation."""
import json
import math
import random
import statistics
from pathlib import Path


def paired_bootstrap(differences, seed=17, samples=4000):
    if not differences or samples < 2:
        raise ValueError("Need paired differences and at least two replicates")
    rng = random.Random(seed)
    estimates = sorted(statistics.mean(rng.choices(differences, k=len(differences))) for _ in range(samples))
    return {"delta": statistics.mean(differences),
            "ci95": [estimates[int((samples - 1) * q)] for q in (0.025, 0.975)],
            "n": len(differences), "replicates": samples, "seed": seed}


def correlation(x, y):
    try:
        return statistics.correlation(x, y)
    except statistics.StatisticsError:
        return None


def preference_metrics(rows):
    margins = [row["chosen_reward"] - row["rejected_reward"] for row in rows]
    length_deltas = [row["chosen_tokens"] - row["rejected_tokens"] for row in rows]
    wins = [float(m > 0) + 0.5 * float(m == 0) for m in margins]
    buckets = {}
    for label, group in (("shorter", [w for w, d in zip(wins, length_deltas) if d < 0]),
                         ("same", [w for w, d in zip(wins, length_deltas) if d == 0]),
                         ("longer", [w for w, d in zip(wins, length_deltas) if d > 0])):
        buckets[label] = {"n": len(group), "accuracy": statistics.mean(group) if group else None}
    return {"n": len(rows), "accuracy": statistics.mean(wins), "margin": statistics.mean(margins),
            "bradley_terry_loss": statistics.mean(max(-m, 0) + math.log1p(math.exp(-abs(m))) for m in margins),
            "length_margin_pearson": correlation(length_deltas, margins), "accuracy_by_length": buckets}


def read_index(file):
    rows = [json.loads(line) for line in Path(file).read_text(encoding="utf-8").splitlines()]
    result = {row["id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate evaluation IDs in {file}")
    return result


def compare(baseline, candidate):
    base, new = read_index(baseline), read_index(candidate)
    if not base or base.keys() != new.keys():
        raise ValueError("Evaluation requires identical IDs and nonempty samples")
    keys = sorted(base)
    if any(base[k]["family"] != new[k]["family"] for k in keys):
        raise ValueError("Evaluation families disagree")
    result = {}
    for metric in ("success", "reward", "tokens"):
        if all(base[k][metric] is not None and new[k][metric] is not None for k in keys):
            result[metric] = paired_bootstrap([new[k][metric] - base[k][metric] for k in keys])
    if "success" in result:
        result["changed"] = [{"id": k, "baseline": base[k]["success"], "candidate": new[k]["success"]}
                             for k in keys if base[k]["success"] != new[k]["success"]]
    return result
