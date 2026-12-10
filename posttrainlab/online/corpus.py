"""Pinned preference input and independently worded deterministic tasks."""
import gzip
import hashlib
import json
import random
import re
import statistics
from collections import Counter
from pathlib import Path

HH_REVISION = "c72f5cee8eb7b4d2ea5617657f4430d5e333af07"
SMOL_REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
HH_SHA256 = {
    "harmless-base-test.jsonl.gz": "ebfaaed21162a4de120ae85366075b34425e2a6303fac59b99555002f7016f03",
    "helpful-base-test.jsonl.gz": "8be3fc1a13b27901631696f2be6f184c799f1baeaf145f53ac5db24960adc37b",
    "helpful-base-train.jsonl.gz": "518a5bf288456fc9f3b7c980c54116fba0c52f274d3f4d344675d83e4058f6f4",
}


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False) + "\n",
                          encoding="utf-8")


def append_jsonl(path, rows):
    with Path(path).open("a", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, allow_nan=False, ensure_ascii=False) + "\n")


def message(role, content):
    return {"role": role, "content": content}


def parse_hh(transcript):
    fields = re.split(r"\n\n(Human|Assistant):[ \t]*", "\n\n" + transcript.lstrip("\n"))
    roles = {"Human": "user", "Assistant": "assistant"}
    if fields[0].strip():
        return []
    turns = [message(roles[role], text.strip()) for role, text in zip(fields[1::2], fields[2::2])]
    if not turns or any(not turn["content"] or turn["role"] != ("user" if i % 2 == 0 else "assistant")
                        for i, turn in enumerate(turns)):
        return []
    return turns


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def preference_splits(directory, tokenizer, limit, max_tokens):
    spec = {"test": ("helpful-base-test.jsonl.gz", limit["test"]),
            "transfer": ("harmless-base-test.jsonl.gz", limit["transfer"]),
            "train": ("helpful-base-train.jsonl.gz", limit["train"])}
    selected, seen, sources = {}, set(), {}
    for split, (filename, size) in spec.items():
        file = Path(directory) / filename
        sources[filename] = digest(file)
        if sources[filename] != HH_SHA256[filename]:
            raise ValueError(f"Anthropic source digest differs: {filename}")
        with gzip.open(file, "rt", encoding="utf-8") as fh:
            lines = list(fh)
        random.Random(801).shuffle(lines)
        rows = []
        for line in lines:
            raw = json.loads(line)
            good, bad = (parse_hh(raw[key]) for key in ("chosen", "rejected"))
            if (len(good) < 2 or not bad or good[-1]["role"] != "assistant"
                    or good[:-1] != bad[:-1] or good[-1] == bad[-1]):
                continue
            prompt = good[:-1]
            # Group on the opening request even if later turns differ.
            group = identity(" ".join(prompt[0]["content"].casefold().split()))
            if group in seen:
                continue
            prefix = tokenizer.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True)
            positive, negative = [tokenizer.encode(turn[-1]["content"], add_special_tokens=False)
                                  + [tokenizer.eos_token_id] for turn in (good, bad)]
            if len(prefix) + max(len(positive), len(negative)) > max_tokens:
                continue
            seen.add(group)
            rows.append({"id": identity(raw), "group": group, "prompt": prompt,
                         "chosen_ids": positive, "rejected_ids": negative, "prefix": prefix})
            if len(rows) == size:
                break
        if len(rows) != size:
            raise ValueError(f"Could only load {len(rows)} of {size} {split} pairs")
        selected[split] = rows
    return selected, {"revision": HH_REVISION, "source_sha256": sources,
                      "ids": {name: [{"id": row["id"], "group": row["group"]} for row in rows]
                              for name, rows in selected.items()}}


TASK_FAMILIES = ("math", "json", "tool")


def task_rows(split, count):
    if split not in {"train", "test"} or count < 3 or count % 3:
        raise ValueError("Use a train/test split and a positive multiple of three")
    start = 10 if split == "train" else 500
    rows = []
    for index in range(count // 3):
        number = start + index
        token = f"{'AB' if split == 'train' else 'ZX'}-{number}"
        left, right = index % 9, (index * 2 + 1) % 9 + index // 9
        if split == "train":
            questions = [f"Add {left} and {right}. Reply with only the integer.",
                         f'Return a JSON object containing the string "{token}" in key "code". No other keys.',
                         f'Output only the JSON call to tool "lookup" with arguments {{"id":{number}}}.']
            answers = [str(left + right), {"code": token}, {"tool": "lookup", "arguments": {"id": number}}]
        else:
            questions = [f"A jar has {left + 9} marbles, and I put in {right} more. How many are in it now? Digits only.",
                         f'The receiving parser accepts one field named "code". Serialize tracking ID {token} '
                         "as its string value. Output only the object.",
                         f'A museum record bears integer identifier {number}. Select "catalog" to look it up '
                         'or "summary" to list the archive. Output JSON with keys "tool" and "arguments"; '
                         'the lookup argument key is "record".']
            answers = [str(left + right + 9), {"code": token},
                       {"tool": "catalog", "arguments": {"record": number}}]
        for family, question, answer in zip(TASK_FAMILIES, questions, answers):
            rows.append({"id": f"{split}-{family}-{number}", "family": family,
                         "prompt": [message("user", question)], "answer": answer})
    if len({(row["family"], row["prompt"][0]["content"]) for row in rows}) < count:
        raise ValueError("Duplicate tasks; reduce count")
    return rows


def strict_object(items):
    result = dict(items)
    if len(items) != len(result):
        raise ValueError("Duplicate JSON keys")
    return result


def verify(row, text):
    expected = row["answer"]
    if isinstance(expected, str):
        return text.strip() == expected
    try:
        parsed = json.loads(text, object_pairs_hook=strict_object)
        # Canonical comparison preserves JSON types, e.g. 1 versus true or 1.0.
        return json.dumps(parsed, sort_keys=True) == json.dumps(expected, sort_keys=True)
    except (ValueError, TypeError, RecursionError):
        return False


def audit_legacy(root):
    from posttrainlab.data import preference_rows, read_split
    from posttrainlab.protocol import valid, wire_schema

    root = Path(root)
    splits = {}
    for split in ("train", "validation", "test"):
        rows = read_split(root / "data", split)
        pairs = list(preference_rows(rows))
        kinds = {row["id"]: row["kind"] for row in rows}
        schemas = {row["id"]: wire_schema(row["tools"]) for row in rows}
        quality = {}
        for reason in sorted({pair["reason"] for pair in pairs}):
            subset = [pair for pair in pairs if pair["reason"] == reason]
            quality[reason] = {
                "n": len(subset),
                "schema_invalid_rejected": sum(
                    not valid(json.loads(pair["rejected"][0]["content"]), schemas[pair["scenario_id"]])
                    for pair in subset),
                "mean_rejected_minus_chosen_chars": statistics.mean(
                    len(pair["rejected"][0]["content"]) - len(pair["chosen"][0]["content"]) for pair in subset),
            }
        splits[split] = {"cases": dict(Counter(kinds.values())),
                         "pairs_by_kind": dict(Counter(kinds[p["scenario_id"]] for p in pairs)),
                         "negative_reasons": dict(Counter(p["reason"] for p in pairs)), "negative_quality": quality}
    traces = {}
    for method in ("sft", "dpo"):
        path = root / "experiments" / "tool-eval" / f"{method}.jsonl"
        traces[method] = {row["id"]: row for row in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
    from .statistics import paired_bootstrap
    paired = [{"id": key, "family": row["family"], "kind": row["kind"],
               "sft": row["task_success"], "dpo": traces["dpo"][key]["task_success"],
               "dpo_failure": traces["dpo"][key]["failure"]}
              for key, row in traces["sft"].items()]
    by_kind = {}
    for kind in sorted({row["kind"] for row in paired}):
        subset = [row for row in paired if row["kind"] == kind]
        by_kind[kind] = {"n": len(subset), "sft_success": sum(row["sft"] for row in subset),
                         "dpo_success": sum(row["dpo"] for row in subset)}
    families = sorted({row["family"] for row in paired})
    family_deltas = [sum(row["dpo"] - row["sft"] for row in paired if row["family"] == fam)
                     / sum(row["family"] == fam for row in paired) for fam in families]
    metrics = json.loads((root / "experiments/training/dpo/metrics-step-40.json").read_text(encoding="utf-8"))
    checkpoints = {item["step"]: {key: value for key, value in item.items() if key.startswith("eval_rewards/")}
                   for item in metrics["log_history"] if "eval_rewards/margins" in item}
    return {"splits": splits, "by_kind": by_kind, "paired_rows": paired,
            "historical_beta": metrics["config"]["beta"], "historical_validation_rewards": checkpoints,
            "dpo_minus_sft_case_bootstrap": paired_bootstrap([r["dpo"] - r["sft"] for r in paired]),
            "dpo_minus_sft_family_bootstrap": paired_bootstrap(family_deltas)}
