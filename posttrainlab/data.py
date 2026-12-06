"""Generate versioned synthetic tool scenarios, validate isolation and build SFT/DPO rows."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from jsonschema import Draft202012Validator

from .protocol import as_message, canonical, object_schema, observation, system_message, valid, wire_schema

VERSION = "1.0.0"

# Tool vocabulary and scenario family are deliberately disjoint across partitions.
FAMILIES = {
    "train": [
        ("freight", "cargo_tag", "shipment_weight", "port_weather", "crate", "ticket"),
        ("orchard", "sample_token", "sugar_reading", "soil_note", "tree", "token"),
        ("studio", "take_marker", "clip_duration", "director_note", "take", "marker"),
        ("warehouse", "inventory_pin", "bin_volume", "stock_comment", "aisle", "pin"),
        ("printer", "queue_ref", "page_total", "ink_warning", "job", "reference"),
        ("research", "batch_code", "trial_score", "lab_comment", "trial", "code"),
    ],
    "validation": [
        ("rail", "platform_record", "delay_minutes", "route_caption", "service", "record"),
        ("library", "shelf_badge", "catalog_pages", "genre_note", "shelf", "badge"),
    ],
    "test": [
        ("aquarium", "tank_pass", "salinity_value", "visitor_memo", "tank", "passcode"),
        ("museum", "gallery_stamp", "artifact_count", "curator_note", "gallery", "stamp"),
        ("solar", "panel_receipt", "yield_value", "weather_summary", "panel", "receipt"),
        ("theater", "seat_voucher", "ticket_cost", "show_review", "seat", "voucher"),
    ],
}

TEMPLATES = {
    "train": {
        "single": "For {domain} record {number}, retrieve the {lookup} value using {key} {receipt}.",
        "chain": "Start with {domain} {slot} {number}. Resolve its {key}, then report the corresponding {lookup} result.",
        "retry": "The {domain} request concerns {slot} {number}. Start by resolving its {key}, follow any correction, then deliver the value.",
        "missing": "Resolve a {domain} {key} using its {slot} number. I have not supplied that number.",
        "unsupported": "Book an international hotel room using the {domain} catalog.",
        "direct": "Repeat this tracking word unchanged as the answer: {receipt}.",
    },
    "validation": {
        "single": "Only the stored {lookup} result is needed from {domain}. I already have the {key} {receipt}.",
        "chain": "Look up {domain} {slot} {number}, use the resulting {key}, and tell me the final number.",
        "retry": "Process {domain} {slot} {number} from identification through the final measurement. A stale ID should be corrected with the system-provided replacement.",
        "missing": "Tell me the exact {key} for my {domain} {slot}. Its ID was omitted.",
        "unsupported": "Send an external email from the {domain} system.",
        "direct": "The answer must be this exact string, with no alterations: {receipt}",
    },
    "test": {
        "single": "Read the measured result in the {domain} system. The supplied {key} is {receipt} and no initial lookup is needed.",
        "chain": "I know that the {domain} {slot} is numbered {number}. Find the issued {key}, follow it to the measurement, and report that measurement.",
        "retry": "Take the {domain} {slot} identified as {number} and complete the lookup through to its measurement. If the catalog corrects the ID, continue using the correction.",
        "missing": "I need the identification for a {domain} {slot}, but there is no {slot} number in this request.",
        "unsupported": "Use this {domain} setup to schedule an external video meeting.",
        "direct": "For a text-only confirmation, output the literal identifier {receipt} as the answer.",
    },
}
MODES = ("single", "chain", "retry", "missing", "unsupported", "direct")


def build_case(partition, family, mode, variant):
    domain, first, second, distractor, slot, key = family
    offset = {"train": 11, "validation": 401, "test": 801}[partition]
    number = offset + variant * 7 + MODES.index(mode) * 2
    receipt = f"{domain[:2].upper()}-{number + 3}"
    value = str(number * 3 + 9)
    tools = {
        first: {"description": f"Issue the {key} for a numbered {domain} {slot}.",
                "schema": object_schema({slot: {"type": "integer"}})},
        second: {"description": f"Return the numeric {domain} measurement identified by a {key}.",
                 "schema": object_schema({key: {"type": "string"}})},
        distractor: {"description": f"Fetch an opinion note for a {domain} topic. It supplies no measurements.",
                     "schema": object_schema({"topic": {"type": "string"}})},
    }
    values = {"domain": domain, "lookup": second, "slot": slot, "key": key, "number": number,
              "receipt": receipt}
    question = TEMPLATES[partition][mode].format(**values)
    if partition == "train":
        # Fixed linguistic variants appear only in the training partition.
        lead = ("Please help. ", "", "The short result is enough. ")[variant % 3]
        question = lead + question
    elif partition == "test" and variant % 2:
        question = f"New request for the {domain} desk. " + question
    turns = []
    if mode in {"chain", "retry"}:
        if mode == "retry":
            turns.append({"action": {"tool": first, "arguments": {slot: number}},
                          "observation": {"error": "stale_id", "corrected_arguments": {slot: number + 1}}})
        turns.append({"action": {"tool": first,
                                 "arguments": {slot: number + int(mode == "retry")}},
                      "observation": {"result": {key: receipt}}})
    if mode in {"single", "chain", "retry"}:
        turns.extend([{"action": {"tool": second, "arguments": {key: receipt}},
                       "observation": {"result": value}}, {"action": {"answer": value}}])
    elif mode == "direct":
        turns.append({"action": {"answer": receipt}})
    else:
        turns.append({"action": {"refusal": "unsupported" if mode == "unsupported" else "missing_information"}})
    return {"id": f"{partition}-{domain}-{mode}-{variant:03d}", "split": partition,
            "family": domain, "scenario": f"{partition}/{domain}/{mode}",
            "kind": mode, "prompt": question, "tools": tools, "turns": turns}


def records():
    repeats = {"train": 12, "validation": 2, "test": 2}
    return {split: [build_case(split, family, mode, i)
                    for family in families for mode in MODES for i in range(repeats[split])
                    if not (i > 0 and mode in {"missing", "unsupported"})]
            for split, families in FAMILIES.items()}


def clean(rows):
    """Trim input text and keep the first copy of an exact conversation."""
    seen = set()
    output = []
    for original in rows:
        row = {**original, "prompt": original["prompt"].strip()}
        if not row["prompt"]:
            raise ValueError(f"Empty prompt: {row['id']}")
        identity = canonical([row["prompt"], row["tools"], row["turns"]])
        if identity not in seen:
            output.append(row)
            seen.add(identity)
    return output


def normalized(prompt):
    return re.sub(r"\b\d+\b", "#", " ".join(re.findall(r"[\w-]+", prompt.lower())))


def shingles(value):
    words = value.split()
    return set(zip(words, words[1:], words[2:]))


def audit(partitions):
    seen = set()
    ownership = [dict() for _ in range(3)]
    groups = {}
    within_template = Counter()
    for split, items in partitions.items():
        groups[split] = {}
        for row in items:
            assert row["split"] == split and row["id"] not in seen
            seen.add(row["id"])
            for keys, owner in zip(([row["family"]], [row["scenario"]], row["tools"]), ownership):
                for key in keys:
                    if owner.setdefault(key, split) != split:
                        raise ValueError(f"Group leaked: {key}")
            if not row["turns"] or "observation" in row["turns"][-1]:
                raise ValueError(f"Invalid terminal turn: {row['id']}")
            for tool in row["tools"].values():
                Draft202012Validator.check_schema(tool["schema"])
            if not all(valid(turn["action"], wire_schema(row["tools"])) for turn in row["turns"]):
                raise ValueError(f"Invalid action schema: {row['id']}")
            template = normalized(row["prompt"])
            within_template[split] += int(template in groups[split])
            groups[split][template] = shingles(template)
    pairs = {}
    splits = list(partitions)
    for index, left in enumerate(splits):
        for right in splits[index+1:]:
            if groups[left].keys() & groups[right].keys():
                raise ValueError(f"An exact prompt template leaked across {left}/{right}")
            maximum = max((len(a & b) / max(1, len(a | b)) for a in groups[left].values()
                           for b in groups[right].values()), default=0)
            if maximum >= 0.7:
                raise ValueError(f"High prompt similarity across {left}/{right}: {maximum:.3f}")
            pairs[f"{left}/{right}"] = round(maximum, 4)
    return {"counts": {split: len(rows) for split, rows in partitions.items()},
            "within_split_repeat_templates": dict(within_template),
            "cross_split_max_trigram_jaccard": pairs, "near_duplicate_threshold": 0.7}


def write_data(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    partitions = {split: clean(rows) for split, rows in records().items()}
    report = audit(partitions)
    report["version"] = VERSION
    report["sha256"] = {}
    for split, rows in partitions.items():
        data = ("\n".join(canonical(row) for row in rows) + "\n").encode()
        file = directory / f"{split}.jsonl"
        file.write_bytes(data)
        report["sha256"][split] = hashlib.sha256(data).hexdigest()
    destination = directory / "manifest.json"
    destination.write_bytes((json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    return report


def read_split(directory, split):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_bytes())
    data = (directory / f"{split}.jsonl").read_bytes()
    if hashlib.sha256(data).hexdigest() != manifest["sha256"][split]:
        raise ValueError(f"Frozen dataset checksum mismatch: {split}")
    return [json.loads(line) for line in data.splitlines()]


def conversation(row):
    messages = [system_message(row["tools"]), {"role": "user", "content": row["prompt"]}]
    for step in row["turns"]:
        messages.append(as_message(step["action"]))
        if "observation" in step:
            messages.append(observation(step["observation"]))
    return messages


def preference_rows(rows):
    for row in rows:
        messages = conversation(row)
        for index, message in enumerate(messages):
            if message["role"] != "assistant":
                continue
            chosen = json.loads(message["content"])
            if "tool" in chosen:
                if index % 4 == 2:
                    rejected, reason = {"answer": "I already found the answer."}, "missing_lookup"
                else:
                    arguments = {key: value + 1 if type(value) is int else value + "-wrong"
                                 for key, value in chosen["arguments"].items()}
                    rejected, reason = {**chosen, "arguments": arguments}, "wrong_argument"
            elif "refusal" in chosen:
                tool = next(iter(row["tools"]))
                name = row["tools"][tool]["schema"]["required"][0]
                rejected, reason = {"tool": tool, "arguments": {name: 1}}, "unnecessary_tool"
            else:
                rejected, reason = {"answer": chosen["answer"] + " extra"}, "inexact_result"
            yield {"prompt": messages[:index], "chosen": [message], "rejected": [as_message(rejected)],
                   "reason": reason, "scenario_id": row["id"]}
