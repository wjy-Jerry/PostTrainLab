"""Authorized ad-copy exports and the isolated Japanese preference protocol."""
import json
import re
import unicodedata
from pathlib import Path

from .corpus import append_jsonl, digest, identity, message, write_json

JP_REVISION = "354efd4ee212a1a6a48661338bda13dfe4e0bf84"


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def fact_checks(text, facts):
    content = normalize(text)
    numbers = re.findall(r"\d+(?:[.,]\d+)*%?", content)
    allowed = set(re.findall(r"\d+(?:[.,]\d+)*%?", normalize(json.dumps(facts["allowed"], ensure_ascii=False))))
    return {"required": all(normalize(v) in content for v in facts.get("required_literals", [])),
            "forbidden": not any(normalize(v) in content for v in facts.get("forbidden_literals", [])),
            "numeric_claims": set(numbers) <= allowed}


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def publish_prepared(output, splits, card):
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in splits.items():
        if rows:
            append_jsonl(output / f"{name}.jsonl", rows)
    write_json(output / "manifest.json", {**card, "counts": {name: len(rows) for name, rows in splits.items()},
                                          "hashes": {name: digest(output / f"{name}.jsonl")
                                                     for name, rows in splits.items() if rows}})


def prepare(manifest, output):
    """Join an approved human-label export to its frozen AdCreativeForge product manifest."""
    manifest = Path(manifest)
    source = json.loads(manifest.read_text(encoding="utf-8"))
    license_id = source["copy_license"].strip()
    permission = source["training_permission_reference"].strip()
    if source["language"] not in {"zh", "en"} or not license_id or not permission:
        raise ValueError("A Chinese or English copy export with training rights is required")
    catalog = manifest.parent / source["catalog"]
    labels = manifest.parent / source["labels"]
    if digest(catalog) != source["catalog_sha256"] or digest(labels) != source["labels_sha256"]:
        raise ValueError("Catalog or labels digest differs from the export manifest")
    products = {row["product_id"]: row for row in read_rows(catalog)}
    splits = {"train": [], "test": []}
    owners, ids = {}, set()
    consumed = []
    candidates = read_rows(labels)
    for row in candidates:
        sku = row["product_id"]
        if row["split"] not in {"train", "test"} or row["provenance"] != "human" or row["language"] != source["language"]:
            raise ValueError("Wrong operating partition, label provenance or language")
        if (type(row["votes"]) is not int or type(row["judges"]) is not int
                or not 2 <= row["votes"] <= row["judges"] or 2 * row["votes"] <= row["judges"]):
            raise ValueError("Human labels require an independent majority of at least two votes")
        product = products[sku]
        chosen, rejected = row["chosen"].strip(), row["rejected"].strip()
        if product["split"] != row["split"] or not chosen or not rejected or normalize(chosen) == normalize(rejected):
            raise ValueError("Unusable pair or split disagrees with frozen catalog")
        group = product.get("group_id") or sku
        brief = row["brief"].strip()
        if not brief:
            raise ValueError("Ad brief is empty")
        facts = {"allowed": product["facts"], "required_literals": row.get("required_literals", []),
                 "forbidden_literals": row.get("forbidden_literals", [])}
        if not all(isinstance(v, str) and v.strip() for key in ("required_literals", "forbidden_literals")
                   for v in facts[key]):
            raise ValueError("Fact-check literals must be nonempty strings")
        if not all(fact_checks(chosen, facts).values()):
            raise ValueError("Accepted copy fails the frozen product facts")
        for key in (("product", group), ("normalized", normalize(brief)), ("normalized", normalize(chosen)),
                    ("normalized", normalize(rejected))):
            if owners.setdefault(key, row["split"]) != row["split"]:
                raise ValueError(f"Cross-split product or text leakage: {row['id']}")
        if row["id"] in ids:
            raise ValueError("Duplicate pair ID")
        ids.add(row["id"])
        directive = ("Write advertising copy using only the listed product facts."
                     if source["language"] == "en" else "只根据列出的商品事实撰写广告文案。")
        prompt = [message("system", directive),
                  message("user", brief + "\n" + json.dumps(facts["allowed"], ensure_ascii=False, sort_keys=True))]
        splits[row["split"]].append({"id": row["id"], "group": group, "prompt": prompt,
                                     "chosen": chosen, "rejected": rejected, "facts": facts})
        consumed.append(sku)
    if not all(splits.values()) or len(set(consumed)) < 2:
        raise ValueError("Independent train and test products are required")
    publish_prepared(output, splits, {"domain": "adcreativeforge-copy", "license": license_id,
                                     "language": source["language"], "permission_reference": permission,
                                     "catalog_sha256": source["catalog_sha256"],
                                     "labels_sha256": source["labels_sha256"]})


def encode_prepared(directory, tokenizer, max_tokens):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["domain"] not in {"adcreativeforge-copy", "japanese-adparaphrase-local"}:
        raise ValueError("Unknown prepared ad data domain")
    splits = {}
    for name, checksum in manifest["hashes"].items():
        path = directory / f"{name}.jsonl"
        if digest(path) != checksum:
            raise ValueError("Prepared ad data checksum mismatch")
        rows = []
        for row in read_rows(path):
            prefix = tokenizer.apply_chat_template(row["prompt"], tokenize=True, add_generation_prompt=True)
            positive, negative = [tokenizer.encode(row[key], add_special_tokens=False) + [tokenizer.eos_token_id]
                                  for key in ("chosen", "rejected")]
            if len(prefix) + max(len(positive), len(negative)) <= max_tokens:
                rows.append({**row, "prefix": prefix, "chosen_ids": positive, "rejected_ids": negative})
        if not rows:
            raise ValueError(f"All ad pairs exceeded the length budget in {name}")
        splits[name] = rows
    if not {"train", "test"}.issubset(splits):
        raise ValueError("Missing train or independent test data")
    return splits, {**manifest, "encoded_counts": {name: len(rows) for name, rows in splits.items()}}
def prepare_japanese(directory, output):
    """Filter public human votes for local noncommercial paraphrase research."""
    import pyarrow.parquet as pq

    directory = Path(directory)
    selected, source_hashes, seen = {}, {}, {}
    for name, limit in (("test", 96), ("validation", 96), ("train", 384)):
        source = directory / f"{'valid' if name == 'validation' else name}.parquet"
        source_hashes[source.name] = digest(source)
        eligible = []
        for row in pq.read_table(source).to_pylist():
            a, b = row["count.preference_ad1"], row["count.preference_ad2"]
            if max(a, b) < 6 or abs(a - b) < 3:
                continue
            source_text = row["input_ad"].strip()
            first, second = row["generated_ad1"].strip(), row["generated_ad2"].strip()
            if len({normalize(source_text), normalize(first), normalize(second)}) != 3:
                continue
            eligible.append((row, source_text, first, second))
        chosen = []
        for row, source_text, first, second in sorted(eligible, key=lambda item: identity(
                [name, item[0]["id"], item[0]["source_input_ad"]])):
            keys = [("group", row["source_input_ad"]), *(("text", normalize(v)) for v in (source_text, first, second))]
            if any(key in seen for key in keys):
                continue
            seen.update(dict.fromkeys(keys, name))
            a, b = row["count.preference_ad1"], row["count.preference_ad2"]
            winner, loser = (first, second) if a > b else (second, first)
            chosen.append({"id": identity([name, row["id"]]), "group": identity(row["source_input_ad"]),
                           "chosen": winner, "rejected": loser, "preference_votes": [max(a, b), min(a, b)],
                           "prompt": [message("user", "次の広告文を日本語で言い換えてください。\n" + source_text)]})
            if len(chosen) == limit:
                break
        if not chosen:
            raise ValueError(f"No high-agreement Japanese rows in {name}")
        selected[name] = chosen
    publish_prepared(output, selected, {"domain": "japanese-adparaphrase-local", "language": "ja",
                                       "license": "CC-BY-NC-SA-4.0", "source_revision": JP_REVISION,
                                       "source_sha256": source_hashes, "usage": "local noncommercial research",
                                       "label_rule": "at least six votes for winner and margin of three"})
