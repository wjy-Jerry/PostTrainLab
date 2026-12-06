"""Run Google Research's original IFEval scorer on a fixed local-budget subset."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import sys

from .inference import Generator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--method", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--protocol", default="configs/ifeval.json", type=Path)
    args = parser.parse_args()
    config = json.loads(args.protocol.read_bytes())
    data = args.upstream / "instruction_following_eval" / "data" / "input_data.jsonl"
    if hashlib.sha256(data.read_bytes()).hexdigest() != config["data_sha256"]:
        raise ValueError("IFEval input data SHA256 mismatch")
    sys.path.insert(0, str(args.upstream.resolve()))
    from instruction_following_eval import evaluation_lib as official
    from langdetect import DetectorFactory

    DetectorFactory.seed = 0
    random.seed(17)
    def order(item):
        return hashlib.sha256(f"posttrainlab-ifeval-v1:{item.key}".encode()).digest()

    rows = sorted(official.read_prompt_list(data), key=order)[:config["count"]]
    generator = Generator(args.model, args.adapter)
    results = []
    for i in range(0, len(rows), 8):
        batch = rows[i:i + 8]
        output = generator.generate([[{"role": "user", "content": item.prompt}] for item in batch],
                                    config["max_new_tokens"])
        for item, response in zip(batch, output, strict=True):
            lookup = {item.prompt: response}
            strict = official.test_instruction_following_strict(item, lookup)
            loose = official.test_instruction_following_loose(item, lookup)
            results.append({"key": item.key, "strict": asdict(strict), "loose": asdict(loose)})
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / f"{args.method}.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in results), encoding="utf-8")
    scores = {}
    for mode in ("strict", "loose"):
        answers = [item[mode] for item in results]
        checks = [passed for item in answers for passed in item["follow_instruction_list"]]
        scores[mode] = {"prompt": [sum(item["follow_all_instructions"] for item in answers), len(answers)],
                        "instruction": [sum(checks), len(checks)]}
    report = {"method": args.method, "protocol": config, "keys": [item.key for item in rows], "scores": scores}
    (args.output / f"{args.method}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
