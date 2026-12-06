"""Compare warm single-request latency and throughput through ModelServe."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
from time import perf_counter

from modelserve.sdk import ModelServe

PROMPTS = [
    "List six small planets or moons and give one fact about each.",
    "Explain why caches are useful in three short paragraphs.",
    "Write exactly eight numbered lines about storing books in a library.",
    "Describe how to test a command-line tool and give five examples.",
]


def request(client, model, prompt):
    start = perf_counter()
    first = None
    response = []
    counters = None
    for chunk in client.stream(model, [{"role": "user", "content": prompt}],
                               max_tokens=64, temperature=0, stream_options={"include_usage": True}):
        if chunk.get("usage"):
            counters = chunk["usage"]
        for choice in chunk.get("choices", []):
            content = choice["delta"].get("content")
            if content:
                first = first or perf_counter()
                response.append(content)
    elapsed = perf_counter() - start
    if first is None or counters is None:
        raise RuntimeError("Expected generated text and backend token usage")
    return {"prompt": prompt, "text": "".join(response), "usage": counters,
            "first_text_ms": (first - start) * 1000, "end_to_end_ms": elapsed * 1000,
            "output_tokens_per_second": counters["completion_tokens"] / elapsed,
            "content_chunks": len(response)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18190")
    parser.add_argument("--model", default="posttrain-local")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"], text=True,
    ).strip()
    with ModelServe(args.url) as client:
        request(client, args.model, "Describe a fruit in a short sentence.")
        runs = [request(client, args.model, prompt) for _ in range(3) for prompt in PROMPTS]
    report = {"model": args.model, "max_tokens": 64, "concurrency": 1,
              "gpu_idle_used_and_total_mib": [int(value) for value in gpu.split(",")],
              "trials": runs,
              "medians": {key: round(statistics.median(run[key] for run in runs), 3) for key in
                          ("first_text_ms", "end_to_end_ms", "output_tokens_per_second", "content_chunks")}}
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["medians"], indent=2))


if __name__ == "__main__":
    main()
