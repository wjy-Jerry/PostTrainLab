"""Measure wire validity, decision accuracy and completed tool trajectories."""
import hashlib
import json
from collections import Counter
from pathlib import Path

from .data import read_split
from .protocol import Scenario, canonical, observation, parse, system_message, valid, wire_schema

FEW_SHOT = (
    "\nExamples from a separate fictional catalog. Available tool names and their parameter keys come from the "
    'current catalog. User: obtain a color by palette, palette number 7. '
    'Assistant: {"arguments":{"palette":7},"tool":"palette_label"}. '
    'Tool observation: {"result":{"label":"P-7"}}. '
    'Assistant: {"arguments":{"label":"P-7"},"tool":"palette_color"}. '
    'Tool observation: {"result":"red"}. Assistant: {"answer":"red"}. '
    'If a required palette number is absent: {"refusal":"missing_information"}. '
    'If the user asks to repeat ZX verbatim: {"answer":"ZX"}.'
)


class CaseResult:
    def __init__(self, case, method, max_turns):
        self.case = case
        self.schema = wire_schema(case["tools"])
        self.scenario = Scenario(case)
        self.history = [system_message(case["tools"]), {"role": "user", "content": case["prompt"]}]
        if method == "few-shot":
            self.history[0]["content"] += FEW_SHOT
        self.max_turns = max_turns
        self.trace = []
        self.error = None

    @property
    def ended(self):
        return self.scenario.finished or self.error is not None

    def score_turn(self, text):
        step = self.case["turns"][self.scenario.index]
        want = step["action"]
        score = {"raw": text, "expected": want, "valid_json": False, "schema": False, "exact": False}
        self.trace.append(score)
        try:
            action = parse(text)
            score["parsed"] = action
            score["valid_json"] = True
            score["schema"] = valid(action, self.schema)
            score["exact"] = canonical(action) == canonical(want)
            if isinstance(action, dict):
                score["tool_called"] = "tool" in action
                if "tool" in want:
                    score["tool_selected"] = action.get("tool") == want["tool"]
                    score["arguments_correct"] = (score["tool_selected"] and
                                                  canonical(action.get("arguments")) == canonical(want["arguments"]))
                if "refusal" in want:
                    score["refusal_correct"] = score["exact"]
            result = self.scenario.execute(action)
        except ValueError as exc:
            self.error = str(exc)
            return
        if result is not None:
            score["tool_executed"] = True
            score["observation"] = result
            self.history.extend([{"role": "assistant", "content": text}, observation(result)])
        if len(self.trace) >= self.max_turns and not self.ended:
            self.error = "Turn budget exhausted"

    def result(self):
        return {"id": self.case["id"], "kind": self.case["kind"], "family": self.case["family"],
                "prompt": self.case["prompt"], "turns": self.trace,
                "task_success": self.scenario.finished, "failure": self.error}


def summarize(rows):
    """First-turn wire scores use all cases. End-to-end scores require terminal success."""
    first = [row["turns"][0] for row in rows]
    all_turns = [turn for row in rows for turn in row["turns"]]
    calling = [turn for turn in first if "tool" in turn["expected"]]
    noncalling = [turn for turn in first if "tool" not in turn["expected"]]
    refusals = [turn for turn in first if "refusal" in turn["expected"]]
    multi = [row for row in rows if row["kind"] in {"chain", "retry"}]
    by_kind = {}
    for kind in sorted({row["kind"] for row in rows}):
        subset = [row for row in rows if row["kind"] == kind]
        by_kind[kind] = {"success": sum(row["task_success"] for row in subset), "cases": len(subset)}

    def ratio(items, key):
        return {"numerator": sum(bool(item.get(key)) for item in items), "denominator": len(items)}

    return {
        "json_validity": ratio(first, "valid_json"), "schema_compliance": ratio(first, "schema"),
        "first_action_exact_match": ratio(first, "exact"),
        "tool_selection_accuracy": ratio(calling, "tool_selected"),
        "tool_argument_accuracy": ratio(calling, "arguments_correct"),
        "unnecessary_tool_calls": ratio(noncalling, "tool_called"),
        "appropriate_refusal": ratio(refusals, "refusal_correct"),
        "tool_execution_rate": ratio(calling, "tool_executed"),
        "multi_turn_task_success": ratio(multi, "task_success"),
        "task_success": ratio(rows, "task_success"),
        "generated_turns": len(all_turns), "by_kind": by_kind,
        "failure_types": dict(Counter(row["failure"] for row in rows if row["failure"])),
    }


def evaluate(args):
    from .inference import Generator
    from .train import checkpoint_id

    protocol = json.loads(Path(args.protocol).read_text())
    if checkpoint_id(args.model) != protocol["weight_sha256"]:
        raise ValueError("Base checkpoint differs from the protocol")
    model = Generator(args.model, args.adapter)
    cases = read_split(args.data, args.split)
    pending = [CaseResult(case, args.method, protocol["max_turns"]) for case in cases]
    batch_size = 1 if args.method == "constrained" else args.batch_size
    while active := [case for case in pending if not case.ended]:
        for start in range(0, len(active), batch_size):
            batch = active[start:start + batch_size]
            schema = batch[0].schema if args.method == "constrained" else None
            responses = model.generate([case.history for case in batch], protocol["max_new_tokens"], schema)
            for case, output in zip(batch, responses, strict=True):
                case.score_turn(output)
    rows = [case.result() for case in pending]
    target = Path(args.output)
    target.mkdir(parents=True, exist_ok=True)
    (target / f"{args.method}.jsonl").write_text(
        "".join(canonical(row) + "\n" for row in rows), encoding="utf-8")
    manifest = json.loads((Path(args.data) / "manifest.json").read_text())
    details = {"method": args.method, "split": args.split, "split_sha256": manifest["sha256"][args.split],
               "base_revision": protocol["revision"], "base_dtype": "bfloat16",
               "max_new_tokens": protocol["max_new_tokens"], "batch_size": batch_size,
               "adapter_sha256": hashlib.sha256(
                   (Path(args.adapter) / "adapter_model.safetensors").read_bytes()
               ).hexdigest() if args.adapter else None,
               **summarize(rows)}
    (target / f"{args.method}.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(details, indent=2))
