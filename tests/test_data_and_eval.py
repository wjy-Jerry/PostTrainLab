import json
from pathlib import Path

import pytest

from posttrainlab.data import audit, conversation, preference_rows, read_split, records, write_data
from posttrainlab.evaluate import CaseResult, summarize
from posttrainlab.masking import assistant_example
from posttrainlab.protocol import Scenario, canonical, parse, valid, wire_schema

ROOT = Path(__file__).resolve().parents[1]


def test_frozen_and_reproducible(tmp_path):
    new = write_data(tmp_path)
    old = json.loads((ROOT / "data/manifest.json").read_text())
    assert new == old
    groups = {split: read_split(tmp_path, split) for split in old["counts"]}
    assert audit(groups)["counts"] == {"train": 300, "validation": 20, "test": 40}
    with (tmp_path / "test.jsonl").open("ab") as handle:
        handle.write(b" ")
    with pytest.raises(ValueError, match="checksum"):
        read_split(tmp_path, "test")


def test_group_leakage():
    parts = records()
    parts["test"][0]["family"] = parts["train"][0]["family"]
    with pytest.raises(ValueError, match="leaked"):
        audit(parts)


@pytest.mark.parametrize("text", ['{"a":0,"a":1}', '{"a":NaN}', '{} {}'])
def test_strict_json(text):
    with pytest.raises(ValueError):
        parse(text)


def test_tool_schema_rejects_extra_arguments():
    row = records()["test"][0]
    action = row["turns"][0]["action"]
    action["arguments"]["unbound"] = 1
    assert not valid(action, wire_schema(row["tools"]))


def test_retry_requires_correction():
    row = next(row for row in records()["test"] if row["kind"] == "retry")
    runner = Scenario(row)
    first = row["turns"][0]["action"]
    assert runner.execute(first)["error"] == "stale_id"
    with pytest.raises(ValueError, match="independent task check"):
        runner.execute(first)
    for turn in row["turns"][1:]:
        runner.execute(turn["action"])
    assert runner.finished
    with pytest.raises(ValueError, match="already ended"):
        runner.execute(first)


def test_json_validity_does_not_imply_success():
    row = records()["test"][0]
    result = CaseResult(row, "zero-shot", 4)
    result.score_turn('{"answer":"invented"}')
    metrics = summarize([result.result()])
    assert result.ended
    assert metrics["json_validity"]["numerator"] == 1
    assert metrics["schema_compliance"]["numerator"] == 1
    assert metrics["tool_execution_rate"]["numerator"] == 0
    assert metrics["task_success"]["numerator"] == 0


def test_exact_trajectory_and_preference_contract():
    row = next(x for x in records()["train"] if x["kind"] == "chain")
    result = CaseResult(row, "zero-shot", 4)
    for step in row["turns"]:
        result.score_turn(canonical(step["action"]))
    assert result.result()["task_success"]
    preferences = list(preference_rows([row]))
    assert len(preferences) == 3
    assert preferences[0]["prompt"] == conversation(row)[:2]
    assert all(item["chosen"] != item["rejected"] for item in preferences)


class Template:
    def convert_tokens_to_ids(self, tokens):
        return [4]

    def apply_chat_template(self, turns, *, tokenize, add_generation_prompt):
        roles = {"system": 1, "user": 2, "assistant": 3}
        ids = [item for turn in turns for item in (roles[turn["role"]], int(turn["content"]), 4, 5)]
        return ids + ([3] if add_generation_prompt else [])


def test_assistant_mask_includes_end_excludes_roles_prompt_and_linebreaks():
    messages = [{"role": role, "content": str(content)} for role, content in
                [("system", 10), ("user", 11), ("assistant", 12), ("user", 13), ("assistant", 14)]]
    data = assistant_example(Template(), messages, 20)
    assert [token for token, mask in zip(data["input_ids"], data["completion_mask"]) if mask] == [12, 4, 14, 4]
    with pytest.raises(ValueError, match="exceeds"):
        assistant_example(Template(), messages, 19)


def test_frozen_configurations():
    for method in ("sft", "qlora", "dpo", "sft-seed31", "sft-rank4"):
        config = json.loads((ROOT / "configs" / f"{method}.json").read_text())
        assert config["batch_size"] > 0 and config["accumulation"] > 0
        assert config["max_steps"] % config["save_steps"] == 0
