import json

import pytest

from posttrainlab.online.ads import fact_checks
from posttrainlab.online.corpus import parse_hh, task_rows, verify
from posttrainlab.online.statistics import paired_bootstrap, preference_metrics


def test_verifier_rejects_invalid_json_types_duplicate_keys_and_additional_text():
    row = {"answer": {"tool": "lookup", "arguments": {"id": 1}}}
    assert verify(row, '{"arguments":{"id":1},"tool":"lookup"}')
    assert not verify(row, '{"tool":"lookup","arguments":{"id":true}}')
    assert not verify(row, '{"tool":"lookup","arguments":{"id":1.0}}')
    assert not verify(row, '{"tool":"lookup","arguments":{"id":2,"id":1}}')
    assert not verify(row, 'Result: {"tool":"lookup","arguments":{"id":1}}')


def test_frozen_tasks_have_distinct_text_and_correct_math_answer():
    train, test = (task_rows(partition, 36) for partition in ("train", "test"))
    assert not {row["prompt"][0]["content"] for row in train} & {row["prompt"][0]["content"] for row in test}
    assert test[0]["answer"] == "10"
    assert test[0]["prompt"][0]["content"].startswith("A jar has 9 marbles")
    assert test[2]["answer"] == {"tool": "catalog", "arguments": {"record": 500}}


def test_human_dialogue_parser_requires_valid_roles():
    turns = parse_hh("\n\nHuman: Question\n\nAssistant: Answer")
    assert [row["role"] for row in turns] == ["user", "assistant"]
    assert not parse_hh("\n\nAssistant: Wrong order")
    assert not parse_hh("Human: Question\n\nHuman: Next question")


def test_fact_checks_and_preference_ties():
    facts = {"allowed": {"capacity": "350 mL"}, "required_literals": ["cup"], "forbidden_literals": ["free"]}
    assert all(fact_checks("350 mL Cup", facts).values())
    assert not fact_checks("A Cup. Save 50%.", facts)["numeric_claims"]
    assert not fact_checks("Free cup", facts)["forbidden"]
    report = preference_metrics([{"chosen_reward": 0, "rejected_reward": 0, "chosen_tokens": 3,
                                  "rejected_tokens": 3}])
    assert report["accuracy"] == 0.5
    assert report["length_margin_pearson"] is None
    assert paired_bootstrap([1, 1, 1], samples=10)["ci95"] == [1, 1]


def test_objectives_have_expected_signs_and_mask_ragged_sequences():
    torch = pytest.importorskip("torch")
    from posttrainlab.online.objectives import bradley_terry, dpo_loss, gae, group_advantages, update_loss

    mask = torch.tensor([[1, 1, 0], [1, 0, 0]])
    values = torch.zeros(2, 3)
    rewards = torch.tensor([[0., 2., 0.], [3., 0., 0.]])
    advantage, returns = gae(rewards, values, mask, lam=1)
    assert advantage.tolist() == [[2, 2, 0], [3, 0, 0]]
    assert torch.equal(advantage, returns)
    relative = group_advantages(torch.tensor([[0., 1.], [1., 1.]]))
    assert relative[0, 0] < 0 < relative[0, 1]
    assert not relative[1].any()
    logits = torch.zeros(2, 3, requires_grad=True)
    loss, diagnostics = update_loss(logits, values, values, advantage, mask, 0.2, 0.05)
    loss.backward()
    assert logits.grad[mask.bool()].lt(0).all()
    assert not logits.grad[~mask.bool()].any()
    assert diagnostics["reference_kl_k3"] == 0
    assert bradley_terry(torch.tensor([1.]), torch.tensor([0.])) < bradley_terry(torch.tensor([0.]), torch.tensor([1.]))
    _, margin = dpo_loss((torch.tensor([2.]), torch.tensor([1.])),
                         (torch.tensor([1.]), torch.tensor([1.])), 0.1)
    assert margin.item() == pytest.approx(0.1)


def test_compare_requires_same_unique_ids(tmp_path):
    from posttrainlab.online.statistics import compare

    row = {"id": "a", "family": "math", "success": False, "reward": 0, "tokens": 3}
    left, right = (tmp_path / name for name in ("left.jsonl", "right.jsonl"))
    left.write_text(json.dumps(row) + "\n")
    right.write_text(json.dumps({**row, "success": True}) + "\n")
    assert compare(left, right)["success"]["delta"] == 1
    right.write_text(json.dumps({**row, "id": "b"}) + "\n")
    with pytest.raises(ValueError, match="identical IDs"):
        compare(left, right)

def test_ad_copy_preparation_preserves_product_split_and_checks_rights(tmp_path):
    from posttrainlab.online.ads import prepare
    from posttrainlab.online.corpus import append_jsonl, digest

    catalog, labels = (tmp_path / path for path in ("catalog.jsonl", "labels.jsonl"))
    manifest = tmp_path / "manifest.json"
    products = [
        {"product_id": "a", "split": "train", "group_id": "a", "facts": {"color": "blue"}},
        {"product_id": "b", "split": "test", "group_id": "b", "facts": {"color": "red"}},
    ]
    votes = [
        {"id": "1", "product_id": "a", "split": "train", "language": "en", "provenance": "human",
         "brief": "Describe product A", "chosen": "A blue cup", "rejected": "A red cup",
         "required_literals": ["blue"], "votes": 2, "judges": 3},
        {"id": "2", "product_id": "b", "split": "test", "language": "en", "provenance": "human",
         "brief": "Describe product B", "chosen": "A red travel mug", "rejected": "A blue travel mug",
         "required_literals": ["red"], "votes": 2, "judges": 3},
    ]
    append_jsonl(catalog, products)
    append_jsonl(labels, votes)
    metadata = {"catalog": catalog.name, "labels": labels.name, "catalog_sha256": digest(catalog),
                "labels_sha256": digest(labels), "language": "en", "copy_license": "test-fixture",
                "training_permission_reference": "test-fixture"}
    manifest.write_text(json.dumps(metadata))
    prepare(manifest, tmp_path / "prepared")
    assert (tmp_path / "prepared" / "test.jsonl").is_file()
    manifest.write_text(json.dumps({**metadata, "training_permission_reference": ""}))
    with pytest.raises(ValueError, match="training rights"):
        prepare(manifest, tmp_path / "invalid")
