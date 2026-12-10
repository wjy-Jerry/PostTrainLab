"""Reward head training over frozen final assistant-token representations."""
import random
import statistics

import torch

from .corpus import append_jsonl, digest
from .models import RewardModel, batch_tokens
from .objectives import bradley_terry
from .statistics import preference_metrics


def chunks(rows, size):
    for index in range(0, len(rows), size):
        yield rows[index:index + size]


def pair_features(model, rows, pad, device, batch_size):
    blocks = []
    for batch in chunks(rows, batch_size):
        ids, mask = batch_tokens([row["prefix"] + row[key] for row in batch
                                  for key in ("chosen_ids", "rejected_ids")], pad, device)
        blocks.append(model.features(ids, mask).reshape(len(batch), 2, -1))
    return torch.cat(blocks)


@torch.no_grad()
def score_pairs(model, rows, features):
    scores = model.head(features).squeeze(-1).cpu().tolist()
    return [{"id": row["id"], "chosen_reward": chosen, "rejected_reward": rejected,
             "chosen_tokens": len(row["chosen_ids"]), "rejected_tokens": len(row["rejected_ids"])}
            for row, (chosen, rejected) in zip(rows, scores, strict=True)]


def train_reward(args, cfg, tok, data, device, output):
    rm = RewardModel(args.model, device, cfg["rm_width"])
    optimizer = torch.optim.AdamW(rm.head.parameters(), lr=cfg["rm_lr"])
    before = torch.cat([param.detach().flatten() for param in rm.head.parameters()])
    features = {name: pair_features(rm, rows, tok.pad_token_id, device, cfg["rm_batch"])
                for name, rows in data.items()}
    training = features["train"]
    rng = random.Random(cfg["seed"])
    indices = list(range(len(training)))
    steps = 0
    for epoch in range(cfg["rm_epochs"]):
        rng.shuffle(indices)
        losses = []
        for batch in chunks(indices, cfg["rm_batch"]):
            scores = rm.head(training[batch]).squeeze(-1)
            loss = bradley_terry(scores[:, 0], scores[:, 1])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(rm.head.parameters(), 1.0)
            optimizer.step()
            steps += 1
            losses.append(loss.item())
        event = {"epoch": epoch + 1, "step": steps, "loss": statistics.mean(losses)}
        print(event, flush=True)
        append_jsonl(output / "metrics.jsonl", [event])
    after = torch.cat([param.detach().flatten() for param in rm.head.parameters()])
    delta = (after - before).norm().item()
    if not delta > 0:
        raise RuntimeError("Reward head did not update")
    torch.save(rm.head.state_dict(), output / "reward.pt")
    torch.save(optimizer.state_dict(), output / "optimizer.pt")
    report = {"optimizer_steps": steps, "reward_head_delta_l2": delta,
              "reward_parameters": before.numel(), "partitions": {}}
    for name, rows in data.items():
        scores = score_pairs(rm, rows, features[name])
        append_jsonl(output / f"{name}.jsonl", scores)
        report["partitions"][name] = preference_metrics(scores)
    report["outputs_sha256"] = {file: digest(output / file) for file in ("reward.pt", "optimizer.pt")}
    return report
