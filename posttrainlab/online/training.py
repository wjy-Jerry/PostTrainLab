"""Single-device post-training with logged behavior log-probabilities and rewards."""
import json
import random
import statistics

import torch
from torch import nn

from .corpus import append_jsonl, digest, verify
from .models import RewardModel, batch_tokens, completion_stats, generate, policy_for, prefix_for
from .objectives import dpo_loss, gae, group_advantages, masked_mean, update_loss


def trainable(model):
    return [p for p in model.parameters() if p.requires_grad]


def param_vector(params):
    return torch.cat([p.detach().float().reshape(-1) for p in params])


def optimizer_step(loss, optimizer, params, accumulation=1):
    if not torch.isfinite(loss):
        raise RuntimeError("Nonfinite optimization loss")
    (loss / accumulation).backward()
    return finish_step(optimizer, params) if accumulation == 1 else None


def finish_step(optimizer, params):
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return norm


def sample_rows(rows, rng, n):
    return rng.sample(rows, n) if len(rows) >= n else rng.choices(rows, k=n)


def supervised_rows(tasks, human, tok):
    rows = []
    for task in tasks:
        answer = task["answer"] if isinstance(task["answer"], str) else json.dumps(
            task["answer"], separators=(",", ":"), ensure_ascii=False)
        rows.append({"prefix": prefix_for(tok, task["prompt"]),
                     "chosen_ids": tok.encode(answer, add_special_tokens=False) + [tok.eos_token_id]})
    return rows, human


def offline(args, cfg, tok, data, tasks, device, policy, ref, optimizer, params):
    mode = args.stage
    rng = random.Random(cfg["seed"])
    task_sft, human = supervised_rows(tasks, data["train"], tok)
    steps, batch_size, accum = cfg[f"{mode}_steps"], cfg["offline_batch"], cfg["accumulation"]
    if min(steps, batch_size, accum) < 1:
        raise ValueError("Steps, batch size and accumulation must be positive")
    for step in range(1, steps + 1):
        losses, margins = [], []
        for _ in range(accum):
            if mode == "sft":
                n_task = max(1, batch_size * 3 // 4) if not args.ad_prepared else 0
                batch = sample_rows(task_sft, rng, n_task) + sample_rows(human, rng, batch_size - n_task)
                logp, mask, _, _ = completion_stats(policy, [r["prefix"] for r in batch],
                    [r["chosen_ids"] for r in batch], tok.pad_token_id, device)
                loss = -masked_mean(logp, mask)
            else:
                batch = sample_rows(human, rng, batch_size)
                prompts = [r["prefix"] for r in batch] * 2
                completions = [r[key] for key in ("chosen_ids", "rejected_ids") for r in batch]
                logp, mask, _, _ = completion_stats(policy, prompts, completions, tok.pad_token_id, device)
                with torch.no_grad():
                    ref_logp, _, _, _ = completion_stats(ref, prompts, completions, tok.pad_token_id, device)
                loss, margin = dpo_loss((logp * mask).sum(-1).chunk(2),
                                        (ref_logp * mask).sum(-1).chunk(2), cfg["beta"])
                margins.extend(margin.detach().cpu().tolist())
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite offline loss")
            (loss / accum).backward()
            losses.append(loss.item())
        norm = finish_step(optimizer, params)
        event = {"step": step, "loss": statistics.mean(losses), "grad_norm": norm}
        if margins:
            event.update({"margin": statistics.mean(margins),
                          "preference_accuracy": statistics.mean(float(m > 0) + 0.5 * (m == 0) for m in margins)})
        append_jsonl(args.output / "metrics.jsonl", [event])
        if step == 1 or step % 12 == 0 or step == steps:
            print(event, flush=True)
    if mode == "dpo":
        records = []
        with torch.no_grad():
            for row in data["test"]:
                prompts, completions = [row["prefix"]] * 2, [row["chosen_ids"], row["rejected_ids"]]
                logp, mask, _, _ = completion_stats(policy, prompts, completions, tok.pad_token_id, device)
                ref_logp, _, _, _ = completion_stats(ref, prompts, completions, tok.pad_token_id, device)
                chosen, rejected = (cfg["beta"] * ((logp - ref_logp) * mask).sum(-1)).tolist()
                records.append({"id": row["id"], "chosen_reward": chosen, "rejected_reward": rejected,
                                "chosen_tokens": len(completions[0]), "rejected_tokens": len(completions[1])})
        from .statistics import preference_metrics
        append_jsonl(args.output / "heldout_pairs.jsonl", records)
        return {"optimizer_steps": steps, "heldout_preferences": preference_metrics(records)}
    return {"optimizer_steps": steps}


def rollout(policy, ref, value, rm, rows, repeats, tok, cfg, device):
    repeated = [row for row in rows for _ in range(repeats)]
    prompts = [row["prefix"] if "prefix" in row else prefix_for(tok, row["prompt"]) for row in repeated]
    completions = generate(policy, tok, prompts, device, cfg["max_new_tokens"], sample=True)
    texts = tok.batch_decode(completions, skip_special_tokens=True)
    with torch.no_grad():
        old, mask, old_values, _ = completion_stats(policy, prompts, completions, tok.pad_token_id, device, value)
        reference, _, _, _ = completion_stats(ref, prompts, completions, tok.pad_token_id, device)
        if rm is None:
            raw = torch.tensor([float(verify(row, text)) for row, text in zip(repeated, texts, strict=True)],
                               device=device)
        else:
            ids, valid = batch_tokens([p + c for p, c in zip(prompts, completions, strict=True)],
                                      tok.pad_token_id, device)
            raw = rm(ids, valid)
    return repeated, prompts, completions, texts, old, mask, old_values, reference, raw


def online(args, cfg, tok, data, tasks, device, policy, ref, value, rm, optimizer, params):
    ppo = args.stage == "ppo"
    repeats = cfg["ppo_samples"] if ppo else cfg["group_size"]
    if repeats < (1 if ppo else 2):
        raise ValueError("Invalid number of completions per prompt")
    for key in ("online_steps", "online_prompts", "update_epochs", "update_batch"):
        if cfg[key] < 1:
            raise ValueError(f"{key} must be positive")
    kl = cfg[f"{args.stage}_kl"]
    scale, length_penalty = cfg.get("reward_scale", 1.0), cfg.get("reward_length_penalty", 0.0)
    rng = random.Random(cfg["seed"])
    updates = 0
    for step in range(1, cfg["online_steps"] + 1):
        source = data["train"] if ppo else tasks
        rows = sample_rows(source, rng, cfg["online_prompts"])
        batch, prompts, completions, texts, old, mask, old_values, reference, raw = rollout(
            policy, ref, value, rm, rows, repeats, tok, cfg, device)
        shaped = raw * scale - length_penalty * mask.sum(-1) if ppo else raw
        grouped = shaped.view(-1, repeats)
        flat_groups = (grouped.std(dim=-1, unbiased=False) == 0).sum().item()
        returns = None
        if ppo:
            rewards = torch.zeros_like(old)
            terminal = mask.sum(-1) - 1
            rewards[torch.arange(len(batch), device=device), terminal] = shaped
            advantages, returns = gae(rewards, old_values, mask)
            active = advantages[mask.bool()]
            advantages = (advantages - active.mean()) / (active.std(unbiased=False) + 1e-6)
        else:
            advantages = group_advantages(grouped).reshape(-1, 1).expand_as(old)
        indices = list(range(len(batch)))
        events = []
        for _ in range(cfg["update_epochs"]):
            rng.shuffle(indices)
            for start in range(0, len(indices), cfg["update_batch"]):
                pick = indices[start:start + cfg["update_batch"]]
                lp, active, values, entropy = completion_stats(policy, [prompts[i] for i in pick],
                    [completions[i] for i in pick], tok.pad_token_id, device, value, entropy=True)
                cols = slice(lp.size(1))
                loss, diag = update_loss(lp, old[pick, cols], reference[pick, cols], advantages[pick, cols],
                    active, cfg["clip"], kl, values=values,
                    old_values=old_values[pick, cols] if ppo else None,
                    returns=returns[pick, cols] if ppo else None)
                norm = optimizer_step(loss, optimizer, params)
                events.append({**{k: v.detach().item() for k, v in diag.items()},
                               "entropy": masked_mean(entropy, active).item(),
                               "loss": loss.item(), "grad_norm": norm})
                updates += 1
        trajectories = []
        for i, (row, text) in enumerate(zip(batch, texts, strict=True)):
            n = len(completions[i])
            trajectories.append({"step": step, "group": i // repeats, "id": row["id"],
                                 "family": row.get("family", "helpfulness"), "text": text,
                                 "tokens": completions[i], "finish": "eos" if completions[i][-1] == tok.eos_token_id else "cap",
                                 "raw_reward": raw[i].item(), "reward": shaped[i].item(),
                                 "behavior_logp": old[i, :n].tolist(), "reference_logp": reference[i, :n].tolist(),
                                 "old_values": old_values[i, :n].tolist() if ppo else None,
                                 "advantage": advantages[i, :n].tolist()})
        append_jsonl(args.output / "rollouts.jsonl", trajectories)
        event = {"step": step, "optimizer_steps": updates, "reward": raw.mean().item(),
                 "shaped_reward": shaped.mean().item(), "mean_length": mask.sum(-1).float().mean().item(),
                 "constant_reward_groups": flat_groups, "groups": len(rows),
                 **{k: statistics.mean(e[k] for e in events) for k in events[0]}}
        append_jsonl(args.output / "metrics.jsonl", [event])
        if step == 1 or step % 6 == 0 or step == cfg["online_steps"]:
            print(event, flush=True)
    return {"optimizer_steps": updates, "rollout_steps": cfg["online_steps"], "reward_source":
            "human_preference_model" if ppo else "deterministic_verifier", "kl_coefficient": kl}


def train(args, cfg, tok, data, tasks, device):
    policy = policy_for(args.model, device, adapter=args.adapter, train=True, rank=cfg["rank"],
                        checkpointing=cfg["checkpointing"])
    ref = policy_for(args.model, device, adapter=args.adapter) if args.stage != "sft" else None
    policy_params = trainable(policy)
    policy_before = param_vector(policy_params)
    value, rm, value_before = None, None, None
    lr = cfg.get(f"{args.stage}_lr", cfg["policy_lr"])
    groups = [{"params": policy_params, "lr": lr}]
    if args.stage == "ppo":
        value = nn.Linear(policy.config.hidden_size, 1).to(device)
        nn.init.zeros_(value.weight)
        nn.init.zeros_(value.bias)
        value_before = param_vector(list(value.parameters()))
        groups.append({"params": list(value.parameters()), "lr": cfg["value_lr"]})
        rm = RewardModel(args.model, device, cfg["rm_width"]).load_head(args.reward, device)
    params = [p for group in groups for p in group["params"]]
    optimizer = torch.optim.AdamW(groups)
    if args.stage in {"sft", "dpo"}:
        result = offline(args, cfg, tok, data, tasks, device, policy, ref, optimizer, params)
    else:
        result = online(args, cfg, tok, data, tasks, device, policy, ref, value, rm, optimizer, params)
    delta = (param_vector(policy_params) - policy_before).norm().item()
    if not delta > 0:
        raise RuntimeError("The policy did not update")
    policy.save_pretrained(args.output / "adapter", safe_serialization=True)
    torch.save(optimizer.state_dict(), args.output / "optimizer.pt")
    torch.save({"torch": torch.random.get_rng_state(), "cuda": torch.cuda.get_rng_state(device)
                if device.type == "cuda" else None}, args.output / "rng.pt")
    if value is not None:
        torch.save(value.state_dict(), args.output / "value.pt")
        result["value_delta_l2"] = (param_vector(list(value.parameters())) - value_before).norm().item()
    result.update({"policy_delta_l2": delta, "policy_trainable": policy_before.numel(),
                   "reference_trainable": sum(p.numel() for p in trainable(ref)) if ref is not None else None,
                   "reward_trainable": sum(p.numel() for p in trainable(rm)) if rm is not None else None,
                   "outputs_sha256": {str(p.relative_to(args.output)): digest(p)
                                      for p in args.output.rglob("*") if p.suffix in (".pt", ".safetensors")}})
    return result
