"""Masked token PPO, GRPO and DPO objectives with explicit reference roles."""
import torch
from torch.nn import functional as F


def bradley_terry(chosen, rejected, margin=0):
    return F.softplus(margin - (chosen - rejected)).mean()


def dpo_loss(policy, reference, beta):
    margin = beta * ((policy[0] - policy[1]) - (reference[0] - reference[1]))
    return F.softplus(-margin).mean(), margin


def masked_mean(values, mask):
    return (values * mask).sum() / mask.sum().clamp_min(1)


def group_advantages(rewards, epsilon=1e-4):
    return (rewards - rewards.mean(dim=-1, keepdim=True)) / (
        rewards.std(dim=-1, unbiased=False, keepdim=True) + epsilon
    )


def gae(rewards, values, mask, gamma=1.0, lam=0.95):
    advantage = torch.zeros_like(values)
    carry = torch.zeros_like(values[:, 0])
    following = torch.zeros_like(carry)
    for index in reversed(range(values.shape[1])):
        active = mask[:, index]
        delta = rewards[:, index] + gamma * following - values[:, index]
        carry = (delta + gamma * lam * carry) * active
        advantage[:, index] = carry
        following = values[:, index] * active
    return advantage, advantage + values


def reference_kl(logp, reference):
    """Nonnegative k3 token-sample estimator, with finite exponent protection."""
    difference = (reference - logp).clamp(-20, 20)
    return torch.expm1(difference) - difference


def update_loss(logp, old_logp, reference, advantages, mask, clip, kl_coef,
                values=None, old_values=None, returns=None, value_coef=0.5):
    ratio = (logp - old_logp).clamp(-20, 20).exp()
    clipped = ratio.clamp(1 - clip, 1 + clip)
    surrogate = torch.minimum(ratio * advantages, clipped * advantages)
    kl = reference_kl(logp, reference)
    active = (ratio != clipped).float()
    if values is None:
        policy = -(surrogate * mask).sum(-1).div(mask.sum(-1)).mean()
        kl_loss = (kl * mask).sum(-1).div(mask.sum(-1)).mean()
        value_loss = logp.new_zeros(())
    else:
        policy = -masked_mean(surrogate, mask)
        kl_loss = masked_mean(kl, mask)
        value_clipped = old_values + (values - old_values).clamp(-clip, clip)
        error = torch.maximum((values - returns).square(), (value_clipped - returns).square())
        value_loss = 0.5 * masked_mean(error, mask)
    loss = policy + kl_coef * kl_loss + value_coef * value_loss
    return loss, {"policy_loss": policy, "value_loss": value_loss, "reference_kl_k3": masked_mean(kl, mask),
                  "policy_old_kl_k3": masked_mean(reference_kl(logp, old_logp), mask),
                  "clip_fraction": masked_mean(active, mask)}
