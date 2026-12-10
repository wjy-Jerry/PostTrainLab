"""Low-memory model roles, padding and rollout distribution."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer, LlamaForCausalLM, LlamaModel


def tokenizer_for(path):
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def prefix_for(tok, messages):
    return tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)


def backbone(path, device, causal=True):
    cls = LlamaForCausalLM if causal else LlamaModel
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    model = cls.from_pretrained(path, torch_dtype=dtype, local_files_only=True).to(device)
    return model.requires_grad_(False).eval()


def policy_for(path, device, adapter=None, train=False, rank=8, checkpointing=False):
    model = backbone(path, device)
    if adapter or train:
        from peft import LoraConfig, PeftModel, get_peft_model

        if adapter:
            model = PeftModel.from_pretrained(model, adapter, is_trainable=train)
        else:
            model = get_peft_model(model, LoraConfig(
                r=rank, lora_alpha=2 * rank, lora_dropout=0.0,
                target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    if train and checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # SmolLM2 and these adapters have zero dropout. Training mode enables checkpointing.
    return model.train(train)


class RewardModel(nn.Module):
    def __init__(self, path, device, width):
        super().__init__()
        self.encoder = backbone(path, device, causal=False)
        size = self.encoder.config.hidden_size
        layers = [nn.Linear(size, width), nn.Tanh(), nn.Linear(width, 1)] if width else [nn.Linear(size, 1)]
        self.head = nn.Sequential(nn.LayerNorm(size), *layers).to(device)
        self.width = width

    def features(self, ids, mask):
        with torch.no_grad():
            hidden = self.encoder(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
            return hidden[torch.arange(len(ids), device=ids.device), mask.sum(-1) - 1].float()

    def forward(self, ids, mask):
        return self.head(self.features(ids, mask)).squeeze(-1)

    def load_head(self, file, device):
        self.head.load_state_dict(torch.load(Path(file), map_location=device, weights_only=True))
        self.requires_grad_(False).eval()
        return self


def batch_tokens(sequences, pad, device, left=False):
    width = max(map(len, sequences))
    ids = torch.full((len(sequences), width), pad, device=device, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, seq in enumerate(sequences):
        positions = slice(width - len(seq), None) if left else slice(len(seq))
        ids[i, positions] = torch.tensor(seq, device=device)
        mask[i, positions] = 1
    return ids, mask


def completion_stats(model, prompts, completions, pad, device, value_head=None, entropy=False):
    sequences = [p + c for p, c in zip(prompts, completions, strict=True)]
    ids, attention = batch_tokens(sequences, pad, device)
    out = model(input_ids=ids, attention_mask=attention, use_cache=False,
                output_hidden_states=value_head is not None)
    targets, mask = batch_tokens(completions, pad, device)
    offsets = torch.tensor([len(p) - 1 for p in prompts], device=device)
    positions = offsets[:, None] + torch.arange(targets.size(1), device=device)[None, :]
    positions = positions.clamp_max(ids.size(1) - 1)
    rows = torch.arange(len(prompts), device=device)[:, None]
    logits = out.logits[rows, positions].float()
    logdist = F.log_softmax(logits, dim=-1)
    logp = logdist.gather(-1, targets[..., None]).squeeze(-1)
    values = None if value_head is None else value_head(out.hidden_states[-1][rows, positions].float()).squeeze(-1)
    with torch.no_grad():
        ent = -(logdist.exp() * logdist).sum(-1) if entropy else None
    return logp, mask, values, ent


@torch.no_grad()
def generate(model, tok, prompts, device, max_new_tokens, sample):
    ids, mask = batch_tokens(prompts, tok.pad_token_id, device, left=True)
    prior_mode = model.training
    model.eval()
    sampling = {"temperature": 1.0, "top_p": 1.0, "top_k": 0} if sample else {}
    try:
        sequences = model.generate(input_ids=ids, attention_mask=mask, use_cache=True,
                                   do_sample=sample, **sampling,
                                   num_beams=1, repetition_penalty=1.0, min_new_tokens=0,
                                   pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                                   max_new_tokens=max_new_tokens)[:, ids.size(1):].tolist()
    finally:
        model.train(prior_mode)
    return [seq[:seq.index(tok.eos_token_id) + 1] if tok.eos_token_id in seq else seq for seq in sequences]
