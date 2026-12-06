"""Greedy CUDA inference with an optional generated JSON grammar."""
from functools import cached_property
from pathlib import Path


class Generator:
    def __init__(self, model_path, adapter_path=None):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, padding_side="left")
        base = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True,
        )
        self.model = PeftModel.from_pretrained(base, adapter_path).eval() if adapter_path else base.eval()
        self.model.generation_config.temperature = None
        self.model.generation_config.top_p = None
        self.model.generation_config.top_k = None
        self.model.generation_config.repetition_penalty = None

    def inputs(self, messages):
        prompts = [self.tokenizer.apply_chat_template(item, tokenize=False, add_generation_prompt=True)
                   for item in messages]
        return self.tokenizer(prompts, padding=True, return_tensors="pt", add_special_tokens=False).to("cuda")

    @cached_property
    def grammar_tokenizer(self):
        from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data

        return build_token_enforcer_tokenizer_data(self.tokenizer)

    def generate(self, messages, max_new_tokens, schema=None):
        data = self.inputs(messages)
        options = {}
        if schema:
            from lmformatenforcer import JsonSchemaParser
            from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn

            options["prefix_allowed_tokens_fn"] = build_transformers_prefix_allowed_tokens_fn(
                self.grammar_tokenizer, JsonSchemaParser(schema),
            )
        with self.torch.inference_mode():
            tokens = self.model.generate(**data, max_new_tokens=max_new_tokens, do_sample=False, **options)
        return self.tokenizer.batch_decode(tokens[:, data.input_ids.shape[1]:], skip_special_tokens=True)

    def export(self, destination):
        path = Path(destination)
        model = self.model.merge_and_unload(safe_merge=True)
        model.save_pretrained(path, safe_serialization=True)
        self.tokenizer.save_pretrained(path)
