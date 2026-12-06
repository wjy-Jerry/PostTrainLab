"""Assistant-only loss masking using native Qwen chat-template token boundaries."""


def assistant_example(tokenizer, messages, max_length):
    def render(turns, generation=False):
        return tokenizer.apply_chat_template(turns, tokenize=True, add_generation_prompt=generation)

    tokens = render(messages)
    mask = [0] * len(tokens)
    endings = set(tokenizer.convert_tokens_to_ids(["<|im_end|>"]))
    for i, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        prefix = render(messages[:i], generation=True)
        partial = render(messages[:i + 1])
        if (tokens[:len(prefix)] != prefix or tokens[:len(partial)] != partial
                or len(prefix) >= len(partial)):
            raise ValueError("Native chat-template boundaries do not align")
        end = next((j for j in range(len(partial) - 1, len(prefix) - 1, -1)
                    if tokens[j] in endings), None)
        if end is None:
            raise ValueError("Assistant message is missing its end token")
        mask[len(prefix):end + 1] = [1] * (end + 1 - len(prefix))
    if not any(mask) or len(tokens) > max_length:
        raise ValueError(f"Example has no usable assistant labels or exceeds {max_length} tokens")
    return {"input_ids": tokens, "completion_mask": mask}
