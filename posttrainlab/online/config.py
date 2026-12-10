"""Return a generated configuration based on the pinned online defaults."""
import json
from pathlib import Path


def read_config(path):
    path = Path(path)
    config = json.loads(path.read_text(encoding="utf-8"))
    parent = config.pop("extends", None)
    if parent is None:
        return config
    if parent != "smollm135.json" or path.name == parent:
        raise ValueError("Online variants must extend the pinned smollm135.json defaults")
    base = json.loads(path.with_name(parent).read_text(encoding="utf-8"))
    return {**base, **config}
