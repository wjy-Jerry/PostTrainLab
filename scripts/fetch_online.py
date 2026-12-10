"""Download immutable model/data inputs. Existing files are checked before reuse."""
import argparse
import os
import shutil
from pathlib import Path
from urllib.request import urlopen

from posttrainlab.online.ads import JP_REVISION
from posttrainlab.online.corpus import HH_REVISION, HH_SHA256, SMOL_REVISION, digest

SMOL = f"https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/{SMOL_REVISION}"
ANTHROPIC = f"https://raw.githubusercontent.com/anthropics/hh-rlhf/{HH_REVISION}"
HH_MEDIA = f"https://media.githubusercontent.com/media/anthropics/hh-rlhf/{HH_REVISION}"
JP = f"https://huggingface.co/datasets/cyberagent/AdParaphrase-v2.0/resolve/{JP_REVISION}/pt"
MODEL_HASH = "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c"


def fetch(url, target, checksum=None):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and (checksum is None or digest(target) == checksum):
        return
    tmp = target.with_name(target.name + ".partial")
    with urlopen(url, timeout=120) as source, tmp.open("wb") as out:
        shutil.copyfileobj(source, out)
    if checksum and digest(tmp) != checksum:
        raise ValueError(f"Downloaded bytes do not match {target.name}")
    os.replace(tmp, target)
    print(target, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--japanese", action="store_true")
    cli.add_argument("--smollm360", action="store_true")
    args = cli.parse_args()
    for file in ("config.json", "generation_config.json", "tokenizer.json",
                 "tokenizer_config.json", "special_tokens_map.json", "model.safetensors"):
        fetch(f"{SMOL}/{file}", args.directory / "smollm" / file,
              MODEL_HASH if file == "model.safetensors" else None)
    if args.smollm360:
        source = "https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/resolve/a10cc1512eabd3dde888204e902eca88bddb4951"
        for file in ("config.json", "generation_config.json", "tokenizer.json",
                     "tokenizer_config.json", "special_tokens_map.json", "model.safetensors"):
            fetch(f"{source}/{file}", args.directory / "smollm360" / file,
                  "e6bffe7435d7ddc10fd3b9a9efd429dafbacb1cb17015fb5562664e7532bf86e" if file == "model.safetensors" else None)
    for local, checksum in HH_SHA256.items():
        subset, split = local.rsplit("-", 1)
        host = HH_MEDIA if subset == "helpful-base" else ANTHROPIC
        fetch(f"{host}/{subset}/{split}", args.directory / "hh" / local, checksum)
    fetch(f"{ANTHROPIC}/LICENSE", args.directory / "hh" / "LICENSE")
    if args.japanese:
        for split in ("train", "valid", "test"):
            fetch(f"{JP}/{split}-00000-of-00001.parquet", args.directory / "ad-jp" / f"{split}.parquet")


if __name__ == "__main__":
    main()
