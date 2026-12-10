"""Keep missing optional CUDA toolchains from blocking DeepSpeed 0.17.6 import."""
import argparse
from importlib.metadata import distribution
from pathlib import Path

from posttrainlab.online.corpus import digest

OLD = "    op_compatible = builder.is_compatible()"
NEW = """    try:
        op_compatible = builder.is_compatible()
    except MissingCUDAException:
        op_compatible = False"""
EXPECTED = "21994f770dc83b92e248943910240154d9c88fd4cbddecf3f841187d2479e1a8"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--target", type=Path, help="Directory containing the isolated deepspeed package")
    args = cli.parse_args()
    dist = distribution("deepspeed") if args.target is None else None
    if dist is not None and dist.version != "0.17.6":
        raise ValueError("This runtime compatibility patch targets DeepSpeed 0.17.6")
    path = args.target / "deepspeed/git_version_info.py" if args.target else Path(
        dist.locate_file("deepspeed/git_version_info.py"))
    source = path.read_text(encoding="utf-8")
    if NEW in source:
        return
    if digest(path) != EXPECTED or source.count(OLD) != 1:
        raise ValueError(f"Unexpected unpatched DeepSpeed source at {path}")
    source = source.replace("# compatible_ops list is recreated for each launch",
                            "from .ops.op_builder.builder import MissingCUDAException\n\n"
                            "# compatible_ops list is recreated for each launch")
    path.write_bytes(source.replace(OLD, NEW).encode())
    print(f"Patched optional CUDA operation detection in {path}")


if __name__ == "__main__":
    main()
