"""Command line interface shared by CPU checks and CUDA experiments."""
import argparse
import json

from .data import audit, read_split, write_data


def main():
    parser = argparse.ArgumentParser(prog="posttrainlab")
    commands = parser.add_subparsers(dest="command", required=True)
    data = commands.add_parser("data")
    data.add_argument("action", choices=("freeze", "audit"))
    data.add_argument("--data", default="data")
    train_parser = commands.add_parser("train")
    train_parser.add_argument("--model", required=True)
    train_parser.add_argument("--config", required=True)
    train_parser.add_argument("--protocol", default="configs/protocol.json")
    train_parser.add_argument("--data", default="data")
    train_parser.add_argument("--output", required=True)
    train_parser.add_argument("--adapter")
    train_parser.add_argument("--resume")
    train_parser.add_argument("--stop-after", type=int)
    args = parser.parse_args()
    if args.command == "data":
        print(json.dumps(write_data(args.data) if args.action == "freeze" else audit({
            split: read_split(args.data, split) for split in ("train", "validation", "test")
        }), indent=2))
    elif args.command == "train":
        from .train import train

        train(args)


if __name__ == "__main__":
    main()
