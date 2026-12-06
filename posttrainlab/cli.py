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
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--model", required=True)
    evaluation.add_argument("--method", required=True,
                            choices=("zero-shot", "few-shot", "constrained", "sft", "qlora", "dpo",
                                     "sft-seed31", "sft-rank4"))
    evaluation.add_argument("--adapter")
    evaluation.add_argument("--data", default="data")
    evaluation.add_argument("--split", choices=("test", "validation"), default="test")
    evaluation.add_argument("--protocol", default="configs/protocol.json")
    evaluation.add_argument("--batch-size", type=int, default=8)
    evaluation.add_argument("--output", required=True)
    serving = commands.add_parser("serve")
    serving.add_argument("--model", required=True)
    serving.add_argument("--adapter")
    serving.add_argument("--name", default="posttrain-local")
    serving.add_argument("--port", type=int, default=18191)
    exporting = commands.add_parser("merge")
    exporting.add_argument("--model", required=True)
    exporting.add_argument("--adapter", required=True)
    exporting.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "data":
        print(json.dumps(write_data(args.data) if args.action == "freeze" else audit({
            split: read_split(args.data, split) for split in ("train", "validation", "test")
        }), indent=2))
    elif args.command == "train":
        from .train import train

        train(args)
    elif args.command == "evaluate":
        from .evaluate import evaluate

        if args.batch_size < 1 or (args.method.startswith(("sft", "qlora", "dpo")) != bool(args.adapter)):
            parser.error("Use a positive batch size and supply --adapter exactly for trained methods")
        evaluate(args)
    elif args.command == "serve":
        import uvicorn
        from .serve import create_app

        uvicorn.run(create_app(args.model, args.name, args.adapter), host="127.0.0.1", port=args.port)
    elif args.command == "merge":
        from .inference import Generator

        Generator(args.model, args.adapter).export(args.output)


if __name__ == "__main__":
    main()
