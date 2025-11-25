"""Simple CLI to train and predict with the demo model."""
from __future__ import annotations

import argparse
from pathlib import Path
from . import model


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ai_test_harness")
    sub = p.add_subparsers(dest="cmd")

    t = sub.add_parser("train")
    t.add_argument("--output", required=True, help="Path to save trained model")

    pred = sub.add_parser("predict")
    pred.add_argument("--model", required=True, help="Path to saved model")
    pred.add_argument("--text", required=True, help="Text to classify")

    return p


def main(argv: list[str] | None = None) -> int:
    p = build_parser()
    args = p.parse_args(argv)
    if args.cmd == "train":
        texts, labels = model.demo_dataset()
        m = model.train_model(texts, labels)
        model.save_model(m, args.output)
        print(f"Saved model to {args.output}")
        return 0
    if args.cmd == "predict":
        m = model.load_model(args.model)
        out = model.predict(m, [args.text])
        print(out[0])
        return 0
    p.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
