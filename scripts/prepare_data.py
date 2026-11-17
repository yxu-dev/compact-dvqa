"""Prepare selected public images and annotations without loading a model."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from compact_dvqa.data import (TrainingBundle, evaluation_manifest, prepare_chartqa,
                               prepare_docvqa, write_jsonl)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["docvqa", "chartqa", "training"], required=True)
    parser.add_argument("--source-dir", type=Path, required=True,
                        help="Pinned DocVQA HF snapshot or official ChartQA repository root")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--assets-dir", type=Path, help="Required for training image preparation")
    parser.add_argument("--subset", choices=["all", "core64"], default="all")
    args = parser.parse_args()
    if args.dataset == "training":
        if args.assets_dir is None:
            parser.error("--assets-dir is required for training")
        bundle = TrainingBundle(args.assets_dir)
        rows = prepare_docvqa(args.source_dir, args.output_dir, bundle.images, split="train")
        name = "training_images.jsonl"
    else:
        entries = evaluation_manifest(args.dataset, args.subset)
        prepare = prepare_docvqa if args.dataset == "docvqa" else prepare_chartqa
        rows = prepare(args.source_dir, args.output_dir, entries)
        name = f"{args.dataset}_{args.subset}.jsonl"
    destination = args.output_dir / name
    write_jsonl(destination, rows)
    print(json.dumps({"samples": len(rows), "manifest": str(destination)}))


if __name__ == "__main__":
    main()
