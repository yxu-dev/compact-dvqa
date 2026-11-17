"""Load the base model and answer a few prepared questions using its native sampler."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from compact_dvqa.data import read_jsonl, write_jsonl
from compact_dvqa.model import LLaDAV


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model-path", type=Path, required=True)
    parser.add_argument("--vision-model-path", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=2)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    import torch
    from PIL import Image

    torch.manual_seed(42)
    model = LLaDAV(args.base_model_path, args.vision_model_path, args.device)
    rows = []
    for entry in read_jsonl(args.samples)[:args.limit]:
        prompt = entry["question"].strip() + '\nAnswer using a single word or phrase.'
        prompt += '\nReturn only the complete answer on a single line. Do not add explanations or an "Answer:" prefix.'
        with Image.open(args.samples.parent / entry["image"]) as image:
            result = model.generate_native(image.convert("RGB"), prompt)
        rows.append({"sample_id": entry["sample_id"], "answers": entry["answers"], **result,
                     "sampler": "upstream_native", "length": 32, "steps": 8})
        write_jsonl(args.output, rows)
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
