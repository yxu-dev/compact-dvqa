"""Generate DocVQA or ChartQA answers with a CPU-only legacy OCR pipeline."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from compact_dvqa.baselines.classical_ocr import answer_question, recognize
from compact_dvqa.data import ROOT, evaluation_manifest, read_jsonl
from compact_dvqa.journal import Journal, request_key


def cpu_name():
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("docvqa", "chartqa"), default="docvqa")
    parser.add_argument("--samples", type=Path, required=True, help="Prepared question file for the selected dataset")
    parser.add_argument("--tessdata-dir", type=Path, required=True, help="Official tessdata 4.1.0 English model directory")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="Use the first N fixed questions")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    entries = {row["sample_id"]: row for row in read_jsonl(args.samples)}
    selected = evaluation_manifest(args.dataset)[:args.limit]
    journal = Journal(args.output_dir / "requests-000.jsonl")
    attempt = datetime.now(timezone.utc).isoformat()
    cv2.setNumThreads(1)
    hardware = {"cpu": cpu_name()}
    engine = subprocess.check_output(["tesseract", "--version"], text=True).splitlines()[0]
    revision = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
    software = {"tesseract": engine, "opencv": cv2.__version__, "repository": revision}
    config = {"language": "eng", "oem": 0, "psm": 3, "preprocessing": "adaptive-gaussian-31-15",
              "retrieval": "bm25", "answer_extraction": "rules", "threads": 1}
    saved = 0
    for position, item in enumerate(selected, 1):
        row = entries[item["sample_id"]]
        request = {"dataset": args.dataset, "sample_id": row["sample_id"], "model": "classical-ocr",
                   "asset_version": "tessdata-4.1.0", "config": config, "prompt": row["question"],
                   "seed": None, "repeat": 0}
        if request_key(request) in journal.completed:
            continue
        start = time.perf_counter()
        lines = recognize(args.samples.parent / row["image"], args.tessdata_dir)
        answer, evidence = answer_question(row["question"], lines)
        latency = time.perf_counter() - start
        journal.append({**request, "text": answer, "evidence": evidence, "ocr_line_count": len(lines),
                        "references": row["answers"], "latency_seconds": latency, "hardware": hardware,
                        "software": software, "attempt": attempt})
        saved += 1
        if position % 16 == 0:
            print(json.dumps({"position": position, "total": len(selected)}), flush=True)
    print(json.dumps({"selected": len(selected), "generated": saved, "reused": len(selected) - saved}))


if __name__ == "__main__":
    main()
