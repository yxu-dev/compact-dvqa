"""Resolve fixed samples from public data and read saved training targets."""
from __future__ import annotations

import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def evaluation_manifest(dataset, subset="all"):
    directory = ROOT / "data/manifests/eval-v1"
    info = read_json(directory / "metadata.json")["datasets"][dataset]
    rows = read_jsonl(directory / info["manifest"])
    return [r for r in rows if subset == "all" or r["core64"]]


def document_group(row):
    document = str(row["ucsf_document_id"]).strip()
    if document and document.lower() not in {"none", "nan"}:
        return f"docvqa:ucsf:{document}"
    return f"docvqa:doc:{row['docId']}"


def selected_docvqa_rows(snapshot, split, question_ids):
    """Read small batches to avoid overflowing Arrow's embedded-image arrays."""
    import pyarrow.parquet as pq

    files = sorted((Path(snapshot) / "DocVQA").glob(f"{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No DocVQA/{split}-*.parquet in {snapshot}")
    wanted = {str(q) for q in question_ids}
    found = {}
    for path in files:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
            ids = batch.column(batch.schema.get_field_index("questionId")).to_pylist()
            indices = [i for i, qid in enumerate(ids) if str(qid) in wanted]
            if indices:
                for row in batch.take(indices).to_pylist():
                    key = str(row["questionId"])
                    if key in found:
                        raise ValueError(f"Duplicate DocVQA questionId: {key}")
                    found[key] = row
    missing = wanted - found.keys()
    if missing:
        raise ValueError(f"Missing DocVQA questions: {sorted(missing)[:10]}")
    return found


def save_image(image, destination, source_root):
    from PIL import Image

    destination = Path(destination)
    if destination.is_file():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    source = io.BytesIO(image["bytes"]) if image.get("bytes") is not None else Path(source_root) / image["path"]
    temporary = destination.with_suffix(".partial")
    with Image.open(source) as opened:
        opened.convert("RGB").save(temporary, format="PNG")
    temporary.replace(destination)


def prepare_docvqa(snapshot, output_dir, entries, split="validation"):
    output_dir = Path(output_dir)
    sources = selected_docvqa_rows(snapshot, split, [r["question_id"] for r in entries])
    prepared = []
    for entry in entries:
        row = sources[str(entry["question_id"])]
        group = entry.get("group_id", entry.get("document_group_id"))
        if document_group(row) != group:
            raise ValueError(f"Document identity differs for question {entry['question_id']}")
        image_name = f"images/docvqa/{split}/{entry['question_id']}.png"
        save_image(row["image"], output_dir / image_name, snapshot)
        prepared.append({**entry, "question": row["question"], "answers": row["answers"],
                         "image": image_name})
    return prepared


def prepare_chartqa(snapshot, output_dir, entries):
    source = read_json(ROOT / "configs/sources.json")["chartqa"]
    snapshot, output_dir = Path(snapshot), Path(output_dir)
    annotations = read_json(snapshot / source["annotations"])
    by_identity = {}
    for row in annotations:
        key = (row["imgname"], row["query"])
        if key in by_identity and by_identity[key]["label"] != row["label"]:
            raise ValueError(f"Conflicting ChartQA labels for {key}")
        by_identity[key] = row
    prepared = []
    for entry in entries:
        row = by_identity[(entry["image_name"], entry["question"])]
        image_name = f"images/chartqa/test/{entry['image_name']}"
        save_image({"path": str(Path(source["images"]) / entry["image_name"])},
                   output_dir / image_name, snapshot)
        prepared.append({**entry, "answers": [str(row["label"])], "image": image_name})
    return prepared


class TrainingBundle:
    """Join each exposure to its saved prompt, target tokens, and image identity."""

    def __init__(self, assets_dir):
        self.assets_dir = Path(assets_dir)
        self.root = self.assets_dir / "training/v1"
        self.metadata = read_json(self.root / "metadata.json")
        self.records = {r["record_id"]: r for r in read_jsonl(self.root / "records.jsonl")}
        self.targets = {
            kind: {r["record_id"]: r for r in read_jsonl(self.root / f"{kind}_targets.jsonl")}
            for kind in ("full", "compact", "rainbow")
        }
        self.images = read_jsonl(self.root / "image_manifest.jsonl")
        if len(self.records) != self.metadata["records"]:
            raise ValueError("Training record count differs from metadata")
        for kind, targets in self.targets.items():
            if targets.keys() != self.records.keys():
                raise ValueError(f"Missing or extra {kind} target records")

    def config(self, model):
        return read_json(self.assets_dir / self.metadata["models"][model]["training_config"])

    def schedule(self, model, smoke=False):
        rows = read_jsonl(self.root / "schedules" / f"{model}.jsonl")
        if smoke:
            selected = read_json(self.root / "smoke/selection.json")["models"][model]["exposures"]
            rows = [rows[index] for index in selected]
        return rows

    def exposure(self, item):
        record = self.records[item["record_id"]]
        tokens = self.targets[item["target"]][item["record_id"]]["token_ids"]
        if len(tokens) != item["length"]:
            raise ValueError(f"Target length differs at exposure {item['exposure']}")
        return {"schedule": item, "record": record, "token_ids": tokens,
                "prompt": record[f"{item['view']}_prompt"], "image_id": record["image_id"]}
