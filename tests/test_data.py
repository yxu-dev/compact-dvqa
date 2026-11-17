"""Identity-based selection must survive changes in physical row order."""
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from compact_dvqa.data import prepare_chartqa, prepare_docvqa


class SelectionTests(unittest.TestCase):
    def test_docvqa_selects_question_ids_and_preserves_requested_order(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "DocVQA").mkdir()
            image = io.BytesIO()
            Image.new("RGB", (3, 2), "white").save(image, "PNG")
            rows = [{"questionId": q, "question": f"Question {q}", "answers": [str(q)],
                     "ucsf_document_id": str(q), "docId": q,
                     "image": {"bytes": image.getvalue(), "path": None}} for q in [20, 10, 30]]
            pq.write_table(pa.Table.from_pylist(rows), root / "DocVQA/validation-00000.parquet")
            entries = [{"question_id": q, "group_id": f"docvqa:ucsf:{q}"} for q in [30, 10]]
            prepared = prepare_docvqa(root, root / "prepared", entries)
            self.assertEqual([r["answers"] for r in prepared], [["30"], ["10"]])
            with Image.open(root / "prepared" / prepared[0]["image"]) as saved:
                self.assertEqual(saved.size, (3, 2))
            with self.assertRaisesRegex(ValueError, "Missing DocVQA"):
                prepare_docvqa(root, root / "prepared", [{"question_id": 999}])

    def test_chartqa_joins_image_and_question_not_row_number(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "ChartQA Dataset/test"
            (source / "png").mkdir(parents=True)
            Image.new("RGB", (4, 2), "blue").save(source / "png/example.png")
            rows = [{"imgname": "example.png", "query": "Which?", "label": "Blue"},
                    {"imgname": "example.png", "query": "How many?", "label": "4"}]
            (source / "test_human.json").write_text(json.dumps(rows), encoding="utf-8")
            entries = [{"image_name": "example.png", "question": "How many?"}]
            prepared = prepare_chartqa(root, root / "prepared", entries)
            self.assertEqual(prepared[0]["answers"], ["4"])


if __name__ == "__main__":
    unittest.main()
