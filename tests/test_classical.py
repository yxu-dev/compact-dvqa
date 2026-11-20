import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from compact_dvqa.baselines.classical_ocr import answer_question


class ClassicalAnswers(unittest.TestCase):
    def test_ranked_date(self):
        lines = ["Sent: April 10, 2004", "Received: April 12, 2004"]
        self.assertEqual(answer_question("When was it received?", lines)[0], "April 12, 2004")

    def test_field_and_adjacent_value(self):
        self.assertEqual(answer_question("Which company?", ["Invoice", "Company: Acme"])[0], "Acme")
        self.assertEqual(answer_question("Which company?", ["Company", "Acme"])[0], "Acme")

    def test_no_recognized_text(self):
        self.assertEqual(answer_question("What is the amount?", []), ("", ""))
