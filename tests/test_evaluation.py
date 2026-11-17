"""CPU checks for benchmark conventions and interrupted request recovery."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from compact_dvqa.journal import Journal, request_key
from compact_dvqa.scoring import anls, extract_answer, prompt_for, relaxed_correctness, score


class EvaluationTests(unittest.TestCase):
    def test_answer_extraction(self):
        self.assertEqual(extract_answer('A long explanation.\nAnswer: ATC LIMITED.'), 'atc limited')
        self.assertEqual(extract_answer('Answer: wrong\nFinal answer is 1985.'), '1985')
        self.assertEqual(extract_answer('explanation\n42'), '42')
        self.assertEqual(extract_answer(''), '')

    def test_benchmark_edges(self):
        self.assertEqual(anls('abcd', ['abxy']), .5)
        self.assertEqual(anls('abcd', ['axyz']), 0)
        self.assertTrue(relaxed_correctness('25%', '0.25'))
        self.assertFalse(relaxed_correctness('0.0', '0'))
        result = score('twenty one', ['21'], 'chartqa')
        self.assertEqual((result['ra'], result['ra_num']), (0, 1))
        self.assertEqual(score('twenty one people', ['21'], 'chartqa')['ra_num'], 0)

    def test_task_prompt(self):
        self.assertIn('single word or phrase', prompt_for('When?', 'docvqa'))
        self.assertNotIn('single word or phrase', prompt_for('When?', 'chartqa'))

    def test_request_recovery(self):
        row = dict(sample_id='q1', dataset='docvqa', model='sa', asset_version='train-v1',
                   config={'length': 32, 'policy': 'p4'}, prompt='Question', seed=42, repeat=0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'requests-000.jsonl'
            journal = Journal(path)
            journal.append(row)
            with path.open('ab') as stream:
                stream.write(b'{"sample_id":')
            resumed = Journal(path)
            self.assertEqual(resumed.rows, [row])
            resumed.append({**row, 'hardware': 'another GPU', 'attempt': 'new attempt'})
            self.assertEqual(len(path.read_text().splitlines()), 1)
            resumed.append({**row, 'sample_id': 'q2'})
            self.assertEqual(len(Journal(path).rows), 2)
            self.assertNotEqual(request_key(row), request_key({**row, 'repeat': 1}))
            self.assertNotEqual(request_key(row), request_key({**row, 'config': {'length': 128, 'policy': 'p4'}}))


if __name__ == '__main__':
    unittest.main()
