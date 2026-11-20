"""CPU checks for response diagnostics and the saved-response analysis CLI."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from compact_dvqa.output_analysis import response_diagnostics
from summarize_results import summarize


class OutputAnalysisTests(unittest.TestCase):
    def test_answer_and_eos_tail(self):
        self.assertEqual(response_diagnostics([101, 102, 126348, 126348], 'ATC LIMITED'), {
            'visible_token_length': 2, 'eos_tokens': 2, 'rainbow_padding_tokens': 0,
            'empty_visible_answer': False, 'no_eos': False,
        })

    def test_padding_on_both_sides_of_eos(self):
        result = response_diagnostics([126084, 101, 126348, 126090, 126084], 'answer')
        self.assertEqual(result['visible_token_length'], 2)
        self.assertEqual(result['rainbow_padding_tokens'], 3)
        self.assertEqual(result['eos_tokens'], 1)

    def test_empty_text_and_missing_eos_are_independent(self):
        empty = response_diagnostics([126348, 126348], ' \n')
        missing = response_diagnostics([101, 102], 'answer')
        both = response_diagnostics([126084, 126085], '')
        self.assertEqual((empty['empty_visible_answer'], empty['no_eos']), (True, False))
        self.assertEqual((missing['empty_visible_answer'], missing['no_eos']), (False, True))
        self.assertEqual((both['empty_visible_answer'], both['no_eos']), (True, True))
        self.assertEqual((empty['visible_token_length'], missing['visible_token_length']), (0, 2))

    def test_score_and_summarize_mixed_cpu_gpu(self):
        common = dict(dataset='chartqa', asset_version='train-v1', prompt='Count?', seed=42,
                      repeat=0, attempt='a', references=['4'], latency_seconds=2.0)
        gpu = dict(common, model='sa', hardware={'gpu': 'A100'}, config_name='32-p4',
                   config={'length': 32, 'policy': 'p4'}, nfe=8, peak_memory_bytes=100)
        rows = [
            dict(common, model='classical-ocr', hardware={'cpu': 'CPU'}, config={'oem': 0},
                 sample_id='chartqa:1', text='4'),
            dict(gpu, sample_id='chartqa:1', text='four', token_ids=[123] + [126348] * 31),
            dict(gpu, sample_id='chartqa:2', attempt='b', text='', token_ids=[126348] * 32),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / 'requests-000.jsonl').write_text(
                ''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
            subprocess.run([sys.executable, str(ROOT / 'scripts/evaluate.py'),
                            '--input-dir', str(path)], check=True, capture_output=True, text=True)
            scored = path / 'scored/scores.jsonl'
            scored_rows = [json.loads(line) for line in scored.read_text().splitlines()]
            self.assertNotIn('output_diagnostics', scored_rows[0])
            self.assertEqual(scored_rows[1]['scores']['ra'], 0)
            self.assertEqual(scored_rows[1]['scores']['ra_num'], 1)
            self.assertEqual(scored_rows[1]['output_diagnostics']['visible_token_length'], 1)
            self.assertEqual(scored_rows[2]['output_diagnostics']['empty_visible_answer'], True)
            # The aggregator derives its diagnostics from tokens, not cached statistics.
            scored_rows[1].pop('output_diagnostics')
            scored.write_text(''.join(json.dumps(row) + '\n' for row in scored_rows), encoding='utf-8')
            subprocess.run([sys.executable, str(ROOT / 'scripts/summarize_results.py'),
                            '--batch', 'fixed', str(scored), '--output-dir', str(path / 'analysis')],
                           check=True, capture_output=True, text=True)
            with (path / 'analysis/workpoints.csv').open(encoding='utf-8', newline='') as stream:
                points = list(csv.DictReader(stream))
            cpu, vlm = points
            self.assertEqual(cpu['mean_eos_tokens'], '')
            self.assertEqual(vlm['requests'], '2')
            self.assertEqual(float(vlm['mean_visible_token_length']), .5)
            self.assertEqual(float(vlm['mean_eos_tokens']), 31.5)
            self.assertEqual(vlm['empty_visible_answer_count'], '1')
            self.assertEqual(vlm['no_eos_count'], '0')
            self.assertEqual(float(vlm['mean_seconds']), 2.0)
            self.assertEqual(float(vlm['mean_nfe']), 8.0)
            self.assertEqual(float(vlm['ra_num']), .5)
            self.assertEqual(len(summarize([['first', scored], ['second', scored]])), 4)


if __name__ == '__main__':
    unittest.main()
