import importlib.util
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('download_script', ROOT / 'scripts/download.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class DownloadTests(unittest.TestCase):
    def test_hf_download_preserves_revision_and_split_filter(self):
        plan = module.download_plan('docvqa', split='train')
        snapshot = Mock()
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict('sys.modules', {'huggingface_hub': SimpleNamespace(snapshot_download=snapshot)}):
                module.download(plan, Path(directory))
            snapshot.assert_called_once_with(
                repo_id=plan['repo_id'], repo_type='dataset', revision=plan['revision'],
                local_dir=directory, allow_patterns=['DocVQA/train-*.parquet'], max_workers=4)
            self.assertEqual(json.loads((Path(directory) / 'download_info.json').read_text()), plan)

    def test_fixed_sources_and_split_selection(self):
        sources = json.loads((ROOT / 'configs/sources.json').read_text())
        for name, key in module.SOURCES.items():
            self.assertEqual(module.download_plan(name)['revision'], sources[key]['revision'])
        plan = module.download_plan('docvqa', split='both')
        self.assertEqual(plan['repo_type'], 'dataset')
        self.assertEqual(plan['allow_patterns'], ['DocVQA/train-*.parquet', 'DocVQA/validation-*.parquet'])
        self.assertEqual(module.download_plan('assets', revision='main')['revision'], 'main')

    def test_chartqa_files_match_evaluation_manifest(self):
        plan = module.download_plan('chartqa')
        images = {row['image_name'] for row in module.evaluation_manifest('chartqa')}
        self.assertEqual(len(images), 256)
        self.assertEqual(plan['files'][0], 'ChartQA Dataset/test/test_human.json')
        self.assertEqual({Path(p).name for p in plan['files'][1:]}, images)
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(module, 'download_public_file') as fetch:
                module.download(plan, Path(directory))
            self.assertEqual(fetch.call_count, 257)
            url, destination = fetch.call_args_list[0].args
            self.assertIn('/' + plan['revision'] + '/', url)
            self.assertIn('ChartQA%20Dataset/test/', url)
            self.assertTrue(str(destination).startswith(directory))

    def test_interrupted_file_is_retried_and_completed_file_is_kept(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'image.png'
            short = io.BytesIO(b'ab')
            short.headers = {'Content-Length': '4'}
            with patch.object(module, 'urlopen', return_value=short):
                with self.assertRaises(IOError):
                    module.download_public_file('https://example.org/image.png', target)
            self.assertFalse(target.exists())
            complete = io.BytesIO(b'abcd')
            complete.headers = {'Content-Length': '4'}
            with patch.object(module, 'urlopen', return_value=complete):
                module.download_public_file('https://example.org/image.png', target)
            self.assertEqual(target.read_bytes(), b'abcd')
            self.assertFalse(target.with_name('image.png.partial').exists())
            with patch.object(module, 'urlopen') as request:
                module.download_public_file('https://example.org/image.png', target)
            request.assert_not_called()

    def test_tessdata_download_uses_pinned_legacy_english_file(self):
        plan = module.download_plan('tessdata')
        self.assertEqual(plan['files'], ['eng.traineddata'])
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(module, 'download_public_file') as fetch:
                module.download(plan, Path(directory))
            fetch.assert_called_once_with(
                'https://raw.githubusercontent.com/tesseract-ocr/tessdata/'
                + plan['revision'] + '/eng.traineddata',
                Path(directory) / 'eng.traineddata')


if __name__ == '__main__':
    unittest.main()
