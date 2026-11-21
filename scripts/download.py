"""Download model assets and the public data used by Compact Diffusion VQA."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import os
import subprocess
import sys
from urllib.parse import quote
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from compact_dvqa.data import evaluation_manifest, read_json

SOURCES = {
    'assets': 'assets',
    'base-model': 'base_model',
    'vision-model': 'vision_model',
    'docvqa': 'docvqa',
    'chartqa': 'chartqa',
    'tessdata': 'tessdata',
}


def download_plan(source, split='validation', revision=None):
    spec = read_json(ROOT / 'configs/sources.json')[SOURCES[source]]
    plan = {'source': source, 'revision': revision or spec['revision']}
    if source == 'chartqa':
        plan.update(provider='github', url=spec['url'], files=[spec['annotations']] + [
            f"{spec['images']}/{name}" for name in sorted({
                row['image_name'] for row in evaluation_manifest('chartqa')})])
    elif source == 'tessdata':
        plan.update(provider='github', url=spec['url'], files=['eng.traineddata'])
    else:
        plan.update(provider='huggingface', repo_id=spec['id'],
                    repo_type='dataset' if source == 'docvqa' else 'model')
        if source == 'docvqa':
            splits = ['train', 'validation'] if split == 'both' else [split]
            plan['allow_patterns'] = [f"{spec['config']}/{s}-*.parquet" for s in splits]
    return plan


def download_public_file(url, destination):
    """Keep completed files and replace a file only after its download finishes."""
    if destination.is_file():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + '.partial')
    with urlopen(url, timeout=60) as response, temporary.open('wb') as output:
        shutil.copyfileobj(response, output)
        size = response.headers.get('Content-Length')
        if size is not None and output.tell() != int(size):
            raise IOError(f'Incomplete download: {destination.name}')
    temporary.replace(destination)


def download_chartqa_git(plan, destination):
    """Fetch the pinned commit and check out only the selected data files."""
    destination.mkdir(parents=True, exist_ok=True)
    environment = {**os.environ, 'GIT_LFS_SKIP_SMUDGE': '1'}

    def git(*arguments, **kwargs):
        return subprocess.run(['git', '-C', str(destination), *arguments],
                              env=environment, check=True, **kwargs)

    if not (destination / '.git').exists():
        git('init')
        git('remote', 'add', 'origin', plan['url'] + '.git')
    git('config', 'remote.origin.promisor', 'true')
    git('config', 'remote.origin.partialclonefilter', 'blob:none')
    git('fetch', '--depth=1', '--filter=blob:none', 'origin', plan['revision'])
    git('sparse-checkout', 'set', '--no-cone', '--stdin',
        input=''.join('/' + name + '\n' for name in plan['files']), text=True)
    git('checkout', '--detach', plan['revision'])


def download(plan, destination):
    destination = Path(destination)
    if plan['provider'] == 'huggingface':
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=plan['repo_id'], repo_type=plan['repo_type'],
                          revision=plan['revision'], local_dir=str(destination),
                          allow_patterns=plan.get('allow_patterns'), max_workers=4)
    elif plan.get('transport') == 'git':
        download_chartqa_git(plan, destination)
    else:
        repository = plan['url'].removeprefix('https://github.com/')
        base = f"https://raw.githubusercontent.com/{repository}/{plan['revision']}/"

        def fetch(name):
            download_public_file(base + quote(name, safe='/'), destination / name)

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(fetch, plan['files']))
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'download_info.json').write_text(
        json.dumps(plan, indent=2) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', choices=SOURCES, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--split', choices=['validation', 'train', 'both'], default='validation',
                        help='DocVQA splits to download')
    parser.add_argument('--revision', help='Override the revision in configs/sources.json')
    parser.add_argument('--chartqa-transport', choices=['raw', 'git'], default='raw',
                        help='Use raw files or a sparse Git checkout for ChartQA')
    parser.add_argument('--dry-run', action='store_true', help='Show sources and files without downloading')
    args = parser.parse_args()
    if args.source != 'chartqa' and args.chartqa_transport != 'raw':
        parser.error('--chartqa-transport applies only to ChartQA')
    plan = download_plan(args.source, args.split, args.revision)
    if args.source == 'chartqa' and args.chartqa_transport == 'git':
        plan['transport'] = 'git'
    print(json.dumps({**plan, 'output_dir': str(args.output_dir)}, indent=2), flush=True)
    if not args.dry_run:
        download(plan, args.output_dir)
        print(f'Download complete: {args.output_dir}')


if __name__ == '__main__':
    main()
