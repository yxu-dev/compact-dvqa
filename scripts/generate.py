"""Generate resumable DocVQA or ChartQA answers with Elastic decoding."""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from compact_dvqa.data import ROOT, read_json, read_jsonl
from compact_dvqa.journal import Journal, request_key
from compact_dvqa.scoring import prompt_for

MODELS = ['base', 'mi', 'sa', 'fa', 'dparallel-32', 'dparallel-128', 'rainbow']


def software():
    def revision(path):
        result = subprocess.run(['git', '-C', str(path), 'rev-parse', 'HEAD'], capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else 'unavailable'
    return {'repository': revision(ROOT),
            'llada_v': revision(ROOT / 'third_party/llada-v'),
            'elastic_cache': revision(ROOT / 'third_party/elastic-cache'),
            'packages': {name: importlib.metadata.version(name) for name in
                         ('torch', 'transformers', 'peft', 'numpy')}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-model-path', type=Path, required=True)
    parser.add_argument('--vision-model-path', type=Path, required=True)
    parser.add_argument('--assets-dir', type=Path, required=True)
    parser.add_argument('--asset-version', default='train-v1', help='Published adapter asset version')
    parser.add_argument('--samples', type=Path, required=True)
    parser.add_argument('--dataset', choices=['docvqa', 'chartqa'], required=True)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=MODELS)
    parser.add_argument('--configs', nargs='+', default=['32-p4', '128-p16', '128-p4'])
    parser.add_argument('--generation-config', type=Path, default=ROOT / 'configs/generation.json')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--limit', type=int, help='Maximum samples, selected before sharding')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--repeat', type=int, default=0, help='Explicit independent measurement identity')
    parser.add_argument('--device', default='cuda:0', help='Logical device within CUDA_VISIBLE_DEVICES')
    parser.add_argument('--dry-run', action='store_true', help='List pending work without loading a model')
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        parser.error('shard-index must be in [0, num-shards)')
    if args.limit is not None and args.limit < 1:
        parser.error('limit must be positive')
    presets = read_json(args.generation_config)
    for name in args.configs:
        if name not in presets:
            parser.error(f'Unknown generation config: {name}')
        config = presets[name]
        if config['policy'] not in ('p4', 'p16', 'fpd') or config['length'] not in (32, 128):
            parser.error(f'Unsupported generation config: {name}')
    sources = read_json(ROOT / 'configs/sources.json')
    entries = read_jsonl(args.samples)[:args.limit]
    if any(not entry['sample_id'].startswith(args.dataset + ':') for entry in entries):
        parser.error('The prepared sample IDs do not match --dataset')
    entries = [entry for index, entry in enumerate(entries) if index % args.num_shards == args.shard_index]
    # Read all shards so a resumed job can change the shard count without replaying completed requests.
    completed = set()
    for path in args.output_dir.glob('requests-*.jsonl'):
        if args.dry_run or path.name != f'requests-{args.shard_index:03d}.jsonl':
            for line in path.read_bytes().splitlines(keepends=True):
                if line.endswith(b'\n'):
                    completed.add(request_key(json.loads(line)))
        else:
            completed.update(Journal(path).completed)
    pending = []
    for model in dict.fromkeys(args.models):
        for name in dict.fromkeys(args.configs):
            for entry in entries:
                request = {'sample_id': entry['sample_id'], 'dataset': args.dataset,
                           'model': model, 'asset_version': args.asset_version,
                           'config': presets[name], 'config_name': name,
                           'prompt': prompt_for(entry['question'], args.dataset),
                           'seed': args.seed, 'repeat': args.repeat}
                if request_key(request) not in completed:
                    pending.append((request, entry))
    print(json.dumps({'pending_requests': len(pending), 'already_saved': len(completed),
                      'shard_index': args.shard_index, 'num_shards': args.num_shards}), flush=True)
    if args.dry_run or not pending:
        return

    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import numpy as np
    import torch
    from PIL import Image
    from compact_dvqa.adapters import load_adapter, remove_adapter
    from compact_dvqa.model import LLaDAV

    torch.cuda.set_device(args.device)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = LLaDAV(args.base_model_path, args.vision_model_path, args.device)
    journal = Journal(args.output_dir / f'requests-{args.shard_index:03d}.jsonl')
    attempt = datetime.now(timezone.utc).isoformat()
    metadata = {'attempt': attempt, 'software': software(), 'sources': sources,
                'hardware': {'gpu': torch.cuda.get_device_name(args.device),
                             'memory_bytes': torch.cuda.get_device_properties(args.device).total_memory,
                             'cuda': torch.version.cuda},
                'precision': 'bfloat16', 'temperature': 0.0, 'cache': 'elastic',
                'deterministic_algorithms': 'warn_only',
                'cublas_workspace_config': os.environ['CUBLAS_WORKSPACE_CONFIG']}
    current = None
    adapter_config = None
    for index, (request, entry) in enumerate(pending, 1):
        if request['model'] != current:
            if request['model'] == 'base':
                remove_adapter(model.model)
                adapter_config = None
            else:
                adapter_config = load_adapter(model.model, args.assets_dir / 'adapters' / request['model'])
            current = request['model']
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        with Image.open(args.samples.parent / entry['image']) as opened:
            image = opened.convert('RGB')
        torch.cuda.reset_peak_memory_stats(args.device)
        torch.cuda.synchronize(args.device)
        start = time.perf_counter()
        result = model.generate(image, request['prompt'], request['config'])
        torch.cuda.synchronize(args.device)
        elapsed = time.perf_counter() - start
        row = {**request, **metadata, **result, 'references': entry['answers'],
               'sample': {k: v for k, v in entry.items() if k not in ('image', 'answers')},
               'adapter_config': adapter_config, 'latency_seconds': elapsed,
               'peak_memory_bytes': torch.cuda.max_memory_allocated(args.device)}
        journal.append(row)
        print(json.dumps({'completed_this_attempt': index, 'pending_at_start': len(pending),
                          'sample_id': request['sample_id'], 'model': current,
                          'config': request['config_name'], 'nfe': result['nfe'],
                          'seconds': elapsed, 'text': result['text']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
