"""Score saved responses without model loading or GPU generation."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from compact_dvqa.data import write_jsonl
from compact_dvqa.journal import request_key
from compact_dvqa.output_analysis import response_diagnostics
from compact_dvqa.scoring import score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, required=True)
    parser.add_argument('--shard-index', type=int, help='Score only the selected shard')
    parser.add_argument('--output-dir', type=Path, help='Defaults to input-dir/scored')
    args = parser.parse_args()
    destination = args.output_dir or args.input_dir / 'scored'
    rows, seen = [], set()
    pattern = 'requests-*.jsonl' if args.shard_index is None else f'requests-{args.shard_index:03d}.jsonl'
    for path in sorted(args.input_dir.glob(pattern)):
        for line in path.read_bytes().splitlines(keepends=True):
            if not line.endswith(b'\n'):
                continue
            row = json.loads(line)
            key = request_key(row)
            if key in seen:
                raise ValueError(f'Duplicate completed request: {row["sample_id"]} / {row["model"]}')
            seen.add(key)
            scored = {**row, 'scores': score(row['text'], row['references'], row['dataset'])}
            if 'gpu' in row['hardware']:
                scored['output_diagnostics'] = response_diagnostics(row['token_ids'], row['text'])
            rows.append(scored)
    if not rows:
        parser.error('No completed requests found')
    write_jsonl(destination / 'scores.jsonl', rows)
    groups = defaultdict(list)
    for row in rows:
        identity = {key: row[key] for key in ('dataset', 'model', 'asset_version', 'config', 'seed', 'repeat')}
        if 'gpu' in row['hardware']:
            identity.update(gpu=row['hardware']['gpu'], attempt=row['attempt'])
        else:
            identity.update(cpu=row['hardware']['cpu'])
        groups[json.dumps(identity, sort_keys=True)].append(row)
    summary = []
    for key, items in groups.items():
        metrics = ('anls', 'ra', 'em', 'ra_num', 'em_num')
        result = {**json.loads(key), 'requests': len(items)}
        result['quality'] = {metric: sum(item['scores'][metric] for item in items) / len(items)
                             for metric in metrics if metric in items[0]['scores']}
        fields = ('latency_seconds', 'nfe', 'peak_memory_bytes') if 'gpu' in result else ('latency_seconds',)
        for field in fields:
            result['mean_' + field] = sum(item[field] for item in items) / len(items)
        summary.append(result)
    (destination / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'scored_requests': len(rows), 'groups': len(summary), 'output': str(destination)}))


if __name__ == '__main__':
    main()
