"""Aggregate scored requests by measurement batch and plot quality against latency."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import re
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from compact_dvqa.output_analysis import response_diagnostics

METRICS = ('anls', 'ra', 'em', 'ra_num', 'em_num')


def summarize(batches):
    groups = defaultdict(dict)
    for batch, *files in batches:
        for path in files:
            with Path(path).open(encoding='utf-8') as stream:
                for line in stream:
                    row = json.loads(line)
                    hardware = row['hardware']
                    device_type = 'gpu' if 'gpu' in hardware else 'cpu'
                    key = (batch, row['dataset'], row['model'], row['asset_version'],
                           json.dumps(row['config'], sort_keys=True), row['seed'], row['repeat'],
                           device_type, hardware[device_type])
                    sample = row['sample_id']
                    if sample in groups[key]:
                        raise ValueError(f'Duplicate {sample} in {batch} for {row["model"]} / {key[4]}')
                    groups[key][sample] = row
    results = []
    for key, samples in groups.items():
        batch, dataset, model, assets, config, seed, repeat, device_type, device = key
        rows = list(samples.values())
        result = dict(batch=batch, dataset=dataset, model=model, asset_version=assets,
                      config_name=rows[0].get('config_name') or model, config=config, seed=seed,
                      repeat=repeat, device_type=device_type, hardware=device, requests=len(rows),
                      mean_seconds=mean(r['latency_seconds'] for r in rows),
                      mean_nfe=mean(r['nfe'] for r in rows) if device_type == 'gpu' else None,
                      attempts=json.dumps(sorted({r['attempt'] for r in rows})))
        for metric in METRICS:
            if metric in rows[0]['scores']:
                result[metric] = mean(r['scores'][metric] for r in rows)
        if device_type == 'gpu':
            diagnostics = [response_diagnostics(r['token_ids'], r['text']) for r in rows]
            for field in ('visible_token_length', 'eos_tokens', 'rainbow_padding_tokens'):
                result['mean_' + field] = mean(d[field] for d in diagnostics)
            for field in ('empty_visible_answer', 'no_eos'):
                result[field + '_count'] = sum(d[field] for d in diagnostics)
        results.append(result)
    return results


def plot(results, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    panels = defaultdict(list)
    for row in results:
        panels[row['dataset'], row['hardware']].append(row)
    for (dataset, hardware), rows in sorted(panels.items()):
        metric = 'anls' if dataset == 'docvqa' else 'ra'
        batches = sorted({r['batch'] for r in rows})
        fig, axes = plt.subplots(1, len(batches), figsize=(4.5 * len(batches) + 2, 4.5),
                                 layout='constrained', sharey=True, sharex=True, squeeze=False)
        fig.suptitle(f'{dataset}  |  {hardware}')
        variants = defaultdict(set)
        for row in rows:
            variants[row['model']].add((row['asset_version'], row['seed'], row['repeat']))

        def model_label(row):
            model = row['model']
            if len(variants[model]) == 1:
                return model
            return f"{model} ({row['asset_version']}, seed {row['seed']}, repeat {row['repeat']})"

        models = sorted({model_label(r) for r in rows})
        configs = sorted({r['config_name'] for r in rows})
        palette = plt.get_cmap('tab20')
        colors = {model: palette(i % 20) for i, model in enumerate(models)}
        shapes = ('o', '^', 's', 'D', 'v', 'P', 'X', '*')
        markers = {cfg: shapes[i % len(shapes)] for i, cfg in enumerate(configs)}
        for ax, batch in zip(axes[0], batches):
            items = [r for r in rows if r['batch'] == batch]
            sizes = ', '.join(str(n) for n in sorted({r['requests'] for r in items}))
            for row in items:
                ax.scatter(row['mean_seconds'], 100 * row[metric], s=62, alpha=.84,
                           marker=markers[row['config_name']], color=colors[model_label(row)])
            ax.set(xlabel='Mean request latency (s)', title=f'{batch}  (n = {sizes})',
                   ylim=(-2, 102))
            ax.grid(alpha=.2)
        axes[0, 0].set_ylabel(f'{metric.upper()} (%)')
        handles = [Line2D([], [], color=colors[m], marker='o', ls='', label=m) for m in models]
        handles.extend(Line2D([], [], color='0.3', marker=s, ls='', label=c)
                       for c, s in markers.items())
        axes[0, -1].legend(handles=handles, loc='center left', bbox_to_anchor=(1.01, .5),
                           frameon=False)
        device_name = re.sub(r'[^a-z0-9]+', '-', hardware.lower()).strip('-')
        fig.savefig(output / f'{dataset}_{device_name}.png', dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', action='append', nargs='+', required=True,
                        metavar='NAME_OR_FILE', help='A batch name followed by its scored JSONL files')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--plot', action='store_true', help='Plot timing batches separately for each dataset and device')
    args = parser.parse_args()
    if any(len(batch) < 2 for batch in args.batch):
        parser.error('Each --batch needs a name and at least one file')
    results = summarize(args.batch)
    if not results:
        parser.error('No scored requests found')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(k for result in results for k in result if k not in METRICS)) + list(METRICS)
    with (args.output_dir / 'workpoints.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(results)
    if args.plot:
        plot(results, args.output_dir)


if __name__ == '__main__':
    main()
