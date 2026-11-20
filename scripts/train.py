"""Train a language adapter from a saved exposure schedule on one node."""
import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from compact_dvqa.data import TrainingBundle, read_json, read_jsonl


def save_atomic(path, payload):
    import torch
    temporary = path.with_suffix('.partial')
    torch.save(payload, temporary)
    temporary.replace(path)


def train(args, rank, world):
    import numpy as np
    import torch
    import torch.distributed as dist
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from compact_dvqa.adapters import initialize_adapter
    from compact_dvqa.model import LLaDAV
    from compact_dvqa.training import accumulate_exposure, finish_batch, seed_execution

    recipe = read_json(args.config)
    config = {**recipe, 'vision_encoder_dtype': 'float16'}
    method = config['model_id']
    checkpoint = args.output_dir / 'checkpoint.pt'
    export = args.output_dir / 'export' / 'adapters' / method
    if checkpoint.is_file() and (export / 'adapter_config.json').is_file() and (export / 'adapter.pt').is_file():
        endpoint = read_json(export / 'adapter_config.json')['endpoint']
        if endpoint['smoke'] != args.smoke or read_json(export / 'training_config.json') != config:
            raise ValueError('This directory contains a completed run with a different recipe or mode')
        if rank == 0:
            print(json.dumps(dict(completed=True, export=str(export), **endpoint)), flush=True)
        return
    bundle = TrainingBundle(args.assets_dir)
    if recipe != bundle.config(method):
        raise ValueError('The training recipe differs from the supplied asset configuration')
    schedule = bundle.schedule(method, smoke=args.smoke)
    batch_size = config['global_batch_size']
    if len(schedule) % batch_size or (not args.smoke and len(schedule) != config['exposures']):
        raise ValueError('The exposure schedule does not cover the configured global batches')
    images = {r['image_id']: args.dataset_root / r['image']
              for r in read_jsonl(args.dataset_root / 'training_images.jsonl')}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(rank)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    seed_execution(config['training_seed'])
    backbone = LLaDAV(args.base_model_path, args.vision_model_path, f'cuda:{rank}')
    model = backbone.model
    seed_execution(config['training_seed'])
    initialize_adapter(model, config['lora'])
    model.config.use_cache = model.model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.train()
    vision_tower = model.get_vision_tower()
    vision_tower.to(dtype=torch.float16).eval()
    parameters = [p for p in model.parameters() if p.requires_grad]
    settings = config['optimizer']
    optimizer = torch.optim.AdamW(parameters, lr=settings['learning_rate'], betas=tuple(settings['betas']),
                                  eps=settings['eps'], weight_decay=settings['weight_decay'])
    warmup = settings['warmup_updates']
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min((step + 1) / warmup, 1.) if warmup else 1.)
    cursor = updates = 0
    if checkpoint.exists():
        payload = torch.load(checkpoint, map_location='cpu')
        if payload['config'] != config or payload['smoke'] != args.smoke:
            raise ValueError('Use the same recipe and training mode to resume this output directory')
        set_peft_model_state_dict(model, payload['adapter'])
        optimizer.load_state_dict(payload['optimizer'])
        scheduler.load_state_dict(payload['scheduler'])
        cursor, updates = payload['exposures'], payload['updates']
        cpu, gpu, numpy_rng, python_rng = payload['rng']
        torch.set_rng_state(cpu)
        torch.cuda.set_rng_state(gpu, rank)
        np.random.set_state(numpy_rng)
        random.setstate(python_rng)
        del payload
    if rank == 0:
        print(json.dumps(dict(method=method, resumed_exposures=cursor, world_size=world,
                              gpu=torch.cuda.get_device_name(rank), scheduled=len(schedule),
                              vision_encoder_dtype=str(vision_tower.dtype))), flush=True)
    limit = len(schedule)
    save_every = args.save_every or (1 if args.smoke else 25)
    if args.stop_after_batches:
        limit = min(limit, args.stop_after_batches * batch_size)
    while cursor < limit:
        batch = schedule[cursor:cursor + batch_size]
        loss = 0.
        for item in batch[rank::world]:
            example = bundle.exposure(item)
            loss += accumulate_exposure(backbone, example, images[example['image_id']], config)
        norm = finish_batch(parameters, optimizer, scheduler, world, settings['gradient_clip'])
        if world > 1:
            value = torch.tensor(loss, dtype=torch.float64, device=rank)
            dist.all_reduce(value)
            loss = value.item()
        cursor += batch_size
        updates += int(norm > 0)
        if rank == 0:
            print(json.dumps(dict(exposures=cursor, updates=updates, loss=loss/batch_size,
                                  gradient_norm=norm)), flush=True)
            if cursor == limit or (cursor // batch_size) % save_every == 0:
                save_atomic(checkpoint, dict(adapter=get_peft_model_state_dict(model),
                            optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                            exposures=cursor, updates=updates, config=config, smoke=args.smoke,
                            rng=(torch.get_rng_state(), torch.cuda.get_rng_state(rank),
                                 np.random.get_state(), random.getstate())))
        if world > 1:
            dist.barrier()
    if rank == 0 and cursor == len(schedule):
        export.mkdir(parents=True, exist_ok=True)
        spec = read_json(args.assets_dir / 'adapters' / method / 'adapter_config.json')
        spec['endpoint'] = dict(exposures=cursor, updates=updates, smoke=args.smoke,
                                passes=cursor / len(bundle.records))
        save_atomic(export / 'adapter.pt', get_peft_model_state_dict(model))
        (export / 'training_config.json').write_text(json.dumps(config, indent=2)+'\n')
        metadata = export / 'adapter_config.partial'
        metadata.write_text(json.dumps(spec, indent=2)+'\n')
        metadata.replace(export / 'adapter_config.json')
        print(json.dumps(dict(export=str(export), **spec['endpoint'])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('config', 'assets-dir', 'dataset-root', 'base-model-path', 'vision-model-path', 'output-dir'):
        parser.add_argument('--'+option, type=Path, required=True)
    parser.add_argument('--devices', type=int, choices=(1, 2, 4), default=1)
    parser.add_argument('--smoke', action='store_true', help='Use the published smoke selection')
    parser.add_argument('--save-every', type=int, help='Checkpoint interval in global batches (full: 25, smoke: 1)')
    parser.add_argument('--stop-after-batches', type=int, help='Pause at this absolute global batch and save')
    args = parser.parse_args()
    if any(n is not None and n < 1 for n in (args.save_every, args.stop_after_batches)):
        parser.error('Batch counts must be positive')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if args.devices > 1 and 'LOCAL_RANK' not in os.environ:
        subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone',
                        f'--nproc-per-node={args.devices}', __file__, *sys.argv[1:]], check=True)
        return
    import torch.distributed as dist
    world = int(os.environ.get('WORLD_SIZE', 1))
    rank = int(os.environ.get('LOCAL_RANK', 0))
    if world != args.devices:
        parser.error('The number of workers must match --devices')
    if world > 1:
        import torch
        torch.cuda.set_device(rank)
        dist.init_process_group('nccl')
    try:
        train(args, rank, world)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
