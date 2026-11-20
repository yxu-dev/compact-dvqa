# Training language adapters

Train a language adapter, export its weights, then evaluate its visual answers and
request latency. Choose one recipe and one device configuration for a run; the
single-GPU, multi-GPU, and smoke commands are alternatives.

Download the [adapter and training assets](https://huggingface.co/ThomasXu/compact-dvqa-assets)
and prepare the DocVQA training images as described in [Data and training assets](DATA.md).
Start with the public LLaDA-V and SigLIP2 checkpoints. A new run initializes a language
LoRA; a resumed run restores its saved state. The vision encoder, multimodal connector,
and backbone weights remain frozen.

| Configuration in `configs/training/` | Saved targets and objective | Full run |
|---|---|---|
| `mi.json` | Masked CE on full 128-token responses | 582 updates |
| `sa.json` | Masked CE on 32-token answers and their EOS tail | 582 updates |
| `fa.json` | Shared adapter for full and compact views, one exposure per view per record | 582 updates |
| `dparallel-32.json` | Compact targets, two complementary masks on the active 32-token block | 1,746 updates |
| `dparallel-128.json` | Full targets, two complementary masks on one scheduled block of 32 | 1,746 updates |
| `rainbow.json` | Compact answer, one EOS, then cyclic padding targets | 582 updates |

The six JSON files specify the language projections, optimizer, precision,
global batch, and training endpoint. Masks, prompts and target IDs come from
the bundle. Masked cross-entropy (CE) trains the model to recover target tokens
at masked positions. EOS denotes the end-of-sequence token. Ordinary masked CE sums
the loss at masked positions and divides
by target length times the exposure's mask probability. Empty masks retain
their place in the schedule. dParallel sums the two branch losses. Each branch
averages CE over its masked block positions and adds a weighted entropy term
over the correctly predicted subset. Earlier blocks remain visible and later
blocks remain masked.

## Full run and smoke training

During training, the frozen vision encoder runs in FP16, the language backbone
uses BF16, and the trainable LoRA parameters use FP32. The training checkpoint
and exported training configuration record the vision encoder precision.

**Full training example: FA on one GPU.** From the repository root, run:

```bash
python scripts/train.py \
  --config configs/training/fa.json \
  --base-model-path /path/to/llada-v \
  --vision-model-path /path/to/siglip2 \
  --assets-dir /path/to/compact-dvqa-assets \
  --dataset-root /path/to/prepared-data \
  --output-dir /path/to/runs/fa
```

Switch the JSON configuration to train a different method. Each independent run has
its own output directory. The full command runs to the recipe's training endpoint.

**Optional smoke test.** This exercises the training path with 16 scheduled exposures
(two global batches). It is a short functional check, not a prerequisite for full
training. Use a separate destination:

```bash
python scripts/train.py \
  --config configs/training/fa.json \
  --base-model-path /path/to/llada-v \
  --vision-model-path /path/to/siglip2 \
  --assets-dir /path/to/compact-dvqa-assets \
  --dataset-root /path/to/prepared-data \
  --output-dir /path/to/runs/fa-smoke --smoke
```

Training uses seed 44. MI, SA, FA, and Rainbow each process 4,656 exposures over two
passes; dParallel processes 13,968 exposures over six passes. FA gives each record
one full and one compact exposure. The saved schedules define the random masks and
view assignments, while the recipe defines the optimizer and loss.

## Devices and recovery

The default is one visible CUDA device. Use `--devices 2` or `--devices 4`
for one process per GPU on the same node. Set `CUDA_VISIBLE_DEVICES` to choose
the GPUs. Every optimizer step uses eight exposures across all ranks, with one
exposure per GPU at a time. For example, two GPUs each process four exposures
before their gradients are summed and clipped.

**Two-GPU alternative to the single-GPU command above:**

```bash
CUDA_VISIBLE_DEVICES=0,1 python scripts/train.py \
  --config configs/training/fa.json \
  --base-model-path /path/to/llada-v \
  --vision-model-path /path/to/siglip2 \
  --assets-dir /path/to/compact-dvqa-assets \
  --dataset-root /path/to/prepared-data \
  --output-dir /path/to/runs/fa --devices 2
```

For four GPUs, use `CUDA_VISIBLE_DEVICES=0,1,2,3` and `--devices 4`. The default
single-GPU run accumulates eight exposures per update, a two-GPU run accumulates
four per GPU, and a four-GPU run accumulates two per GPU.

The trainer atomically replaces `checkpoint.pt` every 25 global batches in a
full run, every batch in a smoke run, and at the endpoint. Set
`--save-every N` to change the interval. For a planned
pause, `--stop-after-batches N` saves at that absolute global batch boundary.
**After interruption:** run the same command with the same output directory and training
mode, removing the pause option. The device count may change. Recovery restores
the adapter, optimizer, scheduler, exposure cursor and random state. Following
an abrupt stop, work since the latest saved boundary is repeated.

## Evaluate the export

After training, prepare the evaluation dataset described in [Data](DATA.md) if it is
not already available. Generation reads the prepared evaluation questions and images.

Training writes the final inference weights and configuration to
`export/adapters/<model>/` beneath the run directory. For example, evaluate a
newly trained full-and-compact adapter with:

```bash
python scripts/generate.py \
  --base-model-path /path/to/llada-v --vision-model-path /path/to/siglip2 \
  --assets-dir /path/to/runs/fa/export --asset-version fa-run \
  --samples /path/to/prepared-data/docvqa_all.jsonl --dataset docvqa \
  --models fa --configs 32-p4 --output-dir /path/to/predictions/fa-run
```

Next, run `scripts/evaluate.py` with `--input-dir` pointing to the same prediction
directory, `/path/to/predictions/fa-run` in this example. It writes task scores and
mean request times to `scored/summary.json`. [Generation and scoring](EVALUATION.md#offline-scoring-and-timing)
describes the metrics and optional aggregation of multiple runs. Scoring reads the
saved responses and requires no GPU.

Use a separate prediction directory for each trained export. A smoke export
records its actual exposure and update counts and is suitable for testing the
loading and generation interface.
