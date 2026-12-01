# Training language adapters

Train a LoRA adapter using one of the six recipes below, then evaluate its answer
quality and request latency.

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

The JSON configurations specify which language layers receive LoRA adapters, along
with the optimizer, precision, global batch size, and number of training updates.
The asset bundle supplies the prompts, target token IDs, and mask schedules.

Masked cross-entropy (CE) teaches the model to recover hidden target tokens.
EOS is the end-of-sequence token. For MI, SA, FA, and Rainbow, the loss sums CE
over masked positions and divides by the target length times that sample's mask
probability. Samples with no masked positions still count toward the schedule.

dParallel sums the losses from two complementary masks. Each branch averages CE
over masked positions in its active block and adds a weighted entropy term for
correctly predicted tokens. Earlier blocks remain visible; later blocks remain masked.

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

**Optional smoke test.** To test the training setup, run 16 scheduled exposures
(two global batches) in a separate output directory:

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

To train on two GPUs:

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

The trainer saves `checkpoint.pt` every 25 global batches in a full run, every
batch in a smoke run, and at the end of training. Use `--save-every N` to change
the interval. To pause after global batch N, use `--stop-after-batches N`;
N counts from the start of the run, including batches completed before a restart.

To resume, run the same command with the same output directory and training mode,
removing `--stop-after-batches` if used. You can change the GPU count. The checkpoint
restores the adapter, optimizer, scheduler, position in the training schedule, and
random state. After an abrupt stop, any work since the last checkpoint is repeated.

## Evaluate the export

Prepare the evaluation questions and images using the [data guide](DATA.md).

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
