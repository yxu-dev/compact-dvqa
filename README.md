# Compact Diffusion VQA

Efficient diffusion-based visual question answering through compact response adaptation.

Masked diffusion models fill a response canvas through repeated parallel token predictions.
Compact Diffusion VQA trains LLaDA-V to answer within a shorter canvas. Short-answer
adaptation (SA) learns a 32-token answer and its end-of-sequence (EOS) tail. Full + compact
adaptation (FA) combines this target with a 128-token full response in a shared language
adapter. The visual encoder and multimodal connector remain frozen.

The project provides a complete training and evaluation pipeline: prepare visual training
data, train language adapters with Low-Rank Adaptation (LoRA), generate answers under
different response budgets, and measure answer quality and request latency.

[Model and training assets on Hugging Face](https://huggingface.co/ThomasXu/compact-dvqa-assets)

## Training methods

| Model | Training target |
|---|---|
| Original LLaDA-V (`base`) | Pretrained model |
| Full-response adaptation (`mi`) | Full 128-token response |
| Short-answer adaptation (`sa`) | 32-token answer and EOS tail |
| Full + compact adaptation (`fa`) | Full and compact views with equal exposure counts |
| dParallel (`dparallel-32`, `dparallel-128`) | Complementary masks and certainty-forcing loss |
| Rainbow Padding (`rainbow`) | Answer, one EOS, and a cyclic tail |

The training bundle contains 2,328 successful-response records from 1,372 DocVQA document
groups, with saved targets and exposure schedules for all six adapter recipes. SA trains
directly on compact answers and their EOS tail. FA assigns equal training opportunities
to full and compact targets. Both use ordinary masked cross-entropy to recover target
tokens at masked positions. At inference, either adapter can answer directly within a
32-token canvas.

Full training supports one, two, or four GPUs on one machine, checkpoint recovery, and
adapter export. A new run starts from the public LLaDA-V backbone with a newly initialized
LoRA; a resumed run restores its saved training state. The provided `adapter.pt` weights
also allow direct use of the trained models.

## Quality and efficiency evaluation

Evaluation tests whether compact response training preserves visual answer quality while
reducing inference cost. Fixed subsets cover 128 DocVQA documents and 256 ChartQA images;
ChartQA measures transfer beyond the DocVQA training data. A legacy OCR pipeline provides
a classical baseline.

The VLM configurations compare a compact canvas (32 tokens, 8 model evaluations), a long
canvas at the same number of evaluations (128 tokens, 8 evaluations), and a full budget
(128 tokens, 32 evaluations). Generation combines Elastic-Cache with fixed-count
commitment or Fréchet Profile Decoding (FPD). Generated responses include per-request
timing and support offline scoring, quality-latency plots, and response-canvas analysis.

## Getting started

Run `python scripts/*.py` from the repository root. The VLM and classical OCR environments
have separate Conda definitions. For H20, H100 and H200 GPUs, use the CUDA 12.4 VLM
environment in the [installation guide](docs/INSTALL.md); the CUDA 12.1 environment
remains available for A100 and A800 GPUs.

### 1. Install and prepare inputs

Follow [Installation](docs/INSTALL.md) to create the VLM environment, then
[Model assets and public data](docs/DATA.md) to download the base model, visual encoder,
and training bundle. Prepare DocVQA training images and the evaluation datasets you plan
to use. The asset download from that guide is shown here for convenience; run it once
for your chosen destination after authenticating with Hugging Face:

```bash
python scripts/download.py --source assets --output-dir /path/to/compact-dvqa-assets
```

### 2. Train a language adapter

Choose a recipe in `configs/training/`. For example, run full FA training on one GPU:

```bash
python scripts/train.py \
  --config configs/training/fa.json \
  --base-model-path /path/to/llada-v \
  --vision-model-path /path/to/siglip2 \
  --assets-dir /path/to/compact-dvqa-assets \
  --dataset-root /path/to/prepared-data \
  --output-dir /path/to/runs/fa
```

[Training language adapters](docs/TRAINING.md) describes all six objectives, full training
schedules, multi-GPU execution, recovery, and optional smoke training. The final FA
weights are written to `/path/to/runs/fa/export/adapters/fa/adapter.pt` alongside their
configuration.

### 3. Generate answers and evaluate

Use the trained export with `scripts/generate.py`, then score the saved answers with
`scripts/evaluate.py`. For the FA example, set `--assets-dir /path/to/runs/fa/export`
and `--models fa` when generating. [Evaluate the export](docs/TRAINING.md#evaluate-the-export)
gives the generation command; [Generation and scoring](docs/EVALUATION.md) covers deployment
configurations, per-request recovery, scoring, timing, and result aggregation.

**Using the provided weights.** To evaluate the published adapters directly, use
`/path/to/compact-dvqa-assets` as the generation asset directory. This route needs the
model components and prepared evaluation data; training images and a new training run
are unnecessary.

**Classical baseline.** [Classical OCR](docs/CLASSICAL.md) describes the separate CPU
environment, recognition model, generation, and scoring workflow.

Smoke runs, dry runs, smaller subsets, and plots are optional. Replace `/path/to/...`
with your own directories and use the same prepared inputs across the commands that
consume them.

Model weights, downloaded data, checkpoints, and generated outputs use caller-selected
paths outside the source checkout. [Source versions](configs/sources.json) identify the
public weights, data, and asset release. [Upstream references](docs/UPSTREAM.md) describe
the four code dependencies and their roles.
