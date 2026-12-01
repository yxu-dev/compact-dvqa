# Compact Diffusion VQA

Efficient diffusion-based visual question answering through compact response adaptation.

Masked diffusion models fill a response canvas through repeated parallel token predictions.
Although visual question answering (VQA) often requires only a short answer, directly
shortening the response canvas can severely degrade answer quality.

Compact Diffusion VQA adapts LLaDA-V to answer visual questions within a shorter
response canvas. Short-Answer Adaptation (SA)
learns a 32-token target consisting of the answer and its end-of-sequence (EOS) tail.
Full + Compact Adaptation (FA) jointly learns 128-token full responses and 32-token
compact targets in a shared language adapter. The visual encoder and multimodal
connector remain frozen.

This repository provides a reproducible training and evaluation pipeline based on
Low-Rank Adaptation (LoRA), with trained adapters and training assets available on
Hugging Face.

[Model and training assets on Hugging Face](https://huggingface.co/ThomasXu/compact-dvqa-assets)

## Training methods

| Model | Training target |
|---|---|
| Original LLaDA-V (`base`) | Pretrained model without adaptation |
| Full-Response Adaptation (`mi`) | Full 128-token response |
| Short-Answer Adaptation (`sa`, ours) | 32-token answer and EOS tail |
| Full + Compact Adaptation (`fa`, ours) | Full and compact views with equal exposure counts |
| dParallel (`dparallel-32`, `dparallel-128`) | Complementary masks and certainty-forcing loss |
| Rainbow Padding (`rainbow`) | Answer, one EOS, and a cyclic padding tail |

The training bundle contains 2,328 successful-response records from 1,372 DocVQA
training document groups, with saved targets and exposure schedules for all six
adapter recipes.

SA and FA use standard masked cross-entropy to recover masked target tokens, including
the EOS tail. Both generate answers directly within a 32-token canvas.
FA additionally retains supervision
from full responses within the same adapter.

The dParallel and Rainbow Padding baselines adapt their respective training approaches
to the same visual question answering setting.

Training supports one, two, or four GPUs on a single machine, checkpoint recovery,
and adapter export. Each recipe starts from the public LLaDA-V backbone with a newly
initialized LoRA adapter. The provided trained adapters can also be used directly
for evaluation.

## Evaluation

Evaluation measures whether compact response adaptation preserves answer quality
while reducing inference cost.

- **DocVQA:** 128 validation documents, evaluated using Average Normalized Levenshtein Similarity (ANLS) and normalized exact match (EM).
- **ChartQA:** 256 human-authored test questions, evaluated using Relaxed Accuracy (RA) and normalized exact match (EM). ChartQA is not used for project training and measures cross-dataset transfer.
- **Efficiency:** Mean request latency and Number of Function Evaluations (NFE).

A classical OCR pipeline based on OpenCV preprocessing, Tesseract Legacy OCR,
BM25 retrieval, and rule-based answer extraction provides an additional baseline.

The fixed-budget VLM experiments compare three generation configurations:

| Configuration | Canvas length | Tokens committed per step | NFE |
|---|---:|---:|---:|
| Compact (`32-p4`) | 32 | 4 | 8 |
| Matched-NFE (`128-p16`) | 128 | 16 | 8 |
| Full (`128-p4`) | 128 | 4 | 32 |

All VLM configurations use Elastic-Cache. The compact and matched-NFE configurations
compare different response spaces at the same number of model evaluations.
Fréchet Profile Decoding (FPD) is additionally evaluated on SA and FA to study
adaptive parallel commitment.

The evaluation runner saves generated answers, per-request latency, NFE, and response
tokens for offline scoring, quality-latency plots, and response-canvas analysis.

## Main results

Representative fixed-budget results on NVIDIA H20-3e GPUs:

| Model | Budget | DocVQA ANLS ↑ | Latency ↓ | ChartQA RA ↑ | Latency ↓ |
|---|---|---:|---:|---:|---:|
| Original LLaDA-V | 128/P4 | 74.59% | 14.073 s | 73.44% | 12.232 s |
| Original LLaDA-V | 32/P4 | 4.92% | 4.454 s | 5.47% | 3.885 s |
| MI | 128/P16 | 81.55% | 6.199 s | 72.27% | 5.124 s |
| Rainbow Padding | 32/P4 | 86.88% | 4.358 s | 70.70% | 3.668 s |
| **SA (ours)** | **32/P4** | **86.47%** | **4.158 s** | **73.83%** | **3.449 s** |
| **FA (ours)** | **32/P4** | **85.05%** | **4.155 s** | **75.39%** | **3.564 s** |

All results use the fixed DocVQA and ChartQA evaluation subsets, Elastic-Cache,
and batch size 1. Latency measures the mean request time, including visual
preprocessing, visual encoding, language generation, and text decoding.

- **Compact response adaptation.** Directly shortening the original model's canvas
  from 128 to 32 tokens reduces latency but severely degrades answer quality.
  SA and FA restore compact-canvas performance while achieving approximately
  3.4–3.6× speedup over the original full-canvas model on the two evaluation subsets.
- **Matched-NFE comparison.** At the same eight model evaluations, SA improves
  DocVQA ANLS by 4.92 percentage points over MI while reducing latency from
  6.199 s to 4.158 s. On ChartQA, FA answers eight additional questions correctly
  and reduces latency from 5.124 s to 3.564 s.
- **Adaptive decoding.** Combining FA with FPD (δ = 0.60) further achieves
  91.74% ANLS on DocVQA in 2.729 s and 81.64% RA on ChartQA in 1.913 s,
  with an average of 2.80 and 2.23 model evaluations, respectively.

## Getting started

Follow the [installation guide](docs/INSTALL.md) to set up the environment, then prepare
the models and datasets using the [data guide](docs/DATA.md). Run the commands below
from the repository root.

### Train a language adapter

To train the full + compact adapter on one GPU:

```bash
python scripts/train.py \
  --config configs/training/fa.json \
  --base-model-path /path/to/llada-v \
  --vision-model-path /path/to/siglip2 \
  --assets-dir /path/to/compact-dvqa-assets \
  --dataset-root /path/to/prepared-data \
  --output-dir /path/to/runs/fa
```

The trained weights are saved to `/path/to/runs/fa/export/adapters/fa/adapter.pt`,
alongside their configuration. See the [training guide](docs/TRAINING.md) for other
recipes, multi-GPU training, and resuming a run.

### Generate answers and evaluate

Evaluate the FA adapter trained above on DocVQA with a 32-token canvas:

```bash
python scripts/generate.py \
  --base-model-path /path/to/llada-v \
  --vision-model-path /path/to/siglip2 \
  --assets-dir /path/to/runs/fa/export --asset-version fa-run \
  --samples /path/to/prepared-data/docvqa_all.jsonl --dataset docvqa \
  --models fa --configs 32-p4 \
  --output-dir /path/to/predictions/fa-run

python scripts/evaluate.py --input-dir /path/to/predictions/fa-run
```

Scores and mean request times are saved to
`/path/to/predictions/fa-run/scored/summary.json`.

To evaluate the provided FA adapter without retraining, set
`--assets-dir /path/to/compact-dvqa-assets` and omit `--asset-version fa-run`.

See the [generation and scoring guide](docs/EVALUATION.md) for other models,
datasets, decoding settings, and result analysis.

## Further documentation

- [Classical OCR](docs/CLASSICAL.md): CPU baseline setup, generation, and scoring.
- [Source versions](configs/sources.json): pinned model, dataset, and asset revisions.

## Acknowledgements

This project builds on LLaDA-V and Elastic-Cache, with training baselines adapted
from dParallel and Rainbow Padding. Fréchet Profile Decoding (FPD) is used for
additional adaptive decoding experiments.

Third-party code retains its original licenses and attribution. See
[Upstream references](docs/UPSTREAM.md) for sources, versions, and implementation
details.
