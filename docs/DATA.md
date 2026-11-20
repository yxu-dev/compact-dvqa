# Model assets and public data

[`configs/sources.json`](../configs/sources.json) records the base model, visual
encoder, official datasets, and [Compact Diffusion VQA assets](https://huggingface.co/ThomasXu/compact-dvqa-assets).
Run the following commands from the repository root in the VLM environment selected
in the [installation guide](INSTALL.md).

For the complete training and evaluation pipeline, download the model components and
training assets, prepare DocVQA training images, then prepare the evaluation datasets
you will use. Training and evaluation use separate image selections. If you are using
the provided adapters directly, skip training-image preparation.
Existing files at the specified versions can be used directly; run preparation when
the corresponding prepared files are missing.
All `/path/to/...` paths below are placeholders for your chosen directories.

## Download models and training assets

The asset repository is private and requires an HF account with access.
Authenticate once using your own token if credentials are not already available
through a saved login or `HF_TOKEN`:

```bash
python -c "from huggingface_hub import login; login(add_to_git_credential=False)"
```

**Required inputs for adapter training and evaluation.** Download missing components
into separate directories:

```bash
python scripts/download.py --source base-model --output-dir /path/to/llada-v
python scripts/download.py --source vision-model --output-dir /path/to/siglip2
python scripts/download.py --source assets --output-dir /path/to/compact-dvqa-assets
```

The base model and tokenizer come from [GSAI-ML/LLaDA-V](https://huggingface.co/GSAI-ML/LLaDA-V).
The visual encoder comes from [google/siglip2-so400m-patch14-384](https://huggingface.co/google/siglip2-so400m-patch14-384).
The project assets contain complete training targets and schedules, plus six unmerged
LoRA adapters and their configurations. The inference loader reads `adapter.pt`
using the matching `adapter_config.json`.

Downloads use the revisions in `configs/sources.json`. The optional `--revision` argument
selects another version; use a separate destination for it. The optional `--dry-run`
prints the source and selection without downloading. Each completed download writes `download_info.json` in its
output directory. HF downloads use the library's cache and resume support, including
its `.cache` metadata under the destination. Repeat the command to continue an
interrupted transfer. `HF_TOKEN`, `HF_HOME`, and `HF_ENDPOINT` follow the HF library's
standard behavior; endpoint selection stays in the calling environment.

## Training images and targets

**Required for full training and optional smoke training.** Prepare these images once
and share them across the six recipes. Direct evaluation of the provided adapters uses
the evaluation images instead.

The `training/v1/` asset bundle contains 2,328 successful-response records covering
1,372 document groups. Each record has saved full, compact, and cyclic-tail targets;
six ordered exposure schedules select the appropriate view and mask.

```bash
python scripts/download.py --source docvqa --split train \
  --output-dir /path/to/docvqa-snapshot
python scripts/prepare_data.py --dataset training \
  --source-dir /path/to/docvqa-snapshot \
  --assets-dir /path/to/compact-dvqa-assets --output-dir /path/to/prepared-data
```

The first command downloads the official training split to `/path/to/docvqa-snapshot`.
The second writes the selected images and their index under `/path/to/prepared-data`:

```text
prepared-data/
├── training_images.jsonl
└── images/docvqa/train/<question_id>.png
```

Pass this directory as `--dataset-root` when training. The saved targets and
schedules remain in `/path/to/compact-dvqa-assets`, passed as `--assets-dir`.
`TrainingBundle` reads the saved targets directly. It preserves exposure order,
masks, block assignments, execution seeds, and global batches. dParallel uses its
complementary-mask schedules; Rainbow uses its cyclic-tail targets. Smoke training
selects exposures from these same schedules.

See [Training](TRAINING.md) for all six recipes, complete training, and recovery.
The asset bundle's own README describes its fields and target semantics. Public
model weights and datasets retain their respective terms of use.

## DocVQA

DocVQA uses the `DocVQA` configuration of [lmms-lab/DocVQA](https://huggingface.co/datasets/lmms-lab/DocVQA).
**Required for DocVQA evaluation.** Download the validation split and prepare its
selected questions:

```bash
python scripts/download.py --source docvqa --split validation \
  --output-dir /path/to/docvqa-snapshot
python scripts/prepare_data.py --dataset docvqa \
  --source-dir /path/to/docvqa-snapshot --output-dir /path/to/prepared-data
```

Training uses the separate steps under [Training images and targets](#training-images-and-targets).
`--split both` is an alternative when both training and validation data are needed.
The downloader selects the corresponding
`DocVQA/<split>-*.parquet` files. Data preparation reads their embedded images and
annotations in small batches and matches records by `questionId`.

## ChartQA

ChartQA uses the pinned commit of the official [vis-nlp/ChartQA repository](https://github.com/vis-nlp/ChartQA).
**Required for ChartQA evaluation.**
The downloader retrieves `ChartQA Dataset/test/test_human.json` and the 256 images
named by the evaluation manifest:

```bash
python scripts/download.py --source chartqa --output-dir /path/to/chartqa-source
python scripts/prepare_data.py --dataset chartqa \
  --source-dir /path/to/chartqa-source --output-dir /path/to/prepared-data
```

Files retain the official directory layout. A full checkout of the same ChartQA
commit can also be used as `--source-dir`. Preparation matches image name and
question text. Repeating the download keeps completed files and restarts an
interrupted file from its beginning.

**Alternative Git transport.** If the raw-file endpoint is unavailable, use a
sparse checkout of the same official commit and selected files:

```bash
python scripts/download.py --source chartqa --chartqa-transport git \
  --output-dir /path/to/chartqa-source
```

This requires Git and retains a small `.git` directory for the partial clone.
Normal Git transport settings apply, including caller-configured SSH URL rewrites.
Use an empty destination or repeat a previous Git-transport download there.
Data preparation uses the same command and file layout for either transport.

## Evaluation subsets and prepared files

| Task | Manifest | Evaluation size | Prepared question file |
|---|---|---:|---|
| DocVQA | `data/manifests/eval-v1/docvqa128.jsonl` | 128 documents | `docvqa_all.jsonl` |
| ChartQA | `data/manifests/eval-v1/chartqa256.jsonl` | 256 images | `chartqa_all.jsonl` |

The manifests store fixed sample identities and order. Reference answers are read
from the official annotations. **Optional smaller subset:** add `--subset core64` to either preparation command
for the first 64 entries; the question file then ends in `_core64.jsonl`.

Prepared question files contain image paths relative to their directory. RGB images
are stored under `images/<dataset>/`. Repeating preparation retains completed images
and rebuilds the small question index. The resulting files are shared by VLM and
classical OCR evaluation.
