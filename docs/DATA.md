# Data and training assets

`configs/sources.json` fixes the public model and dataset versions. The evaluation
identities are in `data/manifests/eval-v1/`: 128 DocVQA documents and 256 ChartQA
images, in fixed order. `core64` identifies the first 64 entries of each set.
These manifests contain identities, not predictions or model-generated answers.

DocVQA comes from the `DocVQA` configuration of `lmms-lab/DocVQA` on Hugging Face.
Use the specified snapshot with its `DocVQA/train-*.parquet` and
`DocVQA/validation-*.parquet` files. Rows are matched by `questionId`.

ChartQA comes from the official `vis-nlp/ChartQA` Git repository, at the commit
in the source configuration. This is a Git commit, not a Hugging Face revision.
Use `ChartQA Dataset/test/test_human.json` and the selected images in
`ChartQA Dataset/test/png/`. Match both image name and question; an annotation
row number alone does not identify a sample across different data exports.

Prepare local public data from the repository root:

```bash
python scripts/prepare_data.py --dataset docvqa \
  --source-dir /path/to/docvqa-snapshot --output-dir /path/to/prepared-data
python scripts/prepare_data.py --dataset chartqa \
  --source-dir /path/to/ChartQA --output-dir /path/to/prepared-data
```

Pass `--subset core64` for the nested comparison set. The script preserves manifest
order and reads reference answers from the public annotations. It writes RGB PNG
images and JSONL records with image paths relative to the prepared-data directory.
Re-running preparation retains completed image files and regenerates the small
annotation index; an interrupted PNG is written again. Use a separate output
directory when changing the source version.

The `compact-dvqa-assets` package supplies `training/v1/`: 2,328 records, exact
token targets, six ordered exposure schedules, and public image identities.
Records sharing a document remain separate training examples. Prepare their
images from the public DocVQA training split:

```bash
python scripts/prepare_data.py --dataset training \
  --source-dir /path/to/docvqa-snapshot \
  --assets-dir /path/to/compact-dvqa-assets --output-dir /path/to/prepared-data
```

`TrainingBundle` reads full, compact, and Rainbow targets without retokenizing
them. Each exposure retains its view, mask, block, execution seed, and global
batch assignment. dParallel uses its own complementary-mask schedules;
Rainbow uses its saved cyclic-tail targets. `smoke/selection.json` selects
exposures from the same schedules. Model-specific optimizer and endpoint settings
are in `adapters/<model>/training_config.json` in the assets package.

Raw data, prepared images, training checkpoints, and generated predictions belong
in a caller-selected directory outside the tracked source tree. Consult the public
model and dataset licenses for their terms of use.
