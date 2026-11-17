# Installation

The VLM environment targets Linux with an NVIDIA GPU. Use an NVIDIA driver
compatible with the CUDA 12.1 runtime supplied by the PyTorch Conda packages.

From the repository root:

```bash
conda env create -f environments/vlm.yaml
conda activate compact-dvqa-vlm
python -m pip install -r environments/requirements-vlm.txt
python -m pip check
```

The environment is separate from the source checkout. Entry points use
`python scripts/*.py`; installing this project as a command-line package is not
required. Machine-specific package mirrors and cache locations may be supplied
through the normal Conda and pip configuration, without editing these definitions.
PyTorch and torchvision are installed by Conda, with matching CUDA builds.
The MKL version is pinned for this PyTorch release. The pip requirements contain
the Python libraries used alongside that stack.

Data preparation needs Pillow and PyArrow. It reads the public Parquet files
directly, in small batches, so it does not require the Hugging Face `datasets`
runtime or a prebuilt Arrow cache. See [Data and training assets](DATA.md).

Initialize the [pinned upstream code](UPSTREAM.md), obtain the two model snapshots
listed in `configs/sources.json`, and prepare the DocVQA samples as described in
the data guide. Then run a two-question model-loading diagnostic:

```bash
python scripts/smoke_model.py \
  --base-model-path /path/to/llada-v-snapshot \
  --vision-model-path /path/to/siglip2-snapshot \
  --samples /path/to/prepared-data/docvqa_all.jsonl \
  --output /path/to/outputs/base-smoke.jsonl --limit 2
```

The diagnostic uses the upstream native sampler with a 32-token canvas and eight
steps. It checks image-conditioned generation; it is not the Elastic evaluation
backend. `--device cuda:0` refers to the first visible device, so callers can
select a physical GPU with `CUDA_VISIBLE_DEVICES`.

This environment has passed dependency checks and two-question offline generation
on an NVIDIA A100 80GB. Training and the Elastic evaluation backend have separate
validation requirements and are not covered by this loading diagnostic.
