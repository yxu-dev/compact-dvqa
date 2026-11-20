# Installation

The VLM environments run on Linux with an NVIDIA GPU and a driver compatible with
the selected CUDA runtime. The classical OCR environment runs on the CPU.
All environments use Python 3.10.

## Code and VLM environment

**Required for VLM training or evaluation, once per installation.** If the checkout
and environment already exist, activate the environment and continue to data preparation.

```bash
git clone https://github.com/yxu-dev/compact-dvqa.git
cd compact-dvqa
GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --depth 1
```

Choose one VLM environment for your GPU. The environments have separate names and
can coexist; both use the same training and evaluation scripts and model assets.

| GPU family | Recommended environment | PyTorch / torchvision | CUDA / cuBLAS |
|---|---|---|---|
| Ampere, including A100 and A800 | `compact-dvqa-vlm` | 2.1.2 / 0.16.2 | CUDA 12.1 |
| Hopper, including H20, H100 and H200 | `compact-dvqa-vlm-cu124` | 2.5.1 / 0.20.1 | CUDA 12.4 / cuBLAS 12.4.5.8 |

**Ampere environment:**

```bash
conda env create -f environments/vlm.yaml
conda activate compact-dvqa-vlm
```

**Hopper environment:**

```bash
conda env create -f environments/vlm-cu124.yaml
conda activate compact-dvqa-vlm-cu124
```

**Required after creating either environment:** install the shared Python dependencies
in the environment you just activated.

```bash
python -m pip install -r environments/requirements-vlm.txt
```

Optional dependency check: `python -m pip check`.

Both environments use Transformers 4.39.3 and PEFT 0.9.0, with matching PyTorch and
torchvision Conda packages. The CUDA 12.4 environment includes the cuBLAS fix for
floating-point exceptions in matrix-multiplication algorithm selection on some
Hopper GPUs, documented in the [NVIDIA CUDA 12.4 Update 1 release notes](https://docs.nvidia.com/cuda/archive/12.4.1/cuda-toolkit-release-notes/index.html).
Use this environment for H-series GPUs instead of replacing packages in an existing
CUDA 12.1 environment. The MKL version and shared Python dependencies are fixed in
`environments/`.
The submodule initialization skips LFS demonstration media; model weights are
obtained separately through the [download and data guide](DATA.md).
That guide prepares the inputs for [full training](TRAINING.md) and subsequent
[generation and scoring](EVALUATION.md). The same VLM environment runs all six training
recipes and their evaluation.

Run the project scripts directly from this checkout. Conda and pip configuration
can supply local package mirrors and caches. The scripts use the normal Hugging Face
credentials and download settings.

## Optional model-loading check

Download the base model, visual encoder, and official data, then prepare the
selected questions as described in [Data and training assets](DATA.md).
The following two-question check is useful after installation. It is separate from
the evaluation workflow and does not need to precede every run:

```bash
python scripts/smoke_model.py \
  --base-model-path /path/to/llada-v \
  --vision-model-path /path/to/siglip2 \
  --samples /path/to/prepared-data/docvqa_all.jsonl \
  --output /path/to/outputs/base-smoke.jsonl --limit 2
```

This command uses the upstream native sampler with a 32-token canvas and eight
steps. The [evaluation runner](EVALUATION.md) uses Elastic-Cache and the requested
commitment rule. `--device cuda:0` selects the first visible GPU;
`CUDA_VISIBLE_DEVICES` chooses which physical devices are visible.

## Classical OCR environment

**Required only for the classical OCR workflow, once per installation.**

```bash
conda env create -f environments/classical.yaml
conda activate compact-dvqa-classical
```

This environment supplies Tesseract 5.5.1, OpenCV 4.11.0.86, and NumPy 1.26.4.
Prepare the public images in the VLM environment, then use the CPU environment
for OCR and scoring. See [Classical OCR](CLASSICAL.md) for the English recognition
model and complete commands.
