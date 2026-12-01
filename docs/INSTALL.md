# Installation

The VLM environments run on Linux with an NVIDIA GPU and a driver compatible with
the selected CUDA runtime. The classical OCR environment runs on the CPU.
All environments use Python 3.10.

## Code and VLM environment

```bash
git clone https://github.com/yxu-dev/compact-dvqa.git
cd compact-dvqa
GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --depth 1
```

Choose the VLM environment for your GPU:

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

Then install the shared dependencies in the activated environment:

```bash
python -m pip install -r environments/requirements-vlm.txt
```

Optional dependency check: `python -m pip check`.

Both environments use Transformers 4.39.3 and PEFT 0.9.0, with matching PyTorch and
torchvision Conda packages. The CUDA 12.4 environment includes the cuBLAS fix for
floating-point exceptions in matrix-multiplication algorithm selection on some
Hopper GPUs, documented in the [NVIDIA CUDA 12.4 Update 1 release notes](https://docs.nvidia.com/cuda/archive/12.4.1/cuda-toolkit-release-notes/index.html).
Use the CUDA 12.4 environment for H-series GPUs. Dependency versions, including
MKL, are specified in `environments/`.

Submodule setup skips LFS demonstration media. Download the model weights and
prepare the datasets using the [data guide](DATA.md). Run project commands from
the repository root. The selected VLM environment supports all six training
recipes and their evaluation.

## Optional model-loading check

Download the base model, visual encoder, and official data, then prepare the
selected questions as described in [Data and training assets](DATA.md).
To check model loading and generation, run two questions:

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

For the CPU OCR baseline, create and activate its environment:

```bash
conda env create -f environments/classical.yaml
conda activate compact-dvqa-classical
```

This environment supplies Tesseract 5.5.1, OpenCV 4.11.0.86, and NumPy 1.26.4.
Prepare the public images in the VLM environment, then use the CPU environment
for OCR and scoring. See [Classical OCR](CLASSICAL.md) for the English recognition
model and complete commands.
