# Installation

The VLM environment targets Linux with an NVIDIA GPU. Use an NVIDIA driver
compatible with the CUDA 12.1 runtime supplied by the PyTorch wheels.

From the repository root:

```bash
conda env create -f environments/vlm.yaml
conda activate compact-dvqa-vlm
python -m pip install -r environments/requirements-vlm.txt
```

The environment is separate from the source checkout. Entry points use
`python scripts/*.py`; installing this project as a command-line package is not
required. Machine-specific package mirrors and cache locations may be supplied
through the normal Conda and pip configuration, without editing these definitions.

Data preparation needs Pillow and PyArrow. It reads the public Parquet files
directly, in small batches, so it does not require the Hugging Face `datasets`
runtime or a prebuilt Arrow cache. See [Data and training assets](DATA.md).

The model-loading environment is being validated. The pinned definitions do not
yet constitute a completed training or inference validation.
