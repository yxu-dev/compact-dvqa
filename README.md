# Compact Diffusion VQA

Compact response adaptation for efficient diffusion-based visual question answering.

The project provides fixed evaluation identities and readers for public DocVQA,
ChartQA, and the `compact-dvqa-assets` training bundle. The evaluation interface
loads the base model or six language adapters, composes Elastic caching with
fixed-count or Fréchet-profile decoding, and resumes saved requests individually.
Each adapter can be trained from the base model using the saved exposure schedule.

- [Installation](docs/INSTALL.md)
- [Data and training assets](docs/DATA.md)
- [Adapter training, multi-GPU execution, and recovery](docs/TRAINING.md)
- [Generation, recovery, and offline scoring](docs/EVALUATION.md)
- [CPU document and chart QA with legacy OCR](docs/CLASSICAL.md)
- [Pinned public sources](configs/sources.json)

Run scripts directly with Python from the repository root; no project CLI
installation is required. Keep model weights, raw data, and outputs outside the
tracked source tree.
