# Compact Diffusion VQA

Compact response adaptation for efficient diffusion-based visual question answering.

The project provides fixed evaluation identities and readers for public DocVQA,
ChartQA, and the `compact-dvqa-assets` training bundle. The evaluation interface
loads the base model or six language adapters, composes Elastic caching with
fixed-count or Fréchet-profile decoding, and resumes saved requests individually.
Adapter training is under development.

- [Installation](docs/INSTALL.md)
- [Data and training assets](docs/DATA.md)
- [Generation, recovery, and offline scoring](docs/EVALUATION.md)
- [Pinned public sources](configs/sources.json)

Run scripts directly with Python from the repository root; no project CLI
installation is required. Keep model weights, raw data, and outputs outside the
tracked source tree.
