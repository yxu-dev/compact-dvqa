# Compact Diffusion VQA

Compact response adaptation for efficient diffusion-based visual question answering.

The project provides fixed evaluation identities and readers for public DocVQA,
ChartQA, and the `compact-dvqa-assets` training bundle, together with an offline
LLaDA-V loading and native-sampling diagnostic. Adapter training and the Elastic
evaluation interfaces are under development.

- [Installation](docs/INSTALL.md)
- [Data and training assets](docs/DATA.md)
- [Pinned public sources](configs/sources.json)

Run scripts directly with Python from the repository root; no project CLI
installation is required. Keep model weights, raw data, and outputs outside the
tracked source tree.
