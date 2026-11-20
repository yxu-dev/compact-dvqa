# Upstream code

The training and generation code uses the pinned submodules below. Initialize them
from the repository root if you have not already completed this step in
[Installation](INSTALL.md):

```bash
GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --depth 1
```

LFS demonstration media are not required for execution. The code checkouts are
separate from model weights and datasets.

| Project | Commit | Role |
|---|---|---|
| [LLaDA-V](https://github.com/ML-GSAI/LLaDA-V) | `f8b02ce04b09f4f271fe55a3652059a73bbc7a32` | Model architecture, multimodal input, native sampling |
| [Elastic-Cache](https://github.com/VILA-Lab/Elastic-Cache) | `1960d8fc6231205a1ae4ebba3898d475e339f7e1` | Cache algorithm |
| [dParallel](https://github.com/czg1225/dParallel) | `ff8b3e24c4e7e5faa95eda8f6ab1fd32516f20ef` | Certainty-forcing objective and decoding reference |
| [Rainbow Padding](https://github.com/quasar529/rainbow-padding) | `40cb063f73a8fb2fdb3271ce14b488eb3d193feb` | Response-tail training reference |

Submodules retain their upstream licenses and attribution. Project-specific
model and objective adaptations live in `src/compact_dvqa/`. The project environment
definition supplies the dependencies for these adaptations; separate installation of
the upstream training environments is unnecessary.

Model and tokenizer weights have separate pinned revisions in
`configs/sources.json`. The LLaDA-V loader also initializes a SigLIP2 vision tower;
its local snapshot must correspond to the separately specified vision revision.
Both snapshots must be available for offline model loading.
