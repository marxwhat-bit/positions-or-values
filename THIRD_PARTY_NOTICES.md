# Third-party notices

Upstream repositories are not included. `env/third_party.sh` clones them at the pinned commits. The files
below contain short passages adapted from upstream code; each passage is marked in the source and was
modified for the samplers of the paper.

| File | Adapted from | Licence |
|---|---|---|
| `maskcommit/models/amused.py` | `AmusedPipeline.__call__`, `AmusedScheduler.step` and the VQ decode path of Hugging Face diffusers 0.37.1 (Copyright The HuggingFace Team) | Apache License 2.0, `LICENSES/Apache-2.0.txt` |
| `maskcommit/models/meissonic.py` | `Scheduler.step` of Meissonic `src/scheduler.py` (Copyright The HuggingFace Team and The MeissonFlow Team) | Apache License 2.0, `LICENSES/Apache-2.0.txt` |
| `patches/meissonic_scheduler.patch` | changes to Meissonic `src/scheduler.py`, with upstream context lines | Apache License 2.0, `LICENSES/Apache-2.0.txt` |
| `maskcommit/models/mmada.py` | `MMadaModelLM.t2i_generate` of Gen-Verse/MMaDA (Copyright (c) 2025 Ling Yang); lines marked `CHANGE` differ from upstream | MIT License, `LICENSES/MIT-MMaDA.txt` |
| `patches/lavida_o_sampler.patch` | changes to `llava/eval/predict_t2i_edit.py` of LaViDa-O (Copyright Adobe Inc. and its licensors); contains one removed upstream line | Adobe Research License v1.2, `LICENSES/Adobe-Research-License.pdf`, noncommercial research purposes only |

The LaViDa-O patch, and any copy of LaViDa-O modified with it, may be used, modified and redistributed for
noncommercial research purposes only, as the Adobe Research License defines them.

Model weights are not included and keep their own licences.
