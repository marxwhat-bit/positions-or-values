# Third-party notices

The [MIT license](LICENSE) applies to the authors' original code and documentation.
The materials below retain their own terms. The setup scripts fetch upstream repositories
and weights separately. Consult each model card before downloading or redistributing weights.

## Prompt panels

- **MS COCO.** The [COCO Consortium](https://cocodataset.org/dataset/termsofuse.htm)
  licenses its caption annotations under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  We selected and reordered 2014 captions from the
  [Karpathy splits](https://cs.stanford.edu/people/karpathy/deepimagesent/)
  and [COCO-30k](https://huggingface.co/datasets/sayakpaul/coco-30-val-2014),
  retained source identifiers, and added fields for pairing, batching and random seeds.
  No COCO images are distributed. The original images have separate terms.
- **GenEval.** Copyright (c) 2023 Dhruba Ghosh. The LaViDa-O temperature panel
  includes 241 prompts from the [official prompt file](https://github.com/djghosh13/geneval/blob/main/prompts/evaluation_metadata.jsonl),
  each paired with two seeds. We preserved the prompt text and added indices and sampling fields.
  See the [MIT license and copyright notice](LICENSES/MIT-GenEval.txt).
- **ImageNet.** The MaskGIT panel contains class indices and batch seeds only.
  The download script retrieves the [reference statistics](https://huggingface.co/llvictorll/Halton-MaskGIT)
  separately.

## Samplers

| Component | Material used and modifications | Terms |
|---|---|---|
| [Diffusers 0.37.1](https://github.com/huggingface/diffusers/tree/v0.37.1/src/diffusers/pipelines/amused) | `maskcommit/models/amused.py` adapts the AmusedPipeline loop, AmusedScheduler step and VQ decoding for position and value interventions. Copyright 2025 The HuggingFace Team. | [Apache 2.0](LICENSES/Apache-2.0.txt) |
| [Meissonic](https://github.com/viiika/Meissonic/blob/a9de06ca8c02c467aec3da275605fc59380299e2/src/scheduler.py) | `maskcommit/models/meissonic.py` and `patches/meissonic_scheduler.patch` adapt the scheduler for position selection and value sampling. Copyright 2024 The HuggingFace Team and The MeissonFlow Team. | [Apache 2.0](LICENSES/Apache-2.0.txt) |
| [MMaDA](https://github.com/Gen-Verse/MMaDA/blob/3cdb8709635beb29f66e4e23cd66060872ac3996/models/modeling_mmada.py) | `maskcommit/models/mmada.py` adapts MMadaModelLM.t2i_generate. Changes to the sampling loop are marked in the source. Copyright (c) 2025 Ling Yang. | [MIT](LICENSES/MIT-MMaDA.txt) |
| [Maskgit-pytorch](https://github.com/valeoai/Maskgit-pytorch/tree/b0b2b3cc11cffd0b159f22dc1c6e73a7e8b53db3) | External checkout used for the transformer and VQGAN. | [Upstream license](LICENSES/Maskgit-pytorch.txt) |
| [LaViDa-O](https://github.com/adobe-research/LaVida-O/tree/e3a80df47a4c2b433a4d26ac4918b95ab083f392) | `patches/lavida_o_sampler.patch` changes the sampling policies in `llava/eval/predict_t2i_edit.py` in the user's local checkout. Copyright Adobe Inc. and its licensors. | [Adobe Research License v1.2](LICENSES/Adobe-Research-License.pdf) |

The LaViDa-O sampler patch and modified sampler are restricted to noncommercial
research under the [upstream terms](https://github.com/adobe-research/LaVida-O/blob/e3a80df47a4c2b433a4d26ac4918b95ab083f392/License.pdf).
The setup script applies the patch locally and preserves the upstream file header.
Keep all copyright, confidentiality and other notices intact.
