# Better Positions or Different Values? Rethinking Confidence Ranking in Guided Masked Image Generation

Code for the ICLR 2027 paper. It contains the samplers, prompt panels, evaluation and statistics
needed to regenerate the images behind the main-text tables and recompute their numbers.

## What the code does

Masked generators commit a few token positions per step. The released samplers draw a candidate
value at every masked position, rank positions by the candidate's log-probability plus scaled Gumbel
noise, and commit the top `k`. Ranking changes two things at once: which positions are committed and
which values are committed. The paper separates them with four arms per model:

| Arm | Positions | Committed values |
|---|---|---|
| `C` | confidence ranking (released rule; value temperature `s`, ranking-noise multiplier `r`) | the ranked candidates |
| `U` | uniformly random | drawn from the proposal at temperature `s` |
| `V` | uniformly random | drawn from the finite-gate law: the law of a committed value given that its position is committed under the ranking, with one threshold per state chosen so that the expected commit count is `k` |
| `P` | selected exactly as in `C` | the candidates are discarded and fresh values are drawn from the proposal at `value_s` |

Model-specific options (conditional-probability scoring, guidance and temperature schedules, exact
commit counts) are described in the docstring of each model module.

## Layout

```
maskcommit/models/   one module per generator: maskgit, amused, meissonic, mmada, lavida_o
maskcommit/eval/     Inception features, FID (full, Gram and weighted forms), CLIP scores
maskcommit/stats/    paired bootstrap contrasts, Student-t interval over evaluation blocks, TOST
configs/             one JSON file per experiment: model, panel, cells, contrasts, bootstrap settings
data/panels/         prompt panels with the per-row seed fields of the paper's runs (see MANIFEST.json)
scripts/             generate.py, score.py, collect_maskgit.py, analyze.py, FID reference builders
env/                 pinned requirements per environment, environment and third-party setup scripts
weights/             weight download script with pinned revisions
patches/             the lines the paper changed in upstream sampler files
tests/               CPU tests
```

## Experiments

Tables are named by their captions in the paper: the temperature table ("Temperature-dependent ranking
gains across four models"), the calibration table ("Confidence ranking after separate temperature
calibration"), the factorial table ("Value and position interventions at a shared temperature"), the
ranking-strength table ("Ranking-strength recommendations on MMaDA-8B") and the guidance table
("Separating temperature and guidance effects on aMUSEd-256").

| Config | Paper |
|---|---|
| `amused_temperature`, `amused_never_remask` | Temperature table, aMUSEd-256 |
| `meissonic_temperature_factorial` | Temperature table and factorial table, Meissonic; released sampler against random positions at g = 9 (main text) |
| `mmada_temperature` | Temperature table, MMaDA-8B; released sampler against random positions (main text) |
| `lavida_temperature` | Temperature table, LaViDa-O (CLIP-H) |
| `amused_calibrated_factorial` | Calibration table, aMUSEd row (eight seed blocks); factorial table, aMUSEd |
| `meissonic_calibrated_g3`, `meissonic_calibrated_g6` | Calibration table, the two Meissonic rows |
| `mmada_calibrated`, `mmada_calibrated_new` | Calibration table, the three MMaDA rows (the expanded-menu row is read with `--units 200:1400`) |
| `lavida_calibrated`, `lavida_calibrated_new` | Calibration table, the three LaViDa-O rows; calibrated factorial, LaViDa-O |
| `maskgit_T4`, `maskgit_T8`, `maskgit_T16`, `maskgit_T32` | Calibration table, MaskGIT rows; factorial table, MaskGIT |
| `mmada_factorial`, `lavida_factorial` | Factorial table, MMaDA and LaViDa-O |
| `mmada_strength` | Ranking-strength table |
| `amused_guidance` | Guidance table |

All 20 experiments together generate about 1.55 million images, 1.2 million of them for MaskGIT.
Each cell can be run on its own.

## Setup

The generators pin different library versions, so each has its own environment (conda required).

```bash
bash env/third_party.sh                  # upstream code at the pinned commits, with the patches applied
bash env/setup_env.sh <name>             # names: maskgit amused meissonic mmada lavida_o score
bash weights/download_weights.sh <name>  # weights at the pinned revisions
```

FID references:

```bash
# text-to-image: COCO-30k Inception features
envs/score/bin/python scripts/build_coco_reference.py --out data/reference/coco30k_inception.npz
# MaskGIT: ImageNet-256 training statistics released with Halton-MaskGIT
envs/score/bin/python scripts/convert_imagenet_stats.py data/reference/ImageNet_256_train_stats.pt \
    data/reference/imagenet256_train.npz
```

## Running an experiment

For every cell of a config:

```bash
envs/<name>/bin/python scripts/generate.py --experiment configs/<experiment>.json --cell <cell>
envs/score/bin/python scripts/score.py --experiment configs/<experiment>.json --cell <cell>            # text-to-image
envs/score/bin/python scripts/collect_maskgit.py --experiment configs/<experiment>.json --cell <cell>  # MaskGIT
```

`generate.py --rows START:STOP` splits a text-to-image cell across GPUs. Keep the boundaries on batch
boundaries for aMUSEd (multiples of 20 rows). Interrupted runs resume where they stopped.

Contrasts and intervals:

```bash
envs/score/bin/python scripts/analyze.py --experiment configs/<experiment>.json \
    --features outputs/<experiment>/features --out results/<experiment>.json [--level 0.90] [--units A:B]
```

Gains are FID of the second arm minus FID of the first, so positive values favour the first arm. FID
intervals are basic bootstrap intervals over prompts (text-to-image) or over class-replicate pairs
within classes (MaskGIT). CLIP intervals are percentile intervals of the mean per-prompt difference.
A one-sided 95% upper limit is the upper end of the 90% interval (`--level 0.90`). The aMUSEd
calibration row uses a Student-t interval over eight independent evaluation blocks.

## Reproducibility

- **Seeds.** Every image's seed is the integer of the paper's run, stored in the panel files
  (`data/panels`). All cells of an experiment share these seeds, so their images are paired.
- **Hardware.** Images are bit-identical to the paper's only on the same GPU family with the pinned
  libraries. On another GPU family the same seed can give an entirely different image from the same
  distribution (we see this for aMUSEd and MaskGIT), so compare FID contrasts there, not images.

  | Model | Paper's GPUs | Precision |
  |---|---|---|
  | MaskGIT | NVIDIA RTX 6000 Ada | FP16 transformer, FP32 decoder, TF32 off |
  | aMUSEd-256 | RTX 6000 Ada (the random-position temperature sweep of `amused_temperature`: RTX PRO 6000 Blackwell with torch 2.8, so its images are not bit-identical in the pinned environment) | FP16 |
  | Meissonic-1024 | RTX PRO 6000 Blackwell | FP32, deterministic algorithms |
  | MMaDA-8B | RTX 6000 Ada and RTX PRO 6000 Blackwell (the factorial on Ada) | BF16 |
  | LaViDa-O | RTX 6000 Ada (torch 2.6.0, CUDA 12.4) | BF16 |

- **Batches.** aMUSEd and MaskGIT draw batch-wide random numbers, so an image's slot in its batch
  decides which numbers it uses. The panels and configs fix the batch layout.
- **FID.** Generated images are resized directly to 299 px for Inception. The COCO reference images
  are first resized and centre-cropped to 256 px, as in the reference builder. aMUSEd and MaskGIT
  features are computed from the decoded float images, the other models' from the saved PNGs.
- **Statistics.** The bootstrap seeds of the factorial table are those of the paper. Some other rows
  were computed with other resampling seeds, so their interval ends can differ in the last digit.

## Tests

```bash
envs/score/bin/python -m pytest -q tests
```

## Licences

Upstream repositories are not included: `env/third_party.sh` clones them at the pinned commits, and
`patches/` holds the lines the paper changed. Short passages adapted from upstream code are marked in the
source and listed in `THIRD_PARTY_NOTICES.md`, with the licence texts in `LICENSES/`. Model weights keep
their own licences (aMUSEd, Meissonic, MMaDA, LaViDa-O, MaskGIT). LaViDa-O code and weights, and the patch
to its sampler, are limited to noncommercial research by the Adobe Research License. The prompt panels
contain COCO captions (CC BY 4.0) and GenEval prompts (MIT).

## Citation

```bibtex
@inproceedings{bpdv2027,
  title     = {Better Positions or Different Values? Rethinking Confidence Ranking in Guided Masked Image Generation},
  author    = {},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```
