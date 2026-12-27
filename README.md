# Better Positions or Different Values? Rethinking Confidence Ranking in Guided Masked Image Generation

**ICLR 2027** · [Paper on OpenReview](https://openreview.net/forum?id=7sGDiOzoVT) · [Run the LaViDa-O comparison](#run-the-lavida-o-comparison) · [Experiments by table](#experiments-by-table) · [Citation](#citation)

Xiaosheng He, Feng-Lin Liu, Lin Gao, Yu-Kun Lai, Huangying Zhan, Shin-Fang Chng, Yi Xu, Guosheng Lin

Does confidence ranking help by choosing better positions or by changing which token values survive?
On LaViDa-O, changing the values at random positions recovers **99%** of the FID gain at a shared
temperature. Yet ranking positions and drawing fresh values still improves FID by **14.55** over
random positions on the same prompts. The fraction recovered cannot tell us how much the choice
of positions contributes.

This repository contains the samplers, evaluation panels, seeds and analysis scripts for the five
main tables. We use the numbering in the authors' manuscript. Tables 3, 4 and 5 here correspond
to Tables 2b, 3 and 4 in the November OpenReview revision.

The [20 configurations](configs/) cover
five models and about 1.55 million images in total. You can run one comparison at a time.
The release evaluates fixed settings. It omits the original model-selection runs, generated images,
the GenEval detector and most appendix experiments.

## Four samplers at a shared temperature

Each step starts with a distribution over token values at each masked position, called the proposal.
Confidence ranking uses the sampled values to choose which positions to fill. Table 3 compares
four ways to make these two choices.

| Arm | How positions are selected | Which values are committed |
|---|---|---|
| `U` | Uniformly at random | Samples from the proposal |
| `C` | Rank positions by the confidence scores of their sampled candidates | The winning candidates |
| `V` | Uniformly at random | Samples from the finite-gate approximation to the distribution of a token given that its position was selected |
| `P` | Apply the ranking rule from `C` | Discard the candidates and draw fresh values from the proposal at the selected positions |

Compare `V` with `U` to test what changing values can recover. Compare `P` with `U` to test
whether the selected positions help when both samplers draw values from the proposal.
For a practical comparison between samplers, tune each one on the target metric (Table 2).

## Run the LaViDa-O comparison

The [LaViDa-O row of Table 3](configs/lavida_factorial.json) uses 700 prompts, 32 steps and
temperature 1.6. It generates 2,800 images across four cells. Each cell is one sampler setting.
Run the commands from the repository root with Bash, Git, Conda and a CUDA-capable NVIDIA GPU.
LaViDa-O also needs a CUDA toolkit compatible with its PyTorch build for FlashAttention.

### Set up the generator and scorer

```bash
bash env/third_party.sh lavida_o
bash env/setup_env.sh lavida_o
bash env/setup_env.sh score
bash weights/download_weights.sh lavida_o score
envs/score/bin/python scripts/build_coco_reference.py --out data/reference/coco30k_inception.npz
```

The generator and scorer use separate environments. The setup scripts pin upstream commits
and download model weights at the revisions in [the download script](weights/download_weights.sh).
You can run the CPU tests after creating the `score` environment, without downloading weights.

```bash
envs/score/bin/python -m pytest -q tests
```

### Generate, score and compare

To inspect a single output, run the `--rows 0:1` command first. The full run reuses completed PNGs.
Scoring requires all rows of a cell.

```bash
cfg=configs/lavida_factorial.json
envs/lavida_o/bin/python scripts/generate.py --experiment "$cfg" --cell C --rows 0:1

for cell in C U_hot V P_hot; do
    envs/lavida_o/bin/python scripts/generate.py --experiment "$cfg" --cell "$cell"
    envs/score/bin/python scripts/score.py --experiment "$cfg" --cell "$cell"
done

envs/score/bin/python scripts/analyze.py --experiment "$cfg" \
    --features outputs/lavida_factorial/features --out results/lavida_factorial.json
```

In `results/lavida_factorial.json`, read `tables.same_temperature.fid`. A positive FID gain
for `A-B` means that A has lower FID, computed as `FID(B) - FID(A)`.

| Table 3 quantity | Field under `tables.same_temperature.fid` | LaViDa-O in the paper |
|---|---|---:|
| Ranking gain, C over U | `total.point` | 102.23 FID |
| Fraction recovered, V over U relative to C over U | `shares.value_first.point` × 100 | 99% |
| Gain after redrawing, P over U | `pos_at_prop.point` | 14.55 FID |
| Residual, C over V | `pos_at_law.point` | 1.25 FID |

The last two rows answer different questions. The residual also reflects approximation error
and dependencies between jointly selected tokens. It cannot be attributed solely to positions.

## Experiments by table

The table lists filenames under [configs/](configs/) without the `.json` extension.
Each file specifies the model, [evaluation panel](data/panels/), cells and comparisons.
The [model modules](maskcommit/models/) describe each sampler's options.

| Paper | Configurations |
|---|---|
| **1. Temperature-dependent gains** | `amused_temperature`, `meissonic_temperature_factorial`, `mmada_temperature`, `lavida_temperature` |
| **2. Separate temperature calibration** | `amused_calibrated_factorial`, `meissonic_calibrated_g3`, `meissonic_calibrated_g6`, `mmada_calibrated`, `mmada_calibrated_new`, `lavida_calibrated`, `lavida_calibrated_new`, `maskgit_T8`, `maskgit_T16`, `maskgit_T32` |
| **3. Value and position interventions at a shared temperature** | `amused_calibrated_factorial`, `meissonic_temperature_factorial`, `mmada_factorial`, `lavida_factorial`, `maskgit_T8`, `maskgit_T16`, `maskgit_T32` |
| **4. Ranking-strength recommendations** | `mmada_strength` |
| **5. Temperature and guidance** | `amused_guidance` |
| **Additional controls** | `amused_never_remask` and `maskgit_T4` |

<details>
<summary>Other generators and the MaskGIT reference</summary>


Replace `lavida_o` in the setup with `amused`, `meissonic`, `mmada` or `maskgit`.
Reuse the `score` environment and the COCO reference across text-to-image models.
For each configuration, use its filename stem as the experiment name in `outputs/`.
The generator takes `--rows START:STOP` for text-to-image jobs. Use nonoverlapping ranges
and keep aMUSEd batch boundaries at multiples of 20 rows.

MaskGIT uses ImageNet statistics. After downloading the MaskGIT weights, convert its
reference once. Use `collect_maskgit.py` in place of `score.py` for each cell.
The following commands generate and collect one cell of the eight-step experiment.

```bash
envs/score/bin/python scripts/convert_imagenet_stats.py \
    data/reference/ImageNet_256_train_stats.pt data/reference/imagenet256_train.npz
envs/maskgit/bin/python scripts/generate.py --experiment configs/maskgit_T8.json --cell C
envs/score/bin/python scripts/collect_maskgit.py --experiment configs/maskgit_T8.json --cell C
```

Each MaskGIT cell contains 50,000 images. During the FID cross-check, one dense
50,000 × 50,000 float64 matrix alone occupies about 20 GB of host memory.

</details>

### Analysis conventions

`scripts/analyze.py` reads features for the cells named in `tables`, `contrasts` and
`block_contrasts`. To score additional pairs from a temperature sweep, add the desired
`A-B` entries to `contrasts` in a copy of the configuration and pass that copy to the
analyzer with the original `--features` directory.

FID intervals use the basic paired bootstrap by default. The resampling unit is a prompt
for text-to-image models and a replicate within each class for MaskGIT. CLIP differences
and recovery ratios use percentile intervals. The default confidence level is 95%.
For the one-sided 95% upper limits in Table 2, take the upper endpoint at `--level 0.90`
with the interval convention for that row.

- **Table 2.** For aMUSEd use `block_contrasts`, which reports a Student's t interval over
  eight seed blocks on the same prompts. For LaViDa-O, compare `C` with `U_s0p8` and
  `U_s0p95` on the original panel and with `U_s0p95` on the second panel.
- **MMaDA in Table 2.** For the original row, use `C_s1p4_r16-U_s1` on all 1,400 prompts
  in `mmada_calibrated` with `--level 0.975`. For the expanded search, use
  `C_s1p2_r16-U_s0p9` with `--units 200:1400` to exclude the 200 tuning prompts.
  This row uses a percentile interval. Convert the analyzer's basic FID interval
  `[lo, hi]` with point estimate `d` to `[2*d - hi, 2*d - lo]` before rounding, including
  for the 90% interval. The second panel uses `mmada_calibrated_new`.
- **Table 4.** The release evaluates five fixed noise multipliers on 700 prompts.
  Section 4.5 explains how the two recommendations were obtained. The example below uses
  features from `C_s1p7_r4`, `C_s1p7_r16` and `C_s1p7_r256`.
- **Table 5.** Use `--level 0.975` for FID except at `g=4`, where the level is 0.95.
  In panel (b), `g10_UTG-g10_UT` compares guidance at matched temperatures.
  The constant-temperature baseline is `g10_U_s0p9`.

<details>
<summary>Table 4 commands for the three reported FID contrasts</summary>

```bash
mkdir -p results
envs/score/bin/python - <<'PY'
import json
from pathlib import Path

config = json.loads(Path("configs/mmada_strength.json").read_text())
config["contrasts"] = [
    "C_s1p7_r4-C_s1p7_r16",
    "C_s1p7_r256-C_s1p7_r16",
    "C_s1p7_r4-C_s1p7_r256",
]
Path("results/table4_config.json").write_text(json.dumps(config))
PY
envs/score/bin/python scripts/analyze.py --experiment results/table4_config.json \
    --features outputs/mmada_strength/features --out results/table4.json --level 0.975
```

</details>

## Reproducibility

- **Seeds.** The panels record seeds or seed streams for each run. Some samplers draw
  random numbers for a whole batch. For aMUSEd and MaskGIT, keep each image in its original
  batch and slot. Pair comparisons by evaluation unit.
- **Hardware.** GPU architecture, precision and library versions can change individual
  images even with fixed seeds. Use the following settings to match the paper as closely
  as possible. The aMUSEd random-position temperature sweep ran on Blackwell with PyTorch
  2.8, which differs from the pinned environment.

  | Model | Paper's GPUs | Precision |
  |---|---|---|
  | MaskGIT | RTX 6000 Ada | FP16 transformer, FP32 decoder, TF32 off |
  | aMUSEd-256 | RTX 6000 Ada and RTX PRO 6000 Blackwell | FP16 transformer, FP32 decoder |
  | Meissonic-1024 | RTX PRO 6000 Blackwell | FP32, deterministic algorithms |
  | MMaDA-8B | RTX 6000 Ada and RTX PRO 6000 Blackwell, Table 3 on Ada | BF16 transformer, FP32 decoder |
  | LaViDa-O | RTX 6000 Ada, PyTorch 2.6.0 and CUDA 12.4 | BF16 |

- **FID.** Generated images are resized directly to 299 px. The COCO reference is resized
  and center-cropped to 256 px first. Inception features use floating-point decoder outputs
  for aMUSEd and MaskGIT and saved PNGs for the other three models.
- **Intervals.** Table 3 uses the paper's bootstrap seeds. For some other rows the
  resampling seeds differ, so the last digits of the endpoints can vary.

## Licences

`env/third_party.sh` clones upstream repositories at the pinned commits, and
`patches/` holds the lines the paper changed. Short passages adapted from upstream code are marked in the
source and listed in `THIRD_PARTY_NOTICES.md`, with the licence texts in `LICENSES/`. Model weights keep
their own licences (aMUSEd, Meissonic, MMaDA, LaViDa-O, MaskGIT). LaViDa-O code and weights, and the patch
to its sampler, are limited to noncommercial research by the Adobe Research License. The prompt panels
contain COCO captions (CC BY 4.0) and GenEval prompts (MIT).

## Citation

If you use this code, please cite the paper.

```bibtex
@inproceedings{bpdv2027,
  title     = {{Better Positions or Different Values? Rethinking Confidence Ranking in Guided Masked Image Generation}},
  author    = {Xiaosheng He and Feng-Lin Liu and Lin Gao and Yu-Kun Lai and Huangying Zhan and Shin-Fang Chng and Yi Xu and Guosheng Lin},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=7sGDiOzoVT}
}
```
