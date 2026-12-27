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

The [20 configurations](configs/) specify 204 sampler settings across five models.
Running all of them would generate about 1.55 million images. Each comparison can be run
separately. The package covers evaluation at fixed settings. It omits the original
model-selection runs, the derivation of the recommended strengths, generated images,
the GenEval detector, figure scripts and most appendix experiments.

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
Check the [third-party terms](THIRD_PARTY_NOTICES.md) and obtain any required
model access before downloading.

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
LaViDa-O resolves its vision, tokenizer and decoder references offline through
`weights/lavida_aux`. If you installed an earlier version, rerun the weight download
command to populate this directory. The decoder uses a local link to the same checkpoint.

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
| **3. How much of the FID gain can each intervention recover?** | `amused_calibrated_factorial`, `meissonic_temperature_factorial`, `mmada_factorial`, `lavida_factorial`, `maskgit_T8`, `maskgit_T16`, `maskgit_T32` |
| **4. Ranking-strength recommendations** | `mmada_strength` |
| **5. Temperature and guidance** | `amused_guidance` |
| **Additional controls** | `amused_never_remask` and `maskgit_T4` |

### Other text-to-image models

Replace `lavida_o` in the setup commands with `amused`, `meissonic` or `mmada`.
Use the same COCO reference for all four models. Score Meissonic, MMaDA and LaViDa-O
in the `score` environment. **Score aMUSEd in the same environment used to generate it**
to preserve FP16 CLIP inference and batch order. Download the scoring weights once
with `bash weights/download_weights.sh score`.

For aMUSEd the generator saves Inception features from floating-point images under
`outputs/<experiment>/features/`. Keep the original `<cell>.<start>-<stop>.npz`
files alongside the PNGs. The scorer checks that the shards cover every prompt
exactly once. Use complete batches of 20 prompts and the same shard boundaries when
resuming. For example, the first shard uses `--rows 0:20`. Ranges start at zero
and exclude the end index. Give each modified configuration a new filename to keep its outputs separate.

For the five `amused_temperature` cells `U_s0p4`, `U_s0p6`, `U_s0p8`, `U_s1`
and `U_s1p25`, run `bash env/setup_env.sh amused_sweep` and use
`envs/amused_sweep/bin/python` for generation and scoring. The other cells,
including `Um_`, use `envs/amused/bin/python`. Both environments share the weights.

### MaskGIT on ImageNet

MaskGIT takes complete batches of 16 images. To try one batch, use `--batches 0:1`.
The optional `--png-limit` only limits the saved previews. Each full cell contains
3,125 batches, or 50,000 images.

```bash
bash env/third_party.sh maskgit
bash env/setup_env.sh maskgit
bash weights/download_weights.sh maskgit
envs/score/bin/python scripts/convert_imagenet_stats.py \
    data/reference/ImageNet_256_train_stats.pt data/reference/imagenet256_train.npz
cfg=configs/maskgit_T8.json
envs/maskgit/bin/python scripts/generate.py --experiment "$cfg" --cell C --batches 0:1 --png-limit 2
```

For the full eight-step calibration comparison in Table 2, resume the first cell and
generate the random baseline. The collector checks the image IDs and class labels.

```bash
cfg=configs/maskgit_T8.json
for cell in C U_cal; do
    envs/maskgit/bin/python scripts/generate.py --experiment "$cfg" --cell "$cell"
    envs/score/bin/python scripts/collect_maskgit.py --experiment "$cfg" --cell "$cell"
done
envs/score/bin/python scripts/analyze.py --experiment "$cfg" \
    --features outputs/maskgit_T8/features --out results/maskgit_T8_calibration.json \
    --profile calibration --workers 1
```

The large-sample FID computation uses a 2,048 × 2,048 covariance matrix. A single
50,000 × 2,048 feature array in double precision still takes about 0.82 GB.
Start with one worker and increase concurrency only if host memory permits.
The loader verifies the pinned SHA-256 digests of the two model checkpoints,
the VQGAN configuration and the ImageNet reference before loading them.

### Reproduce the table rows

The configurations specify how to pair samples, which prompts to include,
and which confidence levels and bootstrap streams to use. Run `scripts/analyze.py`
on the feature directory for the configuration. For the expanded MMaDA comparison
in Table 2, generate and score `C_s1p2_r16` and `U_s0p9` on the original panel,
then run

```bash
envs/score/bin/python scripts/analyze.py --experiment configs/mmada_calibrated.json \
    --features outputs/mmada_calibrated/features --out results/mmada_expanded.json \
    --profile expanded
```

| Comparison | Which analysis to run |
|---|---|
| Table 1 | The default analysis uses the confidence level for each comparison, including 99% for LaViDa-O at temperature 1.6. |
| Table 2, aMUSEd | `--profile calibration` reads eight pairs of seed blocks and reports a Student t interval over blocks on the same 2,000 captions. |
| Table 2, MMaDA original | Use `mmada_calibrated` with `--contrast C_s1p4_r16-U_s1` for the 97.5% basic interval on all 1,400 prompts. |
| Table 2, MMaDA expanded | `--profile selection` compares 12 settings on the first 200 prompts. `--profile expanded` evaluates the selected pair on the other 1,200 with a 95% percentile interval. |
| Table 2, MMaDA second panel | Use `mmada_calibrated_new` with its default 95% basic interval. See the panel note below. |
| Table 2, LaViDa-O | In `lavida_calibrated`, `--profile calibration` uses only `C`, `U_s0p8` and `U_s0p95`. For just one comparison use `--contrast C-U_s0p95`. Use the default for `lavida_calibrated_new`. |
| Table 2, MaskGIT | `--profile calibration` uses 10,000 paired resamples within classes. |
| Table 3 | Run the default analysis with the full configuration. Read `tables.same_temperature.fid`. MaskGIT uses 1,000 resamples for the factorial comparisons. |
| Table 4 | The default evaluates five fixed noise multipliers on 700 prompts. `--profile table4` restricts the analysis to the three reported pairwise contrasts among `r = 4, 16, 256`. |
| Table 5 | Run the default for `amused_guidance`. For panel (b), `g10_UTG-g10_UT` compares guidance at matched temperatures. The constant-temperature baseline is `g10_U_s0p9`. |

**MMaDA second panel.** Its 1,400 captions share no source images with the 700 prompts
used to choose these settings or with the first evaluation panel. Other MMaDA studies
used 73 of the same source images, 15 with identical captions. Four of the 73 appeared
with different captions in a separate tuning study. Runs we checked on other models
shared 815 source images with the second panel. These counts overlap. See Appendix E.1
and the [panel manifest](data/panels/MANIFEST.json).

## Reproducibility

- **Seeds.** The panels record seeds or seed streams for each run. Some samplers draw
  random numbers for a whole batch. For aMUSEd and MaskGIT, keep each image in its original
  batch and slot. Pair comparisons by evaluation unit.
- **Hardware.** GPU architecture, precision and library versions can change individual
  images even with fixed seeds. Use the following settings to match the paper as closely
  as possible. The aMUSEd random-position temperature sweep ran on Blackwell with PyTorch
  2.8 in the separate `amused_sweep` environment. Leave room for the decoder's
  workspace. In our tests, a tight memory cap changed some decoded pixels even when
  every sampled token was identical.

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
- **Intervals.** FID differences use basic paired bootstrap intervals unless the
  study specifies another method. CLIP differences and recovery ratios use percentile
  intervals. Each FID contrast reports `interval90` and `upper95`, the one-sided 95%
  upper limit. The analyzer applies the specified method directly. Use `--level` only
  to override the configured confidence level. The output records the resampling settings.
- **Verification.** The offline tests cover panel integrity, random streams,
  feature alignment and interval calculations. We tested generation with pretrained
  weights on all five models in existing environments. Both LaViDa-O test images
  (`P_cal` and `C`, first prompt of their respective panels) matched the archived
  PNGs byte for byte. On aMUSEd, running the original and packaged samplers on the
  same Blackwell GPU reproduced all 80 test images pixel for pixel. The calibrated
  run on Blackwell differed from the original Ada output.
  We have not regenerated all 1.55 million images in fresh environments.

## Licenses

The authors' original code and documentation are available under the [MIT License](LICENSE).
The [third-party notices](THIRD_PARTY_NOTICES.md) cover adapted code, model-specific
terms and data attribution. The LaViDa-O sampler patch is restricted to noncommercial
research under the [Adobe Research License](LICENSES/Adobe-Research-License.pdf).
The prompt panels include COCO annotations (CC BY 4.0) and GenEval prompts (MIT).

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
