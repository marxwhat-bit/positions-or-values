# Portions adapted from the Meissonic scheduler for position and value interventions.
# Copyright 2024 The HuggingFace Team and The MeissonFlow Team. All rights reserved.
# Licensed under the Apache License, Version 2.0. See LICENSES/Apache-2.0.txt.
"""Meissonic-1024 text-to-image sampling with the commit-step arms of the paper.

Upstream code: Meissonic (github.com/viiika/Meissonic, commit a9de06ca8c02c467aec3da275605fc59380299e2,
Apache-2.0), cloned to ``third_party/Meissonic`` by ``env/third_party.sh meissonic``, which also applies
``patches/meissonic_scheduler.patch`` to ``src/scheduler.py``. The patch adds two options to ``Scheduler``:
``token_temperature`` (s) and ``ranking_signal`` ("confidence" or "random"). With their defaults the patched
step is the released step bit for bit. The pipeline and transformer are used unmodified.

Weights are loaded by repository id and revision from the Hugging Face cache (HF_HOME), which
``weights/download_weights.sh meissonic`` fills; if the directory ``weights/meissonic`` exists, it is used as the
hub cache directory instead:
  MeissonFlow/Meissonic                   revision 7ee5068bcebaaf6165e5d77c2969aa3b38e17b38
      transformer/, vqvae/, tokenizer/, scheduler/
  laion/CLIP-ViT-H-14-laion2B-s32B-b79K   revision 1c2b8495b28150b8a4922ee1c8edee224c284c0c
      config.json, model.safetensors (the text encoder)

Sampling follows the released pipeline with one prompt and one image per call: 1024x1024 pixels (64x64 = 4096
tokens), T steps (64 in the paper), guided logits z_u + g (z_c - z_u) where the reference branch z_u uses the
released negative prompt, micro-conditioning at the pipeline defaults (aesthetic score 6, crop (0, 0)), and the
cosine schedule: after step t (of n_t masked positions), min(floor(4096 cos(pi (t + 1) / (2 T))), n_t - 1)
positions stay masked (at least 1), so k_t = n_t minus that number are committed, and the last step commits
every remaining position. The ranking noise is tau_t = linspace(2r, 0, T)[t], so r = 1 is the release.
q_s = softmax(guided logits / s).

Arms (``cell['arm']``):
  C     released confidence ranking: candidate values drawn from q_s at every position; each unknown position
        scores log q_s(candidate) + tau_t * Gumbel and the k_t highest are committed with their candidates.
        Committed positions score log(float32 max) + tau_t * Gumbel, so very strong noise can re-mask them,
        exactly as in the release.
  U     uniformly random positions: unknown positions score the Gumbel term alone; values from q_s.
  V     uniformly random positions; values drawn from the finite-gate approximation for ranking at (s, tau_t):
        b(x) prop. to q_s(x) (1 - exp(-(q_s(x) / theta)^(1 / tau_t))), with one theta per step chosen so that
        the expected number of commits equals k_t. The last step commits every remaining position from q_s.
  P     positions selected exactly as in C (auxiliary candidates from q_s, the same scores, noise and
        generator), then the auxiliary candidates are discarded and every newly committed position (and every
        position of the last step) gets a fresh draw from q_value_s, made with a second generator.
  COND  as C, but the score of a candidate is its probability under softmax(z_c / s), the conditional branch
        alone; the candidates themselves still come from the guided q_s.

Cell parameters: arm, g (guidance), T (steps, default 64), s, r (ranking-noise multiplier, default 1; it does
not change U's positions), value_s and value_seed_field (P only, see Seeding).

Panel fields (``rows``):
  prompt       the text prompt (a COCO caption or a GenEval prompt).
  seeds        list of int, one per output image, in output order; ``seed`` (one int) is accepted for one image.
               Each seed initialises the image's torch.Generator on the device, which drives every token draw
               and every Gumbel draw of the scheduler.
  value seed   int, P only: the row field named by the cell's ``value_seed_field``.

Seeding: every seed is the integer used for that image in the paper, stored in the panel. All arms of a prompt
share its seeds. The P value generator is seeded with the row's value seed for that cell.

Precision: every weight and activation in float32, TF32 off, deterministic algorithms with the cuBLAS workspace
setting ":4096:8", and the math-only scaled-dot-product attention backend. The paper's images were generated on
NVIDIA RTX PRO 6000 Blackwell GPUs (compute capability 12.0) with torch 2.7.0+cu128, diffusers 0.33.1 and
transformers 4.51.3, where these settings gave bit-identical images across cards and processes. Other GPU
architectures or library versions can change the generated images.

Output: one uint8 array of shape (1024, 1024, 3) per image, the pipeline's own 8-bit conversion
(round(255 * clip(x, 0, 1))); these are the pixels of the PNG files and the input of every image metric.
"""
from __future__ import annotations

import hashlib
import inspect
import math
import os
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

# Must be set before the first cuBLAS call; the paper set it before starting Python.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "third_party" / "Meissonic"
MODEL_ID = "MeissonFlow/Meissonic"
MODEL_REVISION = "7ee5068bcebaaf6165e5d77c2969aa3b38e17b38"
TEXT_ENCODER_ID = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
TEXT_ENCODER_REVISION = "1c2b8495b28150b8a4922ee1c8edee224c284c0c"
# sha256 of src/scheduler.py after the patch (the upstream file has f6e4c99de7c3ba75cca18e07d42b7551a5443d8c9bec6b32fca96542ca9824b7).
PATCHED_SCHEDULER_SHA256 = "c486831fa42320153fa3ccf61a5a8fe5c97aa8f35d9615c020224b77385c4d47"
# sha256 of the upstream files used unmodified
UPSTREAM_SHA256 = {"src/pipeline.py": "9f167a6c764fa8b64a384583cf66655d9839db44585eb15ada375a92434ce228",
                   "src/transformer.py": "7f0fd778e25298d4036b4dc0a63335bcf75d789e441b892109b3ad3dd9f78116"}
RESOLUTION = 1024
NEGATIVE_PROMPT = ("worst quality, low quality, low res, blurry, distortion, watermark, logo, signature, "
                   "text, jpeg artifacts, signature, sketch, duplicate, ugly, identifying mark")
ARMS = ("C", "U", "V", "P", "COND")


def _set_numerics():
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)


def _upstream():
    """The patched upstream scheduler module ``src.scheduler``."""
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))
    import src.scheduler as sm

    path = Path(sm.__file__).resolve()
    if path.parent.parent != UPSTREAM.resolve():
        raise ImportError(f"another package named 'src' shadows {UPSTREAM}: {path}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != PATCHED_SCHEDULER_SHA256:
        raise RuntimeError(f"{path} is not the patched scheduler; run env/third_party.sh meissonic")
    for rel, want in UPSTREAM_SHA256.items():
        if hashlib.sha256((UPSTREAM / rel).read_bytes()).hexdigest() != want:
            raise RuntimeError(f"{UPSTREAM / rel} differs from the pinned upstream commit")
    return sm


# ------------------------------------------------------------------------------------------------ V: finite gate
def gate_tilt_full(probs, unknown_map, k, tau, iters=60):
    """Finite-gate committed-value law (score log q), with k given by the caller; any batch size."""
    q = probs.float(); lq = torch.log(q.clamp_min(1e-30))
    u = unknown_map[:, :, None].to(q.dtype)

    def kept(theta):
        g = -torch.expm1(-torch.exp(torch.clamp((lq - theta[:, None, None]) / tau, -80., 80.)))
        return (q * g * u).sum(dim=(1, 2))
    lm = torch.where(unknown_map[:, :, None], lq, torch.full_like(lq, float('nan')))
    lo = torch.nan_to_num(lm, nan=float('inf')).amin(dim=(1, 2)) - 50. * tau
    hi = torch.nan_to_num(lm, nan=float('-inf')).amax(dim=(1, 2)) + 50. * tau
    for _ in range(iters):
        mid = .5 * (lo + hi); above = kept(mid) > k
        lo = torch.where(above, mid, lo); hi = torch.where(above, hi, mid)
    theta = .5 * (lo + hi)
    g = -torch.expm1(-torch.exp(torch.clamp((lq - theta[:, None, None]) / tau, -80., 80.)))
    b = q * g; b = b / b.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    return torch.where(unknown_map[:, :, None], b, q).to(probs.dtype), float((kept(theta) - k).abs().max())


def gate_tilt(probs, unknown_map, k, tau, iters=36):
    """Same law as gate_tilt_full, solved only over the masked rows (batch 1); 36 halvings of a bracket of width
    about max|log q| + 100 tau leave an error far below float32 resolution of the commit count."""
    if probs.shape[0] != 1:
        return gate_tilt_full(probs, unknown_map, k, tau, iters=60)
    idx = unknown_map[0].nonzero().flatten()
    q = probs[0, idx].float(); lq = torch.log(q.clamp_min(1e-30))

    def kept(theta):
        return (q * -torch.expm1(-torch.exp(torch.clamp((lq - theta) / tau, -80., 80.)))).sum()
    lo, hi = lq.min() - 50. * tau, lq.max() + 50. * tau
    kk = k[0]
    for _ in range(iters):
        mid = .5 * (lo + hi); above = kept(mid) > kk
        lo = torch.where(above, mid, lo); hi = torch.where(above, hi, mid)
    theta = .5 * (lo + hi)
    b = q * -torch.expm1(-torch.exp(torch.clamp((lq - theta) / tau, -80., 80.)))
    b = b / b.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    out = probs.clone(); out[0, idx] = b.to(probs.dtype)
    return out, float((kept(theta) - kk).abs())


def _v_scheduler_class(sm):
    mask_by_random_topk = sm.mask_by_random_topk

    class VScheduler(sm.Scheduler):
        # Adapted from Meissonic src/scheduler.py Scheduler.step (Apache-2.0, The HuggingFace Team and The
        # MeissonFlow Team): at every step but the last the proposal at masked positions is replaced by the
        # finite-gate law before the token draw, and positions are uniformly random.
        def step(self, model_output, timestep, sample, starting_mask_ratio=1, generator=None, return_dict=True):
            two_dim_input = sample.ndim == 3 and model_output.ndim == 4
            if two_dim_input:
                batch_size, codebook_size, height, width = model_output.shape
                sample = sample.reshape(batch_size, height * width)
                model_output = model_output.reshape(batch_size, codebook_size, height * width).permute(0, 2, 1)
            unknown_map = sample == self.config.mask_token_id
            probs = (model_output / self.token_temperature).softmax(dim=-1)
            seq_len = sample.shape[1]
            if timestep != 0:
                step_idx = (self.timesteps == timestep).nonzero()
                ratio = (step_idx + 1) / len(self.timesteps)
                mask_ratio = starting_mask_ratio * torch.cos(ratio * math.pi / 2)
                mask_len = (seq_len * mask_ratio).floor()
                mask_len = torch.min(unknown_map.sum(dim=-1, keepdim=True) - 1, mask_len)
                mask_len = torch.max(torch.tensor([1], device=model_output.device), mask_len)
                k = (unknown_map.sum(dim=-1) - mask_len.reshape(-1)).to(torch.float32)
                tau = float(self.temperatures[step_idx].item())
                probs, _k_error = gate_tilt(probs, unknown_map, k, tau)
            device = probs.device
            probs_ = probs.to(generator.device) if generator is not None else probs
            if probs_.device.type == 'cpu' and probs_.dtype != torch.float32:
                probs_ = probs_.float()
            probs_ = probs_.reshape(-1, probs.size(-1))
            pred_original_sample = torch.multinomial(probs_, 1, generator=generator).to(device=device)
            pred_original_sample = pred_original_sample[:, 0].view(*probs.shape[:-1])
            pred_original_sample = torch.where(unknown_map, pred_original_sample, sample)
            if timestep == 0:
                prev_sample = pred_original_sample
            else:
                selected_probs = torch.gather(probs, -1, pred_original_sample[:, :, None])[:, :, 0]
                selected_probs = torch.where(unknown_map, selected_probs, torch.finfo(selected_probs.dtype).max)
                selected_probs = torch.where(unknown_map, torch.ones_like(selected_probs), selected_probs)  # random positions
                masking = mask_by_random_topk(mask_len, selected_probs, self.temperatures[step_idx], generator)
                prev_sample = torch.where(masking, self.config.mask_token_id, pred_original_sample)
            if two_dim_input:
                prev_sample = prev_sample.reshape(batch_size, height, width)
                pred_original_sample = pred_original_sample.reshape(batch_size, height, width)
            if not return_dict:
                return (prev_sample, pred_original_sample)
            return sm.SchedulerOutput(prev_sample, pred_original_sample)
    return VScheduler


# ------------------------------------------------------------------------------------------------ P and COND
def _derive_step(sm, replacements):
    """The patched upstream ``Scheduler.step`` with whole lines replaced; every other line runs unchanged."""
    lines = textwrap.dedent(inspect.getsource(sm.Scheduler.step)).splitlines()
    new = list(lines)
    for old, rep in replacements:
        hits = [i for i, line in enumerate(lines) if line.strip() == old]
        if len(hits) != 1:
            raise RuntimeError("anchor not found exactly once: " + old)
        i = hits[0]
        indent = lines[i][:len(lines[i]) - len(lines[i].lstrip())]
        new[i] = indent + rep
    if sum(a != b for a, b in zip(lines, new)) != len(replacements):
        raise RuntimeError("derivation must change exactly the anchored lines")
    ns = dict(vars(sm))
    exec(compile("\n".join(new) + "\n", "<patched Scheduler.step, derived>", "exec"), ns)
    return ns["step"]


# P: both lines that write the committed values now write fresh draws; candidate draws, scores, noise, masking
# (including the released re-masking of known positions) and the last step's commit-all are unchanged.
P_ANCHORS = (
    ("prev_sample = pred_original_sample",
     "prev_sample = self.fresh_values(model_output, sample, unknown_map)"),
    ("prev_sample = torch.where(masking, self.config.mask_token_id, pred_original_sample)",
     "prev_sample = torch.where(masking, self.config.mask_token_id, "
     "self.fresh_values(model_output, sample, unknown_map))"))
# COND: only the score site changes.
COND_ANCHORS = (
    ("selected_probs = torch.gather(probs, -1, pred_original_sample[:, :, None])[:, :, 0]",
     "selected_probs = torch.gather(self._ranking_distribution(probs), -1, pred_original_sample[:, :, None])[:, :, 0]"),)


def _p_scheduler_class(sm):
    derived = _derive_step(sm, P_ANCHORS)

    class PScheduler(sm.Scheduler):
        step = derived
        value_state = None          # {"v": value temperature, "generator": the value generator}

        def fresh_values(self, model_output, sample, unknown_map):
            """Fresh draws from q_v at unknown positions, the canvas at known ones (the unchanged masking then
            masks, keeps or re-masks exactly as the released step)."""
            st = self.value_state
            q = (model_output / st['v']).softmax(dim=-1)
            g = st['generator']
            q_ = q.to(g.device)
            if q_.device.type == 'cpu' and q_.dtype != torch.float32:
                q_ = q_.float()
            fresh = torch.multinomial(q_.reshape(-1, q.size(-1)), 1, generator=g).to(device=q.device)
            fresh = fresh[:, 0].view(*q.shape[:-1])
            return torch.where(unknown_map, fresh, sample)
    return PScheduler


def _cond_scheduler_class(sm):
    derived = _derive_step(sm, COND_ANCHORS)

    class CondScheduler(sm.Scheduler):
        def configure(self, s):
            self.ranking_signal = 'confidence'
            self.token_temperature = s
            self.cond_s = s
            self._pending = None
            self._positive = None
            return self

        def observe_branches(self, output):
            """Forward hook on the transformer: keeps its (negative, positive) logits; returns None."""
            assert isinstance(output, torch.Tensor) and output.ndim == 4
            assert output.shape[0] == 2, 'one image per CFG call, negative branch first'
            assert self._pending is None, 'unconsumed or duplicate transformer query'
            self._pending = output.chunk(2)

        def _ranking_distribution(self, probs):
            c = self._positive
            assert c is not None
            if c.ndim == 4:
                b, vocab, height, width = c.shape
                c = c.reshape(b, vocab, height * width).permute(0, 2, 1)
            assert c.shape == probs.shape
            # Values remain the guided proposal; only the ranking uses the conditional branch.
            return (c / self.cond_s).softmax(dim=-1)

        def step(self, model_output, timestep, sample, starting_mask_ratio=1, generator=None, return_dict=True):
            assert self._pending is not None, 'must observe the negative/positive query'
            neg, pos = self._pending
            assert pos.shape == neg.shape == model_output.shape
            self._positive = pos
            try:
                return derived(self, model_output, timestep, sample, starting_mask_ratio, generator, return_dict)
            finally:
                self._pending = None
                self._positive = None
    return CondScheduler


# ------------------------------------------------------------------------------------------------ public API
def load(device: str = "cuda", weights: str | Path | None = ROOT / "weights" / "meissonic"):
    """The released fp32 pipeline (the arguments of upstream inference.py, at pinned revisions)."""
    _set_numerics()
    sm = _upstream()
    from src.pipeline import Pipeline
    from src.transformer import Transformer2DModel
    from diffusers import VQModel
    from transformers import CLIPTextModelWithProjection, CLIPTokenizer

    cache = str(weights) if weights is not None and Path(weights).is_dir() else None   # None: HF_HOME
    kw = dict(revision=MODEL_REVISION, cache_dir=cache)
    model = Transformer2DModel.from_pretrained(MODEL_ID, subfolder="transformer", **kw)
    vq_model = VQModel.from_pretrained(MODEL_ID, subfolder="vqvae", **kw)
    text_encoder = CLIPTextModelWithProjection.from_pretrained(TEXT_ENCODER_ID, revision=TEXT_ENCODER_REVISION,
                                                               cache_dir=cache)
    tokenizer = CLIPTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer", **kw)
    scheduler = sm.Scheduler.from_pretrained(MODEL_ID, subfolder="scheduler", **kw)
    pipe = Pipeline(vq_model, tokenizer=tokenizer, text_encoder=text_encoder, transformer=model, scheduler=scheduler)
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    dtypes = {n: next(getattr(pipe, n).parameters()).dtype for n in ("transformer", "vqvae", "text_encoder")}
    if set(dtypes.values()) != {torch.float32}:
        raise RuntimeError(f"the paper's sampler is fp32 only: {dtypes}")
    classes = {"base": sm.Scheduler, "V": _v_scheduler_class(sm), "P": _p_scheduler_class(sm),
               "COND": _cond_scheduler_class(sm)}
    return SimpleNamespace(pipe=pipe, base_config=pipe.scheduler.config, classes=classes)


def _scheduler(model, cell, row, seed, device):
    """A fresh scheduler for one image, configured for the cell's arm."""
    arm, s = cell["arm"], float(cell["s"])
    if arm in ("C", "U"):
        sch = model.classes["base"].from_config(model.base_config)
        sch.ranking_signal = "confidence" if arm == "C" else "random"
        sch.token_temperature = s
    elif arm == "V":
        sch = model.classes["V"].from_config(model.base_config)
        sch.ranking_signal = "random"
        sch.token_temperature = s
    elif arm == "P":
        sch = model.classes["P"].from_config(model.base_config)
        sch.ranking_signal = "confidence"
        sch.token_temperature = s
        fseed = int(row[cell["value_seed_field"]])
        sch.value_state = {"v": float(cell["value_s"]), "generator": torch.Generator(device=device).manual_seed(fseed)}
    elif arm == "COND":
        sch = model.classes["COND"].from_config(model.base_config).configure(s)
    else:
        raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")
    return sch


def _seeds(row):
    return [int(x) for x in row["seeds"]] if "seeds" in row else [int(row["seed"])]


@torch.no_grad()
def generate(model, cell: dict, rows: list[dict], device: str = "cuda") -> list[np.ndarray]:
    """Images for ``rows`` under ``cell``, in row order and, within a row, in seed order."""
    if cell["arm"] not in ARMS:
        raise ValueError(f"unknown arm {cell['arm']!r}; expected one of {ARMS}")
    g, T, r = float(cell["g"]), int(cell.get("T", 64)), float(cell.get("r", 1.0))
    pipe = model.pipe
    mask_id = int(model.base_config.mask_token_id)
    out = []
    for row in rows:
        prompt = row.get("prompt", row.get("caption"))
        for seed in _seeds(row):
            sch = _scheduler(model, cell, row, seed, device)
            pipe.scheduler = sch
            gen = torch.Generator(device=device).manual_seed(seed)
            holder = {}

            def cb(step_idx, timestep, latents):
                holder["tokens"] = latents

            hook = None
            if cell["arm"] == "COND":
                hook = pipe.transformer.register_forward_hook(
                    lambda module, args, output, sch=sch: sch.observe_branches(output))
            try:
                images = pipe(prompt=[prompt], negative_prompt=[NEGATIVE_PROMPT], height=RESOLUTION, width=RESOLUTION,
                              guidance_scale=g, num_inference_steps=T, generator=gen, temperature=(2 * r, 0),
                              callback=cb, callback_steps=1).images
            finally:
                if hook is not None:
                    hook.remove()
            if bool((holder["tokens"] == mask_id).any()):
                raise RuntimeError("mask tokens remain after the last step")
            out.append(np.array(images[0].convert("RGB"), dtype=np.uint8))
    return out
