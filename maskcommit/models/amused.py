# Portions adapted from the Diffusers AmusedPipeline, AmusedScheduler and VQ decoder.
# Copyright 2025 The HuggingFace Team. All rights reserved.
# Licensed under the Apache License, Version 2.0. See LICENSES/Apache-2.0.txt.
# Modified to compare position selection and token sampling under matched seeds.
"""Text-to-image aMUSEd-256 with the commit-step arms of the paper.

Model and environment
    ``amused/amused-256`` at Hugging Face revision 09b6259bf96dbe6d70a852b70812420fe02df55e, run through
    diffusers 0.37.1 (``AmusedPipeline``) in float16. The paper's aMUSEd runs used torch 2.7.0 (CUDA 12.8) and
    transformers 5.6.2, except the random-position temperature sweep, which used torch 2.8. ``weights/amused`` may hold a local copy of that snapshot (``model_index.json``,
    ``scheduler/``, ``text_encoder/``, ``tokenizer/``, ``transformer/``, ``vqvae/``); otherwise the pinned
    revision is read from the Hugging Face cache or Hub. The non-variant safetensors are loaded and cast to
    float16, as in the paper; ``check_weights`` compares the loaded parameters with the paper's checkpoint.

Sampling loop
    ``trajectory`` re-implements ``AmusedPipeline.__call__`` and ``AmusedScheduler.step`` of diffusers 0.37.1
    (Apache License 2.0) with the ranking score opened up. At every step all positions get candidate values
    X drawn from the guided proposal q = softmax((z_u + g (z_c - z_u)) / s), with the diffusers guidance
    scale g = 1 + w. At a non-final step every position is ranked by
        confidence = score + r * alpha_t * G,   alpha_t = linspace(2, 0, T)[t],  G = -log(-log U),
    the ``mask_len`` lowest confidences are masked and the rest keep X; the final step commits every
    remaining position. The score is (1 + lambda) log q_c(X) - lambda log q(X), with q_c = softmax(z_c / s)
    the prompt-conditional probability without guidance. With confidence ranking (lambda = -1), s = 1 and
    r = 1 the loop is the released sampler token for token, consuming the generator identically
    (``released_identity`` checks this).

Arms (``cell['arm']``)
    C     released confidence ranking (lambda = -1) at value temperature ``s`` and noise multiplier ``r``;
          ``r = 0`` is greedy ranking.
    COND  conditional-probability scoring (lambda = 0): score log q_c(X); values still come from q.
    ANTI  (appendix) lambda = +1: score 2 log q_c(X) - log q(X).
    U     uniformly random positions: score 0, so the noise alone orders the positions; values from q.
    V     the positions of U (same random stream, same positions at every step). At each non-final step the
          values at masked positions are drawn from the finite-gate approximation for ranking with noise
          multiplier ``r``: b(x) ~ q(x) * (1 - exp(-(q(x) / theta)^(1 / tau))), tau = r * alpha_t, with one
          theta per image so that the expected number of committed positions equals the step's commit count.
          The final step draws from q. ``position_r`` (default 1) is the noise multiplier of the random arm
          itself. ``gate_score='conditional'`` (appendix) uses log q_c instead of log q inside the gate.
    P     the positions of C at (``s``, ``r``): auxiliary candidates from q on the main generator, the same
          scores, noise, cutoff and re-masking. The auxiliary candidates are discarded and every newly
          committed position takes a value drawn from softmax(guided / ``value_s``) on a separate value
          generator. Committed tokens that stay committed keep their values; re-masked tokens become masked.

Loop variants (``cell['never_remask']``)
    False  the released loop. Committed tokens keep the large finite score log(finfo(float16).max) ~ 11.09
           and are ranked with everything else, so a strong Gumbel draw can re-mask them (C at s = 1, r = 6
           re-masks about 37 tokens per image).
    True   the confidence of committed tokens is set to +inf just before the sort, so they are never
           re-masked; nothing else changes and the random stream is consumed identically. The guidance
           experiment (configs/amused_guidance.json) and the r = 6 check (configs/amused_never_remask.json)
           use this loop.

Guidance and temperature schedules (``cell['schedule']``)
    Applied once to the proposal logits at every non-final step, with tau_t = r * alpha_t and
    f_t = tau_t / (1 + tau_t); the final step always uses the base (g, s).
    None      constant g and s.
    "T"       random positions at the temperature implied by confidence ranking: s_t = s f_t (arm U).
    "TG"      the same temperature plus the guidance implied by conditional scoring: g_t = 1 + (g - 1) f_t.
    "G"       (appendix) confidence ranking under g_t = 1 + (g - 1) f_t (arm C).
    "const"   constant guidance ``g_const`` at the non-final steps with s_t = s f_t; the final step uses
              ``g``, which equals ``g_const`` or keeps the source guidance (arm U).
    "mean"    guidance fixed at the mean of the "TG" guidance over the non-final steps, s_t = s f_t (arm U).
    "linear"  linear guidance decay from the first "TG" value with that mean, s_t = s f_t (arm U).

Numerical precision
    Transformer and text encoder in float16; logits, proposal softmax, candidate draws and ranking noise in
    float16; the confidence is float32 because alpha_t is a float32 tensor. The VQ decoder is upcast to
    float32 (its config sets ``force_upcast``) and returns images in [0, 1]. Matmul TF32 is off and cuDNN
    TF32 is on (``precision``). ``to_uint8`` and ``inception_input`` reproduce how the paper turned decoded
    images into PNG/CLIP inputs and into Inception inputs.

Seeding
    One ``torch.Generator`` on the device per (future, batch), seeded with the batch's integer seed from the
    panel (``batch_seeds``; ``scripts/generate.py`` copies the seeds of the cell's ``seed_stream`` and
    ``seed_block`` onto the rows). Arms in the same stream and block share a seed for each
    (future, batch). Arm P seeds its separate value generator with the batch's ``value_seed``. The paper drew one image
    per future, futures 0 and 1. Candidates and ranking noise come from single batch-wide calls on one
    generator, so an image's slot in its batch decides which random numbers it consumes: batch composition
    is part of the configuration (20 prompts per batch).

Panel fields (``rows``)
    ``prompt`` (or ``caption``): the text prompt.
    ``batch_start``: the panel index of the first prompt of the row's batch.
    ``seeds``: the batch's seed for each future; ``value_seeds`` (arm P): the batch's value seed per future.
    Rows of one batch must be contiguous and in panel order.

Cell keys
    arm, T (default 12), g, s (default 1), r (default 1), value_s (P), position_r and gate_score (V),
    never_remask (default False), schedule (default None), g_const ("const"), seed_stream and seed_block
    (read by scripts/generate.py), futures (default [0, 1]).
"""
from __future__ import annotations

import contextlib
import hashlib
import math
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "amused/amused-256"
REVISION = "09b6259bf96dbe6d70a852b70812420fe02df55e"
# float16 parameter content of the checkpoint the paper used: sha256 over the sorted state-dict entries
# (key, shape, dtype, bytes) of each submodule, right after loading.
WEIGHT_CONTENT_SHA256 = {
    "text_encoder": "1154e7b60e0b994930b2a02cdfd643c303e74b0ccf9c966bac4d649c2cd03ba4",
    "transformer": "479ba4f1cc6af34f2820b031fa462a5c87408593984c1f8552979b8c7f53dfe2",
    "vqvae": "c6d30060319bb3a27eb2226f445764d7090c586d3feb9bd801a365b997a7a0f8",
}
# arm -> (internal ranking arm, lambda)
_ARMS = {"C": ("confidence", -1.0), "COND": ("conditional_only", 0.0), "ANTI": ("reversed", 1.0),
         "U": ("iid", 0.0), "V": ("iid", 0.0), "P": ("confidence", -1.0)}
_SCHEDULES = {"C": (None, "G"), "U": (None, "T", "TG", "const", "mean", "linear")}


class SamplerError(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------- environment
@contextlib.contextmanager
def precision():
    """The backend settings of the paper's runs: matmul TF32 off, cuDNN TF32 on, cuDNN autotuning off."""
    saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    try:
        yield
    finally:
        (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
         torch.backends.cudnn.benchmark) = saved


def load(device: str = "cuda", weights: str | Path = ROOT / "weights" / "amused", dtype=torch.float16):
    """The float16 pipeline at the pinned revision (a local snapshot in ``weights`` takes precedence)."""
    from diffusers import AmusedPipeline

    weights = Path(weights)
    if (weights / "model_index.json").is_file():
        pipe = AmusedPipeline.from_pretrained(str(weights), torch_dtype=dtype)
    else:
        pipe = AmusedPipeline.from_pretrained(MODEL_ID, revision=REVISION, torch_dtype=dtype)
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def check_weights(pipe) -> dict:
    """True per submodule when its loaded parameters equal the checkpoint the paper used."""
    out = {}
    for name, want in WEIGHT_CONTENT_SHA256.items():
        h = hashlib.sha256()
        for k, v in sorted(getattr(pipe, name).state_dict().items()):
            h.update(k.encode())
            h.update(str(tuple(v.shape)).encode())
            h.update(str(v.dtype).encode())
            h.update(v.detach().to("cpu").contiguous().numpy().tobytes())
        out[name] = h.hexdigest() == want
    return out


# --------------------------------------------------------------------------------------- encode / decode
@torch.no_grad()
def encode(pipe, prompts, negative, device):
    """The released prompt and negative-prompt encoding and micro-conditioning (diffusers 0.37.1, Apache-2.0)."""
    tok = pipe.tokenizer(prompts, return_tensors="pt", padding="max_length", truncation=True,
                         max_length=pipe.tokenizer.model_max_length).input_ids.to(device)
    out = pipe.text_encoder(tok, return_dict=True, output_hidden_states=True)
    pe, ehs = out.text_embeds, out.hidden_states[-2]
    neg = [negative] * len(prompts) if isinstance(negative, str) else list(negative)
    tokn = pipe.tokenizer(neg, return_tensors="pt", padding="max_length", truncation=True,
                          max_length=pipe.tokenizer.model_max_length).input_ids.to(device)
    outn = pipe.text_encoder(tokn, return_dict=True, output_hidden_states=True)
    npe, nehs = outn.text_embeds, outn.hidden_states[-2]
    pe = torch.concat([npe, pe])
    ehs = torch.concat([nehs, ehs])
    size = pipe.transformer.config.sample_size * pipe.vae_scale_factor
    micro = torch.tensor([size, size, 0, 0, 6.0], device=device, dtype=ehs.dtype)
    micro = micro.unsqueeze(0).expand(2 * len(prompts), -1)
    return pe, ehs, micro


@torch.no_grad()
def decode(pipe, latents):
    """The released VQ decode path (diffusers 0.37.1, Apache-2.0), returning float images in [0, 1]."""
    n = latents.shape[0]
    vq = pipe.vqvae
    needs_up = vq.dtype == torch.float16 and vq.config.force_upcast
    if needs_up:
        vq.float()
    out = vq.decode(latents, force_not_quantize=True,
                    shape=(n, latents.shape[1], latents.shape[2],
                           vq.config.latent_channels)).sample.clip(0, 1)
    out = pipe.image_processor.postprocess(out, output_type="pt")
    if needs_up:
        vq.half()
    return out


def to_uint8(images):
    """(B, 3, H, W) in [0, 1] -> uint8 (B, H, W, 3) by round(255 x).

    This is how the paper wrote its PNGs and built CLIP inputs (the CLIP path rounded the same float32
    product in NumPy, which gives identical bytes).
    """
    return (images.clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


def inception_input(images):
    """Decoded images in [0, 1] -> the [-1, 1] tensor the paper fed to its Inception extractor.

    Use ``maskcommit.eval.inception.InceptionFeat.from_tensor(x, convention="reference")`` under
    ``precision()``: the paper resized the float image (no uint8 rounding before the 299 px resize) and
    stored the 2048-d features as float16.
    """
    return images * 2. - 1.


# ------------------------------------------------------------------------------------------ value laws
def finite_gate_tilt(probs, cond_logits, unknown_map, sched, timestep, r, s, policy, iters=60):
    """Replace the proposal at masked positions by the finite-gate law b ~ q * g(a - theta).

    g(z) = 1 - exp(-exp(z / tau)); q is the tempered guided proposal (``probs``); a = log q (policy "G",
    the confidence score) or log softmax(cond_logits / s) (policy "H", the conditional score);
    tau = r * temperature[step]; theta per image solves sum_i sum_x q g = k, with k the step's nominal
    commit count. Computed in float32 and returned in the dtype of ``probs``; known positions keep q.
    """
    n, m, v = probs.shape
    step_idx = (sched.timesteps == timestep).nonzero()
    ratio = (step_idx + 1) / len(sched.timesteps)
    mask_ratio = torch.cos(ratio * math.pi / 2)
    mask_len = (m * mask_ratio).floor()
    mask_len = torch.min(unknown_map.sum(dim=-1, keepdim=True) - 1, mask_len)
    mask_len = torch.max(torch.tensor([1], device=probs.device), mask_len)
    k = (unknown_map.sum(dim=-1) - mask_len.reshape(-1)).to(torch.float32)          # (n,)
    tau = float(r) * float(sched.temperatures[step_idx].item())
    assert tau > 0.
    q = probs.float()
    lq = torch.log(q.clamp_min(1e-30))
    if policy == "G":
        a = lq
    else:
        cl = cond_logits if s == 1.0 else cond_logits / s
        a = torch.log_softmax(cl.float(), dim=-1)
    u = unknown_map[:, :, None].to(q.dtype)                                             # masked positions only

    def kept(theta):                                                                    # theta: (n,)
        g = -torch.expm1(-torch.exp(torch.clamp((a - theta[:, None, None]) / tau, -80., 80.)))
        return (q * g * u).sum(dim=(1, 2))
    a_masked = torch.where(unknown_map[:, :, None], a, torch.full_like(a, float("nan")))
    lo = torch.nan_to_num(a_masked, nan=float("inf")).amin(dim=(1, 2)) - 50. * tau
    hi = torch.nan_to_num(a_masked, nan=float("-inf")).amax(dim=(1, 2)) + 50. * tau
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        above = kept(mid) > k
        lo = torch.where(above, mid, lo)
        hi = torch.where(above, hi, mid)
    theta = 0.5 * (lo + hi)
    g = -torch.expm1(-torch.exp(torch.clamp((a - theta[:, None, None]) / tau, -80., 80.)))
    b = q * g
    b = b / b.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    out = torch.where(unknown_map[:, :, None], b, q)
    return out.to(probs.dtype)


def guidance_schedule(gs, r, T):
    """The "TG" guidance at the non-final steps, its mean, and the mean-matched linear decay.

    Built from the scheduler's temperatures linspace(2, 0, T) computed on the CPU; note the grouping
    (gs - 1) * tau / (1 + tau), which differs from the loop's (gs - 1) * f in the last bits.
    """
    non_final = torch.linspace(2., 0., T).tolist()[:-1]
    taus = [r * t for t in non_final]
    g_d = [1. + (gs - 1.) * tau / (1. + tau) for tau in taus]
    g_bar = sum(g_d) / len(g_d)
    g_end = 2. * g_bar - g_d[0]
    assert g_end > 1., (g_end, "linear decay would reach a non-positive guidance weight")
    g_l = [g_d[0] + (g_end - g_d[0]) * i / (len(g_d) - 1) for i in range(len(g_d))]
    assert abs(sum(g_l) / len(g_l) - g_bar) < 1e-9
    return dict(tau=taus, D=g_d, mean=g_bar, L=g_l, K=[g_bar] * len(g_d))


def mapped_coordinates(gs, s, tau, *, schedule, final=False, step=0, T=12, r=6., g_const=None):
    """Guidance and temperature used at one step; the final commit-all step keeps the base values."""
    if final or schedule is None:
        return gs, s
    if not tau > 0:
        raise ValueError("a mapped non-final step needs a strictly positive tau")
    factor = tau / (1. + tau)
    if schedule == "G":
        return 1. + (gs - 1.) * factor, s
    if schedule == "TG":
        return 1. + (gs - 1.) * factor, s * factor
    if schedule == "T":
        return gs, s * factor
    if schedule == "const":
        return g_const, s * factor
    if schedule in ("mean", "linear"):
        sched = guidance_schedule(gs, r, T)
        assert abs(sched["tau"][step] - tau) < 1e-6, (sched["tau"][step], tau, step)
        return sched["K" if schedule == "mean" else "L"][step], s * factor
    raise ValueError(schedule)


# ------------------------------------------------------------------------------------------ the loop
@torch.no_grad()
def trajectory(*, pipe, prompt_embeds, encoder_hidden_states, micro_conds, n, gs, T, generator, device,
               lam, s, arm, r=1.0, never_remask=False, schedule=None, g_const=None, r_gate=None,
               gate_policy="G", value_generator=None, s_value=None, collect_trace=False, keep_steps=False):
    """The released loop with the ranking score generalised over (lambda, s, r); see the module docstring.

    Follows diffusers 0.37.1 AmusedPipeline.__call__ / AmusedScheduler.step (Apache-2.0): timesteps
    arange(T).flip(0); noise temperatures linspace(2, 0, T); one torch.multinomial per step and one
    float16 uniform_ per step except the last (timestep 0 commits everything and draws no ranking noise);
    candidates from the guided proposal; strict ``<`` cutoff at sorted(confidence)[mask_len]; cosine
    mask_len in float32; one batch-wide generator.
    """
    sched = pipe.scheduler
    mask_id = int(sched.config.mask_token_id)
    S = int(pipe.transformer.config.sample_size)
    sched.set_timesteps(T, (2, 0), device)
    latents = torch.full((n, S, S), mask_id, dtype=torch.long, device=device)
    trace, steps, ranking_audit = [], [], []
    n_multinomial = n_gumbel = n_transformer = 0
    n_nan = n_posinf = n_neginf = n_known_to_masked = 0
    greedy = r == 0.0
    if gs <= 1.0:
        raise SamplerError("at gs <= 1 the guided and conditional logits coincide and every "
                           "lambda collapses to the same arm")
    if greedy:
        if not (arm == "confidence" and lam == -1.0):
            raise SamplerError("r = 0 (greedy) is defined for confidence ranking only")
    elif not (r > 0.0):
        raise SamplerError("r must be positive: a non-positive multiplier inverts or removes the "
                           "released ranking noise rather than scaling it")

    for i, timestep in enumerate(sched.timesteps):
        model_input = torch.cat([latents] * 2)
        model_output = pipe.transformer(model_input, micro_conds=micro_conds,
                                        pooled_text_emb=prompt_embeds,
                                        encoder_hidden_states=encoder_hidden_states,
                                        cross_attention_kwargs=None)
        n_transformer += 1
        uncond_logits, cond_logits = model_output.chunk(2)
        if schedule is None:
            _gs, _s = gs, s
        else:
            _tau = r * float(sched.temperatures[i].item())
            _gs, _s = mapped_coordinates(gs, s, _tau, schedule=schedule, final=int(timestep) == 0,
                                         step=i, T=T, r=r, g_const=g_const)
        guided = uncond_logits + _gs * (cond_logits - uncond_logits)

        sample = latents.reshape(n, S * S)
        b, C, H, W = guided.shape
        guided = guided.reshape(b, C, H * W).permute(0, 2, 1)
        cond_logits = cond_logits.reshape(b, C, H * W).permute(0, 2, 1)
        unknown_map = sample == mask_id

        lg = guided if _s == 1.0 else guided / _s
        probs = lg.softmax(dim=-1)                       # the released float16 softmax
        if r_gate is not None and int(timestep) != 0:
            # arm V: the finite-gate law replaces the proposal at masked positions; the same multinomial
            # below draws from it, so the main random stream is consumed exactly as in arm U
            probs = finite_gate_tilt(probs, cond_logits, unknown_map, sched, timestep, r_gate, s, gate_policy)

        probs_ = probs.to(generator.device) if generator is not None else probs
        if probs_.device.type == "cpu" and probs_.dtype != torch.float32:
            probs_ = probs_.float()                      # multinomial has no CPU half-precision kernel
        probs_ = probs_.reshape(-1, probs.size(-1))
        pred = torch.multinomial(probs_, 1, generator=generator).to(device=probs.device)
        n_multinomial += 1
        pred = pred[:, 0].view(*probs.shape[:-1])
        pred = torch.where(unknown_map, pred, sample)
        if value_generator is not None:
            # arm P: fresh values for every position from softmax(guided / s_value) on a separate generator,
            # drawn after the main candidate draw; the candidates in ``pred`` still define the scores
            _vlg = guided if s_value == 1.0 else guided / s_value
            _vprobs = _vlg.softmax(dim=-1)
            _vp = _vprobs.to(value_generator.device)
            if _vp.device.type == "cpu" and _vp.dtype != torch.float32:
                _vp = _vp.float()
            _vp = _vp.reshape(-1, _vprobs.size(-1))
            _vals = torch.multinomial(_vp, 1, generator=value_generator).to(device=_vprobs.device)
            _vals = _vals[:, 0].view(*_vprobs.shape[:-1])
            _committed = torch.where(unknown_map, _vals, sample)
        else:
            _committed = pred

        if int(timestep) == 0:
            prev = _committed
            if collect_trace:
                trace.append({"step": i, "timestep": 0, "final_commit_all": True,
                              "n_unknown_before": unknown_map.sum(-1).reshape(-1).tolist(),
                              "n_committed_this_step": unknown_map.sum(-1).reshape(-1).tolist(),
                              "n_known_to_masked": [0] * n, "n_tied_at_cutoff": [0] * n})
        else:
            seq_len = sample.shape[1]
            step_idx = (sched.timesteps == timestep).nonzero()
            ratio = (step_idx + 1) / len(sched.timesteps)
            mask_ratio = torch.cos(ratio * math.pi / 2)
            # float32 cosine schedule: at T = 12 it masks 253, 247, 236, 221, 203, 181, 155, 127, 97, 66, 33
            # (float64 arithmetic would give 128 at step 7)
            mask_len = (seq_len * mask_ratio).floor()
            mask_len = torch.min(unknown_map.sum(dim=-1, keepdim=True) - 1, mask_len)
            mask_len = torch.max(torch.tensor([1], device=guided.device), mask_len)

            sel_guided = torch.gather(probs, -1, pred[:, :, None])[:, :, 0]
            if arm == "iid":
                score = torch.zeros_like(sel_guided)
            else:
                # The released clamp(1e-20) is a no-op in float16 (1e-20 rounds to 0), so either log can be
                # -inf. The released sampler clamps only the guided probability; it never computes the
                # conditional one.
                lg_guided = torch.log(sel_guided.clamp(1e-20))
                cl = cond_logits if _s == 1.0 else cond_logits / _s
                probs_cond = cl.softmax(dim=-1)
                sel_cond = torch.gather(probs_cond, -1, pred[:, :, None])[:, :, 0]
                lg_cond = torch.log(sel_cond.clamp(1e-20))
                # Zero coefficients are skipped, never multiplied: 0 * -inf is NaN, a NaN sorts last and
                # `NaN < cut_off` is False, so it would silently commit a position the released sampler
                # re-masks.
                parts = []
                if (1.0 + lam) != 0.0:
                    parts.append((1.0 + lam) * lg_cond)
                if lam != 0.0:
                    parts.append((-lam) * lg_guided)
                score = parts[0] if len(parts) == 1 else parts[0] + parts[1]
                bad = torch.isnan(score)
                if bool(bad.any()):
                    n_nan += int(bad.sum())
                    score = torch.where(bad, torch.full_like(score, float("-inf")), score)
            n_posinf += int(torch.isposinf(score).sum())
            n_neginf += int(torch.isneginf(score).sum())
            # Known tokens get log(finfo.max) as the released sampler does: a large finite score, not an
            # infinite one, so a strong Gumbel draw can still re-mask a committed token.
            known = torch.log(torch.tensor(torch.finfo(sel_guided.dtype).max,
                                           dtype=sel_guided.dtype, device=sel_guided.device))
            score = torch.where(unknown_map, score, known)

            # The noise takes the shape and dtype (float16) of the selected probabilities, as in the
            # released scheduler. CUDA float16 uniform_ maps draws that round to 1 back to 0, so U = 0 has
            # probability about 2**-12: G = -inf, and a committed token with that draw is re-masked even in
            # the random arm.
            noise = torch.zeros_like(sel_guided, device=generator.device).uniform_(
                0, 1, generator=generator).to(score.device)
            n_gumbel += 1
            gumbel = -torch.log((-torch.log(noise.clamp(1e-20))).clamp(1e-20))
            if greedy:
                # greedy ranking still draws the noise, so the random stream matches; explicit zeros avoid
                # 0 * inf
                jitter = torch.zeros_like(score)
            else:
                jitter = sched.temperatures[step_idx] * gumbel
                if r != 1.0:                       # r == 1 must evaluate the released expression
                    jitter = r * jitter            # grouping r * (alpha_t * G); the two groupings differ in fp
            confidence = score + jitter
            if never_remask:
                confidence = torch.where(unknown_map, confidence, torch.full_like(confidence, float("inf")))
            audit = {"nan": int(torch.isnan(confidence).sum()), "posinf": int(torch.isposinf(confidence).sum()),
                     "neginf": int(torch.isneginf(confidence).sum())}
            assert audit["nan"] == 0, "NaN supplied to the ranking sort"
            ranking_audit.append(audit)
            # strict `<`: positions tied with the cutoff stay committed, so a step can commit a few more
            # positions than its nominal count (ties are common with float16 noise)
            sorted_confidence = torch.sort(confidence, dim=-1).values
            cut_off = torch.gather(sorted_confidence, 1, mask_len.long())
            masking = confidence < cut_off
            prev = torch.where(masking, mask_id, _committed)
            k2m = (masking & ~unknown_map).sum(-1)
            n_known_to_masked += int(k2m.sum())
            if collect_trace:
                trace.append({"step": i, "timestep": int(timestep),
                              "mask_len": mask_len.reshape(-1).tolist(),
                              "n_unknown_before": unknown_map.sum(-1).reshape(-1).tolist(),
                              "n_committed_this_step": (unknown_map.sum(-1) - (prev == mask_id).sum(-1)
                                                        ).reshape(-1).tolist(),
                              "n_known_to_masked": k2m.reshape(-1).tolist(),
                              "n_tied_at_cutoff": (confidence == cut_off).sum(-1).reshape(-1).tolist()})
        latents = prev.reshape(n, S, S)
        if keep_steps:
            steps.append(latents.clone())

    if bool((latents == mask_id).any()):
        raise SamplerError("trajectory ended with uncommitted positions")
    return {"latents": latents, "n_multinomial": n_multinomial, "n_gumbel": n_gumbel,
            "n_transformer_calls": n_transformer, "n_forward_images": n_transformer * 2 * n,
            "n_nan_scores": n_nan, "n_posinf_scores": n_posinf, "n_neginf_scores": n_neginf,
            "n_known_to_masked": n_known_to_masked, "trace": trace, "steps": steps,
            "ranking_audit": ranking_audit}


# ----------------------------------------------------------------------------------------- cells
def resolve(cell: dict) -> dict:
    """Cell -> keyword arguments of ``trajectory`` (without model inputs and generators)."""
    arm = cell["arm"]
    if arm not in _ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    native_arm, lam = _ARMS[arm]
    schedule = cell.get("schedule")
    if schedule not in _SCHEDULES.get(arm, (None,)):
        raise ValueError(f"schedule {schedule!r} is not defined for arm {arm}")
    kw = dict(gs=float(cell["g"]), T=int(cell.get("T", 12)), s=float(cell.get("s", 1.0)), arm=native_arm,
              lam=lam, never_remask=bool(cell.get("never_remask", False)), schedule=schedule)
    if schedule == "const":
        kw["g_const"] = float(cell["g_const"])
    if arm == "V":
        kw["r"] = float(cell.get("position_r", 1.0))
        kw["r_gate"] = float(cell["r"])
        kw["gate_policy"] = {"confidence": "G", "conditional": "H"}[cell.get("gate_score", "confidence")]
    else:
        kw["r"] = float(cell.get("r", 1.0))
    if arm == "P":
        kw["s_value"] = float(cell["value_s"])
    if kw["r"] == 0.0 and arm != "C":
        raise ValueError("r = 0 (greedy) is defined for arm C only")
    return kw


def _batches(rows):
    starts, groups = [], []
    for i, row in enumerate(rows):
        st = int(row["batch_start"])
        if starts and starts[-1] == st:
            groups[-1].append(i)
        elif st in starts:
            raise ValueError("rows of one batch must be contiguous")
        else:
            starts.append(st)
            groups.append([i])
    return list(zip(starts, groups))


def _prompt(row):
    return row["prompt"] if "prompt" in row else row["caption"]


def iter_batches(model, cell: dict, rows: list[dict], device: str = "cuda", collect_trace: bool = False):
    """Generate in the paper's order (futures outer, batches inner), one dict per (future, batch).

    Each dict holds ``future``, ``batch_start``, ``rows`` (indices into ``rows``), ``seed``, ``images``
    (decoded float images in [0, 1] on the device) and ``result`` (the trajectory record).
    """
    kw = resolve(cell)
    futures = [int(u) for u in cell.get("futures", (0, 1))]
    for fi, future in enumerate(futures):
        for batch_start, idx in _batches(rows):
            with precision():
                prompts = [_prompt(rows[i]) for i in idx]
                pe, ehs, micro = encode(model, prompts, "", device)
                sd = int(rows[idx[0]]["seeds"][future])
                gen = torch.Generator(device=device).manual_seed(sd)
                vgen = None
                if cell["arm"] == "P":
                    vsd = int(rows[idx[0]]["value_seeds"][future])
                    vgen = torch.Generator(device=device).manual_seed(vsd)
                res = trajectory(pipe=model, prompt_embeds=pe, encoder_hidden_states=ehs, micro_conds=micro,
                                 n=len(idx), generator=gen, device=device, value_generator=vgen,
                                 collect_trace=collect_trace, **kw)
                images = decode(model, res["latents"])
            if not bool(torch.isfinite(images).all()):
                raise SamplerError("non-finite decoded image")
            yield dict(future=future, future_index=fi, batch_start=batch_start, rows=idx, seed=sd,
                       images=images, result=res)


def generate(model, cell: dict, rows: list[dict], device: str = "cuda") -> list[np.ndarray]:
    """uint8 HxWx3 images, row-major: for each row, one image per future (the paper's order)."""
    nf = len(cell.get("futures", (0, 1)))
    out: list = [None] * (len(rows) * nf)
    for item in iter_batches(model, cell, rows, device):
        pixels = to_uint8(item["images"])
        for j, ri in enumerate(item["rows"]):
            out[ri * nf + item["future_index"]] = pixels[j]
    return out


@torch.no_grad()
def released_identity(model, prompts, g: float = 10.0, T: int = 12, seed: int = 0, device: str = "cuda") -> bool:
    """Positive control: arm C at s = 1, r = 1 equals the released scheduler step by step, generator included."""
    with precision():
        n = len(prompts)
        pe, ehs, micro = encode(model, prompts, "", device)
        sched = model.scheduler
        S = int(model.transformer.config.sample_size)
        sched.set_timesteps(T, (2, 0), device)
        latents = torch.full((n, S, S), int(sched.config.mask_token_id), dtype=torch.long, device=device)
        g_ref = torch.Generator(device=device).manual_seed(seed)
        ref = []
        for timestep in sched.timesteps:
            out = model.transformer(torch.cat([latents] * 2), micro_conds=micro, pooled_text_emb=pe,
                                    encoder_hidden_states=ehs, cross_attention_kwargs=None)
            u, c = out.chunk(2)
            latents = sched.step(model_output=u + g * (c - u), timestep=timestep, sample=latents,
                                 generator=g_ref).prev_sample
            ref.append(latents.clone())
        g_ext = torch.Generator(device=device).manual_seed(seed)
        ext = trajectory(pipe=model, prompt_embeds=pe, encoder_hidden_states=ehs, micro_conds=micro, n=n, gs=g,
                         T=T, generator=g_ext, device=device, lam=-1.0, s=1.0, arm="confidence", r=1.0,
                         keep_steps=True)
        same = len(ref) == len(ext["steps"]) == T and all(torch.equal(a, b) for a, b in zip(ref, ext["steps"]))
        return bool(same and torch.equal(g_ref.get_state(), g_ext.get_state()))
