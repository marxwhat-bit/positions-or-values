"""Text-to-image MMaDA-8B with the four commit-step arms of the paper.

Upstream model code: MMaDA (Gen-Verse/MMaDA, MIT License), imported unmodified from ``third_party/MMaDA``
at commit 3cdb8709635beb29f66e4e23cd66060872ac3996 (cloned by ``env/third_party.sh``). Only the sampling loop is
copied here: ``t2i_generate_controlled`` is ``MMadaModelLM.t2i_generate`` (``models/modeling_mmada.py``) with the
changes marked ``CHANGE``; every other line keeps its upstream form, random calls and arithmetic order.

Weights (Hugging Face cache layout under ``weights/mmada``, see ``weights/download_weights.sh``):
  Gen-Verse/MMaDA-8B-MixCoT  revision 3ee0085f0c42541f1134aae30482954451952406  transformer and tokenizer
  showlab/magvitv2           revision 5c3fa78f8b3523347c5cd1a4c97f3c4e96f33d5d  MAGVIT-v2 VQ tokenizer

Sampler. One image per call: 1,024 image tokens (32 x 32, codebook 8,192), decoded to 512 x 512. Every step runs
the transformer on the prompt and on the empty prompt and combines them as ``(1 + w) * cond - w * uncond``
(released w = 3.5). A candidate is drawn for every masked position from the proposal ``softmax(logits / s)``, and
the number of positions left masked after each step follows the released cosine schedule (released T = 15).
Ranking noise is Gumbel noise scaled by ``r * prod_{j=1..t+1} (1 - j / T)`` at step t: the released compounding
schedule with its initial temperature 1 multiplied by ``r`` (released r = 1); the factor j = T makes the final
step noise-free for every r.
As released, a position that is already committed takes the largest BF16 value as its probability (log score
about 88.7); under strong noise it can be masked again, which the released sampler also allows.

Arms (``cell['arm']``):
  C  confidence ranking: positions are ranked by the log-probability of their candidate plus ranking noise, and
     the candidates at the selected positions are committed. ``cell['score']`` (C only) picks the probability:
     'proposal' (default, the released score), 'conditional' (the unguided conditional distribution at
     temperature s; appendix arm COND) or 'cold' (the guided proposal at temperature 1; appendix few-step arm).
  U  random positions: every masked position scores log 1 = 0, so the noise alone ranks them; values are drawn
     from the proposal at temperature s. The paper's U cells use r = 1.
  V  random positions as in U, at the noise of ``r``; values are drawn from the finite-gate approximation
     ``b ~ q * G((log q - theta) / tau)`` with ``G(a) = 1 - exp(-exp(a))``, ``tau`` the ranking noise of the step
     and one threshold ``theta`` per step, solved in FP64 so that the expected number of committed positions
     equals the step's commit count. The final step draws from the proposal.
  P  positions selected exactly as in C (auxiliary candidates from the proposal at s, the same scores, noise,
     ties and primary random stream), then the auxiliary candidates are discarded and every committed value is
     redrawn from ``softmax(logits / value_s)`` with a separate generator; the final step commits every remaining
     position with a redrawn value.

Selection (``cell['selection']``, required):
  'exact'   exactly the scheduled number of positions stays masked at every step: positions are sorted by score
            with a stable sort over a random permutation drawn from the tie generator, so the permutation only
            orders exact ties (frequent with BF16 scores). Used by configs/mmada_factorial.json. Arms V
            and P exist only in this form.
  'cutoff'  the released rule: positions whose score lies strictly below the scheduled order statistic stay
            masked, so a tie at the cutoff commits a few extra tokens. Used by the other MMaDA configs
            (temperature, calibration and ranking-strength experiments). Arm C with ``s = r = 1`` and 'cutoff' is the
            released sampler; ``check_released_identity`` verifies that on the local GPU.

Other cell keys: ``s`` (required), ``r`` (default 1), ``value_s`` (P, required), ``w`` (default 3.5),
``T`` (default 15).

Panel fields (one dict per prompt; ``generate`` returns images in row order):
  caption     prompt text ('prompt' is accepted as an alias)
  seed        seeds torch (CPU and CUDA) and NumPy before the image; candidate draws and ranking noise use the
              default CUDA generator, so this integer fixes both
  tie_seed    seed of the tie generator (selection 'exact' only)
  value_seed  seed of the value generator of arm P
  seeds / tie_seeds  lists replacing seed / tie_seed when a prompt has several images; the images are
              returned in list order

Precision: transformer weights, logits, guidance, softmax, candidate draws, scores and Gumbel noise are BF16
(released); the finite-gate solve is FP64; the VQ decoder runs in FP32. During ``generate`` the PyTorch defaults
used by the paper's runs are set explicitly (TF32 matmul off, cuDNN TF32 on, cuDNN benchmark off) and restored
afterwards, so flags set by other modules cannot change the decoded pixels. Images are bit-reproducible only on
the GPU family and software stack that produced them; the paper's cells came from NVIDIA Ada and Blackwell GPUs
with torch 2.7.0 (CUDA 12.8), transformers 4.46.0 and diffusers 0.32.2. Batch size is one image (two sequences
per forward pass for guidance); the finite-gate solve assumes it.
"""
from __future__ import annotations

import contextlib
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "third_party" / "MMaDA"
UPSTREAM_COMMIT = "3cdb8709635beb29f66e4e23cd66060872ac3996"
CHECKPOINT, CHECKPOINT_REVISION = "Gen-Verse/MMaDA-8B-MixCoT", "3ee0085f0c42541f1134aae30482954451952406"
VQ, VQ_REVISION = "showlab/magvitv2", "5c3fa78f8b3523347c5cd1a4c97f3c4e96f33d5d"

RELEASED = dict(guidance_scale=3.5, timesteps=15, generation_temperature=1.0, schedule='cosine',
                max_text_len=512, seq_len=1024, codebook_size=8192, resolution=512)
SPECIAL = ("<|soi|>", "<|eoi|>", "<|sov|>", "<|eov|>", "<|t2i|>", "<|mmu|>", "<|t2v|>", "<|v2v|>", "<|lvg|>")


def _upstream():
    """Import the upstream package from third_party/MMaDA and refuse another top-level ``models`` package."""
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))
    import models
    if not Path(models.__file__).resolve().is_relative_to(UPSTREAM.resolve()):
        raise ImportError(f"'models' resolves to {models.__file__}, not to {UPSTREAM}; import this module first")
    return models


def load(device: str = "cuda", weights: str | Path = ROOT / "weights" / "mmada"):
    _upstream()
    from transformers import AutoTokenizer
    from models import MAGVITv2, MMadaModelLM, get_mask_schedule
    from training.prompting_utils import UniversalPrompting
    cache = str(weights)
    tok = AutoTokenizer.from_pretrained(CHECKPOINT, revision=CHECKPOINT_REVISION, cache_dir=cache,
                                        padding_side='left')
    uni = UniversalPrompting(tok, max_text_len=RELEASED['max_text_len'], special_tokens=SPECIAL, ignore_id=-100,
                             cond_dropout_prob=0.1, use_reserved_token=True)
    vq = MAGVITv2.from_pretrained(VQ, revision=VQ_REVISION, cache_dir=cache).to(device)
    vq.requires_grad_(False); vq.eval()
    model = MMadaModelLM.from_pretrained(CHECKPOINT, revision=CHECKPOINT_REVISION, cache_dir=cache,
                                         trust_remote_code=True, torch_dtype=torch.bfloat16)
    model.to(device); model.eval()
    return {'tok': tok, 'uni': uni, 'vq': vq, 'model': model, 'mask_token_id': int(model.config.mask_token_id),
            'schedule': get_mask_schedule(RELEASED['schedule']), 'device': device}


def exact_from_scores(scores, mask_len, tie_generator):
    """Mask exactly ``mask_len`` lowest-scoring positions per row.

    A uniform random permutation from ``tie_generator`` is used as a secondary key, so it only orders positions
    with exactly equal scores; a stable sort keeps every strict inequality of the scores.
    """
    perms = torch.stack([torch.randperm(scores.shape[1], device=scores.device, generator=tie_generator)
                         for _ in range(scores.shape[0])])
    order = torch.argsort(scores.gather(1, perms), dim=1, stable=True)
    order = perms.gather(1, order)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(scores.shape[1], device=scores.device).expand_as(order))
    return rank < mask_len.long().reshape(-1, 1)


def mask_exact(mask_len, probs, temperature, generator, tie_generator):
    from models.sampling import log, gumbel_noise
    scores = log(probs) + temperature * gumbel_noise(probs, generator=generator)
    return exact_from_scores(scores, mask_len, tie_generator)


# Adapted from MMadaModelLM.t2i_generate in Gen-Verse/MMaDA (models/modeling_mmada.py at the commit above).
# Copyright (c) 2025 Ling Yang. MIT License (see THIRD_PARTY_NOTICES.md). Lines marked CHANGE differ from upstream.
def t2i_generate_controlled(self, input_ids=None, uncond_input_ids=None, attention_mask=None,
                            uncond_attention_mask=None, temperature=1.0, timesteps=18, guidance_scale=0,
                            noise_schedule=None, generator=None, config=None, seq_len=1024, mask_token_id=126336,
                            resolution=512, codebook_size=8192, s=1.0, r=1.0, arm='C', selection='exact',
                            score='proposal', tie_seed=None, value_s=None, value_seed=None, **kwargs):
    from models.sampling import mask_by_random_topk
    assert arm in ('C', 'U', 'V', 'P') and s > 0 and r >= 0
    assert selection in ('exact', 'cutoff') and score in ('proposal', 'conditional', 'cold')
    tie_generator = None
    if selection == 'exact':                                                         # CHANGE: tie generator
        tie_generator = torch.Generator(device=input_ids.device).manual_seed(int(tie_seed))
    value_generator = None
    if arm == 'P':                                                                   # CHANGE: value generator
        assert value_seed is not None and value_s is not None and float(value_s) > 0
        value_generator = torch.Generator(device=input_ids.device).manual_seed(int(value_seed))
    num_vq_tokens = seq_len
    num_new_special_tokens = 0
    uni_prompting = kwargs.get("uni_prompting", None)
    input_ids_minus_lm_vocab_size = input_ids[:, -(num_vq_tokens + 1):-1].clone()
    input_ids_minus_lm_vocab_size = torch.where(input_ids_minus_lm_vocab_size == mask_token_id, mask_token_id,
                                                input_ids_minus_lm_vocab_size - len(uni_prompting.text_tokenizer) - num_new_special_tokens)
    if uncond_input_ids is not None:
        uncond_prefix = uncond_input_ids[:, :resolution + 1]
    temperature = temperature * r                                                    # CHANGE: initial noise times r
    for step in range(timesteps):
        if uncond_input_ids is not None and guidance_scale > 0:
            uncond_input_ids = torch.cat([uncond_prefix, input_ids[:, resolution + 1:]], dim=1)
            model_input = torch.cat([input_ids, uncond_input_ids])
            all_attention_mask = torch.cat([attention_mask, uncond_attention_mask], dim=0)
            attention_bias = (all_attention_mask[:, :, None] & all_attention_mask[:, None, :]).bool().unsqueeze(1)
            logits = self(model_input, attention_bias=attention_bias).logits
            cond_logits, uncond_logits = torch.chunk(logits, 2, dim=0)
            logits = (1 + guidance_scale) * cond_logits - guidance_scale * uncond_logits
            logits = logits[:, -(num_vq_tokens + 1):-1, len(uni_prompting.text_tokenizer) + num_new_special_tokens:
                            len(uni_prompting.text_tokenizer) + num_new_special_tokens + codebook_size]
            cond_vq = cond_logits[:, -(num_vq_tokens + 1):-1, len(uni_prompting.text_tokenizer) + num_new_special_tokens:
                                  len(uni_prompting.text_tokenizer) + num_new_special_tokens + codebook_size]   # CHANGE: conditional logits
        else:
            attention_bias = (attention_mask[:, :, None] & attention_mask[:, None, :]).bool().unsqueeze(1)
            logits = self(input_ids, attention_bias=attention_bias).logits
            logits = logits[:, -(num_vq_tokens + 1):-1, len(uni_prompting.text_tokenizer) + num_new_special_tokens:
                            len(uni_prompting.text_tokenizer) + num_new_special_tokens + codebook_size]
            cond_vq = logits                                                         # CHANGE: no guidance
        probs = (logits / s).softmax(dim=-1)                                          # CHANGE: released logits.softmax
        unknown_now = (input_ids_minus_lm_vocab_size == mask_token_id)
        draw_probs = probs
        if arm == 'V' and step < timesteps - 1:
            # CHANGE: draw the candidate from the finite-gate law instead of the proposal.
            # theta solves sum_i sum_x q_i(x) G((log q_i(x) - theta)/tau) = k over the masked positions, with
            # G(a) = 1 - exp(-exp(a)) and tau the ranking noise this step uses. The final step keeps the proposal.
            ratio_g = 1.0 * (step + 1) / timesteps
            tau_g = float(temperature) * (1.0 - ratio_g)
            m_now = int(unknown_now.sum())
            ml = (num_vq_tokens * noise_schedule(torch.tensor(ratio_g))).floor()
            ml = float(max(1.0, min(m_now - 1, float(ml))))
            k_g = m_now - ml
            if tau_g > 1e-6 and k_g >= 1:
                lq = torch.log_softmax(torch.log(probs[0][unknown_now[0]].double().clamp_min(1e-300)), -1)
                q = lq.exp()
                gate = lambda th: -torch.expm1(-torch.exp(((lq - th) / tau_g).clamp(max=30.)))
                lo = float(lq.min()) - 60. * tau_g; hi = float(lq.max()) + 60. * tau_g
                for _ in range(100):
                    mid = .5 * (lo + hi)
                    if float((q * gate(mid)).sum()) > k_g:
                        lo = mid
                    else:
                        hi = mid
                theta = .5 * (lo + hi)
                a_g = ((lq - theta) / tau_g)
                # log(1 - exp(-exp(a))) in a numerically stable form.
                lg = torch.where(a_g < -15, a_g, torch.log((-torch.expm1(-torch.exp(a_g.clamp(-30., 30.)))).clamp_min(1e-300)))
                lb = torch.log_softmax(lq + lg, -1)
                draw_probs = probs.clone()
                draw_probs[0][unknown_now[0]] = lb.exp().to(draw_probs.dtype)
                row = draw_probs[0][unknown_now[0]]
                assert bool(torch.isfinite(row).all()) and float(row.sum(-1).min()) > 0.9, 'gate tilt not a distribution'
        sampled = draw_probs.reshape(-1, logits.size(-1))
        sampled_ids = torch.multinomial(sampled, 1, generator=generator)[:, 0].view(*logits.shape[:-1])
        unknown_map = input_ids_minus_lm_vocab_size == mask_token_id
        sampled_ids = torch.where(unknown_map, sampled_ids, input_ids_minus_lm_vocab_size)
        ratio = 1.0 * (step + 1) / timesteps
        mask_ratio = noise_schedule(torch.tensor(ratio))
        if score == 'conditional':                                                    # CHANGE: ranking probability
            score_probs = (cond_vq / s).softmax(dim=-1)
        elif score == 'cold':
            score_probs = logits.softmax(dim=-1)
        else:
            score_probs = probs
        selected_probs = torch.gather(score_probs, -1, sampled_ids.long()[..., None])
        selected_probs = selected_probs.squeeze(-1)
        if arm in ('U', 'V'):                                                         # CHANGE: random positions
            selected_probs = torch.where(unknown_map, torch.ones_like(selected_probs), selected_probs)
        selected_probs = torch.where(unknown_map, selected_probs, torch.finfo(selected_probs.dtype).max)
        mask_len = (num_vq_tokens * mask_ratio).floor().unsqueeze(0).to(logits.device)
        mask_len = torch.max(torch.tensor([1], device=logits.device),
                             torch.min(unknown_map.sum(dim=-1, keepdim=True) - 1, mask_len))
        temperature = temperature * (1.0 - ratio)
        if selection == 'exact':                                                      # CHANGE: exact counts
            masking = mask_exact(mask_len, selected_probs, temperature, generator, tie_generator)
            assert int(masking.sum()) == int(mask_len.max()), 'exact count failed'
            assert torch.equal(sampled_ids[~unknown_map], input_ids_minus_lm_vocab_size[~unknown_map]), 'existing unmasked values changed'
        else:
            masking = mask_by_random_topk(mask_len, selected_probs, temperature, generator=generator)
        if arm == 'P':
            # CHANGE: discard the auxiliary candidates; every masked position gets a value drawn from q_v with the
            # value generator, the selected positions keep it, and the final step commits every remaining position
            value_probs = (logits / value_s).softmax(dim=-1)
            value_ids = torch.multinomial(value_probs.reshape(-1, logits.size(-1)), 1, generator=value_generator)[:, 0].view(*logits.shape[:-1])
            sampled_ids = torch.where(unknown_map, value_ids, sampled_ids)
        input_ids[:, -(num_vq_tokens + 1):-1] = torch.where(masking, mask_token_id,
                                                            sampled_ids + len(uni_prompting.text_tokenizer) + num_new_special_tokens)
        input_ids_minus_lm_vocab_size = torch.where(masking, mask_token_id, sampled_ids)
    return sampled_ids


def seed_all(seed):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); np.random.seed(seed % (2 ** 32))


def rng_digest(device):
    return hashlib.sha256(torch.cuda.get_rng_state(device).cpu().numpy().tobytes()
                          + torch.get_rng_state().numpy().tobytes()).hexdigest()


@contextlib.contextmanager
def _paper_backend_flags():
    """PyTorch's default precision flags, as in the paper's runs; restored on exit."""
    saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
             torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    try:
        yield
    finally:
        (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
         torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic) = saved


def _tokens(b, prompt, seed, w=None, T=None, released_method=False, **sampler):
    """Token ids (1, 1024) of one image and the random-state digest after sampling."""
    w = RELEASED['guidance_scale'] if w is None else w
    T = RELEASED['timesteps'] if T is None else T
    image_tokens = torch.ones((1, RELEASED['seq_len']), dtype=torch.long, device=b['device']) * b['mask_token_id']
    ids, am = b['uni'](([prompt], image_tokens.clone()), 't2i_gen')
    uids, uam = b['uni']((([''], image_tokens.clone())), 't2i_gen')
    seed_all(seed)
    kw = dict(input_ids=ids, uncond_input_ids=uids, attention_mask=am, uncond_attention_mask=uam, guidance_scale=w,
              temperature=RELEASED['generation_temperature'], timesteps=T, noise_schedule=b['schedule'],
              noise_type='mask', seq_len=RELEASED['seq_len'], uni_prompting=b['uni'], config=None)
    with torch.no_grad():
        if released_method:
            tokens = b['model'].t2i_generate(**kw)
        else:
            tokens = t2i_generate_controlled(b['model'], **sampler, **kw)
    return tokens, rng_digest(b['device'])


@torch.no_grad()
def decode(b, tokens):
    """uint8 image (512, 512, 3), the array the paper saved with PIL ``Image.fromarray(img).save(path, 'PNG')``."""
    tokens = torch.clamp(tokens, max=RELEASED['codebook_size'] - 1, min=0)
    img = b['vq'].decode_code(tokens)
    img = torch.clamp((img + 1.0) / 2.0, min=0.0, max=1.0) * 255.0
    img = img.permute(0, 2, 3, 1).cpu().numpy().astype(np.uint8)[0]
    return img


def _row_items(row, arm, selection):
    prompt = row['caption'] if 'caption' in row else row['prompt']
    if 'seeds' in row:
        seeds = list(row['seeds'])
        ties = list(row['tie_seeds']) if selection == 'exact' else [None] * len(seeds)
        values = list(row.get('value_seeds', [None] * len(seeds)))
    else:
        seeds, ties, values = [row['seed']], [row['tie_seed'] if selection == 'exact' else None], [row.get('value_seed')]
    for seed, tie, value in zip(seeds, ties, values, strict=True):
        if arm == 'P' and value is None:
            raise ValueError('arm P needs a value_seed in every row')
        yield prompt, int(seed), tie, value


def generate(model, cell: dict, rows: list[dict], device: str = "cuda") -> list[np.ndarray]:
    """uint8 images (512, 512, 3) in row order. The device is the one given to ``load``."""
    arm, selection = cell['arm'], cell['selection']
    score = cell.get('score', 'proposal')
    if arm not in ('C', 'U', 'V', 'P') or selection not in ('exact', 'cutoff'):
        raise ValueError(f"unknown arm or selection: {arm!r}, {selection!r}")
    if score != 'proposal' and arm != 'C':
        raise ValueError("'score' applies to arm C only")
    if arm == 'P' and cell.get('value_s') is None:
        raise ValueError("arm P needs 'value_s'")
    sampler = dict(s=float(cell['s']), r=float(cell.get('r', 1.0)), arm=arm, selection=selection, score=score,
                   value_s=None if arm != 'P' else float(cell['value_s']))
    w = float(cell.get('w', RELEASED['guidance_scale']))
    T = int(cell.get('T', RELEASED['timesteps']))
    images = []
    with _paper_backend_flags():
        for row in rows:
            for prompt, seed, tie_seed, value_seed in _row_items(row, arm, selection):
                tokens, _ = _tokens(model, prompt, seed, w=w, T=T, tie_seed=tie_seed, value_seed=value_seed, **sampler)
                images.append(decode(model, tokens))
    return images


def check_released_identity(model, prompt: str = "a photo of a red cube on a blue table", seed: int = 0) -> bool:
    """True if arm C with 'cutoff' at s = r = 1 equals the unmodified upstream sampler token for token and leaves
    the random state where upstream leaves it. Run it once on a new GPU before generating."""
    with _paper_backend_flags():
        a, ra = _tokens(model, prompt, seed, released_method=True)
        c, rc = _tokens(model, prompt, seed, s=1.0, r=1.0, arm='C', selection='cutoff')
    return bool(torch.equal(a, c)) and ra == rc
