"""Class-conditional MaskGIT (ImageNet 256) with the four commit-step arms of the paper.

Upstream model code: MaskGIT-PyTorch (Besnier et al.), used unmodified from
``third_party/Maskgit-pytorch`` (cloned at the pinned commit by ``env/third_party.sh``).
Weights: ``weights/maskgit/pretrained_maskgit`` (see ``weights/download_weights.sh``).

Arms (``cell['arm']``):
  C  released confidence ranking: candidate values drawn from the proposal at value
     temperature ``s``, positions ranked by the candidate's log-probability plus Gumbel
     noise ``alpha * (1 - t / (T - 1))``; the candidates are committed.
  U  uniformly random positions; values drawn from the proposal at temperature ``s``.
  V  uniformly random positions; values drawn from the finite-gate approximation at
     ``(s, alpha)`` to the law of a value given that its position is committed,
     with one threshold per state fitted so that the expected commit count is ``k``.
  P  positions selected exactly as in C (auxiliary candidates, same scores and noise),
     then the auxiliary candidates are discarded and fresh values are drawn at the
     selected positions from the proposal at ``value_s``.
  temp  (appendix) uniformly random positions with the power-form tilt ``q**(1 + 1/tau)``.

Guidance follows the upstream linear ramp ``w_t = 3 t / (T - 1)``; commit counts follow
the upstream arccos schedule. The transformer runs under FP16 autocast, the VQGAN decoder
in FP32, and TF32 is disabled.
"""
from __future__ import annotations

import hashlib
import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "third_party" / "Maskgit-pytorch"

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False


def seed_batch(seed: int) -> int:
    """Seed every generator for one batch of 16 images with the batch's seed from the panel."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return seed


def schedule(T: int) -> list[int]:
    """Upstream arccos commit counts (256 tokens)."""
    r = torch.linspace(1, 0, T)
    v = torch.arccos(r) / (math.pi * 0.5)
    k = (v / v.sum() * 256).round().int()
    k[k == 0] = 1
    k[-1] += 256 - k.sum()
    assert k.sum() == 256 and (k > 0).all()
    return k.tolist()


# Verify the pinned bytes on the same stream used by the restricted loader.
_CHECKPOINTS = {
    "MaskGIT/MaskGIT_ImageNet_256.pth": "74b38fa16c92da3db79f9aac3c9d0d2ef5cb6ea283c48908213f10d786304462",
    "VQGAN/last.ckpt": "e38a3aed8c86e8d47436f611325b3a23888cab70a0cc56c13cd84e8d4aab6e71",
    "VQGAN/model.yaml": "cbd6fa371d07bf5bb960e32186e6e81356accbefdcc722bf94583b6a98bda00c",
}


def _load_asset(weights, name, loader):
    with (weights / name).open("rb") as stream:
        checksum = hashlib.sha256()
        for block in iter(lambda: stream.read(8 << 20), b""):
            checksum.update(block)
        if checksum.hexdigest() != _CHECKPOINTS[name]:
            raise ValueError(f"unexpected SHA256 for {name}, check the pinned MaskGIT download")
        stream.seek(0)
        return loader(stream)


def _checkpoint(stream):
    return torch.load(stream, map_location="cpu", weights_only=True)


def load(device: str = "cuda", weights: str | Path = ROOT / "weights" / "maskgit" / "pretrained_maskgit",
         decode: bool = True):
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))
    from omegaconf import OmegaConf
    from Network.transformer import MaskTransformer
    from Network.Taming.models.vqgan import VQModel

    weights = Path(weights)
    m = SimpleNamespace(patch_size=16, codebook_size=1024, args=SimpleNamespace(device=device, mask_value=1024))
    m.vit = MaskTransformer(img_size=256, hidden_dim=768, codebook_size=1024, depth=24, heads=16,
                            mlp_dim=3072, dropout=0.1)
    ck = _load_asset(weights, "MaskGIT/MaskGIT_ImageNet_256.pth", _checkpoint)
    m.vit.load_state_dict(ck["model_state_dict"], strict=True)
    del ck
    m.vit = m.vit.to(device).eval()
    if decode:
        cfg = _load_asset(weights, "VQGAN/model.yaml", OmegaConf.load)
        m.ae = VQModel(**cfg.model.params)
        ck = _load_asset(weights, "VQGAN/last.ckpt", _checkpoint)["state_dict"]
        out = m.ae.load_state_dict(ck, strict=False)
        assert not out.missing_keys, out
        assert all(x.startswith("loss.") for x in out.unexpected_keys), out
        del ck
        m.ae = m.ae.to(device).eval()
    return m


def normalize(q):
    q = q.double() if q.dtype == torch.float64 else q.float()
    return q / q.sum(-1, keepdim=True)


def finite_gate(q, logh, k, mask=None, iters=48):
    """Finite-gate value law. q: proposal [B, M, V]; logh: log(score probability) / tau.

    One threshold eta per state is found by bisection so that the expected number of
    committed positions equals k. Returns the committed-value law and eta.
    """
    if mask is None:
        mask = torch.ones(q.shape[:2], dtype=torch.bool, device=q.device)
    m = mask.sum(-1)
    if bool((m == k).all()):
        return normalize(q), torch.zeros(q.shape[0], device=q.device, dtype=q.dtype)
    assert bool((m > k).all()) and k > 0
    valid = mask[:, :, None] & (q > 0)
    low = logh.masked_fill(~valid, torch.inf).amin((1, 2)) - 30
    high = logh.masked_fill(~valid, -torch.inf).amax((1, 2)) + 30
    weighted = q * mask[:, :, None]
    for _ in range(iters):
        eta = (low + high) / 2
        gate = -torch.expm1(-torch.exp((logh - eta[:, None, None]).clamp(max=40)))
        total = (weighted * gate).sum((1, 2))
        low = torch.where(total > k, eta, low)
        high = torch.where(total > k, high, eta)
    eta = (low + high) / 2
    gate = -torch.expm1(-torch.exp((logh - eta[:, None, None]).clamp(max=40)))
    err = ((weighted * gate).sum((1, 2)) - k).abs()
    assert err.max() < max(2e-4, k * 3e-6), (err, k)
    v = q * gate
    den = v.sum(-1, keepdim=True)
    # Committed positions are irrelevant; avoid 0/0 in their placeholder distributions.
    v = torch.where((den > 0) & mask[:, :, None], v / den.clamp_min(torch.finfo(q.dtype).tiny), q)
    return v, eta


def _guided_logits(model, code, labels, drop, w):
    with torch.autocast("cuda", dtype=torch.float16):
        z = model.vit(torch.cat([code.clone(), code.clone()]), torch.cat([labels, labels]), torch.cat([~drop, drop]))
        zc, zu = z.chunk(2)
        return (1 + w) * zc - w * zu


def _select_native(p, mask, k, m, alpha, ratio):
    """Native confidence selection: auxiliary candidates, log-probability score, NumPy Gumbel noise, top-k."""
    B = p.shape[0]
    dev = p.device
    pred = torch.distributions.Categorical(probs=p).sample()
    conf = torch.gather(p, 2, pred[:, :, None]).squeeze(-1)
    noise = alpha * np.random.gumbel(size=(B, 256)) * (1 - ratio)
    scores = torch.log(conf) + torch.from_numpy(noise).to(dev)
    scores[~mask] = -math.inf
    vals, idx = torch.topk(scores, k, dim=-1)
    chosen = scores >= vals[:, -1, None]
    if k < m:   # a boundary tie would break the exact commit count
        assert bool((chosen.sum(1) == k).all()), "nonterminal score tie"
    return pred, mask & chosen, idx


@torch.no_grad()
def generate_tokens(model, labels, T=8, alpha=6.0, s=1.0, arm="C", value_s=None):
    """Token grids (B, 16, 16) for one batch. ``labels``: LongTensor of ImageNet classes on the device."""
    model.vit.eval()
    B = len(labels)
    dev = labels.device
    code = torch.full((B, 16, 16), 1024, device=dev, dtype=torch.long)
    mask = torch.ones((B, 256), device=dev, dtype=torch.bool)
    drop = torch.ones(B, device=dev, dtype=torch.bool)
    for t, k in enumerate(schedule(T)):
        ratio = t / (T - 1)
        tau = alpha * (1 - ratio)
        w = 3 * ratio
        logits = _guided_logits(model, code, labels, drop, w)
        p = torch.softmax(logits * (1 / s), -1)      # the native FP16 softmax
        m = int(mask[0].sum())
        assert bool((mask.sum(1) == m).all())
        if arm == "C":
            pred, active, idx = _select_native(p, mask, k, m, alpha, ratio)
            code.view(B, 256)[active] = pred[active]
            mask.scatter_(1, idx, False)
        elif arm == "P":
            assert value_s is not None
            pv = torch.softmax(logits * (1 / value_s), -1)
            mask_before = mask.clone()
            _, active, idx = _select_native(p, mask, k, m, alpha, ratio)
            val = torch.distributions.Categorical(probs=pv).sample()
            code.view(B, 256)[active] = val[active]
            mask.scatter_(1, idx, False)
            assert bool((~mask == (~mask_before | active)).all())
        elif arm in ("U", "V", "temp"):
            q = normalize(torch.distributions.Categorical(probs=p).probs)
            if arm == "U" or k == m:
                pred = torch.distributions.Categorical(probs=p).sample()
            else:
                if arm == "temp":
                    v = torch.softmax((1 + 1 / tau) * torch.log(q), -1)
                else:
                    v, _ = finite_gate(q, torch.log(p).float() / tau, k, mask)
                pred = torch.distributions.Categorical(probs=v).sample()
            order = torch.rand((B, 256), device=dev).masked_fill(~mask, -1)
            idx = torch.topk(order, k, dim=-1).indices
            code.view(B, 256).scatter_(1, idx, pred.gather(1, idx))
            mask.scatter_(1, idx, False)
        else:
            raise ValueError(arm)
    assert not mask.any()
    return code


@torch.no_grad()
def decode(model, codes, chunk=8):
    """FP32 VQGAN decode; returns images in [-1, 1]."""
    return torch.cat([model.ae.decode_code(c.clamp(0, 1023)) for c in codes.split(chunk)])


def generate(model, cell: dict, batch: int, seed: int, batch_size: int = 16, per_class: int = 50,
             device: str = "cuda"):
    """One batch of the paper's layout: image id i = batch * 16 + j has class i // per_class.

    ``seed`` is the batch's entry in the panel's ``batch_seeds``. Returns (images in [-1, 1], ids).
    ``cell`` keys: arm, T, alpha, s, optional value_s.
    """
    seed_batch(int(seed))
    ids = torch.arange(batch * batch_size, (batch + 1) * batch_size, device=device)
    labels = ids // per_class
    codes = generate_tokens(model, labels, T=cell["T"], alpha=cell.get("alpha", 0.0), s=cell["s"],
                            arm=cell["arm"], value_s=cell.get("value_s"))
    return decode(model, codes), ids.cpu().numpy()
