"""LaViDa-O text-to-image (1024 px, 4,096 tokens) with the four commit-step arms of the paper.

Upstream code: LaViDa-O (https://github.com/adobe-research/LaVida-O, commit
e3a80df47a4c2b433a4d26ac4918b95ab083f392), cloned to ``third_party/LaViDa`` by ``env/third_party.sh``.
The upstream checkout is subject to the Adobe Research License in LICENSES/. ``patches/lavida_o_sampler.patch``
changes one upstream file, ``llava/eval/predict_t2i_edit.py`` (sha256 5b023492... before, 6245bd10... after):
it adds the sampler policies ``value_only`` and ``position_only``, and at zero ranking noise it drops the
Gumbel term of the released score (0 * inf gives NaN scores; the noise is still drawn). Apply it inside the
clone with ``patch -p1`` or ``git apply --unidiff-zero``. This module only imports the patched sampler.

Weights: ``weights/lavida_o`` is the Hugging Face snapshot ``jacklishufan/LaViDa-O-v1.0`` at revision
8e80560856f2ad6ea6ee711e885cdd0249290977 (model license: see its model card), loaded in bfloat16 by the
upstream ``build_model``. The upstream loader requests the SigLIP tower, LLaDA tokenizer and
LaViDa-O decoder by repository name. The download script pins those offline lookups in
``weights/lavida_aux``, linking the decoder to the main checkpoint.

Arms (``cell['arm']``). All arms use guidance ``w`` (logits ``(1 + w) * cond - w * uncond``), ``T`` steps
with the released shift-5 commit schedule, and proposal temperature ``s``.
  C  released confidence ranking: candidate values are drawn from the proposal at temperature ``s``;
     positions are ranked by ``log p1(candidate) + a * m_t * Gumbel``, where p1 is the temperature-one
     probability and m_t the released cosine multiplier (1 down to 0.5). The candidates are committed.
     ``a = 0`` ranks greedily.
  U  uniformly random positions (the released 'stratified' branch with a uniformly random order); values
     from the proposal at temperature ``s``.
  V  the same random positions and random numbers as U. At ``(s, a)`` the finite gate approximates the
     distribution of a token value given that its position is selected. At each step a shared threshold
     sets the expected commit count to the schedule's k. The final step commits the proposal.
  P  positions selected exactly as in C (auxiliary candidates at ``s``, the same scores, noise and random
     numbers); the auxiliary candidates are discarded and fresh values from the proposal at ``value_s`` are
     committed at the selected positions. ``cell['value_stream']`` picks the paper's two value streams:
       "selected"  (shared-temperature runs, ``value_s == s``) one generator per image, seeded with the row's
                   ``value_seed``, draws one value for each selected position;
       "canvas"    (calibrated runs, ``value_s = 0.95``) a new generator at every step, seeded with the row's
                   ``value_step_seeds[step]``, draws values for all 4,096 positions; the selected ones are committed.
     By default the stream is "selected" when ``value_s`` equals ``s`` and "canvas" otherwise.

Cell keys: ``arm``, ``w``, ``T``, ``s``; ``a`` for C, V and P; ``value_s`` and ``value_stream`` for P.

Seeding. Each row carries the integer seed of its image in the paper's runs. Python, NumPy and torch (CPU and
CUDA) are seeded with it before the call, and U and V take their order from
``numpy.random.default_rng(seed).permutation(4096)``. All arms of a prompt share the seed, so U and V use the same
positions and C and P the same ranking draws.

Panel fields (each row): ``prompt`` (caption text) and ``seed`` (int); for P also ``value_seed`` ("selected"
stream) or ``value_step_seeds`` (one int per step, "canvas" stream). A prompt with two replicates is two rows.

Numerics. bfloat16 model, batch size 1, deterministic cuDNN, the environment variables in ``ENVIRONMENT``.
The paper's images were made with torch 2.6.0+cu124 on RTX 6000 Ada GPUs, where they are bit-identical across
cards. Another GPU architecture or library version can change them. ``generate`` returns uint8 HxWx3 arrays.
"""
from __future__ import annotations

import hashlib
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "third_party" / "LaViDa"
SAMPLER_FILE = UPSTREAM / "llava" / "eval" / "predict_t2i_edit.py"
UPSTREAM_SAMPLER_SHA256 = "5b02349248fe00f076ebf4e095f0fe5fb7b36f9106a04a6628f2d71e3be28665"   # before the patch
PATCHED_SAMPLER_SHA256 = "6245bd103ab3940db874b502448077c75e9ba52ce1c8065d5a53d004d9c033f4"    # after the patch
HF_REPO = "jacklishufan/LaViDa-O-v1.0"
HF_REVISION = "8e80560856f2ad6ea6ee711e885cdd0249290977"
AUX_SNAPSHOTS = {
    "google/siglip-so400m-patch14-384": ("9fdffc58afc957d1a03a25b10dba0329ab15c2a3", "config.json"),
    "GSAI-ML/LLaDA-8B-Instruct": ("08b83a6feb34df1a6011b80c3c00c7563e963b07", "tokenizer_config.json"),
    HF_REPO: (HF_REVISION, "vqvae/config.json"),
}
N_TOKENS = 4096
MICRO_COND = "ORIGINAL WIDTH : 1024; ORIGINAL HEIGHT : 1024; TOP : 0; LEFT : 0; SCORE : 7.110;"
TEMPLATE = "Generate an image with the caption:\n <prompt>"

# Values of the paper's runs. The upstream code reads the two flags in the middle (spelled as upstream spells
# them); the cuBLAS setting must be in place before CUDA starts, so it is set when this module is imported.
ENVIRONMENT = {
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    "DEBUG_FIX_PADDING": "1",
    "NOT_ALWASY_DO_2DPOOL": "1",
    "TOKENIZERS_PARALLELISM": "false",
}
for _name, _value in ENVIRONMENT.items():
    os.environ.setdefault(_name, _value)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def uniform_order(seed: int, length: int = N_TOKENS) -> list[int]:
    """Uniformly random commit order of U and V."""
    return np.random.default_rng(seed).permutation(length).tolist()


def generation_kwargs(cell: dict, seed: int) -> dict:
    """Keyword arguments of the sampler's ``text_to_image`` for one image of ``cell``."""
    arm = cell["arm"]
    kw = {
        "sample_policy": "multinomial",
        "guidance_scale": 4.0,
        "n_steps": int(cell["T"]),
        "batch_size": 1,
        "image_resolution": 1024,
        "n_tokens": N_TOKENS,
        "shift": 5.0,
        "schedule": "shift",
        "dynamic_temperature": True,
        "min_temperature": 0.5,
        "schedule_temp": "cosine2",
        "temperature": 0.8,
        "micro_cond": MICRO_COND,
        "template": TEMPLATE,
        "n_refinement": 0,
        "enable_stratified": False,
    }
    if arm in ("U", "V"):
        # alg_temp is not read by the 'stratified' branch; U keeps the released default
        kw.update(confidence_policy="stratified", alg_temp=5.0, unmask_order=uniform_order(seed))
    elif arm in ("C", "P"):
        kw.update(confidence_policy="mmada", alg_temp=5.0)
    else:
        raise ValueError(f"unknown arm {arm!r}")
    kw["guidance_scale"] = float(cell["w"])
    kw["temperature"] = float(cell["s"])
    if arm != "U":
        kw["alg_temp"] = float(cell["a"])
    if arm == "V":
        kw["confidence_policy"] = "value_only"
    elif arm == "P":
        kw["confidence_policy"] = "position_only"
    return kw


def _default_rng_state(device):
    return torch.cuda.get_rng_state(device) if device.type == "cuda" else torch.get_rng_state()


def _canvas_values(logits, step_seed, value_s):
    """Fresh values for every position from the proposal at ``value_s``, on a private generator for this step."""
    assert logits.ndim == 3 and logits.shape[0] == 1
    generator = torch.Generator(device=logits.device)
    generator.manual_seed(int(step_seed))
    # The same full-vocabulary Categorical normalisation and dtype as the sampler's own value draw. All rows are
    # drawn in a fixed order, also those that are not selected.
    law = torch.distributions.Categorical(logits=logits[0] / value_s)
    return torch.multinomial(law.probs, 1, True, generator=generator)[:, 0]


def canvas_value_step(value_s: float, step_seeds: tuple[int, ...]):
    """Replacement of the patched sampler's ``_decomp_position_only`` for the "canvas" P stream."""
    value_s = float(value_s)

    def value_step(logits, x0, selected, s, generator, step, tau, alpha, m):
        assert selected.ndim == 1 and selected.unique().numel() == selected.numel()
        before = _default_rng_state(logits.device)
        values = _canvas_values(logits, step_seeds[step], value_s)
        out = x0.clone()
        out[0, selected] = values[selected]
        assert torch.equal(before, _default_rng_state(logits.device)), "the value step changed the default stream"
        return out
    return value_step


def _p_value_stream(cell: dict, row: dict):
    """Return the initial generator seed and an optional row-specific value sampler."""
    s = float(cell["s"])
    value_s = s if cell.get("value_s") is None else float(cell["value_s"])
    stream = cell.get("value_stream") or ("selected" if value_s == s else "canvas")
    if stream == "selected":
        if value_s != s:
            raise ValueError("the 'selected' value stream draws at the selection temperature: value_s must equal s")
        return int(row["value_seed"]), None
    if stream == "canvas":
        seeds = tuple(int(seed) for seed in row["value_step_seeds"])
        if not seeds or len(seeds) != int(cell["T"]):
            raise ValueError("canvas requires one value seed per step")
        # The patched sampler initializes a generator before dispatching either P stream.
        # Canvas ignores this generator and draws only from its private step generators.
        return seeds[0], canvas_value_step(value_s, seeds)
    raise ValueError(f"unknown value_stream {stream!r}")


def _use_aux_cache(cache: Path) -> None:
    """Check all three repositories that upstream opens without a revision."""
    for repo, (rev, filename) in AUX_SNAPSHOTS.items():
        folder = cache / ("models--" + repo.replace("/", "--"))
        ref = folder / "refs" / "main"
        config = folder / "snapshots" / rev / filename
        if not ref.is_file() or ref.read_text() != rev or not config.is_file() or not config.stat().st_size:
            raise RuntimeError(
                f"Missing or incorrect snapshot of {repo} at {rev}. Run bash weights/download_weights.sh lavida_o"
            )

    # Hub and Transformers read their cache locations and offline flags at import time.
    hub = sys.modules.get("huggingface_hub.constants")
    hf = sys.modules.get("transformers.utils.hub")
    if ((hub and (Path(hub.HF_HUB_CACHE) != cache or not hub.HF_HUB_OFFLINE)) or
            (hf and (Path(hf.TRANSFORMERS_CACHE) != cache or not hf.is_offline_mode()))):
        raise RuntimeError("Load LaViDa-O in a fresh process before importing Transformers or huggingface_hub")
    os.environ.update(HF_HUB_CACHE=str(cache), TRANSFORMERS_CACHE=str(cache),
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")


def load(device: str = "cuda", weights: str | Path = ROOT / "weights" / "lavida_o"):
    for name, value in ENVIRONMENT.items():
        if os.environ.get(name) != value:
            raise RuntimeError(f"environment variable {name} must be {value!r}, as in the paper's runs")
    if not SAMPLER_FILE.is_file():
        raise RuntimeError(f"{SAMPLER_FILE} not found; clone and patch the upstream code with env/third_party.sh")
    digest = hashlib.sha256(SAMPLER_FILE.read_bytes()).hexdigest()
    if digest == UPSTREAM_SAMPLER_SHA256:
        raise RuntimeError(f"{SAMPLER_FILE} is unpatched; apply patches/lavida_o_sampler.patch (env/third_party.sh)")
    if digest != PATCHED_SAMPLER_SHA256:
        raise RuntimeError(f"{SAMPLER_FILE} is not the paper's sampler (sha256 {digest})")
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))
    _use_aux_cache(ROOT / "weights" / "lavida_aux")
    import llava.eval.predict_t2i_edit as sampler

    if (Path(sampler.__file__).resolve() != SAMPLER_FILE.resolve() or
            tuple(getattr(sampler, "DECOMP_POLICIES", ())) != ("value_only", "position_only")):
        raise RuntimeError("the imported sampler is not the patched file")
    tokenizer, net, image_processor = sampler.build_model(pretrained=str(weights), device=device)
    del image_processor
    if "unitok" in str(net.get_model().config.mm_vqvae):
        raise RuntimeError("expected the single-codebook LaViDa-O v1.0 checkpoint")
    return SimpleNamespace(net=net, tokenizer=tokenizer, sampler=sampler)


def generate(model, cell: dict, rows: list[dict], device: str = "cuda") -> list[np.ndarray]:
    """One image per row, in row order, as uint8 HxWx3 arrays. ``device`` is fixed by ``load``."""
    sampler = model.sampler
    images = []
    for row in rows:
        seed = int(row["seed"])
        kw = generation_kwargs(cell, seed)
        seed_everything(seed)
        native = sampler._decomp_position_only
        previous_seed = sampler.DECOMP_VALUE_SEED
        try:
            if cell["arm"] == "P":
                sampler.DECOMP_VALUE_SEED, value_step = _p_value_stream(cell, row)
                if value_step is not None:
                    sampler._decomp_position_only = value_step
            image = sampler.text_to_image(model.net, row["prompt"], tokenizer=model.tokenizer, **kw)
        finally:
            sampler._decomp_position_only = native
            sampler.DECOMP_VALUE_SEED = previous_seed
        images.append(np.array(image.convert("RGB"), dtype=np.uint8))
    return images
