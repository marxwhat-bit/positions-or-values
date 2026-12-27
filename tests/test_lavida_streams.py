"""CPU regressions for LaViDa-O value streams and offline revisions."""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from maskcommit.models import lavida_o


def p_rows(name):
    cfg = json.loads((lavida_o.ROOT / "configs" / f"lavida_{name}.json").read_text())
    cell = next(c for c in cfg["cells"].values() if c["arm"] == "P")
    rows = json.loads((lavida_o.ROOT / cfg["panel"]).read_text())["rows"]
    return cell, rows


def test_p_streams_in_both_orders():
    native = object()
    sampler = SimpleNamespace(DECOMP_VALUE_SEED=None, _decomp_position_only=native)
    model = SimpleNamespace(sampler=sampler, net=None, tokenizer=None)
    logits = torch.arange(40).reshape(1, 8, 5).float() * 0.1
    pos = torch.tensor([1, 3, 5])
    base = torch.full((1, 8), -1, dtype=torch.long)
    for panel in ("calibrated", "factorial", "calibrated"):
        cell, rows = p_rows(panel)
        canvas = cell["value_stream"] == "canvas"
        if canvas:
            assert all(len(row["value_step_seeds"]) == cell["T"] for row in rows)
        else:
            assert all(isinstance(row["value_seed"], int) for row in rows)
        prompts = iter(rows[:2])

        def sample(net, prompt, **kw):
            row = next(prompts)
            assert row["prompt"] == prompt
            assert kw["confidence_policy"] == "position_only"
            # Both branches initialize a private generator on the very first step.
            g = torch.Generator().manual_seed(sampler.DECOMP_VALUE_SEED)
            if canvas:
                assert g.initial_seed() == row["value_step_seeds"][0]
                for i in (0, cell["T"] - 1):
                    state = torch.get_rng_state()
                    actual = sampler._decomp_position_only(logits, base, pos, cell["s"], g, i, 0, 0, 8)
                    assert torch.equal(state, torch.get_rng_state())
                    expected = base.clone()
                    seed = row["value_step_seeds"][i]
                    expected[0, pos] = lavida_o._canvas_values(logits, seed, cell["value_s"])[pos]
                    assert torch.equal(actual, expected)
            else:
                assert g.initial_seed() == row["value_seed"]
                assert sampler._decomp_position_only is native
            return Image.new("RGB", (1, 1))

        sampler.text_to_image = sample
        assert len(lavida_o.generate(model, cell, rows[:2], device="cpu")) == 2
        assert sampler.DECOMP_VALUE_SEED is None
        assert sampler._decomp_position_only is native


def test_canvas_restores_hook_and_seed_on_failure():
    native = object()
    cell, rows = p_rows("calibrated")

    def fail(*args, **kwargs):
        assert sampler._decomp_position_only is not native
        raise RuntimeError("inference failed")

    sampler = SimpleNamespace(DECOMP_VALUE_SEED=17, _decomp_position_only=native, text_to_image=fail)
    model = SimpleNamespace(sampler=sampler, net=None, tokenizer=None)
    with pytest.raises(RuntimeError, match="inference failed"):
        lavida_o.generate(model, cell, rows[:1], device="cpu")
    with pytest.raises(ValueError, match="one value seed per step"):
        lavida_o.generate(model, cell, [dict(rows[0], value_step_seeds=[])], device="cpu")
    assert sampler.DECOMP_VALUE_SEED == 17
    assert sampler._decomp_position_only is native


def test_aux_cache_requires_all_pinned_revisions(tmp_path, monkeypatch):
    for repo, (rev, filename) in lavida_o.AUX_SNAPSHOTS.items():
        folder = tmp_path / ("models--" + repo.replace("/", "--"))
        ref = folder / "refs" / "main"
        config = folder / "snapshots" / rev / filename
        ref.parent.mkdir(parents=True)
        config.parent.mkdir(parents=True)
        config.write_text("{}")
        ref.write_text(rev)
    # Simulate a process that has already read the shared cache setting.
    hub = SimpleNamespace(HF_HUB_CACHE=str(tmp_path.parent), HF_HUB_OFFLINE=True)
    monkeypatch.setitem(sys.modules, "huggingface_hub.constants", hub)
    with pytest.raises(RuntimeError, match="fresh process"):
        lavida_o._use_aux_cache(tmp_path)
    monkeypatch.delitem(sys.modules, "huggingface_hub.constants")
    monkeypatch.delitem(sys.modules, "transformers.utils.hub", raising=False)
    for name in ("HF_HUB_CACHE", "TRANSFORMERS_CACHE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.setenv(name, "")
    lavida_o._use_aux_cache(tmp_path)
    assert Path(os.environ["HF_HUB_CACHE"]) == tmp_path
    assert Path(os.environ["TRANSFORMERS_CACHE"]) == tmp_path
    assert os.environ["HF_HUB_OFFLINE"] == os.environ["TRANSFORMERS_OFFLINE"] == "1"
    ref.write_text("another-revision")
    with pytest.raises(RuntimeError, match="incorrect snapshot"):
        lavida_o._use_aux_cache(tmp_path)
