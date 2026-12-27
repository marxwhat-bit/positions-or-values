"""Offline CPU checks for shard boundaries, writes and MaskGIT."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from scripts.generate import checked_range, run_maskgit, save_npz


def test_shards_preserve_seeds():
    rows = [{"batch_start": i // 20 * 20} for i in range(100)]
    assert checked_range("20:40", len(rows), rows) == (20, 40)
    for shard in ("-1:20", "0:21", "2:20", "20:20", "0:120", "1:2:3"):
        with pytest.raises(ValueError):
            checked_range(shard, len(rows), rows)


def test_partial_write_cannot_mark_complete(tmp_path):
    dst = tmp_path / "shard.npz"
    with patch("numpy.savez", side_effect=OSError("write failed")), pytest.raises(OSError):
        save_npz(dst, data=np.arange(10))
    assert not dst.exists()
    save_npz(dst, data=np.arange(10))
    with np.load(dst) as z:
        np.testing.assert_array_equal(z["data"], np.arange(10))


def test_one_maskgit_batch_and_restart(tmp_path):
    panel = tmp_path / "panel.json"
    panel.write_text(json.dumps(dict(layout=dict(images=32, batch_size=16, batches=2, classes=16,
                                                images_per_class=2), batch_seeds=[15, 23])))
    calls = []

    def generate(model, cell, batch, seed, batch_size, **kwargs):
        assert seed == 15
        calls.append(batch)
        ids = np.arange(batch * batch_size, (batch + 1) * batch_size)
        return torch.zeros(batch_size, 3, 4, 4), ids

    mod = SimpleNamespace(load=lambda _: object(), generate=generate)
    with patch("maskcommit.eval.inception.InceptionFeat") as feature:
        feature.return_value.from_tensor.return_value = np.zeros((16, 2048), dtype=np.float32)
        for _ in range(2):
            run_maskgit(mod, {"panel": str(panel)}, {}, tmp_path, "cpu", 2, "0:1")
        assert calls == [0]
        assert feature.call_count == 1
    assert len(list(tmp_path.glob("*.png"))) == 2
    assert len(list(tmp_path.glob("*.npz"))) == 1
    with np.load(tmp_path / "batch00000.npz") as z:
        np.testing.assert_array_equal(z["labels"], np.arange(16) // 2)


def test_amused_generators_have_feature_dependencies():
    root = Path(__file__).resolve().parents[1]
    for name in ("amused", "amused_sweep"):
        req = (root / "env" / "requirements" / f"{name}.txt").read_text()
        assert "torch-fidelity==" in req and "clean-fid==" in req
    for path in (root / "configs").glob("amused*.json"):
        exp = json.loads(path.read_text())
        rows = json.loads((root / exp["panel"]).read_text())["rows"]
        for i in range(0, len(rows), 20):
            checked_range(f"{i}:{min(i+20,len(rows))}", len(rows), rows)


def test_maskgit_rejects_rows_before_model_load(tmp_path, monkeypatch, capsys):
    from scripts import generate

    experiment = tmp_path / "maskgit.json"
    experiment.write_text(json.dumps({"model": "maskgit", "cells": {"C": {}}}))
    monkeypatch.setattr("sys.argv", ["generate.py", "--experiment", str(experiment),
                                     "--cell", "C", "--rows", "0:1"])
    with patch.object(generate, "run_maskgit") as run, pytest.raises(SystemExit) as exc:
        generate.main()
    assert exc.value.code == 2 and "--batches" in capsys.readouterr().err
    run.assert_not_called()


def test_invalid_maskgit_batch_rejected(tmp_path):
    from scripts.generate import load_maskgit_batch

    p = tmp_path / "batch00000.npz"
    layout = {"batch_size": 4, "images_per_class": 2}
    data = {"ids": np.arange(4), "labels": np.arange(4) // 2, "features": np.zeros((4, 2048))}
    for key, bad_values in (("labels", [0, 1, 0, 1]), ("ids", [0, 1, 1, 3]),
                            ("features", np.full((4, 2048), np.nan))):
        save_npz(p, **{**data, key: bad_values})
        with pytest.raises(ValueError, match="batch 0"):
            load_maskgit_batch(p, layout, 0)


def test_amused_rejects_mispaired_features(tmp_path):
    from scripts.score import inline_features

    rows = [{"batch_start": i // 2 * 2} for i in range(4)]

    def shard(start, stop, ids):
        save_npz(tmp_path / f"C.{start}-{stop}.npz", unit=np.array(ids),
                 inception=np.zeros((len(ids), 2048), dtype=np.float16))

    with pytest.raises(ValueError, match="inline"):
        inline_features(tmp_path, "C", 4, 1, rows)
    shard(0, 2, [0, 1])
    shard(1, 3, [1, 2])  # Right length overall, but row 1 is repeated and row 3 is missing.
    with pytest.raises(ValueError, match="overlap"):
        inline_features(tmp_path, "C", 4, 1, rows)
    (tmp_path / "C.1-3.npz").unlink()
    shard(2, 4, [3, 2])
    with pytest.raises(ValueError, match="unit IDs"):
        inline_features(tmp_path, "C", 4, 1, rows)
    shard(2, 4, [2, 3])
    assert inline_features(tmp_path, "C", 4, 1, rows).shape == (4, 2048)
    with pytest.raises(ValueError, match="splits"):
        inline_features(tmp_path, "C", 4, 1, [{"batch_start": 0}] * 4)


def test_amused_fp16_clip_order_and_no_png_fallback(tmp_path, monkeypatch):
    from scripts import score
    from scripts.generate import save_png

    rows = [dict(prompt=f"prompt {i}", batch_start=i // 2 * 2) for i in range(4)]
    panel = tmp_path / "panel.json"
    panel.write_text(json.dumps({"rows": rows}))
    config = tmp_path / "amused.json"
    config.write_text(json.dumps(dict(model="amused", panel=str(panel), cells={"C": {}},
                                      images_per_row=2, score_batch=2, alignment=["clip_b32"])))
    images = tmp_path / "C"
    for i in range(8):
        save_png(np.full((4, 4, 3), i, dtype=np.uint8), images / f"{i//2:06d}_{i%2}.png")
    out = tmp_path / "scored.npz"
    monkeypatch.setattr("sys.argv", ["score.py", "--experiment", str(config), "--cell", "C",
                                     "--device", "cpu", "--images", str(images), "--out", str(out)])
    with patch.object(score, "InceptionFeat") as extractor, pytest.raises(ValueError, match="inline"):
        score.main()
    extractor.assert_not_called()
    features = np.repeat(np.arange(8)[:, None], 2048, axis=1).astype(np.float16)
    save_npz(tmp_path / "features/C.0-4.npz", inception=features, unit=np.arange(8) // 2)
    order = []

    def clip(batch, prompts):
        ids = [im.getpixel((0, 0))[0] for im in batch]
        assert prompts == [f"prompt {i//2}" for i in ids]
        order.append(ids)
        return np.array(ids, dtype=np.float32)

    with patch.object(score, "ClipScorer", return_value=clip) as scorer:
        score.main()
    scorer.assert_called_once_with("clip_b32", "cpu", half=True)
    assert order == [[0, 2], [4, 6], [1, 3], [5, 7]]
    with np.load(out) as data:
        np.testing.assert_array_equal(data["unit"], np.arange(8) // 2)
        np.testing.assert_array_equal(data["inception"], features)
        np.testing.assert_array_equal(data["clip_b32"], np.arange(8))
