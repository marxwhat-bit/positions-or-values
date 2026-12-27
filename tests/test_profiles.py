"""Offline regression checks for reporting protocols, panel integrity and scoring."""
import json
from pathlib import Path

import numpy as np
import pytest

from maskcommit.stats.paired import analyse, stratified_offset
from scripts.analyze import load_cells, read_experiment

ROOT = Path(__file__).resolve().parents[1]


def test_all_cells_have_a_reader():
    for path in (ROOT / "configs").glob("*.json"):
        exp = json.loads(path.read_text())
        used = set()
        for profile, plan in [("default", exp)] + list(exp.get("profiles", {}).items()):
            used.update(plan.get("point_cells", exp["cells"] if profile == "default" else []))
            for group in plan.get("groups", [plan]):
                used.update(t[r] for t in group.get("tables", []) for r in "CVPU")
                used.update(c for con in group.get("contrasts", []) for c in con.split("-"))
            used.update(c for b in plan.get("block_contrasts", []) for pair in b["pairs"] for c in pair)
        assert used == set(exp["cells"]), path


def test_misaligned_strata_and_out_of_range_units(tmp_path):
    for name, labels in [("A", [0, 0, 1, 1]), ("B", [1, 1, 0, 0])]:
        np.savez(tmp_path / f"{name}.npz", inception=np.ones((4, 3)), unit=np.arange(4), stratum=labels)
    with pytest.raises(ValueError, match="aligned"):
        load_cells(tmp_path, ["A", "B"], [])
    with pytest.raises(ValueError, match="range"):
        load_cells(tmp_path, ["A"], [], (0, 5))


def test_calibration_stream():
    strata = [np.arange(50*i, 50*(i+1)) for i in range(1000)]
    seed = 202610112510000 + 8 * 10000
    got = stratified_offset(3, seed, strata)
    want = (np.arange(1000)[:, None] * 50 +
            np.random.default_rng(seed + 3).integers(50, size=(1000, 50))).ravel()
    np.testing.assert_array_equal(got, want)


def test_real_sized_maskgit_avoids_full_gram():
    # Low feature dimension isolates the scaling in N, with exactly 50,000 units.
    rng = np.random.default_rng(5)
    ref = np.zeros(2), np.eye(2), np.eye(2)
    x = rng.normal(size=(50000, 2))
    args = ({"A": x, "B": x + 0.2}, {}, 1, list(np.arange(50000).reshape(1000, 50)),
            ref, {"contrasts": ["A-B"]})
    a = analyse(*args, nboot=4, stream="offset", workers=1)
    b = analyse(*args, nboot=4, stream="offset", workers=2)
    assert a["contrasts"] == b["contrasts"]


def test_two_stage_selection(tmp_path):
    """Only the first 200 prompts select an arm. The rest supply a percentile interval."""
    exp = json.loads((ROOT / "configs" / "mmada_calibrated.json").read_text())
    exp["alignment"] = []
    rng = np.random.default_rng(9)
    ref = np.zeros(2), np.eye(2), np.eye(2)
    x = rng.normal(size=(1400, 2))
    for key in exp["cells"]:
        y = x.copy()
        if key not in ("C_s1p2_r16", "U_s0p9"):
            y[:200] += 1.0
        if key == "C_s1p2_r16":
            y[200:] += 0.4
        np.savez(tmp_path / f"{key}.npz", inception=y, unit=np.arange(len(y)))
    dev = read_experiment(exp, tmp_path, ref, profile="selection")
    assert dev["n_units"] == 200
    assert set(dev["fid"]) == set(exp["cells"])
    assert dev["selected"] == {"C": "C_s1p2_r16", "U": "U_s0p9"}
    exp["profiles"]["expanded"]["bootstrap"]["nboot"] = 40
    res = read_experiment(exp, tmp_path, ref, units=(200, 1400), workers=1)
    assert res["n_units"] == 1200 and res["profile"] == "expanded"
    f = res["contrasts"]["C_s1p2_r16-U_s0p9"]["fid"]
    indices = np.random.default_rng(2026092361).integers(0, 1200, (40, 1200))
    gains = -0.8 * x[200:][indices].mean(axis=1).sum(axis=1) - 0.32
    np.testing.assert_allclose([f["lo"], f["hi"], f["upper95"]], np.quantile(gains, [.025, .975, .95]))


def _config(name):
    return json.loads((ROOT / "configs" / f"{name}.json").read_text())


def _small_features(exp, folder, keys):
    exp["alignment"] = []
    rng = np.random.default_rng(120)
    n = len(json.loads((ROOT / exp["panel"]).read_text())["rows"])
    x = rng.normal(size=(n, 2))
    for i, key in enumerate(keys):
        np.savez(folder / f"{key}.npz", inception=x + 0.1 * i, unit=np.arange(n))
    return np.zeros(2), np.eye(2), np.eye(2)


def test_lavida_calibration_does_not_require_factorial_or_other_baselines(tmp_path):
    exp = _config("lavida_calibrated")
    exp["bootstrap"]["nboot"] = 8
    ref = _small_features(exp, tmp_path, ["C", "U_s0p95"])
    single = read_experiment(exp, tmp_path, ref, contrasts=["C-U_s0p95"], workers=1)
    assert set(single["fid"]) == {"C", "U_s0p95"} and single["tables"] == {}
    assert single["resampling"][0]["stream"] == "indexed"
    with pytest.raises(ValueError, match="unknown contrast"):
        read_experiment(exp, tmp_path, ref, contrasts=["C-P_cal"])
    _small_features(exp, tmp_path, ["U_s0p8"])
    exp["profiles"]["calibration"]["groups"][0]["bootstrap"]["nboot"] = 8
    both = read_experiment(exp, tmp_path, ref, profile="calibration", workers=1)
    assert set(both["contrasts"]) == {"C-U_s0p8", "C-U_s0p95"}
    assert both["contrasts"]["C-U_s0p95"] == single["contrasts"]["C-U_s0p95"]
    assert [b["stream"] for b in both["resampling"]] == ["sequential", "indexed"]


def test_table4_and_original_reduced_config(tmp_path):
    exp = _config("mmada_strength")
    exp["bootstrap"]["nboot"] = 20
    refs = _small_features(exp, tmp_path, ["C_s1p7_r4", "C_s1p7_r16", "C_s1p7_r256"])
    got = read_experiment(exp, tmp_path, refs, profile="table4", workers=1)
    assert got["level"] == .975 and len(got["contrasts"]) == 3
    exp["contrasts"] = exp["profiles"]["table4"]["contrasts"]
    old = read_experiment(exp, tmp_path, refs, workers=1, level=.975)
    assert old["contrasts"] == got["contrasts"] and "best_ranking" not in old["selected"]


def test_maskgit_calibration_stays_separate_from_factorials():
    for steps in (4, 8, 16, 32):
        exp = _config(f"maskgit_T{steps}")
        assert exp["bootstrap"]["nboot"] == 1000
        calibration = exp["profiles"]["calibration"]
        assert calibration["contrasts"] == ["C-U_cal"]
        boot = calibration["bootstrap"]
        assert boot["stream"] == "offset" and boot["nboot"] == 10000
        assert boot["seed"] == 202610112510000 + 10000 * steps


def test_confidence_levels_and_bootstrap_streams():
    exp = _config("mmada_calibrated")
    assert exp["bootstrap"]["level"] == .975
    assert exp["profiles"]["expanded"]["bootstrap"]["level"] == .95
    assert _config("mmada_calibrated_new")["bootstrap"]["level"] == .95
    assert _config("mmada_temperature")["bootstrap"]["level"] == .9875
    assert _config("mmada_strength")["bootstrap"]["level"] == .975
    for group in _config("lavida_temperature")["groups"]:
        assert group["bootstrap"]["level"] == .99
    meissonic = _config("meissonic_temperature_factorial")["groups"][1]["bootstrap"]
    assert meissonic["level"] == 1 - .05 / 3 and meissonic["alignment_level"] == .95
    for group in _config("amused_guidance")["groups"]:
        for con in group["contrasts"]:
            assert group["bootstrap"]["level"] == (.95 if con.startswith("g4_") else .975)


def test_amused_calibration_only_uses_seed_blocks(tmp_path):
    exp = _config("amused_calibrated_factorial")
    ref = np.zeros(2), np.eye(2), np.eye(2)
    x = np.random.default_rng(5).normal(size=(4000, 2))
    for i, (c, u) in enumerate(exp["block_contrasts"][0]["pairs"]):
        for arm, shift in [(c, .1), (u, .1 + i / 50)]:
            np.savez(tmp_path / f"{arm}.npz", unit=np.repeat(np.arange(2000), 2), inception=x + shift)
    got = read_experiment(exp, tmp_path, ref, profile="calibration")
    block = got["block_contrasts"]["C-U"]
    assert got["n_units"] == 2000 and got["images_per_unit"] == 2
    assert block["df"] == 7 and block["upper95"] == block["interval90"][1]
    assert got["tables"] == {} and got["resampling"] == []
