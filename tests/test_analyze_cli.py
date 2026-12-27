"""End-to-end check of scripts/analyze.py on synthetic features (CPU)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def test_analyze_cli(tmp_path):
    rng = np.random.default_rng(0)
    d, n, k = 16, 60, 2
    ref = rng.normal(size=(2000, d))
    (tmp_path / "ref").mkdir()
    np.savez(tmp_path / "ref" / "ref.npz", feats=ref.astype(np.float16))
    feats = tmp_path / "features"
    feats.mkdir()
    base = rng.normal(size=(n * k, d))
    shift = dict(C=0.1, V=0.15, P=0.6, U=0.7, Cb0=0.1, Ub0=0.3, Cb1=0.12, Ub1=0.28, Cb2=0.09, Ub2=0.33)
    for c, sh in shift.items():
        np.savez(feats / f"{c}.npz", inception=(base + sh).astype(np.float32), unit=np.repeat(np.arange(n), k),
                 clip_l14=rng.normal(size=n * k).astype(np.float32))
    exp = dict(model="amused", reference=str(tmp_path / "ref" / "ref.npz"), alignment=["clip_l14"],
               tables=[dict(name="t", C="C", V="V", P="P", U="U")], contrasts=["C-U"],
               block_contrasts=[dict(name="C-U", pairs=[["Cb0", "Ub0"], ["Cb1", "Ub1"], ["Cb2", "Ub2"]])],
               bootstrap=dict(nboot=50, seed=1, q_draws=200))
    (tmp_path / "exp.json").write_text(json.dumps(exp))
    out = tmp_path / "res.json"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "analyze.py"), "--experiment", str(tmp_path / "exp.json"),
                    "--features", str(feats), "--out", str(out), "--workers", "1", "--units", "0:40"],
                   check=True, capture_output=True)
    res = json.loads(out.read_text())
    assert res["n_units"] == 40 and res["images_per_unit"] == 2
    t = res["tables"]["t"]["fid"]
    assert t["total"]["point"] > 0
    assert abs(res["contrasts"]["C-U"]["fid"]["point"] - t["total"]["point"]) < 1e-12
    b = res["block_contrasts"]["C-U"]
    # The same unit restriction must be used for seed blocks and paired contrasts.
    np.testing.assert_allclose(b['fid_by_block'][0][0], res['fid']['C'])
    assert len(b["per_block"]) == 3 and b["df"] == 2 and b["point"] > 0
    assert b["upper95"] == b["interval90"][1]
    subprocess.run([sys.executable, str(ROOT / "scripts" / "analyze.py"), "--experiment", str(tmp_path / "exp.json"),
                    "--features", str(feats), "--out", str(out), "--workers", "1", "--units", "0:40",
                    "--contrast", "C-U", "--level", "0.90"], check=True, capture_output=True)
    only = json.loads(out.read_text())
    assert set(only["fid"]) == {"C", "U"} and only["tables"] == only["block_contrasts"] == {}
    assert only["contrasts"]["C-U"]["fid"]["hi"] == res["contrasts"]["C-U"]["fid"]["upper95"]
