"""Offline integrity checks for the published panels and study inventory."""
import hashlib
import json
from pathlib import Path

from scripts.generate import attach_batch_seeds

ROOT = Path(__file__).resolve().parents[1]


def test_panel_manifest():
    folder = ROOT / "data" / "panels"
    panels = json.loads((folder / "MANIFEST.json").read_text())["panels"]
    assert len(panels) == len({p["file"] for p in panels}) == 17
    configs = {p.stem: json.loads(p.read_text()) for p in (ROOT / "configs").glob("*.json")}
    for p in panels:
        assert sorted(p["used_by"]) == sorted(
            k for k, v in configs.items() if v["panel"] == "data/panels/" + p["file"])

        raw = (folder / p["file"]).read_bytes()
        assert len(raw) == p["bytes"]
        assert hashlib.sha256(raw).hexdigest() == p["sha256"]
        data = json.loads(raw)
        if p["model"] == "maskgit":
            assert data["layout"]["batches"] == len(data["batch_seeds"]) == p["n_batches"]
            assert p["n_batches"] * p["batch_size"] == p["n_images"] == data["layout"]["images"]
        if "rows" in data:
            assert len(data["rows"]) == p["n_rows"]


def test_experiment_inventory():
    configs = list((ROOT / "configs").glob("*.json"))
    n_cells = n_images = 0
    for path in configs:
        exp = json.loads(path.read_text())
        cells = len(exp["cells"])
        n_cells += cells
        if exp["model"] == "maskgit":
            size = json.loads((ROOT / exp["panel"]).read_text())["layout"]["images"]
        else:
            rows = json.loads((ROOT / exp["panel"]).read_text())["rows"]
            size = len(rows) * exp["images_per_row"]
        n_images += cells * size
    assert (len(configs), n_cells, n_images) == (20, 204, 1_554_562)


def read(path):
    return json.loads((ROOT / path).read_text())


def test_all_seed_fields():
    for p in (ROOT / "configs").glob("*.json"):
        cfg = read(p)
        data = read(cfg["panel"])
        model = cfg["model"]
        if model == "maskgit":
            assert len(data["batch_seeds"]) == data["layout"]["batches"] == 3125
            assert all(0 <= v < 2**32 for v in data["batch_seeds"])
            continue
        rows = data["rows"]
        for cell in cfg["cells"].values():
            if model == "amused":
                batches = attach_batch_seeds(rows[::20], data, cell)
                assert len(batches) == len(data["batch_seeds"])
                for r in batches:
                    for future in cell["futures"]:
                        assert isinstance(r["seeds"][future], int)
                        if cell["arm"] == "P":
                            assert isinstance(r["value_seeds"][future], int)
                continue
            if cell["arm"] != "P":
                continue
            for r in rows:
                if model == "lavida_o" and cell["value_stream"] == "canvas":
                    assert len(r["value_step_seeds"]) == cell["T"]
                    assert all(isinstance(seed, int) for seed in r["value_step_seeds"])
                else:
                    field = cell.get("value_seed_field", "value_seed")
                    assert isinstance(r[field], int)
