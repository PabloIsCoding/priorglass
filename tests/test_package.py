from importlib.metadata import distribution
from pathlib import Path

import pymc as pm


def test_priorglass_public_api(tmp_path):
    import priorglass as pg

    assert distribution("priorglass").metadata["Name"] == "priorglass"
    with pm.Model(name="instrument") as model:
        pm.Normal("offset")
    preview = pg.preview_export(model)
    report = pg.export_html(model, tmp_path / "model.html")
    assert report.stat().st_size == preview["html_bytes"]
    html = report.read_text(encoding="utf-8")
    assert "<title>Prior Glass</title>" in html
    license_text = (Path(__file__).resolve().parents[1] / "LICENSE").read_text(encoding="utf-8")
    assert license_text in html
