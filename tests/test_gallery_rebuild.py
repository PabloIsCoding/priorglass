"""Rebuilds must preserve access to existing reports and their provenance."""

import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from shutil import copytree, ignore_patterns
from threading import Barrier, BrokenBarrierError

import pytest

from examples.gallery import build, models


def write_legacy_index(index, keys):
    cards = "\n".join(
        f'<article><h2><a href="{key}.html">{build.ENTRIES[key].title}</a></h2></article>'
        for key in keys
    )
    index.write_text(f"""<!doctype html>
<html lang="en">
<head><title>PyMC Model Gallery</title></head>
<body>
<main>
  <h1>PyMC Model Gallery</h1>
  <p>Open a model report and select the variables listed below to explore its graph and plots.</p>
  <p>The short posterior fits are for checking the exported plots.</p>
  {cards}
</main>
</body>
</html>
""")


def test_rebuild_keeps_previously_linked_legacy_reports(tmp_path):
    keys = ["censored-normal", "zero-inflated-poisson"]
    for key in keys:
        build.build_tutorial(key, tmp_path / f"{key}.html")
        # The previous builder stored these records alongside its standalone reports.
        record = {"draws": "Model only", "report": True, "checks": [["verified", "Open the node."]]}
        (tmp_path / f"{key}.json").write_text(json.dumps(record))
    index = tmp_path / "index.html"
    write_legacy_index(index, keys)
    personal = tmp_path / "field-notes.html"
    personal.write_text("Personal notes")
    untracked = tmp_path / "coal-disasters.html"
    untracked.write_text("Personal coal model")
    legacy_report = (tmp_path / "zero-inflated-poisson.html").read_bytes()
    build.build_gallery(tmp_path, "censored-normal")
    links = re.findall(r'href="([^"]+\.html)"', index.read_text())
    for key in keys:
        assert any(
            Path(href).name == f"{key}.html" and (tmp_path / href).is_file() for href in links
        )
    assert personal.read_text() == "Personal notes"
    assert untracked.read_text() == "Personal coal model"
    assert (tmp_path / "tutorials/zero-inflated-poisson.html").read_bytes() == legacy_report
    for key in keys:
        assert not (tmp_path / f"{key}.html").exists()
        assert not (tmp_path / f"{key}.json").exists()


def test_partial_rebuild_keeps_untouched_report_sampling_details(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "SEED", 431902)
    index = build.build_gallery(tmp_path, "stochastic-volatility")
    assert "431902" in index.read_text()
    monkeypatch.setattr(build, "SEED", 431903)
    build.build_gallery(tmp_path, "censored-normal")
    # Only volatility has sampled draws. Its report still contains the original run.
    assert "431902" in index.read_text()
    assert "431903" not in index.read_text()


def test_documented_feature_command_updates_an_existing_index(tmp_path):
    examples = copytree(
        Path(__file__).resolve().parents[1] / "examples",
        tmp_path / "examples",
        ignore=ignore_patterns("__pycache__"),
    )
    gallery = tmp_path / "reports" / "gallery"
    index = build.build_gallery(gallery, "censored-normal")
    subprocess.run([sys.executable, str(examples / "time_series.py")], cwd=tmp_path, check=True)
    assert (gallery / "features/fractional_years.html").is_file()
    assert 'href="features/fractional_years.html"' in index.read_text()
    assert 'href="tutorials/censored-normal.html"' in index.read_text()


def test_overlapping_single_entry_builds_keep_both_links(tmp_path, monkeypatch):
    keys = ["zero-inflated-poisson", "censored-normal"]
    monkeypatch.setattr(build, "build_tutorial", lambda key, path: path.write_text(key))
    both_ready = Barrier(2)
    replace = Path.replace

    def publish(path, destination):
        if destination.parent == tmp_path / "tutorials":
            # Exercise two ready-to-publish writers. A serialized writer proceeds on timeout.
            try:
                both_ready.wait(timeout=2)
            except BrokenBarrierError:
                pass
        return replace(path, destination)

    monkeypatch.setattr(Path, "replace", publish)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(build.build_gallery, tmp_path, key) for key in keys]
        for job in jobs:
            job.result()
    index = (tmp_path / "index.html").read_text()
    for key in keys:
        assert (tmp_path / "tutorials" / f"{key}.html").is_file()
        assert f'href="tutorials/{key}.html"' in index


def test_legacy_migration_preserves_both_files_on_an_unrecognized_collision(tmp_path):
    key = "censored-normal"
    legacy = tmp_path / f"{key}.html"
    build.build_tutorial(key, legacy)
    original = legacy.read_bytes()
    legacy.with_suffix(".json").write_text(
        json.dumps({"report": True, "draws": "Model only", "checks": [["verified", "Open obs"]]})
    )
    index = tmp_path / "index.html"
    write_legacy_index(index, [key])
    original_index = index.read_bytes()
    destination = tmp_path / "tutorials" / legacy.name
    destination.parent.mkdir()
    personal = b"<h1>My censoring analysis</h1>"
    destination.write_bytes(personal)

    with pytest.raises(FileExistsError, match="already exists"):
        build.build_gallery(tmp_path, "zero-inflated-poisson")
    assert destination.read_bytes() == personal
    assert legacy.read_bytes() == original
    assert index.read_bytes() == original_index
    assert not (tmp_path / "tutorials/zero-inflated-poisson.html").exists()


def test_failed_index_publication_keeps_draws_consistent_with_visible_seed(tmp_path, monkeypatch):
    key = "stochastic-volatility"
    monkeypatch.setattr(build, "SEED", 431902)
    index = build.build_gallery(tmp_path, key)
    report = tmp_path / "tutorials" / f"{key}.html"
    original = report.read_bytes()
    monkeypatch.setattr(build, "SEED", 431903)
    replace_file = Path.replace

    def deny_index_replacement(path, target):
        if target == index:
            raise PermissionError("index is locked")
        return replace_file(path, target)

    monkeypatch.setattr(Path, "replace", deny_index_replacement)
    with pytest.raises(PermissionError):
        build.build_gallery(tmp_path, key)
    if "431902" in index.read_text():
        assert report.read_bytes() == original, "Index still advertises the previous draws"


def test_partial_rebuild_keeps_data_description_bound_to_its_export(tmp_path, monkeypatch):
    key = "stochastic-volatility"
    index = build.build_gallery(tmp_path, key)
    entry = build.ENTRIES[key]
    new_data = entry.data.replace(f"seed {models.DATA_SEED}", "seed 716001")
    assert new_data != entry.data
    monkeypatch.setattr(models, "DATA_SEED", 716001)
    monkeypatch.setitem(build.ENTRIES, key, replace(entry, data=new_data))

    build.build_gallery(tmp_path, "censored-normal")
    assert new_data not in index.read_text()


def test_successful_rebuild_retires_legacy_failure_record(tmp_path):
    key = "censored-normal"
    record = tmp_path / f"{key}.json"
    record.write_text(
        json.dumps(
            {
                "report": False,
                "draws": "Sampling or export did not finish.",
                "checks": [["failed", "Export failed before writing HTML."]],
            }
        )
    )
    build.build_gallery(tmp_path, key)
    assert (tmp_path / "tutorials" / f"{key}.html").is_file()
    assert not record.exists()


def test_build_preserves_an_unrelated_index_in_the_output_directory(tmp_path):
    index = tmp_path / "index.html"
    original = b'<h1>Field notes</h1><a href="study.html">My study</a>'
    index.write_bytes(original)
    with pytest.raises(FileExistsError, match="unrecognized gallery index"):
        build.build_gallery(tmp_path, "censored-normal")
    assert index.read_bytes() == original
    assert list(tmp_path.iterdir()) == [index]


def test_rebuild_keeps_link_to_pre_rename_report_after_moving_gallery(tmp_path):
    # A recipient moved the HTML files without the external gallery database.
    index = tmp_path / "index.html"
    index.write_bytes((Path(__file__).parent / "fixtures/pre_rename_index.html").read_bytes())
    old_report = tmp_path / "tutorials/censored-normal.html"
    old_report.parent.mkdir()
    original = (
        b"<!doctype html>\n<html><head><title>PyMC model</title></head><body>"
        b'<script id="model-data" type="application/json">{}</script></body></html>'
    )
    old_report.write_bytes(original)

    build.build_gallery(tmp_path, "zero-inflated-poisson")

    updated = index.read_text()
    assert "Prior Glass" in updated
    assert 'href="tutorials/censored-normal.html"' in updated
    assert 'href="tutorials/zero-inflated-poisson.html"' in updated
    assert old_report.read_bytes() == original


@pytest.mark.parametrize("annotated_export", [False, True])
def test_legacy_record_cannot_retire_a_personal_replacement(tmp_path, annotated_export):
    key = "censored-normal"
    old_report = tmp_path / f"{key}.html"
    original = b"<h1>Hand-annotated field observations</h1>"
    if annotated_export:
        build.build_tutorial(key, old_report)
        original = old_report.read_bytes().replace(b"</html>", original + b"</html>")
    old_report.write_bytes(original)
    record = json.dumps(
        {"report": True, "draws": "Model only", "checks": [["verified", "Open obs"]]}
    )
    old_report.with_suffix(".json").write_text(record)
    write_legacy_index(tmp_path / "index.html", [key])

    index = build.build_gallery(tmp_path, key)

    assert 'href="tutorials/censored-normal.html"' in index.read_text()
    assert old_report.read_bytes() == original
    assert old_report.with_suffix(".json").read_text() == record


def test_rebuild_keeps_reports_reachable_in_an_html_only_legacy_gallery(tmp_path):
    keys = ["censored-normal", "zero-inflated-poisson"]
    for key in keys:
        build.build_tutorial(key, tmp_path / f"{key}.html")
    index = tmp_path / "index.html"
    write_legacy_index(index, keys)
    original = (tmp_path / "zero-inflated-poisson.html").read_bytes()

    build.build_gallery(tmp_path, "censored-normal")

    links = re.findall(r'href="([^"]+\.html)"', index.read_text())
    reachable = {Path(href).name for href in links if (tmp_path / href).is_file()}
    assert {f"{key}.html" for key in keys} <= reachable
    assert (tmp_path / "tutorials/zero-inflated-poisson.html").read_bytes() == original
    assert (tmp_path / "zero-inflated-poisson.html").read_bytes() == original
    assert "Sampling details are unavailable for this export." in index.read_text()


def test_moved_gallery_link_does_not_authorize_overwriting_a_personal_export(tmp_path):
    output = tmp_path / "gallery"
    build.build_gallery(output, "censored-normal")
    moved = output.rename(tmp_path / "moved")
    build.build_gallery(moved, "zero-inflated-poisson")
    index = moved / "index.html"
    assert 'href="tutorials/censored-normal.html"' in index.read_text()
    index_before = index.read_bytes()
    report = moved / "tutorials/censored-normal.html"
    personal = report.read_bytes().replace(b"</html>", b"<!-- Personal analysis --></html>")
    report.write_bytes(personal)

    with pytest.raises(FileExistsError, match="unrecognized report"):
        build.build_gallery(moved, "censored-normal")

    assert report.read_bytes() == personal
    assert index.read_bytes() == index_before
