"""Build the offline gallery using the installed exporter."""

import argparse
import json
import re
import sqlite3
import sys
from contextlib import ExitStack, closing
from hashlib import file_digest
from html import escape
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

import pymc as pm

import priorglass as pg

# Keep the documented script entry point alongside python -m examples.gallery.build.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "examples.gallery"

from .entries import ENTRIES, FEATURES

SEED = 31415
PRIOR_DRAWS = 80
POSTERIOR_DRAWS = 100
TUNE = 200
CHAINS = 2
MAX_DRAWS = 80
OUTPUT = Path(__file__).resolve().parents[2] / "reports" / "gallery"
INDEX_TEMPLATE = Path(__file__).with_name("index.template.html")
DATA_UNAVAILABLE = "Data details are unavailable for this export."
DRAWS_UNAVAILABLE = "Sampling details are unavailable for this export."
LEGACY_INDEX_INTRO = (
    "  <h1>PyMC Model Gallery</h1>\n"
    "  <p>Open a model report and select the variables listed below "
    "to explore its graph and plots.</p>\n"
    "  <p>The short posterior fits are for checking the exported plots.</p>\n"
)

MODEL_ONLY = {
    "black-box-likelihood",
    "coal-disasters",
    "zero-inflated-poisson",
    "censored-normal",
    "forest-counts-marginalized",
    "marginal-gp-regression",
}


def sample(model, entry):
    with model:
        if entry in MODEL_ONLY:
            return None
        if entry == "stochastic-volatility":
            return pm.sample_prior_predictive(
                draws=PRIOR_DRAWS, var_names=["volatility", "exp_volatility"], random_seed=SEED
            )
        prior = pm.sample_prior_predictive(
            draws=PRIOR_DRAWS, var_names=[rv.name for rv in model.free_RVs], random_seed=SEED
        )
        posterior = pm.sample(
            draws=POSTERIOR_DRAWS,
            tune=TUNE,
            chains=CHAINS,
            cores=1,
            target_accept=0.95,
            random_seed=SEED,
            progressbar=False,
        )
        if entry == "radon":
            pm.sample_posterior_predictive(
                posterior, random_seed=SEED, extend_inferencedata=True, progressbar=False
            )
        posterior["prior"] = prior["prior"]
        return posterior


def draw_description(key):
    if ENTRIES[key].known_draws:
        return "Supplied synthetic draws shown in the After fitting view."
    if key in MODEL_ONLY:
        return "Model only."
    if key == "stochastic-volatility":
        return f"{PRIOR_DRAWS} prior draws for log-volatility and scale (seed {SEED})."
    description = (
        f"{PRIOR_DRAWS} prior draws and {CHAINS} posterior chains of {POSTERIOR_DRAWS} draws "
        f"after {TUNE} tuning steps each (seed {SEED}, target acceptance 0.95). "
        f"The report retains up to {MAX_DRAWS} draws per histogram."
    )
    if key == "radon":
        description += " Includes posterior predictive draws for outcome intervals."
    return description


def write_tutorial(key, model, path, idata):
    return pg.export_html(
        model,
        path,
        idata=idata,
        include_predictive=key == "radon",
        relationships={
            "phi": {
                "axes": [
                    {"variable": "action", "range": [0, 1]},
                    {"variable": "intention", "range": [0, 1]},
                ],
                "fixed": {"contact": 0},
            },
        }
        if key == "ordinal-trolley"
        else None,
        include_observed_points=key.startswith("linear-regression")
        or key
        in {
            "coal-disasters",
            "measurement-error",
            "cafe-waiting-times",
            "stochastic-volatility",
            "lotka-volterra",
        },
        max_draws=MAX_DRAWS,
    )


def build_tutorial(key, path):
    entry = ENTRIES[key]
    model, _ = entry.build()
    idata = entry.known_draws(model) if entry.known_draws else sample(model, key)
    write_tutorial(key, model, path, idata)


def card(report, title, data, draws, walkthrough, credit=""):
    return f"""<article>
  <h3><a href="{report.as_posix()}">{escape(title)}</a></h3>
  <p>{escape(data)}</p>
  <p>{escape(draws)}</p>
  <p>{escape(walkthrough)}</p>
  {credit}
</article>"""


def report_digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def gallery_links(index, template):
    if not index.exists() and not index.is_symlink():
        return set()
    if index.is_file() and not index.is_symlink():
        document = index.read_text(encoding="utf-8", errors="replace")
        start, end = template.split("<!-- entries -->")
        pre_rename_start = start.replace(">Prior Glass Model Gallery<", ">PyMC Model Gallery<")
        known_template = document.startswith((start, pre_rename_start)) and document.endswith(end)
        legacy = (
            document.startswith("<!doctype html>\n")
            and document.endswith(end)
            and "<title>PyMC Model Gallery</title>" in document
            and LEGACY_INDEX_INTRO in document
        )
        if known_template or legacy:
            return set(re.findall(r'<a href="([^"]+)">', document))
    raise FileExistsError(f"Cannot replace an unrecognized gallery index at {index}. Use --output.")


def is_model_report(path):
    if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
        return False
    document = path.read_bytes()
    report_titles = (b"<title>Prior Glass</title>", b"<title>PyMC model</title>")
    return (
        document.startswith(b"<!doctype html>")
        and any(title in document for title in report_titles)
        and b'<script id="model-data" type="application/json">' in document
    )


def report_record(state, report):
    return state.execute(
        "SELECT digest, data, draws FROM reports WHERE path = ?", (report.as_posix(),)
    ).fetchone()


def saved_descriptions(state, output, report, previous_links):
    path = output / report
    if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
        return None
    record = report_record(state, report)
    if record:
        digest, data, draws = record
        if digest == report_digest(path):
            return data or DATA_UNAVAILABLE, draws or DRAWS_UNAVAILABLE
        return None
    # A moved gallery may have its index and reports without its database.
    if report.as_posix() in previous_links and is_model_report(path):
        return DATA_UNAVAILABLE, DRAWS_UNAVAILABLE
    return None


def render_index(state, output, staging, previous_links, template):
    tutorials = []
    features = []
    for key, entry in ENTRIES.items():
        report = Path("tutorials") / f"{key}.html"
        details = saved_descriptions(state, output, report, previous_links)
        if details:
            credit = f'<p><a href="{escape(entry.source)}">{escape(entry.citation)}</a></p>'
            data, draws = details
            tutorials.append(card(report, entry.title, data, draws, entry.walkthrough, credit))
    for key, feature in FEATURES.items():
        report = Path("features") / f"{key}.html"
        details = saved_descriptions(state, output, report, previous_links)
        if details:
            data, draws = details
            features.append(card(report, feature.title, data, draws, feature.walkthrough))

    sections = [
        f"<section><h2>{title}</h2>\n" + "\n".join(cards) + "\n</section>"
        for title, cards in [("Tutorial models", tutorials), ("Feature examples", features)]
        if cards
    ]
    (staging / "index.html").write_text(
        template.replace("<!-- entries -->", "\n".join(sections)), encoding="utf-8"
    )


def read_legacy_record(path):
    if path.is_symlink() or not path.is_file():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if (
        isinstance(record, dict)
        and isinstance(record.get("report"), bool)
        and isinstance(record.get("draws"), str)
        and isinstance(record.get("checks"), list)
    ):
        return record
    return None


def matches_gallery_export(key, digest, candidate, staging):
    if candidate.is_file():
        return report_digest(candidate) == digest
    # Verify a legacy report without re-running sampling for an untouched entry.
    if key in MODEL_ONLY or ENTRIES[key].known_draws:
        reference = staging / ".legacy-reference.html"
        build_tutorial(key, reference)
        return report_digest(reference) == digest
    return False


def stage_legacy_reports(state, output, staging, reports, previous_links):
    retired = []
    for key in ENTRIES:
        old_report = output / f"{key}.html"
        old_record = output / f"{key}.json"
        record = read_legacy_record(old_record)
        report = Path("tutorials") / old_report.name
        if record and (not record["report"] or not old_report.exists()):
            if report in reports:
                retired.append(old_record)
            record = None
        linked = old_report.name in previous_links
        if not (record or linked) or not is_model_report(old_report):
            continue

        digest = report_digest(old_report)
        path = staging / report
        # The old JSON never bound its description to the bytes of the exported report.
        verified = bool(record and matches_gallery_export(key, digest, path, staging))
        if not verified and not linked:
            continue
        destination = output / report
        if destination.parent.is_symlink() or destination.is_symlink():
            raise FileExistsError(f"Cannot migrate {old_report} to linked path {destination}.")
        if destination.exists() and (
            not destination.is_file() or report_digest(destination) != digest
        ):
            if saved_descriptions(state, output, report, previous_links):
                continue
            raise FileExistsError(f"Cannot migrate {old_report}. {destination} already exists.")
        if report not in reports:
            path.parent.mkdir(exist_ok=True)
            copy2(old_report, path)
            saved = state.execute(
                "SELECT data, draws FROM reports WHERE path = ? AND digest = ?",
                (report.as_posix(), digest),
            ).fetchone()
            reports[report] = saved or (None, record["draws"] if verified else None)
        if verified:
            retired.extend([old_report, old_record])
    return retired


def replace_with_backup(source, destination, backup, undo):
    if destination.exists() or destination.is_symlink():
        backup.parent.mkdir(parents=True, exist_ok=True)
        copy2(destination, backup, follow_symlinks=False)
        source.replace(destination)
        undo.callback(backup.replace, destination)
    else:
        source.replace(destination)
        undo.callback(destination.unlink)


def check_existing_reports(state, output, staging, reports):
    for report in reports:
        destination = output / report
        if destination.is_symlink() or destination.parent.is_symlink():
            raise FileExistsError(f"Cannot replace linked path {destination}.")
        if not destination.exists():
            continue
        if destination.is_file():
            digest = report_digest(destination)
            record = report_record(state, report)
            if (record and record[0] == digest) or report_digest(staging / report) == digest:
                continue
        raise FileExistsError(
            f"Cannot overwrite an unrecognized report at {destination}. "
            "Build in a different --output directory or move the existing file."
        )


def publish_gallery(output, staging, reports, template):
    index = output / "index.html"
    state_path = output.parent / f".{output.name}.sqlite3"
    if state_path.is_symlink():
        raise FileExistsError(f"Cannot use a linked gallery database at {state_path}.")
    with closing(sqlite3.connect(state_path, timeout=30)) as state, state, ExitStack() as undo:
        # Serialize publication while allowing sampling and export to run in parallel.
        state.execute("BEGIN IMMEDIATE")
        state.execute(
            "CREATE TABLE IF NOT EXISTS reports "
            "(path TEXT PRIMARY KEY, digest TEXT, draws TEXT, data TEXT)"
        )
        if "data" not in {row[1] for row in state.execute("PRAGMA table_info(reports)")}:
            state.execute("ALTER TABLE reports ADD COLUMN data TEXT")

        previous_links = gallery_links(index, template)
        check_existing_reports(state, output, staging, reports)
        retired = stage_legacy_reports(state, output, staging, reports, previous_links)
        backups = staging / ".previous"
        backups.mkdir()
        for report, (data, draws) in reports.items():
            source = staging / report
            destination = output / report
            digest = report_digest(source)
            if not destination.parent.exists():
                destination.parent.mkdir()
                undo.callback(destination.parent.rmdir)
            state.execute(
                "INSERT OR REPLACE INTO reports (path, digest, draws, data) VALUES (?, ?, ?, ?)",
                (report.as_posix(), digest, draws, data),
            )
            if not destination.is_file() or report_digest(destination) != digest:
                replace_with_backup(source, destination, backups / report, undo)
        render_index(state, output, staging, previous_links, template)
        replace_with_backup(staging / "index.html", index, backups / "index.html", undo)
        for path in retired:
            backup = backups / f"legacy-{path.name}"
            path.replace(backup)
            undo.callback(backup.replace, path)
        state.commit()
        undo.pop_all()


def build_gallery(output, entry=None):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    template = INDEX_TEMPLATE.read_text(encoding="utf-8")
    gallery_links(output / "index.html", template)
    with TemporaryDirectory(prefix=".build-", dir=output) as temp:
        staging = Path(temp)
        reports = {}
        for directory, entries in [("tutorials", ENTRIES), ("features", FEATURES)]:
            keys = entries if entry is None else [entry] if entry in entries else []
            for key in keys:
                report = Path(directory) / f"{key}.html"
                path = staging / report
                path.parent.mkdir(exist_ok=True)
                print(f"Building {key}", flush=True)
                if directory == "tutorials":
                    build_tutorial(key, path)
                    reports[report] = (ENTRIES[key].data, draw_description(key))
                else:
                    feature = FEATURES[key]
                    feature.write(path)
                    reports[report] = (feature.data, feature.draws)
        publish_gallery(output, staging, reports, template)
    return output / "index.html"


def build_feature_examples(*keys):
    output = Path("reports/gallery")
    for key in keys:
        build_gallery(output, key)
        print(output / "features" / f"{key}.html")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entry", nargs="?", choices=[*ENTRIES, *FEATURES])
    parser.add_argument("--output", type=Path, default=OUTPUT)
    options = parser.parse_args()
    print(build_gallery(options.output, options.entry))


if __name__ == "__main__":
    main()
