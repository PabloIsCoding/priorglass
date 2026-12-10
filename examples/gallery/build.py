"""Generate and validate the local gallery using the installed exporter."""

import argparse
import json
import re
from html import escape
from pathlib import Path

import pymc as pm
from checks import check_report
from entries import ENTRIES

from pymc_visualizer import export_html

SEED = 31415
PRIOR_DRAWS = 80
POSTERIOR_DRAWS = 100
TUNE = 200
CHAINS = 2
MAX_DRAWS = 80
OUTPUT = Path(__file__).resolve().parents[2] / "reports" / "gallery"


def sample(model, entry):
    with model:
        if entry in {
            "black-box-likelihood",
            "coal-disasters",
            "zero-inflated-poisson",
            "censored-normal",
            "forest-counts-marginalized",
            "marginal-gp-regression",
        }:
            return None, "Model only"
        if entry == "stochastic-volatility":
            prior = pm.sample_prior_predictive(
                draws=PRIOR_DRAWS, var_names=["volatility", "exp_volatility"], random_seed=SEED
            )
            return prior, f"Prior draws for log-volatility and scale ({PRIOR_DRAWS}, seed {SEED})"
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
        label = (
            f"Prior ({PRIOR_DRAWS} draws) and posterior ({CHAINS} chains, "
            f"{TUNE} tuning steps and {POSTERIOR_DRAWS} draws per chain, target_accept 0.95). "
            f"Seed {SEED}. Up to {MAX_DRAWS} draws per histogram and 40 lines per source."
        )
        if entry == "radon":
            pm.sample_posterior_predictive(
                posterior, random_seed=SEED, extend_inferencedata=True, progressbar=False
            )
            label += f" Includes posterior predictive outcome intervals from {MAX_DRAWS} draws."
        posterior.extend(prior)
        return posterior, label


def render_index(output):
    cards = []
    for key, entry in ENTRIES.items():
        record_path = output / f"{key}.json"
        if not record_path.is_file():
            continue
        record = json.loads(record_path.read_text(encoding="utf-8"))
        report = output / f"{key}.html"
        title = escape(entry.title)
        if report.is_file() and record["report"]:
            title = f'<a href="{report.name}">{title}</a>'
        checks = "\n".join(
            f'<li><strong class="{status}">{status.capitalize()}</strong> {escape(message)}</li>'
            for status, message in record["checks"]
        )
        cards.append(f"""<article>
  <h2>{title}</h2>
  <p>{escape(entry.data)}</p>
  <p>{escape(record["draws"])}</p>
  <p><a href="{escape(entry.source, quote=True)}">{escape(entry.citation)}</a></p>
  <ul>{checks}</ul>
</article>""")
    document = Path(__file__).with_name("index.html").read_text(encoding="utf-8")
    (output / "index.html").write_text(
        document.replace("<!-- entries -->", "\n".join(cards)), encoding="utf-8"
    )


def build(key, output):
    entry = ENTRIES[key]
    draws = "Sampling or export did not finish."
    report_written = False
    try:
        model, observations = entry.build()

        def write_and_check(idata):
            nonlocal report_written
            report = export_html(
                model,
                output / f"{key}.html",
                idata=idata,
                include_predictive=key == "radon",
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
            report_written = True
            match = re.search(
                r'<script id="model-data" type="application/json">(.*?)</script>',
                report.read_text(encoding="utf-8"),
            )
            return check_report(key, json.loads(match[1]), observations, idata, MAX_DRAWS)

        if entry.known_draws:
            write_and_check(None)
            idata = entry.known_draws(model)
            count = idata.posterior.sizes["chain"] * idata.posterior.sizes["draw"]
            draws = f"Known synthetic posterior draws for numerical verification ({count} total)."
        else:
            idata, draws = sample(model, key)
        checks = write_and_check(idata)
    except Exception as error:
        checks = [("failed", f"{type(error).__name__} in {key}. {error}")]
    if any(status == "failed" for status, _ in checks):
        checks.append(("failed", f"Reproduce with uv run python examples/gallery/build.py {key}"))
    record = {"draws": draws, "report": report_written, "checks": checks}
    (output / f"{key}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"{key}: {', '.join(status for status, _ in checks)}", flush=True)
    return all(status != "failed" for status, _ in checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entry", nargs="?", choices=ENTRIES)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    keys = [options.entry] if options.entry else ENTRIES
    results = [build(key, options.output) for key in keys]
    render_index(options.output)
    print(options.output.resolve() / "index.html")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
