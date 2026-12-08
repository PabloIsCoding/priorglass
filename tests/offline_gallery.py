"""Run explicitly with Playwright after generating the full gallery."""

from pathlib import Path
from shutil import copytree

from playwright.sync_api import expect, sync_playwright

GALLERY = Path(__file__).resolve().parents[1] / "reports" / "gallery"


def select_variable(page, name):
    if page.get_by_role("dialog").is_visible():
        page.keyboard.press("Escape")
    page.get_by_role("button", name="Variables", exact=True).click()
    page.get_by_role("searchbox", name="Filter variables").fill(name)
    page.get_by_role("navigation").get_by_role("button", name=name, exact=True).click()
    return page.get_by_role("dialog", name=name, exact=True)


def inspect_linear(page, named_predictor):
    slope = select_variable(page, "slope")
    source = slope.get_by_role("combobox", name="Draw source")
    expect(source).to_have_value("0")
    source.select_option(label="Prior draws")
    expect(slope.get_by_role("status")).to_contain_text("80 of 80 draws")
    y = select_variable(page, "y")
    expect(y.get_by_text("Observed data", exact=True)).to_be_visible()
    expect(y.locator(".summary-stats").get_by_text("200", exact=True)).to_be_visible()
    if named_predictor:
        y.get_by_text("Open relationship plot", exact=True).click()
        plot = y.locator(".relationship-plot")
        expect(plot.locator(".scatterlayer")).to_be_visible()
        before = plot.evaluate("el => el.data[0].y")
        y.get_by_role("combobox", name="Function source").select_option(label="Prior functions")
        assert plot.evaluate("el => el.data[0].y") != before
    else:
        expect(y.locator("math")).to_contain_text("Intercept+slope·fixed array (shape 200)")
        y.get_by_text("Plain text", exact=True).click()
        expect(y.locator(".equation-text code")).to_contain_text(
            "mu=Intercept + slope * fixed array (shape 200)"
        )


def inspect_radon(page):
    select_variable(page, "mu_a")
    alpha = select_variable(page, "alpha")
    histogram = alpha.locator(".js-plotly-plot")
    first = histogram.evaluate("el => Array.from(el.data[0].x)")
    alpha.get_by_role("combobox", name="county", exact=True).select_option(label="Anoka")
    assert histogram.evaluate("el => Array.from(el.data[0].x)") != first
    y = select_variable(page, "y_like")
    y.get_by_text("Open relationship plot", exact=True).click()
    plot = y.locator(".relationship-plot")
    expect(plot.locator(".scatterlayer")).to_be_visible()
    a = plot.evaluate("el => el.data[0].y")
    y.get_by_role("combobox", name="county_idx").select_option(label="Anoka")
    assert plot.evaluate("el => el.data[0].y") != a
    y.get_by_role("combobox", name="Predictive outcomes").select_option(
        label="Posterior predictive"
    )
    expect(y.get_by_role("status")).to_contain_text("Predictive outcomes · 80 of 200 draws")
    assert plot.evaluate("el => el.data.at(-1).error_y.array.length") == 24


def inspect_disasters(page):
    switchpoint = select_variable(page, "switchpoint")
    expect(switchpoint.get_by_text("Probability", exact=True)).to_be_visible()
    for name in ("early_rate", "late_rate"):
        select_variable(page, name)
    measured = select_variable(page, "disasters_observed")
    expect(measured.locator(".summary-stats").get_by_text("109", exact=True)).to_be_visible()
    expect(measured.get_by_text("Unsupported operation: Switch.")).to_be_visible()
    missing = select_variable(page, "disasters_unobserved")
    expect(missing.locator("#inspector-role")).to_have_text("Free variable")
    combined = select_variable(page, "disasters")
    expect(combined.get_by_text("Unsupported operation: AdvancedIncSubtensor.")).to_be_visible()


def inspect_volatility(page):
    for name in ("step_size", "nu"):
        select_variable(page, name)
    volatility = select_variable(page, "volatility")
    histogram = volatility.locator(".js-plotly-plot")
    first = histogram.evaluate("el => Array.from(el.data[0].x)")
    volatility.get_by_role("combobox", name="time", exact=True).select_option(label="2008-05-06")
    other = histogram.evaluate("el => Array.from(el.data[0].x)")
    assert len(first) == len(other) == 80
    assert first != other
    returns = select_variable(page, "returns")
    expect(returns.locator("math")).to_contain_text("StudentT")
    expect(returns.get_by_text("Observed data", exact=True)).to_be_visible()


def test_moved_gallery_offline(tmp_path):
    gallery = tmp_path / "moved"
    copytree(
        GALLERY,
        gallery,
        ignore=lambda _, files: [name for name in files if not name.endswith(".html")],
    )
    checks = {
        "Linear regression": lambda page: inspect_linear(page, named_predictor=False),
        "Linear regression with a named predictor": lambda page: inspect_linear(
            page, named_predictor=True
        ),
        "Multilevel radon regression": inspect_radon,
        "Coal mine disasters": inspect_disasters,
        "Stochastic volatility": inspect_volatility,
    }
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True, viewport={"width": 1280, "height": 900})
        requests = []
        errors = []
        page.on("request", lambda request: requests.append(request.url))
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
        index = (gallery / "index.html").as_uri()
        page.goto(index)
        assert not page.evaluate("navigator.onLine")
        expect(page.locator("article h2 a")).to_have_count(len(checks))
        expect(page.locator(".failed")).to_have_count(0)
        reports = set()
        for title, inspect in checks.items():
            page.get_by_role("link", name=title, exact=True).click()
            reports.add(page.url)
            expect(page.locator("#graph canvas").first).to_be_visible()
            inspect(page)
            page.go_back()
        assert set(requests) == reports | {index}
        assert all(url.startswith(gallery.as_uri() + "/") for url in requests)
        assert not errors, errors
        browser.close()
