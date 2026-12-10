"""Run explicitly with Playwright and the installed wheel."""

import json
import re
from datetime import date, datetime, timedelta
from importlib.metadata import distribution
from itertools import pairwise
from pathlib import Path
from uuid import UUID

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytest
import xarray as xr
from arviz import hdi
from playwright.sync_api import expect, sync_playwright
from quickjs import Context

import priorglass
from examples.gallery.build import sample
from examples.gallery.models import radon
from priorglass import export_html, preview_export
from priorglass._layout import _layout_script


def test_exporter_loaded_from_installed_wheel():
    installed = distribution("priorglass").locate_file("priorglass/__init__.py")
    assert Path(priorglass.__file__).resolve() == installed.resolve()


def open_variable(page, name):
    page.get_by_role("button", name="Variables", exact=True).click()
    page.get_by_role("searchbox", name="Filter variables").fill(name)
    page.get_by_role("navigation").get_by_role("button", name=name, exact=True).click()
    return page.get_by_role("dialog", name=name, exact=True)


def assert_graph_fits(graph):
    assert graph.evaluate("""el => {
      const cy = el._cyreg.cy;
      return cy.nodes().every(node => {
        const box = node.renderedBoundingBox({includeLabels: false, includeOverlays: false});
        return box.x1 >= 0 && box.y1 >= 0 && box.x2 <= cy.width() && box.y2 <= cy.height();
      });
    }""")


def test_offline_measurement_pairs_positional_errors_with_each_draw_source(tmp_path):
    with pm.Model(coords={"region": ["West", "East"]}) as model:
        latent = pm.Normal("latent", dims="region")
        errors = pm.Data("errors", [0.25, 0.75])
        pm.Normal("reading", latent, errors, observed=[6, 9], dims="region")
    draws = az.from_dict(
        {"prior": {"latent": np.array([[[1, 2]]])}, "posterior": {"latent": np.array([[[7, 8]]])}},
        coords={name: list(labels) for name, labels in model.coords.items() if labels is not None},
        dims={"latent": ["region"]},
    )
    draws["prior"] = draws.prior.dataset.isel(region=[1, 0])
    report = export_html(
        model, tmp_path / "reading.html", idata=draws, include_observed_points=True
    )
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        page.goto(report.as_uri())
        inspector = open_variable(page, "reading")
        panel = inspector.locator("section", has_text="Measurement by region")
        panel.get_by_role("combobox", name="region").select_option(label="East")
        views = page.get_by_role("group", name="Model view")
        for view, source, estimate in [
            ("After fitting", "Posterior", "8"),
            ("Before fitting", "Prior", "2"),
        ]:
            views.get_by_role("button", name=view).click()
            expect(panel.locator("dd")).to_have_text(["9", "0.75", estimate])
            expect(panel.get_by_role("status")).to_have_text(f"{source} draw 1 of 1 retained")
        browser.close()


def test_offline_categorical_prior_fallback_in_a_fitted_graph(tmp_path):
    coords = {"site": ["South", "North"], "species": ["oak", "pine"]}
    with pm.Model(coords=coords) as model:
        p = pm.Dirichlet("p", a=[1, 1], dims=("site", "species"))
        pm.Categorical("outcomes", p=p, observed=[0, 1])
        pm.Normal("offset")
    idata = az.from_dict(
        {
            "prior": {"p": np.array([[[[0.25, 0.75], [0.6, 0.4]]]])},
            "posterior": {"p": np.full((1, 1, 2, 2), np.nan), "offset": np.array([[0.8]])},
        },
        coords=coords,
        dims={"p": ["site", "species"]},
    )
    idata["prior"] = idata.prior.dataset.isel(site=[1, 0], species=[1, 0]).transpose(
        "chain", "draw", "species", "site"
    )
    report = export_html(model, tmp_path / "categories.html", idata=idata)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        page.goto(report.as_uri())
        graph_view = page.get_by_role("group", name="Model view")
        expect(graph_view.get_by_role("button", name="After fitting")).to_have_attribute(
            "aria-pressed", "true"
        )
        inspector = open_variable(page, "outcomes")
        table = inspector.get_by_role("table", name="Category probabilities")
        status = inspector.locator("section", has_text="Category probabilities").get_by_role(
            "status"
        )
        expect(status).to_have_text("Prior draw 1 of 1 retained")
        expect(table.locator("tbody th")).to_have_text(["oak", "pine"])
        row = inspector.get_by_role("combobox", name="site")
        for label, probabilities in [("South", [0.25, 0.75]), ("North", [0.6, 0.4])]:
            row.select_option(label=label)
            cells = table.locator("tbody td:last-child").all_text_contents()
            np.testing.assert_allclose(list(map(float, cells)), probabilities)
        browser.close()


def test_offline_custom_likelihood_displays_name_shared_with_categorical(tmp_path):
    with pm.Model(coords={"row": ["A", "B"]}) as model:
        location = pm.Normal("location", dims="row")
        pm.CustomDist(
            "reading",
            location,
            class_name="Categorical",
            logp=lambda value, mu: pm.logp(pm.Cauchy.dist(mu, 1), value),
            observed=[0.1, 0.4],
            dims="row",
        )
    report = export_html(model, tmp_path / "custom.html", include_observed_points=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        page.goto(report.as_uri())
        inspector = open_variable(page, "reading")
        distribution = inspector.locator("section", has_text="Model distribution")
        expect(distribution.get_by_text("Categorical", exact=True)).to_be_visible()
        expect(distribution).to_contain_text("custom log-likelihood calculation is unavailable")
        expect(inspector.get_by_role("table", name="Category probabilities")).to_have_count(0)
        browser.close()


def test_offline_fitting_views_switch_whole_graph_and_individual_nodes(tmp_path):
    dates = ["2026-01-01", "2026-01-02", "2026-01-03"]
    with pm.Model(coords={"feature": ["length", "width"], "date": dates}) as model:
        x = pm.Data("x", [-1.0, 0.0, 1.0])
        a = pm.Normal("a")
        b = pm.Normal("b")
        pm.Normal("coef", dims="feature")
        pm.Normal("path", dims="date")
        pm.Normal("y", a + b * x, observed=[-1.0, 0.0, 1.0])
        pm.Deterministic("root", pm.math.sqrt((a - 100) * (x + 2)))
    idata = az.from_dict(
        {
            "prior": {
                "a": np.array([[0.0, 1.0]]),
                "b": np.array([[1.0, 1.0]]),
                "coef": np.array([[[10.0, 20.0], [11.0, 21.0]]]),
                "path": np.array([[[1.0, 2.0, 3.0]]]),
            },
            "posterior": {
                "a": np.array([[10.0, 20.0]]),
                "b": np.array([[2.0, 2.0]]),
                "coef": np.array([[[np.nan, 4.0], [np.nan, 6.0]]]),
                "path": np.array([[[11.0, 12.0, 13.0]]]),
            },
            "posterior_predictive": {
                "y": np.array([[[100.0, 200.0, 300.0], [110.0, 210.0, 310.0]]])
            },
            "prior_predictive": {"y": np.array([[[-0.75, 0.0, 0.75]]])},
            "constant_data": {"x": np.array([-1.0, 0.0, 1.0])},
        },
        coords={"feature": ["length", "width"], "date": dates},
        dims={"coef": ["feature"], "path": ["date"]},
    )
    idata["prior"] = idata.prior.dataset.isel(feature=[1, 0])
    report = export_html(model, tmp_path / "fit.html", idata=idata, include_predictive=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True, viewport={"width": 1280, "height": 900})
        errors = []
        requests = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("request", lambda request: requests.append(request.url))
        page.goto(report.as_uri())
        toggle = page.get_by_role("group", name="Model view")
        before = toggle.get_by_role("button", name="Before fitting")
        after = toggle.get_by_role("button", name="After fitting")
        expect(after).to_have_attribute("aria-pressed", "true")
        graph = page.locator("#graph")
        graph.evaluate("""el => {
          const cy = el._cyreg.cy;
          cy.nodes()[0].shift({x: 19, y: 7}).emit("drag");
          cy.zoom(1.2);
          cy.panBy({x: 12, y: 20});
        }""")
        geometry = """el => {
          const cy = el._cyreg.cy;
          return [cy.zoom(), cy.pan(), cy.nodes().map(node => node.position()),
            cy.edges().map(edge => edge.segmentPoints())];
        }"""
        initial = graph.evaluate(geometry)
        fitted_card = """() => {
          const node = model.nodes.find(node => node.name === "coef");
          const card = activeCard(node);
          const plot = graphPreview(model, node, card, 134);
          return [card.lines.at(-1), card.source, plot.ticks];
        }"""
        assert page.evaluate(fitted_card) == ["feature=width", "Posterior draws", ["4", "6"]]
        inspector = open_variable(page, "coef")
        feature = inspector.get_by_role("combobox", name="feature")
        feature.select_option(label="width")
        before.click()
        expect(inspector.get_by_role("heading", name="coef")).to_be_visible()
        assert page.evaluate(fitted_card)[1] == "Shared prior · density"
        expect(feature.locator("option:checked")).to_have_text("width")
        assert inspector.locator(".js-plotly-plot").last.evaluate("el => el.data[0].x") == [20, 21]
        after.focus()
        page.keyboard.press("Space")
        expect(after).to_be_focused()
        expect(feature.locator("option:checked")).to_have_text("width")
        assert page.evaluate(fitted_card) == ["feature=width", "Posterior draws", ["4", "6"]]
        assert graph.evaluate(geometry) == initial
        page.set_viewport_size({"width": 390, "height": 844})
        expect(inspector.get_by_role("button", name="Close")).to_be_in_viewport()
        expect(feature.locator("option:checked")).to_have_text("width")
        page.wait_for_function(
            """() => [...document.querySelectorAll(".js-plotly-plot")].every(
                plot => plot._fullLayout.width === plot.clientWidth
            )"""
        )
        assert graph.evaluate(geometry) == initial
        page.set_viewport_size({"width": 1280, "height": 900})
        expect(feature.locator("option:checked")).to_have_text("width")
        assert graph.evaluate(geometry) == initial

        for name in ("a", "b"):
            inspector = open_variable(page, name)
            inspector.get_by_role("button", name="Before fitting").click()
            expect(inspector.get_by_role("heading", name="Prior draws")).to_be_visible()
        expect(page.locator("#view-exceptions")).to_have_text("2 overrides")
        inspector = open_variable(page, "a")
        inspector.get_by_role("button", name="Follow graph").click()
        expect(page.locator("#view-exceptions")).to_have_text("1 override")
        page.get_by_role("button", name="Variables").click()
        nav = page.get_by_role("navigation", name="Model variables")
        nav.get_by_role("searchbox").fill("")
        expect(nav.get_by_role("button", name="coef", exact=True)).to_have_attribute(
            "aria-description", re.compile(r"feature=width.*Posterior draws")
        )
        expect(nav.get_by_role("button", name="b", exact=True)).to_have_attribute(
            "aria-description", re.compile(r"Model prior.*Before fitting")
        )
        expect(nav.get_by_role("button", name="a", exact=True)).to_have_attribute(
            "aria-description", re.compile("Posterior draws")
        )
        page.keyboard.press("Escape")
        after.click()
        expect(page.locator("#view-exceptions")).to_be_hidden()

        inspector = open_variable(page, "y")
        inspector.get_by_text("Open relationship plot").click()
        plot = inspector.locator(".relationship-plot")
        expect(plot.locator(".scatterlayer")).to_be_visible()
        prediction = inspector.get_by_role("combobox", name="Predictive outcomes")
        prediction.select_option(label="Prior predictive")
        assert plot.evaluate("el => el.data.at(-1).y") == [-0.75, 0, 0.75]
        inspector.get_by_role("button", name="Close").click()
        inspector = open_variable(page, "y")
        expect(prediction.locator("option:checked")).to_have_text("Prior predictive")
        assert plot.evaluate("el => el.data.at(-1).y") == [-0.75, 0, 0.75]
        prediction.select_option(label="Posterior predictive")
        inspector.get_by_role("combobox", name="Outcome scale").select_option(
            label="Shared across layers"
        )
        assert plot.evaluate("el => el.layout.yaxis.range[1]") > 300
        before.click()
        expect(prediction.locator("option:checked")).to_have_text("Hidden")
        expect(plot.locator(".scatterlayer")).to_be_visible()
        assert plot.evaluate("el => el.data.map(trace => trace.name)") == [
            "Prior functions",
            "Prior functions",
        ]
        assert plot.evaluate("el => el.layout.yaxis.range") == [-1, 2]
        assert plot.evaluate("el => el.data[0].y.at(-1)") == 1
        after.click()
        expect(prediction.locator("option:checked")).to_have_text("Posterior predictive")
        assert plot.evaluate("el => el.data.at(-1).y") == [105, 205, 305]
        before.click()
        inspector = open_variable(page, "a")
        inspector.get_by_role("button", name="After fitting").click()
        expect(page.locator("#view-exceptions")).to_have_text("1 override")
        inspector = open_variable(page, "y")
        expect(inspector.get_by_role("status").filter(has_text="functions")).to_contain_text(
            "Prior functions"
        )
        before.click()
        expect(page.locator("#view-exceptions")).to_be_hidden()
        inspector = open_variable(page, "path")
        paths = inspector.locator(".time-path-plot")
        expect(paths.locator(".scatterlayer")).to_be_visible()
        assert paths.evaluate("el => el.data[0].y") == [1, 2, 3]
        after.click()
        expect(paths.locator(".scatterlayer")).to_be_visible()
        assert paths.evaluate("el => el.data[0].y") == [11, 12, 13]
        inspector = open_variable(page, "root")
        expect(
            inspector.get_by_text(
                "Posterior draws produced no finite relationship values over the displayed range."
            )
        ).to_be_visible()
        expect(inspector.get_by_text("This plot needs matched draws", exact=False)).to_have_count(0)
        assert errors == []
        assert requests == [report.as_uri()]


def test_offline_leaving_an_expanded_posterior_only_relationship(tmp_path):
    with pm.Model() as model:
        x = pm.Data("x", [0.0, 1.0])
        slope = pm.Normal("baseline_predictor_slope")
        offset = pm.Normal("baseline_outcome_offset")
        pm.Deterministic("line", x * slope + offset + x**2 * slope)
    draws = az.from_dict(
        {
            "posterior": {
                "baseline_predictor_slope": np.array([[1.0, 2.0]]),
                "baseline_outcome_offset": np.array([[0, 1]]),
            }
        }
    )
    report = export_html(model, tmp_path / "line.html", idata=draws)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True, viewport={"width": 1280, "height": 900})
        page.goto(report.as_uri())
        inspector = open_variable(page, "line")
        normal_width = inspector.bounding_box()["width"]
        assert normal_width > 400
        expect(inspector.locator(".equation-lines")).to_have_count(0)
        inspector.get_by_text("Open relationship plot", exact=True).click()
        inspector.get_by_role("button", name="Expand plot").click()
        expanded_width = inspector.bounding_box()["width"]
        assert expanded_width > normal_width
        page.set_viewport_size({"width": 390, "height": 844})
        expect(inspector.locator(".equation-lines > mtr").nth(1)).to_be_visible()
        page.wait_for_function("""() => {
            const plot = document.querySelector(".relationship-plot");
            return plot._fullLayout.width === plot.clientWidth;
        }""")
        page.set_viewport_size({"width": 1280, "height": 900})
        expect(inspector.locator(".equation-lines")).to_have_count(0)

        graph_view = page.get_by_role("group", name="Model view")
        graph_view.get_by_role("button", name="Before fitting").click()
        plot = inspector.locator(".relationship-plot")
        expect(plot).to_be_hidden()
        assert inspector.bounding_box()["width"] == normal_width

        graph_view.get_by_role("button", name="After fitting").click()
        expect(plot).to_be_visible()
        expect(inspector.get_by_role("button", name="Shrink plot")).to_be_visible()
        assert inspector.bounding_box()["width"] == expanded_width

        inspector.get_by_text("Open relationship plot", exact=True).click()
        expect(plot).to_be_hidden()
        assert inspector.bounding_box()["width"] == normal_width
        inspector.get_by_text("Open relationship plot", exact=True).click()
        inspector.get_by_role("button", name="Shrink plot").click()
        assert inspector.bounding_box()["width"] == normal_width
        page.wait_for_function("""() => {
            const plot = document.querySelector(".relationship-plot");
            return plot._fullLayout.width === plot.clientWidth;
        }""")
        browser.close()


def test_offline_fitting_repaints_visible_cards(tmp_path):
    with pm.Model() as model:
        pm.Normal("a")
        pm.Normal("b")
    draws = az.from_dict(
        {"posterior": {"a": np.array([[10.0, 20.0]]), "b": np.array([[30.0, 40.0]])}}
    )
    report = export_html(model, tmp_path / "cards.html", idata=draws)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True, device_scale_factor=1)
        page.goto(report.as_uri())
        page.locator("#graph").evaluate("el => { const cy = el._cyreg.cy; cy.zoom(1.2).center(); }")
        canvas = page.locator(".graph-previews")
        expect(canvas).to_be_visible()

        def painted_cards():
            return canvas.evaluate("""async canvas => {
              await new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)));
              const cy = canvas.parentElement._cyreg.cy;
              return Object.fromEntries(cy.nodes().map(node => {
                const {x, y} = node.renderedPosition();
                const crop = document.createElement("canvas");
                crop.width = Math.ceil(node.data("width") * cy.zoom());
                crop.height = Math.ceil(node.data("height") * cy.zoom());
                const left = Math.floor(x - crop.width / 2), top = Math.floor(y - crop.height / 2);
                const pixels = () => {
                  crop.getContext("2d").drawImage(canvas, -left, -top);
                  return crop.toDataURL();
                };
                const full = pixels();
                crop.height -= Math.ceil(16 * cy.zoom()); // Omit the row for the override label.
                return [node.data("label"), {body: pixels(), full}];
              }));
            }""")

        fitted = painted_cards()
        graph_view = page.get_by_role("group", name="Model view")
        before = graph_view.get_by_role("button", name="Before fitting")
        before.click()
        prior = painted_cards()
        for name in ("a", "b"):
            assert prior[name]["body"] != fitted[name]["body"]
        inspector = open_variable(page, "a")
        inspector.get_by_role("button", name="After fitting").click()
        mixed = painted_cards()
        assert mixed["a"]["body"] == fitted["a"]["body"]
        assert mixed["a"]["full"] != fitted["a"]["full"]
        assert mixed["b"] == prior["b"]
        before.click()
        assert painted_cards() == prior
        graph_view.get_by_role("button", name="After fitting").click()
        assert painted_cards() == fitted
        browser.close()


def test_offline_fitting_matches_axis_positions_and_explains_empty_groups(tmp_path):
    with pm.Model(coords={"site": ["same", "same"], "group": ["A", "B"]}) as model:
        pm.Normal("coef", [0.0, 100.0], 1, shape=2)
        pm.Flat("repeated", dims="site")
        group = pm.Data("idx", [0, 0, 1, 1])
        x = pm.Data("x", [1.0, 2.0, 1.0, 2.0])
        a = pm.Normal("a", dims="group")
        pm.Deterministic("root", pm.math.sqrt(a[group] * x))
    idata = az.from_dict(
        {
            "posterior": {
                "coef": np.array([[[10.0, 110.0], [11.0, 111.0]]]),
                "repeated": np.array([[[10.0, 110.0], [11.0, 111.0]]]),
                "a": np.array([[[1.0, -1.0], [2.0, -2.0]]]),
            },
            "prior": {"repeated": np.array([[[-10.0, -110.0], [-11.0, -111.0]]])},
        },
        dims={"repeated": ["site"], "a": ["group"]},
        coords={"site": ["same", "same"], "group": ["A", "B"]},
    )
    # Reordering the posterior exchanges two model elements with identical labels.
    idata["posterior"] = idata.posterior.dataset.isel(site=[1, 0])
    report = export_html(model, tmp_path / "coordinate-fit.html", idata=idata)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        page.goto(report.as_uri())
        toggle = page.get_by_role("group", name="Model view")
        before = toggle.get_by_role("button", name="Before fitting")
        after = toggle.get_by_role("button", name="After fitting")

        before.click()
        inspector = open_variable(page, "coef")
        inspector.get_by_label("Axis 1", exact=True).select_option(label="1")
        after.click()
        expect(inspector.get_by_label("coef_dim_0", exact=True)).to_have_value("1")
        hist = inspector.locator(".js-plotly-plot").last
        assert hist.evaluate("el => el.data[0].x") == [110, 111]

        inspector = open_variable(page, "repeated")
        site = inspector.get_by_label("site", exact=True)
        site.select_option(index=1)
        after.click()
        expect(site).to_have_value("1")
        hist = inspector.locator(".js-plotly-plot").last
        assert hist.evaluate("el => el.data[0].x") == [10, 11]
        compare = inspector.get_by_role("checkbox", name="Compare prior and posterior")
        status = inspector.get_by_role("status")
        compare.check()
        expect(status).to_contain_text("needed at this coordinate")
        expect(inspector.locator(".plot")).to_be_hidden()
        compare.uncheck()
        before.click()
        expect(status).to_contain_text("selected coordinate is unavailable")
        site.select_option(index=1)
        assert hist.evaluate("el => el.data[0].x") == [-110, -111]
        after.click()

        inspector = open_variable(page, "root")
        inspector.get_by_text("Open relationship plot").click()
        choice = inspector.get_by_label("idx", exact=True)
        chart = inspector.locator(".relationship-plot")
        status = inspector.get_by_role("status")
        expect(chart).to_be_visible()
        assert chart.evaluate("el => el.data[0].y[0]") == 1
        choice.select_option(label="B")
        expect(chart).to_be_hidden()
        expect(status).to_have_text("Posterior functions · No finite values for this selection.")
        choice.select_option(label="A")
        expect(status).to_have_text("Posterior functions · 2 of 2 draws retained")
        expect(chart).to_be_visible()
        assert chart.evaluate("el => el.data[0].y[0]") == 1
        browser.close()


@pytest.mark.parametrize("operation", ["switch", "compare"])
def test_offline_transposed_draw_axes_keep_the_same_matrix_cell(tmp_path, operation):
    with pm.Model() as model:
        pm.Normal("matrix", mu=[[1.0, 2.0], [3.0, 4.0]], sigma=0.25)
    values = np.array([[[[1, 2], [3, 4]], [[11, 12], [13, 14]]]])
    prior = xr.Dataset(
        {"matrix": (("chain", "draw", "origin", "destination"), values)},
        coords={"origin": [0, 1], "destination": [0, 1]},
    )
    posterior = (prior + 100).transpose("chain", "draw", "destination", "origin")
    report = export_html(
        model,
        tmp_path / "matrix.html",
        idata=xr.DataTree.from_dict({"prior": prior, "posterior": posterior}),
    )
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        page.goto(report.as_uri())
        toggle = page.get_by_role("group", name="Model view")
        if operation == "switch":
            toggle.get_by_role("button", name="Before fitting").click()
        inspector = open_variable(page, "matrix")
        origin = inspector.get_by_label("origin", exact=True)
        destination = inspector.get_by_label("destination", exact=True)
        origin.select_option(label="1")
        destination.select_option(label="0")
        chart = inspector.locator(".js-plotly-plot").last
        if operation == "switch":
            assert chart.evaluate("el => el.data[0].x") == [3, 13]
            toggle.get_by_role("button", name="After fitting").click()
            assert chart.evaluate("el => el.data[0].x") == [103, 113]
            expect(origin.locator("option:checked")).to_have_text("1")
            expect(destination.locator("option:checked")).to_have_text("0")
        else:
            # Saved dimension names identify this cell across sources. Neither
            # dimension identifies a model axis for a coordinate-specific prior.
            inspector.get_by_role("checkbox", name="Compare prior and posterior").check()
            assert chart.evaluate("el => el.data.map(trace => [trace.name, trace.x])") == [
                ["Prior draws", [3, 13]],
                ["Posterior draws", [103, 113]],
            ]
        browser.close()


def test_offline_switch_preserves_shared_axis_when_other_axis_is_renamed(tmp_path):
    with pm.Model() as model:
        pm.Flat("m", shape=(2, 2))
    values = np.array([[[[1.0, 2.0], [3.0, 4.0]]]])
    prior = xr.Dataset(
        {"m": (("chain", "draw", "origin", "destination"), values)},
        coords={"origin": ["A", "B"], "destination": [0, 1]},
    )
    posterior = (prior + 100).rename({"destination": "m_dim_1"})
    report = export_html(
        model,
        tmp_path / "matrix.html",
        idata=xr.DataTree.from_dict({"prior": prior, "posterior": posterior}),
    )
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        page.goto(report.as_uri())
        toggle = page.get_by_role("group", name="Model view")
        toggle.get_by_role("button", name="Before fitting").click()
        inspector = open_variable(page, "m")
        origin = inspector.get_by_label("origin", exact=True)
        origin.select_option(label="B")
        toggle.get_by_role("button", name="After fitting").click()
        # Both datasets still identify this axis by its saved name and labels.
        assert origin.locator("option:checked").text_content() == "B"
        browser.close()


def test_offline_comparison_matches_only_identifiable_saved_rows(tmp_path):
    with pm.Model(coords={"feature": ["length", "width"], "site": [1, 0]}) as model:
        weights = pm.Flat("weights", shape=2)
        design = pm.Data("design", np.eye(2), dims=(None, "feature"))
        pm.Deterministic("line", design @ weights)
        pm.Flat("unlabelled", dims="site")
    prior = xr.Dataset(
        {
            "weights": (("chain", "draw", "component"), [[[1.0, 2.0]]]),
            "unlabelled": (("chain", "draw", "site"), [[[3.0, 4.0]]]),
        },
        coords={"component": ["length", "width"]},
    )
    posterior = (prior + 100).assign_coords(component=["length", "other"]).isel(site=[1, 0])
    report = export_html(
        model,
        tmp_path / "saved-labels.html",
        idata=xr.DataTree.from_dict({"prior": prior, "posterior": posterior}),
    )
    with sync_playwright() as playwright:
        page = playwright.chromium.launch().new_page(offline=True)
        page.goto(report.as_uri())
        inspector = open_variable(page, "weights")
        inspector.get_by_role("checkbox", name="Compare prior and posterior").check()
        component = inspector.get_by_label("component", exact=True)
        chart = inspector.locator(".plot").last
        component.select_option(label="length")
        assert chart.evaluate("el => el.data.map(trace => trace.x)") == [[1], [101]]
        component.select_option(label="other")
        expect(chart).to_be_hidden()

        # xarray displays offsets 0 and 1 for both unlabelled sources, even after reordering.
        inspector = open_variable(page, "unlabelled")
        chart = inspector.locator(".plot").last
        assert chart.evaluate("el => el.data[0].x") == [104]
        inspector.get_by_role("checkbox", name="Compare prior and posterior").check()
        expect(chart).to_be_hidden()


def test_offline_model_prior_matches_arviz_matrix_cell_after_transpose(tmp_path):
    means = np.array([[1.0, 2.0], [3.0, 4.0]])
    with pm.Model() as model:
        pm.Normal("matrix", mu=means, sigma=0.25)
    samples = np.stack([means, means + 10])[None, ...]
    idata = az.from_dict({"prior": {"matrix": samples}, "posterior": {"matrix": samples + 100}})
    for dataset in (idata.prior, idata.posterior):
        dataset["matrix"] = dataset.matrix.transpose(
            "chain", "draw", "matrix_dim_1", "matrix_dim_0"
        )
    report = export_html(model, tmp_path / "matrix-prior.html", idata=idata)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        page.goto(report.as_uri())
        inspector = open_variable(page, "matrix")
        inspector.get_by_label("matrix_dim_0", exact=True).select_option(label="1")
        inspector.get_by_label("matrix_dim_1", exact=True).select_option(label="0")
        inspector.get_by_role("checkbox", name="Compare prior and posterior").check()
        chart = inspector.locator(".js-plotly-plot").last
        prior, posterior = chart.evaluate("el => el.data.map(({name, x, y}) => ({name, x, y}))")
        assert [prior["name"], posterior["name"]] == ["Model prior", "Posterior draws"]
        assert posterior["x"] == [103, 113]
        assert prior["x"][np.argmax(prior["y"])] == pytest.approx(means[1, 0])
        browser.close()


@pytest.mark.parametrize(
    ("model_dim", "model_labels"),
    [
        pytest.param(None, None, id="generated"),
        pytest.param("weight_dim_0", [2, 1], id="declared"),
        pytest.param("component", None, id="named-with-generated-coordinates"),
    ],
)
def test_offline_one_based_draws_follow_the_selected_model_element(
    tmp_path, model_dim, model_labels
):
    axis = model_dim or "weight_dim_0"
    coords = {axis: model_labels} if model_labels is not None else {}
    with pm.Model(coords=coords) as model:
        if model_dim is not None and model_labels is None:
            model.add_coord(model_dim, length=2)
        pm.Normal("weight", mu=[0.0, 50.0], sigma=1.0, dims=model_dim)
    samples = np.array([[[110.0, 160.0], [111.0, 161.0]]])
    idata = az.from_dict(
        {"posterior": {"weight": samples}},
        dims={"weight": [model_dim]},
        coords=coords,
        index_origin=1,
    )
    idata["posterior"] = idata.posterior.dataset.isel({axis: [1, 0]})
    report = export_html(model, tmp_path / "one-based.html", idata=idata)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        page.goto(report.as_uri())
        toggle = page.get_by_role("group", name="Model view")
        toggle.get_by_role("button", name="Before fitting").click()
        inspector = open_variable(page, "weight")
        inspector.get_by_label(model_dim or "Axis 1", exact=True).select_option(index=1)
        toggle.get_by_role("button", name="After fitting").click()
        panel = inspector.locator("section").filter(
            has=page.get_by_role("heading", name="Posterior draws", exact=True)
        )
        panel.get_by_role("checkbox", name="Compare prior and posterior").check()
        chart = panel.locator(".plot")
        expect(chart).to_be_visible()
        prior, posterior = chart.evaluate("el => el.data.map(({name, x, y}) => ({name, x, y}))")
        assert prior["name"] == "Model prior"
        assert prior["x"][np.argmax(prior["y"])] == pytest.approx(50)
        assert posterior["x"] == samples[0, :, 1].tolist()
        expect(panel.get_by_label(axis, exact=True).locator("option:checked")).to_have_text(
            "1" if model_labels is not None else "2"
        )
        browser.close()


def test_offline_transposed_rectangular_posterior_without_prior(tmp_path):
    with pm.Model() as model:
        x = pm.Data("x", [-1.0, 1.0])
        matrix = pm.Flat("matrix", shape=(2, 3))
        pm.Deterministic("line", matrix[1][0] * x)
    samples = np.arange(12.0).reshape(1, 2, 2, 3)
    idata = az.from_dict(
        {"posterior": {"matrix": samples}}, dims={"matrix": ["origin", "destination"]}
    )
    idata["posterior"] = idata.posterior.dataset.transpose("chain", "draw", "destination", "origin")
    report = export_html(model, tmp_path / "posterior-only.html", idata=idata)
    expected = samples[0, :, 1, 0].tolist()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        page.goto(report.as_uri())
        toggle = page.get_by_role("group", name="Model view")
        expect(toggle.get_by_role("button", name="After fitting")).to_have_attribute(
            "aria-pressed", "true"
        )
        inspector = open_variable(page, "matrix")
        inspector.get_by_label("origin", exact=True).select_option(label="1")
        inspector.get_by_label("destination", exact=True).select_option(label="0")
        assert inspector.locator(".js-plotly-plot").last.evaluate("el => el.data[0].x") == expected
        line = open_variable(page, "line")
        line.get_by_text("Open relationship plot").click()
        chart = line.locator(".relationship-plot")
        expect(chart.locator(".scatterlayer")).to_be_visible()
        assert chart.evaluate("el => el.data.map(trace => trace.y.at(-1))") == expected
        browser.close()


def test_offline_fitting_matches_dated_coordinates_across_formats(tmp_path):
    dates = [datetime(2026, 1, day) for day in (1, 2, 3)]
    with pm.Model(coords={"date": dates}) as model:
        pm.Normal("rate", [0.0, 100.0, 200.0], 1, dims="date")
    idata = az.from_dict(
        {"posterior": {"rate": np.array([[[10.0, 110.0, 210.0], [11.0, 111.0, 211.0]]])}},
        dims={"rate": ["date"]},
        coords={"date": np.asarray(dates, dtype="datetime64[us]")},
    )
    idata["posterior"] = idata.posterior.dataset.isel(date=[2, 0, 1])
    report = export_html(model, tmp_path / "dated-fit.html", idata=idata)

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        page.goto(report.as_uri())
        toggle = page.get_by_role("group", name="Model view")
        before = toggle.get_by_role("button", name="Before fitting")
        after = toggle.get_by_role("button", name="After fitting")
        before.click()
        inspector = open_variable(page, "rate")
        selectors = inspector.get_by_label("date", exact=True)
        selectors.select_option(label="2026-01-02 00:00:00")
        after.click()
        inspector.get_by_text("At one coordinate", exact=True).click()
        expect(selectors.last.locator("option:checked")).to_have_text(
            re.compile(r"^2026-01-02(?:[T ]|$)")
        )
        histogram = inspector.locator(".js-plotly-plot").last
        assert histogram.evaluate("el => el.data[0].x") == [110, 111]
        inspector.get_by_role("checkbox", name="Compare prior and posterior").check()
        traces = histogram.evaluate("""el => el.data.map(trace => ({
          name: trace.name, x: trace.x, y: trace.y,
        }))""")
        assert [trace["name"] for trace in traces] == ["Model prior", "Posterior draws"]
        prior = traces[0]
        assert prior["x"][np.argmax(prior["y"])] == pytest.approx(100.0)
        assert traces[1]["x"] == [110, 111]
        before.click()
        expect(selectors.locator("option:checked")).to_have_text("2026-01-02 00:00:00")
        browser.close()


# The clock moves back in Madrid, so both instants have the same local hour.
_DST_UTC = pd.date_range("2026-10-25T00:00:00Z", periods=2, freq="h")
_DST_MADRID = _DST_UTC.tz_convert("Europe/Madrid")
_NANOSECONDS = pd.to_datetime(["2026-01-02T00:00:00.000000001", "2026-01-02T00:00:00.000000002"])
_INTERVALS = pd.IntervalIndex.from_breaks([0, 5, 20])
_SITE_IDS = [UUID(int=1), UUID(int=2)]


@pytest.mark.parametrize(
    ("instants", "longer_gap"),
    [
        pytest.param(_DST_MADRID, pd.Timedelta(hours=2), id="dst-fold"),
        pytest.param(_NANOSECONDS, pd.Timedelta(nanoseconds=2), id="nanoseconds"),
    ],
)
def test_offline_time_paths_keep_distinct_instants_in_order(tmp_path, instants, longer_gap):
    instants = instants.insert(2, instants[1] + longer_gap)
    with pm.Model(coords={"time": instants}) as model:
        pm.Normal("rate", dims="time")
    prior = xr.Dataset(
        {"rate": (("chain", "draw", "time"), [[[1.0, 2.0, 3.0]]])}, coords={"time": instants}
    )
    report = export_html(
        model,
        tmp_path / "paths.html",
        idata=xr.DataTree.from_dict({"prior": prior, "posterior": prior + 10}),
    )
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True, timezone_id="America/New_York")
        page.goto(report.as_uri())
        toggle = page.get_by_role("group", name="Model view")
        toggle.get_by_role("button", name="Before fitting").click()
        inspector = open_variable(page, "rate")
        chart = inspector.locator(".time-path-plot")

        def assert_path(expected):
            chart.locator(".scatterlayer").wait_for(state="attached")
            assert chart.evaluate("el => el.data[0].y") == expected
            positions = chart.evaluate("el => el.calcdata[0].map(point => point.x)")
            first, second, third = positions
            assert first < second
            assert third - second == pytest.approx(2 * (second - first), rel=1e-12, abs=0)
            if instants.tz is not None:
                milliseconds = [instant.value // 1_000_000 for instant in instants]
                assert positions == milliseconds

        assert_path([1, 2, 3])
        toggle.get_by_role("button", name="After fitting").click()
        assert_path([11, 12, 13])
        browser.close()


@pytest.mark.parametrize(
    ("model_coords", "draw_coords"),
    [
        pytest.param([1, "1"], np.array([1, "1"], dtype=object), id="mixed-int-string"),
        pytest.param([1, 2], [1.0, 2.0], id="int-float"),
        pytest.param(
            [timedelta(days=1), timedelta(days=2)],
            np.array([24, 48], dtype="timedelta64[h]"),
            id="duration",
        ),
        pytest.param(_DST_MADRID, _DST_UTC, id="timezone-index"),
        pytest.param(_DST_MADRID, np.asarray(_DST_UTC, dtype=object), id="timezone-object"),
        pytest.param(_NANOSECONDS, _NANOSECONDS.to_numpy(), id="nanoseconds"),
        pytest.param(_INTERVALS, _INTERVALS, id="interval-index"),
        pytest.param(_SITE_IDS, _SITE_IDS, id="uuid"),
    ],
)
def test_offline_coordinate_identity_in_fitting_views(tmp_path, model_coords, draw_coords):
    with pm.Model(coords={"site": model_coords}) as model:
        pm.Normal("rate", [0.0, 100.0], 1, dims="site")
    posterior = xr.Dataset(
        {"rate": (("chain", "draw", "site"), [[[10.0, 110.0], [11.0, 111.0]]])},
        coords={"site": draw_coords},
    ).isel(site=[1, 0])
    report = export_html(
        model, tmp_path / "coordinate.html", idata=xr.DataTree.from_dict({"posterior": posterior})
    )
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        page.goto(report.as_uri())
        toggle = page.get_by_role("group", name="Model view")
        inspector = open_variable(page, "rate")
        posterior_panel = inspector.locator("section").filter(
            has=page.get_by_role("heading", name="Posterior draws", exact=True)
        )
        chart = posterior_panel.locator(".plot")
        for index, (mean, draws) in enumerate([(0, [10, 11]), (100, [110, 111])]):
            toggle.get_by_role("button", name="Before fitting").click()
            inspector.get_by_label("site", exact=True).select_option(index=index)
            toggle.get_by_role("button", name="After fitting").click()
            coordinate_view = inspector.locator(
                ".plot-disclosure:not([open]) > summary", has_text="At one coordinate"
            )
            if coordinate_view.count():
                coordinate_view.click()
            expect(chart).to_be_visible()
            assert chart.evaluate("el => el.data[0].x") == draws
            inspector.get_by_role("checkbox", name="Compare prior and posterior").check()
            traces = chart.evaluate("el => el.data.map(({name, x, y}) => ({name, x, y}))")
            assert [trace["name"] for trace in traces] == ["Model prior", "Posterior draws"]
            prior, fitted = traces
            assert prior["x"][np.argmax(prior["y"])] == pytest.approx(mean)
            assert fitted["x"] == draws
        browser.close()


@pytest.mark.parametrize("model_date_type", [date, datetime], ids=["date", "midnight-datetime"])
def test_offline_predictive_only_matches_dated_rows(tmp_path, model_date_type):
    days = [model_date_type(2026, 1, day) for day in (1, 2, 3)]
    with pm.Model(coords={"day": days}) as model:
        x = pm.Data("x", [-1.0, 0.0, 1.0], dims="day")
        slope = pm.Normal("slope")
        pm.Normal("y", slope * x, 1, observed=[1.0, 2.0, 3.0], dims="day")
    idata = az.from_dict(
        {
            "posterior_predictive": {"y": np.array([[[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]]])},
            "constant_data": {"x": np.array([-1.0, 0.0, 1.0])},
        },
        coords={"day": np.asarray(days, dtype="datetime64[us]")},
        dims={"x": ["day"], "y": ["day"]},
    )
    report = export_html(model, tmp_path / "predictive.html", idata=idata, include_predictive=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        page.goto(report.as_uri())
        toggle = page.get_by_role("group", name="Model view")
        expect(toggle.get_by_role("button", name="After fitting")).to_have_attribute(
            "aria-pressed", "true"
        )
        inspector = open_variable(page, "y")
        inspector.get_by_text("Open relationship plot", exact=True).click()
        inspector.get_by_label("Predictive outcomes").select_option(label="Posterior predictive")
        plot = inspector.locator(".relationship-plot")
        assert plot.evaluate("el => [el.data[0].x, el.data[0].y]") == [[-1, 0, 1], [1.5, 2.5, 3.5]]
        browser.close()


@pytest.mark.parametrize(
    ("model_labels", "saved_labels"),
    [
        pytest.param([1, 2], ["1", "2"], id="different-types"),
        pytest.param(None, [3, 1], id="incomplete-ordinals"),
        pytest.param(["A", "A"], ["A", "A"], id="ambiguous-model-label"),
    ],
)
def test_offline_fitting_explains_unmatched_coordinate(tmp_path, model_labels, saved_labels):
    with pm.Model() as model:
        model.add_coord("site", values=model_labels, length=2)
        pm.Normal("rate", [0.0, 100.0], 1, dims="site")
    idata = az.from_dict(
        {"posterior": {"rate": np.array([[[10.0, 110.0], [11.0, 111.0]]])}},
        coords={"site": saved_labels},
        dims={"rate": ["site"]},
    )
    report = export_html(model, tmp_path / "unmatched.html", idata=idata)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        page.goto(report.as_uri())
        toggle = page.get_by_role("group", name="Model view")
        toggle.get_by_role("button", name="Before fitting").click()
        inspector = open_variable(page, "rate")
        inspector.get_by_label("site", exact=True).select_option(index=1)
        toggle.get_by_role("button", name="After fitting").click()
        posterior = inspector.locator("section").filter(
            has=page.get_by_role("heading", name="Posterior draws", exact=True)
        )
        expect(posterior.get_by_role("status")).to_contain_text(
            "selected coordinate is unavailable"
        )
        expect(posterior.locator(".plot")).to_be_hidden()
        posterior.get_by_label("site", exact=True).select_option(index=1)
        assert posterior.locator(".plot").evaluate("el => el.data[0].x") == [110, 111]
        posterior.get_by_role("checkbox", name="Compare prior and posterior").check()
        expect(posterior.get_by_role("status")).to_contain_text("needed at this coordinate")
        expect(posterior.locator(".plot")).to_be_hidden()
        browser.close()


def test_resetting_another_node_override_preserves_open_comparison(tmp_path):
    with pm.Model() as model:
        pm.Normal("intercept")
        pm.Normal("slope")
    idata = az.from_dict(
        {"posterior": {"intercept": np.array([[2.0, 3.0]]), "slope": np.array([[4.0, 5.0]])}}
    )
    report = export_html(model, tmp_path / "reset-override.html", idata=idata)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        page.goto(report.as_uri())
        intercept = open_variable(page, "intercept")
        intercept.get_by_role("button", name="Before fitting").click()
        expect(page.locator("#view-exceptions")).to_have_text("1 override")

        slope = open_variable(page, "slope")
        comparison = slope.get_by_role("checkbox", name="Compare prior and posterior")
        comparison.check()
        plot = (
            slope.locator("section")
            .filter(has=page.get_by_role("heading", name="Posterior draws", exact=True))
            .locator(".plot")
        )
        trace_names = "el => el.data.map(trace => trace.name)"
        assert plot.evaluate(trace_names) == ["Model prior", "Posterior draws"]

        local_after = slope.get_by_role("button", name="After fitting")
        local_after.click()
        expect(local_after).to_have_attribute("aria-pressed", "true")
        expect(comparison).to_be_checked()

        model_view = page.get_by_role("group", name="Model view")
        model_view.get_by_role("button", name="After fitting").click()
        expect(page.locator("#view-exceptions")).to_be_hidden()
        expect(slope.get_by_role("button", name="Follow graph")).to_have_attribute(
            "aria-pressed", "true"
        )
        expect(comparison).to_be_checked()
        assert plot.evaluate(trace_names) == ["Model prior", "Posterior draws"]
        browser.close()


def test_offline_preview_labels_keep_dimensions_and_distinguish_close_ticks(tmp_path):
    with pm.Model(coords={"county": ["A", "B", "C"], "feature": ["x", "y"]}) as model:
        pm.Normal("coef", mu=[0.0, 2.0], dims=("county", "feature"))
        pm.Normal("concentrated", mu=1000.0, sigma=0.01)
        county = pm.Data("planned_county", [0, 0, 1])
        alpha = pm.Normal("alpha", dims="county")
        pm.Deterministic("planned_mean", alpha[county])

    report = export_html(model, tmp_path / "previews.html")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(
            offline=True, locale="en-US", viewport={"width": 1280, "height": 900}
        )
        page.add_init_script("""(() => {
          window.previewLabels = new Set();
          const fillText = CanvasRenderingContext2D.prototype.fillText;
          CanvasRenderingContext2D.prototype.fillText = function (text, ...args) {
            if (this.canvas.classList.contains("graph-previews")) window.previewLabels.add(text);
            return fillText.call(this, text, ...args);
          };
        })();""")
        page.goto(report.as_uri())
        expect(page.locator(".graph-previews")).to_be_visible()
        labels = page.evaluate("Array.from(window.previewLabels)")
        assert "county × 3 · feature × 2" in labels
        assert "feature=x (1 of 2)" in labels
        assert "Rows per group" in labels
        assert "999.9742" in labels
        assert "1,000.026" in labels
        browser.close()


def test_offline_layered_layout(tmp_path):
    with pm.Model() as model:
        root = pm.Normal("root")
        middle = pm.Deterministic("middle", root * 2)
        end = pm.Deterministic("end", middle + root)
        pm.Normal("outcome", mu=end, observed=[0.0, 1.0])
        pm.Normal("disconnected")

    report = export_html(model, tmp_path / "layout.html")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True, viewport={"width": 1280, "height": 900})
        page.goto(report.as_uri())
        graph = page.locator("#graph")
        previews = graph.locator(".graph-previews")
        expect(previews).to_be_visible()
        assert previews.evaluate("""canvas => {
          const ctx = canvas.getContext("2d");
          return ctx.getImageData(0, 0, canvas.width, canvas.height).data.some(
            (value, i) => i % 4 === 3 && value > 0
          );
        }""")
        snapshot = """el => {
          const cy = el._cyreg.cy;
          return {
            positions: Object.fromEntries(cy.nodes().map(n => [n.data("label"), n.position()])),
            edges: cy.edges().map(e => [e.source().data("label"), e.target().data("label"),
                                       e.style("target-arrow-shape")]),
          };
        }"""
        initial = graph.evaluate(snapshot)
        graph.evaluate("el => { el._cyreg.cy.zoom(0.5); }")
        expect(previews).to_be_hidden()
        page.get_by_role("button", name="Fit graph").click()
        expect(previews).to_be_visible()
        assert graph.evaluate(snapshot) == initial
        assert {tuple(edge) for edge in initial["edges"]} == {
            ("root", "middle", "triangle"),
            ("root", "end", "triangle"),
            ("middle", "end", "triangle"),
            ("end", "outcome", "triangle"),
        }
        assert all(
            initial["positions"][a]["y"] < initial["positions"][b]["y"]
            for a, b, _ in initial["edges"]
        )
        page.reload()
        assert graph.evaluate(snapshot) == initial

        edge = """el => {
          const edge = el._cyreg.cy.edges().filter(e =>
            e.source().data("label") === "root" && e.target().data("label") === "end")[0];
          return { source: edge.sourceEndpoint(), target: edge.targetEndpoint(),
                   bends: edge.segmentPoints() ?? [] };
        }"""
        routed = graph.evaluate(edge)
        assert routed["bends"]
        end_position = graph.evaluate(
            """el => el._cyreg.cy.nodes()
               .filter(n => n.data("label") === "end")[0].renderedPosition()"""
        )
        bounds = graph.bounding_box()
        x, y = bounds["x"] + end_position["x"], bounds["y"] + end_position["y"]
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x + 75, y, steps=8)
        page.mouse.up()
        moved = graph.evaluate(snapshot)
        assert moved["positions"]["end"]["x"] > initial["positions"]["end"]["x"]
        rerouted = graph.evaluate(edge)
        assert rerouted["target"] != routed["target"]
        assert not rerouted["bends"]
        graph.click(position={"x": end_position["x"] + 75, "y": end_position["y"]})
        inspector = page.get_by_role("dialog", name="end", exact=True)
        expect(inspector).to_be_visible()
        inspector.get_by_role("button", name="Close", exact=True).click()
        page.get_by_role("button", name="Zoom in").click()
        page.get_by_role("button", name="Fit graph").click()
        assert graph.evaluate(snapshot) == moved
        assert_graph_fits(graph)
        browser.close()


def test_offline_staggered_layout_matches_exported_geometry(tmp_path):
    with pm.Model() as model:
        z = pm.Normal("z")
        x = pm.Normal("x")
        w = pm.Normal("w")
        first = pm.Deterministic("positive", z + x + w)
        second = pm.Deterministic("signed", z - x - w)
        pm.Deterministic("combined", first - second)
    report = export_html(model, tmp_path / "layout.html")
    repeated = export_html(model, tmp_path / "repeat.html")

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True, viewport={"width": 1280, "height": 900})
        page.goto(report.as_uri())
        payload = json.loads(page.locator("#model-data").text_content())
        layout = payload["layout"]
        assert len(payload["edges"]) == 8
        assert any(layout["routes"])
        rendered = page.locator("#graph").evaluate("""element => {
          const cy = element._cyreg.cy;
          return {
            positions: Object.fromEntries(cy.nodes().map(node => [node.id(), node.position()])),
            paths: cy.edges().map(edge => [
              edge.sourceEndpoint(), ...(edge.segmentPoints() ?? []), edge.targetEndpoint(),
            ]),
          };
        }""")
        assert rendered["positions"] == layout["positions"]

        context = Context()
        context.eval(_layout_script())
        context.set("payload", json.dumps(payload))
        expected = json.loads(
            context.eval("""
          const {nodes, edges, layout} = JSON.parse(payload);
          const graph = cytoscape({
            headless: true, styleEnabled: true, style: graphStyle,
            layout: {name: "preset", fit: false}, elements: graphElements(nodes, edges),
          });
          const geometry = measureGraph(graph, layout);
          JSON.stringify({paths: geometry.paths, score: graphScore(edges, layout, geometry)});
        """)
        )
        assert expected["score"][:4] == [0, 0, 0, 0]
        for drawn, measured in zip(rendered["paths"], expected["paths"], strict=True):
            for drawn_point, measured_point in zip(drawn, measured, strict=True):
                assert drawn_point == pytest.approx(measured_point, abs=1e-6)

        page.goto(repeated.as_uri())
        assert json.loads(page.locator("#model-data").text_content())["layout"] == layout
        browser.close()


@pytest.mark.parametrize(
    ("chain_length", "width", "height"),
    [
        pytest.param(0, 1280, 900, id="shared_branches"),
        pytest.param(300, 844, 390, id="short_viewport"),
        pytest.param(600, 1280, 900, id="deep_chain"),
    ],
)
def test_offline_layout_recovers_from_unusable_candidates(tmp_path, chain_length, width, height):
    with pm.Model() as model:
        if chain_length:
            chain = [pm.Normal("step_0")]
            for i in range(1, chain_length):
                chain.append(pm.Normal(f"step_{i}", mu=chain[-1]))
            expected_edges = {(a.name, b.name) for a, b in pairwise(chain)}
        else:
            roots = [pm.Normal(f"weight_{i}") for i in range(6)]
            branches = [pm.Normal(name, mu=sum(roots), observed=0) for name in ("left", "right")]
            expected_edges = {(root.name, branch.name) for root in roots for branch in branches}

    filename = f"chain_{chain_length}.html" if chain_length else "shared_branches.html"
    report = export_html(model, tmp_path / filename)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True, viewport={"width": width, "height": height})
        page.goto(report.as_uri())
        graph = page.locator("#graph")
        assert_graph_fits(graph)
        page.get_by_role("button", name="Zoom in").click()
        page.get_by_role("button", name="Fit graph").click()
        assert_graph_fits(graph)
        edges = graph.evaluate("""element => {
          const cy = element._cyreg.cy;
          return cy.edges().map(edge => {
            const points = [edge.sourceEndpoint(), ...(edge.segmentPoints() ?? []),
                            edge.targetEndpoint()];
            if (points.some(point => !Number.isFinite(point?.x) || !Number.isFinite(point?.y))) {
              throw new Error("Missing edge " + edge.id());
            }
            return [edge.source().data("label"), edge.target().data("label")];
          });
        }""")
        assert len(edges) == len(expected_edges)
        assert {tuple(edge) for edge in edges} == expected_edges
        browser.close()


def test_offline_review_views(tmp_path):
    with pm.Model(coords={"county": ["north", "south"], "feature": ["length", "width"]}) as model:
        county = pm.Data("county_idx", [0, 0, 1])
        alpha = pm.Normal("alpha", [0.0, 50.0], dims="county")
        pm.Normal("coefficient", dims="feature")
        pm.Normal("y", mu=alpha[county], observed=[1.0, 2.0, 3.0])
        x = pm.Data("x", [0.0, 1.0, 2.0])
        pm.Binomial("wins", 10, pm.math.sigmoid(x), observed=[5, 7, 9])
        years = np.arange(2000, 2006)
        switch = pm.DiscreteUniform("switch", lower=2000, upper=2005)
        early = pm.Exponential("early", 1)
        late = pm.Exponential("late", 1)
        rate = pm.math.switch(switch >= years, early, late)
        pm.Poisson("survey", rate[years % 2 == 0], observed=[0, 1, 2])

    draws = az.from_dict(
        {
            "posterior": {
                "alpha": np.array([[[1.0, 2.0], [1.5, 2.5]]]),
                "coefficient": np.array([[[0, 1], [1, 2]]]),
            }
        },
        coords={"county": ["north", "south"], "feature": ["length", "width"]},
        dims={"alpha": ["county"], "coefficient": ["feature"]},
    )
    report = export_html(model, tmp_path / "review.html", idata=draws, include_observed_points=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        errors = []
        requests = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("request", lambda request: requests.append(request.url))
        page.goto(report.as_uri())
        inspector = open_variable(page, "county_idx")
        expect(inspector.locator(".group-counts li span")).to_have_text(["2", "1"])
        inspector.get_by_role("button", name="south", exact=True).click()
        page.keyboard.press("Escape")
        inspector = open_variable(page, "alpha")
        coordinates = inspector.get_by_role("combobox", name="county", exact=True)
        expect(coordinates.locator("option:checked")).to_have_text(["south", "south"])
        forest = inspector.locator(".forest-plot")
        expect(forest.locator(".point")).to_have_count(2)
        assert page.evaluate("""() => {
          const node = model.nodes.find(node => node.name === "alpha");
          return [node.card.lines.at(-1), activeCard(node).lines.at(-1), activeCard(node).kind];
        }""") == ["county=north (1 of 2)", "county × 2", "forest"]
        view = page.get_by_role("group", name="Model view")
        view.get_by_role("button", name="Before fitting").click()
        expect(coordinates.locator("option:checked")).to_have_text("south")
        coordinates.select_option(label="north")
        view.get_by_role("button", name="After fitting").click()
        expect(coordinates.locator("option:checked")).to_have_text(["north", "north"])
        draws_plot = inspector.locator(".js-plotly-plot").last
        assert draws_plot.evaluate("el => el.data[0].x") == [1, 1.5]
        coordinates.last.select_option(label="south")
        expect(coordinates.locator("option:checked")).to_have_text(["south", "south"])
        assert draws_plot.evaluate("el => el.data[0].x") == [2, 2.5]
        page.keyboard.press("Escape")

        inspector = open_variable(page, "coefficient")
        expect(inspector.locator(".forest-plot")).to_have_count(0)
        inspector.get_by_text("Open forest plot").click()
        expect(inspector.locator(".forest-plot .point")).to_have_count(2)
        page.keyboard.press("Escape")

        inspector = open_variable(page, "wins")
        inspector.get_by_text("Open relationship plot").click()
        inspector.get_by_role("combobox", name="Observed points").select_option(label="Shown")
        plot = inspector.locator(".relationship-plot")
        expect(plot.locator(".legend")).to_contain_text("Observed proportions")
        assert plot.evaluate("el => el.data.at(-1).y") == [0.5, 0.7, 0.9]
        page.keyboard.press("Escape")

        inspector = open_variable(page, "survey")
        ordered = inspector.locator(".ordered-observation-plot")
        expect(ordered.locator(".scatterlayer")).to_be_visible()
        assert ordered.evaluate("el => el.data[0].x") == [2000, 2002, 2004]
        expect(inspector.get_by_text("Missing observations at")).to_have_count(0)
        assert requests == [report.as_uri()]
        assert not errors, errors
        browser.close()


def test_offline_group_counts_only_share_selection_with_matching_relationships(tmp_path):
    with pm.Model(coords={"site": ["East", "West"]}) as model:
        site = pm.Data("site_idx", [1, 0, 1])
        afternoon = pm.Data("afternoon", [0, 0, 1])
        baseline = pm.Normal("baseline", dims="site")
        adjustments = pm.Normal("adjustments", shape=(2, 2))
        pm.Deterministic("site_wait", baseline[site] + afternoon)
        pm.Deterministic("other_wait", adjustments[site, 0] + afternoon)
    idata = az.from_dict(
        {
            "posterior": {
                "baseline": np.array([[[4.0, 8.0]]]),
                "adjustments": np.array([[[[2.0, 3.0], [5.0, 6.0]]]]),
            }
        },
        coords={name: list(labels) for name, labels in model.coords.items() if labels is not None},
        dims={"baseline": ["site"]},
    )
    report = export_html(model, tmp_path / "groups.html", idata=idata)

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        page.goto(report.as_uri())
        groups = open_variable(page, "site_idx")
        expect(groups.locator(".group-counts li")).to_have_text(["East1", "West2"])
        groups.get_by_role("button", name="West").click()
        page.keyboard.press("Escape")

        named = open_variable(page, "site_wait")
        named.get_by_text("Open relationship plot", exact=True).click()
        expect(
            named.get_by_role("combobox", name="site_idx").locator("option:checked")
        ).to_have_text("West")
        page.keyboard.press("Escape")

        unnamed = open_variable(page, "other_wait")
        unnamed.get_by_text("Open relationship plot", exact=True).click()
        selector = unnamed.get_by_role("combobox", name="site_idx")
        expect(selector.locator("option:checked")).to_have_text("0")
        selector.select_option(label="1")
        page.keyboard.press("Escape")

        groups = open_variable(page, "site_idx")
        groups.get_by_role("button", name="East").click()
        page.keyboard.press("Escape")
        unnamed = open_variable(page, "other_wait")
        expect(
            unnamed.get_by_role("combobox", name="site_idx").locator("option:checked")
        ).to_have_text("1")
        browser.close()


def test_offline_large_forest_keeps_axis_and_group_in_sync(tmp_path):
    counties = [f"County {index:02}" for index in range(85)]
    with pm.Model(coords={"county": counties}) as model:
        county = pm.Data("county_idx", np.repeat(np.arange(len(counties)), 2))
        floor = pm.Data("floor", np.tile([0, 1], len(counties)))
        alpha = pm.Normal("alpha", dims="county")
        scale = pm.HalfNormal("scale", dims="county")
        pm.Normal("y", mu=alpha[county] + floor, sigma=scale[county], observed=np.ones(170))
    samples = np.stack([np.arange(85), np.arange(85) + 1.0])[None, ...]
    idata = az.from_dict(
        {"posterior": {"alpha": samples, "scale": samples + 1.0}},
        coords={"county": counties[::-1]},
        dims={"alpha": ["county"], "scale": ["county"]},
    )
    report = export_html(model, tmp_path / "counties.html", idata=idata)

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True, viewport={"width": 1280, "height": 900})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(report.as_uri())
        alpha = open_variable(page, "alpha")
        expect(alpha.get_by_role("combobox", name="county")).to_have_value("84")
        chart = alpha.locator(".forest-plot")
        expect(chart.locator(".ytick").first).to_have_text("County 00")
        assert chart.evaluate("el => el.data[1].marker.color.indexOf('#aa4100')") == 0
        axis_tick = chart.locator(".xtick").first
        tick_before_scroll = axis_tick.bounding_box()
        assert tick_before_scroll is not None
        ticks = chart.locator(".xtick").all_text_contents()

        viewport = alpha.get_by_role("region", name="Forest plot rows")
        viewport.evaluate("el => { el.scrollTop = el.scrollHeight; }")
        expect(chart.locator(".ytick").last).to_have_text("County 84")
        assert chart.locator(".xtick").all_text_contents() == ticks
        assert axis_tick.bounding_box() == tick_before_scroll
        point = chart.locator(".point").last.bounding_box()
        assert point is not None
        page.mouse.click(point["x"] + point["width"] / 2, point["y"] + point["height"] / 2)
        expect(alpha.get_by_role("combobox", name="county")).to_have_value("0")
        page.keyboard.press("Escape")

        scale = open_variable(page, "scale")
        expect(scale.locator(".forest-plot")).to_be_visible()
        expect(scale.get_by_role("combobox", name="county")).to_have_value("0")
        page.keyboard.press("Escape")
        groups = open_variable(page, "county_idx")
        expect(groups.get_by_role("button", name="County 84")).to_have_attribute(
            "aria-pressed", "true"
        )
        page.keyboard.press("Escape")
        likelihood = open_variable(page, "y")
        likelihood.get_by_text("Open relationship plot", exact=True).click()
        expect(likelihood.get_by_role("combobox", name="county_idx")).to_have_value("84")
        assert not errors, errors
        browser.close()


def test_offline_wheel_report(tmp_path, hierarchical_model, probability_name):
    observations = 100_000
    small = export_html(hierarchical_model(), tmp_path / "small.html")
    isolated = tmp_path / "isolated"
    isolated.mkdir()
    model = hierarchical_model(repeats=observations // 5)
    draws = az.from_dict(
        {"posterior": {"offset": np.array([[[1.0, 3.0], [2.0, 4.0]]])}},
        coords={"group": list(model.coords["group"])},
        dims={"offset": ["group"]},
    )
    report = export_html(model, isolated / "report.html", idata=draws)
    report_bytes = report.stat().st_size
    # The report embeds summaries rather than serializing 100,000 values.
    assert report_bytes - small.stat().st_size < 4096

    requests = []
    errors = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(
            offline=True, locale="en-US", viewport={"width": 1280, "height": 900}
        )
        page.on("request", lambda request: requests.append(request.url))
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on(
            "console",
            lambda message: errors.append(message.text) if message.type == "error" else None,
        )
        page.goto(report.as_uri())
        assert not page.evaluate("navigator.onLine")
        expect(page).to_have_title(f"{model.name or 'PyMC model'} · Prior Glass")
        graph = page.locator("#graph")
        expect(graph.locator("canvas").first).to_be_visible()
        duration = page.evaluate("performance.getEntriesByType('navigation')[0].loadEventEnd")
        print(
            f"Offline report with {observations:,} observations: "
            f"{report_bytes:,} bytes, {duration:.0f} ms to load"
        )

        position = graph.evaluate(
            """element => element._cyreg.cy.nodes()
                .filter(node => node.data("label") === "observed")[0].renderedPosition()"""
        )
        graph.click(position=position)
        inspector = page.get_by_role("dialog", name="observed")
        expect(inspector.get_by_role("heading", level=3).first).to_have_text("Observed data")
        expect(inspector.locator(".barlayer .point")).to_have_count(2)
        expect(inspector.locator(".summary-stats dd").first).to_have_text("100,000")
        assert inspector.locator(".plot").evaluate("el => Array.from(el.data[0].y)") == [
            40_000,
            60_000,
        ]
        expect(inspector.locator("math")).to_have_text(f"observed∼Bernoulli(p={probability_name})")
        page.keyboard.press("Escape")
        expect(inspector).to_be_hidden()
        expect(graph).to_be_focused()

        variables = page.get_by_role("button", name="Variables", exact=True)
        variables.focus()
        page.keyboard.press("Enter")
        search = page.get_by_role("searchbox", name="Filter variables")
        expect(search).to_be_focused()
        page.keyboard.type(probability_name)
        results = page.get_by_role("navigation", name="Model variables").get_by_role("button")
        expect(results).to_have_count(1)
        page.keyboard.press("Tab")
        expect(results.first).to_be_focused()
        page.keyboard.press("Enter")
        inspector = page.get_by_role("dialog", name=probability_name)
        expect(inspector.locator("math")).to_have_text(
            f"{probability_name}=sigmoid(offset[group_index])"
        )
        expect(inspector.get_by_role("button", name="Close")).to_be_focused()
        plain = inspector.get_by_text("Plain text", exact=True)
        expect(inspector.locator("code")).to_be_hidden()
        plain.focus()
        page.keyboard.press("Enter")
        expect(inspector.locator("code")).to_have_text(
            f"{probability_name} = sigmoid(offset[group_index])"
        )
        expect(inspector.locator("code")).to_be_visible()
        assert page.locator("img").count() == 0
        page.keyboard.press("Escape")
        expect(inspector).to_be_hidden()
        expect(variables).to_be_focused()

        variables.click()
        search.fill("offset")
        results.get_by_text("offset", exact=True).click()
        inspector = page.get_by_role("dialog", name="offset")
        groups = inspector.get_by_role("combobox", name="group")
        expect(groups.locator("option")).to_have_text(["north", "<south>"])
        groups.select_option(label="<south>")
        expect(inspector.get_by_role("status")).to_have_text("2 of 2 draws shown")
        histogram = inspector.locator("section").filter(
            has=page.get_by_role("heading", name="Posterior draws", exact=True)
        )
        assert histogram.locator(".plot").evaluate("el => Array.from(el.data[0].x)") == [3, 4]
        assert inspector.locator(".forest-plot").evaluate("el => el.data[1].marker.color") == [
            "#005fcc",
            "#aa4100",
        ]
        page.keyboard.press("Escape")
        inspector = open_variable(page, "regularizer")
        expect(
            inspector.get_by_role("heading", name="Log-probability contribution")
        ).to_be_visible()
        expect(inspector.locator("math msup")).to_have_text("offset2")
        page.keyboard.press("Escape")
        inspector = open_variable(page, "reshaped")
        expect(inspector.get_by_text("Unsupported operation: Reshape.")).to_be_visible()

        assert requests == [report.as_uri()]
        assert not errors, errors
        browser.close()


def test_offline_math_layout_and_fallback(tmp_path):
    long_name = "predictor_" + "abcdefgh" * 25
    with pm.Model() as model:
        x = pm.Data(long_name, [[1.0, 2.0], [3.0, 4.0]])
        alpha = pm.Normal("alpha")
        other_alpha = pm.Normal("α")
        beta = pm.Normal("beta", shape=2)
        linear = pm.Deterministic("mu", alpha + x @ beta)
        pm.Deterministic("fraction", (alpha + other_alpha) ** 2 / (linear + 1))
        pm.Deterministic("typed_sum", linear.sum(axis=0, dtype="int64"))
        rates = [
            pm.Normal(f"{season}_baseline_rate", shape=2)
            for season in ("spring", "summer", "autumn", "winter")
        ]
        summed_rates = rates[0][0] + rates[1][1] + rates[2][0] + rates[3][1]
        total = pm.Deterministic("total", summed_rates)
        pm.Potential("penalty", (total - rates[0][1]) ** 2 / 2 + (rates[2][0] + rates[3][1]))
        pm.Normal("wide", mu=summed_rates, sigma=2)
        pm.Normal("y", mu=linear, sigma=1, observed=[1.0, 2.0])
    report = export_html(model, tmp_path / "math.html")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True, viewport={"width": 390, "height": 844})
        page.goto(report.as_uri())
        inspector = open_variable(page, "fraction")
        fraction = inspector.locator("math mfrac")
        expect(fraction).to_be_visible()
        expect(fraction.locator("msup > mrow")).to_have_text("(alpha+α)")
        expect(fraction.locator(":scope > mrow")).to_have_text("μ+1")
        page.keyboard.press("Escape")

        inspector = open_variable(page, "typed_sum")
        expect(inspector.locator("math")).to_have_text('typed_sum=sum(μ,axis=(0,),dtype="int64")')
        page.keyboard.press("Escape")
        for name in ("total", "penalty"):
            inspector = open_variable(page, name)
            equation = inspector.get_by_role("region", name="Equation")
            expect(equation.locator(".equation-lines > mtr").nth(1)).to_be_visible()
            assert equation.evaluate("el => el.scrollWidth === el.clientWidth")
            if name == "total":
                expect(equation.locator("math")).to_have_text(
                    "total=((spring_baseline_rate[0]+summer_baseline_rate[1])"
                    "+autumn_baseline_rate[0])+winter_baseline_rate[1]"
                )
            else:
                expect(equation.locator("math mfrac msup")).to_have_text(
                    "(total−spring_baseline_rate[1])2"
                )
                expect(equation.locator("math")).to_contain_text(
                    "+(autumn_baseline_rate[0]+winter_baseline_rate[1])"
                )
            page.keyboard.press("Escape")

        inspector = open_variable(page, "wide")
        equation = inspector.get_by_role("region", name="Equation")
        lines = equation.locator(".equation-lines > mtr")
        expect(lines.first).to_have_text("wide∼Normal(μ,σ)")
        expect(lines.nth(1)).to_contain_text("μ=")
        expect(lines.last).to_have_text("σ=2")
        assert equation.evaluate("el => el.scrollWidth === el.clientWidth")
        page.keyboard.press("Escape")

        inspector = open_variable(page, "mu")
        expect(inspector.locator("math")).to_have_text(f"μ=alpha+{long_name}×β")
        expect(
            inspector.get_by_text(
                "This plot needs matched draws for alpha and beta. "
                "Supply prior or posterior draws whose dimensions and coordinates "
                "identify the model inputs."
            )
        ).to_be_visible()
        viewport = inspector.get_by_role("region", name="Equation")
        assert viewport.evaluate("el => el.scrollWidth > el.clientWidth")
        assert inspector.evaluate("el => el.scrollWidth === el.clientWidth")
        close = inspector.get_by_role("button", name="Close")
        expect(close).to_be_focused()
        page.keyboard.press("Tab")
        expect(viewport).to_be_focused()
        page.keyboard.press("ArrowRight")
        page.wait_for_function("() => document.activeElement.scrollLeft > 0")
        page.keyboard.press("Tab")
        plain = inspector.get_by_text("Plain text", exact=True)
        expect(plain).to_be_focused()
        page.keyboard.press("Enter")
        expect(inspector.locator(".equation-text code")).to_have_text(
            f"mu = alpha + {long_name} @ beta"
        )
        expect(close).to_be_in_viewport()
        close.press("Enter")
        expect(inspector).to_be_hidden()
        inspector = open_variable(page, "y")
        expect(inspector.locator("math")).to_have_text("y∼Normal(μ=μ,σ=1)")

        fallback = browser.new_page(offline=True)
        fallback.add_init_script("window.MathMLElement = undefined")
        fallback.goto(report.as_uri())
        inspector = open_variable(fallback, "mu")
        expect(inspector.locator("code")).to_be_visible()
        expect(inspector.locator("code")).to_have_text(f"mu = alpha + {long_name} @ beta")
        browser.close()


def test_offline_random_walk_distribution_before_sampling(tmp_path):
    with pm.Model(coords={"time": range(6)}) as model:
        step_size = pm.Exponential("step_size", 10)
        pm.GaussianRandomWalk(
            "volatility", sigma=step_size, dims="time", init_dist=pm.Normal.dist(0, 100)
        )
        pm.RandomWalk(
            "scaled_walk",
            dims="time",
            init_dist=pm.Normal.dist(0, 1),
            innovation_dist=pm.Exponential.dist(scale=0.25),
        )

    report = export_html(model, tmp_path / "volatility.html")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        page.goto(report.as_uri())
        inspector = open_variable(page, "volatility")
        distribution = inspector.locator("section").filter(has_text="Model distribution")
        equation = distribution.locator("math")
        expect(equation).to_be_visible()
        expect(equation).to_contain_text("volatility∼RandomWalk(")
        expect(equation).to_contain_text("Initial value=Normal(μ=0,σ=100)")
        expect(equation).to_contain_text("Increment=Normal(μ=0.0,σ=step_size)")
        expect(equation).to_contain_text("Length=6")
        distribution.get_by_text("Plain text", exact=True).click()
        plain = distribution.locator("code")
        expect(plain).to_be_visible()
        expect(plain).to_have_text(
            "volatility ~ RandomWalk(Initial value=Normal(mu=0, sigma=100), "
            "Increment=Normal(mu=0.0, sigma=step_size), Length=6)"
        )
        page.keyboard.press("Escape")

        inspector = open_variable(page, "scaled_walk")
        distribution = inspector.locator("section").filter(has_text="Model distribution")
        expect(distribution.locator("math")).to_contain_text("Increment=Exponential(scale=0.25)")
        distribution.get_by_text("Plain text", exact=True).click()
        expect(distribution.locator("code")).to_contain_text("Increment=Exponential(scale=0.25)")
        browser.close()


def test_offline_relationship_plots(tmp_path):
    with pm.Model(coords={"group": ["north", "south"]}) as grouped:
        x = pm.Data("x", [-2.0, 0.0, 2.0])
        group = pm.Data("group_index", [0, 1, 1])
        intercept = pm.Normal("intercept", dims="group")
        slope = pm.Normal("slope")
        p = pm.Deterministic("probability", pm.math.sigmoid(intercept[group] + slope * x))
        pm.Bernoulli("observed", p=p, observed=[0, 0, 1])
    draws = az.from_dict(
        {
            "posterior": {"intercept": np.array([[[0.0, 1.0]]]), "slope": np.array([[1.0]])},
            "prior": {"intercept": np.array([[[2.0, -1.0]]]), "slope": np.array([[-2.0]])},
            "posterior_predictive": {"observed": np.array([[[0, 0, 1]]])},
            "constant_data": {"x": np.array([-2.0, 0.0, 2.0]), "group_index": np.array([0, 1, 1])},
        },
        coords={"group": ["north", "south"]},
        dims={"intercept": ["group"]},
    )
    lines = export_html(grouped, tmp_path / "curves.html", idata=draws, include_predictive=True)
    with pm.Model(coords={"feature": ["length", "width"]}) as matrix:
        x = pm.Data("features", [[1.0, 2.0], [5.0, 6.0]], dims=(None, "feature"))
        beta = pm.Normal("beta", dims="feature")
        alpha = pm.Normal("alpha")
        pm.Deterministic("mu", alpha + x @ beta)
    draws = az.from_dict(
        {
            "posterior": {
                "beta": np.array([[[1.0, 2.0], [3.0, 4.0]]]),
                "alpha": np.array([[1.0, 2.0]]),
            }
        },
        coords={"feature": ["length", "width"]},
        dims={"beta": ["feature"]},
    )
    surface = export_html(matrix, tmp_path / "surfaces.html", idata=draws)
    assert surface.stat().st_size > lines.stat().st_size

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            args=[
                "--use-gl=angle",
                "--use-angle=swiftshader",
                "--enable-unsafe-swiftshader",
            ]
        )
        requests = []
        errors = []
        for report, target in ((lines, "probability"), (surface, "mu")):
            requests.clear()
            errors.clear()
            page = browser.new_page(offline=True, viewport={"width": 1280, "height": 900})
            page.on("request", lambda request: requests.append(request.url))
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on(
                "console",
                lambda msg: errors.append(msg.text) if msg.type == "error" else None,
            )
            page.goto(report.as_uri())
            duration = page.evaluate("performance.getEntriesByType('navigation')[0].loadEventEnd")
            print(f"{report.name}: {report.stat().st_size:,} bytes, {duration:.0f} ms to load")
            inspector = open_variable(page, target)
            inspector.get_by_text("Open relationship plot", exact=True).click()
            plot = inspector.locator(".relationship-plot")
            expect(plot).to_have_class(re.compile("js-plotly-plot"))
            if report == lines:
                status = inspector.get_by_role("status").filter(has_text="functions")
                expect(status).to_have_text("Posterior functions · 1 of 1 draws retained")
                first = plot.evaluate("el => el.data[0].y[40]")
                inspector.get_by_role("combobox", name="group_index").select_option(label="south")
                assert first == 0.5
                assert plot.evaluate("el => el.data[0].y[40]") > first
                inspector.get_by_role("combobox", name="Outcome scale").select_option(
                    label="Shared across layers"
                )
                ranges = plot.evaluate("el => [el.layout.xaxis.range, el.layout.yaxis.range]")
                inspector.get_by_role("combobox", name="Function source").select_option(
                    label="Prior functions"
                )
                expect(status).to_have_text("Prior functions · 1 of 1 draws retained")
                assert (
                    plot.evaluate("el => [el.layout.xaxis.range, el.layout.yaxis.range]") == ranges
                )
                expand = inspector.get_by_role("button", name="Expand plot")
                original_width = inspector.bounding_box()["width"]
                expand.click()
                expect(inspector.get_by_role("button", name="Shrink plot")).to_have_attribute(
                    "aria-expanded", "true"
                )
                assert inspector.bounding_box()["width"] > original_width
                page.keyboard.press("Escape")
                outcomes = open_variable(page, "observed")
                outcomes.get_by_text("Open relationship plot", exact=True).click()
                expect(outcomes.get_by_role("combobox", name="group_index")).to_have_value("1")
                outcomes.get_by_role("combobox", name="Predictive outcomes").select_option(
                    label="Posterior predictive"
                )
                expect(outcomes.get_by_role("status")).to_contain_text(
                    "Predictive outcomes · 1 of 1 draws"
                )
                assert outcomes.locator(".relationship-plot").evaluate(
                    "el => el.data.at(-1).y"
                ) == [0, 1]
            else:
                expect(plot.locator("canvas").first).to_be_visible()
                assert plot.evaluate("el => el.data[0].z[0][0]") == 6
                inspector.get_by_role("combobox", name="Surface draw").select_option(label="2")
                assert plot.evaluate("el => el.data[0].z[0][0]") == 13
                inspector.get_by_role("combobox", name="View").select_option(label="2D slice")
                inspector.get_by_role("combobox", name="width").select_option(label="2")
                assert plot.evaluate("el => el.data.map(trace => trace.y[0])") == [6, 13]
            assert requests == [report.as_uri()]
            assert not errors, errors
            page.close()

        fallback = browser.new_page(offline=True)
        fallback.add_init_script("""
            const original = HTMLCanvasElement.prototype.getContext;
            HTMLCanvasElement.prototype.getContext = function(type, ...args) {
              return type.includes("webgl") ? null : original.call(this, type, ...args);
            };
        """)
        fallback.goto(surface.as_uri())
        inspector = open_variable(fallback, "mu")
        inspector.get_by_text("Open relationship plot", exact=True).click()
        expect(inspector.get_by_text("Surface unavailable. Showing a 2D slice.")).to_be_visible()
        inspector.get_by_role("combobox", name="width").select_option(label="2")
        assert inspector.locator(".relationship-plot").evaluate(
            "el => el.data.map(trace => trace.y[0])"
        ) == [6, 13]
        browser.close()


def test_offline_predictive_only_surface_preserves_outcome_axis(tmp_path):
    with pm.Model() as model:
        length = pm.Data("length", [0.0, 1.0, 2.0])
        width = pm.Data("width", [0.0, 0.3, 3.0])
        b = pm.Normal("b")
        pm.Normal("y", mu=length + b * width, observed=[0.0, 1.0, 2.0])
    draws = az.from_dict(
        {
            "posterior_predictive": {"y": np.array([[[1.0, 2.0, 3.0], [3.0, 5.0, 4.0]]])},
            "constant_data": {
                "length": np.array([0.0, 1.0, 2.0]),
                "width": np.array([0.0, 0.3, 3.0]),
            },
        },
    )
    report = export_html(model, tmp_path / "predictive.html", idata=draws, include_predictive=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
        )
        page = browser.new_page(offline=True)
        page.goto(report.as_uri())
        inspector = open_variable(page, "y")
        inspector.get_by_text("Open relationship plot", exact=True).click()
        expect(
            inspector.get_by_role("combobox", name="View").locator("option:checked")
        ).to_have_text("3D")
        inspector.get_by_role("combobox", name="Predictive outcomes").select_option(
            label="Posterior predictive"
        )
        plot = inspector.locator(".relationship-plot")
        expect(plot.locator("canvas").first).to_be_visible()
        assert plot.evaluate("el => el._fullData[0].type") == "scatter3d"
        assert plot.evaluate("el => Array.from(el._fullData[0].z)") == [2.0, 3.5, 3.5]

        fallback = browser.new_page(offline=True)
        fallback.add_init_script("""
            const original = HTMLCanvasElement.prototype.getContext;
            HTMLCanvasElement.prototype.getContext = function(type, ...args) {
              return type.includes("webgl") ? null : original.call(this, type, ...args);
            };
        """)
        fallback.goto(report.as_uri())
        inspector = open_variable(fallback, "y")
        inspector.get_by_text("Open relationship plot", exact=True).click()
        inspector.get_by_role("combobox", name="Predictive outcomes").select_option(
            label="Posterior predictive"
        )
        inspector.get_by_role("combobox", name="width").select_option(label="0.3")
        assert inspector.locator(".relationship-plot").evaluate(
            "el => Array.from(el._fullData[0].y)"
        ) == [3.5]
        global_view = fallback.get_by_role("group", name="Model view")
        expect(global_view.get_by_role("button", name="After fitting")).to_have_attribute(
            "aria-pressed", "true"
        )
        global_view.get_by_role("button", name="Before fitting").click()
        expect(inspector.locator(".relationship-plot")).to_have_count(0)
        global_view.get_by_role("button", name="After fitting").click()
        expect(
            inspector.get_by_role("combobox", name="width").locator("option:checked")
        ).to_have_text("0.3")
        browser.close()


def test_phone_wraps_sum_before_indexing(tmp_path):
    with pm.Model() as model:
        terms = [
            pm.Normal(f"{name}_offset", shape=2) for name in ("north", "east", "south", "west")
        ]
        combined = terms[0] + terms[1] + terms[2] + terms[3]
        pm.Deterministic("selected_offset", combined[1])
    report = export_html(model, tmp_path / "indexed_sum.html")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True, viewport={"width": 390, "height": 844})
        page.goto(report.as_uri())
        inspector = open_variable(page, "selected_offset")
        equation = inspector.get_by_role("region", name="Equation")
        lines = equation.locator(".equation-lines > mtr")
        expect(lines.nth(1)).to_be_visible()
        expect(lines.last).to_contain_text("west_offset)[1]")
        content, visible = equation.evaluate("el => [el.scrollWidth, el.clientWidth]")
        assert content <= visible
        browser.close()


def test_expand_relationship_preserves_wide_equation(tmp_path):
    with pm.Model() as model:
        predictor = pm.Data("instrument_reading_" + "calibrated_" * 4, [1.0, 2.0, 3.0])
        pm.Deterministic("trend", predictor**2 + 2 * predictor + 1)
    report = export_html(model, tmp_path / "wide_relationship.html")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True, viewport={"width": 1920, "height": 1080})
        page.goto(report.as_uri())
        inspector = open_variable(page, "trend")
        inspector.get_by_text("Open relationship plot", exact=True).click()
        plot = inspector.locator(".relationship-plot")
        before = plot.bounding_box()
        inspector.get_by_role("button", name="Expand plot").click()
        expanded = plot.bounding_box()
        assert expanded["width"] >= before["width"]
        assert expanded["height"] > before["height"]
        inspector.get_by_role("button", name="Shrink plot").click()
        assert plot.bounding_box()["width"] == before["width"]
        browser.close()


def test_stacked_parameters_distinguish_referenced_model_variables(tmp_path):
    with pm.Model() as model:
        mu = pm.Normal("mu")
        sigma = pm.HalfNormal("sigma")
        name = "instrument_reading_at_calibration"
        pm.Normal(name, mu=sigma, sigma=pm.math.exp(mu))
    report = export_html(model, tmp_path / "parameter_names.html")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True, viewport={"width": 390, "height": 844})
        page.goto(report.as_uri())
        inspector = open_variable(page, name)
        math = inspector.get_by_role("region", name="Equation").locator("math")
        expect(math).to_contain_text("Normal")
        expect(math.locator("msub")).to_have_text(["μNormal", "σNormal", "μNormal", "σNormal"])
        lines = math.locator(".equation-lines > mtr")
        expect(lines.nth(-2)).to_have_text("μNormal=σ")
        expect(lines.last).to_have_text("σNormal=exp(μ)")
        inspector.get_by_text("Plain text", exact=True).click()
        plain = inspector.locator(".equation-text code")
        page.set_viewport_size({"width": 1280, "height": 844})
        expect(math).to_have_text(f"{name}∼Normal(μ=σ,σ=exp(μ))")
        expect(plain).to_be_visible()
        page.set_viewport_size({"width": 390, "height": 844})
        expect(lines.last).to_have_text("σNormal=exp(μ)")
        expect(plain).to_be_visible()
        expect(plain).to_have_text(f"{name} ~ Normal(mu=sigma, sigma=exp(mu))")
        browser.close()


def test_offline_numeric_time_default_and_manual_choice(tmp_path):
    times = [0.75, 0.0, 0.125]
    with pm.Model(coords={"visit": times, "time": times}) as model:
        pm.Data("neutral", [40.0, np.inf, 20.0], dims="visit")
        pm.Data("automatic", [4, 1, 2], dims="time")
    manual = export_html(model, tmp_path / "manual.html", include_observed_points=True)
    explicit = export_html(
        model,
        tmp_path / "explicit.html",
        include_observed_points=True,
        time_axes={"visit": {"label": "Follow-up", "unit": "years"}},
    )
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        page.goto(manual.as_uri())
        inspector = open_variable(page, "neutral")
        chart = inspector.locator(".time-path-plot")
        expect(chart).to_be_hidden()
        expect(inspector.get_by_text("Summary statistics", exact=True)).to_be_visible()
        inspector.get_by_role("combobox", name="Plot over…").select_option(label="visit")
        expect(chart).to_be_visible()
        assert chart.evaluate("el => el.data[0].y") == [None, 20, 40]
        assert chart.evaluate("el => el.data[0].connectgaps") is False
        inspector = open_variable(page, "automatic")
        chart = inspector.locator(".time-path-plot")
        expect(chart).to_be_visible()
        assert chart.evaluate("el => el.data[0].y") == [1, 2, 4]

        page.goto(explicit.as_uri())
        inspector = open_variable(page, "neutral")
        chart = inspector.locator(".time-path-plot")
        expect(chart).to_be_visible()
        assert chart.evaluate("el => el.layout.xaxis.title.text") == "Follow-up (years)"
        first, second, third = chart.evaluate("el => el.data[0].x")
        assert (third - second) / (second - first) == 5
        browser.close()


def test_offline_time_series_selection_across_sources(tmp_path):
    times = [0.0, 0.125, 0.75]
    sites = ["North", "South", "West"]
    probes = ["A", "B"]
    stations = list("ABCDEFG")
    with pm.Model(
        coords={
            "time": times,
            "site": sites,
            "probe": probes,
            "station": stations,
        }
    ) as model:
        pm.Normal("six", dims=("site", "time", "probe"))
        pm.Normal("seven", dims=("station", "time"))
    values = np.arange(90).reshape(1, 5, 3, 3, 2)
    prior = xr.Dataset(
        {
            "six": (("chain", "draw", "site", "time", "probe"), values),
            "seven": (
                ("chain", "draw", "station", "time"),
                np.arange(105).reshape(1, 5, 7, 3),
            ),
        },
        coords={"site": sites, "time": times, "probe": probes, "station": stations},
    )
    posterior = (prior + 100).isel(site=[1, 2, 0], time=[2, 0, 1], probe=[1, 0])
    posterior = posterior.transpose("probe", "draw", "time", "station", "chain", "site")
    idata = xr.DataTree.from_dict({"prior": prior, "posterior": posterior})
    report = export_html(model, tmp_path / "series.html", idata=idata)

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        page.goto(report.as_uri())
        inspector = open_variable(page, "six")
        boxes = inspector.get_by_role("group", name="Series", exact=True).get_by_role("checkbox")
        chart = inspector.locator(".time-path-plot")
        expect(boxes).to_have_count(6)
        assert chart.evaluate("el => el.data.length") == 18
        for box in boxes.all():
            box.uncheck()
        expect(inspector.get_by_role("status").filter(has_text="Select a series")).to_be_visible()

        chosen = inspector.get_by_role("checkbox", name="South · B")
        chosen.check()
        expected = values[0, [0, 2, 4], 1, :, 1]
        assert chart.evaluate("el => el.data.map(trace => trace.y)") == (expected + 100).tolist()
        hue = chart.evaluate("el => el.data[0].line.color")
        page.get_by_role("group", name="Model view").get_by_role(
            "button", name="Before fitting"
        ).click()
        expect(chosen).to_be_checked()
        assert chart.evaluate("el => el.data.map(trace => trace.y)") == expected.tolist()
        assert chart.evaluate("el => el.data[0].line.color") == hue

        large = open_variable(page, "seven")
        chart = large.locator(".time-path-plot")
        assert chart.evaluate("el => [...new Set(el.data.map(trace => trace.name))]") == ["A"]
        large.get_by_role("searchbox", name="Find a series").fill("G")
        large.get_by_role("checkbox", name="G").check()
        assert chart.evaluate("el => [...new Set(el.data.map(trace => trace.name))]") == ["A", "G"]
        read_styles = """el => Object.fromEntries(el.data.map((trace, index) => {
            const group = el.querySelectorAll(".scatterlayer .trace")[index];
            const line = group.querySelector(".js-line");
            const style = getComputedStyle(line);
            return [trace.name, [style.stroke, style.strokeDasharray]];
        }))"""
        styles = chart.evaluate(read_styles)
        assert styles["A"] != styles["G"]
        large.get_by_role("searchbox", name="Find a series").clear()
        swatches = large.locator(".time-series-list label .swatch").evaluate_all(
            "els => els.map(el => getComputedStyle(el).backgroundColor)"
        )
        assert swatches[0] != swatches[-1]
        model_view = page.get_by_role("group", name="Model view")
        model_view.get_by_role("button", name="After fitting").click()
        assert chart.evaluate(read_styles) == styles
        model_view.get_by_role("button", name="Before fitting").click()

        inspector = open_variable(page, "six")
        expect(inspector.get_by_role("checkbox", name="South · B")).to_be_checked()
        assert (
            inspector.locator(".time-path-plot").evaluate("el => el.data.map(trace => trace.y)")
            == expected.tolist()
        )
        browser.close()


def test_time_overview_plots_available_joint_draw(tmp_path):
    with pm.Model(coords={"time": [0.0, 0.5], "site": ["North", "South"]}) as model:
        pm.Normal("level", dims=("time", "site"))
    draws = np.full((1, 5, 2, 2), np.nan)
    draws[0, 1] = [[1, 10], [2, 20]]
    idata = az.from_dict(
        {"posterior": {"level": draws}},
        coords={name: list(labels) for name, labels in model.coords.items() if labels is not None},
        dims={"level": ["time", "site"]},
    )
    report = export_html(model, tmp_path / "finite-draw.html", idata=idata)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        page.goto(report.as_uri())
        inspector = open_variable(page, "level")
        chart = inspector.locator(".time-path-plot.js-plotly-plot")
        assert chart.evaluate("el => el.data.map(trace => [trace.name, trace.y])") == [
            ["North", [1, 2]],
            ["South", [10, 20]],
        ]
        expect(inspector.get_by_role("status").filter(has_text="Posterior paths")).to_contain_text(
            "1 of 5"
        )
        browser.close()


def test_time_overview_includes_series_with_one_jointly_finite_draw(tmp_path):
    with pm.Model(coords={"time": [0.0, 0.5], "site": ["North", "South"]}) as model:
        pm.Normal("level", dims=("time", "site"))
    draws = np.arange(20.0).reshape(1, 5, 2, 2)
    draws[0, [0, 2, 3, 4], :, 1] = np.nan
    idata = az.from_dict(
        {"posterior": {"level": draws}},
        coords={name: list(labels) for name, labels in model.coords.items() if labels is not None},
        dims={"level": ["time", "site"]},
    )
    report = export_html(model, tmp_path / "sparse-site.html", idata=idata)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        page.goto(report.as_uri())
        inspector = open_variable(page, "level")
        expect(inspector.get_by_role("checkbox", name="South")).to_be_checked()
        chart = inspector.locator(".time-path-plot")
        north = chart.evaluate("el => el.data.filter(t => t.name === 'North').map(t => t.y)")
        assert [4, 6] in north
        assert chart.evaluate("el => el.data.filter(t => t.name === 'South').map(t => t.y)") == [
            [5, 7]
        ]
        inspector.get_by_role("checkbox", name="North").uncheck()
        expect(chart).to_be_visible()
        assert chart.evaluate("el => el.data.map(t => t.y)") == [[5, 7]]
        browser.close()


def test_time_overview_shows_checked_series_with_disjoint_draws(tmp_path):
    sites = list("ABCDEFG")
    times = [0.0, 0.5]
    with pm.Model(coords={"time": times, "site": sites, "small_site": sites[:4]}) as model:
        pm.Normal("small", dims=("time", "small_site"))
        pm.Normal("large", dims=("time", "site"))
    draws = np.full((1, len(sites), len(times), len(sites)), np.nan)
    for index in range(len(sites)):
        draws[0, index, :, index] = [index * 10, index * 10 + 1]
    draws[0, 2, 1, 2] = np.nan
    idata = az.from_dict(
        {"posterior": {"small": draws[:, :4, :, :4], "large": draws}},
        coords={name: list(labels) for name, labels in model.coords.items() if labels is not None},
        dims={"small": ["time", "small_site"], "large": ["time", "site"]},
    )
    report = export_html(model, tmp_path / "disjoint-series.html", idata=idata)

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        page.goto(report.as_uri())
        inspector = open_variable(page, "small")
        chart = inspector.locator(".time-path-plot")
        assert chart.evaluate("el => el.data.map(t => [t.name, t.y])") == [
            ["A", [0, 1]],
            ["B", [10, 11]],
            ["C", [20, None]],
            ["D", [30, 31]],
        ]
        assert chart.evaluate(
            "el => el.data.filter(t => t.line.dash === 'dash').map(t => [t.mode, t.marker.symbol])"
        ) == [["lines+markers", "circle-open"]]
        expect(inspector.get_by_role("status").filter(has_text="Posterior paths")).to_contain_text(
            "Dashed lines and open markers use additional draws"
        )

        inspector = open_variable(page, "large")
        chart = inspector.locator(".time-path-plot")
        first = chart.evaluate("el => [el.data[0].name, el.data[0].x, el.data[0].y]")
        assert first == ["A", times, [0, 1]]
        inspector.get_by_role("checkbox", name="F").check()
        assert chart.evaluate("el => el.data.map(t => [t.name, t.x, t.y])") == [
            first,
            ["F", times, [50, 51]],
        ]
        inspector.get_by_role("checkbox", name="A", exact=True).uncheck()
        assert chart.evaluate("el => el.data.map(t => [t.name, t.x, t.y, t.line.dash])") == [
            ["F", times, [50, 51], "dash"]
        ]
        browser.close()


def test_newly_available_series_open_together_when_switching_sources(tmp_path):
    with pm.Model(coords={"time": [0.0, 0.5], "site": ["North", "South"]}) as model:
        pm.Normal("level", dims=("time", "site"))
    prior = np.array([[[[1.0, 10.0], [2.0, 20.0]]]])
    posterior = prior.copy()
    posterior[..., 1] = np.nan
    idata = az.from_dict(
        {"prior": {"level": prior}, "posterior": {"level": posterior}},
        coords={name: list(labels) for name, labels in model.coords.items() if labels is not None},
        dims={"level": ["time", "site"]},
    )
    report = export_html(model, tmp_path / "sources.html", idata=idata)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        page.goto(report.as_uri())
        inspector = open_variable(page, "level")
        chart = inspector.locator(".time-path-plot")
        assert chart.evaluate("el => el.data.map(t => t.name)") == ["North"]
        view = page.get_by_role("group", name="Model view")
        view.get_by_role("button", name="Before fitting").click()
        assert chart.evaluate("el => el.data.map(t => t.name)") == ["North", "South"]
        inspector.get_by_role("checkbox", name="North").uncheck()
        view.get_by_role("button", name="After fitting").click()
        expect(inspector.get_by_role("checkbox", name="North")).not_to_be_checked()
        expect(chart).to_be_hidden()
        view.get_by_role("button", name="Before fitting").click()
        assert chart.evaluate("el => el.data.map(t => t.name)") == ["South"]
        browser.close()


def test_offline_radon_selective_publication(tmp_path):
    model, observed = radon()
    idata = sample(model, "radon")
    selection = {
        "posterior": ["alpha"],
        "summaries": ["y_like"],
        "coordinate_labels": ["county"],
    }
    default = export_html(model, tmp_path / "default.html", idata=idata)
    structure = export_html(model, tmp_path / "structure.html", idata=idata, publish={})
    selected = export_html(model, tmp_path / "selected.html", idata=idata, publish=selection)
    manifest = preview_export(model, idata=idata, publish=selection)
    assert manifest["html_bytes"] == selected.stat().st_size
    samples = idata.posterior["alpha"].values.reshape(-1, 4)
    labels = list(model.coords["county"])
    bounds = np.column_stack([hdi(series, prob=0.94) for series in samples.T]).T
    edges = np.linspace(observed.min(), observed.max(), 11)
    expected_counts, _ = np.histogram(observed, bins=edges)

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        for path in (default, selected):
            page.goto(path.as_uri())
            views = page.get_by_role("group", name="Model view")
            expect(views.get_by_role("button", name="After fitting")).to_have_attribute(
                "aria-pressed", "true"
            )
            alpha = open_variable(page, "alpha")
            forest = alpha.locator(".forest-plot")
            expect(forest.locator(".point")).to_have_count(4)
            assert forest.evaluate("el => el.layout.yaxis.ticktext") == labels
            np.testing.assert_allclose(
                forest.evaluate("el => el.data[1].x"), np.median(samples, axis=0)
            )
            intervals = forest.evaluate("el => el.data[0].x.filter(x => x != null)")
            np.testing.assert_allclose(np.reshape(intervals, (4, 2)), bounds)
            county = alpha.get_by_role("combobox", name="county")
            county.select_option(label=labels[2])
            np.testing.assert_array_equal(
                alpha.locator(".js-plotly-plot").last.evaluate("el => el.data[0].x"), samples[:, 2]
            )
            expect(alpha.get_by_role("combobox", name="Draw source")).to_have_count(
                int(path == default)
            )
            likelihood = open_variable(page, "y_like")
            histogram = likelihood.locator("section", has_text="Observed data").locator(".plot")
            np.testing.assert_array_equal(histogram.evaluate("el => el.data[0].y"), expected_counts)
            assert "96" in likelihood.locator("dt", has_text=re.compile("^Count$")).evaluate(
                "el => el.nextElementSibling.textContent"
            )
            if path == selected:
                expect(likelihood.get_by_text("Open relationship plot")).to_have_count(0)
                expect(likelihood.get_by_text("Observed values", exact=False)).to_have_count(0)
                county_idx = open_variable(page, "county_idx")
                expect(county_idx.get_by_text("Observations by group")).to_have_count(0)
                beta = open_variable(page, "beta")
                expect(beta.get_by_text("Posterior draws", exact=True)).to_have_count(0)

        page.goto(structure.as_uri())
        expect(page.get_by_role("button", name="After fitting")).to_have_count(0)
        expect(open_variable(page, "alpha").get_by_role("combobox", name="county")).to_have_count(0)
        likelihood = open_variable(page, "y_like")
        expect(likelihood.get_by_text("Summary statistics")).to_have_count(0)
        expect(likelihood.get_by_text("Model distribution", exact=True)).to_be_visible()
        browser.close()


def test_offline_publication_positional_time_and_withheld_relationship(tmp_path):
    dates = ["2041-07-12", "2044-08-19", "2047-03-16"]
    with pm.Model(coords={"time": dates}) as model:
        x = pm.Data("x", [701239.125, 711239.25, 721239.375], dims="time")
        coefficient = pm.Normal("coefficient")
        mu = pm.Deterministic("mu", coefficient * x, dims="time")
        pm.Normal("y", mu, 1, observed=[789123.25, 678912.75, 567891.25], dims="time")
    idata = az.from_dict(
        {
            "posterior": {"mu": np.array([[[1, 2, 3]]]), "coefficient": np.array([[713213.625]])},
            "posterior_predictive": {"y": np.array([[[12345.25, 23456.75, 34567.125]]])},
            "constant_data": {"x": x.get_value()},
        },
        coords={"time": dates},
        dims={name: ["time"] for name in ("mu", "x", "y")},
    )
    idata["posterior"] = idata.posterior.dataset.isel(time=[2, 0, 1])
    path = export_html(
        model,
        tmp_path / "selective_time.html",
        idata=idata,
        publish={"posterior": ["mu"], "posterior_predictive": ["y"]},
    )
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        page.goto(path.as_uri())
        mu = open_variable(page, "mu")
        expect(mu.get_by_text("Open relationship plot")).to_have_count(0)
        time = mu.locator(".time-path-plot")
        expect(time.locator(".scatterlayer")).to_be_visible()
        assert time.evaluate("el => el.data[0].x") == [0, 1, 2]
        assert time.evaluate("el => el.data[0].y") == [1, 2, 3]
        mu.get_by_text("At one coordinate", exact=True).click()
        selector = mu.get_by_role("combobox", name="time")
        assert set(selector.locator("option").all_text_contents()) == {"0", "1", "2"}
        selector.select_option(label="2")
        assert mu.locator(".js-plotly-plot").last.evaluate("el => el.data[0].x") == [3]
        mu.get_by_text("Plain text", exact=True).click()
        expect(mu.get_by_text("mu = coefficient * x", exact=True)).to_be_visible()
        expect(open_variable(page, "y").get_by_text("Predictive outcomes")).to_have_count(0)
        serialized = page.locator("#model-data").text_content()
        for private in [*dates, "701239.125", "713213.625", "12345.25", "789123.25"]:
            assert private not in serialized

        released = export_html(
            model,
            tmp_path / "selective_locations.html",
            idata=idata,
            publish={"rows": ["x"], "posterior_predictive": ["y"]},
        )
        page.goto(released.as_uri())
        likelihood = open_variable(page, "y")
        likelihood.get_by_text("Open relationship plot", exact=True).click()
        overlay = likelihood.get_by_role("combobox", name="Predictive outcomes")
        overlay.select_option(label="Posterior predictive")
        plot = likelihood.locator(".relationship-plot")
        assert plot.evaluate("el => el.data[0].x") == [701239.125, 711239.25, 721239.375]
        assert plot.evaluate("el => el.data[0].y") == [12345.25, 23456.75, 34567.125]
        expect(likelihood.get_by_role("combobox", name="Function source")).to_have_count(0)
        expect(likelihood.get_by_role("combobox", name="Observed points")).to_have_count(0)
        browser.close()
