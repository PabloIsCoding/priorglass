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
from examples.gallery.models import forest_counts, forest_draws, radon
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


def coordinate_radios(panel, axis, name=None):
    return panel.get_by_role("group", name=axis, exact=True).get_by_role(
        "radio", name=name, exact=True
    )


def open_coordinate_detail(panel):
    panel.get_by_role("button", name="At one coordinate", exact=True).click()


def test_offline_rounding_fits_inspector_and_preserves_exact_copy(rounding_model, tmp_path):
    report = export_html(rounding_model, tmp_path / "rounding.html")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True, viewport={"width": 1280, "height": 900})
        page.goto(report.as_uri())
        inspector = open_variable(page, "tilt")
        expect(inspector.locator("math")).to_have_text("tilt∼Normal(μ=2.718,σ=0.3)")
        assert inspector.bounding_box()["width"] <= 405
        inspector.get_by_text("Plain text", exact=True).press("Enter")
        expect(inspector.locator(".equation-text code")).to_have_text(
            "tilt ~ Normal(mu=2.718281828459045, sigma=0.30000000000000004)"
        )
        page.keyboard.press("Escape")
        page.set_viewport_size({"width": 390, "height": 844})
        inspector = open_variable(page, "adjusted")
        math = inspector.locator("math")
        expect(math).to_contain_text("0.1235")
        expect(math).to_contain_text("6.789")
        expect(math).to_contain_text("8.765")
        expect(math).not_to_contain_text("0.123456789")
        assert inspector.evaluate("el => el.scrollWidth === el.clientWidth")
        inspector.get_by_text("Plain text", exact=True).press("Enter")
        plain = inspector.locator(".equation-text code")
        for value in ("-0.12345678901234", "6.789123456789e-11", "8.765432198765e+42"):
            expect(plain).to_contain_text(value)
        page.keyboard.press("Escape")
        inspector = open_variable(page, "tagged")
        expect(inspector.locator("math")).to_have_text(
            "tagged=channel_1.234567890123+9007199254740993"
        )

        fallback = browser.new_page(offline=True, viewport={"width": 390, "height": 844})
        fallback.add_init_script("window.MathMLElement = undefined")
        fallback.goto(report.as_uri())
        inspector = open_variable(fallback, "tilt")
        expect(inspector.locator("section > code")).to_have_text(
            "tilt ~ Normal(mu=2.718, sigma=0.3)"
        )
        inspector.get_by_text("Plain text", exact=True).press("Enter")
        expect(inspector.locator(".equation-text code")).to_have_text(
            "tilt ~ Normal(mu=2.718281828459045, sigma=0.30000000000000004)"
        )
        browser.close()


def test_offline_forecast_equations_with_prior_paths(forecast_model, tmp_path):
    prior = az.from_dict(
        {"prior": {"path": np.array([[[1.25, 2.5, 3.75], [2.0, 3.0, 4.0]]])}},
        coords={"year": [1, 3, 5]},
        dims={"path": ["year"]},
    )
    report = export_html(forecast_model, tmp_path / "forecast.html", idata=prior)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True, viewport={"width": 390, "height": 844})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(report.as_uri())
        for name, terms in [
            ("conditional_probability", ("lower", "upper", "erfc", "mode")),
            ("conditional_level", ("erfinv", "conditional_probability")),
            ("net", ("concatenate", "start", "flow")),
            ("path", ("cumsum", "log1p", "flow")),
        ]:
            inspector = open_variable(page, name)
            equation = inspector.get_by_role("region", name="Equation").locator("math")
            inspector.get_by_text("Plain text", exact=True).click()
            plain = inspector.locator(".equation-text code")
            expect(plain).to_be_visible()
            for term in terms:
                expect(equation).to_contain_text(term)
                expect(plain).to_contain_text(term)
            if name == "path":
                plot = inspector.locator(".time-path-plot")
                expect(plot).to_be_visible()
                x, y = plot.evaluate("el => [el.data[0].x, el.data[0].y]")
                assert x == [1, 3, 5]
                assert y == [1.25, 2.5, 3.75]
            page.keyboard.press("Escape")
        assert not errors
        browser.close()


def test_offline_verified_model_function_opens_its_curve_before_sampling(tmp_path):
    with pm.Model() as model:
        predictor = pm.Data("predictor", [-2.0, 0.5, 3.0])
        pm.Deterministic("square", predictor**2)
    report = export_html(model, tmp_path / "function.html")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        page.goto(report.as_uri())
        inspector = open_variable(page, "square")
        chart = inspector.locator(".relationship-plot")
        expect(chart).to_be_visible()
        expect(inspector.locator("#details > section > h3").first).to_have_text("Relationship")
        x, y = chart.evaluate("el => [el.data[0].x, el.data[0].y]")
        assert x[0] == -2 and x[-1] == 3
        np.testing.assert_allclose(y, np.square(x))
        expect(inspector.get_by_text("Model function", exact=True).first).to_be_visible()
        inspector.get_by_text("Close relationship plot", exact=True).press("Enter")
        expect(chart).to_be_hidden()
        page.keyboard.press("Escape")
        inspector = open_variable(page, "square")
        expect(chart).to_be_hidden()
        inspector.get_by_text("Open relationship plot", exact=True).press("Enter")
        expect(chart).to_be_visible()
        browser.close()


def test_offline_relationship_opening_respects_time_and_function_sources(tmp_path):
    with pm.Model(coords={"time": [0.0, 0.5, 2.0]}) as model:
        predictor = pm.Data("predictor", [-2.0, 0.5, 3.0], dims="time")
        amplitude = pm.Flat("amplitude")
        pm.Deterministic("signal", amplitude * predictor, dims="time")
    draws = az.from_dict(
        {
            "prior": {"amplitude": np.array([[1.0, 2.0]])},
            "posterior": {
                "amplitude": np.array([[3.0, 4.0]]),
                "signal": np.array([[[-6.0, 1.5, 9.0], [-8.0, 2.0, 12.0]]]),
            },
        },
        coords={"time": [0.0, 0.5, 2.0]},
        dims={"signal": ["time"]},
    )
    report = export_html(model, tmp_path / "signal.html", idata=draws)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        page.goto(report.as_uri())
        inspector = open_variable(page, "signal")
        chart = inspector.locator(".relationship-plot")
        paths = inspector.locator(".time-path-plot")
        expect(paths).to_be_visible()
        expect(chart).to_be_hidden()
        model_view = page.get_by_role("group", name="Model view")
        model_view.get_by_role("button", name="Before fitting").click()
        expect(chart).to_be_visible()
        assert chart.evaluate("el => el.data.map(trace => trace.y.at(-1))") == [3, 6]
        model_view.get_by_role("button", name="After fitting").click()
        expect(paths).to_be_visible()
        expect(chart).to_be_hidden()
        inspector.get_by_text("Open relationship plot", exact=True).press("Enter")
        expect(chart).to_be_visible()
        assert chart.evaluate("el => el.data.map(trace => trace.y.at(-1))") == [9, 12]
        selector = inspector.get_by_role("combobox", name="Function source")
        selector.select_option(label="Prior functions")
        page.keyboard.press("Escape")
        inspector = open_variable(page, "signal")
        expect(paths).to_be_visible()
        expect(selector.locator("option:checked")).to_have_text("Prior functions")
        assert chart.evaluate("el => el.data.map(trace => trace.y.at(-1))") == [3, 6]
        browser.close()


def test_offline_opening_uses_quantity_evidence_for_identical_values(tmp_path):
    dims = ["district", "option"]
    coords = {"district": ["East", "West"], "option": [41, 7, 19]}
    with pm.Model(coords=coords) as model:
        pm.Dirichlet("allocation", [1, 1, 1], dims=dims)
        pm.Normal("ordinary", dims=dims)
        risks = pm.Beta("risks", 1, 1, dims=dims)
        pm.Bernoulli("trials", p=risks, observed=[[1, 0, 0], [1, 1, 0]], dims=dims)
    original = np.array(
        [
            [[0.60, 0.30, 0.10], [0.15, 0.55, 0.30]],
            [[0.65, 0.20, 0.15], [0.30, 0.40, 0.30]],
        ]
    )
    saved = original[:, ::-1, :][:, :, [2, 0, 1]].transpose(0, 2, 1)[None]
    names = ("ordinary", "risks", "allocation")
    draws = az.from_dict(
        {"posterior": {name: saved for name in names}},
        coords={"district": ["West", "East"], "option": [19, 41, 7]},
        dims={name: dims[::-1] for name in names},
    )
    report = export_html(model, tmp_path / "roles.html", idata=draws)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        page.goto(report.as_uri())
        for name in names:
            inspector = open_variable(page, name)
            plot = inspector.locator(".js-plotly-plot:visible").filter(
                has=page.locator(".barlayer")
            )
            if name == "allocation":
                expect(plot).to_be_visible()
                for draw_number, expected in enumerate(original, 1):
                    if draw_number == 2:
                        coordinate_radios(inspector, "Retained draw", "Draw 2").check()
                    assert plot.evaluate("el => el.layout.yaxis.range") == [0, 1]
                    traces = plot.evaluate(
                        "el => el.data.map(t => [t.name, Array.from(t.x, String), Array.from(t.y)])"
                    )
                    assert [trace[0] for trace in traces] == coords["district"]
                    assert [trace[1] for trace in traces] == [["41", "7", "19"]] * 2
                    np.testing.assert_allclose([trace[2] for trace in traces], expected)
            else:
                expect(plot).to_have_count(0)
                table = inspector.get_by_role("table")
                expect(table.get_by_role("rowheader")).to_have_text(coords["district"])
                np.testing.assert_allclose(
                    list(map(float, table.get_by_role("cell").all_inner_texts())),
                    original[0].ravel(),
                )
            page.keyboard.press("Escape")
        browser.close()


def test_offline_forest_array_opens_in_model_order_for_both_joint_draws(tmp_path):
    model, _ = forest_counts()
    report = export_html(model, tmp_path / "forest.html", idata=forest_draws(model))
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        page.goto(report.as_uri())
        inspector = open_variable(page, "p")
        plot = inspector.locator(".probability-plot")
        expect(plot.locator(".barlayer .point")).to_have_count(6)
        table = inspector.get_by_role("table").filter(has_text="ebony")
        for draw, expected in enumerate(
            [
                [[0.60, 0.30, 0.10], [0.15, 0.55, 0.30]],
                [[0.65, 0.20, 0.15], [0.30, 0.40, 0.30]],
            ],
            start=1,
        ):
            if draw == 2:
                choice = re.compile(r"^Draw 2$", re.I)
                inspector.get_by_role("radio", name=choice).or_(
                    inspector.get_by_role("button", name=choice)
                ).click()
            expect(inspector.get_by_text(f"Posterior draw {draw} of 2 retained")).to_be_visible()
            np.testing.assert_array_equal(
                plot.evaluate("el => el.data.map(trace => trace.y)"), expected
            )
            assert plot.evaluate("el => el.layout.yaxis.range") == [0, 1]
            inspector.get_by_role("button", name="Exact values").click()
            expect(table).to_be_visible()
            assert table.get_by_role("columnheader").all_inner_texts()[-3:] == [
                "pine",
                "oak",
                "ebony",
            ]
            for name, values in zip(("North", "South"), expected, strict=True):
                row = table.get_by_role("row").filter(has_text=name)
                np.testing.assert_allclose(
                    list(map(float, row.locator("td").all_inner_texts())), values
                )
            if draw == 1:
                inspector.get_by_role("button", name="Probability plot").click()
        cell = table.get_by_role("button", name="South / oak,")
        cell.focus()
        cell.press("Enter")
        heading = inspector.get_by_role("heading", name="Posterior draws", exact=True)
        expect(heading).to_be_focused()
        assert inspector.locator(".draw-details .plot").evaluate("el => el.data[0].x") == [
            0.55,
            0.4,
        ]
        page.keyboard.press("Escape")
        inspector = open_variable(page, "p")
        expect(heading).to_be_visible()
        page.set_viewport_size({"width": 390, "height": 844})
        inspector.get_by_role("button", name="Back to overview").press("Enter")
        expect(cell).to_be_focused()
        expect(cell).to_have_attribute("aria-current", "true")
        expect(coordinate_radios(inspector, "Retained draw", "Draw 2")).to_be_checked()
        assert cell.evaluate("el => getComputedStyle(el).outlineStyle") == "solid"
        expect(table.get_by_role("rowheader", name="South")).to_be_visible()
        expect(table.get_by_text("oak", exact=True).last).to_be_visible()
        assert inspector.evaluate("el => el.scrollWidth <= el.clientWidth")
        inspector.get_by_role("button", name="Probability plot").click()
        expect(inspector.locator(".comparison-legend li")).to_have_text(["North", "South"])
        expect(plot.locator(".barlayer .point")).to_have_count(6)
        plot.evaluate("el => el.scrollIntoView({block: 'center'})")
        box = plot.locator(".barlayer .trace").nth(1).locator(".point path").nth(1).bounding_box()
        page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        expect(heading).to_be_focused()
        assert inspector.locator(".draw-details .plot").evaluate("el => el.data[0].x") == [
            0.55,
            0.4,
        ]
        browser.close()


def test_offline_small_matrix_uses_retained_medians_before_opening_a_histogram(tmp_path):
    dims = ["district", "term"]
    coords = {"district": ["East", "West"], "term": ["base", "change"]}
    with pm.Model(coords=coords) as model:
        pm.Normal("district_terms", dims=dims)
    samples = np.zeros((1, 8, 2, 2))
    samples[0, [0, 2, 4, 7]] = np.array([4.0, 8.0, 10.0, 43.0])[:, None, None]
    samples += np.array([[0, 100], [200, 300]])
    samples[:, :, 1, 0] = np.nan
    idata = az.from_dict(
        {"posterior": {"district_terms": samples}}, coords=coords, dims={"district_terms": dims}
    )
    report = export_html(model, tmp_path / "district.html", idata=idata, max_draws=4)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        page.goto(report.as_uri())
        inspector = open_variable(page, "district_terms")
        table = inspector.get_by_role("table").filter(has_text="change")
        expect(table).to_be_visible()
        expect(inspector).to_contain_text(re.compile("median", re.I))
        east = table.get_by_role("row").filter(has_text="East").locator("td")
        assert list(map(float, east.all_inner_texts())) == [9, 109]
        west = table.get_by_role("row").filter(has_text="West").locator("td")
        assert re.search(r"missing|—|unavailable|no finite", west.first.inner_text(), re.I)
        assert float(west.last.inner_text()) == 309
        expect(inspector.get_by_text("8 supplied draws")).to_be_visible()
        coordinate_radios(inspector, "Show", "Single draw").check()
        inspector.get_by_role("spinbutton", name="Retained draw").fill("3")
        assert list(map(float, east.all_inner_texts())) == [10, 110]
        coordinate_radios(inspector, "Show", "Median").check()
        assert list(map(float, east.all_inner_texts())) == [9, 109]
        table.get_by_role("button", name="West / base, missing", exact=True).click()
        expect(inspector.get_by_text("No plottable draws at this coordinate.")).to_be_visible()
        browser.close()


def test_offline_array_limits_and_first_populated_slice(tmp_path):
    shapes = {
        "singleton": (1, 3),
        "matrix": (3, 4),
        "wide": (3, 5),
        "cube": (2, 2, 2),
        "six": (6,),
        "seven": (7,),
        "long": (2000,),
    }
    dims = {name: [f"{name} axis {i}" for i in range(len(shape))] for name, shape in shapes.items()}
    coords = {
        axis: [f"level {index:04}" for index in range(size)]
        for name, shape in shapes.items()
        for axis, size in zip(dims[name], shape, strict=True)
    }
    coords[dims["seven"][0]] = list("ABCDEFG")
    values = {
        name: np.arange(np.prod(shape)).reshape(1, 1, *shape) for name, shape in shapes.items()
    }
    wide = np.broadcast_to(values["wide"], (1, 3, 3, 5)).astype(float).copy()
    wide[0, :, 0] = np.nan
    wide[0, 0, 1] = np.nan
    wide[0, 2, 1] += 100
    del values["wide"]
    with pm.Model(coords=coords) as model:
        for name, axes in dims.items():
            pm.Flat(name, dims=axes)
    idata = az.from_dict({"posterior": values, "prior": {"wide": wide}}, coords=coords, dims=dims)
    report = export_html(model, tmp_path / "shapes.html", idata=idata)

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        page.goto(report.as_uri())
        inspector = open_variable(page, "singleton")
        overview = inspector.locator(".draw-overview")
        expect(overview.get_by_role("cell")).to_have_count(3)
        expect(overview.locator(".draw-field")).to_have_text("singleton axis 0level 0000")
        expect(overview.get_by_role("radio")).to_have_count(0)
        inspector = open_variable(page, "matrix")
        table = inspector.get_by_role("table")
        expect(table.get_by_role("cell")).to_have_count(12)
        assert list(map(int, table.get_by_role("cell").all_inner_texts())) == list(range(12))
        inspector = open_variable(page, "wide")
        table = inspector.get_by_role("table")
        expect(table.get_by_role("cell")).to_have_count(5)
        expect(coordinate_radios(inspector, "wide axis 0", "level 0001")).to_be_checked()
        expect(coordinate_radios(inspector, "Retained draw", "Draw 2")).to_be_checked()
        assert list(map(int, table.get_by_role("cell").all_inner_texts())) == list(range(5, 10))
        coordinate_radios(inspector, "Retained draw", "Draw 3").check()
        assert list(map(int, table.get_by_role("cell").all_inner_texts())) == list(range(105, 110))
        open_coordinate_detail(inspector)
        expect(coordinate_radios(inspector, "wide axis 0", "level 0001")).to_be_checked()
        assert inspector.locator(".draw-details .plot").evaluate("el => el.data[0].x") == [5, 105]
        inspector = open_variable(page, "cube")
        table = inspector.get_by_role("table", name="Draw values by cube axis 2")
        coordinate_radios(inspector, "cube axis 0", "level 0001").check()
        coordinate_radios(inspector, "cube axis 1", "level 0001").check()
        assert list(map(int, table.get_by_role("cell").all_inner_texts())) == [6, 7]
        inspector = open_variable(page, "six")
        open_coordinate_detail(inspector)
        expect(coordinate_radios(inspector, "six axis 0")).to_have_count(6)
        inspector = open_variable(page, "seven")
        open_coordinate_detail(inspector)
        picker = inspector.get_by_role("combobox", name="seven axis 0")
        picker.press("G")
        expect(picker.locator("option:checked")).to_have_text("G")
        plot = inspector.locator(".draw-details .plot")
        assert plot.evaluate("el => el.data[0].x") == [6]
        inspector = open_variable(page, "long")
        plot = inspector.locator(".draw-details .plot")
        expect(inspector.get_by_role("table")).to_have_count(0)
        expect(plot).to_have_count(1)
        picker = inspector.get_by_role("combobox", name="long axis 0")
        picker.press("End")
        expect(picker.locator("option:checked")).to_have_text("level 1999")
        assert plot.evaluate("el => el.data[0].x") == [1999]
        browser.close()


@pytest.mark.parametrize("single", [True, False], ids=["fixed-label", "slice"])
def test_offline_small_array_unmatched_setting_stays_unavailable(tmp_path, single):
    sites = ["old"] if single else ["A", "B", "old"]
    terms = ["a", "b", "c", "d", "e"]
    with pm.Model(coords={"site": sites, "term": terms}) as model:
        pm.Flat("levels", dims=("site", "term"))
    values = np.arange(len(sites) * len(terms)).reshape(1, 1, len(sites), len(terms))
    prior = xr.Dataset(
        {"levels": (("chain", "draw", "site", "term"), values)},
        coords={"site": sites, "term": terms},
    )
    posterior = (prior + 100).assign_coords(site=[*sites[:-1], "new"])
    report = export_html(
        model,
        tmp_path / "levels.html",
        idata=xr.DataTree.from_dict({"prior": prior, "posterior": posterior}),
    )
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        page.goto(report.as_uri())
        toggle = page.get_by_role("group", name="Model view")
        toggle.get_by_role("button", name="Before fitting").click()
        inspector = open_variable(page, "levels")
        if single:
            inspector.get_by_role("button", name="old / b, 1", exact=True).click()
        else:
            coordinate_radios(inspector, "site", "old").check()
        toggle.get_by_role("button", name="After fitting").click()
        expect(
            inspector.get_by_text(re.compile("selected coordinate is unavailable", re.I))
        ).to_be_visible()
        expect(
            inspector.locator(".draw-details .plot:visible, .draw-overview-table:visible")
        ).to_have_count(0)
        toggle.get_by_role("button", name="Before fitting").click()
        if single:
            assert inspector.locator(".draw-details .plot").evaluate("el => el.data[0].x") == [1]
        else:
            expect(coordinate_radios(inspector, "site", "old")).to_be_checked()
        toggle.get_by_role("button", name="After fitting").click()
        if single:
            inspector.get_by_role("button", name="Use new", exact=True).press("Enter")
            assert inspector.locator(".draw-details .plot").evaluate("el => el.data[0].x") == [101]
        else:
            coordinate_radios(inspector, "site", "new").check()
            table = inspector.get_by_role("table")
            assert list(map(int, table.get_by_role("cell").all_inner_texts())) == list(
                range(110, 115)
            )
        browser.close()


def test_offline_custom_distribution_named_dirichlet_opens_on_coefficient_intervals(tmp_path):
    with pm.Model(coords={"term": ["a", "b", "c"]}) as model:
        pm.CustomDist(
            "coefficients",
            class_name="Dirichlet",
            logp=lambda x: pm.logp(pm.Normal.dist(), x),
            dims="term",
        )
    draws = az.from_dict(
        {"posterior": {"coefficients": np.arange(12.0).reshape(1, 4, 3)}},
        coords={"term": ["a", "b", "c"]},
        dims={"coefficients": ["term"]},
    )
    report = export_html(model, tmp_path / "coefficients.html", idata=draws)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        page.goto(report.as_uri())
        inspector = open_variable(page, "coefficients")
        forest = inspector.locator(".forest-plot")
        expect(forest).to_be_visible()
        assert forest.evaluate("el => el.data[1].x") == [4.5, 5.5, 6.5]
        assert forest.evaluate("el => el.data[0].x") == [0, 9, None, 1, 10, None, 2, 11, None]
        expect(inspector.get_by_text("Incomplete or invalid probability vector.")).to_have_count(0)
        browser.close()


def test_offline_probability_arrays_keep_joint_draws_and_check_full_vectors(tmp_path):
    coords = {
        "option": ["a", "b", "c"],
        "location": ["left", "right"],
        "category": list("abcdefghijklm"),
        "district": ["Coastal", "East", "North", "West"],
        "response": list("ABCDEFG"),
        "setting": ["Indoors", "Outside"],
    }
    dims = {
        "mix": ["option"],
        "by_location": ["location", "category"],
        "by_district": ["district", "response"],
        "by_setting": ["location", "setting", "option"],
    }
    with pm.Model(coords=coords) as model:
        pm.Dirichlet("mix", np.ones(3), dims=dims["mix"])
        pm.Dirichlet("by_location", np.ones(13), dims=dims["by_location"])
        pm.Dirichlet("by_district", np.ones(7), dims=dims["by_district"])
        pm.Dirichlet("by_setting", np.ones(3), dims=dims["by_setting"])
    mixture = [[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8], [0.8, 0.1, 0.1], [0.2, 1.2, -0.4]]
    assert np.median(mixture, axis=0).sum() != 1
    weights = np.arange(1.0, 14.0) / 91
    missing_last = weights.copy()
    missing_last[-1] = np.nan
    expected_districts = np.array([np.roll(np.arange(1, 8), offset) / 28 for offset in range(4)])
    expected_settings = np.array(
        [[0.5, 0.3, 0.2], [0.2, 0.5, 0.3], [0.3, 0.2, 0.5], [0.1, 0.2, 0.7]]
    )
    draws = az.from_dict(
        {
            "posterior": {
                "mix": np.asarray([mixture]),
                "by_district": expected_districts[None, None],
                "by_setting": expected_settings.reshape(1, 1, 2, 2, 3),
            },
            "prior": {
                "by_location": np.asarray(
                    [[[missing_last, weights[::-1]], [weights, weights[::-1]]]]
                )
            },
        },
        coords=coords,
        dims=dims,
    )
    report = export_html(model, tmp_path / "probabilities.html", idata=draws)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        page.goto(report.as_uri())
        inspector = open_variable(page, "mix")
        expect(inspector.locator(".forest-plot")).to_have_count(0)
        plot = inspector.locator(".probability-plot")
        assert plot.evaluate("el => el.data[0].y") == mixture[0]
        inspector.get_by_role("button", name="Exact values").click()
        table = inspector.get_by_role("table")
        assert list(map(float, table.get_by_role("cell").all_inner_texts())) == mixture[0]
        inspector.get_by_role("spinbutton", name="Retained draw").fill("5")
        expect(inspector.get_by_text("Incomplete or invalid probability vector.")).to_be_visible()
        assert list(map(float, table.get_by_role("cell").all_inner_texts())) == mixture[-1]
        table.get_by_role("button", name="b, 1.2").click()
        assert inspector.locator(".draw-details .plot").evaluate("el => el.data[0].x").pop() == 1.2
        inspector = open_variable(page, "by_location")
        plot = inspector.locator(".probability-plot")
        expect(
            inspector.get_by_text("Incomplete or invalid probability vector at left.")
        ).to_be_visible()
        expect(inspector.locator(".comparison-legend li")).to_have_text(["left (invalid)", "right"])
        assert plot.evaluate("el => el.data.map(trace => trace.name)") == ["right"]
        np.testing.assert_array_equal(plot.evaluate("el => el.data[0].y"), weights[::-1][:12])
        category = inspector.get_by_role("combobox", name="Category range")
        category.select_option(label="m")
        np.testing.assert_array_equal(plot.evaluate("el => el.data[0].y"), [weights[0]])
        assert plot.evaluate("el => el.layout.yaxis.range") == [0, 1]
        inspector.get_by_role("button", name="Exact values").click()
        table = inspector.get_by_role("table", name="Draw values by location and category")
        expect(table.get_by_role("rowheader")).to_have_text(["left", "right"])
        expect(table.get_by_role("button", name="left / m, missing")).to_have_text("—")
        coordinate_radios(inspector, "Retained draw", "Draw 2").check()
        np.testing.assert_allclose(
            list(map(float, table.get_by_role("cell").all_inner_texts())), weights[[-1, 0]]
        )
        expect(inspector.get_by_text("Incomplete or invalid probability vector")).to_be_hidden()
        inspector = open_variable(page, "by_district")
        plot = inspector.locator(".probability-plot")
        expect(plot.locator(".barlayer .point")).to_have_count(7)
        np.testing.assert_array_equal(plot.evaluate("el => el.data[0].y"), expected_districts[0])
        coordinate_radios(inspector, "district", "West").check()
        np.testing.assert_array_equal(plot.evaluate("el => el.data[0].y"), expected_districts[-1])
        inspector = open_variable(page, "by_setting")
        plot = inspector.locator(".probability-plot")
        expect(plot.locator(".barlayer .point")).to_have_count(12)
        assert plot.evaluate("el => el.data.map(trace => trace.name)") == [
            "left · Indoors",
            "left · Outside",
            "right · Indoors",
            "right · Outside",
        ]
        np.testing.assert_array_equal(
            plot.evaluate("el => el.data.map(trace => trace.y)"), expected_settings
        )
        inspector.get_by_role("button", name="Exact values").click()
        inspector.get_by_role("button", name="right / Outside / c, 0.7").press("Enter")
        assert inspector.locator(".draw-details .plot").evaluate("el => el.data[0].x") == [0.7]
        browser.close()


def test_offline_array_overview_uses_only_published_draws_and_literal_labels(tmp_path):
    model, _ = forest_counts()
    idata = forest_draws(model)
    reports = [
        export_html(model, tmp_path / "unsampled.html"),
        export_html(model, tmp_path / "zero.html", idata=idata, max_draws=0),
        export_html(model, tmp_path / "withheld.html", idata=idata, publish={}),
    ]
    positional = export_html(
        model, tmp_path / "positional.html", idata=idata, publish={"posterior": ["p"]}
    )
    literal = '<svg onload="window.renderedLabel = true">'
    with pm.Model(coords={"stand": [literal, "Other"], "term": ["a", "b"]}) as synthetic:
        pm.Dirichlet("levels", [1, 1], dims=("stand", "term"))
    labels = {"stand": [literal, "Other"], "term": ["a", "b"]}
    draws = az.from_dict(
        {"posterior": {"levels": np.array([[[[0.2, 0.8], [0.4, 0.6]]]])}},
        coords=labels,
        dims={"levels": ["stand", "term"]},
    )
    labeled = export_html(synthetic, tmp_path / "literal.html", idata=draws)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        for report in reports:
            page.goto(report.as_uri())
            inspector = open_variable(page, "p")
            expect(inspector.locator(".draw-overview")).to_have_count(0)
            expect(inspector.locator(".probability-plot")).to_have_count(0)
            expect(inspector.get_by_role("heading", name="Model distribution")).to_be_visible()
        page.goto(positional.as_uri())
        inspector = open_variable(page, "p")
        assert inspector.locator(".probability-plot").evaluate(
            "el => el.data.map(trace => [trace.name, trace.x])"
        ) == [["0", ["0", "1", "2"]], ["1", ["0", "1", "2"]]]
        inspector.get_by_role("button", name="Exact values").click()
        table = inspector.get_by_role("table")
        expect(table.get_by_role("rowheader")).to_have_text(["0", "1"])
        expect(table.get_by_role("columnheader")).to_have_text(["forest / species", "0", "1", "2"])
        assert list(map(float, table.get_by_role("cell").all_inner_texts())) == [
            0.6,
            0.3,
            0.1,
            0.15,
            0.55,
            0.3,
        ]
        for label in ("South", "North", "pine", "oak", "ebony"):
            assert label not in page.locator("#model-data").text_content()
        page.goto(labeled.as_uri())
        inspector = open_variable(page, "levels")
        expect(inspector.locator(".comparison-legend li").first).to_have_text(literal)
        inspector.get_by_role("button", name="Exact values").click()
        expect(inspector.get_by_role("rowheader", name=literal)).to_be_visible()
        assert not page.evaluate("window.renderedLabel")
        expect(inspector.get_by_role("table").locator("svg")).to_have_count(0)
        browser.close()


def test_offline_category_paths_open_at_actual_times_and_offer_a_joint_distribution(tmp_path):
    times = [0.0, 0.5, 2.75]
    categories = [41, 7, 19]
    original = np.array([[0.2, 0.3, 0.5], [0.4, 0.25, 0.35], [0.15, 0.6, 0.25]])
    with pm.Model(coords={"elapsed_time": times, "time": categories}) as model:
        pm.Dirichlet("allocations", [1, 1, 1], dims=("elapsed_time", "time"))
        pm.Dirichlet("single_allocation", [1, 1, 1], dims="time")
    draws = az.from_dict(
        {
            "posterior": {
                "allocations": original[::-1, :][:, [2, 0, 1]].T[None, None],
                "single_allocation": original[0, [2, 0, 1]][None, None],
            }
        },
        coords={"elapsed_time": times[::-1], "time": [19, 41, 7]},
        dims={"allocations": ["time", "elapsed_time"], "single_allocation": ["time"]},
    )
    report = export_html(model, tmp_path / "time-probabilities.html", idata=draws)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        page.goto(report.as_uri())
        inspector = open_variable(page, "allocations")
        paths = inspector.locator(".time-path-plot")
        expect(paths.locator(".scatterlayer")).to_be_visible()
        plotted = paths.evaluate("el => el.data.map(trace => [trace.name, trace.x, trace.y])")
        assert [trace[0] for trace in plotted] == list(map(str, categories))
        assert [trace[1] for trace in plotted] == [times] * 3
        np.testing.assert_array_equal([trace[2] for trace in plotted], original.T)
        inspector.get_by_role("button", name="Category probabilities at one time").press("Enter")
        coordinate_radios(inspector, "elapsed_time", "2.75").check()
        probability = inspector.locator(".probability-plot")
        assert probability.evaluate("el => el.data[0].x") == list(map(str, categories))
        np.testing.assert_array_equal(probability.evaluate("el => el.data[0].y"), original[-1])
        inspector.get_by_role("button", name="Exact values").press("Enter")
        values = inspector.get_by_role("table", name="Draw values by time")
        np.testing.assert_array_equal(
            list(map(float, values.get_by_role("cell").all_inner_texts())), original[-1]
        )
        inspector.get_by_role("button", name="Over time", exact=True).press("Enter")
        expect(paths).to_be_visible()
        inspector = open_variable(page, "single_allocation")
        expect(inspector.locator(".time-path-plot")).to_have_count(0)
        chart = inspector.locator(".probability-plot")
        np.testing.assert_array_equal(chart.evaluate("el => el.data[0].y"), original[0])
        browser.close()


def test_offline_group_matrix_panels_keep_full_posterior_intervals_after_thinning(tmp_path):
    labels = {"branch": ["East", "West"], "coefficient": ["Baseline", "Shift"]}
    with pm.Model(coords=labels) as model:
        branch = pm.Data("index", [0, 1, 1, 0])
        appointment = pm.Data("appointment", [0, 0, 1, 1])
        coefficients = pm.Normal("coefficients", dims=("branch", "coefficient"))
        pm.Deterministic(
            "prediction", coefficients[branch, 0] + coefficients[branch, 1] * appointment
        )
    original = np.array(
        [
            [[2.0, -0.5], [4.0, 0.25]],
            [[2.2, -0.2], [4.5, 0.5]],
            [[2.3, -0.1], [4.8, 0.75]],
            [[2.4, 0.1], [6.4, 1.0]],
            [[2.5, 0.4], [6.5, 1.3]],
            [[4.5, 0.5], [6.7, 1.4]],
        ]
    )
    draws = az.from_dict(
        {"posterior": {"coefficients": original[:, ::-1, ::-1].transpose(0, 2, 1)[None]}},
        coords={name: choices[::-1] for name, choices in labels.items()},
        dims={"coefficients": ["coefficient", "branch"]},
    )
    report = export_html(model, tmp_path / "panels.html", idata=draws, max_draws=3)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(offline=True)
        page.goto(report.as_uri())
        inspector = open_variable(page, "coefficients")
        expect(inspector.locator(".coefficient-panel h4")).to_have_text(labels["coefficient"])
        for i in range(2):
            chart = inspector.locator(".coefficient-plot").nth(i)
            assert chart.evaluate("el => el.layout.yaxis.ticktext") == labels["branch"]
            points, intervals = chart.evaluate(
                "el => [el.data[1].x, el.data[0].x.filter(value => value != null)]"
            )
            np.testing.assert_array_equal(points, np.median(original[:, :, i], axis=0))
            np.testing.assert_array_equal(
                np.reshape(intervals, (2, 2)),
                [hdi(series, prob=0.94) for series in original[:, :, i].T],
            )
        inspector.get_by_role("button", name="Exact values").click()
        table = inspector.get_by_role("table")
        table.get_by_role("button", name="West / Shift,", exact=False).press("Enter")
        assert inspector.locator(".draw-details .plot").evaluate("el => el.data[0].x") == [
            0.25,
            0.75,
            1.4,
        ]
        browser.close()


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
        coordinate_radios(panel, "region", "East").check()
        views = page.get_by_role("group", name="Model view")
        for view, source, estimate in [
            ("After fitting", "Posterior", "8"),
            ("Before fitting", "Prior", "2"),
        ]:
            views.get_by_role("button", name=view).click()
            expect(panel.locator("dd")).to_have_text(["9", "0.75", estimate])
            expect(panel.get_by_role("status")).to_have_text(f"{source} draw 1 of 1 retained")
            chart = panel.locator(".measurement-plot")
            assert chart.evaluate(
                "el => [el.data[0].x, el.data[0].y, el.data[0].error_y.array]"
            ) == [["West", "East"], [6, 9], [0.25, 0.75]]
            assert chart.evaluate("el => el.data[1].y") == (
                [7, 8] if source == "Posterior" else [1, 2]
            )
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
        for label, probabilities in [("South", [0.25, 0.75]), ("North", [0.6, 0.4])]:
            coordinate_radios(inspector, "site", label).check()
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
        open_coordinate_detail(inspector)
        feature = coordinate_radios(inspector, "feature", "width")
        feature.check()
        before.click()
        expect(inspector.get_by_role("heading", name="coef")).to_be_visible()
        assert page.evaluate(fitted_card)[1] == "Shared prior · density"
        expect(feature).to_be_checked()
        assert inspector.locator(".js-plotly-plot").last.evaluate("el => el.data[0].x") == [20, 21]
        after.focus()
        page.keyboard.press("Space")
        expect(after).to_be_focused()
        expect(feature).to_be_checked()
        assert page.evaluate(fitted_card) == ["feature=width", "Posterior draws", ["4", "6"]]
        assert graph.evaluate(geometry) == initial
        page.set_viewport_size({"width": 390, "height": 844})
        expect(inspector.get_by_role("button", name="Close")).to_be_in_viewport()
        expect(feature).to_be_checked()
        page.wait_for_function(
            """() => [...document.querySelectorAll(".js-plotly-plot")].every(
                plot => plot._fullLayout.width === plot.clientWidth
            )"""
        )
        assert graph.evaluate(geometry) == initial
        page.set_viewport_size({"width": 1280, "height": 900})
        expect(feature).to_be_checked()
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

        inspector.get_by_text("Close relationship plot", exact=True).click()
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
        coordinate_radios(inspector, "Axis 1", "1").check()
        after.click()
        expect(coordinate_radios(inspector, "coef_dim_0", "1")).to_be_checked()
        hist = inspector.locator(".js-plotly-plot").last
        assert hist.evaluate("el => el.data[0].x") == [110, 111]

        inspector = open_variable(page, "repeated")
        open_coordinate_detail(inspector)
        site = coordinate_radios(inspector, "site").nth(1)
        site.check()
        after.click()
        expect(site).to_be_checked()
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
        site.check()
        assert hist.evaluate("el => el.data[0].x") == [-110, -111]
        after.click()

        inspector = open_variable(page, "root")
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
        open_coordinate_detail(inspector)
        origin = coordinate_radios(inspector, "origin", "1")
        destination = coordinate_radios(inspector, "destination", "0")
        origin.check()
        destination.check()
        chart = inspector.locator(".js-plotly-plot").last
        if operation == "switch":
            assert chart.evaluate("el => el.data[0].x") == [3, 13]
            toggle.get_by_role("button", name="After fitting").click()
            assert chart.evaluate("el => el.data[0].x") == [103, 113]
            expect(origin).to_be_checked()
            expect(destination).to_be_checked()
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
        open_coordinate_detail(inspector)
        origin = coordinate_radios(inspector, "origin", "B")
        origin.check()
        toggle.get_by_role("button", name="After fitting").click()
        # Both datasets still identify this axis by its saved name and labels.
        expect(origin).to_be_checked()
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
        open_coordinate_detail(inspector)
        inspector.get_by_role("checkbox", name="Compare prior and posterior").check()
        chart = inspector.locator(".plot").last
        coordinate_radios(inspector, "component", "length").check()
        assert chart.evaluate("el => el.data.map(trace => trace.x)") == [[1], [101]]
        coordinate_radios(inspector, "component", "other").check()
        expect(chart).to_be_hidden()

        # xarray displays offsets 0 and 1 for both unlabelled sources, even after reordering.
        inspector = open_variable(page, "unlabelled")
        open_coordinate_detail(inspector)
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
        open_coordinate_detail(inspector)
        panel = inspector.locator(".draw-details")
        coordinate_radios(panel, "matrix_dim_0", "1").check()
        coordinate_radios(panel, "matrix_dim_1", "0").check()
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
        coordinate_radios(inspector, model_dim or "Axis 1").nth(1).check()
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
        expect(
            coordinate_radios(panel, axis, "1" if model_labels is not None else "2")
        ).to_be_checked()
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
        open_coordinate_detail(inspector)
        coordinate_radios(inspector, "origin", "1").check()
        coordinate_radios(inspector, "destination", "0").check()
        assert inspector.locator(".js-plotly-plot").last.evaluate("el => el.data[0].x") == expected
        line = open_variable(page, "line")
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
        coordinate_radios(inspector, "date", "2026-01-02 00:00:00").check()
        after.click()
        inspector.get_by_text("At one coordinate", exact=True).click()
        expect(
            coordinate_radios(
                inspector.locator(".draw-details"), "date", re.compile(r"^2026-01-02(?:[T ]|$)")
            )
        ).to_be_checked()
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
        expect(coordinate_radios(inspector, "date", "2026-01-02 00:00:00")).to_be_checked()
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
            coordinate_radios(inspector, "site").nth(index).check()
            toggle.get_by_role("button", name="After fitting").click()
            coordinate_view = inspector.locator(
                ".plot-disclosure:not([open]) > summary", has_text="At one coordinate"
            )
            if coordinate_view.count():
                coordinate_view.click()
            expect(chart).to_be_visible()
            compare = inspector.get_by_role("checkbox", name="Compare prior and posterior")
            if index:
                expect(compare).to_be_checked()
                compare.uncheck()
            assert chart.evaluate("el => el.data[0].x") == draws
            compare.check()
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
        coordinate_radios(inspector, "site").nth(1).check()
        toggle.get_by_role("button", name="After fitting").click()
        posterior = inspector.locator("section").filter(
            has=page.get_by_role("heading", name="Posterior draws", exact=True)
        )
        expect(posterior.get_by_role("status")).to_contain_text(
            "selected coordinate is unavailable"
        )
        expect(posterior.locator(".plot")).to_be_hidden()
        coordinate_radios(posterior, "site").nth(1).check()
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
        south = coordinate_radios(inspector, "county", "south")
        north = coordinate_radios(inspector, "county", "north")
        expect(south).to_have_count(2)
        expect(south.first).to_be_checked()
        expect(south.last).to_be_checked()
        forest = inspector.locator(".forest-plot")
        expect(forest.locator(".point")).to_have_count(2)
        assert page.evaluate("""() => {
          const node = model.nodes.find(node => node.name === "alpha");
          return [node.card.lines.at(-1), activeCard(node).lines.at(-1), activeCard(node).kind];
        }""") == ["county=north (1 of 2)", "county × 2", "forest"]
        view = page.get_by_role("group", name="Model view")
        view.get_by_role("button", name="Before fitting").click()
        expect(south).to_be_checked()
        north.check()
        view.get_by_role("button", name="After fitting").click()
        expect(north.first).to_be_checked()
        expect(north.last).to_be_checked()
        draws_plot = inspector.locator(".js-plotly-plot").last
        assert draws_plot.evaluate("el => el.data[0].x") == [1, 1.5]
        south.last.check()
        expect(south.first).to_be_checked()
        expect(south.last).to_be_checked()
        assert draws_plot.evaluate("el => el.data[0].x") == [2, 2.5]
        page.keyboard.press("Escape")

        inspector = open_variable(page, "coefficient")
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
        expect(
            named.get_by_role("combobox", name="site_idx").locator("option:checked")
        ).to_have_text("West")
        page.keyboard.press("Escape")

        unnamed = open_variable(page, "other_wait")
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
        expect(alpha.get_by_role("combobox", name="county").locator("option:checked")).to_have_text(
            "County 00"
        )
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
        expect(alpha.get_by_role("combobox", name="county").locator("option:checked")).to_have_text(
            "County 84"
        )
        page.keyboard.press("Escape")

        scale = open_variable(page, "scale")
        expect(scale.locator(".forest-plot")).to_be_visible()
        expect(scale.get_by_role("combobox", name="county").locator("option:checked")).to_have_text(
            "County 84"
        )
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
        expect(coordinate_radios(inspector, "group")).to_have_count(2)
        coordinate_radios(inspector, "group", "<south>").check()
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
            coordinate_radios(alpha, "county", labels[2]).check()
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
        expect(coordinate_radios(mu, "time")).to_have_count(3)
        coordinate_radios(mu, "time", "2").check()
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
