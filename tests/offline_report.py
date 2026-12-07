"""Run explicitly with Playwright and the installed wheel."""

import arviz as az
from playwright.sync_api import expect, sync_playwright

from pymc_visualizer import export_html


def test_offline_wheel_report(tmp_path, hierarchical_model, probability_name):
    observations = 100_000
    small = export_html(hierarchical_model(), tmp_path / "small.html")
    isolated = tmp_path / "isolated"
    isolated.mkdir()
    model = hierarchical_model(repeats=observations // 5)
    draws = az.from_dict(
        posterior={"offset": [[[1.0, 3.0], [2.0, 4.0]]]},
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
        expect(inspector.get_by_text(probability_name, exact=True)).to_have_count(2)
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
        expect(inspector.locator("code")).to_have_text(
            f"{probability_name} = sigmoid(offset[group_index])"
        )
        expect(inspector.get_by_role("button", name="Close")).to_be_focused()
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
        assert inspector.locator(".plot").evaluate("el => Array.from(el.data[0].x)") == [3, 4]

        assert requests == [report.as_uri()]
        assert not errors, errors
        browser.close()
