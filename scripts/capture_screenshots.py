from __future__ import annotations

import os
import sys

MEDIA = os.path.join(os.path.dirname(__file__), "..", "media")

VIEWPORT = {"width": 1280, "height": 900}
QUERY = "a red double decker bus"


def main(base: str, query: str = QUERY) -> int:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("playwright is not installed. pip install playwright && playwright install chromium")
        return 2

    os.makedirs(MEDIA, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport=VIEWPORT, device_scale_factor=2)
        page.goto(base, wait_until="networkidle")

        page.fill("input[type='text']", query)
        page.keyboard.press("Enter")
        page.wait_for_selector("[data-testid='pipeline-stats']", timeout=60_000)
        page.wait_for_timeout(1500)
        results = os.path.join(MEDIA, "results-page.png")
        page.screenshot(path=results)
        print(f"wrote {results}")

        page.click("button[aria-label^='Preview']")
        page.wait_for_selector("[data-testid='heatmap-method']", timeout=60_000)
        page.wait_for_timeout(1000)
        modal = os.path.join(MEDIA, "heatmap-modal.png")
        page.screenshot(path=modal)
        print(f"wrote {modal}")

        browser.close()
    return 0


if __name__ == "__main__":
    sys.exit(
        main(
            sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000",
            sys.argv[2] if len(sys.argv) > 2 else QUERY,
        )
    )
