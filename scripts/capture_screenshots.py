"""Re-take the README screenshots against a running server.

The pictures in media/ are the first thing anyone opening the repository sees, so
a stale one contradicts the documentation more loudly than a stale paragraph. The
results-page shot in particular used to show every card reading "R 27% / 27%",
which is exactly the display defect that was fixed -- the README's own headline
image was an illustration of the bug.

    docker compose up -d                              # or start the backend
    python scripts/capture_screenshots.py http://localhost:8000

Needs playwright (`pip install playwright && playwright install chromium`), which
is a dev-only dependency and deliberately not in backend/requirements.txt: the
container never takes screenshots of itself.
"""

from __future__ import annotations

import os
import sys

MEDIA = os.path.join(os.path.dirname(__file__), "..", "media")

VIEWPORT = {"width": 1280, "height": 900}
QUERY = "a dog on grass"


def main(base: str) -> int:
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

        # Search on submit, which is what the box does now -- it stopped firing
        # while the user types, so filling the field alone renders nothing.
        page.fill("input[type='text']", QUERY)
        page.keyboard.press("Enter")
        page.wait_for_selector("[data-testid='pipeline-stats']", timeout=60_000)
        page.wait_for_timeout(1500)  # let the thumbnails paint
        results = os.path.join(MEDIA, "results-page.png")
        page.screenshot(path=results)
        print(f"wrote {results}")

        # The preview, with the overlay and the measured localisation line under it.
        page.click("button[aria-label^='Preview']")
        page.wait_for_selector("[data-testid='heatmap-method']", timeout=60_000)
        page.wait_for_timeout(1000)
        modal = os.path.join(MEDIA, "heatmap-modal.png")
        page.screenshot(path=modal)
        print(f"wrote {modal}")

        browser.close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"))
