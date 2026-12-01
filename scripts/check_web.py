"""Check the built web page in a real browser (Chromium, through Playwright).

    cd web && quarto render && cd ..
    uv run --with playwright python scripts/check_web.py        # needs: playwright install chromium

Serves ``web/_site``, opens the page, waits for the model, clicks every
example photo and requires the page's prediction to equal the one the
calibration was computed with (``web_outputs``: the same preprocessing and
WebAssembly runtime, run in Node). Also fails on any console error, and
saves a screenshot to ``/tmp/n5k_web.png``.
"""

import functools
import http.server
import json
import sys
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

from conformal_calorie_estimation.demo import web_outputs

PROJECT = Path(__file__).resolve().parent.parent
SITE = PROJECT / "web" / "_site"


def main() -> int:
    calibration = json.loads((SITE / "assets" / "calibration.json").read_text())
    examples = json.loads((SITE / "assets" / "examples.json").read_text())
    reference = web_outputs(PROJECT / "models" / calibration["model"]["run"], PROJECT / "models" / "onnx",
                            calibration["model"]["precision"])
    expected = {d: float(p) for d, p in zip(reference.parts["test"], reference.pred_log["test"], strict=True)}

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(SITE))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/index.html"

    errors, failures = [], []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(url)
        try:
            page.locator("span.demo-muted", has_text="Modelo cargado").wait_for(timeout=120_000)
        except Exception:
            page.screenshot(path="/tmp/n5k_web.png", full_page=True)
            print("\n".join(["model never loaded; console errors:", *errors]))
            raise
        buttons = page.locator(".demo-grid button")
        for i, example in enumerate(examples):
            buttons.nth(i).click()
            page.wait_for_function(
                f"globalThis.__lastPrediction?.source?.kind === 'example' && globalThis.__lastPrediction.source.index === {i}",
                timeout=30_000,
            )
            got = page.evaluate("globalThis.__lastPrediction.predLog")
            want = expected[example["dish_id"]]
            status = "ok" if abs(got - want) <= 1e-6 else "MISMATCH"
            print(f"example {i:2d} {example['dish_id']}: page {got:.6f}  reference {want:.6f}  {status}")
            if status != "ok":
                failures.append(example["dish_id"])
        page.screenshot(path="/tmp/n5k_web.png", full_page=True)
        browser.close()
    server.shutdown()

    for e in errors:
        print("console error:", e)
    print(f"{len(examples) - len(failures)}/{len(examples)} examples match; {len(errors)} console errors")
    return 1 if failures or errors else 0


if __name__ == "__main__":
    sys.exit(main())
