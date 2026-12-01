"""Consistency of the web page with the code that calibrated it."""

import json
import re
from pathlib import Path

WEB = Path(__file__).resolve().parent.parent / "web"


def test_page_loads_the_runtime_version_the_calibration_used():
    """The page must run the same onnxruntime-web as the Node calibration: int8 results differ between builds."""
    page = (WEB / "index.qmd").read_text()
    match = re.search(r'ORT_VERSION = "([^"]+)"', page)
    assert match, "index.qmd must define ORT_VERSION"
    package = json.loads((WEB / "package.json").read_text())
    assert package["devDependencies"]["onnxruntime-web"] == match.group(1)
    lock = json.loads((WEB / "package-lock.json").read_text())
    assert lock["packages"]["node_modules/onnxruntime-web"]["version"] == match.group(1)


def test_page_assets_exist():
    calibration = json.loads((WEB / "assets" / "calibration.json").read_text())
    assert calibration["model"]["precision"] == "int8"
    for example in json.loads((WEB / "assets" / "examples.json").read_text()):
        assert (WEB / example["file"]).exists()
