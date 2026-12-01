"""The browser code (web/lib/*.js, run with Node) against the Python reference."""

import shutil

import numpy as np
import pytest
from conftest import tiny
from PIL import Image

from conformal_calorie_estimation.adaptive import PointModelOutputs, fit_difficulty
from conformal_calorie_estimation.conformal import (
    log_scale_interval,
    normalized_interval,
)
from conformal_calorie_estimation.demo import (
    WEB,
    calibration_scores,
    demo_payload,
    difficulty_linear,
    js_intervals,
    js_predict,
    js_preprocess,
    select_examples,
)
from conformal_calorie_estimation.export import (
    export_fp32,
    onnx_predict,
    onnx_transform,
    session,
)
from conformal_calorie_estimation.finetune import train

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is needed to run the browser code")


@pytest.mark.parametrize(
    ("h", "w", "channels"),
    [
        (480, 640, 4),  # Nutrition5k photo, RGBA as from a canvas
        (640, 480, 3),  # portrait, RGB
        (480, 637, 4),  # crop offset 36.5: Python rounds it to 36, not 37
        (100, 150, 4),  # upscaling
        (224, 300, 4),  # height already at size: horizontal pass only
        (1000, 333, 4),
    ],
)
def test_preprocess_matches_the_python_transform(h, w, channels):
    rng = np.random.default_rng(h * w)
    # Smooth gradients plus noise, so both the filter and the rounding matter.
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.stack([xx / w, yy / h, (xx + yy) / (w + h)], axis=-1) * 200
    img = np.clip(base + rng.normal(0, 25, (h, w, 3)), 0, 255).astype(np.uint8)
    ref = onnx_transform(224)(Image.fromarray(img)).numpy()
    pixels = img if channels == 3 else np.concatenate([img, np.full((h, w, 1), 255, np.uint8)], axis=2)
    np.testing.assert_array_equal(js_preprocess(pixels), ref)  # bit for bit


def _outputs(seed=0, dim=6):
    """Heteroscedastic synthetic outputs: the error grows with the first embedding feature."""
    rng = np.random.default_rng(seed)
    sizes = {"train": 200, "val": 60, "calib": 120, "test": 40}
    parts, kcal, pred, emb = {}, {}, {}, {}
    for p, n in sizes.items():
        e = rng.normal(size=(n, dim))
        log_y = rng.uniform(4, 7, n)
        parts[p] = [f"{p}{i}" for i in range(n)]
        kcal[p], emb[p] = np.expm1(log_y), e
        pred[p] = log_y + rng.normal(0, 1, n) * 0.1 * np.exp(0.5 * e[:, 0])
    return PointModelOutputs(
        dishes=None, parts=parts, kcal=kcal, pred_log=pred, emb=emb,
        honest_residual=np.abs(np.log1p(kcal["train"]) - pred["train"]), honest_emb=emb["train"],
    )


def test_difficulty_folds_into_one_linear_map():
    out = _outputs()
    fit = fit_difficulty(out)
    w, b = difficulty_linear(fit)
    np.testing.assert_allclose(out.emb["test"] @ w + b, fit.model.predict(out.emb["test"]), rtol=1e-10, atol=1e-10)


def test_browser_intervals_match_python():
    out = _outputs()
    fit = fit_difficulty(out)
    payload = demo_payload(out, fit, {})
    assert payload["scores"]["normalized"] == sorted(payload["scores"]["normalized"])
    alphas = [0.05, 0.1, 0.3, 0.005]  # the last one is too small for 120 dishes: infinite interval
    js = js_intervals(payload, out.pred_log["test"], out.emb["test"], alphas)
    y, p, e = out.kcal["calib"], out.pred_log["calib"], out.emb["calib"]
    for k, a in enumerate(alphas):
        lo, hi = normalized_interval(y, p, fit.sigma(e), out.pred_log["test"], fit.sigma(out.emb["test"]), a)
        np.testing.assert_allclose(js["normalized"][k], np.stack([lo, hi], axis=1), rtol=1e-9)
        lo, hi = log_scale_interval(y, p, out.pred_log["test"], a)
        np.testing.assert_allclose(js["multiplicative"][k], np.stack([lo, hi], axis=1), rtol=1e-9)
    assert np.isinf(js["normalized"][-1][:, 1]).all()


def test_calibration_scores_use_the_given_outputs():
    out = _outputs()
    fit = fit_difficulty(out)
    s = calibration_scores(out, fit)
    r = np.abs(np.log1p(out.kcal["calib"]) - out.pred_log["calib"])
    np.testing.assert_allclose(s["multiplicative"], np.sort(r))
    np.testing.assert_allclose(s["normalized"], np.sort(r / fit.sigma(out.emb["calib"])))


def test_examples_cover_every_quartile_and_include_a_miss():
    rng = np.random.default_rng(0)
    pred = rng.uniform(0, 800, 400)
    covered = rng.random(400) > 0.05
    picks = select_examples(pred, covered, per_group=3)
    assert picks == select_examples(pred, covered, per_group=3)  # deterministic
    edges = np.quantile(pred, [0.25, 0.5, 0.75])
    assert np.bincount(np.digitize(pred[picks], edges), minlength=4).tolist() == [3, 3, 3, 3]
    assert not covered[picks].all()


@pytest.mark.skipif(not (WEB / "node_modules" / "onnxruntime-web").exists(), reason="run npm install in web/")
def test_browser_runtime_matches_python_in_fp32(root, tmp_path):
    """onnxruntime-web (WebAssembly) and native ONNX Runtime agree in fp32."""
    run = train(tiny(root, tmp_path, name="run", epochs=1, save_weights=True))
    path = tmp_path / "run_fp32.onnx"
    export_fp32(run, path)
    rng = np.random.default_rng(0)
    images = [rng.integers(0, 256, (30 + k, 40, 4), dtype=np.uint8) for k in range(3)]
    pred, emb = js_predict(path, images, size=32)
    sess = session(path)
    for k, img in enumerate(images):
        x = onnx_transform(32)(Image.fromarray(img[..., :3])).numpy()[None]
        p, e = onnx_predict(sess, x)
        np.testing.assert_allclose(pred[k], p[0], atol=1e-5)
        np.testing.assert_allclose(emb[k], e[0], atol=1e-5)
