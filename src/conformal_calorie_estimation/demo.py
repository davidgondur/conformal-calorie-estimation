"""Assets for the browser demo, and checks that the browser code matches Python.

    uv run n5k-demo-assets              # -> web/assets/*.json, web/examples/*.png

``calibration.json`` holds everything the browser needs besides the ONNX
model to turn its two outputs into an interval for any alpha:

- the difficulty model, folded into one linear map of the embedding
  (``log sigma = w . e + b``) and its floor;
- the sorted calibration scores of the normalized and multiplicative
  variants, computed from the deployed model's own predictions of ``calib``
  (decision D25).

"The deployed model" means the int8 model run by onnxruntime-web, one photo
at a time, on photos preprocessed by ``web/lib/preprocess.js``. Native ONNX
Runtime gives different int8 results, so those predictions are made in Node
with the same WebAssembly runtime as the browser (``web_outputs``).
``js_preprocess``, ``js_intervals`` and ``js_predict`` run the browser code
through Node so tests can compare both sides.
"""

import argparse
import json
import shutil
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from .adaptive import DifficultyFit, PointModelOutputs, fit_difficulty
from .conformal import coverage
from .data import image_path
from .export import onnx_outputs, onnx_paths, onnx_transform
from .finetune import load_config

PROJECT = Path(__file__).resolve().parents[2]
WEB = PROJECT / "web"
HARNESS = WEB / "tests" / "harness.mjs"
DEMO_VARIANTS = ("normalized", "multiplicative")


def difficulty_linear(fit: DifficultyFit) -> tuple[np.ndarray, float]:
    """The scaler + ridge pipeline of ``fit`` as one linear map: ``log sigma = w . e + b``."""
    scaler, ridge = fit.model[0], fit.model[-1]
    w = ridge.coef_ / scaler.scale_
    return w, float(ridge.intercept_ - w @ scaler.mean_)


def calibration_scores(out: PointModelOutputs, difficulty: DifficultyFit) -> dict[str, np.ndarray]:
    """Sorted conformal scores of ``calib`` for the variants the demo offers."""
    r = np.abs(np.log1p(out.kcal["calib"]) - out.pred_log["calib"])
    return {
        "normalized": np.sort(r / difficulty.sigma(out.emb["calib"])),
        "multiplicative": np.sort(r),
    }


def demo_payload(deployed: PointModelOutputs, difficulty: DifficultyFit, meta: dict) -> dict:
    """The contents of ``calibration.json``."""
    w, b = difficulty_linear(difficulty)
    return {
        **meta,
        "difficulty": {"weights": w.tolist(), "bias": b, "floor": difficulty.floor},
        "scores": {v: s.tolist() for v, s in calibration_scores(deployed, difficulty).items()},
    }


def normalized_bounds(payload: dict, pred_log: np.ndarray, emb: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """The normalized interval exactly as ``conformal.js`` computes it from ``payload``."""
    d = payload["difficulty"]
    sigma = np.maximum(np.exp(emb @ np.array(d["weights"]) + d["bias"]), d["floor"])
    scores = payload["scores"]["normalized"]
    k = int(np.ceil((len(scores) + 1) * (1 - alpha)))
    half = (np.inf if k > len(scores) else scores[k - 1]) * sigma
    return np.expm1(pred_log - half).clip(0), np.expm1(pred_log + half)


def select_examples(pred_kcal: np.ndarray, covered: np.ndarray, per_group: int = 3, n_groups: int = 4, seed: int = 0) -> list[int]:
    """Indices of example dishes: ``per_group`` from each quartile of predicted kcal.

    Deterministic for a seed. If none of the picks is a miss, one pick in the
    quartile with the most misses is swapped for a miss, so the demo shows
    that intervals can fail.
    """
    rng = np.random.default_rng(seed)
    edges = np.quantile(pred_kcal, np.linspace(0, 1, n_groups + 1)[1:-1])
    group = np.digitize(pred_kcal, edges)
    picks = {g: list(rng.choice(np.flatnonzero(group == g), per_group, replace=False)) for g in range(n_groups)}
    if covered[[i for p in picks.values() for i in p]].all() and not covered.all():
        g = max(range(n_groups), key=lambda g: int(np.sum(~covered[group == g])))
        picks[g][-1] = int(rng.choice(np.flatnonzero((group == g) & ~covered)))
    return sorted(int(i) for p in picks.values() for i in p)


WEB_PARTS = ("calib", "test")


def web_outputs(run_dir: Path, onnx_dir: Path, precision: str = "int8") -> PointModelOutputs:
    """The run's outputs with ``calib`` and ``test`` predicted as the browser does.

    Predictions come from ``js_predict`` (``preprocess.js`` + onnxruntime-web)
    and are cached next to the model as ``<run>_<precision>_web.npz``. The
    other partitions keep the native ONNX predictions; the demo does not use them.
    """
    native = onnx_outputs(run_dir, precision, onnx_dir)
    model = onnx_paths(run_dir, onnx_dir)[precision]
    cache = model.with_name(f"{model.stem}_web.npz")
    if cache.exists() and cache.stat().st_mtime >= model.stat().st_mtime:
        saved = dict(np.load(cache))
    else:
        root = load_config(run_dir).root
        saved = {}
        for part in WEB_PARTS:
            images = [np.asarray(Image.open(image_path(root, i)).convert("RGBA")) for i in native.parts[part]]
            pred, emb = js_predict(model, images)
            saved |= {f"{part}_ids": np.array(native.parts[part]), f"{part}_pred": pred, f"{part}_emb": emb}
        np.savez(cache, **saved)
    for part in WEB_PARTS:
        if saved[f"{part}_ids"].tolist() != native.parts[part]:
            raise ValueError(f"{cache}: {part} ids do not match the project partitions")
    return replace(
        native,
        pred_log={**native.pred_log, **{p: saved[f"{p}_pred"] for p in WEB_PARTS}},
        emb={**native.emb, **{p: saved[f"{p}_emb"] for p in WEB_PARTS}},
    )


def build_demo_assets(run_dir: Path, onnx_dir: Path, web_dir: Path = WEB, precision: str = "int8",
                      metrics_path: Path | None = None) -> dict[str, Path]:
    """Write everything the web page reads besides the ONNX model.

    - ``assets/calibration.json``: scores and difficulty model (see module docstring).
    - ``assets/test_predictions.json``: the deployed model's prediction, difficulty
      and true kcal for every test dish, for the live coverage check.
    - ``examples/*.png`` and ``assets/examples.json``: example photos of test dishes.
    - ``assets/results.json``: the numbers the page quotes, taken from
      ``docs/figures/metrics.json`` when it exists.

    The difficulty model is fitted once on the fp32 outputs, as in
    notebooks/quantization.py; the scores and test predictions come from the
    deployed model as the browser runs it (``web_outputs``).
    """
    difficulty = fit_difficulty(onnx_outputs(run_dir, "fp32", onnx_dir))
    deployed = web_outputs(run_dir, onnx_dir, precision)
    meta = {
        "model": {
            "file": onnx_paths(run_dir, onnx_dir)[precision].name,
            "input": "image",
            "outputs": ["pred_log", "emb"],
            "size": 224,
            "run": Path(run_dir).name,
            "precision": precision,
        },
        "n_calib": len(deployed.parts["calib"]),
    }
    assets, examples_dir = Path(web_dir) / "assets", Path(web_dir) / "examples"
    assets.mkdir(parents=True, exist_ok=True)
    paths = {"calibration": assets / "calibration.json"}
    payload = demo_payload(deployed, difficulty, meta)
    paths["calibration"].write_text(json.dumps(payload))

    pred, emb, kcal = deployed.pred_log["test"], deployed.emb["test"], deployed.kcal["test"]
    sigma = difficulty.sigma(emb)
    paths["test_predictions"] = assets / "test_predictions.json"
    paths["test_predictions"].write_text(json.dumps({"pred_log": pred.tolist(), "sigma": sigma.tolist(), "kcal": kcal.tolist()}))

    lo, hi = normalized_bounds(payload, pred, emb, 0.1)
    picks = select_examples(np.expm1(pred).clip(0), (kcal >= lo) & (kcal <= hi))
    if examples_dir.exists():
        for old in examples_dir.glob("*.png"):
            old.unlink()
    examples_dir.mkdir(parents=True, exist_ok=True)
    root = load_config(run_dir).root
    examples = []
    for n, i in enumerate(picks):
        dish_id = deployed.parts["test"][i]
        name = f"example_{n:02d}.png"
        shutil.copyfile(image_path(root, dish_id), examples_dir / name)
        dish = deployed.dishes[dish_id]
        examples.append({
            "file": f"examples/{name}", "dish_id": dish_id, "kcal": dish.calories, "mass": dish.mass,
            "ingredients": [{"name": g.name, "grams": g.grams, "kcal": g.calories} for g in dish.ingredients],
        })
    paths["examples"] = assets / "examples.json"
    paths["examples"].write_text(json.dumps(examples, ensure_ascii=False))

    metrics_path = metrics_path or PROJECT / "docs" / "figures" / "metrics.json"
    if metrics_path.exists():
        paths["results"] = assets / "results.json"
        paths["results"].write_text(json.dumps(page_results(json.loads(metrics_path.read_text())), ensure_ascii=False))
    return paths


def page_results(metrics: dict) -> dict:
    """The subset of ``metrics.json`` that the web page quotes or plots."""
    keep = {
        "n": metrics["n"],
        "alpha": metrics["alpha"],
        "frozen": {"mae": metrics["mae"], "variants": metrics["adaptive"]["variants"],
                   "spearman_val": metrics["adaptive"]["difficulty"]["spearman_val"],
                   "by_predicted": metrics["adaptive"]["by_predicted"]},
        "resampling": {k: metrics["resampling"][k] for k in ("n_reps", "theory_mean", "theory_sd")},
    }
    if metrics.get("finetune"):
        keep["finetune"] = {k: metrics["finetune"][k] for k in (
            "search", "best_recipe", "point", "variants_frozen", "variants_finetuned", "variants_dinov3",
            "spearman_finetuned", "resampled_export", "export_seed")}
    if metrics.get("quantization"):
        keep["quantization"] = metrics["quantization"]
    if metrics.get("browser_check"):
        keep["browser_check"] = metrics["browser_check"]
    return keep


# --------------------------------------------------------------------------
# Running the browser code from Python
# --------------------------------------------------------------------------


def _node(*args: str) -> str:
    return subprocess.run(["node", str(HARNESS), *args], check=True, capture_output=True, text=True).stdout


def js_preprocess(pixels: np.ndarray, size: int = 224) -> np.ndarray:
    """``preprocess.js`` on an (h, w, 3 or 4) uint8 image: float32 (3, size, size)."""
    h, w, channels = pixels.shape
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in.u8", Path(tmp) / "out.f32"
        np.ascontiguousarray(pixels, dtype=np.uint8).tofile(src)
        _node("preprocess", str(src), str(h), str(w), str(channels), str(size), str(dst))
        return np.fromfile(dst, dtype=np.float32).reshape(3, size, size)


def js_intervals(
    payload: dict, pred_log: np.ndarray, emb: np.ndarray, alphas, variants=DEMO_VARIANTS
) -> dict[str, np.ndarray]:
    """``conformal.js`` intervals: ``{variant: array (n_alphas, n, 2)}`` of (lower, upper) in kcal."""
    with tempfile.TemporaryDirectory() as tmp:
        cal, cases = Path(tmp) / "calibration.json", Path(tmp) / "cases.json"
        cal.write_text(json.dumps(payload))
        cases.write_text(json.dumps({
            "alphas": list(alphas), "variants": list(variants),
            "pred_log": np.asarray(pred_log, dtype=float).tolist(), "emb": np.asarray(emb, dtype=float).tolist(),
        }))
        result = json.loads(_node("intervals", str(cal), str(cases)))
    return {v: np.array(r, dtype=float) for v, r in result.items()}


def js_predict(model_path: Path, images: list[np.ndarray], size: int = 224, chunk: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """The browser path on RGBA photos: ``preprocess.js`` + onnxruntime-web, one photo at a time.

    Needs ``npm install`` in ``web/``. Returns predictions ``(n,)`` and embeddings ``(n, dim)``.
    """
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        src, shapes, dst = Path(tmp) / "images.u8", Path(tmp) / "shapes.json", Path(tmp) / "out.f32"
        for start in range(0, len(images), chunk):
            batch = images[start:start + chunk]
            with src.open("wb") as f:
                for img in batch:
                    np.ascontiguousarray(img, dtype=np.uint8).tofile(f)
            shapes.write_text(json.dumps([list(img.shape[:2]) for img in batch]))
            _node("predict", str(model_path), str(src), str(shapes), str(size), str(dst))
            rows.append(np.fromfile(dst, dtype=np.float32).reshape(len(batch), -1))
    out = np.concatenate(rows)
    return out[:, 0], out[:, 1:]


def check_browser_pipeline(run_dir: Path, onnx_dir: Path, payload: dict, n: int | None = None, seed: int = 0) -> dict:
    """Evidence that the browser sees and computes what was calibrated.

    - Preprocessing: ``preprocess.js`` against the Python transform on real
      ``test`` photos (number of photos that match bit for bit).
    - Runtime: how far the browser's int8 predictions are from native ONNX
      Runtime's, and the same for fp32. This is why calibration uses the
      browser runtime.
    - Coverage of the shipped calibration on the browser's test predictions.
    """
    precision = payload["model"]["precision"]
    native = onnx_outputs(run_dir, precision, onnx_dir)
    web = web_outputs(run_dir, onnx_dir, precision)
    ids = native.parts["test"]
    idx = np.arange(len(ids)) if n is None else np.sort(np.random.default_rng(seed).choice(len(ids), n, replace=False))
    root, size = load_config(run_dir).root, payload["model"]["size"]
    tf = onnx_transform(size)
    identical = 0
    fp32_images = []
    for i in idx:
        img = Image.open(image_path(root, ids[i]))
        rgba = np.asarray(img.convert("RGBA"))
        identical += bool(np.array_equal(js_preprocess(rgba, size), tf(img.convert("RGB")).numpy()))
        fp32_images.append(rgba)
    fp32_web, _ = js_predict(onnx_paths(run_dir, onnx_dir)["fp32"], fp32_images[:32])
    fp32_native = onnx_outputs(run_dir, "fp32", onnx_dir).pred_log["test"][idx[:32]]
    lo, hi = normalized_bounds(payload, web.pred_log["test"], web.emb["test"], 0.1)
    return {
        "n": len(idx),
        "preprocessing_identical": identical,
        "int8_runtime_max_diff": float(np.max(np.abs(web.pred_log["test"] - native.pred_log["test"]))),
        "int8_runtime_median_diff": float(np.median(np.abs(web.pred_log["test"] - native.pred_log["test"]))),
        "fp32_runtime_max_diff": float(np.max(np.abs(fp32_web - fp32_native))),
        "coverage_test_90": coverage(web.kcal["test"], lo, hi),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, default=Path("models/dinov2_s0"))
    parser.add_argument("--onnx-dir", type=Path, default=Path("models/onnx"))
    parser.add_argument("--web-dir", type=Path, default=WEB)
    parser.add_argument("--precision", choices=("fp32", "int8"), default="int8")
    parser.add_argument("--check", type=int, nargs="?", const=-1, default=None, metavar="N",
                        help="also run the browser path on N test photos (all if N is omitted)")
    args = parser.parse_args(argv)
    paths = build_demo_assets(args.run, args.onnx_dir, args.web_dir, args.precision)
    for name, path in paths.items():
        print(f"{name}: {path} ({path.stat().st_size / 1024:.0f} KB)")
    if args.check is not None:
        payload = json.loads(paths["calibration"].read_text())
        print(json.dumps(check_browser_pipeline(args.run, args.onnx_dir, payload, None if args.check < 0 else args.check), indent=1))


if __name__ == "__main__":
    main()
