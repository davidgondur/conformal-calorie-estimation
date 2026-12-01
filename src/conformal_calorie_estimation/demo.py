"""Assets for the browser demo, and checks that the browser code matches Python.

    uv run n5k-demo-assets              # -> web/assets/calibration.json

``calibration.json`` holds everything the browser needs besides the ONNX
model to turn its two outputs into an interval for any alpha:

- the difficulty model, folded into one linear map of the embedding
  (``log sigma = w . e + b``) and its floor;
- the sorted calibration scores of the normalized and multiplicative
  variants, computed from the deployed model's own predictions of ``calib``
  (decision D25).

``web/lib/conformal.js`` and ``web/lib/preprocess.js`` reproduce
``conformal.py`` and the eval transform. ``js_preprocess`` and
``js_intervals`` run them through Node so tests can compare both sides.
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from .adaptive import DifficultyFit, PointModelOutputs, fit_difficulty
from .conformal import coverage
from .data import image_path
from .export import onnx_outputs, onnx_paths, onnx_predict, session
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


def build_demo_assets(run_dir: Path, onnx_dir: Path, out_dir: Path, precision: str = "int8") -> Path:
    """Write ``calibration.json`` for the ``precision`` model of a run.

    The difficulty model is fitted once on the fp32 outputs, as in
    notebooks/quantization.py; the scores come from the deployed model.
    """
    difficulty = fit_difficulty(onnx_outputs(run_dir, "fp32", onnx_dir))
    deployed = onnx_outputs(run_dir, precision, onnx_dir)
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
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "calibration.json"
    path.write_text(json.dumps(demo_payload(deployed, difficulty, meta)))
    return path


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


def check_browser_pipeline(
    run_dir: Path, onnx_dir: Path, payload: dict, n: int | None = None, alpha: float = 0.1, seed: int = 0
) -> dict:
    """Run the browser path on real ``test`` photos and compare it with the Python one.

    Browser path: decoded RGBA photo -> ``preprocess.js`` -> ONNX model ->
    ``conformal.js``. Python path: the predictions saved by ``n5k-export`` and
    the intervals of ``conformal.py`` with the same calibration.
    """
    precision = payload["model"]["precision"]
    out = onnx_outputs(run_dir, precision, onnx_dir)
    ids = out.parts["test"]
    idx = np.arange(len(ids)) if n is None else np.sort(np.random.default_rng(seed).choice(len(ids), n, replace=False))
    sess = session(onnx_paths(run_dir, onnx_dir)[precision])
    root = load_config(run_dir).root
    preds, embs = [], []
    for i in idx:
        rgba = np.asarray(Image.open(image_path(root, ids[i])).convert("RGBA"))
        p, e = onnx_predict(sess, js_preprocess(rgba, payload["model"]["size"])[None])
        preds.append(p[0])
        embs.append(e[0])
    pred, emb = np.array(preds), np.array(embs)
    js = js_intervals(payload, pred, emb, [alpha], ("normalized",))["normalized"][0]
    w, b = np.array(payload["difficulty"]["weights"]), payload["difficulty"]["bias"]
    sigma = np.maximum(np.exp(out.emb["test"][idx] @ w + b), payload["difficulty"]["floor"])
    scores = np.array(payload["scores"]["normalized"])
    k = int(np.ceil((len(scores) + 1) * (1 - alpha)))
    half = scores[k - 1] * sigma
    ref = np.stack([np.expm1(out.pred_log["test"][idx] - half).clip(0), np.expm1(out.pred_log["test"][idx] + half)], axis=1)
    y = out.kcal["test"][idx]
    return {
        "n": len(idx),
        "max_abs_pred_log_diff": float(np.max(np.abs(pred - out.pred_log["test"][idx]))),
        "max_rel_bound_diff": float(np.max(np.abs(js - ref) / np.maximum(ref, 1.0))),
        "coverage_browser": coverage(y, js[:, 0], js[:, 1]),
        "coverage_python": coverage(y, ref[:, 0], ref[:, 1]),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, default=Path("models/dinov2_s0"))
    parser.add_argument("--onnx-dir", type=Path, default=Path("models/onnx"))
    parser.add_argument("--out-dir", type=Path, default=WEB / "assets")
    parser.add_argument("--precision", choices=("fp32", "int8"), default="int8")
    parser.add_argument("--check", type=int, nargs="?", const=-1, default=None, metavar="N",
                        help="also run the browser path on N test photos (all if N is omitted)")
    args = parser.parse_args(argv)
    path = build_demo_assets(args.run, args.onnx_dir, args.out_dir, args.precision)
    print(f"{path} ({path.stat().st_size / 1024:.0f} KB)")
    if args.check is not None:
        payload = json.loads(path.read_text())
        print(json.dumps(check_browser_pipeline(args.run, args.onnx_dir, payload, None if args.check < 0 else args.check), indent=1))


if __name__ == "__main__":
    main()
