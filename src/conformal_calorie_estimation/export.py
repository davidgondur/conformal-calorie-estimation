"""Export a fine-tuned run to ONNX (fp32 and int8) and predict every partition with it.

    uv run n5k-export                       # models/dinov2_s0 -> models/onnx/

The exported graph takes ``image``: float32 ``(n, 3, H, W)`` with values in
[0, 1], already resized and centre-cropped. Normalization by the backbone's
mean and std is inside the graph, so a browser only has to resize and divide
by 255. It returns ``pred_log`` ``(n,)``, the prediction of log1p(kcal), and
``emb`` ``(n, dim)``, the pooled embedding the adaptive intervals need.

The int8 model uses dynamic quantization of the matrix multiplications:
weights are stored as int8 and activations are quantized on the fly, so no
calibration images are needed. The patch-embedding convolution stays in
fp32, because ``ConvInteger`` is not available in every runtime.

Each ONNX model also predicts every partition (``<name>_<precision>.npz``,
same keys as ``outputs.npz``), so the conformal variants can be calibrated
on the exported model itself.
"""

import argparse
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process
from timm.data import resolve_data_config
from torch import nn
from torch.utils.data import DataLoader
from torchvision.transforms import v2

from .adaptive import PointModelOutputs
from .data import Nutrition5kOverhead
from .finetune import build_model, finetuned_outputs, load_config

PRECISIONS = ("fp32", "int8")
OPSET = 17


class ExportWrapper(nn.Module):
    """Normalize a [0, 1] image, then return (log1p(kcal) prediction, embedding)."""

    def __init__(self, model: nn.Module, mean, std):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = (image - self.mean) / self.std
        emb = self.model.forward_head(self.model.forward_features(x), pre_logits=True)
        return self.model.head(emb)[:, 0], emb


def load_finetuned(run_dir: Path) -> nn.Module:
    """The fine-tuned network of a run saved with ``save_weights``, in eval mode on CPU."""
    cfg = load_config(run_dir)
    model = build_model(replace(cfg, pretrained=False))
    model.load_state_dict(torch.load(Path(run_dir) / "model.pt", map_location="cpu"))
    return model.eval()


def export_wrapper(run_dir: Path) -> ExportWrapper:
    model, size = load_finetuned(run_dir), load_config(run_dir).img_size
    data_cfg = resolve_data_config({"input_size": (3, size, size)}, model=model)
    return ExportWrapper(model, data_cfg["mean"], data_cfg["std"]).eval()


def onnx_transform(img_size: int) -> v2.Compose:
    """The eval transform of ``finetune.make_transforms`` without normalization."""
    return v2.Compose([
        v2.PILToTensor(),
        v2.Resize(img_size, interpolation=v2.InterpolationMode.BICUBIC, antialias=True),
        v2.CenterCrop(img_size),
        v2.ToDtype(torch.float32, scale=True),
    ])


def export_fp32(run_dir: Path, path: Path) -> Path:
    wrapper = export_wrapper(run_dir)
    size = load_config(run_dir).img_size
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper, (torch.rand(1, 3, size, size),), str(path), dynamo=False, opset_version=OPSET,
        input_names=["image"], output_names=["pred_log", "emb"],
        dynamic_axes={"image": {0: "n"}, "pred_log": {0: "n"}, "emb": {0: "n"}},
    )
    return path


def quantize_int8(fp32_path: Path, path: Path) -> Path:
    """Dynamic int8 quantization of the MatMul weights."""
    pre = path.with_suffix(".pre.onnx")
    quant_pre_process(str(fp32_path), str(pre))
    quantize_dynamic(str(pre), str(path), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"])
    pre.unlink()
    return path


def session(path: Path, threads: int | None = None) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    if threads is not None:
        opts.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def onnx_predict(sess: ort.InferenceSession, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pred, emb = sess.run(["pred_log", "emb"], {"image": images.astype(np.float32)})
    return pred, emb


def predict_parts(model_path: Path, run_dir: Path, num_workers: int = 8) -> dict[str, np.ndarray]:
    """Predict every partition of the run with an ONNX model: ``outputs.npz``-style arrays.

    One image at a time, as the browser does. With dynamic quantization the
    activation scales are computed over the whole batch, so the int8 output
    for a photo depends on which other photos share its batch; calibrating
    on batched predictions would calibrate a different model.
    """
    cfg = load_config(run_dir)
    out = finetuned_outputs(run_dir, require_folds=False)
    sess = session(model_path)
    arrays = {}
    for part, ids in out.parts.items():
        ds = Nutrition5kOverhead(cfg.root, ids, targets=("calories",), transform=onnx_transform(cfg.img_size), dishes=out.dishes)
        preds, embs = [], []
        for x, _ in DataLoader(ds, batch_size=1, num_workers=num_workers):
            p, e = onnx_predict(sess, x.numpy())
            preds.append(p)
            embs.append(e)
        arrays |= {f"{part}_ids": np.array(ids), f"{part}_pred": np.concatenate(preds), f"{part}_emb": np.concatenate(embs)}
    return arrays


def latency_ms(model_path: Path, img_size: int, n: int = 50, threads: int = 1) -> float:
    """Median single-image latency on CPU, a rough proxy for in-browser inference."""
    sess = session(model_path, threads=threads)
    x = np.random.default_rng(0).random((1, 3, img_size, img_size), dtype=np.float32)
    for _ in range(5):
        onnx_predict(sess, x)
    times = []
    for _ in range(n):
        t = time.perf_counter()
        onnx_predict(sess, x)
        times.append((time.perf_counter() - t) * 1000)
    return float(np.median(times))


def onnx_paths(run_dir: Path, out_dir: Path) -> dict[str, Path]:
    name = Path(run_dir).name
    return {p: Path(out_dir) / f"{name}_{p}.onnx" for p in PRECISIONS}


def export_run(run_dir: Path, out_dir: Path, num_workers: int = 8) -> dict[str, Path]:
    """Export fp32 and int8, then save each model's predictions of every partition."""
    paths = onnx_paths(run_dir, out_dir)
    export_fp32(run_dir, paths["fp32"])
    quantize_int8(paths["fp32"], paths["int8"])
    for path in paths.values():
        np.savez(path.with_suffix(".npz"), **predict_parts(path, run_dir, num_workers=num_workers))
    return paths


def onnx_outputs(run_dir: Path, precision: str, out_dir: Path) -> PointModelOutputs:
    """The run as :class:`PointModelOutputs`, with predictions and embeddings from its ONNX model.

    The honest train residuals and embeddings still come from the PyTorch fold
    runs: they only train the difficulty and quantile models, which are then
    applied to the ONNX embeddings.
    """
    base = finetuned_outputs(run_dir)
    o = np.load(onnx_paths(run_dir, out_dir)[precision].with_suffix(".npz"))
    for part, ids in base.parts.items():
        if o[f"{part}_ids"].tolist() != ids:
            raise ValueError(f"{precision}: saved {part} ids do not match the project partitions")
    return replace(
        base,
        pred_log={p: o[f"{p}_pred"] for p in base.parts},
        emb={p: o[f"{p}_emb"] for p in base.parts},
    )


def with_calibration_from(deployed: PointModelOutputs, calibrated: PointModelOutputs) -> PointModelOutputs:
    """``deployed`` predictions everywhere except ``calib``, which comes from ``calibrated``.

    Models the shortcut of shipping a quantized model with the calibration
    computed on the full-precision one.
    """
    return replace(
        deployed,
        pred_log={**deployed.pred_log, "calib": calibrated.pred_log["calib"]},
        emb={**deployed.emb, "calib": calibrated.emb["calib"]},
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, default=Path("models/dinov2_s0"))
    parser.add_argument("--out-dir", type=Path, default=Path("models/onnx"))
    parser.add_argument("--num-workers", type=int, default=8)
    args = parser.parse_args(argv)
    for p, path in export_run(args.run, args.out_dir, args.num_workers).items():
        print(f"{p}: {path} ({path.stat().st_size / 2**20:.1f} MB)")


if __name__ == "__main__":
    main()
