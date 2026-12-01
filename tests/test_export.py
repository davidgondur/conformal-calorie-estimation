"""ONNX export of a tiny fine-tuned run: parity with PyTorch and the int8 model."""

import numpy as np
import pytest
import torch
from conftest import tiny
from PIL import Image

from conformal_calorie_estimation.data import image_path
from conformal_calorie_estimation.export import (
    export_run,
    export_wrapper,
    onnx_outputs,
    onnx_predict,
    onnx_transform,
    session,
    with_calibration_from,
)
from conformal_calorie_estimation.finetune import train


@pytest.fixture
def exported(root, tmp_path):
    run = train(tiny(root, tmp_path, name="run", epochs=1, save_weights=True))
    for k in range(5):
        train(tiny(root, tmp_path, name=f"run_fold{k}", epochs=1, fold=k))
    return run, export_run(run, tmp_path / "onnx", num_workers=0)


def test_fp32_onnx_matches_pytorch(exported):
    run, paths = exported
    x = torch.rand(3, 3, 32, 32)
    with torch.inference_mode():
        ref_pred, ref_emb = export_wrapper(run)(x)
    pred, emb = onnx_predict(session(paths["fp32"]), x.numpy())
    assert pred.shape == (3,) and emb.shape == (3, 192)
    np.testing.assert_allclose(pred, ref_pred.numpy(), atol=1e-4)
    np.testing.assert_allclose(emb, ref_emb.numpy(), atol=1e-4)


def test_int8_is_smaller_and_predicts_every_partition(exported, tmp_path):
    run, paths = exported
    assert paths["int8"].stat().st_size < paths["fp32"].stat().st_size / 2
    fp32, int8 = onnx_outputs(run, "fp32", tmp_path / "onnx"), onnx_outputs(run, "int8", tmp_path / "onnx")
    for part, ids in int8.parts.items():
        assert int8.pred_log[part].shape == (len(ids),) and int8.emb[part].shape == (len(ids), 192)
    # The honest training data still comes from the PyTorch fold runs.
    np.testing.assert_array_equal(int8.honest_residual, fp32.honest_residual)


def test_with_calibration_from_swaps_only_calib(exported, tmp_path):
    run, _ = exported
    fp32, int8 = onnx_outputs(run, "fp32", tmp_path / "onnx"), onnx_outputs(run, "int8", tmp_path / "onnx")
    mixed = with_calibration_from(int8, fp32)
    assert mixed.pred_log["calib"] is fp32.pred_log["calib"] and mixed.emb["calib"] is fp32.emb["calib"]
    assert mixed.pred_log["test"] is int8.pred_log["test"] and mixed.emb["val"] is int8.emb["val"]


def test_saved_predictions_are_single_image_predictions(exported, root, tmp_path):
    """Dynamic int8 depends on the batch; the saved outputs must be what one photo gives."""
    run, paths = exported
    int8 = onnx_outputs(run, "int8", tmp_path / "onnx")
    sess = session(paths["int8"])
    for i, dish_id in enumerate(int8.parts["test"]):
        x = onnx_transform(32)(Image.open(image_path(root, dish_id)).convert("RGB")).numpy()[None]
        assert onnx_predict(sess, x)[0][0] == pytest.approx(int8.pred_log["test"][i], abs=1e-6)
