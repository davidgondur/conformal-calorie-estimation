"""Fine-tuning loop on CPU with a tiny randomly initialised ViT and fake data."""

import csv
import json

import numpy as np
import pytest
from conftest import tiny
from PIL import Image

from conformal_calorie_estimation.finetune import (
    FinetuneConfig,
    build_model,
    make_transforms,
    param_groups,
    train,
    warmup_cosine,
)


def test_full_run_writes_outputs_and_keeps_the_best_epoch(root, tmp_path):
    out = train(tiny(root, tmp_path, name="full"))
    history = list(csv.DictReader((out / "history.csv").open()))
    assert len(history) == 3
    outputs = np.load(out / "outputs.npz")
    best = int(np.argmin([float(r["val_mae"]) for r in history]))
    assert int(outputs["best_epoch"]) == best
    for part in ("train", "val", "calib", "test"):
        n = len(outputs[f"{part}_ids"])
        assert outputs[f"{part}_pred"].shape == (n,) and outputs[f"{part}_emb"].shape == (n, 192)
    assert "oof_ids" not in outputs
    assert not (out / "model.pt").exists()
    assert json.loads((out / "config.json").read_text())["name"] == "full"


def test_fold_run_predicts_the_left_out_groups(root, tmp_path):
    full = np.load(train(tiny(root, tmp_path, name="full", epochs=1)) / "outputs.npz")
    fold = np.load(train(tiny(root, tmp_path, name="fold0", epochs=1, fold=0)) / "outputs.npz")
    train_ids, oof_ids = set(fold["train_ids"]), set(fold["oof_ids"])
    assert oof_ids and not train_ids & oof_ids
    assert train_ids | oof_ids == set(full["train_ids"])
    # Both steps of an incremental scan share a timestamp block of 10_000.
    plates = lambda ids: {int(i[5:]) // 10_000 for i in ids}
    assert not plates(train_ids) & plates(oof_ids)


def test_layer_decay_and_partial_fine_tuning(root, tmp_path):
    cfg = tiny(root, tmp_path, name="x", lr_backbone=1e-4, lr_head=1e-2, layer_decay=0.5)
    model = build_model(cfg)
    lrs = {lr for g in param_groups(model, cfg) for lr in [g["lr"]]}
    assert max(lrs) == 1e-2 and min(lrs) == pytest.approx(1e-4 * 0.5**12)

    partial = tiny(root, tmp_path, name="y", train_last_blocks=2)
    model = build_model(partial)
    trainable = {n.split(".")[0] + ("." + n.split(".")[1] if n.startswith("blocks.") else "")
                 for n, p in model.named_parameters() if p.requires_grad}
    assert trainable == {"blocks.10", "blocks.11", "norm", "head"}


def test_transforms_keep_the_input_size():
    cfg = FinetuneConfig(name="t", model_name="vit_tiny_patch16_224", pretrained=False, img_size=32)
    eval_tf, train_tf = make_transforms(build_model(cfg), 32)
    img = Image.fromarray(np.zeros((30, 40, 3), dtype=np.uint8))
    assert eval_tf(img).shape == train_tf(img).shape == (3, 32, 32)


def test_warmup_cosine():
    assert warmup_cosine(0, 100, 10) == pytest.approx(0.1)
    assert warmup_cosine(10, 100, 10) == pytest.approx(1.0)
    assert warmup_cosine(100, 100, 10) == pytest.approx(0.0)


def test_finetuned_outputs_assemble_honest_train_data_from_folds(root, tmp_path):
    from conformal_calorie_estimation.finetune import finetuned_outputs

    full = train(tiny(root, tmp_path, name="run", epochs=1))
    with pytest.raises(FileNotFoundError):
        finetuned_outputs(full)
    assert finetuned_outputs(full, require_folds=False).honest_emb is None

    for k in range(5):
        train(tiny(root, tmp_path, name=f"run_fold{k}", epochs=1, fold=k))
    out = finetuned_outputs(full)
    n = len(out.parts["train"])
    assert out.honest_emb.shape == (n, 192) and out.honest_residual.shape == (n,)
    # The honest residual of each train dish comes from the fold run that left it out.
    for k in range(5):
        f = np.load(tmp_path / "models" / f"run_fold{k}" / "outputs.npz")
        i = out.parts["train"].index(str(f["oof_ids"][0]))
        expected = abs(np.log1p(out.kcal["train"][i]) - f["oof_pred"][0])
        assert out.honest_residual[i] == pytest.approx(expected)
