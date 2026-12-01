"""Shared fixtures: a fake Nutrition5k tree and a tiny ViT configuration."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from conformal_calorie_estimation.finetune import FinetuneConfig


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """40 dishes in 20 two-step incremental groups: 36 official train, 4 test."""
    (tmp_path / "metadata").mkdir()
    splits = tmp_path / "dish_ids" / "splits"
    splits.mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows, ids = [], []
    for k in range(20):
        t = 10_000 * (k + 1)
        for step, ingr in enumerate(([f"a{k}"], [f"a{k}", "b"])):
            dish_id = f"dish_{t + 10 * step}"
            kcal = float(rng.uniform(50, 500))
            fields = [dish_id, f"{kcal}", "100", "1", "2", "3"]
            for i in ingr:
                fields += [i, i, "50", "10", "1", "1", "1"]
            rows.append(",".join(fields))
            ids.append(dish_id)
            d = tmp_path / "imagery" / "realsense_overhead" / dish_id
            d.mkdir(parents=True)
            Image.fromarray(rng.integers(0, 255, (30, 40, 3), dtype=np.uint8)).save(d / "rgb.png")
    (tmp_path / "metadata" / "dish_metadata_cafe1.csv").write_text("\n".join(rows) + "\n")
    (splits / "depth_train_ids.txt").write_text("\n".join(ids[:36]) + "\n")
    (splits / "depth_test_ids.txt").write_text("\n".join(ids[36:]) + "\n")
    return tmp_path


def tiny(root: Path, tmp_path: Path, **kw) -> FinetuneConfig:
    defaults = {
        "model_name": "vit_tiny_patch16_224", "pretrained": False, "img_size": 32, "epochs": 3,
        "warmup_epochs": 1, "batch_size": 4, "num_workers": 0, "root": str(root), "out_dir": str(tmp_path / "models"),
    }
    return FinetuneConfig(**(defaults | kw))
