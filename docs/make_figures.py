"""Generate the figures and numbers used by the Typst documents in docs/.

    uv run python docs/make_figures.py

Writes SVG charts, photo thumbnails and ``metrics.json`` to ``docs/figures/``.
Reproduces notebooks/baseline.py (seed 0, alpha = 0.1) and adds the
evidence behind the decisions in decisions.typ.
"""

import json
import shutil
from itertools import pairwise
from pathlib import Path

import altair as alt
import numpy as np
import polars as pl
from PIL import Image
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from conformal_calorie_estimation.adaptive import (
    adaptive_intervals,
    baseline_outputs,
    fit_difficulty,
    fit_quantiles,
    pinball_loss,
    resampled_adaptive_coverage,
)
from conformal_calorie_estimation.baseline import (
    RIDGE_ALPHAS,
    fit_log_ridge,
    group_labels,
    mae,
    prepare_baseline,
)
from conformal_calorie_estimation.conformal import (
    conformal_intervals,
    conformal_quantile,
    coverage,
    coverage_by_group,
    coverage_distribution,
    interval_score,
    quantile_groups,
    resampled_coverage,
)
from conformal_calorie_estimation.data import (
    image_path,
    incremental_groups,
    official_splits,
    read_ids,
)
from conformal_calorie_estimation.demo import check_browser_pipeline
from conformal_calorie_estimation.export import (
    latency_ms,
    onnx_outputs,
    onnx_paths,
    onnx_predict,
    onnx_transform,
    session,
    with_calibration_from,
)
from conformal_calorie_estimation.features import DEFAULT_MODEL
from conformal_calorie_estimation.finetune import (
    finetuned_outputs,
    load_config,
    run_summary,
)

PROJECT = Path(__file__).resolve().parent.parent
ROOT = PROJECT / "data" / "nutrition5k"
FEATURES = PROJECT / "data" / "features"
OUT = PROJECT / "docs" / "figures"
MODELS = PROJECT / "models"
ONNX_DIR = MODELS / "onnx"
SEEDS = (0, 1, 2)
SEED, ALPHA = 0, 0.1
N_REPS = 1000
BACKBONES = [  # (label, timm name, input size)
    ("DINOv2-S/14 @ 224", DEFAULT_MODEL, 224),
    ("DINOv3-S/16 @ 224", "vit_small_patch16_dinov3.lvd1689m", 224),
    ("DINOv3-S/16 @ 256", "vit_small_patch16_dinov3.lvd1689m", 256),
]

# Validated with the dataviz palette checker (CVD, contrast, chroma): both pass.
BLUE, ORANGE = "#1B6FA8", "#D4521F"
INK, MUTED, GRID = "#111111", "#5B6270", "#E3E5E8"
MUL, ADD = "multiplicative (log)", "additive (kcal)"
VARIANTS = [MUL, ADD]
LABELS = {"multiplicative": MUL, "additive": ADD}
NORM, CQR = "normalized (log)", "CQR (log)"
ALL_LABELS = {"additive": ADD, "multiplicative": MUL, "normalized": NORM, "cqr": CQR}
# Four-colour palette validated with the dataviz checker (CVD, contrast, chroma).
ALL_COLORS = {MUL: BLUE, ADD: ORANGE, NORM: "#2E8B57", CQR: "#8A4FBF"}


@alt.theme.register("docs", enable=True)
def theme():
    return alt.theme.ThemeConfig({
        "config": {
            "font": "Source Sans 3",
            "view": {"stroke": None},
            "background": "white",
            "axis": {
                "labelColor": MUTED, "titleColor": INK, "titleFontWeight": 500,
                "gridColor": GRID, "domainColor": GRID, "tickColor": GRID,
                "labelFontSize": 11, "titleFontSize": 12,
            },
            "legend": {"labelColor": INK, "titleColor": INK, "labelFontSize": 11, "orient": "top"},
            "header": {"labelColor": INK, "labelFontSize": 12, "titleFontSize": 12},
            "title": {"color": INK, "fontSize": 13, "fontWeight": 600, "anchor": "start"},
        }
    })


def save(chart, name: str) -> None:
    chart.save(OUT / f"{name}.svg")


def thumbnail(dish_id: str, name: str, width: int = 480) -> None:
    img = Image.open(image_path(ROOT, dish_id)).convert("RGB")
    img.thumbnail((width, width))
    img.save(OUT / f"{name}.jpg", quality=88)


def test_intervals(y, pred_log, alpha):
    """Both variants on test, keyed by their document labels."""
    ints = conformal_intervals(y["calib"], pred_log["calib"], pred_log["test"], alpha)
    return {LABELS[v]: lohi for v, lohi in ints.items()}


def grouping_evidence(dishes) -> dict:
    """How well two grouping heuristics respect the official rgb train/test split."""
    splits = ROOT / "dish_ids" / "splits"
    train = set(read_ids(splits / "rgb_train_ids.txt"))
    test = set(read_ids(splits / "rgb_test_ids.txt"))
    ids = sorted((train | test) & dishes.keys(), key=lambda i: dishes[i].timestamp)

    def summary(groups):
        mixed = [g for g in groups if set(g) & train and set(g) & test]
        return {"groups": len(groups), "mixed": len(mixed), "largest": max(map(len, groups))}

    by_time = {}
    for gap in (60, 300, 1800):
        groups = [[ids[0]]]
        for a, b in pairwise(ids):
            if dishes[b].timestamp - dishes[a].timestamp < gap:
                groups[-1].append(b)
            else:
                groups.append([b])
        by_time[str(gap)] = summary(groups)
    return {"subset_rule": summary(incremental_groups(dishes[i] for i in ids)), "time_only": by_time}


def kcal_mae(out, part: str) -> float:
    return mae(out.kcal[part], np.expm1(out.pred_log[part]).clip(0))


def mean_sd(values) -> dict:
    a = np.asarray(values, dtype=float)
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0}


def finetune_section(frozen, frozen_difficulty, frozen_quantiles) -> dict:
    """Fine-tuning results of scripts/finetune_sweep.py, as in notebooks/finetune.py."""
    search = []
    for d in sorted(MODELS.glob("search_*")):
        r = run_summary(d)
        search.append({
            "name": r["name"], "lr": r["lr_backbone"], "all_blocks": r["train_last_blocks"] is None,
            "multitask": r["multitask"], "val_mae": r["best_val_mae"], "best_epoch": r["best_epoch"],
            "history": [h["val_mae"] for h in r["history"]],
        })
    search.sort(key=lambda r: r["val_mae"])
    best = search[0]["name"]

    curves = pl.DataFrame([
        {"run": r["name"], "epoch": e, "val_mae": v, "best": r["name"] == best}
        for r in search for e, v in enumerate(r["history"])
    ])
    chart = (
        alt.Chart(curves).mark_line(strokeWidth=1.4).encode(
            x=alt.X("epoch:Q", title="Epoch"),
            y=alt.Y("val_mae:Q", scale=alt.Scale(domain=[45, 110], clamp=True), title="val MAE (kcal)"),
            color=alt.condition(alt.datum.best, alt.value(BLUE), alt.value("#C9CED6")),
            detail="run:N", order=alt.Order("best:N"),
        ).properties(width=420, height=230)
    )
    save(chart, "finetune_search")

    runs = {
        "dinov2": {s: finetuned_outputs(MODELS / f"dinov2_s{s}") for s in SEEDS},
        "dinov3": {s: finetuned_outputs(MODELS / f"dinov3_s{s}", require_folds=False) for s in SEEDS},
    }
    point = {
        "frozen": {part: kcal_mae(frozen, part) for part in ("val", "test")},
        **{fam: {part: mean_sd([kcal_mae(o, part) for o in outs.values()]) for part in ("val", "test")}
           for fam, outs in runs.items()},
    }
    export_seed = min(SEEDS, key=lambda s: kcal_mae(runs["dinov2"][s], "val"))

    def adaptive_metrics_of(out, difficulty, quantiles):
        ints = adaptive_intervals(out, difficulty, quantiles, ALPHA)
        return {ALL_LABELS[v]: {
            "coverage": coverage(out.kcal["test"], lo, hi),
            "width_median": float(np.median(hi - lo)),
            "interval_score": interval_score(out.kcal["test"], lo, hi, ALPHA),
        } for v, (lo, hi) in ints.items()}

    frozen_variants = adaptive_metrics_of(frozen, frozen_difficulty, frozen_quantiles)
    per_seed, spearman, resampled = {}, {}, None
    for s, out in runs["dinov2"].items():
        difficulty, quantiles = fit_difficulty(out), fit_quantiles(out, ALPHA)
        per_seed[s] = adaptive_metrics_of(out, difficulty, quantiles)
        val_res = np.abs(np.log1p(out.kcal["val"]) - out.pred_log["val"])
        spearman[s] = float(spearmanr(difficulty.sigma(out.emb["val"]), val_res).statistic)
        if s == export_seed:
            r = resampled_adaptive_coverage(out, difficulty, quantiles, n_reps=N_REPS, seed=SEED)
            resampled = {ALL_LABELS[v]: {"mean": float(c.mean()), "sd": float(c.std())} for v, c in r.items()}
    finetuned_variants = {
        v: {k: mean_sd([per_seed[s][v][k] for s in SEEDS]) for k in ("coverage", "width_median", "interval_score")}
        for v in ALL_LABELS.values()
    }
    def base_metrics_of(out):
        ints = conformal_intervals(out.kcal["calib"], out.pred_log["calib"], out.pred_log["test"], ALPHA)
        return {ALL_LABELS[v]: {
            "coverage": coverage(out.kcal["test"], lo, hi),
            "width_median": float(np.median(hi - lo)),
            "interval_score": interval_score(out.kcal["test"], lo, hi, ALPHA),
        } for v, (lo, hi) in ints.items()}

    dinov3_per_seed = [base_metrics_of(out) for out in runs["dinov3"].values()]
    dinov3_variants = {
        v: {k: mean_sd([m[v][k] for m in dinov3_per_seed]) for k in ("coverage", "width_median", "interval_score")}
        for v in (ADD, MUL)
    }

    rows = [
        {"variant": v, "model": model, "metric": metric, "value": value}
        for v in ALL_LABELS.values()
        for model, value_of in (
            ("Frozen DINOv2 + ridge", lambda m, v=v: frozen_variants[v][m]),
            ("Fine-tuned DINOv2", lambda m, v=v: finetuned_variants[v][m]["mean"]),
        )
        for metric, value in (("Interval score", value_of("interval_score")), ("Median width (kcal)", value_of("width_median")))
    ]
    models_scale = alt.Scale(domain=["Frozen DINOv2 + ridge", "Fine-tuned DINOv2"], range=["#A8B0BC", BLUE])
    bars = lambda metric: alt.Chart(pl.DataFrame(rows).filter(pl.col("metric") == metric)).mark_bar(
        cornerRadiusTopLeft=2, cornerRadiusTopRight=2, width=alt.RelativeBandSize(0.85)
    ).encode(
        x=alt.X("variant:N", sort=list(ALL_LABELS.values()), title=None,
                axis=alt.Axis(labelAngle=0, labelExpr="split(datum.label, ' ')")),
        xOffset=alt.XOffset("model:N", sort=models_scale.domain),
        color=alt.Color("model:N", scale=models_scale, title=None),
        y=alt.Y("value:Q", title="kcal" if "width" in metric else "Interval score"),
    ).properties(width=270, height=200, title=metric)
    save(alt.hconcat(bars("Interval score"), bars("Median width (kcal)"), spacing=30), "finetune_variants")

    return {
        "search": [{k: v for k, v in r.items() if k != "history"} for r in search],
        "best_recipe": best,
        # Learning rates as "3e-5" strings: Typst would print 0.00003.
        "best_recipe_lr": f"{search[0]['lr']:.0e}".replace("e-0", "e-"),
        "max_search_lr": f"{max(r['lr'] for r in search):.0e}".replace("e-0", "e-"),
        "point": point,
        "export_seed": export_seed,
        "variants_frozen": frozen_variants,
        "variants_finetuned": finetuned_variants,
        "variants_dinov3": dinov3_variants,
        "spearman_finetuned": {"min": min(spearman.values()), "max": max(spearman.values())},
        "resampled_export": resampled,
    }


def quantization_section(run_dir: Path) -> dict:
    """fp32 against int8 ONNX, as in notebooks/quantization.py."""
    fp32, int8 = onnx_outputs(run_dir, "fp32", ONNX_DIR), onnx_outputs(run_dir, "int8", ONNX_DIR)
    paths = onnx_paths(run_dir, ONNX_DIR)
    size = load_config(run_dir).img_size
    models = {
        p: {"mb": path.stat().st_size / 2**20, "latency_ms": latency_ms(path, size), "mae_test": kcal_mae(o, "test"),
            "mae_val": kcal_mae(o, "val")}
        for (p, path), o in zip(paths.items(), (fp32, int8), strict=True)
    }
    d = np.concatenate([int8.pred_log[p] - fp32.pred_log[p] for p in fp32.parts])
    rel = np.expm1(np.abs(d))
    pt = finetuned_outputs(run_dir)
    pt_rel = np.expm1(np.abs(np.concatenate([pt.pred_log[p] - fp32.pred_log[p] for p in fp32.parts])))

    difficulty, quantiles = fit_difficulty(fp32), fit_quantiles(fp32, ALPHA)
    scenarios = {"fp32": (fp32, None), "int8 recalibrated": (int8, None), "int8, fp32 calibration": (int8, fp32)}
    test, resampled = {}, {}
    for name, (o, cal) in scenarios.items():
        dep = o if cal is None else with_calibration_from(o, cal)
        ints = adaptive_intervals(dep, difficulty, quantiles, ALPHA)
        test[name] = {ALL_LABELS[v]: {"coverage": coverage(o.kcal["test"], lo, hi), "width_median": float(np.median(hi - lo)),
                                      "interval_score": interval_score(o.kcal["test"], lo, hi, ALPHA)}
                      for v, (lo, hi) in ints.items()}
        r = resampled_adaptive_coverage(o, difficulty, quantiles, n_reps=N_REPS, seed=SEED, calibrated_with=cal)
        resampled[name] = {ALL_LABELS[v]: {"mean": float(c.mean()), "sd": float(c.std())} for v, c in r.items()}

    rows = [{"scenario": n, "variant": v, "mean": x["mean"]} for n, r in resampled.items() for v, x in r.items()]
    target = 1 - ALPHA
    points = alt.Chart(pl.DataFrame(rows)).mark_point(filled=True, size=60, opacity=1).encode(
        x=alt.X("scenario:N", sort=list(scenarios), title=None, axis=alt.Axis(labelAngle=0, labelLimit=200)),
        xOffset=alt.XOffset("variant:N", sort=list(ALL_COLORS)),
        color=alt.Color("variant:N", scale=alt.Scale(domain=list(ALL_COLORS), range=list(ALL_COLORS.values())), title=None),
        y=alt.Y("mean:Q", scale=alt.Scale(domain=[target - 0.03, target + 0.015]), axis=alt.Axis(format=".0%"),
                title="Mean coverage over re-splits"),
    )
    rule = alt.Chart(pl.DataFrame({"y": [target]})).mark_rule(color=INK, strokeDash=[4, 4], strokeWidth=1).encode(y="y:Q")
    save((points + rule).properties(width=440, height=220), "quantization_coverage")

    # Dynamic int8 depends on the batch: the first 32 test photos together and one at a time.
    tf = onnx_transform(size)
    x = np.stack([tf(Image.open(image_path(ROOT, i)).convert("RGB")).numpy() for i in int8.parts["test"][:32]])
    sess = session(paths["int8"])
    batch_effect = float(np.max(np.abs(onnx_predict(sess, x)[0] - np.concatenate([onnx_predict(sess, x[i:i + 1])[0] for i in range(len(x))]))))

    stale = resampled["int8, fp32 calibration"]
    worst = min(stale, key=lambda v: stale[v]["mean"])
    return {
        "models": models,
        "change": {"median": float(np.median(rel)), "p95": float(np.quantile(rel, 0.95)), "max": float(rel.max())},
        "change_bf16": {"median": float(np.median(pt_rel)), "max": float(pt_rel.max())},
        "test": test,
        "resampled": resampled,
        "stale_worst": {"variant": worst, **stale[worst]},
        "batch_effect_max": batch_effect,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    official = official_splits(ROOT)
    data = prepare_baseline(ROOT, FEATURES, seed=SEED)  # DINOv2, the chosen backbone
    dishes, parts, removed, y = data.dishes, data.parts, data.removed, data.kcal

    # ------------------------------------------------------------------ EDA
    df = pl.DataFrame(
        [
            {"split": split, "calories": dishes[i].calories, "mass": dishes[i].mass,
             "n_ingredients": len(dishes[i].ingredients)}
            for split, ids in official.items()
            for i in ids
        ]
    )
    train_df = df.filter(pl.col("split") == "train")
    eda = {
        key[0]: {
            "median_kcal": float(g["calories"].median()),
            "p95_kcal": float(g["calories"].quantile(0.95)),
            "median_ingredients": float(g["n_ingredients"].median()),
        }
        for key, g in df.group_by("split", maintain_order=True)
    }
    eda["kcal_q25"] = float(df["calories"].quantile(0.25))
    eda["kcal_q75"] = float(df["calories"].quantile(0.75))
    eda["corr_mass_kcal_train"] = float(train_df.select(pl.corr("mass", "calories")).item())
    eda["single_ingredient_share"] = float((df["n_ingredients"] == 1).mean())

    split_colors = alt.Scale(domain=["train", "test"], range=[BLUE, ORANGE])
    edges = np.linspace(0, 3.6, 37)
    hist_rows = []
    for split in ("train", "test"):
        kcal = df.filter((pl.col("split") == split) & (pl.col("calories") > 0))["calories"].to_numpy()
        counts, _ = np.histogram(np.log10(kcal), bins=edges)
        hist_rows += [
            {"split": split, "lo": float(a), "hi": float(b), "share": c / len(kcal)}
            for a, b, c in zip(edges, edges[1:], counts)
        ]
    hist = (
        alt.Chart(pl.DataFrame(hist_rows))
        .mark_rect(cornerRadiusTopLeft=2, cornerRadiusTopRight=2)
        .encode(
            x=alt.X("lo:Q", title="kcal (log scale)", scale=alt.Scale(domain=[0, 3.6]),
                    axis=alt.Axis(values=[0, 1, 2, 3], labelExpr="pow(10, datum.value)")),
            x2="hi:Q",
            y=alt.Y("share:Q", title="Share of dishes", axis=alt.Axis(format="%")),
            y2=alt.datum(0),
            color=alt.Color("split:N", scale=split_colors, legend=None),
            row=alt.Row("split:N", sort=["train", "test"], title=None,
                        header=alt.Header(labelAngle=0, labelAlign="left")),
        )
        .properties(width=420, height=110)
    )
    save(hist, "calories_hist")

    scatter = (
        alt.Chart(df.filter((pl.col("calories") > 0) & (pl.col("mass") < 2000)))
        .mark_circle(size=12, opacity=0.35, color=BLUE)
        .encode(
            x=alt.X("mass:Q", scale=alt.Scale(type="log"), title="Mass (g, log scale)"),
            y=alt.Y("calories:Q", scale=alt.Scale(type="log"), title="kcal (log scale)"),
        )
        .properties(width=300, height=260)
    )
    save(scatter, "mass_vs_kcal")

    for dish_id, name in [("dish_1560974769", "error_rice"), ("dish_1556575700", "error_plate")]:
        thumbnail(dish_id, name)

    # ------------------------------------------------------------ baseline
    backbones = []
    for label, name, size in BACKBONES:
        run = data if name == DEFAULT_MODEL else prepare_baseline(ROOT, FEATURES, seed=SEED, model_name=name, img_size=size)
        fit = fit_log_ridge(run.X, run.kcal)
        run_pred_log = {k: fit.model.predict(x) for k, x in run.X.items()}
        lo, hi = test_intervals(run.kcal, run_pred_log, ALPHA)[MUL]
        backbones.append({
            "label": label, "model": name, "img_size": size, "dim": int(run.X["train"].shape[1]),
            "val_mae": min(r["val_mae"] for r in fit.search),
            "test_mae": mae(run.kcal["test"], np.expm1(run_pred_log["test"]).clip(0)),
            "coverage": coverage(run.kcal["test"], lo, hi),
            "width_mean": float(np.mean(hi - lo)), "width_median": float(np.median(hi - lo)),
        })

    X = data.X
    fit = fit_log_ridge(X, y)
    best_alpha = fit.alpha
    pred_log = {k: fit.model.predict(x) for k, x in X.items()}
    pred = {k: np.expm1(p).clip(0) for k, p in pred_log.items()}
    raw_target_val_mae = min(  # same embeddings, ridge fitted on kcal instead of log1p(kcal)
        mae(y["val"], make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(X["train"], y["train"]).predict(X["val"]))
        for a in RIDGE_ALPHAS
    )

    ints = test_intervals(y, pred_log, ALPHA)
    yt = y["test"]
    bins, labels = quantile_groups(yt, n=4)
    by_size = pl.DataFrame(
        [
            {"variant": v, "quartile": labels[g], "order": g, "coverage": st["coverage"], "width": st["mean_width"]}
            for v, (lo, hi) in ints.items()
            for g, st in coverage_by_group(yt, lo, hi, bins).items()
        ]
    )
    variant_colors = alt.Scale(domain=VARIANTS, range=[BLUE, ORANGE])
    x_q = alt.X("quartile:N", sort=labels, title="True kcal (test quartile)", axis=alt.Axis(labelAngle=0))
    bar = {"cornerRadiusTopLeft": 3, "cornerRadiusTopRight": 3, "width": alt.RelativeBandSize(0.8)}
    cov_chart = (
        alt.Chart(by_size).mark_bar(**bar).encode(
            x=x_q, xOffset=alt.XOffset("variant:N", sort=VARIANTS),
            y=alt.Y("coverage:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title="Coverage"),
            color=alt.Color("variant:N", scale=variant_colors, title=None),
        )
        + alt.Chart(pl.DataFrame({"y": [1 - ALPHA]})).mark_rule(color=INK, strokeWidth=1).encode(y="y:Q")
    ).properties(width=260, height=200, title="Coverage")
    width_chart = (
        alt.Chart(by_size).mark_bar(**bar).encode(
            x=x_q, xOffset=alt.XOffset("variant:N", sort=VARIANTS),
            y=alt.Y("width:Q", title="kcal"),
            color=alt.Color("variant:N", scale=variant_colors, title=None),
        )
    ).properties(width=260, height=200, title="Mean interval width")
    save(alt.hconcat(cov_chart, width_chart, spacing=30), "coverage_by_size")

    curve = pl.DataFrame(
        [
            {"target": round(1 - a, 2), "variant": v, "coverage": coverage(yt, lo, hi)}
            for a in np.round(np.arange(0.05, 0.55, 0.05), 2)
            for v, (lo, hi) in test_intervals(y, pred_log, float(a)).items()
        ]
    )
    diag = alt.Chart(pl.DataFrame({"x": [0.45, 0.95]})).mark_line(color=MUTED, strokeWidth=1).encode(x="x:Q", y="x:Q")
    lines = alt.Chart(curve).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=40, filled=True)).encode(
        x=alt.X("target:Q", scale=alt.Scale(domain=[0.45, 0.95]), axis=alt.Axis(format="%"), title="Target coverage (1 − α)"),
        y=alt.Y("coverage:Q", scale=alt.Scale(domain=[0.45, 1]), axis=alt.Axis(format="%"), title="Test coverage"),
        color=alt.Color("variant:N", scale=variant_colors, title=None),
    )
    save((diag + lines).properties(width=300, height=260), "coverage_vs_alpha")

    # What the guarantee promises: fixed model, random calibration/test re-splits.
    pool = parts["calib"] + parts["test"]
    pool_y = np.concatenate([y["calib"], y["test"]])
    pool_pred = np.concatenate([pred_log["calib"], pred_log["test"]])
    n_cal, n_pool_test = len(parts["calib"]), len(pool) - len(parts["calib"])
    grid, pmf = coverage_distribution(n_cal, n_pool_test, ALPHA)
    theory_mean = float(grid @ pmf)
    theory_sd = float(np.sqrt(((grid - theory_mean) ** 2) @ pmf))
    resampled = {
        mode: resampled_coverage(pool_y, pool_pred, ALPHA, n_cal, N_REPS, groups=groups, seed=SEED)
        for mode, groups in (("groups", group_labels(pool, dishes)), ("dishes", None))
    }
    bin_width = 0.005
    edges_cov = np.arange(0.80, 1.0 + bin_width / 2, bin_width)
    hist_rows = [
        {"variant": LABELS[v], "lo": float(a), "hi": float(b), "density": c / (N_REPS * bin_width)}
        for v, covs in resampled["groups"].items()
        for a, b, c in zip(edges_cov, edges_cov[1:], np.histogram(covs, bins=edges_cov)[0])
    ]
    theory = pl.DataFrame({"coverage": grid, "density": pmf * n_pool_test}).filter(
        (pl.col("coverage") >= 0.80) & (pl.col("coverage") <= 1.0)
    )
    panels = []
    for label, color in ((MUL, BLUE), (ADD, ORANGE)):
        panels.append(
            (
                alt.Chart(pl.DataFrame(hist_rows).filter(pl.col("variant") == label))
                .mark_rect(color=color, opacity=0.75)
                .encode(
                    x=alt.X("lo:Q", title="Coverage measured on test", axis=alt.Axis(format="%"),
                            scale=alt.Scale(domain=[0.82, 0.98])),
                    x2="hi:Q",
                    y=alt.Y("density:Q", title="Density"),
                    y2=alt.datum(0),
                )
                + alt.Chart(theory).mark_line(color=INK, strokeWidth=2).encode(x="coverage:Q", y="density:Q")
                + alt.Chart(pl.DataFrame({"x": [1 - ALPHA]})).mark_rule(color=MUTED, strokeWidth=1).encode(x="x:Q")
            ).properties(width=250, height=180, title=label)
        )
    save(alt.hconcat(*panels, spacing=30), "coverage_resampled")

    # ------------------------------------------------------ adaptive variants
    outputs = baseline_outputs(data, fit, seed=SEED)
    difficulty = fit_difficulty(outputs)
    qfit = fit_quantiles(outputs, ALPHA)
    adaptive = {ALL_LABELS[v]: lohi for v, lohi in adaptive_intervals(outputs, difficulty, qfit, ALPHA).items()}
    val_residual = np.abs(np.log1p(y["val"]) - pred_log["val"])
    pred_groups, pred_labels = quantile_groups(pred["test"], n=4)
    n_ingr = np.array([len(dishes[i].ingredients) for i in parts["test"]])
    ingr_groups, ingr_labels = np.digitize(n_ingr, [2, 6, 13]), ["1", "2–5", "6–12", "13+"]
    adaptive_resampled = resampled_adaptive_coverage(outputs, difficulty, qfit, n_reps=N_REPS, seed=SEED)

    def by(groups, names):
        return [
            {"variant": v, "group": names[g], "order": g, "n": st["n"], "coverage": st["coverage"], "width": st["mean_width"]}
            for v, (lo, hi) in adaptive.items()
            for g, st in coverage_by_group(yt, lo, hi, groups).items()
        ]

    by_pred, by_ingr = by(pred_groups, pred_labels), by(ingr_groups, ingr_labels)
    all_colors = alt.Scale(domain=list(ALL_COLORS), range=list(ALL_COLORS.values()))
    x_g = alt.X("group:N", sort=pred_labels, title="Predicted kcal (test quartile)", axis=alt.Axis(labelAngle=0))
    off = alt.XOffset("variant:N", sort=list(ALL_COLORS))
    color = alt.Color("variant:N", scale=all_colors, title=None)
    bar4 = {"cornerRadiusTopLeft": 2, "cornerRadiusTopRight": 2, "width": alt.RelativeBandSize(0.85)}
    cov4 = (
        alt.Chart(pl.DataFrame(by_pred)).mark_bar(**bar4).encode(
            x=x_g, xOffset=off, color=color,
            y=alt.Y("coverage:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title="Coverage"),
        )
        + alt.Chart(pl.DataFrame({"y": [1 - ALPHA]})).mark_rule(color=INK, strokeWidth=1).encode(y="y:Q")
    ).properties(width=260, height=200, title="Coverage")
    width4 = (
        alt.Chart(pl.DataFrame(by_pred)).mark_bar(**bar4).encode(
            x=x_g, xOffset=off, color=color, y=alt.Y("width:Q", title="kcal"),
        )
    ).properties(width=260, height=200, title="Mean interval width")
    save(alt.hconcat(cov4, width4, spacing=30), "adaptive_by_predicted")

    def spread(rows):
        out = {}
        for r in rows:
            lo_, hi_ = out.get(r["variant"], (1.0, 0.0))
            out[r["variant"]] = (min(lo_, r["coverage"]), max(hi_, r["coverage"]))
        return {v: {"worst": a, "best": b, "gap": b - a} for v, (a, b) in out.items()}

    adaptive_metrics = {
        "difficulty": {
            "alpha": difficulty.alpha,
            "floor": difficulty.floor,
            "spearman_val": float(spearmanr(difficulty.sigma(X["val"]), val_residual).statistic),
            "floored_share_test": float(np.mean(difficulty.sigma(X["test"]) <= difficulty.floor)),
        },
        "quantiles": {
            "l1": qfit.l1,
            "crossed_test": qfit.predict(X["test"])[2],
            "crossed_calib": qfit.predict(X["calib"])[2],
            # Why a linear model: val pinball loss of the upper quantile against gradient boosting.
            "val_pinball_upper_linear": min(r["val_pinball"] for r in qfit.search if r["side"] == "upper"),
            "val_pinball_upper_boosting": pinball_loss(
                np.log1p(y["val"]),
                HistGradientBoostingRegressor(loss="quantile", quantile=1 - ALPHA / 2, random_state=SEED)
                .fit(X["train"], np.log1p(y["train"]))
                .predict(X["val"]),
                1 - ALPHA / 2,
            ),
        },
        "variants": {
            v: {
                "coverage": coverage(yt, lo, hi),
                "width_mean": float(np.mean(hi - lo)),
                "width_median": float(np.median(hi - lo)),
                "interval_score": interval_score(yt, lo, hi, ALPHA),
            }
            for v, (lo, hi) in adaptive.items()
        },
        "by_predicted": by_pred,
        "by_ingredients": by_ingr,
        "spread_predicted": spread(by_pred),
        "spread_ingredients": spread(by_ingr),
        "resampled": {
            ALL_LABELS[v]: {"mean": float(c.mean()), "sd": float(c.std()),
                            "share_below_official": float(np.mean(c <= coverage(yt, *adaptive[ALL_LABELS[v]])))}
            for v, c in adaptive_resampled.items()
        },
    }

    lo, hi = ints[MUL]
    examples = []
    for n, i in enumerate(np.random.default_rng(SEED).choice(len(yt), 4, replace=False)):
        name = f"example_{n}"
        thumbnail(parts["test"][i], name, width=360)
        examples.append({"file": f"figures/{name}.jpg", "real": float(yt[i]), "pred": float(pred["test"][i]),
                         "lo": float(lo[i]), "hi": float(hi[i])})

    metrics = {
        "n": {k: len(v) for k, v in parts.items()},
        "n_official": {k: len(v) for k, v in official.items()},
        "removed": removed,
        "eda": eda,
        "grouping": grouping_evidence(dishes),
        "best_alpha": best_alpha,
        "alpha": ALPHA,
        "mae": {k: mae(y[k], pred[k]) for k in ("val", "test")},
        "mae_pct": {k: mae(y[k], pred[k]) / float(y[k].mean()) for k in ("val", "test")},
        "val_mae_log_target": backbones[0]["val_mae"],
        "val_mae_raw_target": raw_target_val_mae,
        "mae_naive_test": mae(yt, np.full_like(yt, float(np.median(y["train"])))),
        "q_add": conformal_quantile(np.abs(y["calib"] - pred["calib"]), ALPHA),
        "q_log_factor": float(np.exp(conformal_quantile(np.abs(np.log1p(y["calib"]) - pred_log["calib"]), ALPHA))),
        "coverage": {v: coverage(yt, l, h) for v, (l, h) in ints.items()},
        "width_mean": {v: float(np.mean(h - l)) for v, (l, h) in ints.items()},
        "width_median": {v: float(np.median(h - l)) for v, (l, h) in ints.items()},
        "by_size": by_size.to_dicts(),
        "cov_sd": float(np.sqrt(ALPHA * (1 - ALPHA) / len(yt))),
        "cov_sd_calib": float(np.sqrt(ALPHA * (1 - ALPHA) / len(parts["calib"]))),
        "backbones": backbones,
        "resampling": {
            "n_reps": N_REPS, "n_cal": n_cal, "n_test": n_pool_test,
            "theory_mean": theory_mean, "theory_sd": theory_sd,
            **{
                mode: {LABELS[v]: {"mean": float(c.mean()), "sd": float(c.std())} for v, c in covs.items()}
                for mode, covs in resampled.items()
            },
        },
        "examples": examples,
        "adaptive": adaptive_metrics,
        "finetune": finetune_section(outputs, difficulty, qfit) if (MODELS / "dinov2_s0" / "outputs.npz").exists() else None,
    }
    if metrics["finetune"] and onnx_paths(MODELS / f"dinov2_s{metrics['finetune']['export_seed']}", ONNX_DIR)["int8"].exists():
        metrics["quantization"] = quantization_section(MODELS / f"dinov2_s{metrics['finetune']['export_seed']}")
        calibration = PROJECT / "web" / "assets" / "calibration.json"
        if shutil.which("node") and calibration.exists():
            payload = json.loads(calibration.read_text())
            metrics["browser_check"] = {
                **check_browser_pipeline(MODELS / payload["model"]["run"], ONNX_DIR, payload),
                "calibration_kb": calibration.stat().st_size / 1024,
            }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(json.dumps({k: metrics.get(k) for k in ("quantization", "browser_check")}, indent=1))


if __name__ == "__main__":
    main()
