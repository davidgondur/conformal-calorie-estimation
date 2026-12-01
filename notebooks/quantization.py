import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import altair as alt
    import numpy as np
    import polars as pl

    from conformal_calorie_estimation.adaptive import (
        adaptive_intervals,
        fit_difficulty,
        fit_quantiles,
        resampled_adaptive_coverage,
        variant_metrics,
    )
    from conformal_calorie_estimation.baseline import mae
    from conformal_calorie_estimation.export import (
        latency_ms,
        onnx_outputs,
        onnx_paths,
        with_calibration_from,
    )
    from conformal_calorie_estimation.finetune import finetuned_outputs, load_config

    return (
        adaptive_intervals,
        alt,
        finetuned_outputs,
        fit_difficulty,
        fit_quantiles,
        latency_ms,
        load_config,
        mae,
        mo,
        np,
        onnx_outputs,
        onnx_paths,
        pl,
        resampled_adaptive_coverage,
        variant_metrics,
        with_calibration_from,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Exportación a ONNX y cuantización int8

    El modelo que se va a publicar (DINOv2 ajustado, la semilla con menor MAE en `val`) se
    exporta a ONNX dos veces:

    - **fp32**: los mismos pesos, en 32 bits.
    - **int8**: cuantización dinámica de las multiplicaciones de matrices. Los pesos se
      guardan en 8 bits y las activaciones se cuantizan al vuelo, sin imágenes de
      calibración.

    La pregunta del proyecto: **¿la cuantización rompe la cobertura o solo ensancha los
    intervalos?** Los dos modelos y sus predicciones de todas las particiones se generan con
    `uv run n5k-export`; este notebook solo los lee.

    Las predicciones se hacen **foto a foto**, como en el navegador: con cuantización
    dinámica, la salida int8 de una foto cambia según las demás fotos de su lote.
    """)


@app.cell
def _(mo):
    MODELS = mo.notebook_dir().parent / "models"
    RUN = MODELS / "dinov2_s0"
    ONNX_DIR = MODELS / "onnx"
    PRECISIONS = ("fp32", "int8")
    ALPHAS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
    N_REPS = 1000
    VARIANT_LABELS = {
        "additive": "aditiva",
        "multiplicative": "multiplicativa",
        "normalized": "normalizada",
        "cqr": "CQR",
    }
    # Validated palette (CVD, contrast, chroma), as in adaptive.py.
    VARIANT_COLORS = {"multiplicativa": "#1B6FA8", "aditiva": "#D4521F", "normalizada": "#2E8B57", "CQR": "#8A4FBF"}
    return (
        ALPHAS,
        N_REPS,
        ONNX_DIR,
        PRECISIONS,
        RUN,
        VARIANT_COLORS,
        VARIANT_LABELS,
    )


@app.cell
def _(ONNX_DIR, PRECISIONS, RUN, finetuned_outputs, onnx_outputs):
    outputs = {"PyTorch (bf16)": finetuned_outputs(RUN)}
    outputs |= {f"ONNX {_p}": onnx_outputs(RUN, _p, ONNX_DIR) for _p in PRECISIONS}
    fp32, int8 = outputs["ONNX fp32"], outputs["ONNX int8"]
    return fp32, int8, outputs


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Tamaño, velocidad y error

    La latencia es la mediana de 50 inferencias de una imagen en CPU con un solo hilo, una
    aproximación de lo que hará el navegador. La fila de PyTorch es la del notebook de
    fine-tuning: sus predicciones se hicieron en bfloat16, por eso no coincide al decimal
    con ONNX fp32.
    """)


@app.cell
def _(ONNX_DIR, RUN, latency_ms, load_config, mae, mo, np, onnx_paths, outputs, pl):
    _paths = onnx_paths(RUN, ONNX_DIR)
    _size = load_config(RUN).img_size
    with mo.status.spinner(title="Midiendo la latencia..."):
        _lat = {f"ONNX {_p}": latency_ms(_path, _size) for _p, _path in _paths.items()}
    _mb = {f"ONNX {_p}": _path.stat().st_size / 2**20 for _p, _path in _paths.items()}
    models_table = pl.DataFrame(
        [
            {
                "modelo": _n,
                "tamaño (MB)": _mb.get(_n),
                "latencia (ms)": _lat.get(_n),
                "MAE val": mae(_o.kcal["val"], np.expm1(_o.pred_log["val"]).clip(0)),
                "MAE test": mae(_o.kcal["test"], np.expm1(_o.pred_log["test"]).clip(0)),
            }
            for _n, _o in outputs.items()
        ]
    )
    models_table.with_columns(pl.selectors.float().round(1))
    return (models_table,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## ¿Cuánto cambia cada predicción?

    El MAE medio apenas se mueve, pero eso puede esconder errores que se compensan. Aquí se
    compara plato a plato la predicción de int8 con la de fp32 (en todas las particiones),
    como cambio relativo en kcal.
    """)


@app.cell
def _(alt, fp32, int8, np, pl):
    _d = np.concatenate([int8.pred_log[_p] - fp32.pred_log[_p] for _p in fp32.parts])
    rel_change = np.expm1(np.abs(_d))  # |relative change| in kcal
    _emb = np.concatenate(
        [np.linalg.norm(int8.emb[_p] - fp32.emb[_p], axis=1) / np.linalg.norm(fp32.emb[_p], axis=1) for _p in fp32.parts]
    )
    change_summary = pl.DataFrame(
        {
            "medida": ["cambio relativo de la predicción", "cambio relativo del embedding"],
            "mediana": [np.median(rel_change), np.median(_emb)],
            "p95": [np.quantile(rel_change, 0.95), np.quantile(_emb, 0.95)],
            "máximo": [rel_change.max(), _emb.max()],
        }
    )
    _counts, _edges = np.histogram(100 * rel_change, bins=np.arange(0, 100 * rel_change.max() + 1, 1.0))
    _hist = pl.DataFrame({"desde": _edges[:-1], "hasta": _edges[1:], "platos": _counts})
    _chart = (
        alt.Chart(_hist)
        .mark_bar(color="#1B6FA8")
        .encode(
            x=alt.X("desde:Q", bin="binned", title="|cambio de la predicción| int8 vs fp32 (%)"),
            x2="hasta:Q",
            y=alt.Y("platos:Q", title="Platos"),
        )
        .properties(width=420, height=200)
    )
    _fmt = change_summary.with_columns(pl.selectors.float().mul(100).round(1).cast(pl.String) + "%")
    _fmt, _chart
    return change_summary, rel_change


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Tres formas de calibrar

    Los modelos de dificultad y de cuantiles se entrenan una vez, con los datos honestos de
    los entrenamientos por *fold* y la selección en `val` de fp32, y se aplican igual en los
    tres escenarios. Solo cambia de qué modelo salen las predicciones y embeddings de
    `calib` y de `test`:

    | Escenario | `calib` | `test` |
    |---|---|---|
    | fp32 | fp32 | fp32 |
    | int8 recalibrado | int8 | int8 |
    | int8 con calibración de fp32 | fp32 | int8 |

    El tercero es el atajo de cuantizar el modelo sin recalcular la calibración. La garantía
    conformal no lo cubre: pide que `calib` y `test` pasen por **el mismo** modelo.
    """)


@app.cell
def _(ALPHAS, mo):
    alpha_slider = mo.ui.slider(steps=list(ALPHAS), value=0.10, label="α", show_value=True)
    alpha_slider
    return (alpha_slider,)


@app.cell
def _(fit_difficulty, fit_quantiles, fp32, int8, mo, with_calibration_from):
    scenarios = {
        "fp32": (fp32, None),
        "int8 recalibrado": (int8, None),
        "int8 con calibración de fp32": (int8, fp32),
    }

    def deployed(name):
        """Outputs as the conformal functions see them: calib from the calibrating model."""
        _o, _cal = scenarios[name]
        return _o if _cal is None else with_calibration_from(_o, _cal)

    difficulty = fit_difficulty(fp32)

    @mo.cache
    def quantiles_for(alpha):
        return fit_quantiles(fp32, alpha)

    return deployed, difficulty, quantiles_for, scenarios


@app.cell
def _(
    VARIANT_LABELS,
    adaptive_intervals,
    alpha_slider,
    deployed,
    difficulty,
    pl,
    quantiles_for,
    scenarios,
    variant_metrics,
):
    _a = alpha_slider.value
    test_table = pl.DataFrame(
        [
            {"escenario": _s, "variante": VARIANT_LABELS[_v], **_m}
            for _s in scenarios
            for _v, _m in variant_metrics(
                adaptive_intervals(deployed(_s), difficulty, quantiles_for(_a), _a), deployed(_s).kcal["test"], _a
            ).items()
        ]
    ).rename({"coverage": "cobertura", "width_mean": "ancho medio", "width_median": "ancho mediano", "interval_score": "interval score"})
    test_table.with_columns(pl.col("cobertura").round(3), pl.selectors.float().exclude("cobertura").round(1))
    return (test_table,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## La garantía, sobre 1.000 repartos

    Una sola partición de test no basta para ver una diferencia de un punto de cobertura (la
    desviación típica entre repartos ronda los dos puntos). Con los modelos fijos, `calib` +
    `test` se reparten al azar 1.000 veces por grupos de montaje. Si la calibración es
    válida, la media debe quedar en 1 − α.
    """)


@app.cell
def _(
    N_REPS,
    VARIANT_LABELS,
    alpha_slider,
    difficulty,
    mo,
    pl,
    quantiles_for,
    resampled_adaptive_coverage,
    scenarios,
):
    with mo.status.spinner(title="Remuestreando..."):
        resampled_table = pl.DataFrame(
            [
                {"escenario": _s, "variante": VARIANT_LABELS[_v], "media": float(_c.mean()), "desv. típica": float(_c.std())}
                for _s, (_o, _cal) in scenarios.items()
                for _v, _c in resampled_adaptive_coverage(
                    _o, difficulty, quantiles_for(alpha_slider.value), n_reps=N_REPS, calibrated_with=_cal
                ).items()
            ]
        )
    return (resampled_table,)


@app.cell
def _(VARIANT_COLORS, alpha_slider, alt, pl, resampled_table, scenarios):
    _order = list(scenarios)
    _color = alt.Color(
        "variante:N", scale=alt.Scale(domain=list(VARIANT_COLORS), range=list(VARIANT_COLORS.values())), title=None
    )
    _x = alt.X("escenario:N", sort=_order, title=None, axis=alt.Axis(labelAngle=0, labelLimit=200))
    _off = alt.XOffset("variante:N", sort=list(VARIANT_COLORS))
    _t = 1 - alpha_slider.value
    _points = alt.Chart(resampled_table).mark_point(filled=True, size=60).encode(
        x=_x, xOffset=_off, color=_color,
        y=alt.Y("media:Q", scale=alt.Scale(domain=[_t - 0.03, _t + 0.015]), axis=alt.Axis(format=".1%"),
                title="Cobertura media sobre los repartos"),
        tooltip=["escenario", "variante", alt.Tooltip("media:Q", format=".2%"), alt.Tooltip("desv. típica:Q", format=".2%")],
    )
    _target = alt.Chart(pl.DataFrame({"y": [_t]})).mark_rule(strokeDash=[4, 4], color="#5B6270").encode(y="y:Q")
    # Static chart: mo.ui.altair_chart would duplicate the legend selection signal.
    _chart = (_points + _target).properties(width=480, height=240)
    resampled_table.with_columns(pl.col("media", "desv. típica").round(4)), _chart
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Dónde está la diferencia

    Los cambios por cuantización actúan como ruido añadido a cada predicción. Si la
    calibración se hizo sin ese ruido, los residuos de `calib` son algo menores que los que
    tendrá el modelo int8 en `test`, y el umbral conformal se queda corto. La variante
    aditiva lo nota menos: su umbral lo marcan los platos grandes, donde unos pocos puntos de
    cambio relativo pesan poco frente a su error en kcal.
    """)


@app.cell
def _(
    alpha_slider,
    change_summary,
    mo,
    models_table,
    resampled_table,
    test_table,
):
    _m = {_r["modelo"]: _r for _r in models_table.iter_rows(named=True)}
    _f, _q = _m["ONNX fp32"], _m["ONNX int8"]
    _t = 1 - alpha_slider.value
    _r = {(_x["escenario"], _x["variante"]): _x["media"] for _x in resampled_table.iter_rows(named=True)}
    _recal_ok = all(abs(_v - _t) < 0.005 for (_s, _), _v in _r.items() if _s != "int8 con calibración de fp32")
    _stale = {_v: _c for (_s, _v), _c in _r.items() if _s == "int8 con calibración de fp32"}
    _worst = min(_stale, key=_stale.get)
    _w = {(_x["escenario"], _x["variante"]): _x["ancho mediano"] for _x in test_table.iter_rows(named=True)}
    _wf, _wq = _w[("fp32", "normalizada")], _w[("int8 recalibrado", "normalizada")]
    _chg = change_summary.row(0, named=True)

    mo.md(
        f"""
    ## Conclusiones (α = {alpha_slider.value:.2f})

    - int8 ocupa **{_q["tamaño (MB)"]:.0f} MB** frente a {_f["tamaño (MB)"]:.0f} MB y tarda
      {_q["latencia (ms)"]:.0f} ms por imagen frente a {_f["latencia (ms)"]:.0f} ms en CPU.
    - El MAE en test apenas cambia ({_f["MAE test"]:.1f} → {_q["MAE test"]:.1f} kcal), pero cada
      predicción se mueve: un {100 * _chg["mediana"]:.1f}% de mediana y hasta un
      {100 * _chg["máximo"]:.0f}% en el peor plato.
    - **Recalibrando con las salidas de int8**, la cobertura media sobre los repartos
      {"queda en el objetivo en todas las variantes" if _recal_ok else "no queda en el objetivo en todas las variantes"}.
      La cuantización solo ensancha los intervalos: el ancho mediano de la variante normalizada
      pasa de {_wf:.0f} a {_wq:.0f} kcal en test ({100 * (_wq / _wf - 1):+.0f}%).
    - **Reutilizando la calibración de fp32**, la cobertura se queda corta: la peor variante
      ({_worst}) cubre de media un {100 * _stale[_worst]:.1f}% frente al {100 * _t:.0f}% prometido.
    - Por tanto, el modelo int8 se puede publicar, pero **calibrado con sus propias salidas**.
    """
    )


if __name__ == "__main__":
    app.run()
