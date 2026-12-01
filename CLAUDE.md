# Conformal Calorie Estimation

Calorie estimation from Nutrition5k overhead photos with conformal prediction intervals. Goal and stack: `README.md`. Why each choice was made: `docs/decisions.typ`. How each technology works: `docs/technologies.typ`.

## Language

Talk to the user, and write the README and notebook prose, in Spanish. Everything in `docs/`, code, docstrings, comments, tests and commit messages are in English.

## Commands

- `uv run pytest -q`: tests use synthetic fixtures, no network or real data needed.
- `uv run n5k-download`: fetches the overhead-RGB subset (~1.4 GB) into `data/nutrition5k/`.
- `uv run python scripts/finetune_sweep.py all`: the fine-tuning runs (~2 h on one GPU) into `models/`; resumable, skips finished runs. `uv run n5k-export` then writes the fp32 and int8 ONNX models and their predictions to `models/onnx/`. `docs/make_figures.py` and the fine-tuning and quantization notebooks read both.
- `npm install --prefix web`, then `uv run n5k-demo-assets [--check]`: writes `web/assets/*.json` and `web/examples/`. The calibration predictions are made with the browser's runtime (onnxruntime-web in Node). Rerun it after `n5k-export`, and after `docs/make_figures.py` so `results.json` has the current numbers.
- Web page: copy the int8 model to `web/models/`, `quarto render web`, then `uv run --with playwright python scripts/check_web.py` (needs `playwright install chromium`). CI downloads the model from the `model-v1` release instead.
- `uv run python docs/make_figures.py`, then `typst compile docs/decisions.typ` and `docs/technologies.typ`: the documents read every number from `docs/figures/metrics.json`. Regenerate it whenever the baseline changes; never type results into a `.typ` by hand.
- When a decision is taken or reversed, add or update its entry in `docs/decisions.typ`. When a technology enters the code, explain it in `docs/technologies.typ`; that document only covers what the code actually uses.

The modelling recipe (data preparation, ridge, difficulty and quantile models, conformal intervals, diagnostics, fine-tuning, export) lives in `baseline.py`, `adaptive.py`, `conformal.py`, `finetune.py` and `export.py`. Notebooks and `docs/make_figures.py` import it; extend those modules rather than reimplementing logic in a consumer.

Python is pinned to 3.13 because torch and onnxruntime have no 3.15 wheels.

## Splits: the coverage guarantee depends on these

- Only the official splits (`depth_{train,test}_ids.txt`) live on disk. Every other split (`val`, `calib`, ...) is carved from `train` inside the notebook or script that uses it, with `split_by_groups` and an explicit seed.
- `split_by_groups` keeps incremental-scan groups whole. Nutrition5k plates are built one ingredient at a time and each step is its own dish, so a random split leaks near-duplicates across partitions.
- `calib` never influences the model: no early stopping, hyperparameter or model choice on it. That is what `val` is for.
- `test` is never subdivided and is only used for final reporting.
- Calibrate with the exact model that is deployed. The int8 ONNX model is calibrated on its own predictions of `calib`, not on fp32 or PyTorch ones (decision D25).
- `clean_train` applies only to the training part, after splitting. `val`, `calib` and `test` keep their wrong labels so calibration still looks like test.

## Browser code (`web/lib/`)

- `preprocess.js` and `conformal.js` must give exactly what Python gives; `tests/test_demo.py` runs them through Node (`web/tests/harness.mjs`). Change both sides together.
- Do not replace the JavaScript resize with a canvas: the int8 model amplifies even 1-ulp input differences (decision D26).
- Dynamic int8 output depends on the batch. Anything that calibrates or checks the deployed model predicts one photo at a time.
- Native ONNX Runtime and onnxruntime-web give different int8 results. Calibrate the demo with the browser runtime (`demo.web_outputs`), and keep `ORT_VERSION` in `web/index.qmd` equal to `web/package.json` (`tests/test_web.py` checks it).
- Every number on the page comes from `web/assets/results.json`; never type results into `index.qmd`. Page prose is in Spanish.

## Data gotchas

- The official README lists a `num_ingrs` column that does not exist: rows are 6 dish fields + 7 per ingredient, no header. `parse_dish_row` validates this.
- Test contains a 0 kcal dish: model calories as `log1p`, not `log`.
- The GCS bucket is public over HTTPS; `gsutil` is not needed.

## Notebooks (marimo)

- The user usually has a notebook open in `marimo edit`. Check with `uv run marimo pair list`; if it is open, edit it through `marimo pair execute`, because direct file edits get overwritten by the live session.
- Render composed Altair charts (`a | b`, `a + b`) as plain charts. `mo.ui.altair_chart` adds the same legend selection to every panel and Vega fails with "Duplicate signal name".
- Polars and Altair are the dataframe and plotting libraries (no pandas, no matplotlib).
