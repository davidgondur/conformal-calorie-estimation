// Conformal intervals in the browser, from the model outputs and calibration.json
// (written by `uv run n5k-demo-assets`). Mirrors conformal.py:
//   conformal_quantile, normalized_interval and log_scale_interval.

// The ceil((n + 1)(1 - alpha))-th smallest score; Infinity when n is too small.
export function conformalQuantile(sortedScores, alpha) {
  if (!(alpha > 0 && alpha < 1)) throw new RangeError("alpha must be in (0, 1)");
  const n = sortedScores.length;
  const k = Math.ceil((n + 1) * (1 - alpha));
  return k > n ? Infinity : sortedScores[k - 1];
}

// Estimated difficulty of a dish from its embedding: exp(w . e + b), at least the floor.
export function difficulty(emb, { weights, bias, floor }) {
  let z = bias;
  for (let i = 0; i < weights.length; i++) z += weights[i] * emb[i];
  return Math.max(Math.exp(z), floor);
}

// Interval in kcal from the log1p(kcal) prediction and the dish's difficulty
// (sigma = 1 for the multiplicative variant, which does not adapt).
export function intervalFromSigma(predLog, sigma, alpha, calibration, variant = "normalized") {
  const scores = calibration.scores[variant];
  if (!scores) throw new Error(`unknown variant: ${variant}`);
  const q = conformalQuantile(scores, alpha);
  const half = q * (variant === "normalized" ? sigma : 1);
  return {
    pred: Math.max(Math.expm1(predLog), 0),
    lower: Math.max(Math.expm1(predLog - half), 0),
    upper: Math.expm1(predLog + half),
    sigma,
    q,
  };
}

// Interval in kcal for one dish. `predLog` is the model's log1p(kcal) prediction,
// `emb` its embedding, `variant` "normalized" or "multiplicative".
export function interval(predLog, emb, alpha, calibration, variant = "normalized") {
  return intervalFromSigma(predLog, difficulty(emb, calibration.difficulty), alpha, calibration, variant);
}
