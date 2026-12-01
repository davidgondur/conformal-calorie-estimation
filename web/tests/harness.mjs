// Command-line bridge so Python can check the browser code against its own.
//   node harness.mjs preprocess <in.u8> <h> <w> <channels> <size> <out.f32>
//   node harness.mjs intervals <calibration.json> <cases.json>   (prints JSON)
// cases.json: {"alphas": [...], "variants": [...], "pred_log": [...], "emb": [[...], ...]}
import { readFileSync, writeFileSync } from "node:fs";
import { interval } from "../lib/conformal.js";
import { preprocess } from "../lib/preprocess.js";

const [cmd, ...args] = process.argv.slice(2);

if (cmd === "preprocess") {
  const [inPath, h, w, channels, size, outPath] = args;
  const pixels = new Uint8Array(readFileSync(inPath));
  const out = preprocess(pixels, Number(h), Number(w), { channels: Number(channels), size: Number(size) });
  writeFileSync(outPath, Buffer.from(out.buffer));
} else if (cmd === "intervals") {
  const calibration = JSON.parse(readFileSync(args[0], "utf8"));
  const cases = JSON.parse(readFileSync(args[1], "utf8"));
  const result = {};
  for (const variant of cases.variants) {
    result[variant] = cases.alphas.map((alpha) =>
      cases.pred_log.map((p, i) => {
        const r = interval(p, cases.emb[i], alpha, calibration, variant);
        return [r.lower, r.upper];
      }),
    );
  }
  // JSON has no Infinity; numpy parses the string back.
  process.stdout.write(JSON.stringify(result, (_, v) => (v === Infinity ? "Infinity" : v)));
} else {
  console.error(`unknown command: ${cmd}`);
  process.exit(2);
}
