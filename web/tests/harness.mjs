// Command-line bridge so Python can check the browser code against its own.
//   node harness.mjs preprocess <in.u8> <h> <w> <channels> <size> <out.f32>
//   node harness.mjs intervals <calibration.json> <cases.json>   (prints JSON)
//   node harness.mjs predict <model.onnx> <images.u8> <shapes.json> <size> <out.f32>
//     The browser path for a batch of photos: preprocess.js, then onnxruntime-web
//     (WebAssembly, one thread), one photo at a time. images.u8 holds the RGBA
//     pixels of every photo back to back; shapes.json their [h, w]. out.f32 gets,
//     per photo, the prediction followed by the embedding.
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
} else if (cmd === "predict") {
  const [modelPath, imagesPath, shapesPath, size, outPath] = args;
  const ort = await import("onnxruntime-web");
  ort.env.wasm.numThreads = 1;
  const session = await ort.InferenceSession.create(readFileSync(modelPath), { executionProviders: ["wasm"] });
  const images = readFileSync(imagesPath);
  const shapes = JSON.parse(readFileSync(shapesPath, "utf8"));
  const n = Number(size);
  const rows = [];
  let offset = 0;
  for (const [h, w] of shapes) {
    const pixels = new Uint8Array(images.buffer, images.byteOffset + offset, h * w * 4);
    offset += h * w * 4;
    const x = preprocess(pixels, h, w, { size: n });
    const out = await session.run({ image: new ort.Tensor("float32", x, [1, 3, n, n]) });
    rows.push(Float32Array.of(out.pred_log.data[0], ...out.emb.data));
  }
  const all = new Float32Array(rows.reduce((k, r) => k + r.length, 0));
  rows.reduce((k, r) => (all.set(r, k), k + r.length), 0);
  writeFileSync(outPath, Buffer.from(all.buffer));
} else {
  console.error(`unknown command: ${cmd}`);
  process.exit(2);
}
