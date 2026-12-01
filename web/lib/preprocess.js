// Image preprocessing for the exported model, matching the Python eval transform:
//   v2.Resize(size, BICUBIC, antialias=True) on a uint8 image (shorter side -> size),
//   v2.CenterCrop(size), v2.ToDtype(float32, scale=True).
// Normalization by mean and std is inside the ONNX graph.
//
// The resize is the separable antialiased bicubic filter of PyTorch's uint8
// CPU kernel, the same as PIL's: cubic coefficient a = -0.5, a filter stretched
// by the scale when downscaling so every input pixel contributes, fixed-point
// weights and a uint8 image between the horizontal and the vertical pass.
// A browser canvas resize uses a different filter, so it cannot be used.

const A = -0.5;
// ToDtype(scale=True) multiplies by 1/255 rounded to float32; it does not divide.
// The product of two float32 values is exact in a double, so storing it in a
// Float32Array rounds it exactly as float32 arithmetic would. A 1-ulp difference
// matters: dynamic int8 quantization can turn it into a different rounding of
// an activation, and that into a visibly different prediction.
const INV_255 = Math.fround(1 / 255);

function cubic(x) {
  x = Math.abs(x);
  if (x < 1) return ((A + 2) * x - (A + 3)) * x * x + 1;
  if (x < 2) return (((x - 5) * x + 8) * x - 4) * A;
  return 0;
}

// Output size of torchvision's Resize(size) for an image of (h, w): the shorter
// side becomes `size` and the longer one keeps the aspect ratio, truncated.
export function resizedSize(h, w, size) {
  if (h <= w) return [size, Math.trunc((size * w) / h)];
  return [Math.trunc((size * h) / w), size];
}

// Python's round(): halves go to the nearest even integer.
export function roundHalfEven(x) {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

// For each output index: first input index and normalized float weights.
function filterWeights(inSize, outSize) {
  const scale = inSize / outSize;
  const support = 2 * Math.max(scale, 1);
  const invScale = 1 / Math.max(scale, 1);
  const taps = [];
  for (let i = 0; i < outSize; i++) {
    const center = scale * (i + 0.5);
    const xmin = Math.max(Math.trunc(center - support + 0.5), 0);
    const xmax = Math.min(Math.trunc(center + support + 0.5), inSize);
    const w = new Float64Array(xmax - xmin);
    let total = 0;
    for (let j = 0; j < w.length; j++) {
      w[j] = cubic((j + xmin - center + 0.5) * invScale);
      total += w[j];
    }
    if (total !== 0) for (let j = 0; j < w.length; j++) w[j] /= total;
    taps.push({ xmin, w });
  }
  return taps;
}

// PyTorch's uint8 kernel works in fixed point: weights become 16-bit integers
// with the largest precision that keeps the largest weight below 2^15.
function fixedPointWeights(taps) {
  let wMax = 0;
  for (const { w } of taps) for (const v of w) wMax = Math.max(wMax, v);
  let precision = 0;
  for (; precision < 22; precision++) {
    if (Math.trunc(0.5 + wMax * 2 ** (precision + 1)) >= 2 ** 15) break;
  }
  const unit = 2 ** precision;
  const intTaps = taps.map(({ xmin, w }) => ({
    xmin,
    w: Int32Array.from(w, (v) => Math.trunc(v < 0 ? -0.5 + v * unit : 0.5 + v * unit)),
  }));
  return { taps: intTaps, precision };
}

function clampByte(acc, precision) {
  return Math.min(255, Math.max(0, Math.floor(acc / 2 ** precision)));
}

// One separable pass over planar uint8 data [3, h, w]: along x (horizontal) or y.
function resamplePass(src, h, w, outSize, horizontal) {
  const { taps, precision } = fixedPointWeights(filterWeights(horizontal ? w : h, outSize));
  const [oh, ow] = horizontal ? [h, outSize] : [outSize, w];
  const out = new Uint8Array(3 * oh * ow);
  const half = precision > 0 ? 2 ** (precision - 1) : 0;
  for (let c = 0; c < 3; c++) {
    for (let y = 0; y < oh; y++) {
      for (let x = 0; x < ow; x++) {
        const { xmin, w: k } = taps[horizontal ? x : y];
        let acc = half;
        if (horizontal) {
          const row = (c * h + y) * w + xmin;
          for (let j = 0; j < k.length; j++) acc += k[j] * src[row + j];
        } else {
          for (let j = 0; j < k.length; j++) acc += k[j] * src[(c * h + xmin + j) * w + x];
        }
        out[(c * oh + y) * ow + x] = clampByte(acc, precision);
      }
    }
  }
  return out;
}

// Resize an interleaved RGBA (or RGB) uint8 image to planar uint8 [3, outH, outW]:
// horizontal pass, rounded to uint8, then vertical pass, as torch does on CPU.
function resizePlanar(pixels, h, w, channels, outH, outW) {
  let planar = new Uint8Array(3 * h * w);
  for (let c = 0; c < 3; c++) for (let i = 0; i < h * w; i++) planar[c * h * w + i] = pixels[i * channels + c];
  if (outW !== w) planar = resamplePass(planar, h, w, outW, true);
  if (outH !== h) planar = resamplePass(planar, h, outW, outH, false);
  return planar;
}

// Interleaved uint8 pixels (RGBA from canvas getImageData, or RGB) of an h x w
// image -> Float32Array [1, 3, size, size] with values in [0, 1], the model input.
export function preprocess(pixels, h, w, { size = 224, channels = 4 } = {}) {
  const [rh, rw] = resizedSize(h, w, size);
  const resized = resizePlanar(pixels, h, w, channels, rh, rw);
  const top = roundHalfEven((rh - size) / 2);
  const left = roundHalfEven((rw - size) / 2);
  const out = new Float32Array(3 * size * size);
  for (let c = 0; c < 3; c++) {
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        out[(c * size + y) * size + x] = resized[(c * rh + top + y) * rw + left + x] * INV_255;
      }
    }
  }
  return out;
}
