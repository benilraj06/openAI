// Synthetic handwritten-style digit generator + MNIST-style preprocessing.
// Every training image is rendered on the fly, so the app needs no dataset.

export const SIZE = 28;
const SRC = 64; // render resolution for synthetic digits

const rand = (a, b) => a + Math.random() * (b - a);
const pick = (arr) => arr[(Math.random() * arr.length) | 0];
function randn() {
  let u = 0;
  while (!u) u = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * Math.random());
}

function ellipse(cx, cy, rx, ry, a0 = -Math.PI / 2, a1 = a0 + 2 * Math.PI, steps = 14) {
  const pts = [];
  for (let i = 0; i <= steps; i++) {
    const t = a0 + ((a1 - a0) * i) / steps;
    pts.push([cx + rx * Math.cos(t), cy + ry * Math.sin(t)]);
  }
  return pts;
}

// Stroke skeletons in a unit box (y grows downwards). Each digit has variants;
// each variant is a list of polylines.
const SKELETONS = {
  0: [() => [ellipse(0.5, 0.5, 0.3, 0.45)]],
  1: [
    () => [[[0.5, 0.05], [0.5, 0.95]]],
    () => [[[0.3, 0.25], [0.55, 0.05], [0.55, 0.95]]],
    () => [[[0.3, 0.25], [0.55, 0.05], [0.55, 0.95]], [[0.3, 0.95], [0.8, 0.95]]],
  ],
  2: [
    () => [[[0.2, 0.25], [0.35, 0.08], [0.6, 0.05], [0.8, 0.2], [0.75, 0.42], [0.2, 0.95], [0.85, 0.95]]],
    () => [[[0.2, 0.2], [0.5, 0.04], [0.8, 0.22], [0.6, 0.55], [0.2, 0.92], [0.5, 0.85], [0.85, 0.93]]],
  ],
  3: [
    () => [[[0.2, 0.12], [0.5, 0.03], [0.78, 0.15], [0.75, 0.35], [0.45, 0.48], [0.8, 0.6], [0.82, 0.82], [0.5, 0.97], [0.18, 0.88]]],
    () => [[[0.2, 0.06], [0.8, 0.06], [0.45, 0.42], [0.8, 0.6], [0.8, 0.85], [0.5, 0.97], [0.18, 0.88]]],
  ],
  4: [
    () => [[[0.65, 0.95], [0.65, 0.05], [0.15, 0.65], [0.88, 0.65]]],
    () => [[[0.25, 0.05], [0.18, 0.6], [0.85, 0.6]], [[0.68, 0.3], [0.65, 0.97]]],
  ],
  5: [
    () => [[[0.78, 0.05], [0.28, 0.05], [0.22, 0.45], [0.5, 0.38], [0.78, 0.5], [0.82, 0.75], [0.6, 0.95], [0.2, 0.88]]],
    () => [[[0.28, 0.06], [0.22, 0.45], [0.5, 0.38], [0.78, 0.5], [0.82, 0.75], [0.6, 0.95], [0.2, 0.88]], [[0.28, 0.06], [0.8, 0.06]]],
  ],
  6: [
    () => [[[0.72, 0.06], [0.4, 0.2], [0.2, 0.55], [0.25, 0.85], [0.5, 0.97], [0.78, 0.82], [0.75, 0.6], [0.5, 0.5], [0.22, 0.65]]],
    () => [[[0.65, 0.04], [0.3, 0.4], ...ellipse(0.5, 0.72, 0.27, 0.24, Math.PI, 3 * Math.PI)]],
  ],
  7: [
    () => [[[0.15, 0.06], [0.85, 0.06], [0.4, 0.95]]],
    () => [[[0.15, 0.06], [0.85, 0.06], [0.45, 0.95]], [[0.35, 0.5], [0.8, 0.5]]],
    () => [[[0.15, 0.15], [0.85, 0.06], [0.55, 0.95]]],
  ],
  8: [
    () => {
      const pts = [];
      for (let i = 0; i <= 28; i++) {
        const t = (i / 28) * 2 * Math.PI;
        pts.push([0.5 + 0.28 * Math.sin(2 * t), 0.5 - 0.45 * Math.cos(t)]);
      }
      return [pts];
    },
    () => [ellipse(0.5, 0.27, 0.22, 0.22), ellipse(0.5, 0.72, 0.28, 0.24)],
  ],
  9: [
    () => [[...ellipse(0.48, 0.3, 0.27, 0.25, 0, 2 * Math.PI), [0.72, 0.95]]],
    () => [ellipse(0.48, 0.3, 0.27, 0.25), [[0.75, 0.3], [0.5, 0.95]]],
  ],
};

const FONTS = ['sans-serif', 'serif', 'monospace', 'Arial', 'Helvetica', 'Georgia', 'Verdana', 'Trebuchet MS', 'Courier New', 'Times New Roman', 'Comic Sans MS', 'cursive'];

function drawSkeleton(ctx, digit) {
  const strokes = pick(SKELETONS[digit])();
  const s = SRC * rand(0.55, 0.75);
  const rot = rand(-0.25, 0.25);
  const shear = rand(-0.3, 0.2);
  const sx = rand(0.7, 1.15);
  ctx.save();
  ctx.translate(SRC / 2, SRC / 2);
  ctx.rotate(rot);
  ctx.transform(1, 0, shear, 1, 0, 0);
  ctx.scale(sx * s, s);
  ctx.translate(-0.5, -0.5);
  ctx.lineCap = ctx.lineJoin = 'round';
  ctx.strokeStyle = '#fff';
  ctx.lineWidth = rand(0.07, 0.15);
  for (const stroke of strokes) {
    const p = stroke.map(([x, y]) => [x + randn() * 0.025, y + randn() * 0.025]);
    ctx.beginPath();
    ctx.moveTo(p[0][0], p[0][1]);
    for (let i = 1; i < p.length - 1; i++) {
      const mx = (p[i][0] + p[i + 1][0]) / 2, my = (p[i][1] + p[i + 1][1]) / 2;
      ctx.quadraticCurveTo(p[i][0], p[i][1], mx, my);
    }
    ctx.lineTo(p.at(-1)[0], p.at(-1)[1]);
    ctx.stroke();
  }
  ctx.restore();
}

function drawFont(ctx, digit) {
  ctx.save();
  ctx.translate(SRC / 2, SRC / 2);
  ctx.rotate(rand(-0.2, 0.2));
  ctx.transform(1, 0, rand(-0.25, 0.15), 1, 0, 0);
  ctx.font = `${Math.random() < 0.5 ? 'bold ' : ''}${(rand(34, 46)) | 0}px ${pick(FONTS)}`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = ctx.strokeStyle = '#fff';
  ctx.lineJoin = 'round';
  ctx.lineWidth = rand(0, 4);
  ctx.fillText(String(digit), 0, 2);
  if (ctx.lineWidth > 0.5) ctx.strokeText(String(digit), 0, 2);
  ctx.restore();
}

/**
 * Generator of synthetic samples. Returns { X: Float32Array(n*784), Y: Float32Array(n) }.
 * Yields to the event loop periodically and reports progress (0..1).
 */
export async function generateDigits(n, onProgress) {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = SRC;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  const pre = createPreprocessor();
  const X = new Float32Array(n * SIZE * SIZE);
  const Y = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const d = i % 10;
    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, SRC, SRC);
    if (Math.random() < 0.6) drawSkeleton(ctx, d);
    else drawFont(ctx, d);
    X.set(pre(canvas), i * SIZE * SIZE);
    Y[i] = d;
    if (i % 500 === 499) {
      onProgress?.((i + 1) / n);
      await new Promise((r) => setTimeout(r));
    }
  }
  return { X, Y };
}

/**
 * MNIST-style normalisation: crop to the ink bounding box, scale it to fit a
 * 20×20 box preserving aspect ratio, and centre by centre of mass in 28×28.
 */
export function createPreprocessor() {
  const box = document.createElement('canvas');
  box.width = box.height = SIZE;
  const bctx = box.getContext('2d', { willReadFrequently: true });
  return function preprocess(src) {
    const w = src.width, h = src.height;
    const sctx = src.getContext('2d', { willReadFrequently: true });
    const data = sctx.getImageData(0, 0, w, h).data;
    let x0 = w, y0 = h, x1 = -1, y1 = -1;
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++)
        if (data[(y * w + x) * 4] > 40) {
          if (x < x0) x0 = x;
          if (x > x1) x1 = x;
          if (y < y0) y0 = y;
          if (y > y1) y1 = y;
        }
    const out = new Float32Array(SIZE * SIZE);
    if (x1 < 0) return out;
    const bw = x1 - x0 + 1, bh = y1 - y0 + 1;
    const scale = 20 / Math.max(bw, bh);
    const dw = bw * scale, dh = bh * scale;
    bctx.fillStyle = '#000';
    bctx.fillRect(0, 0, SIZE, SIZE);
    bctx.imageSmoothingEnabled = true;
    bctx.imageSmoothingQuality = 'high';
    bctx.drawImage(src, x0, y0, bw, bh, (SIZE - dw) / 2, (SIZE - dh) / 2, dw, dh);
    const px = bctx.getImageData(0, 0, SIZE, SIZE).data;
    let m = 0, mx = 0, my = 0;
    const g = new Float32Array(SIZE * SIZE);
    for (let i = 0; i < SIZE * SIZE; i++) {
      const v = px[i * 4] / 255;
      g[i] = v;
      m += v;
      mx += v * (i % SIZE);
      my += v * ((i / SIZE) | 0);
    }
    const sx = Math.round(SIZE / 2 - 0.5 - mx / m), sy = Math.round(SIZE / 2 - 0.5 - my / m);
    for (let y = 0; y < SIZE; y++)
      for (let x = 0; x < SIZE; x++) {
        const ox = x - sx, oy = y - sy;
        if (ox >= 0 && oy >= 0 && ox < SIZE && oy < SIZE) out[y * SIZE + x] = g[oy * SIZE + ox];
      }
    return out;
  };
}
