// "Digit Vision": train a 784-128-64-10 network on synthetic digits in a
// worker, then classify what the user draws.

import { generateDigits, createPreprocessor, SIZE } from './digit-data.js';
import { drawLossChart } from './charts.js';
import { saveModel, loadModel } from './store.js';

const $ = (id) => document.getElementById(id);
const MODEL_KEY = 'digits-v1';

export function createDigits({ toast }) {
  const worker = new Worker(new URL('./digits-worker.js', import.meta.url), { type: 'module' });
  const pre = createPreprocessor();
  let trained = false;
  let training = false;
  let firstLayer = null;
  let hidden = null;
  let curve = [];
  let predictPending = false, predictQueued = false;

  // ------------------------------------------------------------ worker
  worker.onmessage = (e) => {
    const m = e.data;
    switch (m.type) {
      case 'progress': {
        const p = 0.35 + 0.65 * ((m.epoch + (m.step + 1) / m.steps) / m.epochs);
        setProgress(p);
        log(`Epoch ${m.epoch + 1}/${m.epochs} · step ${m.step + 1}/${m.steps} · loss ${m.loss.toFixed(4)}`);
        break;
      }
      case 'epoch':
        curve.push([m.trainLoss, m.valLoss]);
        drawLossChart($('dg-curve'), curve);
        log(`Epoch ${m.epoch}/${m.epochs} · val accuracy ${(m.valAcc * 100).toFixed(1)}% · ${(m.ms / 1000).toFixed(1)} s`);
        break;
      case 'done':
        training = false;
        trained = true;
        firstLayer = m.firstLayer;
        $('dg-train').disabled = false;
        $('dg-train').textContent = 'Retrain model';
        setProgress(1);
        log(`${$('dg-log').textContent} — done in ${(m.ms / 1000).toFixed(1)} s. Model saved for offline use.`);
        saveModel(MODEL_KEY, m.params).catch(() => {});
        drawFilters();
        toast('Model trained — draw a digit!');
        requestPredict();
        break;
      case 'loaded':
        trained = true;
        firstLayer = m.firstLayer;
        $('dg-train').textContent = 'Retrain model';
        log('Loaded your previously trained model from on-device storage.');
        setProgress(1);
        drawFilters();
        break;
      case 'prediction':
        predictPending = false;
        showPrediction(m.probs);
        hidden = m.hidden;
        drawFilters();
        if (predictQueued) {
          predictQueued = false;
          requestPredict();
        }
        break;
      case 'error':
        training = false;
        $('dg-train').disabled = false;
        log(`Error: ${m.message}`);
        break;
    }
  };

  const log = (s) => ($('dg-log').textContent = s);
  const setProgress = (p) => ($('dg-progress').style.width = `${Math.round(p * 100)}%`);

  async function startTraining() {
    if (training) return;
    training = true;
    curve = [];
    drawLossChart($('dg-curve'), curve);
    $('dg-train').disabled = true;
    const n = +$('dg-samples').value;
    const epochs = +$('dg-epochs').value;
    log(`Synthesising ${n.toLocaleString()} training images…`);
    setProgress(0);
    const { X, Y } = await generateDigits(n, (p) => {
      setProgress(p * 0.35);
      log(`Synthesising training images… ${Math.round(p * 100)}%`);
    });
    showSamples(X, Y);
    log('Training in a Web Worker (WASM)…');
    worker.postMessage({ type: 'train', X, Y, epochs, batch: 32 }, [X.buffer, Y.buffer]);
  }

  function showSamples(X, Y) {
    const cv = $('dg-samples-view');
    const count = 16;
    cv.width = count * SIZE;
    cv.height = SIZE * 2;
    const ctx = cv.getContext('2d');
    const img = ctx.createImageData(cv.width, cv.height);
    // Two rows: pick samples so each digit appears.
    for (let k = 0; k < count * 2; k++) {
      const idx = (k * 37 + 3) % Y.length;
      const ox = (k % count) * SIZE, oy = ((k / count) | 0) * SIZE;
      for (let y = 0; y < SIZE; y++)
        for (let x = 0; x < SIZE; x++) {
          const v = X[idx * 784 + y * SIZE + x] * 255;
          const o = ((oy + y) * cv.width + ox + x) * 4;
          img.data[o] = v * 0.75;
          img.data[o + 1] = v * 0.85;
          img.data[o + 2] = v;
          img.data[o + 3] = 255;
        }
    }
    ctx.putImageData(img, 0, 0);
  }

  // --------------------------------------------------------- drawing pad
  const pad = $('dg-pad');
  const pctx = pad.getContext('2d', { willReadFrequently: true });
  function clearPad() {
    pctx.fillStyle = '#000';
    pctx.fillRect(0, 0, pad.width, pad.height);
    $('dg-guess').textContent = '?';
    $('dg-conf').textContent = trained ? 'Draw 0–9' : 'Train the model first';
    hidden = null;
    showPrediction(null);
    drawMini(new Float32Array(784));
    drawFilters();
  }
  let drawing = false, last = null;
  const pos = (e) => {
    const r = pad.getBoundingClientRect();
    return [((e.clientX - r.left) / r.width) * pad.width, ((e.clientY - r.top) / r.height) * pad.height];
  };
  pad.addEventListener('pointerdown', (e) => {
    drawing = true;
    pad.setPointerCapture(e.pointerId);
    last = pos(e);
    stroke(last, last);
  });
  pad.addEventListener('pointermove', (e) => {
    if (!drawing) return;
    const p = pos(e);
    stroke(last, p);
    last = p;
  });
  const end = () => {
    drawing = false;
  };
  pad.addEventListener('pointerup', end);
  pad.addEventListener('pointercancel', end);
  function stroke(a, b) {
    pctx.strokeStyle = '#fff';
    pctx.lineWidth = 20;
    pctx.lineCap = pctx.lineJoin = 'round';
    pctx.beginPath();
    pctx.moveTo(a[0], a[1]);
    pctx.lineTo(b[0], b[1]);
    pctx.stroke();
    requestPredict();
  }

  function requestPredict() {
    const x = pre(pad);
    drawMini(x);
    if (!trained) {
      $('dg-conf').textContent = 'Train the model first';
      return;
    }
    if (predictPending) {
      predictQueued = true;
      return;
    }
    predictPending = true;
    worker.postMessage({ type: 'predict', x }, [x.buffer]);
  }

  function drawMini(x) {
    const cv = $('dg-mini');
    const ctx = cv.getContext('2d');
    const img = ctx.createImageData(SIZE, SIZE);
    for (let i = 0; i < 784; i++) {
      const v = x[i] * 255;
      img.data.set([v, v, v, 255], i * 4);
    }
    ctx.putImageData(img, 0, 0);
  }

  // ---------------------------------------------------------- outputs
  const bars = [];
  for (let d = 0; d < 10; d++) {
    const el = document.createElement('div');
    el.className = 'bar';
    el.innerHTML = `<span class="pct"></span><i></i><span>${d}</span>`;
    $('dg-bars').append(el);
    bars.push(el);
  }
  function showPrediction(probs) {
    let best = 0;
    for (let d = 0; d < 10; d++) {
      const p = probs ? probs[d] : 0;
      if (probs && p > probs[best]) best = d;
      bars[d].querySelector('i').style.height = `${Math.max(2, p * 90)}px`;
      bars[d].querySelector('.pct').textContent = probs && p > 0.01 ? `${Math.round(p * 100)}` : '';
    }
    bars.forEach((b, d) => b.classList.toggle('top', !!probs && d === best));
    if (probs) {
      $('dg-guess').textContent = best;
      $('dg-conf').textContent = `${(probs[best] * 100).toFixed(1)}% confident`;
    }
  }

  function drawFilters() {
    const cv = $('dg-filters');
    const cols = 16, rows = 8, cell = SIZE + 4, barH = 5;
    const W = cols * cell, H = rows * (cell + barH);
    if (cv.width !== W) {
      cv.width = W;
      cv.height = H;
    }
    const ctx = cv.getContext('2d');
    ctx.fillStyle = '#05070d';
    ctx.fillRect(0, 0, W, H);
    if (!firstLayer) return;
    const img = ctx.createImageData(W, H);
    let hmax = 1e-6;
    if (hidden) for (const v of hidden) hmax = Math.max(hmax, v);
    for (let j = 0; j < 128; j++) {
      const w = firstLayer.subarray(j * 784, (j + 1) * 784);
      let max = 1e-6;
      for (const v of w) max = Math.max(max, Math.abs(v));
      const ox = (j % cols) * cell + 2, oy = ((j / cols) | 0) * (cell + barH) + 2;
      const act = hidden ? hidden[j] / hmax : 0;
      for (let y = 0; y < SIZE; y++)
        for (let x = 0; x < SIZE; x++) {
          const v = w[y * SIZE + x] / max;
          const o = ((oy + y) * W + ox + x) * 4;
          const a = Math.min(1, Math.abs(v) * 1.4);
          const c = v >= 0 ? [56, 189, 248] : [245, 158, 11];
          const dim = hidden ? 0.35 + 0.65 * act : 1;
          img.data[o] = c[0] * a * dim;
          img.data[o + 1] = c[1] * a * dim;
          img.data[o + 2] = c[2] * a * dim;
          img.data[o + 3] = 255;
        }
      // activation bar
      const bw = Math.round(act * SIZE);
      for (let y = 0; y < 2; y++)
        for (let x = 0; x < bw; x++) {
          const o = ((oy + SIZE + 1 + y) * W + ox + x) * 4;
          img.data.set([167, 139, 250, 255], o);
        }
    }
    ctx.putImageData(img, 0, 0);
  }

  $('dg-train').onclick = startTraining;
  $('dg-clear').onclick = clearPad;
  clearPad();

  // Restore a previously trained model, if any.
  loadModel(MODEL_KEY)
    .then((params) => params && !trained && worker.postMessage({ type: 'load', params }))
    .catch(() => {});

  return { onShow() {}, onHide() {} };
}
