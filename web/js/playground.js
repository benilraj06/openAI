// Interactive neural-network playground: trains a small MLP live in WASM and
// visualises decision boundaries, per-neuron responses and weights.

import { Activation, Optimizer } from './nn.js';
import { DATASETS, FEATURES } from './datasets.js';
import { drawLossChart } from './charts.js';

const G = 48; // resolution of the activation grid
const MAX_LAYERS = 6;
const MAX_WIDTH = 8;
const N_POINTS = 400;

const $ = (id) => document.getElementById(id);

// Diverging colour map: -1 → amber, 0 → near-black, +1 → sky blue.
const NEG = [245, 158, 11];
const POS = [56, 189, 248];
const MID = [16, 20, 34];
function colour(v, out, o) {
  const t = Math.max(-1, Math.min(1, v));
  const c = t < 0 ? NEG : POS;
  const a = Math.abs(t);
  out[o] = MID[0] + (c[0] - MID[0]) * a;
  out[o + 1] = MID[1] + (c[1] - MID[1]) * a;
  out[o + 2] = MID[2] + (c[2] - MID[2]) * a;
  out[o + 3] = 255;
}

export function createPlayground(engine) {
  const state = {
    dataset: 'circle',
    noise: 0.1,
    split: 0.7,
    features: new Set(['x', 'y']),
    hidden: [4, 4],
    activation: 'tanh',
    lr: 0.01,
    optimizer: 'adam',
    l2: 0,
    batch: 16,
    speed: 1,
    playing: false,
    epoch: 0,
    showTest: false,
    history: [],
  };
  let train = [], test = [];
  let net = null;
  let trainX, trainY, testX, testY, gridX;
  let order = [];
  let thumbs = []; // thumbs[layer][neuron] = {canvas, ctx, img}
  let links = []; // links[layer][j*ni+i] = <path>
  let lastPerf = { samples: 0, ms: 0, t: performance.now() };

  // ------------------------------------------------------------------ data
  function regenerate() {
    const pts = DATASETS[state.dataset](N_POINTS, state.noise);
    for (let i = pts.length - 1; i > 0; i--) {
      const j = (Math.random() * (i + 1)) | 0;
      [pts[i], pts[j]] = [pts[j], pts[i]];
    }
    const k = Math.round(pts.length * state.split);
    train = pts.slice(0, k);
    test = pts.slice(k);
    encodeData();
    resetNet();
  }

  const activeFeatures = () => FEATURES.filter((f) => state.features.has(f.id));

  function featurize(points) {
    const fs = activeFeatures();
    const X = new Float32Array(points.length * fs.length);
    points.forEach((p, i) => fs.forEach((f, k) => (X[i * fs.length + k] = f.f(p[0], p[1]))));
    return X;
  }

  function encodeData() {
    trainX = featurize(train);
    trainY = Float32Array.from(train, (p) => p[2]);
    testX = featurize(test);
    testY = Float32Array.from(test, (p) => p[2]);
    const grid = [];
    for (let r = 0; r < G; r++)
      for (let c = 0; c < G; c++) grid.push([(c + 0.5) / G * 2 - 1, 1 - (r + 0.5) / G * 2]);
    gridX = featurize(grid);
    order = train.map((_, i) => i);
  }

  // --------------------------------------------------------------- network
  function resetNet() {
    net?.free();
    const sizes = [activeFeatures().length, ...state.hidden, 2];
    net = engine.network(sizes, Activation[state.activation]);
    state.epoch = 0;
    state.history = [];
    $('pg-params').textContent = `${net.paramCount.toLocaleString()} parameters`;
    $('pg-layer-count').textContent = `${state.hidden.length} hidden layer${state.hidden.length === 1 ? '' : 's'}`;
    buildNetView();
    recordMetrics();
    render();
  }

  function trainEpoch() {
    const n = train.length;
    if (!n) return 0;
    const nf = net.inputs;
    const bs = Math.min(state.batch, n);
    for (let i = n - 1; i > 0; i--) {
      const j = (Math.random() * (i + 1)) | 0;
      [order[i], order[j]] = [order[j], order[i]];
    }
    const xb = new Float32Array(bs * nf);
    const yb = new Float32Array(bs);
    const opts = { lr: state.lr, l2: state.l2, optimizer: Optimizer[state.optimizer] };
    for (let s = 0; s + bs <= n; s += bs) {
      for (let b = 0; b < bs; b++) {
        const idx = order[s + b];
        xb.set(trainX.subarray(idx * nf, idx * nf + nf), b * nf);
        yb[b] = trainY[idx];
      }
      net.train(xb, yb, opts);
    }
    state.epoch++;
    return n;
  }

  function recordMetrics() {
    const tr = train.length ? net.evaluate(trainX, trainY) : { loss: NaN };
    const te = test.length ? net.evaluate(testX, testY) : { loss: NaN, accuracy: NaN };
    state.history.push([tr.loss, te.loss]);
    if (state.history.length > 400) state.history.splice(0, state.history.length - 400);
    $('pg-epoch').textContent = String(state.epoch).padStart(4, '0');
    $('pg-train-loss').textContent = fmt(tr.loss);
    $('pg-test-loss').textContent = fmt(te.loss);
    $('pg-test-acc').textContent = Number.isFinite(te.accuracy) ? `${(te.accuracy * 100).toFixed(1)}%` : '–';
    drawLossChart($('pg-loss'), state.history);
  }
  const fmt = (v) => (Number.isFinite(v) ? v.toFixed(3) : '–');

  // -------------------------------------------------------- network view
  function buildNetView() {
    const host = $('pg-net');
    host.innerHTML = '';
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.classList.add('links');
    const cols = document.createElement('div');
    cols.className = 'net-cols';
    host.append(svg, cols);
    thumbs = [];

    const sizes = net.sizes;
    sizes.forEach((size, l) => {
      const col = document.createElement('div');
      col.className = 'net-col';
      const head = document.createElement('div');
      head.className = 'col-head';
      const isHidden = l > 0 && l < sizes.length - 1;
      if (l === 0) head.innerHTML = '<span>Features</span><span>click to toggle</span>';
      else if (l === sizes.length - 1) head.innerHTML = '<span>Output</span><span>p(class B)</span>';
      else {
        const pm = document.createElement('div');
        pm.className = 'pm';
        pm.append(widthBtn('−', l - 1, -1), widthBtn('+', l - 1, +1));
        head.append(pm);
        const lbl = document.createElement('span');
        lbl.textContent = `${size} neuron${size > 1 ? 's' : ''}`;
        head.append(lbl);
      }
      col.append(head);

      const layerThumbs = [];
      if (l === 0) {
        // Show all features; disabled ones are dimmed and not wired.
        let k = 0;
        FEATURES.forEach((f) => {
          const on = state.features.has(f.id);
          const t = makeNeuron(f.label);
          t.el.classList.add('feature');
          if (!on) t.el.classList.add('off');
          t.el.title = on ? `Disable ${f.label}` : `Enable ${f.label}`;
          t.el.onclick = () => toggleFeature(f.id);
          col.append(t.el);
          if (on) layerThumbs[k++] = t;
          else drawFeatureStatic(t, f);
        });
      } else if (l === sizes.length - 1) {
        const t = makeNeuron('out');
        col.append(t.el);
        layerThumbs.push(t); // shows p(B)
      } else {
        for (let j = 0; j < size; j++) {
          const t = makeNeuron();
          col.append(t.el);
          layerThumbs.push(t);
        }
      }
      if (isHidden || l === 0) col.dataset.layer = l;
      thumbs.push(layerThumbs);
      cols.append(col);
    });

    // Links
    links = [];
    for (let l = 0; l < sizes.length - 1; l++) {
      const ni = sizes[l];
      const no = l === sizes.length - 2 ? 1 : sizes[l + 1];
      const arr = [];
      for (let j = 0; j < no; j++)
        for (let i = 0; i < ni; i++) {
          const p = document.createElementNS('http://www.w3.org/2000/svg', 'path');
          p.setAttribute('fill', 'none');
          svg.append(p);
          arr[j * ni + i] = p;
        }
      links.push(arr);
    }
    requestAnimationFrame(layoutLinks);
  }

  function widthBtn(label, h, delta) {
    const b = document.createElement('button');
    b.className = 'icon-btn sm';
    b.textContent = label;
    b.setAttribute('aria-label', `${delta > 0 ? 'Add' : 'Remove'} neuron in layer ${h + 1}`);
    b.onclick = () => {
      const v = state.hidden[h] + delta;
      if (v < 1 || v > MAX_WIDTH) return;
      state.hidden[h] = v;
      resetNet();
    };
    return b;
  }

  function makeNeuron(tag) {
    const el = document.createElement('div');
    el.className = 'neuron';
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = G;
    el.append(canvas);
    if (tag) {
      const s = document.createElement('span');
      s.className = 'tag';
      s.textContent = tag;
      el.append(s);
    }
    const ctx = canvas.getContext('2d');
    return { el, canvas, ctx, img: ctx.createImageData(G, G) };
  }

  function drawFeatureStatic(t, f) {
    const d = t.img.data;
    for (let r = 0; r < G; r++)
      for (let c = 0; c < G; c++) {
        const x = (c + 0.5) / G * 2 - 1, y = 1 - (r + 0.5) / G * 2;
        colour(f.f(x, y), d, (r * G + c) * 4);
      }
    t.ctx.putImageData(t.img, 0, 0);
  }

  function layoutLinks() {
    const host = $('pg-net');
    const svg = host.querySelector('svg.links');
    if (!svg) return;
    const base = host.getBoundingClientRect();
    const cols = host.querySelector('.net-cols');
    svg.setAttribute('width', cols.scrollWidth);
    svg.setAttribute('height', cols.scrollHeight);
    const pos = thumbs.map((layer) =>
      layer.filter(Boolean).map((t) => {
        const r = t.el.getBoundingClientRect();
        return { l: r.left - base.left + host.scrollLeft, r: r.right - base.left + host.scrollLeft, y: r.top - base.top + r.height / 2 };
      }),
    );
    links.forEach((arr, l) => {
      const ni = pos[l].length;
      arr.forEach((p, k) => {
        const i = k % ni, j = (k / ni) | 0;
        const a = pos[l][i], b = pos[l + 1][j];
        if (!a || !b) return;
        const mx = (a.r + b.l) / 2;
        p.setAttribute('d', `M${a.r},${a.y} C${mx},${a.y} ${mx},${b.y} ${b.l},${b.y}`);
      });
    });
    updateLinkStyles();
  }

  function updateLinkStyles() {
    const last = links.length - 1;
    links.forEach((arr, l) => {
      let w = net.weights(l);
      if (l === last) {
        // Two softmax outputs: show the effective weight towards class B (logit difference).
        const ni = net.sizes[l];
        w = w.subarray(ni, 2 * ni).map((v, i) => v - w[i]);
      }
      let max = 1e-6;
      for (const v of w) max = Math.max(max, Math.abs(v));
      arr.forEach((p, k) => {
        const v = w[k];
        const a = Math.min(1, Math.abs(v) / Math.max(1, max));
        p.setAttribute('stroke', v >= 0 ? '#38bdf8' : '#f59e0b');
        p.setAttribute('stroke-width', (0.4 + a * 4).toFixed(2));
        p.setAttribute('stroke-opacity', (0.25 + a * 0.75).toFixed(2));
      });
    });
  }

  // ------------------------------------------------------------- render
  function render() {
    const n = G * G;
    const probs = net.predict(gridX, n);
    const sizes = net.sizes;
    for (let l = 0; l < sizes.length - 1; l++) {
      const acts = net.activations(l, n);
      const k = sizes[l];
      for (let j = 0; j < k; j++) {
        const t = thumbs[l][j];
        if (!t) continue;
        let max = 1e-6;
        const sig = state.activation === 'sigmoid' && l > 0;
        for (let s = 0; s < n; s++) {
          const v = sig ? acts[s * k + j] * 2 - 1 : acts[s * k + j];
          max = Math.max(max, Math.abs(v));
        }
        const norm = l === 0 ? 1 : Math.max(max, sig || state.activation === 'tanh' ? 1 : 0);
        const d = t.img.data;
        for (let s = 0; s < n; s++) {
          const v = sig ? acts[s * k + j] * 2 - 1 : acts[s * k + j];
          colour(v / norm, d, s * 4);
        }
        t.ctx.putImageData(t.img, 0, 0);
      }
    }
    // Output neuron + big plot
    const out = thumbs[sizes.length - 1][0];
    const d = out.img.data;
    for (let s = 0; s < n; s++) colour(probs[s * 2 + 1] * 2 - 1, d, s * 4);
    out.ctx.putImageData(out.img, 0, 0);
    drawPlot(out.canvas);
    updateLinkStyles();
  }

  function drawPlot(src) {
    const cv = $('pg-plot');
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const size = Math.round(cv.clientWidth * dpr) || 320;
    if (cv.width !== size) cv.width = cv.height = size;
    const ctx = cv.getContext('2d');
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.globalAlpha = 0.85;
    ctx.drawImage(src, 0, 0, size, size);
    ctx.globalAlpha = 1;
    // grid lines
    ctx.strokeStyle = 'rgba(255,255,255,.08)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(size / 2, 0); ctx.lineTo(size / 2, size);
    ctx.moveTo(0, size / 2); ctx.lineTo(size, size / 2);
    ctx.stroke();
    const dot = (p, testPt) => {
      const x = (p[0] + 1) / 2 * size, y = (1 - p[1]) / 2 * size;
      ctx.beginPath();
      ctx.arc(x, y, 3.2 * dpr, 0, Math.PI * 2);
      ctx.fillStyle = p[2] ? '#38bdf8' : '#f59e0b';
      ctx.fill();
      ctx.lineWidth = (testPt ? 1.8 : 1) * dpr;
      ctx.strokeStyle = testPt ? '#000' : '#fff';
      ctx.stroke();
    };
    train.forEach((p) => dot(p, false));
    if (state.showTest) test.forEach((p) => dot(p, true));
  }

  // --------------------------------------------------------------- loop
  function frame() {
    if (!state.playing) return;
    const t0 = performance.now();
    let samples = 0;
    // `speed` epochs per frame; 0 = as many as fit in ~10 ms.
    let k = 0;
    do {
      samples += trainEpoch();
      k++;
    } while (state.speed ? k < state.speed : performance.now() - t0 < 10 && samples < 50000);
    const t1 = performance.now();
    lastPerf.samples += samples;
    lastPerf.ms += t1 - t0;
    recordMetrics();
    render();
    if (t1 - lastPerf.t > 1000) {
      const us = (lastPerf.ms * 1000) / Math.max(1, lastPerf.samples);
      $('pg-perf').textContent = `${Math.round(lastPerf.samples / ((t1 - lastPerf.t) / 1000)).toLocaleString()} samples/s · ${us.toFixed(1)} µs per forward+backward pass (WASM)`;
      lastPerf = { samples: 0, ms: 0, t: t1 };
    }
    requestAnimationFrame(frame);
  }

  function setPlaying(p) {
    state.playing = p;
    $('pg-play').classList.toggle('playing', p);
    if (p) {
      lastPerf = { samples: 0, ms: 0, t: performance.now() };
      requestAnimationFrame(frame);
    }
  }

  function toggleFeature(id) {
    if (state.features.has(id)) {
      if (state.features.size === 1) return;
      state.features.delete(id);
    } else state.features.add(id);
    encodeData();
    resetNet();
  }

  // ------------------------------------------------------------ controls
  function buildDatasetPicker() {
    const host = $('pg-datasets');
    Object.keys(DATASETS).forEach((name) => {
      const b = document.createElement('button');
      b.title = name;
      b.setAttribute('aria-label', `${name} dataset`);
      b.setAttribute('aria-pressed', name === state.dataset);
      const c = document.createElement('canvas');
      c.width = c.height = 60;
      const ctx = c.getContext('2d');
      ctx.fillStyle = '#0b0f1a';
      ctx.fillRect(0, 0, 60, 60);
      DATASETS[name](160, 0.05).forEach((p) => {
        ctx.fillStyle = p[2] ? '#38bdf8' : '#f59e0b';
        ctx.fillRect((p[0] + 1) * 30 - 1, (1 - p[1]) * 30 - 1, 2.2, 2.2);
      });
      b.append(c);
      b.onclick = () => {
        state.dataset = name;
        host.querySelectorAll('button').forEach((x) => x.setAttribute('aria-pressed', x === b));
        regenerate();
      };
      host.append(b);
    });
  }

  function bindControls() {
    $('pg-play').onclick = () => setPlaying(!state.playing);
    $('pg-step').onclick = () => {
      setPlaying(false);
      trainEpoch();
      recordMetrics();
      render();
    };
    $('pg-reset').onclick = () => resetNet();
    $('pg-regen').onclick = () => regenerate();
    $('pg-lr').onchange = (e) => (state.lr = +e.target.value);
    $('pg-opt').onchange = (e) => (state.optimizer = e.target.value);
    $('pg-l2').onchange = (e) => (state.l2 = +e.target.value);
    $('pg-speed').onchange = (e) => (state.speed = +e.target.value);
    $('pg-batch').onchange = (e) => (state.batch = +e.target.value);
    $('pg-act').onchange = (e) => {
      state.activation = e.target.value;
      resetNet();
    };
    $('pg-noise').oninput = (e) => {
      $('pg-noise-v').textContent = e.target.value;
      state.noise = e.target.value / 100;
    };
    $('pg-noise').onchange = () => regenerate();
    $('pg-split').oninput = (e) => {
      $('pg-split-v').textContent = `${e.target.value}%`;
      state.split = e.target.value / 100;
    };
    $('pg-split').onchange = () => regenerate();
    $('pg-show-test').onchange = (e) => {
      state.showTest = e.target.checked;
      render();
    };
    $('pg-layer-plus').onclick = () => {
      if (state.hidden.length >= MAX_LAYERS) return;
      state.hidden.push(state.hidden.at(-1) || 4);
      resetNet();
    };
    $('pg-layer-minus').onclick = () => {
      if (!state.hidden.length) return;
      state.hidden.pop();
      resetNet();
    };
    $('pg-plot').addEventListener('click', (e) => {
      const r = e.currentTarget.getBoundingClientRect();
      const x = ((e.clientX - r.left) / r.width) * 2 - 1;
      const y = 1 - ((e.clientY - r.top) / r.height) * 2;
      train.push([x, y, e.shiftKey ? 0 : 1]);
      encodeData();
      recordMetrics();
      render();
    });
    window.addEventListener('resize', () => requestAnimationFrame(layoutLinks));
  }

  buildDatasetPicker();
  bindControls();
  regenerate();

  return {
    onShow() {
      requestAnimationFrame(() => {
        layoutLinks();
        render();
      });
    },
    onHide() {
      setPlaying(false);
    },
  };
}
