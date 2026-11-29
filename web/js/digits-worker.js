// Background thread: trains and runs the digit-recognition network in WASM.
import { loadEngine, Activation, Optimizer } from './nn.js';

export const ARCH = [784, 128, 64, 10];
let net = null;

async function getNet() {
  if (!net) {
    const engine = await loadEngine();
    net = engine.network(ARCH, Activation.relu, 1234);
  }
  return net;
}

async function train({ X, Y, epochs, batch = 32 }) {
  // Fresh random weights for every training run.
  const engine = await loadEngine();
  net?.free();
  net = engine.network(ARCH, Activation.relu, (Math.random() * 1e9) | 0);
  const nn = net;
  const d = 784;
  const N = Y.length;
  const nVal = Math.round(N * 0.1);
  const nTrain = N - nVal;
  const valX = X.subarray(nTrain * d), valY = Y.subarray(nTrain);
  const order = Array.from({ length: nTrain }, (_, i) => i);
  const xb = new Float32Array(batch * d), yb = new Float32Array(batch);
  const steps = Math.floor(nTrain / batch);
  const t0 = performance.now();
  for (let e = 0; e < epochs; e++) {
    for (let i = nTrain - 1; i > 0; i--) {
      const j = (Math.random() * (i + 1)) | 0;
      [order[i], order[j]] = [order[j], order[i]];
    }
    // Cosine learning-rate decay from 2e-3.
    let lossSum = 0;
    for (let s = 0; s < steps; s++) {
      const progress = (e * steps + s) / (epochs * steps);
      const lr = 2e-4 + 0.5 * (2e-3 - 2e-4) * (1 + Math.cos(Math.PI * progress));
      for (let b = 0; b < batch; b++) {
        const idx = order[s * batch + b];
        // Light augmentation: random 1px shift.
        const dx = ((Math.random() * 3) | 0) - 1, dy = ((Math.random() * 3) | 0) - 1;
        const src = idx * d, dst = b * d;
        for (let y = 0; y < 28; y++)
          for (let x = 0; x < 28; x++) {
            const ox = x - dx, oy = y - dy;
            xb[dst + y * 28 + x] = ox >= 0 && oy >= 0 && ox < 28 && oy < 28 ? X[src + oy * 28 + ox] : 0;
          }
        yb[b] = Y[idx];
      }
      lossSum += nn.train(xb, yb, { lr, optimizer: Optimizer.adam, l2: 1e-5 });
      if (s % 40 === 39 || s === steps - 1) {
        postMessage({ type: 'progress', epoch: e, step: s, steps, epochs, loss: lossSum / (s + 1) });
      }
    }
    const val = nn.evaluate(valX, valY);
    postMessage({ type: 'epoch', epoch: e + 1, epochs, trainLoss: lossSum / steps, valLoss: val.loss, valAcc: val.accuracy, ms: performance.now() - t0 });
  }
  const params = nn.getParams();
  postMessage({ type: 'done', params, ms: performance.now() - t0, firstLayer: nn.weights(0) }, [params.buffer]);
}

async function predict({ x }) {
  const nn = await getNet();
  const probs = nn.predict(x, 1);
  const hidden = nn.activations(1, 1);
  postMessage({ type: 'prediction', probs, hidden });
}

async function load({ params }) {
  const nn = await getNet();
  nn.setParams(params);
  postMessage({ type: 'loaded', firstLayer: nn.weights(0) });
}

self.onmessage = async (e) => {
  try {
    const msg = e.data;
    if (msg.type === 'train') await train(msg);
    else if (msg.type === 'predict') await predict(msg);
    else if (msg.type === 'load') await load(msg);
  } catch (err) {
    postMessage({ type: 'error', message: String(err?.message || err) });
  }
};
