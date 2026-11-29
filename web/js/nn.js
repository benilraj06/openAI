// Thin JavaScript wrapper around the Rust/WASM neural-network engine (nn.wasm).
// Works on the main thread and inside module Web Workers.

export const Activation = { relu: 0, tanh: 1, sigmoid: 2, leaky: 3, linear: 4 };
export const Optimizer = { sgd: 0, adam: 1 };

let enginePromise = null;

export function loadEngine(url = new URL('../nn.wasm', import.meta.url)) {
  if (!enginePromise) {
    enginePromise = (async () => {
      const bytes = await (await fetch(url)).arrayBuffer();
      const { instance } = await WebAssembly.instantiate(bytes, {});
      return new Engine(instance.exports, bytes.byteLength);
    })();
  }
  return enginePromise;
}

class Engine {
  constructor(exports, size) {
    this.x = exports;
    this.size = size;
  }
  get memory() {
    return this.x.memory.buffer;
  }
  /** Allocate a Float32 buffer that lives in WASM linear memory. */
  buffer(n) {
    return new WasmBuffer(this, n);
  }
  /** Fresh Float32Array view onto WASM memory (views detach when memory grows). */
  view(ptr, n) {
    return new Float32Array(this.memory, ptr, n);
  }
  network(sizes, activation = Activation.relu, seed = (Math.random() * 2 ** 31) | 0) {
    return new Network(this, sizes, activation, seed);
  }
}

class WasmBuffer {
  constructor(engine, n) {
    this.engine = engine;
    this.n = n;
    this.ptr = engine.x.alloc_f32(n);
  }
  get array() {
    return this.engine.view(this.ptr, this.n);
  }
  set(src, offset = 0) {
    this.array.set(src, offset);
    return this;
  }
  free() {
    if (this.ptr) this.engine.x.free_f32(this.ptr, this.n);
    this.ptr = 0;
  }
}

/** Grow-on-demand scratch buffers keyed by name, to avoid per-call allocations. */
class Scratch {
  constructor(engine) {
    this.engine = engine;
    this.bufs = {};
  }
  get(name, n) {
    let b = this.bufs[name];
    if (!b || b.n < n) {
      b?.free();
      b = this.bufs[name] = this.engine.buffer(Math.max(n, 16));
    }
    return b;
  }
  free() {
    Object.values(this.bufs).forEach((b) => b.free());
    this.bufs = {};
  }
}

export class Network {
  constructor(engine, sizes, activation, seed) {
    this.engine = engine;
    this.sizes = sizes.slice();
    this.activation = activation;
    const s = engine.buffer(sizes.length).set(sizes);
    this.id = engine.x.net_new(s.ptr, sizes.length, activation, seed >>> 0);
    s.free();
    this.scratch = new Scratch(engine);
  }
  get inputs() {
    return this.sizes[0];
  }
  get outputs() {
    return this.sizes[this.sizes.length - 1];
  }
  get paramCount() {
    return this.engine.x.net_param_count(this.id);
  }

  /** One optimisation step on a mini-batch. x: Float32Array(n*inputs), y: class indices. */
  train(x, y, { lr = 0.01, l2 = 0, optimizer = Optimizer.adam } = {}) {
    const n = y.length;
    const xb = this.scratch.get('x', x.length).set(x);
    const yb = this.scratch.get('y', n).set(y);
    return this.engine.x.net_train(this.id, xb.ptr, yb.ptr, n, lr, l2, optimizer);
  }

  /** Returns a Float32Array(n*outputs) of class probabilities. */
  predict(x, n = x.length / this.inputs) {
    const xb = this.scratch.get('x', x.length).set(x);
    const ob = this.scratch.get('o', n * this.outputs);
    this.engine.x.net_predict(this.id, xb.ptr, n, ob.ptr);
    return ob.array.slice(0, n * this.outputs);
  }

  evaluate(x, y) {
    const n = y.length;
    const xb = this.scratch.get('x', x.length).set(x);
    const yb = this.scratch.get('y', n).set(y);
    const ab = this.scratch.get('acc', 1);
    const loss = this.engine.x.net_evaluate(this.id, xb.ptr, yb.ptr, n, ab.ptr);
    return { loss, accuracy: ab.array[0] };
  }

  /** Activations of layer l (0 = input) from the most recent forward pass of n samples. */
  activations(l, n) {
    return this.engine.view(this.engine.x.net_activations(this.id, l), n * this.sizes[l]).slice();
  }

  weights(l) {
    const x = this.engine.x;
    return this.engine.view(x.net_weights(this.id, l), this.sizes[l] * this.sizes[l + 1]).slice();
  }

  biases(l) {
    return this.engine.view(this.engine.x.net_biases(this.id, l), this.sizes[l + 1]).slice();
  }

  getParams() {
    const n = this.paramCount;
    const b = this.scratch.get('p', n);
    this.engine.x.net_params_get(this.id, b.ptr);
    return b.array.slice(0, n);
  }

  setParams(params) {
    const b = this.scratch.get('p', params.length).set(params);
    this.engine.x.net_params_set(this.id, b.ptr);
  }

  free() {
    this.scratch.free();
    this.engine.x.net_free(this.id);
  }
}
