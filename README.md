# NeuroWasm — neural networks in your browser

An installable, offline-capable **Progressive Web App** that showcases neural-network
technology with a **Rust engine compiled to WebAssembly**. Everything (training *and*
inference) runs on your device. No server, no ML framework, no dataset download.

## Features

| Tab | What it shows |
| --- | --- |
| **Playground** | Train a multilayer perceptron live on 2-D datasets (circle, XOR, gaussians, spiral, moons, rings). Change layers, neurons, activation, optimiser, learning rate, L2, batch size and input features. Every neuron shows a heat-map of how it responds across the input plane; links show the weights' sign and size; the output plot shows the decision boundary moving as the network learns. Click to add your own points. |
| **Digit Vision** | Trains a 784 → 128 → 64 → 10 network in a **Web Worker** on ~12k digits it draws itself (stroke skeletons plus system fonts, with random rotation, shear and stroke width). Then draw a digit and watch the probabilities and first-layer feature detectors light up. The trained model is saved in IndexedDB, so it's still there offline. |
| **WASM vs JS** | Benchmarks the same matrix-multiply algorithm in Rust→WASM (SIMD128) and plain JavaScript on your device. |
| **How it works** | Architecture overview and glossary. |

## Architecture

```
wasm/src/lib.rs        Rust MLP engine: forward pass, backprop, softmax + cross-entropy,
                       SGD-momentum and Adam, L2, He/Xavier init. Raw C ABI exports.
                       No dependencies, no wasm-bindgen; ~45 KB .wasm
web/nn.wasm            Compiled engine (committed so web/ can be served as-is)
web/js/nn.js           JS wrapper: allocates Float32 buffers in WASM memory (zero-copy)
web/js/playground.js   Interactive playground + visualisations
web/js/digits*.js      Digit Vision UI, synthetic data generator, training worker
web/js/bench.js        WASM vs JS benchmark
web/sw.js              Service worker: pre-caches every asset including the .wasm
web/manifest.webmanifest  PWA manifest (icons, shortcuts, standalone display)
```

## Run it

Requirements: a Rust toolchain (only to rebuild the engine) and any static file server.

```bash
./build.sh
```

```bash
cd web && python3 -m http.server 8080
```

Open http://localhost:8080. Service workers need `localhost` or HTTPS. Use the
**Install app** button, or your browser's install option, to add it to your home screen.

`./build.sh` runs the engine's native unit tests (including a finite-difference
gradient check) before building `web/nn.wasm`.

## Deploy (GitHub Pages)

`web/` is a fully static site that uses only relative paths, so it works at
`https://<user>.github.io/<repo>/`. `.github/workflows/pages.yml` runs on every push
to `main`: it builds the engine, stamps the service-worker cache version with the
commit SHA (so installed copies get the update prompt), and deploys `web/` to Pages.

One-time setup (recommended): **Settings → Pages → Source: GitHub Actions**, and make
`main` the default branch (the `github-pages` environment only accepts deployments from it).
The app is then served at `https://<user>.github.io/<repo>/`.

If Pages is instead set to **Deploy from a branch** (`main`, `/ (root)`), it still works:
the root `index.html` redirects to `web/`, and `.nojekyll` stops Jekyll processing.
The service-worker version is not stamped automatically in that mode, so bump
`VERSION` in `web/sw.js` by hand when you change assets.

## Engine API (WASM exports)

`alloc_f32`, `free_f32`, `net_new(sizes, n, activation, seed)`, `net_train(id, x, y, n, lr, l2, opt)`,
`net_predict`, `net_evaluate`, `net_activations`, `net_weights`, `net_biases`,
`net_params_get/set`, `net_param_count`, `net_layer_*`, `net_free`, `matmul`.

Activations: 0 ReLU, 1 tanh, 2 sigmoid, 3 leaky ReLU, 4 linear. Optimisers: 0 SGD+momentum, 1 Adam.
