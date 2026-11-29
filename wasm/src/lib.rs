//! NeuroWasm — a tiny, dependency-free multilayer perceptron engine.
//!
//! Compiled to `wasm32-unknown-unknown` with SIMD enabled and exposed to
//! JavaScript through a plain C ABI (no wasm-bindgen). JavaScript allocates
//! `f32` buffers inside the module's linear memory, writes inputs into them and
//! calls the exported functions with raw pointers.
//!
//! Model: fully connected layers, a configurable hidden activation, softmax on
//! the output layer and mean cross-entropy loss. Optimisers: SGD with momentum
//! and Adam, both with optional L2 weight decay.

use std::cell::RefCell;

// ---------------------------------------------------------------------------
// Activations
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Act {
    Relu,
    Tanh,
    Sigmoid,
    LeakyRelu,
    Linear,
}

impl Act {
    pub fn from_u32(v: u32) -> Act {
        match v {
            0 => Act::Relu,
            1 => Act::Tanh,
            2 => Act::Sigmoid,
            3 => Act::LeakyRelu,
            _ => Act::Linear,
        }
    }

    #[inline(always)]
    fn apply(self, x: f32) -> f32 {
        match self {
            Act::Relu => x.max(0.0),
            Act::Tanh => tanh(x),
            Act::Sigmoid => 1.0 / (1.0 + exp(-x)),
            Act::LeakyRelu => {
                if x > 0.0 {
                    x
                } else {
                    0.01 * x
                }
            }
            Act::Linear => x,
        }
    }

    /// Derivative expressed in terms of the activation's *output* `a`.
    #[inline(always)]
    fn deriv_from_output(self, a: f32) -> f32 {
        match self {
            Act::Relu => {
                if a > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            Act::Tanh => 1.0 - a * a,
            Act::Sigmoid => a * (1.0 - a),
            Act::LeakyRelu => {
                if a > 0.0 {
                    1.0
                } else {
                    0.01
                }
            }
            Act::Linear => 1.0,
        }
    }
}

#[inline(always)]
fn exp(x: f32) -> f32 {
    x.clamp(-80.0, 80.0).exp()
}

#[inline(always)]
fn tanh(x: f32) -> f32 {
    x.tanh()
}

// ---------------------------------------------------------------------------
// Random numbers (xorshift64*), deterministic per network seed
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn new(seed: u32) -> Rng {
        Rng((seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }
    fn uniform(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / (1u32 << 24) as f32
    }
    fn normal(&mut self) -> f32 {
        // Box–Muller
        let u1 = self.uniform().max(1e-7);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (core::f32::consts::TAU * u2).cos()
    }
}

// ---------------------------------------------------------------------------
// Network
// ---------------------------------------------------------------------------

pub struct Layer {
    pub n_in: usize,
    pub n_out: usize,
    /// Row-major `n_out x n_in`.
    pub w: Vec<f32>,
    pub b: Vec<f32>,
    gw: Vec<f32>,
    gb: Vec<f32>,
    // Optimiser state (momentum / Adam first and second moments).
    mw: Vec<f32>,
    vw: Vec<f32>,
    mb: Vec<f32>,
    vb: Vec<f32>,
}

impl Layer {
    fn new(n_in: usize, n_out: usize, act: Act, rng: &mut Rng) -> Layer {
        // He init for ReLU-like activations, Xavier/Glorot otherwise.
        let scale = match act {
            Act::Relu | Act::LeakyRelu => (2.0 / n_in as f32).sqrt(),
            _ => (1.0 / n_in as f32).sqrt(),
        };
        let n = n_in * n_out;
        let w = (0..n).map(|_| rng.normal() * scale).collect();
        Layer {
            n_in,
            n_out,
            w,
            b: vec![0.0; n_out],
            gw: vec![0.0; n],
            gb: vec![0.0; n_out],
            mw: vec![0.0; n],
            vw: vec![0.0; n],
            mb: vec![0.0; n_out],
            vb: vec![0.0; n_out],
        }
    }
}

pub struct Net {
    pub layers: Vec<Layer>,
    pub act: Act,
    /// `acts[0]` = input batch, `acts[l + 1]` = output of layer `l` (batch-major).
    acts: Vec<Vec<f32>>,
    deltas: Vec<Vec<f32>>,
    batch: usize,
    step: u32,
}

pub const OPT_SGD: u32 = 0;
pub const OPT_ADAM: u32 = 1;

impl Net {
    pub fn new(sizes: &[usize], act: Act, seed: u32) -> Net {
        assert!(sizes.len() >= 2);
        let mut rng = Rng::new(seed);
        let layers = sizes
            .windows(2)
            .map(|p| Layer::new(p[0], p[1], act, &mut rng))
            .collect();
        Net {
            layers,
            act,
            acts: vec![Vec::new(); sizes.len()],
            deltas: vec![Vec::new(); sizes.len()],
            batch: 0,
            step: 0,
        }
    }

    pub fn n_inputs(&self) -> usize {
        self.layers[0].n_in
    }

    pub fn n_outputs(&self) -> usize {
        self.layers.last().unwrap().n_out
    }

    fn ensure_batch(&mut self, n: usize) {
        if self.batch == n && !self.acts[0].is_empty() {
            return;
        }
        self.batch = n;
        let ni = self.n_inputs();
        self.acts[0].resize(n * ni, 0.0);
        self.deltas[0].resize(n * ni, 0.0);
        for (l, layer) in self.layers.iter().enumerate() {
            self.acts[l + 1].resize(n * layer.n_out, 0.0);
            self.deltas[l + 1].resize(n * layer.n_out, 0.0);
        }
    }

    /// Forward pass over a batch. Leaves softmax probabilities in the last
    /// activation buffer.
    pub fn forward(&mut self, x: &[f32], n: usize) {
        self.ensure_batch(n);
        self.acts[0][..x.len()].copy_from_slice(x);
        let last = self.layers.len() - 1;
        for l in 0..self.layers.len() {
            let (lo, hi) = self.acts.split_at_mut(l + 1);
            let input = &lo[l];
            let out = &mut hi[0];
            let layer = &self.layers[l];
            let (ni, no) = (layer.n_in, layer.n_out);
            for s in 0..n {
                let a = &input[s * ni..(s + 1) * ni];
                let o = &mut out[s * no..(s + 1) * no];
                for j in 0..no {
                    o[j] = layer.b[j] + dot(&layer.w[j * ni..(j + 1) * ni], a);
                }
                if l == last {
                    softmax(o);
                } else {
                    for v in o.iter_mut() {
                        *v = self.act.apply(*v);
                    }
                }
            }
        }
    }

    pub fn output(&self) -> &[f32] {
        self.acts.last().unwrap()
    }

    pub fn activations(&self, l: usize) -> &[f32] {
        &self.acts[l]
    }

    /// Mean cross-entropy and accuracy of the last forward pass.
    pub fn loss_acc(&self, y: &[f32], n: usize) -> (f32, f32) {
        let k = self.n_outputs();
        let p = self.output();
        let mut loss = 0.0;
        let mut correct = 0usize;
        for s in 0..n {
            let row = &p[s * k..(s + 1) * k];
            let t = y[s] as usize;
            loss -= row[t].max(1e-7).ln();
            if argmax(row) == t {
                correct += 1;
            }
        }
        (loss / n as f32, correct as f32 / n as f32)
    }

    /// One optimisation step over a mini-batch. Returns the batch loss.
    pub fn train_batch(&mut self, x: &[f32], y: &[f32], n: usize, lr: f32, l2: f32, opt: u32) -> f32 {
        self.forward(x, n);
        let (loss, _) = self.loss_acc(y, n);
        let k = self.n_outputs();
        let last = self.layers.len();
        let inv_n = 1.0 / n as f32;

        // dL/dz for softmax + cross-entropy.
        {
            let p = &self.acts[last];
            let d = &mut self.deltas[last];
            for s in 0..n {
                let t = y[s] as usize;
                for j in 0..k {
                    let target = if j == t { 1.0 } else { 0.0 };
                    d[s * k + j] = (p[s * k + j] - target) * inv_n;
                }
            }
        }

        // Backpropagate.
        for l in (0..self.layers.len()).rev() {
            let layer = &mut self.layers[l];
            let (ni, no) = (layer.n_in, layer.n_out);
            layer.gw.iter_mut().for_each(|g| *g = 0.0);
            layer.gb.iter_mut().for_each(|g| *g = 0.0);
            let a_prev = &self.acts[l];
            let (dlo, dhi) = self.deltas.split_at_mut(l + 1);
            let d = &dhi[0];
            for s in 0..n {
                let a = &a_prev[s * ni..(s + 1) * ni];
                let ds = &d[s * no..(s + 1) * no];
                for j in 0..no {
                    let dj = ds[j];
                    if dj == 0.0 {
                        continue;
                    }
                    layer.gb[j] += dj;
                    axpy(dj, a, &mut layer.gw[j * ni..(j + 1) * ni]);
                }
            }
            if l > 0 {
                let dp = &mut dlo[l];
                dp.iter_mut().for_each(|v| *v = 0.0);
                for s in 0..n {
                    let ds = &d[s * no..(s + 1) * no];
                    let dps = &mut dp[s * ni..(s + 1) * ni];
                    for j in 0..no {
                        let dj = ds[j];
                        if dj != 0.0 {
                            axpy(dj, &layer.w[j * ni..(j + 1) * ni], dps);
                        }
                    }
                    let a = &a_prev[s * ni..(s + 1) * ni];
                    for i in 0..ni {
                        dps[i] *= self.act.deriv_from_output(a[i]);
                    }
                }
            }
        }

        self.step += 1;
        let t = self.step as f32;
        for layer in self.layers.iter_mut() {
            match opt {
                OPT_ADAM => {
                    let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
                    let c1 = 1.0 / (1.0 - b1.powf(t));
                    let c2 = 1.0 / (1.0 - b2.powf(t));
                    adam(&mut layer.w, &layer.gw, &mut layer.mw, &mut layer.vw, lr, l2, b1, b2, c1, c2, eps);
                    adam(&mut layer.b, &layer.gb, &mut layer.mb, &mut layer.vb, lr, 0.0, b1, b2, c1, c2, eps);
                }
                _ => {
                    sgd(&mut layer.w, &layer.gw, &mut layer.mw, lr, l2);
                    sgd(&mut layer.b, &layer.gb, &mut layer.mb, lr, 0.0);
                }
            }
        }
        loss
    }

    pub fn param_count(&self) -> usize {
        self.layers.iter().map(|l| l.w.len() + l.b.len()).sum()
    }

    pub fn params_get(&self, out: &mut [f32]) {
        let mut o = 0;
        for l in &self.layers {
            out[o..o + l.w.len()].copy_from_slice(&l.w);
            o += l.w.len();
            out[o..o + l.b.len()].copy_from_slice(&l.b);
            o += l.b.len();
        }
    }

    pub fn params_set(&mut self, src: &[f32]) {
        let mut o = 0;
        for l in self.layers.iter_mut() {
            let nw = l.w.len();
            l.w.copy_from_slice(&src[o..o + nw]);
            o += nw;
            let nb = l.b.len();
            l.b.copy_from_slice(&src[o..o + nb]);
            o += nb;
        }
    }
}

#[inline(always)]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    // Four independent accumulators let LLVM emit SIMD (f32x4) code.
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc = [0.0f32; 8];
    let chunks = n / 8;
    for c in 0..chunks {
        let i = c * 8;
        for k in 0..8 {
            acc[k] += a[i + k] * b[i + k];
        }
    }
    let mut s = (acc[0] + acc[4]) + (acc[1] + acc[5]) + (acc[2] + acc[6]) + (acc[3] + acc[7]);
    for i in chunks * 8..n {
        s += a[i] * b[i];
    }
    s
}

#[inline(always)]
fn axpy(alpha: f32, x: &[f32], y: &mut [f32]) {
    let n = x.len().min(y.len());
    for (yi, xi) in y[..n].iter_mut().zip(&x[..n]) {
        *yi += alpha * *xi;
    }
}

fn softmax(v: &mut [f32]) {
    let m = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for x in v.iter_mut() {
        *x = exp(*x - m);
        sum += *x;
    }
    let inv = 1.0 / sum;
    for x in v.iter_mut() {
        *x *= inv;
    }
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    best
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn adam(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], lr: f32, l2: f32, b1: f32, b2: f32, c1: f32, c2: f32, eps: f32) {
    for i in 0..p.len() {
        let gi = g[i] + l2 * p[i];
        m[i] = b1 * m[i] + (1.0 - b1) * gi;
        v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
        p[i] -= lr * (m[i] * c1) / ((v[i] * c2).sqrt() + eps);
    }
}

#[inline(always)]
fn sgd(p: &mut [f32], g: &[f32], m: &mut [f32], lr: f32, l2: f32) {
    const MOMENTUM: f32 = 0.9;
    for i in 0..p.len() {
        let gi = g[i] + l2 * p[i];
        m[i] = MOMENTUM * m[i] + gi;
        p[i] -= lr * m[i];
    }
}

// ---------------------------------------------------------------------------
// C ABI exported to JavaScript
// ---------------------------------------------------------------------------

thread_local! {
    static NETS: RefCell<Vec<Option<Net>>> = const { RefCell::new(Vec::new()) };
}

fn with_net<R>(id: u32, f: impl FnOnce(&mut Net) -> R) -> Option<R> {
    NETS.with(|nets| nets.borrow_mut().get_mut(id as usize).and_then(|n| n.as_mut()).map(f))
}

unsafe fn slice<'a>(ptr: *const f32, len: usize) -> &'a [f32] {
    if len == 0 {
        &[]
    } else {
        core::slice::from_raw_parts(ptr, len)
    }
}

unsafe fn slice_mut<'a>(ptr: *mut f32, len: usize) -> &'a mut [f32] {
    if len == 0 {
        &mut []
    } else {
        core::slice::from_raw_parts_mut(ptr, len)
    }
}

/// Allocate `n` zeroed f32s in linear memory and return the pointer.
#[no_mangle]
pub extern "C" fn alloc_f32(n: u32) -> *mut f32 {
    let mut b = vec![0.0f32; n.max(1) as usize].into_boxed_slice();
    let p = b.as_mut_ptr();
    core::mem::forget(b);
    p
}

/// # Safety
/// `ptr`/`n` must come from a matching `alloc_f32` call.
#[no_mangle]
pub unsafe extern "C" fn free_f32(ptr: *mut f32, n: u32) {
    drop(Box::from_raw(core::slice::from_raw_parts_mut(ptr, n.max(1) as usize)));
}

/// Create a network. `sizes` is a list of `n_sizes` layer widths (stored as
/// f32 for convenience). Returns a handle.
///
/// # Safety
/// `sizes` must point to `n_sizes` readable f32s.
#[no_mangle]
pub unsafe extern "C" fn net_new(sizes: *const f32, n_sizes: u32, act: u32, seed: u32) -> u32 {
    let sizes: Vec<usize> = slice(sizes, n_sizes as usize).iter().map(|&v| v.max(1.0) as usize).collect();
    let net = Net::new(&sizes, Act::from_u32(act), seed);
    NETS.with(|nets| {
        let mut nets = nets.borrow_mut();
        if let Some(i) = nets.iter().position(|n| n.is_none()) {
            nets[i] = Some(net);
            i as u32
        } else {
            nets.push(Some(net));
            (nets.len() - 1) as u32
        }
    })
}

#[no_mangle]
pub extern "C" fn net_free(id: u32) {
    NETS.with(|nets| {
        if let Some(slot) = nets.borrow_mut().get_mut(id as usize) {
            *slot = None;
        }
    });
}

/// # Safety
/// `x` holds `n * inputs` f32s, `y` holds `n` class indices (as f32).
#[no_mangle]
pub unsafe extern "C" fn net_train(id: u32, x: *const f32, y: *const f32, n: u32, lr: f32, l2: f32, opt: u32) -> f32 {
    with_net(id, |net| {
        let n = n as usize;
        let x = slice(x, n * net.n_inputs());
        let y = slice(y, n);
        net.train_batch(x, y, n, lr, l2, opt)
    })
    .unwrap_or(f32::NAN)
}

/// Run a forward pass and copy `n * outputs` probabilities into `out`.
///
/// # Safety
/// Buffers must be large enough.
#[no_mangle]
pub unsafe extern "C" fn net_predict(id: u32, x: *const f32, n: u32, out: *mut f32) {
    with_net(id, |net| {
        let n = n as usize;
        let x = slice(x, n * net.n_inputs());
        net.forward(x, n);
        let k = net.n_outputs();
        slice_mut(out, n * k).copy_from_slice(&net.output()[..n * k]);
    });
}

/// Forward pass + mean loss; writes accuracy to `acc_out[0]`. Returns loss.
///
/// # Safety
/// Buffers must be large enough.
#[no_mangle]
pub unsafe extern "C" fn net_evaluate(id: u32, x: *const f32, y: *const f32, n: u32, acc_out: *mut f32) -> f32 {
    with_net(id, |net| {
        let n = n as usize;
        let x = slice(x, n * net.n_inputs());
        let y = slice(y, n);
        net.forward(x, n);
        let (loss, acc) = net.loss_acc(y, n);
        if !acc_out.is_null() {
            *acc_out = acc;
        }
        loss
    })
    .unwrap_or(f32::NAN)
}

#[no_mangle]
pub extern "C" fn net_layer_count(id: u32) -> u32 {
    with_net(id, |n| n.layers.len() as u32).unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn net_layer_in(id: u32, l: u32) -> u32 {
    with_net(id, |n| n.layers.get(l as usize).map(|x| x.n_in as u32).unwrap_or(0)).unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn net_layer_out(id: u32, l: u32) -> u32 {
    with_net(id, |n| n.layers.get(l as usize).map(|x| x.n_out as u32).unwrap_or(0)).unwrap_or(0)
}

/// Pointer to layer `l`'s weight matrix (row-major `out x in`). Valid until the
/// network is freed.
#[no_mangle]
pub extern "C" fn net_weights(id: u32, l: u32) -> *const f32 {
    with_net(id, |n| n.layers.get(l as usize).map(|x| x.w.as_ptr()).unwrap_or(core::ptr::null())).unwrap_or(core::ptr::null())
}

#[no_mangle]
pub extern "C" fn net_biases(id: u32, l: u32) -> *const f32 {
    with_net(id, |n| n.layers.get(l as usize).map(|x| x.b.as_ptr()).unwrap_or(core::ptr::null())).unwrap_or(core::ptr::null())
}

/// Pointer to the activations of layer `l` (0 = input) from the last forward
/// pass, batch-major. Valid until the next call that changes the batch size.
#[no_mangle]
pub extern "C" fn net_activations(id: u32, l: u32) -> *const f32 {
    with_net(id, |n| {
        if (l as usize) < n.acts.len() {
            n.activations(l as usize).as_ptr()
        } else {
            core::ptr::null()
        }
    })
    .unwrap_or(core::ptr::null())
}

#[no_mangle]
pub extern "C" fn net_param_count(id: u32) -> u32 {
    with_net(id, |n| n.param_count() as u32).unwrap_or(0)
}

/// # Safety
/// `out` must hold `net_param_count` f32s.
#[no_mangle]
pub unsafe extern "C" fn net_params_get(id: u32, out: *mut f32) {
    with_net(id, |n| {
        let c = n.param_count();
        n.params_get(slice_mut(out, c));
    });
}

/// # Safety
/// `src` must hold `net_param_count` f32s.
#[no_mangle]
pub unsafe extern "C" fn net_params_set(id: u32, src: *const f32) {
    with_net(id, |n| {
        let c = n.param_count();
        n.params_set(slice(src, c));
    });
}

/// Benchmark kernel: `c = a * b` for square `n x n` matrices. Uses an i-k-j loop
/// order so the inner loop is a SIMD-friendly axpy.
///
/// # Safety
/// Each buffer must hold `n * n` f32s.
#[no_mangle]
pub unsafe extern "C" fn matmul(a: *const f32, b: *const f32, c: *mut f32, n: u32) {
    let n = n as usize;
    let a = slice(a, n * n);
    let b = slice(b, n * n);
    let c = slice_mut(c, n * n);
    c.iter_mut().for_each(|v| *v = 0.0);
    for i in 0..n {
        let ci = &mut c[i * n..(i + 1) * n];
        for k in 0..n {
            axpy(a[i * n + k], &b[k * n..(k + 1) * n], ci);
        }
    }
}

// ---------------------------------------------------------------------------
// Native tests (cargo test)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn xor_data() -> (Vec<f32>, Vec<f32>) {
        (vec![0., 0., 0., 1., 1., 0., 1., 1.], vec![0., 1., 1., 0.])
    }

    #[test]
    fn learns_xor_with_adam() {
        let (x, y) = xor_data();
        let mut net = Net::new(&[2, 8, 2], Act::Tanh, 7);
        for _ in 0..2000 {
            net.train_batch(&x, &y, 4, 0.03, 0.0, OPT_ADAM);
        }
        net.forward(&x, 4);
        let (loss, acc) = net.loss_acc(&y, 4);
        assert_eq!(acc, 1.0, "loss {loss}");
        assert!(loss < 0.05);
    }

    #[test]
    fn learns_xor_with_sgd_relu() {
        let (x, y) = xor_data();
        let mut net = Net::new(&[2, 16, 16, 2], Act::Relu, 3);
        for _ in 0..3000 {
            net.train_batch(&x, &y, 4, 0.05, 0.0, OPT_SGD);
        }
        net.forward(&x, 4);
        assert_eq!(net.loss_acc(&y, 4).1, 1.0);
    }

    #[test]
    fn gradient_matches_finite_difference() {
        let x = vec![0.3, -0.7, 0.1, 0.9, -0.2, 0.5];
        let y = vec![1., 0., 2.];
        for act in [Act::Tanh, Act::Sigmoid, Act::Linear] {
            let mut net = Net::new(&[2, 5, 4, 3], act, 11);
            // Plain SGD with lr=1 and no momentum history: grad = (before - after).
            let before: Vec<f32> = net.layers[0].w.clone();
            let loss_at = |net: &mut Net| {
                net.forward(&x, 3);
                net.loss_acc(&y, 3).0
            };
            let idx = 3;
            let h = 1e-3;
            net.layers[0].w[idx] += h;
            let lp = loss_at(&mut net);
            net.layers[0].w[idx] -= 2.0 * h;
            let lm = loss_at(&mut net);
            net.layers[0].w[idx] += h;
            let numeric = (lp - lm) / (2.0 * h);
            net.train_batch(&x, &y, 3, 1.0, 0.0, OPT_SGD);
            let analytic = before[idx] - net.layers[0].w[idx];
            assert!((numeric - analytic).abs() < 2e-3, "{act:?}: numeric {numeric} analytic {analytic}");
        }
    }

    #[test]
    fn params_roundtrip() {
        let a = Net::new(&[3, 4, 2], Act::Relu, 1);
        let mut b = Net::new(&[3, 4, 2], Act::Relu, 2);
        let mut buf = vec![0.0; a.param_count()];
        a.params_get(&mut buf);
        b.params_set(&buf);
        assert_eq!(a.layers[1].w, b.layers[1].w);
    }
}
