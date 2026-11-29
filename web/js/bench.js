// Matrix-multiplication benchmark: Rust/WASM (SIMD) vs. plain JavaScript.
const $ = (id) => document.getElementById(id);

function matmulJS(a, b, c, n) {
  c.fill(0);
  for (let i = 0; i < n; i++) {
    const ci = i * n;
    for (let k = 0; k < n; k++) {
      const aik = a[ci + k];
      const bk = k * n;
      for (let j = 0; j < n; j++) c[ci + j] += aik * b[bk + j];
    }
  }
}

const tick = () => new Promise((r) => setTimeout(r, 0));

function best(fn, reps) {
  let t = Infinity;
  for (let r = 0; r < reps; r++) {
    const t0 = performance.now();
    fn();
    t = Math.min(t, performance.now() - t0);
  }
  return t;
}

export function createBench(engine) {
  async function run() {
    const btn = $('bn-run');
    btn.disabled = true;
    const n = +$('bn-size').value;
    const out = $('bn-results');
    out.innerHTML = '<p class="muted">Running…</p>';
    await tick();

    const a = new Float32Array(n * n).map(() => Math.random() - 0.5);
    const b = new Float32Array(n * n).map(() => Math.random() - 0.5);
    const cj = new Float32Array(n * n);
    const A = engine.buffer(n * n).set(a), B = engine.buffer(n * n).set(b), C = engine.buffer(n * n);
    const reps = n <= 256 ? 5 : 3;

    // Warm-up both paths so JIT tiers settle.
    matmulJS(a, b, cj, Math.min(n, 128));
    engine.x.matmul(A.ptr, B.ptr, C.ptr, Math.min(n, 128));
    await tick();
    const tw = best(() => engine.x.matmul(A.ptr, B.ptr, C.ptr, n), reps);
    await tick();
    const tj = best(() => matmulJS(a, b, cj, n), reps);

    // Verify both produce the same result.
    let maxErr = 0;
    const cw = C.array;
    for (let i = 0; i < n * n; i += 97) maxErr = Math.max(maxErr, Math.abs(cw[i] - cj[i]));
    A.free(); B.free(); C.free();

    const flops = 2 * n ** 3;
    const rows = [
      { name: 'WASM + SIMD', ms: tw, colour: 'linear-gradient(90deg,#7c5cff,#22d3ee)' },
      { name: 'JavaScript', ms: tj, colour: '#f59e0b' },
    ];
    const slow = Math.max(tw, tj);
    out.innerHTML = rows
      .map(
        (r) => `<div class="bench-row"><span>${r.name}</span>
        <div class="track"><div class="fill" style="width:0;background:${r.colour}" data-w="${(r.ms / slow) * 100}"></div></div>
        <span class="val">${r.ms.toFixed(1)} ms<br><small class="muted">${(flops / r.ms / 1e6).toFixed(2)} GFLOP/s</small></span></div>`,
      )
      .join('') +
      `<div class="speedup">WASM is <b>${(tj / tw).toFixed(2)}×</b> ${tj >= tw ? 'faster' : 'the speed of JS'} for ${n}×${n}.</div>`;
    requestAnimationFrame(() => out.querySelectorAll('.fill').forEach((f) => (f.style.width = `${f.dataset.w}%`)));
    $('bn-note').textContent = `Best of ${reps} runs · ${(flops / 1e6).toFixed(0)} MFLOP per multiply · results agree to ${maxErr.toExponential(1)} · lower time is better.`;
    btn.disabled = false;
  }
  $('bn-run').onclick = run;
  return { onShow() {}, onHide() {} };
}
