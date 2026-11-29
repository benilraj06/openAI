// 2-D toy datasets for the playground. Points live in [-1, 1]^2, labels are 0/1.

function randn() {
  let u = 0;
  while (!u) u = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * Math.random());
}
const rand = (a, b) => a + Math.random() * (b - a);

export const DATASETS = {
  circle(n, noise) {
    const pts = [];
    for (let i = 0; i < n; i++) {
      const inner = i < n / 2;
      const r = inner ? rand(0, 0.45) : rand(0.65, 0.95);
      const a = rand(0, 2 * Math.PI);
      pts.push([r * Math.cos(a) + randn() * noise * 0.3, r * Math.sin(a) + randn() * noise * 0.3, inner ? 1 : 0]);
    }
    return pts;
  },
  xor(n, noise) {
    const pts = [];
    for (let i = 0; i < n; i++) {
      let x = rand(-0.95, 0.95), y = rand(-0.95, 0.95);
      x += x > 0 ? 0.04 : -0.04;
      y += y > 0 ? 0.04 : -0.04;
      const label = x * y >= 0 ? 1 : 0;
      pts.push([x + randn() * noise * 0.3, y + randn() * noise * 0.3, label]);
    }
    return pts;
  },
  gauss(n, noise) {
    const pts = [];
    const s = 0.12 + noise * 0.5;
    for (let i = 0; i < n; i++) {
      const c = i % 2;
      const m = c ? 0.45 : -0.45;
      pts.push([m + randn() * s, m + randn() * s, c]);
    }
    return pts;
  },
  spiral(n, noise) {
    const pts = [];
    const half = n / 2;
    for (let c = 0; c < 2; c++) {
      for (let i = 0; i < half; i++) {
        const r = (i / half) * 0.9;
        const t = 1.75 * (i / half) * 2 * Math.PI + c * Math.PI;
        pts.push([r * Math.sin(t) + randn() * noise * 0.25, r * Math.cos(t) + randn() * noise * 0.25, c]);
      }
    }
    return pts;
  },
  moons(n, noise) {
    const pts = [];
    for (let i = 0; i < n; i++) {
      const c = i % 2;
      const t = rand(0, Math.PI);
      const x = c ? 1 - Math.cos(t) : Math.cos(t);
      const y = c ? 0.5 - Math.sin(t) : Math.sin(t);
      pts.push([(x - 0.5) * 0.85 + randn() * noise * 0.3, (y - 0.25) * 0.85 + randn() * noise * 0.3, c]);
    }
    return pts;
  },
  rings(n, noise) {
    const pts = [];
    for (let i = 0; i < n; i++) {
      const r = rand(0.05, 0.95);
      const a = rand(0, 2 * Math.PI);
      const label = Math.floor(r / 0.24) % 2;
      pts.push([r * Math.cos(a) + randn() * noise * 0.2, r * Math.sin(a) + randn() * noise * 0.2, label]);
    }
    return pts;
  },
};

// Input feature transforms (the network's input layer).
export const FEATURES = [
  { id: 'x', label: 'x', f: (x) => x },
  { id: 'y', label: 'y', f: (x, y) => y },
  { id: 'x2', label: 'x²', f: (x) => x * x },
  { id: 'y2', label: 'y²', f: (x, y) => y * y },
  { id: 'xy', label: 'x·y', f: (x, y) => x * y },
  { id: 'sinx', label: 'sin x', f: (x) => Math.sin(3 * x) },
  { id: 'siny', label: 'sin y', f: (x, y) => Math.sin(3 * y) },
];
