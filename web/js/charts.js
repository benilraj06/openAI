// Small canvas helpers shared by the views.

/** Draws one or two loss curves. history: array of [a, b] (b optional). */
export function drawLossChart(canvas, history, colours = ['#a78bfa', '#22d3ee']) {
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.round((canvas.clientWidth || canvas.width) * dpr);
  const h = Math.round((canvas.clientHeight || canvas.height) * dpr);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, w, h);
  if (history.length < 2) return;
  let max = 0;
  for (const row of history) for (const v of row) if (Number.isFinite(v)) max = Math.max(max, v);
  max = max || 1;
  const pad = 4 * dpr;
  for (let k = 0; k < history[0].length; k++) {
    ctx.beginPath();
    let started = false;
    history.forEach((row, i) => {
      const v = row[k];
      if (!Number.isFinite(v)) return;
      const x = pad + (i / (history.length - 1)) * (w - 2 * pad);
      const y = h - pad - (v / max) * (h - 2 * pad);
      started ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
      started = true;
    });
    ctx.strokeStyle = colours[k];
    ctx.lineWidth = 1.6 * dpr;
    ctx.stroke();
  }
  ctx.font = `${10 * dpr}px system-ui, sans-serif`;
  ctx.fillStyle = colours[0];
  ctx.fillText('train', w - 70 * dpr, 13 * dpr);
  if (history[0].length > 1) {
    ctx.fillStyle = colours[1];
    ctx.fillText('test', w - 34 * dpr, 13 * dpr);
  }
}
