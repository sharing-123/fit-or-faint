// Paper strip to signal. Input is RGBA pixels of one cropped lead. No dependencies.
const median = a => { const b = Float32Array.from(a).sort(); return b.length ? b[b.length >> 1] : 0; };
/** Size of one small square in pixels, from the periodicity of the printed grid. Returns 0 when no grid is found. */
export function gridSize(rgba, W, H) {
  // Printed paper has two rhythms at once, a line every square and a heavier line every fifth. Look for the size that explains both.
  const g = (x, y) => rgba[(y * W + x) * 4 + 1];
  const prof = (n, m, at) => { const p = new Float32Array(n), st = Math.max(1, m / 140 | 0); for (let i = 0; i < n; i++) { const v = []; for (let j = 0; j < m; j += st) v.push(at(i, j)); p[i] = median(v); } const R = 40; return p.map((v, i) => { let s = 0, k = 0; for (let j = Math.max(0, i - R); j <= Math.min(n - 1, i + R); j++, k++) s += p[j]; return v - s / k; }); };
  const amp = (d, f) => { const c = Math.cos(6.2831853 * f), s = Math.sin(6.2831853 * f); let x = 1, y = 0, a = 0, b = 0; for (let i = 0; i < d.length; i++) { a += d[i] * x; b += d[i] * y; const u = x * c - y * s; y = x * s + y * c; x = u; } return Math.hypot(a, b) / d.length; };
  const P = [prof(W, H, g), prof(H, W, (y, x) => g(x, y))].map(d => ({ d, rms: Math.sqrt(d.reduce((s, v) => s + v * v, 0) / d.length) + 1e-6 }));
  let best = [0, 0];
  for (const { d, rms } of P) { const step = Math.min(.004, 1.2 / d.length); for (let s = 3.2; s < Math.min(40, d.length / 12); s *= 1 + step) { const v = Math.sqrt(amp(d, 1 / s) * amp(d, .2 / s)) / rms; if (v > best[1]) best = [s, v]; } }
  return best[1] > .1 ? best[0] : 0;
}
/** Trace the ink. mm = pixels per small square. Returns millivolt at 100 Hz, plus the traced line for display. */
export function trace(rgba, W, H, mm, { speed = 25, gain = 10 } = {}) {
  const ink = new Float32Array(W * H), B = Math.max(8, Math.round(mm * 5));
  // red channel hides a red or orange grid; dividing by the local paper brightness hides shadows
  const cols = Math.ceil(W / B), rows = Math.ceil(H / B), bg = new Float32Array(cols * rows);
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) { const v = []; for (let y = r * B; y < Math.min(H, r * B + B); y += 2) for (let x = c * B; x < Math.min(W, c * B + B); x += 2) v.push(rgba[(y * W + x) * 4]); v.sort((p, q) => p - q); bg[r * cols + c] = v[Math.floor(v.length * .7)] || 255; }
  const bgAt = (x, y) => { const u = Math.min(cols - 1, Math.max(0, x / B - .5)), v = Math.min(rows - 1, Math.max(0, y / B - .5)), a = u | 0, b = v | 0, p = Math.min(cols - 1, a + 1), q = Math.min(rows - 1, b + 1), s = u - a, t = v - b; return (bg[b * cols + a] * (1 - s) + bg[b * cols + p] * s) * (1 - t) + (bg[q * cols + a] * (1 - s) + bg[q * cols + p] * s) * t; };
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) ink[y * W + x] = Math.max(0, 1 - rgba[(y * W + x) * 4] / Math.max(30, bgAt(x, y)));
  // ink is the darkest thing in nearly every column, a printed grid line is not
  const dark = new Float32Array(W); for (let x = 0; x < W; x++) { let m = 0; for (let y = 0; y < H; y++) m = Math.max(m, ink[y * W + x]); dark[x] = m; }
  const th = Math.max(.15, .55 * median(dark));
  // candidates per column: runs of ink
  const runs = []; const thick = [];
  for (let x = 0; x < W; x++) { const r = []; let s = -1; for (let y = 0; y <= H; y++) { const on = y < H && ink[y * W + x] > th; if (on && s < 0) s = y; if (!on && s >= 0) { let w = 0, c = 0; for (let j = s; j < y; j++) { w += ink[j * W + x]; c += j * ink[j * W + x]; } r.push([s, y - 1, w, c / w]); s = -1; } } runs.push(r); for (const q of r) thick.push(q[1] - q[0] + 1); }
  const pen = Math.max(1, median(thick)), base = median(runs.filter(r => r.length).map(r => r.reduce((a, b) => b[2] > a[2] ? b : a)[3]));
  // Viterbi: prefer heavy ink and touching neighbours
  let prev = null; const back = []; let last = -1;
  for (let x = 0; x < W; x++) {
    const r = runs[x]; if (!r.length) { back.push(null); continue; }
    const cost = r.map(q => -Math.min(q[2], pen * 6) / pen + .002 * Math.abs(q[3] - base) / mm), from = r.map(() => -1);
    if (prev) r.forEach((q, i) => { let b = 1e9, k = 0; prev.r.forEach((p, j) => { const gap = Math.max(0, q[0] - p[1], p[0] - q[1]), c = prev.c[j] + Math.min(12, gap / mm * 2) / Math.sqrt(x - last); if (c < b) { b = c; k = j; } }); cost[i] += b; from[i] = k; });
    prev = { r, c: cost }; back.push({ from, x }); last = x;
  }
  if (!prev) return { mv: new Float32Array(0), line: [] };
  const Y = new Float32Array(W).fill(NaN); let k = prev.c.indexOf(Math.min(...prev.c));
  for (let x = W - 1; x >= 0; x--) { if (!back[x]) continue; const q = runs[x][k], h = q[1] - q[0] + 1; Y[x] = h > 2.2 * pen ? (q[1] - base > base - q[0] ? q[1] - pen / 2 : q[0] + pen / 2) : q[3]; k = back[x].from[k]; if (k < 0) k = 0; }
  let a = Y.findIndex(v => v === v), z = W - 1; while (z > 0 && Y[z] !== Y[z]) z--;
  for (let x = a + 1; x <= z; x++) if (Y[x] !== Y[x]) { let e = x; while (Y[e] !== Y[e]) e++; for (let j = x; j < e; j++) Y[j] = Y[x - 1] + (Y[e] - Y[x - 1]) * (j - x + 1) / (e - x + 1); }
  // page tilt: remove a straight line fitted to the running median
  const seg = 12, px = [], py = []; for (let s = 0; s < seg; s++) { const u = a + (z - a) * s / seg | 0, v = a + (z - a) * (s + 1) / seg | 0; px.push((u + v) / 2); py.push(median(Y.subarray(u, v))); }
  const mx = px.reduce((p, q) => p + q) / seg, my = py.reduce((p, q) => p + q) / seg; let sl = 0, sx = 0; px.forEach((p, i) => { sl += (p - mx) * (py[i] - my); sx += (p - mx) ** 2; }); sl /= sx;
  const pps = mm * speed, n = Math.min(1000, Math.floor((z - a) / pps * 100)), mv = new Float32Array(Math.max(0, n)), b0 = median(Y.subarray(a, z + 1).map((v, i) => v - sl * (a + i - mx)));
  for (let i = 0; i < n; i++) { const u = a + i / 100 * pps, w = pps / 100; if (w <= 1.5) { const j = u | 0, t = u - j; mv[i] = Y[j] * (1 - t) + (Y[Math.min(z, j + 1)]) * t; } else { let s = 0, c = 0; for (let j = Math.max(a, Math.round(u - w / 2)); j <= Math.min(z, Math.round(u + w / 2)); j++) { s += Y[j]; c++; } mv[i] = s / c; } mv[i] = -(mv[i] - sl * (u - mx) - b0) / mm / gain; }
  return { mv, line: Array.from(Y), a, z, seconds: (z - a) / pps };
}
