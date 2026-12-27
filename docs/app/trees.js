// The feature reader: signal features, boosted trees and exact Shapley values, with no dependencies. Mirrors src/features_eeg.py.
const W = 1000, STEP = 200, F = 17, NB = 35, K0 = 5, K1 = 400, BANDS = [[.5, 2], [2, 4], [4, 8], [8, 13], [13, 20], [20, 30], [30, 40]];
export const NAMES = ['power 0.5 to 2 Hz', 'delta power, 2 to 4 Hz', 'theta power, 4 to 8 Hz', 'alpha power, 8 to 13 Hz', 'beta power, 13 to 20 Hz', 'fast beta power, 20 to 30 Hz', 'power 30 to 40 Hz', 'line length', 'amplitude', 'spikiness', 'largest swing', 'zero crossings', 'spectral disorder', 'main rhythm', 'strength of the main rhythm', 'upper edge of the spectrum', 'steady activity'];
export const KIND = ['', 'against this recording', 'over half a minute', 'over 80 seconds', 'compared with the minute before'];
let COS, SIN; const HAN = Float64Array.from({ length: W }, (_, i) => .5 - .5 * Math.cos(2 * Math.PI * i / (W - 1)));
function tables() { COS = new Float32Array(W); SIN = new Float32Array(W); for (let i = 0; i < W; i++) { COS[i] = Math.cos(2 * Math.PI * i / W); SIN[i] = Math.sin(2 * Math.PI * i / W); } }
function channel(c, a, out, o) {
  let mean = 0, big = 0; for (let t = 0; t < W; t++) { mean += c[a + t]; big = Math.max(big, Math.abs(c[a + t])); } mean /= W; const m = new Float64Array(W), h = new Float64Array(W); let v = 0, q = 0, zc = 0; for (let t = 0; t < W; t++) { m[t] = c[a + t] - mean; h[t] = m[t] * HAN[t]; const s = m[t] * m[t]; v += s; q += s * s; if (t && (m[t] < 0) !== (m[t - 1] < 0)) zc++; }
  const sd = Math.sqrt(v / W) + 1e-3, p = new Float64Array(K1 + 1); let T = 1e-6; for (let k = K0; k <= K1; k++) { let r = 0, i = 0, j = 0; for (let t = 0; t < W; t++) { r += h[t] * COS[j]; i -= h[t] * SIN[j]; j += k; if (j >= W) j -= W; } p[k] = r * r + i * i; T += p[k]; }
  BANDS.forEach(([l, u], b) => { let s = 0; for (let k = Math.round(l * 10); k < Math.round(u * 10); k++) s += p[k]; out[o + b] = Math.log(s + 1e-3); });
  let ll = 0, low = Infinity; for (let s = 0; s < 10; s++) { let e = 0; for (let t = 0; t < 99; t++) e += Math.abs(c[a + s * 99 + t + 1] - c[a + s * 99 + t]); low = Math.min(low, e / 99); } for (let t = 1; t < W; t++) ll += Math.abs(c[a + t] - c[a + t - 1]);
  let en = 0, mx = 0, im = K0, cs = 0, ed = -1; for (let k = K0; k <= K1; k++) { const n = p[k] / T; en -= n * Math.log(n + 1e-9); if (n > mx) { mx = n; im = k; } cs += n; if (ed < 0 && cs > .9) ed = k; } if (ed < 0) ed = K0;
  [Math.log(ll / (W - 1) + 1e-3), Math.log(sd), Math.min(q / W / sd ** 4, 50), Math.log(big + 1e-3), zc / (W - 1), en, im / 10, mx, ed / 10, Math.log(low + 1e-3)].forEach((x, i) => out[o + 7 + i] = x);
}
const median = v => { const s = Float64Array.from(v).sort(), n = s.length; return n % 2 ? s[n >> 1] : (s[n / 2 - 1] + s[n / 2]) / 2; };
/** e: two channels in background units, null when missing. ref: middle and spread of the whole recording, when only a part of it is given. */
export function features(e, ref) {
  if (!COS) tables(); const L = (e[0] || e[1]).length, n = Math.floor((L - W) / STEP) + 1, b = new Float32Array(n * NB).fill(NaN);
  for (let i = 0; i < n; i++) { const a = i * STEP; for (let c = 0; c < 2; c++) if (e[c]) channel(e[c], a, b, i * NB + c * F); if (e[0] && e[1]) { let u = 0, v = 0, x = 0, y = 0, z = 0; for (let t = 0; t < W; t++) { u += e[0][a + t]; v += e[1][a + t]; } u /= W; v /= W; for (let t = 0; t < W; t++) { const p = e[0][a + t] - u, q = e[1][a + t] - v; x += p * q; y += p * p; z += q * q; } b[i * NB + 34] = x / W / (Math.sqrt(y / W) * Math.sqrt(z / W) + 1e-6); } }
  if (!ref) { ref = { md: [], sp: [] }; for (let j = 0; j < NB; j++) { const c = Array.from({ length: n }, (_, i) => b[i * NB + j]), m = c[0] === c[0] ? median(c) : NaN; ref.md.push(m); ref.sp.push(m === m ? median(c.map(v => Math.abs(v - m))) * 1.4826 + 1e-2 : NaN); } }
  const X = new Float32Array(n * NB * 5), C = new Float64Array((n + 1) * NB);
  for (let i = 0; i < n; i++) for (let j = 0; j < NB; j++) { const v = b[i * NB + j], z = v === v ? Math.max(-15, Math.min(15, (v - ref.md[j]) / ref.sp[j])) : NaN; X[i * NB * 5 + j] = v; X[i * NB * 5 + NB + j] = z; C[(i + 1) * NB + j] = C[i * NB + j] + (z === z ? z : 0); }
  const cl = v => Math.max(0, Math.min(n, v)), mean = (i, j, l, h) => { const p = cl(i + l), q = cl(i + h + 1); return (C[q * NB + j] - C[p * NB + j]) / Math.max(q - p, 1); };
  for (let i = 0; i < n; i++) for (let j = 0; j < NB; j++) { const o = i * NB * 5, ok = X[o + NB + j] === X[o + NB + j], ar = mean(i, j, -7, 7); X[o + 2 * NB + j] = ok ? ar : NaN; X[o + 3 * NB + j] = ok ? mean(i, j, -20, 20) : NaN; X[o + 4 * NB + j] = ok ? ar - mean(i, j, -35, -5) : NaN; }
  return { X, n, w: NB * 5, ref };
}
/** Trees from tools/pack_trees.py. Each node: feature (or -1), limit, default side for a missing value, children, value, cover. */
export function unpackTrees(buf) { const n = new DataView(buf).getUint32(0, true), h = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n))), N = h.nodes; let o = 4 + n; const take = (T, k) => { const v = new T(buf.slice(o, o + k * T.BYTES_PER_ELEMENT)); o += k * T.BYTES_PER_ELEMENT; return v; }; return { ...h, th: take(Float64Array, N), val: take(Float32Array, N), cov: take(Float32Array, N), f: take(Int16Array, N), l: take(Uint16Array, N), r: take(Uint16Array, N), d: take(Uint8Array, N) }; }
const goLeft = (M, i, x) => { const v = x[M.f[i]]; return v === v ? v <= M.th[i] : M.d[i] === 1; };
export function predict(M, x) { let s = 0; for (const a of M.roots) { let i = a; while (M.f[i] >= 0) i = a + (goLeft(M, i, x) ? M.l[i] : M.r[i]); s += M.val[i]; } return s; }
/** Exact Shapley values for trees (Lundberg and others, Nat Mach Intell 2020, path-dependent form). Adds up to the prediction minus base. */
export function shap(M, x) {
  const phi = new Float64Array(M.width); let base = 0;
  for (const a of M.roots) {
    const mean = i => M.f[i] < 0 ? M.val[i] : (M.cov[a + M.l[i]] * mean(a + M.l[i]) + M.cov[a + M.r[i]] * mean(a + M.r[i])) / M.cov[i]; base += mean(a);
    const ext = (m, z, o, f) => { const p = m.map(q => ({ ...q })), l = p.length; p.push({ f, z, o, w: l ? 0 : 1 }); for (let i = l - 1; i >= 0; i--) { p[i + 1].w += o * p[i].w * (i + 1) / (l + 1); p[i].w = z * p[i].w * (l - i) / (l + 1); } return p; };
    const un = (m, i) => { const l = m.length - 1, p = m.map(q => ({ ...q })), { o, z } = m[i]; let n = m[l].w; for (let j = l - 1; j >= 0; j--) { if (o) { const t = p[j].w; p[j].w = n * (l + 1) / ((j + 1) * o); n = t - p[j].w * z * (l - j) / (l + 1); } else p[j].w = p[j].w * (l + 1) / (z * (l - j)); } for (let j = i; j < l; j++) { p[j].f = p[j + 1].f; p[j].z = p[j + 1].z; p[j].o = p[j + 1].o; } p.pop(); return p; };
    const rec = (i, m, z, o, f) => { m = ext(m, z, o, f); if (M.f[i] < 0) { for (let k = 1; k < m.length; k++) { let w = 0; for (const q of un(m, k)) w += q.w; phi[m[k].f] += w * (m[k].o - m[k].z) * M.val[i]; } return; }
      const L = a + M.l[i], R = a + M.r[i], [h, c] = goLeft(M, i, x) ? [L, R] : [R, L]; let iz = 1, io = 1; const k = m.findIndex((q, j) => j > 0 && q.f === M.f[i]); if (k > 0) { iz = m[k].z; io = m[k].o; m = un(m, k); } rec(h, m, iz * M.cov[h] / M.cov[i], io, M.f[i]); rec(c, m, iz * M.cov[c] / M.cov[i], 0, M.f[i]); };
    rec(a, [], 1, 1, -1);
  }
  return { phi, base };
}
