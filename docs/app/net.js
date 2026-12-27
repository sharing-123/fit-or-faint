// A whole neural network runtime with no dependencies. Plain typed arrays, so it runs on old phones and offline.
export function unpack(buffer) {
  const n = new DataView(buffer).getUint32(0, true), head = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, n)));
  const h = new Uint16Array(buffer, 4 + n), f = new Float32Array(h.length);
  for (let i = 0; i < h.length; i++) { const v = h[i], e = (v >> 10) & 31, m = v & 1023, s = v >> 15 ? -1 : 1; f[i] = s * (e ? 2 ** (e - 15) * (1 + m / 1024) : 2 ** -14 * (m / 1024)); }
  const at = ([o, s]) => f.subarray(o, o + s);
  const walk = o => { for (const k in o) { const v = o[k]; if (v && v.w) { v.w = at(v.w); v.b = at(v.b); } else if (v && typeof v === 'object') walk(v); } };
  walk(head.nets); return head;
}
let fast = null;
/** Optional WebAssembly version of conv, from kernel.js. The plain one below gives the same sums and always works. */
export const speed = k => { fast = k; };
function conv(x, L, c) {
  if (fast) return fast(x, L, c);
  const { w, b, i: I, o: O, k: K, s: S, g: G } = c, p = K >> 1, M = Math.floor((L + 2 * p - K) / S) + 1, y = new Float32Array(O * M), gi = I / G, go = O / G;
  if (K === 1 && S === 1 && G === 1 && I % 8 === 0) {   // same sums, eight channels at a time
    for (let o = 0; o < O; o++) {
      const r = o * L, q = o * I; y.fill(b[o], r, r + L);
      for (let i = 0; i < I; i += 8) {
        const a = w[q + i], c1 = w[q + i + 1], c2 = w[q + i + 2], c3 = w[q + i + 3], c4 = w[q + i + 4], c5 = w[q + i + 5], c6 = w[q + i + 6], c7 = w[q + i + 7], p0 = i * L, p1 = p0 + L, p2 = p1 + L, p3 = p2 + L, p4 = p3 + L, p5 = p4 + L, p6 = p5 + L, p7 = p6 + L;
        for (let t = 0; t < L; t++) y[r + t] += a * x[p0 + t] + c1 * x[p1 + t] + c2 * x[p2 + t] + c3 * x[p3 + t] + c4 * x[p4 + t] + c5 * x[p5 + t] + c6 * x[p6 + t] + c7 * x[p7 + t];
      }
    }
    return [y, L];
  }
  for (let o = 0; o < O; o++) {
    const r = o * M, g = (o / go) | 0; y.fill(b[o], r, r + M);
    for (let i = 0; i < gi; i++) {
      const q = (g * gi + i) * L;
      for (let k = 0; k < K; k++) {
        const v = w[(o * gi + i) * K + k]; if (v === 0) continue;
        const t0 = Math.max(0, Math.ceil((p - k) / S)), t1 = Math.min(M, Math.floor((L - 1 + p - k) / S) + 1);
        for (let t = t0, a = q + t0 * S + k - p; t < t1; t++, a += S) y[r + t] += v * x[a];
      }
    }
  }
  return [y, M];
}
const relu = x => { for (let i = 0; i < x.length; i++) if (x[i] < 0) x[i] = 0; return x; };
const dense = (x, c) => { const y = new Float32Array(c.o); for (let o = 0; o < c.o; o++) { let s = c.b[o]; for (let i = 0; i < c.i; i++) s += c.w[o * c.i + i] * x[i]; y[o] = s; } return y; };
const mean = (x, C, L) => { const m = new Float32Array(C); for (let c = 0; c < C; c++) { let s = 0; for (let t = 0; t < L; t++) s += x[c * L + t]; m[c] = s / L; } return m; };
function pool(x, C, L, s) {
  const M = Math.ceil(L / s), y = new Float32Array(C * M);
  for (let c = 0; c < C; c++) for (let t = 0; t < M; t++) { let v = 0, n = 0; for (let j = t * s; j < Math.min(L, t * s + s); j++, n++) v += x[c * L + j]; y[c * M + t] = v / n; }
  return [y, M];
}
/** x: Float32Array(12 * 1000), millivolt at 100 Hz, absent leads are zeros. Returns { z: logits, map: per-head relevance over time }. */
function forward(net, x) {
  const N = net.stem.i / 2, T = x.length / N, z = new Float32Array(2 * N * T);   // 12 ECG leads, or 2 EEG channels
  for (let l = 0; l < N; l++) { let a = 0; for (let t = 0; t < T; t++) { const v = Math.max(-5, Math.min(5, x[l * T + t])); z[l * T + t] = v; a = Math.max(a, Math.abs(v)); } if (a > 0) z.fill(1, (N + l) * T, (N + 1 + l) * T); }
  let [h, L] = conv(z, T, net.stem); relu(h);
  for (const b of net.blocks) {
    let [y, M] = conv(h, L, b.c1); relu(y); [y, M] = conv(y, M, b.c2); relu(y); [y, M] = conv(y, M, b.c3);
    const e = dense(relu(dense(mean(y, b.c3.o, M), b.se[0])), b.se[1]);
    for (let c = 0; c < b.c3.o; c++) { const g = 1 / (1 + Math.exp(-e[c])); for (let t = 0; t < M; t++) y[c * M + t] *= g; }
    let s = h, R = L; if (b.sk) { if (b.pool > 1) [s, R] = pool(h, b.sk.i, L, b.pool); [s] = conv(s, R, b.sk); }
    for (let i = 0; i < y.length; i++) y[i] += s[i];
    h = relu(y); L = M;
  }
  const C = net.att.i, [a] = conv(h, L, net.att), m = Math.max(...a); let q = 0; for (let t = 0; t < L; t++) q += a[t] = Math.exp(a[t] - m); for (let t = 0; t < L; t++) a[t] /= q;
  const f = new Float32Array(3 * C), arg = new Int32Array(C);
  for (let c = 0; c < C; c++) { let s = 0, mx = -1e9, w = 0; for (let t = 0; t < L; t++) { const v = h[c * L + t]; s += v; w += v * a[t]; if (v > mx) { mx = v; arg[c] = t; } } f[c] = s / L; f[C + c] = mx; f[2 * C + c] = w; }
  const O = net.fc.o, map = new Float32Array(O * L), W = net.fc.w;
  for (let o = 0; o < O; o++) for (let c = 0; c < C; c++) {
    const w0 = W[o * 3 * C + c] / L, w1 = W[(o * 3 + 1) * C + c], w2 = W[(o * 3 + 2) * C + c];
    for (let t = 0; t < L; t++) map[o * L + t] += h[c * L + t] * (w0 + w2 * a[t]);
    map[o * L + arg[c]] += w1 * f[C + c];
  }
  return { z: dense(f, net.fc), map, L };
}
/** Mean of the logits over the ensemble, and mean relevance. */
export function run(model, x) {
  let out; for (const net of model.nets) { const r = forward(net, x); if (!out) out = r; else { r.z.forEach((v, i) => out.z[i] += v); r.map.forEach((v, i) => out.map[i] += v); } }
  const k = model.nets.length; out.z = out.z.map(v => v / k); out.map = out.map.map(v => v / k); return out;
}
