// Small signal helpers shared by the page, the offline app and the tests.
export const LEADS = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6'];
/** Average down or interpolate up to 100 Hz. */
export function to100(x, fs) {
  const n = Math.floor(x.length / fs * 100), y = new Float32Array(n), r = fs / 100;
  for (let i = 0; i < n; i++) { if (r > 1) { const a = i * r - r / 2, b = a + r; let s = 0, w = 0; for (let j = Math.max(0, Math.ceil(a)); j < Math.min(x.length, b); j++) { s += x[j]; w++; } y[i] = w ? s / w : 0; } else { const u = i * r, j = u | 0, t = u - j; y[i] = x[j] * (1 - t) + (x[Math.min(x.length - 1, j + 1)]) * t; } }
  return y;
}
export function highpass(x, k = 60) { const n = x.length, y = new Float32Array(n), g = i => x[Math.min(n - 1, Math.max(0, i))]; let s = 0; for (let j = -k / 2; j < k / 2; j++) s += g(j); for (let i = 0; i < n; i++) { y[i] = x[i] - s / k; s += g(i + k / 2) - g(i - k / 2); } return y; }
/** Heart beats from the steepness of the trace. Returns sample positions at 100 Hz. */
export function beats(leads) {
  const n = leads[0].length, e = new Float32Array(n);
  for (const x of leads) { let m = 0; const d = new Float32Array(n); for (let i = 2; i < n - 2; i++) { d[i] = Math.abs(x[i + 2] - x[i - 2]); m += d[i]; } if (m) for (let i = 0; i < n; i++) e[i] += d[i] / m * n; }
  const s = new Float32Array(n); for (let i = 0; i < n; i++) { let a = 0; for (let j = -4; j <= 4; j++) a += e[Math.min(n - 1, Math.max(0, i + j))]; s[i] = a; }
  const q = Float32Array.from(s).sort(), hi = q[Math.floor(n * .97)], lo = q[n >> 1], th = lo + (hi - lo) * .4, out = [];
  for (let i = 1; i < n - 1; i++) if (s[i] > th && s[i] >= s[i - 1] && s[i] > s[i + 1]) { if (out.length && i - out[out.length - 1] < 25) { if (s[i] > s[out[out.length - 1]]) out[out.length - 1] = i; } else out.push(i); }
  return out;
}
export function rate(b) { if (b.length < 3) return NaN; const d = b.slice(1).map((v, i) => v - b[i]).sort((p, q) => p - q); return Math.round(6000 / d[d.length >> 1]); }
/** CSV or text. Columns may be named by lead; otherwise 12 columns are taken in the usual order and one column as lead II. */
export function parseTable(text, fs) {
  const rows = text.trim().split(/\r?\n/).map(r => r.split(/[,;\t]| +/).map(s => s.trim()).filter(s => s !== '')), first = rows[0], named = first.some(v => Number.isNaN(+v)), body = (named ? rows.slice(1) : rows).filter(r => r.length && !Number.isNaN(+r[0]));
  const col = {}; if (named) first.forEach((h, i) => { const k = LEADS.findIndex(l => l.toLowerCase() === h.replace(/lead|_|"|\s/gi, '').toLowerCase()); if (k >= 0) col[k] = i; }); 
  if (!Object.keys(col).length) { const w = body[0].length; if (w >= 12) for (let k = 0; k < 12; k++) col[k] = k + (w === 13 ? 1 : 0); else col[1] = w - 1; }
  const out = Array(12).fill(null); let mx = []; for (const k in col) { out[k] = Float32Array.from(body, r => +r[col[k]] || 0); }
  for (const x of out) if (x) { const s = Float32Array.from(x).sort(); mx.push(s[Math.floor(s.length * .995)] - s[Math.floor(s.length * .005)]); }
  const span = Math.max(...mx), unit = span > 60 ? .001 : 1;                         // numbers this large are microvolts
  return { leads: out.map(x => x && to100(x.map(v => v * unit), fs)), unit };
}
/** Fill the network input. A lead that is missing stays zero. */
export function tensor(leads, from = 0) { const x = new Float32Array(12000); leads.forEach((l, k) => { if (l) for (let i = 0; i < 1000 && i + from < l.length; i++) x[k * 1000 + i] = l[i + from]; }); return x; }
/** Input for the during-the-attack network: one lead, baseline removed, unit scale. */
export function stripTensor(l, from = 0) { const h = highpass(l.subarray(from, from + 1000)); let m = 0, s = 0; for (const v of h) m += v; m /= h.length; for (const v of h) s += (v - m) ** 2; s = Math.sqrt(s / h.length) + 1e-3; const x = new Float32Array(12000); for (let i = 0; i < h.length; i++) x[1000 + i] = h[i] / s * .25; return x; }
