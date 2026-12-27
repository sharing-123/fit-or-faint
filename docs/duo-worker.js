// Runs the EEG ensemble (networks and trees) and the frozen ECG networks off the main thread.
import { unpack, run, speed } from './app/net.js';
import { kernel } from './app/kernel.js';
import { stripTensor } from './app/signal.js';
import { unpackTrees, features, predict, shap, NAMES } from './app/trees.js';
const W = 1000, STEP = 200, F = 17, NB = 35; let A, B, T = [], w = 0, job = 0;
speed(kernel());
const cl = v => Math.max(-20, Math.min(20, v)), input = (e, i) => { const x = new Float32Array(2 * W); for (let c = 0; c < 2; c++) if (e[c]) for (let t = 0; t < W; t++) x[c * W + t] = cl(e[c][i * STEP + t]) / 4; return x; };
/** Why the trees scored one window as they did: exact Shapley values, added up over channels and time scales. */
function why(R, i) { const x = R.X.subarray(i * R.w, (i + 1) * R.w), g = new Float64Array(F + 1); for (const t of T) shap(t, x).phi.forEach((v, j) => { const b = j % NB; g[b === 34 ? F : b % F] += v / T.length; }); return [...g].map((v, j) => ({ name: j === F ? 'agreement between the two channels' : NAMES[j], v })).sort((a, b) => Math.abs(b.v) - Math.abs(a.v)); }
let R = null;
onmessage = async ({ data: m }) => {
  if (m.a !== undefined) { A = m.a && unpack(m.a); B = unpack(m.b); T = (m.t || []).map(unpackTrees); w = m.w; return; }
  if (m.why !== undefined) { if (R && T.length) postMessage({ job: m.job, why: why(R, m.why) }); return; }
  const me = job = m.job, e = m.e.map(v => v && Float32Array.from(v, cl)), pad = m.pad || 0, ext = m.ext || 0, V = Math.floor((m.n - W) / STEP) + 1, N = V + 2 * ext; R = T.length ? features(e, m.ref) : null;
  for (let i = m.part || 0, c = 0; i < N; i += m.parts || 1) {
    const j = i - ext, k = j + pad / STEP; let z = 0; if (A && w < 1) z += (1 - w) * run(A, input(e, k)).z[0]; if (R) { const x = R.X.subarray(k * R.w, (k + 1) * R.w); let s = 0; for (const t of T) s += predict(t, x); z += w * s / T.length; }
    const v = m.h && j >= 0 && j < V && j % 5 === 0 ? run(B, stripTensor(m.h, j * STEP)).z[0] > B.th : null; postMessage({ job: me, i, N, z, v, s: j / 5 }); if (++c % 4 === 0) { await new Promise(r => setTimeout(r)); if (job !== me) return; }
  }
};
