// Runs both networks off the main thread, one window at a time.
import { unpack, run } from './app/net.js';
import { stripTensor } from './app/signal.js';
const W = 1000, STEP = 200; let A, B, job = 0;
const input = (e, i) => { const x = new Float32Array(2 * W); for (let c = 0; c < 2; c++) if (e[c]) for (let t = 0; t < W; t++) x[c * W + t] = Math.max(-20, Math.min(20, e[c][i * STEP + t])) / 4; return x; };
onmessage = async ({ data: m }) => {
  if (m.a) { A = unpack(m.a); B = unpack(m.b); return; }
  const me = job = m.job, N = Math.floor((m.n - W) / STEP) + 1;
  for (let i = 0; i < N; i++) { const z = run(A, input(m.e, i)).z[0], v = m.h && i % 5 === 0 ? run(B, stripTensor(m.h, i * STEP)).z[0] > B.th : null; postMessage({ job: me, i, N, z, v }); if (i % 4 === 3) { await new Promise(r => setTimeout(r)); if (job !== me) return; } }
};
