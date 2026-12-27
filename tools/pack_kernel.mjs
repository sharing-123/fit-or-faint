// node tools/pack_kernel.mjs   needs the wabt package. Writes docs/app/kernel.js from tools/kernel.wat.
import fs from 'fs'; import { createRequire } from 'module';
const w = await createRequire(process.env.WABT || import.meta.url)('wabt')(), m = w.parseWat('kernel.wat', fs.readFileSync('tools/kernel.wat', 'utf8'), { simd: true }); m.validate(); const b = Buffer.from(m.toBinary({}).buffer);
fs.writeFileSync('docs/app/kernel.js', `// Built from tools/kernel.wat. The two heaviest sums of net.js in WebAssembly, four numbers at a time. Returns null where that is not supported.
const B = '${b.toString('base64')}';
export function kernel() {
  let E; try { E = new WebAssembly.Instance(new WebAssembly.Module(Uint8Array.from(atob(B), c => c.charCodeAt(0)))).exports; } catch { return null; }
  const at = new Map(), F = () => new Float32Array(E.m.buffer); let top = 0, mem = F();
  const room = n => { while ((top + n) * 4 + 64 > E.m.buffer.byteLength) { E.m.grow(64); mem = F(); } }, keep = (a, pad = a.length) => { let o = at.get(a); if (o === undefined) { room(pad); o = top; mem.fill(0, o, o + pad); mem.set(a, o); top += pad; at.set(a, o); } return o; };     // weights stay in place, the work area lies behind them
  /** c: one convolution of net.js. Returns [y, M]. */
  return (x, L, c) => {
    const { w, b, i: I, o: O, k: K, s: S, g: G } = c;
    if (K === 1 && S === 1 && G === 1 && O % 4 === 0) {
      const P = (L + 7) & ~7, W = keep(w), V = keep(b), n = (I + O) * P; room(n); const X = top, Y = X + I * P; for (let i = 0; i < I; i++) mem.set(x.subarray(i * L, i * L + L), X + i * P); E.point(X * 4, W * 4, V * 4, Y * 4, I, O, P);
      const y = new Float32Array(O * L); for (let o = 0; o < O; o++) y.set(mem.subarray(Y + o * P, Y + o * P + L), o * L); return [y, L];
    }
    const p = K >> 1, M = Math.floor((L + 2 * p - K) / S) + 1, gi = I / G, go = O / G, Q = (K + 3) & ~3, R = L + 2 * p + 4;
    let W = at.get(w); if (W === undefined) { const z = new Float32Array(O * gi * Q); for (let j = 0; j < O * gi; j++) z.set(w.subarray(j * K, j * K + K), j * Q); W = keep(z); at.set(w, W); }
    room(I * R + O * M); const X = top, Y = X + I * R; mem.fill(0, X, Y); for (let i = 0; i < I; i++) mem.set(x.subarray(i * L, i * L + L), X + i * R + p);
    for (let o = 0; o < O; o++) { const g = (o / go) | 0; mem.fill(b[o], Y + o * M, Y + o * M + M); for (let i = 0; i < gi; i++) E.slide((X + (g * gi + i) * R) * 4, (W + (o * gi + i) * Q) * 4, (Y + o * M) * 4, K, M, S); }
    return [mem.slice(Y, Y + O * M), M];
  };
}
`); console.log(b.length, 'bytes');
