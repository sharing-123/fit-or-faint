// Sealed links. The trace is packed and encrypted here; the key stays after '#' in the link and never reaches the server.
export const HOST = 'https://fit-or-faint.vercel.app';
const b64 = b => btoa(String.fromCharCode(...b)).replace(/\+/g, '-').replace(/\//g, '_').replace(/=/g, ''), un64 = s => Uint8Array.from(atob(s.replace(/-/g, '+').replace(/_/g, '/')), c => c.charCodeAt(0));
/** 1 byte mode, 2 bytes lead mask, 2 bytes length, then 5 microvolt steps as deltas, split into high and low bytes. */
export function pack(L, mode) {
  const k = L.map((l, i) => l && i).filter(i => i !== null && i !== false && L[i]), n = Math.min(1000, Math.max(...k.map(i => L[i].length))), v = new Int16Array(k.length * n);
  k.forEach((i, j) => { let p = 0; for (let t = 0; t < n; t++) { const q = Math.max(-16000, Math.min(16000, Math.round((L[i][t] || 0) * 200))); v[j * n + t] = q - p; p = q; } });
  const o = new Uint8Array(5 + v.length * 2), m = k.reduce((a, i) => a | 1 << i, 0); o.set([mode === 'during' ? 1 : 0, m >> 8, m & 255, n >> 8, n & 255]); v.forEach((x, i) => { const u = (x << 1) ^ (x >> 31); o[5 + i] = u & 255; o[5 + v.length + i] = u >> 8 & 255; }); return o;
}
export function unpackTrace(o) {
  const m = o[1] << 8 | o[2], n = o[3] << 8 | o[4], L = Array(12).fill(null), N = (o.length - 5) / 2; let j = 0;
  for (let i = 0; i < 12; i++) if (m >> i & 1) { const a = L[i] = new Float32Array(n); let p = 0; for (let t = 0; t < n; t++) { const u = o[5 + j * n + t] | o[5 + N + j * n + t] << 8; p += (u >>> 1) ^ -(u & 1); a[t] = p / 200; } j++; }
  return { L, mode: o[0] ? 'during' : 'after' };
}
const pipe = async (b, S) => new Uint8Array(await new Response(new Blob([b]).stream().pipeThrough(S)).arrayBuffer());
export async function seal(L, mode, host = HOST) {
  const z = await pipe(pack(L, mode), new CompressionStream('deflate-raw')), raw = crypto.getRandomValues(new Uint8Array(16)), iv = crypto.getRandomValues(new Uint8Array(12));
  const key = await crypto.subtle.importKey('raw', raw, 'AES-GCM', false, ['encrypt']), c = new Uint8Array(await crypto.subtle.encrypt({ name: 'AES-GCM', iv }, key, z)), body = new Uint8Array(15 + c.length); body.set([70, 70, 49]); body.set(iv, 3); body.set(c, 15);
  const r = await fetch(host + '/api/share', { method: 'POST', body, headers: { 'Content-Type': 'application/octet-stream' } }); if (!r.ok) throw Error((await r.json()).error); const { id } = await r.json(); return `${host}/#s=${id}.${b64(raw)}`;
}
export async function open(tag, host = HOST) {
  const [id, k] = tag.split('.'), r = await fetch(`${host}/api/share?id=${encodeURIComponent(id)}`); if (!r.ok) throw Error('gone'); const b = new Uint8Array(await r.arrayBuffer());
  const key = await crypto.subtle.importKey('raw', un64(k), 'AES-GCM', false, ['decrypt']); return unpackTrace(await pipe(new Uint8Array(await crypto.subtle.decrypt({ name: 'AES-GCM', iv: b.subarray(3, 15) }, key, b.subarray(15))), new DecompressionStream('deflate-raw')));
}
