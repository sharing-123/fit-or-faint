// Every scene is a pure function of time u in [0, 1), so it can be scrolled, replayed and recorded frame by frame.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';

const TAU = Math.PI * 2, FLOOR = -3;
const V = (x, y, z = 0) => new THREE.Vector3(x, y, z), clamp = x => Math.min(1, Math.max(0, x));
export const ease = (u, a, b) => { const x = clamp((u - a) / (b - a)); return x * x * x * (x * (6 * x - 15) + 10); };
const mix = THREE.MathUtils.lerp, hash = (i, k = 0) => { const x = Math.sin(i * 127.1 + k * 311.7) * 43758.5453; return x - Math.floor(x); };
const always = () => 1, after = a => u => ease(u, a, a + .08);
const PEARL = new THREE.Color(0xf1e8da), COPPER = new THREE.Color(0xd08a5e), GARNET = new THREE.Color(0xd0102e), ICE = new THREE.Color(0x7fd0e6), DIM = new THREE.Color(0x2a1a1e);
const phys = o => new THREE.MeshPhysicalMaterial(o);
const copper = o => phys({ color: 0xc98058, metalness: 1, roughness: .2, clearcoat: .8, clearcoatRoughness: .12, ...o });
const pearl = o => phys({ color: 0xf0e7dc, roughness: .26, clearcoat: 1, clearcoatRoughness: .06, iridescence: .75, iridescenceIOR: 1.5, iridescenceThicknessRange: [180, 420], ...o });
const garnet = o => phys({ color: 0xa3061f, roughness: .16, clearcoat: 1, emissive: 0x6a0216, emissiveIntensity: .55, ...o });
const lacquer = o => phys({ color: 0x1a0c11, metalness: .4, roughness: .18, clearcoat: 1, clearcoatRoughness: .05, envMapIntensity: .55, ...o });
const glass = o => phys({ color: 0xffffff, transmission: 1, roughness: .02, ior: 1.46, thickness: .4, dispersion: 4, attenuationColor: 0xffdccb, attenuationDistance: 8, ...o });
const mesh = (g, m, at, sh = true) => { const x = new THREE.Mesh(g, m); if (at) x.position.copy(at); x.castShadow = x.receiveShadow = sh; return x; };
const ring = (r, w, m = copper()) => mesh(new THREE.TorusGeometry(r, w, 18, 240), m);
const flat = (r, w, y, m) => { const x = ring(r, w, m); x.rotation.x = Math.PI / 2; x.position.y = y; return x; };
const rod = (r, h, m, at) => mesh(new THREE.CylinderGeometry(r, r, h, 40), m, at);
const ball = (r, m, at) => mesh(new THREE.SphereGeometry(r, 48, 32), m, at);
const lathe = (pts, m, at) => mesh(new THREE.LatheGeometry(pts.map(([a, b]) => new THREE.Vector2(a, b)), 128), m, at);
function many(count, geometry, material) {
  const it = new THREE.InstancedMesh(geometry, material, count), o = new THREE.Object3D(); it.frustumCulled = false; it.castShadow = true;
  for (let i = 0; i < count; i++) it.setColorAt(i, PEARL);
  it.put = (i, p, s, c, r) => { o.position.copy(p); typeof s === 'number' ? o.scale.setScalar(Math.max(s, 1e-4)) : o.scale.copy(s); r ? o.rotation.copy(r) : o.rotation.set(0, 0, 0); o.updateMatrix(); it.setMatrixAt(i, o.matrix); if (c) it.setColorAt(i, c); };
  it.done = () => { it.instanceMatrix.needsUpdate = true; it.instanceColor.needsUpdate = true; }; return it;
}
function plinth(g, r = 1.5, y = FLOOR, x = 0, z = 0) {
  g.add(lathe([[0, 0], [r, 0], [r, .07], [r * .965, .1], [r * .965, .2], [r * .9, .24], [r * .88, .3], [0, .3]], lacquer(), V(x, y, z)));
  for (const [q, h] of [[.965, .2], [.88, .3]]) { const c = flat(r * q, .02, y + h); c.position.x = x; c.position.z = z; g.add(c); }
}
/** A trace as a solid ribbon that can be drawn from left to right and recoloured point by point. */
function ribbon(n, width, material) {
  const pos = new Float32Array(n * 4 * 3), col = new Float32Array(n * 4 * 3).fill(1), idx = [];
  for (let i = 0; i < n - 1; i++) { const a = i * 4, b = a + 4; idx.push(a, b, a + 1, b, b + 1, a + 1, a + 2, a + 3, b + 2, b + 2, a + 3, b + 3, a, a + 2, b, b, a + 2, b + 2, a + 1, b + 1, a + 3, b + 1, b + 3, a + 3); }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setAttribute('color', new THREE.BufferAttribute(col, 3)); g.setIndex(idx);
  const m = mesh(g, material ?? phys({ color: 0xffffff, vertexColors: true, roughness: .25, metalness: .1, clearcoat: 1, side: THREE.DoubleSide })); m.frustumCulled = false; m.receiveShadow = false;
  m.shape = (f, upto = 1, depth = .16) => { const T = width / 2; for (let i = 0; i < n; i++) { const q = i / (n - 1), p = f(Math.min(q, upto)), a = f(Math.max(0, q - 1 / (n - 1))), b = f(Math.min(1, q + 1 / (n - 1))), dx = b.x - a.x, dy = b.y - a.y, l = Math.hypot(dx, dy) || 1, nx = -dy / l * T, ny = dx / l * T; for (let k = 0; k < 4; k++) { const j = (i * 4 + k) * 3, s = k & 1 ? 1 : -1; pos[j] = p.x + nx * s; pos[j + 1] = p.y + ny * s; pos[j + 2] = p.z + (k & 2 ? depth / 2 : -depth / 2); } } g.attributes.position.needsUpdate = true; g.computeVertexNormals(); };
  m.paint = f => { for (let i = 0; i < n; i++) { const c = f(i / (n - 1)); for (let k = 0; k < 4; k++) c.toArray(col, (i * 4 + k) * 3); } g.attributes.color.needsUpdate = true; };
  return m;
}
const at = (a, t) => { const x = clamp(t) * (a.length - 1), i = Math.min(a.length - 2, x | 0); return mix(a[i], a[i + 1], x - i); };
/** One schematic beat, for drawings that carry no patient data. t in beats. */
const beat = t => { const x = t - Math.floor(t), g = (m, s, a) => a * Math.exp(-(((x - m) / s) ** 2)); return g(.2, .03, .13) - g(.335, .009, .14) + g(.36, .012, 1) - g(.385, .011, .24) + g(.6, .05, .26); };

const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder), store = {};
let once; export const preload = () => once ??= load();
async function load() {
  const get = f => loader.loadAsync(`models/${f}.glb`).then(r => { const s = r.scene; s.updateMatrixWorld(true); const b = new THREE.Box3().setFromObject(s), c = b.getCenter(V(0, 0)), d = b.getSize(V(0, 0)); store[f] = { s, c, k: 1 / Math.max(d.x, d.y, d.z) }; });
  await Promise.all(['heart', 'brain'].map(get));
}
/** The brain as one plain geometry, centred, with its longest side equal to size. */
export const brainShape = size => organShape('brain', size);
export function organShape(name, size) {
  const { s, c, k } = store[name], P = [], N = [], I = [], v = new THREE.Vector3(); let base = 0; s.traverse(o => { if (!o.isMesh) return; const p = o.geometry.attributes.position, n = o.geometry.attributes.normal, m = new THREE.Matrix3().getNormalMatrix(o.matrixWorld); for (let i = 0; i < p.count; i++) { v.fromBufferAttribute(p, i).applyMatrix4(o.matrixWorld).sub(c).multiplyScalar(k * size); P.push(v.x, v.y, v.z); v.fromBufferAttribute(n, i).applyMatrix3(m).normalize(); N.push(v.x, v.y, v.z); } const x = o.geometry.index; for (let i = 0; i < (x ? x.count : p.count); i++) I.push((x ? x.getX(i) : i) + base); base += p.count; });
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); g.setAttribute('normal', new THREE.Float32BufferAttribute(N, 3)); g.setIndex(I); return g;
}
function organ(name, size, material) {
  const { s, c, k } = store[name], g = new THREE.Group(), inner = s.clone(true); inner.traverse(o => { if (o.isMesh) { o.material = typeof material === 'function' ? material(o.name || o.parent?.name || '') : material; o.castShadow = o.receiveShadow = true; } });
  inner.position.copy(c).multiplyScalar(-k * size); inner.scale.multiplyScalar(k * size); if (name === 'heart') { const tilt = new THREE.Group(); tilt.add(inner); tilt.rotation.z = -.5; g.add(tilt); } else g.add(inner); g.inner = inner; return g;
}
const brainOf = (size, o) => organ('brain', size, pearl({ color: 0xf0e4d6, emissive: 0x3f8fa6, emissiveIntensity: .06, ...o }));
const heartOf = (size, o) => organ('heart', size, garnet(o));
const thump = b => { const x = b - Math.floor(b); return Math.exp(-(((x - .1) / .06) ** 2)) + .55 * Math.exp(-(((x - .32) / .07) ** 2)); };

// 1. The balance
export function balance() {
  const g = new THREE.Group(), arm = new THREE.Group(), R = 3.05; plinth(g, 1.35);
  g.add(lathe([[.0, 0], [.34, 0], [.3, .1], [.13, .32], [.1, .8], [.15, 1.0], [.09, 1.15], [.075, 4.6], [.13, 4.72], [.1, 4.9], [.19, 5.02], [.0, 5.1]], copper(), V(0, FLOOR + .3)));
  arm.position.y = 2.05; g.add(arm);
  const curve = new THREE.CatmullRomCurve3([V(-R, .0), V(-R * .7, .2), V(-R * .3, .13), V(0, .3), V(R * .3, .13), V(R * .7, .2), V(R, .0)]);
  arm.add(mesh(new THREE.TubeGeometry(curve, 160, .062, 20), copper()), ball(.2, garnet(), V(0, .3)), ring(.29, .03).translateY(.3), ball(.1, copper(), V(-R, 0)), ball(.1, copper(), V(R, 0)));
  const needle = mesh(new THREE.ConeGeometry(.035, 1.5, 24), copper(), V(0, -.75)); needle.rotation.z = Math.PI; arm.add(needle);
  const dial = new THREE.Group(); for (let i = -10; i <= 10; i++) { const a = i * .052, t = rod(.009, i % 5 ? .1 : .2, copper(), V(Math.sin(a) * 1.72, -Math.cos(a) * 1.72)); t.rotation.z = a; dial.add(t); } dial.position.set(0, 2.05, .12); g.add(dial);
  const pans = [-1, 1].map(s => {
    const p = new THREE.Group(); p.add(lathe([[0, -.16], [.6, -.13], [1.06, .02], [1.13, .1], [1.08, .1], [.58, -.08], [0, -.11]], copper({ roughness: .14 }), V(0, -2.55)));
    for (let i = 0; i < 3; i++) { const a = i / 3 * TAU + .5, b = V(Math.cos(a) * 1.08, -2.46, Math.sin(a) * 1.08), l = b.length(), c = rod(.011, l, copper(), b.clone().multiplyScalar(.5)); c.quaternion.setFromUnitVectors(V(0, 1), b.clone().normalize()); p.add(c); }
    g.add(p); return p;
  });
  const brain = brainOf(1.75), heart = heartOf(1.75); brain.position.y = -1.62; heart.position.y = -1.55; pans[0].add(brain); pans[1].add(heart);
  const s = { group: g, z: 14.6, mid: -.35, tilt: null, tags: [{ text: 'brain', at: V(-R, -2.35), show: always, cls: 'ice' }, { text: 'heart', at: V(R, -2.35), show: always, cls: 'garnet' }] };
  let shown = 0;
  s.update = (u, live) => {
    const idle = Math.sin(u * TAU) * .1; shown = live ? shown + ((s.tilt ?? idle) - shown) * .06 : idle; const a = -shown; arm.rotation.z = a;
    pans.forEach((p, i) => { const d = i ? 1 : -1; p.position.set(Math.cos(a) * R * d, 2.05 + Math.sin(a) * R * d, 0); s.tags[i].at.set(p.position.x, p.position.y - 3.05, .9); });
    brain.rotation.y = .7 + Math.sin(u * TAU) * .25; heart.rotation.y = -.3 + Math.cos(u * TAU) * .25; heart.scale.setScalar(1 + .035 * thump(u * 8)); heart.inner.traverse(o => { if (o.isMesh) o.material.emissiveIntensity = .4 + .7 * thump(u * 8); });
  };
  return s;
}

// 2. Twelve seconds without blood
export function silence() {
  const g = new THREE.Group(), heart = heartOf(1.7), brain = brainOf(2.15, { emissiveIntensity: .9 }); heart.position.set(-.1, -1.75, 0); brain.position.set(0, 1.55, 0); brain.rotation.y = .9; g.add(heart, brain); plinth(g, 1.25);
  const N = 520, cells = many(N, new THREE.SphereGeometry(1, 14, 10), phys({ color: 0xffffff, roughness: .22, clearcoat: 1 }));
  const paths = [0, 1].map(k => new THREE.CatmullRomCurve3([V(0, -1.25, .1), V(k ? .34 : -.34, -.6, .25), V(k ? .42 : -.42, .15, .2), V(k ? .22 : -.22, .85, .1), V(k ? .5 : -.5, 1.5, .2)])); g.add(cells);
  paths.forEach(p => g.add(mesh(new THREE.TubeGeometry(p, 90, .15, 24), glass({ color: 0xffe9e2, thickness: .1 }), undefined, false)));
  const R = 2.95, clock = new THREE.Group(), beads = many(42, new THREE.SphereGeometry(.105, 24, 18), phys({ color: 0xffffff, roughness: .2, clearcoat: 1, iridescence: .4 }));
  clock.add(ring(R, .02), ring(R + .34, .014), beads); clock.position.y = .1; clock.position.z = -.7; g.add(clock);
  const hand = ball(.13, copper(), V(0, R + .34)); clock.add(hand);
  const s = { group: g, z: 13.4, mid: .05, tags: [{ text: 'the heart stops', at: V(-1.75, -1.75, .4), show: u => ease(u, .3, .36) * (1 - ease(u, .86, .92)), cls: 'garnet' }, { text: '38 of 42 jerked', at: V(0, 3.45), show: u => ease(u, .66, .74) * (1 - ease(u, .93, .98)) }] };
  s.update = u => {
    const stop = ease(u, .27, .33) * (1 - ease(u, .88, .95)), t = u < .3 ? u : u > .92 ? u : .3, dark = ease(u, .36, .56) * (1 - ease(u, .92, .99));
    heart.scale.setScalar(1 + .05 * (1 - stop) * thump(u * 9)); heart.rotation.y = -.4 + u * .5;
    heart.inner.traverse(o => { if (o.isMesh) o.material.emissiveIntensity = mix(.4 + .7 * thump(u * 9), .05, stop); });
    brain.inner.traverse(o => { if (o.isMesh) { o.material.emissiveIntensity = mix(.75 + .25 * Math.sin(u * 40), 0, dark); o.material.color.copy(PEARL).lerp(DIM, dark * .85); } });
    brain.position.x = dark * .035 * Math.sin(u * 260) * ease(u, .6, .66);
    for (let i = 0; i < N; i++) { const p = paths[i % 2].getPointAt((hash(i) + t * 3) % 1), a = hash(i, 1) * TAU, r = .1 * Math.sqrt(hash(i, 2)); p.x += Math.cos(a) * r; p.z += Math.sin(a) * r; cells.put(i, p, V(.036, .036, .016), GARNET, undefined); } cells.done();
    for (let i = 0; i < 42; i++) { const a = Math.PI / 2 - i / 42 * TAU, on = ease(u, .56 + i * .0035, .6 + i * .0035) * (1 - ease(u, .93, .98)), j = i < 38 ? on * .055 * Math.sin(u * 300 + i * 9) : 0; beads.put(i, V(Math.cos(a) * (R + j), Math.sin(a) * (R + j)), .7 + .4 * on, PEARL.clone().multiplyScalar(.5).lerp(i < 38 ? COPPER : ICE, on)); } beads.done();
    const a = Math.PI / 2 - clamp((u - .3) / .58) * TAU; hand.position.set(Math.cos(a) * (R + .34), Math.sin(a) * (R + .34), 0);
  };
  return s;
}

// 3. Twelve views of one heart. The traces come from one real, openly licensed recording.
export function twelve({ evidence: E }) {
  const g = new THREE.Group(), heart = heartOf(1.9); heart.position.y = .3; g.add(heart); plinth(g, 1.3); const S = E.twelve, L = [];
  for (let i = 0; i < 12; i++) {
    const a = Math.PI / 2 - (i + .5) / 12 * TAU, c = V(Math.cos(a) * 3.0, .3 + Math.sin(a) * 2.4, 0), f = new THREE.Group(); f.position.copy(c);
    const disc = mesh(new THREE.CylinderGeometry(.56, .56, .05, 64), glass({ thickness: .15 }), undefined, false); disc.rotation.x = Math.PI / 2; f.add(disc, ring(.57, .022));
    const r = ribbon(260, .03); r.position.z = .06; f.add(r); const w = rod(.006, 1, copper({ emissive: 0xc98058, emissiveIntensity: .3 })); g.add(f, w); L.push({ f, r, c, w });
  }
  const s = { group: g, z: 13.6, mid: .3, tags: S.names.map((n, i) => ({ text: n, at: L[i].c.clone().add(L[i].c.y > .3 ? V(0, .78) : V(0, -.72, .3)), show: always, cls: 'small' })) };
  s.update = u => {
    heart.rotation.y = -.4 + Math.sin(u * TAU) * .4; heart.scale.setScalar(1 + .04 * thump(u * 7));
    L.forEach(({ f, r, c, w }, i) => { const x = S.mv[i], z = .35 * Math.sin(u * TAU + i); f.position.z = z; const o = u * .6; r.shape(t => V((t - .5) * .92, clamp(.5 + at(x, (t * .22 + o) % 1) * .34) * .7 - .35, 0), 1, .02); r.paint(t => i === 1 ? GARNET : PEARL);
      const p = V(c.x, c.y, z), q = V(0, .3), d = p.clone().sub(q), l = d.length(); w.position.copy(q).addScaledVector(d, .55); w.scale.y = l * .45; w.quaternion.setFromUnitVectors(V(0, 1), d.normalize()); });
  };
  return s;
}

// 4. What it learned from, and what was locked away. One bead is fifty recordings.
export function library({ evidence: E }) {
  const g = new THREE.Group(); plinth(g, 2.9); const sets = E.sets, tot = sets.reduce((a, b) => a + Math.round(b.n / 50), 0), beads = many(tot, new THREE.SphereGeometry(.05, 14, 10), phys({ color: 0xffffff, roughness: .2, clearcoat: 1, iridescence: .5 })), P = []; g.add(beads);
  const K = sets.length, cols = sets.map((q, k) => { const x = mix(-2.65, 2.65, k / (K - 1)); const h = 4.3, r = .5, jar = lathe([[.0, 0], [r, 0], [r + .03, .1], [r + .03, h - .2], [r - .04, h], [r - .07, h], [r, h - .22], [r, .12], [0, .1]], glass({ thickness: .12, attenuationColor: q.open ? 0xffe6c9 : 0xff9aa8 }), V(x, FLOOR + .3), false); g.add(jar); const c = flat(r + .03, .024, FLOOR + .34); c.position.x = x; g.add(c); const lid = lathe([[0, .22], [.09, .2], [.12, .12], [r * .7, .06], [r + .02, .04], [r + .02, -.03], [0, -.03]], q.open ? copper() : garnet(), V(x, FLOOR + .3 + h)); g.add(lid); const nb = Math.round(q.n / 50), per = 34; for (let i = 0; i < nb; i++) { const l = Math.floor(i / per), a = i * 2.39996, rr = .41 * Math.sqrt((i % per + .5) / per); P.push({ k, p: V(x + Math.cos(a) * rr, FLOOR + .48 + l * .088, Math.sin(a) * rr), c: q.open ? PEARL : GARNET }); } return { x, lid, open: q.open, h }; });
  const s = { group: g, z: 13.8, mid: -.3, tags: sets.flatMap((q, k) => [{ text: q.name, at: V(cols[k].x, 2.35, .3), show: always, cls: q.open ? 'small' : 'small garnet' }, { text: q.n.toLocaleString('en'), at: V(cols[k].x, 2.02, .3), show: always, cls: 'small dim' }]) };
  s.update = u => {
    P.forEach((b, i) => { const t = ease(u, .02 + b.k * .09 + hash(i) * .1, .16 + b.k * .09 + hash(i) * .1) * (1 - ease(u, .95, 1)), p = b.p.clone(); p.y = mix(5.2 + hash(i, 1) * 2, p.y, t); beads.put(i, p, t > .01 ? 1 : 0, b.c); }); beads.done();
    cols.forEach(c => { const o = c.open ? 1 : 0, q = ease(u, .55, .63) * (1 - ease(u, .95, 1)); c.lid.position.y = FLOOR + .3 + c.h + (1 - q) * .75; c.lid.position.z = 0; });
  };
  return s;
}

// 5. The verdict in countries it had never seen
export function verdict({ evidence: E }) {
  const g = new THREE.Group(); plinth(g, 2.75); const D = E.external, H = 4.2, y = a => FLOOR + .42 + (a - .5) / .5 * H, bars = [];
  D.forEach((d, i) => { const x = (i - (D.length - 1) / 2) * 1.9, r = .52; g.add(lathe([[r + .05, 0], [r + .07, .04], [r + .07, H], [r + .03, H + .05], [r, H], [r, .04]], glass({ thickness: .1 }), V(x, FLOOR + .42), false)); const c = mesh(new THREE.CylinderGeometry(r - .06, r - .06, 1, 72), garnet({ emissiveIntensity: .9 }), V(x, 0)), cap = flat(r - .05, .03, 0, copper({ emissive: 0xd08a5e, emissiveIntensity: .35 })); cap.position.x = x; const f = flat(r + .06, .028, FLOOR + .42); f.position.x = x; g.add(c, cap, f); bars.push({ c, cap, d, x }); });
  for (let k = 0; k <= 5; k++) { const t = rod(.008, D.length * 1.9 + .3, copper({ emissive: 0xc98058, emissiveIntensity: .2 }), V(0, y(.5 + k * .1), -.95)); t.rotation.z = Math.PI / 2; g.add(t); }
  const s = { group: g, z: 13.6, mid: -.35, tags: [...D.flatMap((d, i) => [{ text: d.auc.toFixed(3), at: V(bars[i].x, y(d.auc) + .5, .4), show: after(.42 + i * .1), cls: 'big' }, { text: d.name.split(',')[0].replace('Minas Gerais', 'Brazil'), at: V(bars[i].x, FLOOR - .75, 1.4), show: always, cls: 'small' }]), ...[.5, .7, .9].map(v => ({ text: v.toFixed(1), at: V(-D.length * .95 - .35, y(v), -.95), show: always, cls: 'small dim' }))] };
  s.update = u => bars.forEach(({ c, cap, d }, i) => { const t = ease(u, .06 + i * .1, .42 + i * .1) * (1 - ease(u, .96, 1)), v = Math.max(.02, (y(mix(.5, d.auc, t)) - y(.5))); c.scale.y = v; c.position.y = y(.5) + v / 2; cap.position.y = y(.5) + v; });
  return s;
}

// 6. Each hidden cause by itself. Petal length is the AUROC, one colour per country.
export function causes({ evidence: E }) {
  const g = new THREE.Group(), C = E.causes, n = C.length; g.rotation.x = -.12; const R = a => .8 + (a - .5) / .5 * 2.0, col = { code15b: [0x7fd0e6], cpsc: [0xe2a27a] }, bars = [];
  g.add(ball(.42, garnet()), ring(R(1), .022), ring(R(.9), .012), ring(R(.7), .007)); for (let i = 0; i < 180; i++) { const a = i / 180 * TAU, t = rod(.006, i % 5 ? .07 : .15, copper(), V(Math.cos(a) * 3.0, Math.sin(a) * 3.0)); t.rotation.z = a + Math.PI / 2; g.add(t); }
  const s = { group: g, z: 13.4, mid: 0, tags: [] };
  C.forEach((c, i) => { const ks = Object.keys(c.auc); ks.forEach((k, j) => { const a = Math.PI / 2 - (i + .5 + (j - (ks.length - 1) / 2) * .21) / n * TAU, m = mesh(new THREE.CapsuleGeometry(.085, 1, 10, 24), k === 'sph' ? pearl() : k === 'georgia' ? garnet({ emissiveIntensity: .9 }) : k === 'cpsc' ? copper({ emissive: 0xc98058, emissiveIntensity: .3 }) : phys({ color: col[k][0], roughness: .15, clearcoat: 1, emissive: 0x1f6f88, emissiveIntensity: .4 })); m.rotation.z = a - Math.PI / 2; g.add(m); bars.push({ m, a, v: c.auc[k], o: i / n }); }); const a = Math.PI / 2 - (i + .5) / n * TAU; s.tags.push({ text: c.name, at: V(Math.cos(a) * 3.75, Math.sin(a) * 3.42), show: always, cls: 'small' }); });
  s.update = u => { bars.forEach(b => { const t = ease(u, .04 + b.o * .4, .3 + b.o * .4) * (1 - ease(u, .96, 1)), l = Math.max(.02, R(b.v) - .6) * t + .001; b.m.scale.y = l / 1.17; b.m.position.set(Math.cos(b.a) * (.6 + l / 2), Math.sin(b.a) * (.6 + l / 2), 0); }); g.rotation.y = Math.sin(u * TAU) * .16; };
  return s;
}

// 7. Twelve leads fold into one
export function single({ evidence: E }) {
  const g = new THREE.Group(), S = E.twelve, n = 12, rib = [...Array(n)].map((_, i) => { const r = ribbon(900, .036); g.add(r); return r; }); plinth(g, 2.8);
  const phone = new THREE.Group(), sh = new THREE.Shape(), a = 1.0, b = 1.9, q = .24; sh.moveTo(-a + q, -b); sh.lineTo(a - q, -b); sh.quadraticCurveTo(a, -b, a, -b + q); sh.lineTo(a, b - q); sh.quadraticCurveTo(a, b, a - q, b); sh.lineTo(-a + q, b); sh.quadraticCurveTo(-a, b, -a, b - q); sh.lineTo(-a, -b + q); sh.quadraticCurveTo(-a, -b, -a + q, -b);
  phone.add(mesh(new THREE.ExtrudeGeometry(sh, { depth: .12, bevelEnabled: true, bevelSize: .035, bevelThickness: .035, bevelSegments: 6 }), copper()), mesh(new THREE.ShapeGeometry(sh), new THREE.MeshPhysicalMaterial({ color: 0x0c0508, roughness: .06, clearcoat: 1 }), V(0, 0, .17))); phone.position.set(0, -.3, -.3); g.add(phone);
  const s = { group: g, z: 13.4, mid: -.2, tags: [{ text: '12 leads', at: V(-2.7, 2.65), show: u => 1 - ease(u, .3, .4) }, { text: 'one lead', at: V(0, 2.05), show: u => ease(u, .55, .65) * (1 - ease(u, .93, .98)), cls: 'garnet' }] };
  s.update = u => { const f = ease(u, .3, .56) * (1 - ease(u, .94, 1)); rib.forEach((r, i) => { const keep = i === 1, y0 = 2.25 - i * .38, x = S.mv[i], o = u * .5, w = mix(5.6, keep ? 1.8 : .02, f); r.visible = keep || f < .985; r.shape(t => V((t - .5) * w, mix(y0, -.15, f) + at(x, (t * mix(.5, .3, f) + o) % 1) * mix(.3, keep ? .6 : .02, f), mix(Math.sin(t * 3 + i * .4) * .25, .02, f)), 1, .03); r.paint(() => keep ? GARNET : PEARL); }); phone.position.y = mix(-5.6, -.3, f); phone.rotation.y = (1 - f) * .8 + Math.sin(u * TAU) * .05; };
  return s;
}

// 8. Real seizures. One bead is one seizure, its distance from the centre is how fast the heart ran.
export function seizures({ evidence: E }) {
  const g = new THREE.Group(), Z = E.seizures, n = Z.length, beads = many(n, new THREE.SphereGeometry(.062, 18, 14), phys({ color: 0xffffff, roughness: .18, clearcoat: 1, iridescence: .4 })), brain = brainOf(1.9, { emissiveIntensity: .5 }); g.add(brain, beads);
  const R = h => 1.35 + clamp((h - 40) / 140) * 2.0; [60, 100, 140, 180].forEach(h => { const r = ring(R(h), h === 100 ? .016 : .008); g.add(r); }); plinth(g, 1.2, -4);
  const s = { group: g, z: 14.2, mid: -.1, pick: beads, tags: [60, 100, 140, 180].map(h => ({ text: h + '/min', at: V(0, R(h), .2), show: always, cls: 'small pill' })) };
  s.update = u => { const t = ease(u, .3, .55) * (1 - ease(u, .92, 1)), spin = u * .35; brain.rotation.y = .7 + u * TAU * .25; brain.inner.traverse(o => { if (o.isMesh) o.material.emissiveIntensity = .25 + .8 * t * Math.abs(Math.sin(u * 60)); });
    for (let i = 0; i < n; i++) { const z = Z[i], a = i / n * TAU + spin, r = R(mix(z[0], z[1], t)); beads.put(i, V(Math.cos(a) * r, Math.sin(a) * r, Math.sin(a * 3 + u * TAU) * .12), i === s.chosen ? 2 : z[2] ? 1.5 : 1, z[2] ? GARNET : PEARL.clone().lerp(COPPER, clamp((mix(z[0], z[1], t) - 70) / 70))); } beads.done(); };
  return s;
}
