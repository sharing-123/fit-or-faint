import * as THREE from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { Reflector } from 'three/addons/objects/Reflector.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import * as build from './scenes.js';
import { chapters, after, act2 } from './text.js';

const $ = s => document.querySelector(s), { ease } = build, params = new URLSearchParams(location.search), capture = params.has('capture');
const E = await fetch(params.get('e') || 'evidence.json').then(r => r.json()), CH = chapters(E);
$('#story').innerHTML = CH.map(c => `<article class="ch" id="${c.id}"><div>${c.html}</div></article>`).join(''); $('#after').innerHTML = after(E); $('#act2').innerHTML = act2();
$('#ask').onclick = async e => {
  const b = e.currentTarget, o = $('#told code'); b.disabled = true; o.textContent = 'Asking.';
  try { const S = (await fetch('app/samples.json').then(r => r.json())).after[0], v = new Int16Array(Uint8Array.from(atob(S.d), c => c.charCodeAt(0)).buffer), t0 = performance.now(), r = await fetch('https://fit-or-faint.vercel.app/api/read', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ fs: 100, leads: { I: Array.from(v.subarray(0, 1000), x => x / 1000), II: Array.from(v.subarray(1000, 2000), x => x / 1000) } }) }).then(r => r.json()); o.textContent = `Sent leads I and II of "${S.en}". Answer after ${Math.round(performance.now() - t0)} ms:\n` + JSON.stringify(r, null, 1); }
  catch { o.textContent = 'No connection. The reader above does not need one.'; } b.disabled = false;
};
{ const on = new Set(), o = new IntersectionObserver(L => { L.forEach(e => on[e.isIntersecting ? 'add' : 'delete'](e.target)); document.body.classList.toggle('below', on.size > 0); }, { rootMargin: '0px 0px -90% 0px' }); [$('#after'), $('#act2 .wrap')].forEach(e => o.observe(e)); }
import('./thread.js');
const film = d => matchMedia('(prefers-reduced-motion: reduce)').matches ? null : import('./scan.js').then(m => m.play(d)).catch(e => { console.warn('scan', e.message); document.documentElement.style.overflow = ''; });
const own = s => s?.res && s.cur && s.cur.i === undefined ? s : null, to = s => () => $(s).scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });   // samples never count as the patient's result
import('./clinic.js').then(m => { window.desk = m.mount($('#clinic-app'), { ecg: () => { const s = own(window.reader?.state()); return s ? (s.mode === 'after' ? s.res.flag : s.res.va) ? 'alarm' : 'quiet' : null; }, eeg: () => { const s = window.duo?.state(); return s?.done && !s.sub ? s.alarm ? 'alarm' : 'quiet' : null; }, goEcg: to('#read'), goClock: to('#attack'), ...($('#twin') ? { goEeg: to('#twin') } : {}) }); }).catch(e => console.warn('clinic', e.message));
import('./reader.js').then(m => m.mount($('#read'), E, z => { if (window.world) window.world.tilt(z); window.desk?.refresh(); }, undefined, film)).then(r => { window.reader = r; }).catch(e => console.warn('reader', e.message));

if ($('#twin')) new IntersectionObserver(([e], o) => { if (!e.isIntersecting) return; o.disconnect(); import('./duo.js').then(m => m.mount($('#twin'), { trusted: E.eeg.trusted, onScan: film })).then(d => { window.duo = d; }).catch(e => { console.warn('duo', e.message); $('#twin').textContent = 'The EEG reader could not be loaded. Check the connection and reload the page.'; }); }, { rootMargin: '1800px' }).observe($('#twin'));     // 11 MB, fetched only when the reader is near
if (!capture) import('./motion.js').then(m => m.mount($('#after')).then(d => { window.motion = d; return m.mount($('#act2')); })).catch(e => console.warn('motion', e.message));
const toRead = () => { to('#read')(); $('#read [data-m=during]')?.click(); }; import('./emergency.js').then(m => { window.attack = m.mount($('#attack'), { goEcg: toRead, goClinic: to('#clinic') }); }).catch(e => console.warn('attack', e.message));
import('./reach.js').then(m => m.mount($('#reach'))).then(d => { window.reach = d; }).catch(e => console.warn('reach', e.message));
import('./duet.js').then(m => m.mount($('#duet'))).then(d => { window.duet = d; }).catch(e => console.warn('duet', e.message));

const small = () => innerWidth <= 820, still = matchMedia('(prefers-reduced-motion: reduce)').matches;
let renderer; try { renderer = new THREE.WebGLRenderer({ canvas: $('#gl'), antialias: false, preserveDrawingBuffer: capture, powerPreference: 'high-performance' }); } catch { document.body.classList.add('flat'); }
if (renderer) {
  await Promise.all([build.preload(), document.fonts.ready]);
  renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.05; renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(31, 1, .1, 200), GAP = 21; scene.fog = new THREE.Fog(0x12070b, 18, 58);
  const sky = new THREE.Mesh(new THREE.SphereGeometry(90, 48, 32), new THREE.ShaderMaterial({ side: THREE.BackSide, depthWrite: false, fog: false, vertexShader: 'varying vec3 p; void main(){ p = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: `varying vec3 p; float n(vec2 q){ return fract(sin(dot(q, vec2(12.9898, 78.233))) * 43758.5453); }
      void main(){ float h = p.y + .02; vec3 c = vec3(.0052, .0018, .0030) + vec3(.095, .021, .026) * exp(-h * h * 24.) * (.5 + .5 * exp(-p.x * p.x * 7.)) + vec3(.004, .015, .020) * exp(-(p.y - .6) * (p.y - .6) * 6.); gl_FragColor = vec4(c + (n(gl_FragCoord.xy) - .5) * .004, 1.); }` })); scene.add(sky);
  scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), .03).texture; scene.environmentIntensity = .5;
  const key = new THREE.SpotLight(0xffe2c8, 680, 40, .62, .8), rim = new THREE.SpotLight(0x6fc4dc, 460, 40, .9, 1), fill = new THREE.PointLight(0xff6a72, 26, 30), rig = new THREE.Group();
  key.position.set(5.5, 9.5, 7.5); rim.position.set(-8, 4, -7); fill.position.set(-6, 2, 7); key.castShadow = true; key.shadow.mapSize.set(small() ? 1024 : 2048, small() ? 1024 : 2048); key.shadow.radius = 9; key.shadow.bias = -.0004; key.shadow.normalBias = .02; key.shadow.camera.near = 4; key.shadow.camera.far = 24; rig.add(key, rim, fill, key.target, rim.target); scene.add(rig);
  const mirror = new Reflector(new THREE.PlaneGeometry(500, 90), { textureWidth: small() ? 512 : 1280, textureHeight: small() ? 512 : 640, clipBias: .002, multisample: 4 });
  mirror.material.vertexShader = 'uniform mat4 textureMatrix; varying vec4 vUv; void main(){ vUv = textureMatrix * vec4(position, 1.0); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }';
  mirror.material.fragmentShader = `uniform vec3 color; uniform sampler2D tDiffuse; varying vec4 vUv; void main(){ vec2 q = vUv.xy / vUv.w; vec3 c = vec3(0.); float w = 0.; for (int i = -3; i <= 3; i++) for (int j = -1; j <= 1; j++) { float k = exp(-float(i * i) * .16 - float(j * j) * .5); c += texture2D(tDiffuse, q + vec2(float(j) * .0016, float(i) * .0034)).rgb * k; w += k; } gl_FragColor = vec4(c / w * .36 + vec3(.0060, .0022, .0032), 1. - smoothstep(13., 40., vUv.w)); }`;
  mirror.material.transparent = true; mirror.rotation.x = -Math.PI / 2; mirror.position.y = -3.01; scene.add(mirror);
  const reflect = mirror.onBeforeRender; mirror.onBeforeRender = (r, s, c) => { c.projectionMatrix.elements[8] *= -1; reflect(r, s, c); c.projectionMatrix.elements[8] *= -1; };
  const shade = new THREE.Mesh(new THREE.PlaneGeometry(500, 90), new THREE.ShadowMaterial({ opacity: .55 })); shade.rotation.x = -Math.PI / 2; shade.position.y = -3; shade.receiveShadow = true; scene.add(shade);
  const glow = (() => { const c = Object.assign(document.createElement('canvas'), { width: 128, height: 128 }), x = c.getContext('2d'), r = x.createRadialGradient(64, 64, 0, 64, 64, 64); r.addColorStop(0, 'rgba(255,255,255,.9)'); r.addColorStop(.55, 'rgba(255,255,255,.5)'); r.addColorStop(1, 'rgba(255,255,255,0)'); x.fillStyle = r; x.fillRect(0, 0, 128, 128); return new THREE.CanvasTexture(c); })();
  const rnd = i => { const x = Math.sin(i * 91.7) * 43758.5; return x - Math.floor(x); }, lamps = small() ? 60 : 170;
  for (let i = 0; i < lamps; i++) { const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: glow, color: [0xd0835a, 0xa01430, 0x3f8fa6][i % 3], transparent: true, opacity: .05 + rnd(i) * .13, depthWrite: false, blending: THREE.AdditiveBlending, fog: false })); s.position.set(-14 + rnd(i + 400) * (CH.length * GAP + 14), -1.4 + rnd(i + 900) * 8, -16 - rnd(i + 70) * 15); s.scale.setScalar(.25 + rnd(i + 5) * 1.3); scene.add(s); }
  // One trace runs the whole length of the hall, behind every scene.
  const LN = 2600, line = new THREE.Line(new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(new Float32Array(LN * 3), 3)), new THREE.LineBasicMaterial({ color: 0xff4a62, transparent: true, opacity: .26, fog: false })); line.frustumCulled = false; scene.add(line);
  const wave = E.twelve.mv[1]; { const p = line.geometry.attributes.position; for (let i = 0; i < LN; i++) { const x = -20 + i / LN * (CH.length * GAP + 30), k = (i * .62) % (wave.length - 1); p.setXYZ(i, x, -1.3 + wave[k | 0] * .9, -7.5); } }

  const composer = new EffectComposer(renderer, new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType, samples: small() ? 2 : 4 })); composer.addPass(new RenderPass(scene, camera)); composer.addPass(new UnrealBloomPass(new THREE.Vector2(1, 1), .3, .6, .9)); composer.addPass(new OutputPass());
  let dpr = Math.min(devicePixelRatio, small() ? 1.5 : 2); const size = () => { renderer.setPixelRatio(dpr); composer.setPixelRatio(dpr); renderer.setSize(innerWidth, innerHeight, false); composer.setSize(innerWidth, innerHeight); }; addEventListener('resize', size); size();

  const stands = CH.map((c, i) => { const s = build[c.scene || c.id]({ evidence: E }); s.group.position.set(i * GAP, 0, i % 2 ? -1.5 : 0); scene.add(s.group); return s; });
  const box = $('#tags'), v = new THREE.Vector3(), eye = new THREE.Vector3(), goal = new THREE.Vector3(), pointer = { x: 0, y: 0 };
  stands.forEach(s => { s.nodes = s.tags.map(t => { const d = document.createElement('div'); d.textContent = t.text; d.className = 't ' + (t.cls || ''); return box.appendChild(d); }); });
  const pose = i => { const s = stands[i], p = s.group.position, asp = innerWidth / innerHeight, far = small() ? Math.max(1.35, .98 / asp) : Math.max(1, 1.95 / asp); return { eye: v.set(p.x, .5, p.z + s.z * 1.16 * far).clone(), goal: new THREE.Vector3(p.x, s.mid, p.z), side: i % 2 ? -.2 : .2 }; };
  function draw(s, us, label = 1, side, live = false) {
    const i = Math.min(stands.length - 1, Math.floor(s)), k = Math.min(stands.length - 1, i + 1), f = ease(s - i, 0, 1), a = pose(i), b = pose(k), w = innerWidth, h = innerHeight;
    eye.lerpVectors(a.eye, b.eye, f); eye.z += Math.sin(f * Math.PI) * 2.6; eye.y += Math.sin(f * Math.PI) * .9; goal.lerpVectors(a.goal, b.goal, f);
    const u = us[f > .5 ? k : i]; eye.x += Math.sin(u * 6.2832) * .35 + pointer.x * .9; eye.y += pointer.y * .45; const shift = small() ? 0 : side ?? THREE.MathUtils.lerp(a.side, b.side, f);
    camera.aspect = w / h; camera.position.copy(eye); camera.lookAt(goal); camera.setViewOffset(w, h, -shift * w, small() ? h * .2 : 0, w, h); camera.updateProjectionMatrix(); camera.updateMatrixWorld(); rig.position.set(goal.x, 0, goal.z); sky.position.set(eye.x, 0, eye.z);
    stands.forEach((st, j) => {
      st.group.visible = st.always ?? Math.abs(j - s) < 1.4; if (st.group.visible) st.update(us[j], live); const near = label * (1 - ease(Math.abs(j - s), .06, .26)); st.group.updateWorldMatrix(true, false);
      st.tags.forEach((t, m) => { const o = near * t.show(us[j]), d = st.nodes[m]; d.style.opacity = o; d.style.visibility = o > .01 ? 'visible' : 'hidden'; if (o > .01) { v.copy(t.at).applyMatrix4(st.group.matrixWorld).project(camera); const half = d.offsetWidth / 2 + 10; d.style.transform = `translate(${Math.min(w - half, Math.max(half, (v.x + 1) / 2 * w))}px, ${(1 - v.y) / 2 * h}px) translate(-50%, -50%)`; } });
    });
    composer.render();
  }
  const secs = CH.map(c => c.seconds || 9);
  window.world = { tilt: z => { stands[0].tilt = Math.max(-.32, Math.min(.32, z)); }, ids: CH.map(c => c.id), secs, draw, stands, scene, camera, composer,
    clip(id, u) { const i = CH.findIndex(c => c.id === id); draw(i, CH.map(() => u)); }, journey(t) { const x = t * (CH.length - 1), i = Math.floor(x); draw(Math.min(CH.length - 1, i + ease(x - i, .4, 1)), CH.map((_, j) => Math.min(.9, Math.max(0, .62 + (x - j) * .4)))); } };
  if (capture) document.body.classList.add('capture');
  else {
    const want = { x: 0, y: 0 }; if (!still && matchMedia('(pointer: fine)').matches) addEventListener('pointermove', e => { want.x = e.clientX / innerWidth * 2 - 1; want.y = 1 - e.clientY / innerHeight * 2; });
    const arts = [...document.querySelectorAll('.ch')]; let pos = 0, last = 0, slow = 0;
    const where = () => { const y = scrollY, h = innerHeight; if (y < arts[0].offsetTop) return 0; for (let i = 0; i < arts.length; i++) { const t = arts[i].offsetTop, H = arts[i].offsetHeight; if (y < t + H || i === arts.length - 1) { const x = (y - t) / H; return Math.min(arts.length - 1, i + ease(x, .55, 1.0)); } } return 0; };
    const words = arts.map(a => a.firstElementChild);
    const tick = now => {
      requestAnimationFrame(tick); if (document.hidden || pos === 0 && last && scrollY < $('#story').offsetTop - innerHeight * 1.2 || scrollY > $('#after').offsetTop + innerHeight * .6) return;
      const dt = now - last; last = now; if (dt > 40 && dt < 400) { if (++slow > 45 && dpr > .8) { dpr = Math.max(.75, dpr * .8); slow = 0; size(); } } else slow = Math.max(0, slow - 1);
      const to = where(); pos += (to - pos) * (still ? 1 : 1 - Math.exp(-dt / 140)); pointer.x += (want.x - pointer.x) * .05; pointer.y += (want.y - pointer.y) * .05;
      words.forEach((w, i) => { const d = to - i, o = 1 - ease(Math.abs(d), .04, .42); w.style.opacity = o; w.style.transform = still ? '' : `translateY(${-d * 90}px)`; w.style.visibility = o < .01 ? 'hidden' : 'visible'; });
      draw(still ? Math.round(pos) : pos, secs.map(s => still ? .8 : now / 1000 / s % 1), 1, undefined, true); stops.forEach((b, i) => b.classList.toggle('on', i === Math.round(pos)));
    };
    const stops = CH.map((c, i) => { const b = document.createElement('button'); b.innerHTML = `<i></i><span>${c.name}</span>`; b.setAttribute('aria-label', c.name); b.onclick = () => scrollTo({ top: arts[i].offsetTop + innerHeight * .3, behavior: still ? 'auto' : 'smooth' }); return $('#rail').appendChild(b); });
    requestAnimationFrame(tick);
    const ray = new THREE.Raycaster(), spot = new THREE.Vector2(), tip = $('#tip'), k = CH.findIndex(c => c.id === 'seizures'); let lt = 0;
    addEventListener('pointermove', e => { if (Math.round(pos) !== k || scrollY > $('#after').offsetTop) { tip.hidden = true; return; } if (e.timeStamp - lt < 50) return; lt = e.timeStamp; spot.set(e.clientX / innerWidth * 2 - 1, 1 - e.clientY / innerHeight * 2); ray.setFromCamera(spot, camera); const st = stands[k]; st.pick.boundingSphere = null; const hit = ray.intersectObject(st.pick)[0]; tip.hidden = !hit; st.chosen = hit ? hit.instanceId : -1;
      if (hit) { const z = E.seizures[hit.instanceId]; tip.innerHTML = `${E.types[z[3]]}<br>${Math.round(z[0])} to ${Math.round(z[1])} beats a minute${z[2] ? '<br><b style="color:var(--garnet)">false alarm</b>' : ''}`; tip.style.transform = `translate(${Math.min(e.clientX + 18, innerWidth - 230)}px, ${e.clientY + 18}px)`; } });
  }
  document.body.classList.add('ready');
}
