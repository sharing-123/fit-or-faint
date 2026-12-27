// The ECG reader. The same file runs on the page and inside the single-file offline app.
import { unpack, run } from './app/net.js';
import { gridSize, trace } from './app/paper.js';
import * as link from './app/share.js';
import { LEADS, beats, rate, parseTable, tensor, stripTensor, highpass, to100 } from './app/signal.js';
const HEAD = ['avb_high', 'avb_first', 'bbb', 'preexc', 'long_qt', 'ventricular', 'atrial_arr', 'paced', 'hypertrophy', 'infarct_q', 't_inversion'];
const TX = {
  en: { after: 'After the attack', during: 'During the attack', sample: 'Choose a real recording', file: 'Open a file', photo: 'Photo of a strip', offline: 'Read on this device, not on a server.', share: 'Ask a colleague', shareT: 'Makes a private link to this trace. It is encrypted here, the server cannot read it, and it expires in 72 hours. Do not put a name in the file.', sharing: 'Sealing the trace', copied: 'Link copied. It expires in 72 hours.', ready: 'Your link, valid for 72 hours:', noNet: 'No connection. The reader still works, but a link needs the internet.', gone: 'This link has expired or is not complete.', from: 'Shared with you by link',
    names: ['High-grade AV block', 'First-degree block', 'Bundle branch block', 'Pre-excitation', 'Long QT', 'Ventricular beats', 'Atrial arrhythmia', 'Paced rhythm', 'Ventricular hypertrophy', 'Infarct or Q waves', 'T-wave inversion'],
    flag: 'Look at the heart.', calm: 'No rhythm red flag found.', flagT: n => `The strongest finding is <b>${n}</b>. NICE lists this kind of ECG change as a red flag after a blackout, so ask a cardiologist before calling it epilepsy.`, flagU: 'The overall red-flag score is above its limit, though no single cause stands out. A clinician should read this trace.',
    one: 'One finding to check.', oneT: n => `The main alarm is quiet, but <b>${n}</b> crossed its own limit. Those single limits are loose, so false alarms are common. Have someone read the trace.`,
    calmT: 'This does not clear the heart. An arrhythmia can hide between attacks, and Brugada pattern and short QT are not covered.', va: 'Ventricular rhythm.', vaT: 'If this is the patient in front of you, check for a pulse and start resuscitation if there is none. Do not wait for software.', noVa: 'No ventricular rhythm found.', noVaT: 'Asystole and slow rhythms are not judged by this mode. Look at the rate and at the patient.',
    rate: 'Rate', perMin: 'a minute', leads: n => n === 1 ? 'one lead' : n + ' leads', took: 'read in', hint: 'Choose a finding to see where the network looked.', short: 'Shorter than ten seconds, so the reading is less reliable.', crop: 'Drag a box around one lead, from start to end.', read: 'Read this strip', lead: 'Lead', limit: 'The line in the middle of each bar is the alarm limit.', legal: 'Research prototype, not a medical device. It has not been tested in patients with a first seizure.', nogrid: 'No printed grid was found. Enter the width of one small square in pixels.', bad: 'This file could not be read as an ECG. Use a CSV with one column per lead.', fs: 'Samples per second in this file' },
  id: { after: 'Setelah serangan', during: 'Saat serangan', sample: 'Pilih rekaman asli', file: 'Buka berkas', photo: 'Foto kertas EKG', offline: 'Dibaca di perangkat ini, bukan di server.', share: 'Tanya rekan', shareT: 'Membuat tautan pribadi ke rekaman ini. Rekaman dienkripsi di sini, server tidak bisa membacanya, dan tautan hangus dalam 72 jam. Jangan mencantumkan nama di berkas.', sharing: 'Mengunci rekaman', copied: 'Tautan disalin. Berlaku 72 jam.', ready: 'Tautan Anda, berlaku 72 jam:', noNet: 'Tidak ada koneksi. Pembaca tetap berfungsi, tetapi tautan perlu internet.', gone: 'Tautan ini sudah hangus atau tidak lengkap.', from: 'Dibagikan kepada Anda lewat tautan',
    names: ['Blok AV derajat tinggi', 'Blok AV derajat satu', 'Blok cabang berkas', 'Pre-eksitasi', 'QT panjang', 'Denyut ventrikel', 'Aritmia atrium', 'Irama pacu', 'Hipertrofi ventrikel', 'Infark atau gelombang Q', 'Inversi gelombang T'],
    flag: 'Periksa jantungnya.', calm: 'Tidak ada tanda bahaya irama.', flagT: n => `Temuan terkuat adalah <b>${n}</b>. NICE menggolongkan perubahan EKG seperti ini sebagai tanda bahaya setelah pingsan, jadi konsultasikan ke dokter jantung sebelum menyebutnya epilepsi.`, flagU: 'Skor gabungan melewati batas, tetapi tidak ada satu penyebab yang menonjol. Rekaman ini perlu dibaca dokter.',
    one: 'Satu temuan perlu dicek.', oneT: n => `Alarm utama tidak berbunyi, tetapi <b>${n}</b> melewati batasnya sendiri. Batas tiap temuan ini longgar, jadi alarm palsu sering terjadi. Mintalah seseorang membaca rekaman ini.`,
    calmT: 'Ini tidak berarti jantungnya pasti sehat. Aritmia bisa bersembunyi di antara serangan, dan pola Brugada serta QT pendek belum tercakup.', va: 'Irama ventrikel.', vaT: 'Jika ini pasien di depan Anda, periksa nadi dan mulai resusitasi bila tidak teraba. Jangan menunggu perangkat lunak.', noVa: 'Tidak ada irama ventrikel.', noVaT: 'Asistol dan irama lambat tidak dinilai di mode ini. Lihat laju jantung dan pasiennya.',
    rate: 'Laju', perMin: 'per menit', leads: n => n + ' sadapan', took: 'dibaca dalam', hint: 'Pilih satu temuan untuk melihat bagian yang dilihat jaringan.', short: 'Kurang dari sepuluh detik, jadi hasilnya kurang andal.', crop: 'Tarik kotak di sekitar satu sadapan, dari awal sampai akhir.', read: 'Baca strip ini', lead: 'Sadapan', limit: 'Garis di tengah tiap batang adalah batas alarm.', legal: 'Prototipe riset, bukan alat medis. Belum diuji pada pasien kejang pertama.', nogrid: 'Kotak kertas tidak terdeteksi. Isi lebar satu kotak kecil dalam piksel.', bad: 'Berkas ini tidak terbaca sebagai EKG. Pakai CSV dengan satu kolom per sadapan.', fs: 'Jumlah sampel per detik di berkas ini' } };
const sig = z => 1 / (1 + Math.exp(-z));

export async function mount(root, E, onTilt = () => {}, assets, onScan) {
  const get = n => assets ? assets[n] : fetch('app/' + n).then(r => { if (!r.ok) throw Error(n); return r.arrayBuffer(); });
  const A = unpack(await get('attack-after.bin')), B = unpack(await get('attack-during.bin')), S = JSON.parse(new TextDecoder().decode(await get('samples.json')));
  let lang = (assets && /^id\b/.test(navigator.language)) ? 'id' : 'en', mode = 'after', cur = null, res = null, pick = -1, t = TX[lang];
  const el = document.createElement('div'); el.className = 'rd'; root.appendChild(el); const q = s => el.querySelector(s), qa = s => [...el.querySelectorAll(s)];
  const shell = () => {
    t = TX[lang];
    el.innerHTML = `<div class="rd-top"><div class="rd-seg" role="group">${['after', 'during'].map(m => `<button data-m="${m}" aria-pressed="${m === mode}">${t[m]}</button>`).join('')}</div><div class="rd-seg" role="group" aria-label="Language">${['en', 'id'].map(l => `<button data-l="${l}" aria-pressed="${l === lang}">${l === 'en' ? 'English' : 'Indonesia'}</button>`).join('')}</div><span class="rd-off">${t.offline}</span></div>
    <div class="rd-in"><select aria-label="${t.sample}">${S[mode].map((s, i) => `<option value="${i}">${s[lang]}</option>`).join('')}<option value="-1" hidden></option></select><label class="file">${t.file}<input type="file" accept=".csv,.txt,.tsv" data-f="csv"></label><label class="file">${t.photo}<input type="file" accept="image/*" data-f="img"></label></div>
    <div class="ex"><h4>${lang === 'id' ? 'Belum punya data? Klik rekaman asli.' : 'No data yet? Click a real recording.'}</h4><div class="ex-row">${S[mode].map((s, i) => `<button type="button" data-ex="${i}" aria-pressed="false"><canvas width="352" height="108" aria-hidden="true"></canvas><span>${s[lang]}</span></button>`).join('')}</div></div><div class="rd-crop" hidden></div><div class="rd-paper"><canvas role="img" aria-label="ECG"></canvas></div><div class="rd-out"><div class="rd-say" aria-live="polite"></div><div class="rd-bars"></div></div><div class="rd-share"><button class="btn line" type="button">${t.share}</button><p aria-live="polite">${t.shareT}</p></div><div class="rd-foot">${t.legal}</div>`;
    q('.rd-share button').onclick = share; qa('[data-ex]').forEach((b, i) => { b.onclick = () => sample(i, true); const s = S[mode][i], v = i16(s.d), len = v.length / s.leads.length, j = Math.max(0, s.leads.indexOf(1)), l = highpass(Float32Array.from(v.subarray(j * len, j * len + Math.min(len, 600)), a => a / 1000), 200), m = Math.max(.01, ...l.map(Math.abs)), x = b.firstChild.getContext('2d'); x.strokeStyle = '#ff5a70'; x.lineWidth = 3; x.lineJoin = 'round'; x.beginPath(); l.forEach((a, k) => x.lineTo(k / l.length * 352, 54 - a / m * 48)); x.stroke(); });
    qa('[data-m]').forEach(b => b.onclick = () => { mode = b.dataset.m; pick = -1; shell(); sample(0); }); qa('[data-l]').forEach(b => b.onclick = () => { lang = b.dataset.l; shell(); if (cur) { q('select').value = cur.i ?? -1; paint(); } });
    q('select').onchange = e => sample(+e.target.value, true); q('[data-f=csv]').onchange = e => e.target.files[0] && csv(e.target.files[0]); q('[data-f=img]').onchange = e => e.target.files[0] && photo(e.target.files[0]);
  };
  const i16 = d => new Int16Array(Uint8Array.from(atob(d), c => c.charCodeAt(0)).buffer), sample = (i, user) => { const s = S[mode][i], v = i16(s.d), n = s.leads.length, len = v.length / n, L = Array(12).fill(null); s.leads.forEach((k, j) => { L[k] = Float32Array.from(v.subarray(j * len, (j + 1) * len), x => x / 1000); }); q('.rd-crop').hidden = true; q('select').value = i; load(L, { i, src: s.src, user }); };
  async function csv(f) { try { const text = await f.text(); let fs = +(prompt(t.fs, '500') || 0); if (!fs) return; const { leads } = parseTable(text, fs); if (!leads.some(x => x && x.length > 200)) throw 0; q('select').value = -1; load(leads, { src: f.name, user: true }); } catch { say('', t.bad, ''); } }
  async function photo(f) {
    const im = await createImageBitmap(f), box = q('.rd-crop'), k = Math.min(1, 2600 / Math.max(im.width, im.height)), W = im.width * k | 0, H = im.height * k | 0; box.hidden = false;
    box.innerHTML = `<p>${t.crop}</p><canvas width="${W}" height="${H}"></canvas><div class="row"><label>${t.lead} <select>${LEADS.map((l, i) => `<option value="${i}" ${i === 1 ? 'selected' : ''}>${l}</option>`).join('')}</select></label><button class="btn">${t.read}</button><span class="msg"></span></div>`;
    const c = box.querySelector('canvas'), x = c.getContext('2d', { willReadFrequently: true }); let r = [W * .02, H * .05, W * .98, H * .95], drag = false;
    const show = () => { x.drawImage(im, 0, 0, W, H); x.fillStyle = 'rgba(12,5,8,.55)'; const [a, b, d, e] = [Math.min(r[0], r[2]), Math.min(r[1], r[3]), Math.max(r[0], r[2]), Math.max(r[1], r[3])]; x.beginPath(); x.rect(0, 0, W, H); x.rect(a, e, d - a, b - e); x.fill(); x.strokeStyle = '#ff5a70'; x.lineWidth = Math.max(2, W / 500); x.strokeRect(a, b, d - a, e - b); };
    const p = e => { const o = c.getBoundingClientRect(), s = Math.min(o.width / W, o.height / H), ox = (o.width - W * s) / 2, oy = (o.height - H * s) / 2; return [Math.max(0, Math.min(W, (e.clientX - o.left - ox) / s)), Math.max(0, Math.min(H, (e.clientY - o.top - oy) / s))]; };
    c.onpointerdown = e => { drag = true; c.setPointerCapture(e.pointerId); const [a, b] = p(e); r = [a, b, a, b]; }; c.onpointermove = e => { if (drag) { [r[2], r[3]] = p(e); show(); } }; c.onpointerup = () => { drag = false; }; show();
    box.querySelector('button').onclick = () => {
      x.drawImage(im, 0, 0, W, H); const a = Math.min(r[0], r[2]) | 0, b = Math.min(r[1], r[3]) | 0, w = Math.abs(r[2] - r[0]) | 0, h = Math.abs(r[3] - r[1]) | 0; if (w < 80 || h < 30) return show();
      const d = x.getImageData(a, b, w, h).data; let mm = gridSize(d, w, h); if (!mm) mm = +prompt(t.nogrid, (w / 250).toFixed(1)); if (!mm) return show();
      const o = trace(d, w, h, mm); show(); x.strokeStyle = '#1aa3c4'; x.lineWidth = Math.max(1.5, mm / 4); x.beginPath(); o.line.forEach((y, i) => { if (y === y) x.lineTo(a + i, b + y); }); x.stroke(); box.querySelector('.msg').textContent = `${o.seconds?.toFixed(1)} s`;
      if (o.mv.length < 200) return; const L = Array(12).fill(null); L[+box.querySelector('select').value] = o.mv; q('.rd-in select').value = -1; load(L, { src: f.name, user: true });
    };
  }
  function load(L, info) {
    cur = { L, ...info }; pick = -1; const on = L.filter(Boolean), n = Math.max(...on.map(l => l.length)); q('.rd-say').textContent = '…';
    setTimeout(() => {
      const t0 = performance.now(), mk = on.length >= 10 ? '12' : L[1] ? 'II' : 'I';
      if (mode === 'after') { const r = run(A, tensor(L)), m = A.th[mk]; res = { mk, z: r.z, map: r.map, T: r.L, th: m, p: [...r.z].map((z, j) => sig(A.cal[mk][j][0] * z + A.cal[mk][j][1])) }; res.score = [...r.z].map((z, j) => { const a = A.cal[mk][j][0], d = a * (z - m[j]); return sig(d * .9); }); res.flag = r.z[11] > m[11]; }
      else { const l = L[1] || on[0], r = run(B, stripTensor(l)); res = { va: r.z[0] > B.th, score: [sig(r.z[0] - B.th)], map: r.map, T: r.L }; }
      const b = beats(on.map(l => l.subarray(0, 1000))); res.b = b; res.rate = rate(b); res.ms = performance.now() - t0; res.n = on.length; res.short = n < 950; paint(); qa('[data-ex]').forEach((b, j) => b.setAttribute('aria-pressed', j === cur.i)); if (cur.user) film(on, n);
      if (mode === 'after') onTilt((res.score[11] - .5) * .64); else onTilt(res.va ? .32 : -.1);
    }, 30);
  }
  /** Hands the finished reading to the replay. Nothing in it is invented there. */
  function film(on, n) {
    if (!onScan) return; const T = res.T, f = mode === 'after' ? 11 : 0; let rel = null; if (res.map) { const m = Array.from(res.map.subarray(f * T, (f + 1) * T)), so = [...m].sort((a, b) => a - b), lo = so[T >> 1], hi = so[T - 1]; rel = m.map(v => Math.max(0, (v - lo) / (hi - lo + 1e-6))); }
    const say = q('.rd-say h3').textContent, flag = q('.rd-say').classList.contains('flag'); onScan({ kind: 'ecg', lang, leads: on.map(l => ({ v: highpass(l.subarray(0, 1000), 200), rel })), len: Math.min(1000, n), beats: res.b, rate: res.rate || 0, n: mode === 'after' ? 8 : 1, score: res.score, names: mode === 'after' ? t.names.slice(0, 8) : [t.va.replace('.', '')], total: on.reduce((s, l) => s + Math.min(1000, l.length), 0), secs: (res.ms / 1000).toFixed(2), answer: () => ({ title: say, flag }) });
  }
  async function share() {
    const b = q('.rd-share button'), p = q('.rd-share p'); if (!cur) return; b.disabled = true; p.textContent = t.sharing;
    try { const u = await link.seal(cur.L, mode); let ok = false; try { await navigator.clipboard.writeText(u); ok = true; } catch {} p.innerHTML = `${ok ? t.copied : t.ready} <a href="${u}" target="_blank" rel="noopener">${u.replace('https://', '')}</a>`; }
    catch (e) { p.textContent = e instanceof TypeError || !navigator.onLine ? t.noNet : e.message; } b.disabled = false;
  }
  async function shared() {
    const m = location.hash.match(/^#s=([\w-]{12}\.[\w-]{22})$/); if (!m) return false;
    try { const r = await link.open(m[1]); mode = r.mode; pick = -1; shell(); q('select').value = -1; load(r.L, { src: t.from }); } catch { q('.rd-share p').textContent = t.gone; sample(0); } root.scrollIntoView(); return true;
  }
  const say = (cls, h, p) => { const s = q('.rd-say'); s.className = 'rd-say ' + cls; s.innerHTML = `<h3>${h}</h3>${p}`; };
  function paint() {
    if (!res) return; const line = `<p>${t.rate} <b>${Number.isFinite(res.rate) ? res.rate : '–'}</b> ${t.perMin}, ${t.leads(res.n)}, ${t.took} ${(res.ms / 1000).toFixed(1)} s.${res.short ? ' ' + t.short : ''}</p>${cur.src ? `<p style="color:var(--muted);font-size:14px">${cur.src.replace(/</g, '&lt;')}</p>` : ''}`;
    if (mode === 'after') {
      let best = -1; for (let j = 0; j < 8; j++) if (res.z[j] > res.th[j] && (best < 0 || res.score[j] > res.score[best])) best = j;
      const nm = best >= 0 ? t.names[best].toLowerCase().replace(/\bav\b/, 'AV').replace(/\bqt\b/, 'QT') : '';
      res.flag ? say('flag', t.flag, `<p>${best >= 0 ? t.flagT(nm) : t.flagU}</p>${line}`) : best >= 0 ? say('calm', t.one, `<p>${t.oneT(nm)}</p>${line}`) : say('calm', t.calm, `<p>${t.calmT}</p>${line}`);
      if (pick < 0) pick = best >= 0 ? best : -2;
      q('.rd-bars').innerHTML = HEAD.map((h, j) => `<button class="rd-bar ${res.z[j] > res.th[j] ? 'on' : ''}" data-j="${j}" aria-pressed="${j === pick}" style="--v:${(res.score[j] * 100).toFixed(0)}%"><span>${t.names[j]}</span><i></i><span>${(res.p[j] * 100).toFixed(res.p[j] < .01 ? 1 : 0)}%</span></button>`).join('') + `<p style="margin:12px 8px 0;font-size:14px;color:var(--muted)">${t.limit} ${t.hint}</p>`;
      qa('.rd-bar').forEach(b => b.onclick = () => { pick = +b.dataset.j; qa('.rd-bar').forEach(x => x.setAttribute('aria-pressed', x === b)); draw(); });
    } else { res.va ? say('flag', t.va, `<p>${t.vaT}</p>${line}`) : say('calm', t.noVa, `<p>${t.noVaT}</p>${line}`); q('.rd-bars').innerHTML = `<div class="rd-bar ${res.va ? 'on' : ''}" style="--v:${(res.score[0] * 100).toFixed(0)}%;cursor:default"><span>${t.va.replace('.', '')}</span><i></i><span></span></div><p style="margin:12px 8px 0;font-size:14px;color:var(--muted)">${t.limit}</p>`; pick = 0; }
    draw();
  }
  function draw() {
    const c = q('.rd-paper canvas'), W = Math.max(320, c.parentElement.clientWidth), d = Math.min(2, devicePixelRatio || 1), on = cur.L.map((l, i) => [l, i]).filter(r => r[0]), narrow = W < 700, cols = on.length > 2 ? (narrow ? 1 : 2) : 1, rows = Math.ceil(on.length / cols), rh = on.length === 1 ? 210 : narrow ? 62 : 92, H = rows * rh + 24, x = c.getContext('2d'); c.width = W * d; c.height = H * d; x.scale(d, d);
    const sec = 10, cw = W / cols, mm = cw / (sec * 25 + 4), css = getComputedStyle(el), g1 = css.getPropertyValue('--g1'), g2 = css.getPropertyValue('--g2'); x.fillStyle = css.getPropertyValue('--paper'); x.fillRect(0, 0, W, H);
    if (mm > 1.9) { x.strokeStyle = g1; x.lineWidth = .5; x.beginPath(); for (let k = 0; k * mm < W; k++) { x.moveTo(k * mm, 0); x.lineTo(k * mm, H); } for (let k = 0; k * mm < H; k++) { x.moveTo(0, k * mm); x.lineTo(W, k * mm); } x.stroke(); } x.strokeStyle = g2; x.lineWidth = .8; x.beginPath(); for (let k = 0; k * mm * 5 < W; k++) { x.moveTo(k * mm * 5, 0); x.lineTo(k * mm * 5, H); } for (let k = 0; k * mm * 5 < H; k++) { x.moveTo(0, k * mm * 5); x.lineTo(W, k * mm * 5); } x.stroke();
    let rel = null; if (pick >= 0 && res.map) { const o = pick, T = res.T, m = Array.from(res.map.subarray(o * T, (o + 1) * T)), s = m.map((_, i) => (m[i - 1] ?? m[i]) * .25 + m[i] * .5 + (m[i + 1] ?? m[i]) * .25), so = [...s].sort((a, b) => a - b), lo = so[T >> 1], hi = so[T - 1]; rel = s.map(v => Math.max(0, (v - lo) / (hi - lo + 1e-6))); }
    on.forEach(([l, i], k) => { const cx = (cols === 2 ? Math.floor(k / rows) : 0) * cw + 2 * mm, cy = 12 + (k % rows + .5) * rh, h = highpass(l.subarray(0, 1000), 200); let mx = .01; for (const v of h) mx = Math.max(mx, Math.abs(v)); const gain = Math.min(10 * mm, rh * .46 / mx), px = s => cx + s / 100 * 25 * mm;
      if (rel) rel.forEach((v, j) => { if (v > .25) { x.fillStyle = `rgba(214,24,58,${.05 + v * .22})`; x.fillRect(px(j / rel.length * 1000), cy - rh / 2 + 2, 1000 / rel.length / 100 * 25 * mm + .6, rh - 4); } });
      x.strokeStyle = '#1b0d12'; x.lineWidth = on.length === 1 ? 1.7 : 1.15; x.lineJoin = 'round'; x.beginPath(); for (let s = 0; s < h.length; s++) x.lineTo(px(s), cy - h[s] * gain); x.stroke(); x.fillStyle = '#8d1230'; x.font = '600 13px "Instrument Sans", system-ui, sans-serif'; x.fillText(LEADS[i], cx + 2, cy - rh / 2 + 15); });
  }
  new ResizeObserver(() => { if (cur && res) draw(); }).observe(el); shell(); addEventListener('hashchange', shared); shared().then(y => y || sample(0));
  return { sample, setMode: m => { mode = m; pick = -1; shell(); sample(0); }, state: () => ({ mode, res, cur }), photo };
}
