"""README figures from docs/evidence.json, once for each GitHub theme."""
import json, base64, numpy as np
E = json.load(open('docs/evidence.json')); SANS, SERIF = 'Instrument Sans,Segoe UI,Helvetica,Arial,sans-serif', 'Cormorant,Palatino Linotype,Palatino,Cambria,serif'
TH = dict(dark=dict(card='#18090e', edge='#57343a', text='#f6ece0', muted='#b8a09a', copper='#e2a27a', garnet='#ff5a70', ice='#7fd0e6', pearl='#f0e4d6'), light=dict(card='#fbf6f0', edge='#dccbc0', text='#2a1016', muted='#7a5f5a', copper='#95531f', garnet='#b8142e', ice='#146f8a', pearl='#6b5148'))
NM = dict(code15b='Minas Gerais, Brazil', cpsc='11 hospitals, China', georgia='Georgia, USA', sph='Shandong, China'); HUE = dict(code15b='ice', cpsc='copper', georgia='garnet', sph='pearl')
t = lambda x, y, w, s, f, fam=SANS, a='start', e='': f'<text x="{x:.1f}" y="{y:.1f}" font-family="{fam}" font-size="{s}" fill="{f}" text-anchor="{a}" {e}>{w}</text>'
def card(c, h): return f'<rect x="1" y="1" width="1198" height="{h-2}" rx="4" fill="{c["card"]}" stroke="{c["edge"]}"/><path d="M14 54V14H54M1186 {h-54}V{h-14}H1146" fill="none" stroke="{c["copper"]}" stroke-width="2"/>'
def save(n, th, h, label, b): open(f'assets/{n}-{th}.svg', 'w', encoding='utf8', newline='\n').write(f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{h}" viewBox="0 0 1200 {h}" role="img" aria-label="{label}">{b}</svg>\n')
for th, c in TH.items():
    X = E['ext']; new = sum(v['n'] for v in X.values()); P = E['part_b']['ext']['seizeit2_ictal']
    cards = [(f'{new:,}', 'ECGs it never saw in training', 'copper')] + [(f"{v['res']['12']['red_flag']['auc']:.3f}", f"AUROC, {NM[k].split(',')[0].replace('Minas Gerais', 'Brazil')}", HUE[k]) for k, v in X.items()] + [(f"{P['sustained_alarm']*100:.1f}%", f"false alarms, {P['seizures']} seizures", 'copper')]
    w = 1200 / len(cards); b = card(c, 176)
    for i, (v, l, h) in enumerate(cards): b += t(w*(i+.5), 96, v, 60, c[h], SERIF, 'middle', 'font-weight="500"') + t(w*(i+.5), 134, l, 15, c['muted'], a='middle') + (f'<path d="M{w*i:.0f} 46V136" stroke="{c["edge"]}"/>' if i else '')
    save('stats', th, 176, ', '.join(f'{v} {l}' for v, l, _ in cards), b)
    R = [(k, m, X[k]['res'][m]['red_flag']) for k in X for m in ('12', 'II', 'I')]; H = 130 + len(R) * 40 + (len(X) - 1) * 18; x = lambda v: 400 + (v - .7) / .3 * 520; b = card(c, H)
    for v in (.7, .8, .9, 1.): b += f'<path d="M{x(v):.0f} 62V{H-58}" stroke="{c["edge"]}"/>' + t(x(v), 48, f'{v:.1f}', 15, c['muted'], a='middle')
    y = 52
    for i, (k, m, d) in enumerate(R):
        y += 40 + (18 if i and i % 3 == 0 else 0); h = c[HUE[k]]; big = m == '12'
        b += (t(50, y+6, NM[k], 21, h, SERIF, e='font-weight="600"') if big else '') + t(380, y+5, '12 leads' if big else f'lead {m} only', 15, c['text'] if big else c['muted'], a='end') + f'<path d="M{x(max(.7, d["ci"][0])):.1f} {y}H{x(d["ci"][1]):.1f}" stroke="{h}" stroke-width="{4 if big else 2.4}" stroke-linecap="round"/><circle cx="{x(d["auc"]):.1f}" cy="{y}" r="{9 if big else 5.5}" fill="{h}"/>' + t(960, y+6, f'{d["auc"]:.3f}', 18, c['text'], e='font-weight="600"') + t(1020, y+5, f'{d["ci"][0]:.3f} to {d["ci"][1]:.3f}', 15, c['muted'])
    save('forest', th, H, 'AUROC of the red flag in each external set with 95 percent intervals', b + t(600, H-24, 'AUROC for any rhythm or conduction red flag, with 95% intervals. The top two sets were new to this version.', 15, c['muted'], a='middle'))
    B = E['beat']; q = B['curve']; H = 400; X0, X1 = 90, 1130; xx = lambda s: X0 + (s + 60) / 180 * (X1 - X0); lo, hi = -15, 60; yy = lambda v: 330 - (max(lo, min(hi, v)) - lo) / (hi - lo) * 270; I = [i for i, s in enumerate(q['t']) if -60 <= s <= 120]; b = card(c, H)
    for v in (0, 20, 40): b += f'<path d="M{X0} {yy(v):.0f}H{X1}" stroke="{c["edge"]}"/>' + t(X0-12, yy(v)+5, f'+{v}' if v else '0', 15, c['muted'], a='end')
    b += f'<path d="M' + 'L'.join(f'{xx(q["t"][i]):.1f} {yy(q["q3"][i]):.1f}' for i in I) + 'L' + 'L'.join(f'{xx(q["t"][i]):.1f} {yy(q["q1"][i]):.1f}' for i in I[::-1]) + f'Z" fill="{c["garnet"]}" opacity=".16"/><path d="M' + 'L'.join(f'{xx(q["t"][i]):.1f} {yy(q["med"][i]):.1f}' for i in I) + f'" fill="none" stroke="{c["garnet"]}" stroke-width="4" stroke-linejoin="round"/><path d="M{xx(0):.0f} 44V330" stroke="{c["copper"]}" stroke-dasharray="5 6"/>' + t(xx(0)+10, 60, 'seizure starts in the brain', 17, c['copper'])
    for s in (-60, -30, 0, 30, 60, 90, 120): b += t(xx(s), 354, f'{s} s', 14, c['muted'], a='middle')
    save('pulse', th, H, 'Median change in heart rate around seizure onset with the middle half of seizures', b + t(600, 382, f"Heart rate against its own baseline, beats a minute. Line is the median of {B['n']} seizures in {B['patients']} people, band the middle half.", 15, c['muted'], a='middle'))
    D = json.load(open('docs/duet.json')); q = next(i for i in D['items'] if i['id'] == 'hyperkinetic'); v = lambda s: np.frombuffer(base64.b64decode(s), '<i2').astype(float); eeg, ecg = v(q['eeg']).reshape(2, -1), v(q['ecg']); a, z = 4, 16; H = 470; b = card(c, H); X = lambda s: 190 + (s - a) / (z - a) * 960
    for k, (w, h, n, u) in enumerate([(eeg[0], c['ice'], 'Brain', 'EEG behind the ear'), (eeg[1], c['ice'], 'Brain', 'EEG across the head'), (ecg, c['garnet'], 'Heart', 'ECG')]):
        y0 = 82 + k * 118; i = np.arange((a + 30) * 100, (z + 30) * 100, 2 if k < 2 else 1); s = np.quantile(np.abs(w), .985) * 1.5; b += t(44, y0 - 2, n, 25, h, SERIF, e='font-weight="600"') + t(44, y0 + 20, u, 13, c['muted']) + '<path d="M' + 'L'.join(f'{X(j / 100 - 30):.1f} {y0 - max(-1.1, min(1.1, w[j] / s)) * 44:.1f}' for j in i) + f'" fill="none" stroke="{h}" stroke-width="{2.2 if k == 2 else 1.5}" stroke-linejoin="round"/>'
    for s in range(a, z + 1, 2): b += t(X(s), 408, f'{s} s', 14, c['muted'], a='middle')
    save('duet', th, H, 'EEG and ECG of the same person during one real seizure', b + t(600, 442, f"One real seizure, twelve seconds of it, counted from its start. Same person, same clock. SeizeIT2, {q['sub']}, CC0.", 15, c['muted'], a='middle'))
    T = B['type']; H = 430; b = card(c, H); X = lambda s: 420 + s / 80 * 620
    for s in (0, 20, 40, 60, 80): b += f'<path d="M{X(s):.0f} 48V{H-78}" stroke="{c["edge"]}"/>' + t(X(s), H - 56, f'+{s}' if s else '0', 14, c['muted'], a='middle')
    for k, (i, n, h) in enumerate([('focal to bilateral', 'Spreads to both sides', 'garnet'), ('hyperkinetic', 'Large movements', 'copper'), ('automatisms', 'Automatisms', 'copper'), ('no motor signs', 'No motor signs', 'ice'), (None, 'Before the attack', 'muted')]):
        d = T[i] if i else dict(rise=B['control_rise'], n=B['n'], patients=B['patients']); y = 82 + k * 62; m, lo_, hi_ = d['rise']; h = c[h]; b += t(50, y, n, 23, h, SERIF, e='font-weight="600"') + t(50, y + 20, f"{d['n']} seizures, {d['patients']} people", 13, c['muted']) + f'<path d="M{X(lo_):.1f} {y}H{X(hi_):.1f}" stroke="{h}" stroke-width="5" stroke-linecap="round" opacity=".5"/><circle cx="{X(m):.1f}" cy="{y}" r="9" fill="{h}"/>' + t(1090, y + 9, f'+{m:.0f}', 30, h, SERIF)
    save('rise', th, H, 'Median rise in peak heart rate by type of seizure', b + t(600, H - 24, 'Rise in peak heart rate, beats a minute. Medians with 95% intervals, resampled by person. Exploratory.', 15, c['muted'], a='middle'))
print('figures')
