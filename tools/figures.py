"""README figures from docs/evidence.json, once for each GitHub theme."""
import json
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
print('figures')
