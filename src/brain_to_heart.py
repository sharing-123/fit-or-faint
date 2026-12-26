"""Exploratory. How seizures drive the heart in SeizeIT2: size, timing, seizure type, side of the brain, sleep or wake. Patients are resampled, not seizures."""
import json, numpy as np, pandas as pd
from part_b import r100, hp
from seizure_hr import rate
ev = pd.read_csv('data/strips/seizeit2_events.csv'); sz = ev[ev.eventType.str.startswith('sz', na=False)].reset_index(drop=True)
d = np.load('data/strips/seizeit2_ictal.npz'); T = np.arange(-120, 121, 5); rows, C = [], []
for j, m in enumerate(json.loads(q) for q in d['meta']):
    fs, on, du = float(m['fs']), float(m['on']), float(m['dur']); x = hp(r100(d[f'x{j}'], fs)); g = lambda t: rate(x[int((on+t)*100):int((on+t)*100)+1000]) if on + t >= 0 and int((on+t)*100) + 1000 <= len(x) else np.nan
    h = np.array([g(t - 5) for t in T]); L = max(20, min(du, 120)); K = np.arange(0, L, 5); ic, pre = [g(t) for t in K], [g(t - L - 60) for t in K]; e = sz.loc[int(m['i'])]
    b = np.nanmedian(h[T < -30]) if np.isfinite(h[T < -30]).sum() > 5 else np.nan
    rows.append(dict(j=j, sub=m['sub'], typ=m['typ'], side=e.lateralization, loc=e.localization, vig=e.vigilance, dur=du, base=b, peak=np.nanmax(ic) if np.isfinite(ic).any() else np.nan, ctrl=np.nanmax(pre) if np.isfinite(pre).any() else np.nan)); C.append(h - b)
R = pd.DataFrame(rows); C = np.array(C); R['rise'] = R.peak - R.base; R['ctrl_rise'] = R.ctrl - R.base; ok = R.dropna(subset=['rise', 'ctrl_rise']); rs = np.random.RandomState(0)
def cb(df, f, B=1000):
    G = {k: v for k, v in df.groupby('sub')}; k = list(G); v = []
    for _ in range(B):
        q = pd.concat([G[i] for i in rs.choice(k, len(k))])
        try: v.append(f(q))
        except Exception: pass
    return [round(float(f(df)), 3), *[round(float(q), 3) for q in np.nanquantile(v, [.025, .975])]]
o = dict(n=len(ok), patients=int(ok['sub'].nunique()), rise=cb(ok, lambda q: q.rise.median()), control_rise=cb(ok, lambda q: q.ctrl_rise.median()), rise10=cb(ok, lambda q: (q.rise >= 10).mean()), control10=cb(ok, lambda q: (q.ctrl_rise >= 10).mean()))
c = C[ok.index]; o['curve'] = dict(t=T.tolist(), med=np.nanmedian(c, 0).round(1).tolist(), q1=np.nanquantile(c, .25, 0).round(1).tolist(), q3=np.nanquantile(c, .75, 0).round(1).tolist())
s = ok[ok.side.isin(['left', 'right'])]; print('sides', ok.side.value_counts().to_dict(), 'vig', ok.vig.value_counts().to_dict())
o['side'] = {k: dict(n=int((s.side == k).sum()), patients=int(s[s.side == k]['sub'].nunique()), rise=cb(s[s.side == k], lambda q: q.rise.median())) for k in ('left', 'right')}; o['side_difference_right_minus_left'] = cb(s, lambda q: q[q.side == 'right'].rise.median() - q[q.side == 'left'].rise.median())
o['vigilance'] = {str(k): dict(n=len(g), rise=cb(g, lambda q: q.rise.median())) for k, g in ok.groupby('vig') if len(g) > 40}
fam = lambda t: 'focal to bilateral' if 'f2b' in t else 'hyperkinetic' if 'hyperkinetic' in t else 'automatisms' if 'automatisms' in t else 'no motor signs' if '_nm' in t else 'other'
o['type'] = {k: dict(n=len(g), patients=int(g['sub'].nunique()), rise=cb(g, lambda q: q.rise.median())) for k, g in ok.groupby(ok.typ.map(fam))}
json.dump(o, open('results/brain_to_heart.json', 'w'), indent=1); R.to_csv('data/runs/brain_to_heart.csv', index=False); print({k: v for k, v in o.items() if k != 'curve'}); print(list(zip(o['curve']['t'][16:40:2], o['curve']['med'][16:40:2])))
