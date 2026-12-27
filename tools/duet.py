"""Brain and heart of the same real seizure, for the page. One seizure per type: the one whose heart-rate rise is nearest that type's median, training patients only."""
import sys, json, os, base64, numpy as np, pandas as pd; sys.path.insert(0, 'src')
from part_b import r100, hp
from seizure_hr import rate
from train_eeg import split, two_ears
R = pd.read_csv('data/runs/brain_to_heart.csv'); ev = pd.read_csv('data/strips/seizeit2_events.csv', low_memory=False); sz = ev[ev.eventType.str.startswith('sz', na=False)].reset_index(drop=True); d = np.load('data/strips/seizeit2_ictal.npz'); M = [json.loads(q) for q in d['meta']]; tr = set(split()['train']); B = json.load(open('results/brain_to_heart.json'))['type']
F = [('focal to bilateral', 'f2b', 'Spreads to both sides'), ('hyperkinetic', 'hyperkinetic', 'Large movements'), ('automatisms', 'automatisms', 'Automatisms'), ('no motor signs', '_nm', 'No motor signs')]; A, Z = 30, 90; b64 = lambda a, k: base64.b64encode(np.clip(np.round(a * k), -32000, 32000).astype('<i2').tobytes()).decode()
def eeg(m):
    e = sz.loc[int(m['i'])]; f = f"data/eeg/{m['sub']}.npz"
    if not os.path.exists(f) or two_ears(m['sub']): return None
    q = np.load(f); u = e.key.split('/')[-1].replace('_events.tsv', '_eeg.edf')
    for i, p in enumerate(x for x in json.loads(str(q['meta'])) if 'err' not in x):
        a = int(round((e.onset - p['t0'] - A) * 100))
        if p['u'] == u and a >= 0 and a + (A + Z) * 100 <= p['n'][1]: return q[f'x{i}'][:, a:a + (A + Z) * 100] / 10
O = []
for name, key, title in F:
    g = R[R['sub'].isin(tr) & R.typ.str.contains(key) & R.rise.notna() & R.dur.between(20, 85)].copy(); 
    if key == 'automatisms': g = g[~g.typ.str.contains('hyperkinetic|f2b')]
    g['gap'] = (g.rise - B[name]['rise'][0]).abs()
    for r in g.sort_values('gap').itertuples():
        m = M[int(r.j)]; x = hp(r100(d[f'x{int(r.j)}'], float(m['fs']))); on = int(float(m['on']) * 100); w = x[on - A * 100:on + Z * 100]; e = eeg(m)
        if e is None or len(w) < (A + Z) * 100 or e.std(1).min() < 3 or e.std(1).max() > 250: continue
        t = np.arange(-A, Z + 1, 2); h = [rate(x[on + int((k - 5) * 100):on + int((k + 5) * 100)]) for k in t]
        if np.isfinite(h).mean() < .9: continue
        h = pd.Series(h).interpolate(limit_direction='both').rolling(3, center=True, min_periods=1).median()
        O.append(dict(id=key.strip('_'), title=title, sub=m['sub'], dur=float(r.dur), base=round(float(r.base)), peak=round(float(r.peak)), rise=round(float(r.rise)), typical=round(B[name]["rise"][0]), t=t.tolist(), hr=h.round(1).tolist(), eeg=b64(e, 10), ecg=b64(w / max(np.quantile(np.abs(w), .999), 1e-6), 10000))); print(name, m['sub'], 'dur', r.dur, 'naik', round(r.rise, 1), 'median', B[name]['rise'][0], 'sd EEG', e.std(1).round()); break
    else: print(name, 'belum ada calon')
json.dump(dict(before=A, after=Z, fs=100, items=O), open('docs/duet.json', 'w')); print(os.path.getsize('docs/duet.json') // 1000, 'kB')
