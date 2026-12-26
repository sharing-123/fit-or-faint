"""Heart rate before and during every SeizeIT2 seizure. Median over 10 s windows, beats from the same slope rule as the app."""
import json, numpy as np, pandas as pd
from part_b import r100, hp
def rate(x):
    n = len(x); d = np.zeros(n); d[2:-2] = np.abs(x[4:] - x[:-4]); s = np.convolve(d, np.ones(9), 'same'); hi, lo = np.quantile(s, .97), np.median(s); th = lo + (hi - lo) * .4; b = []
    for i in range(1, n - 1):
        if s[i] > th and s[i] >= s[i-1] and s[i] > s[i+1]:
            if b and i - b[-1] < 25: b[-1] = i if s[i] > s[b[-1]] else b[-1]
            else: b.append(i)
    if len(b) < 5: return np.nan
    q = np.diff(b); m = np.median(q); return 6000 / m if np.mean(np.abs(q - m) < .2 * m) > .7 else np.nan   # irregular detection is treated as unreadable
if __name__ == '__main__':
    d = np.load('data/strips/seizeit2_ictal.npz'); R = []
    for j, m in enumerate(json.loads(q) for q in d['meta']):
        fs, on, du = float(m['fs']), float(m['on']), float(m['dur']); x = hp(r100(d[f'x{j}'], fs)); f = lambda a, b: [rate(x[int(t*100):int(t*100)+1000]) for t in np.arange(max(0, a), b - 9.9, 5) if t * 100 + 1000 <= len(x)]
        a, b = f(on - 180, on - 60), f(on, on + max(du, 10) + 20); R.append(dict(j=j, sub=m['sub'], typ=m['typ'], dur=du, before=np.nanmedian(a) if np.isfinite(a).any() else np.nan, peak=np.nanmax(b) if np.isfinite(b).any() else np.nan))
    R = pd.DataFrame(R); R.to_csv('data/runs/seizure_hr.csv', index=False); ok = R.dropna(); D = ok.peak - ok.before
    print('seizures', len(R), 'subjects', R['sub'].nunique(), 'readable', len(ok), 'before', ok.before.median().round(1), 'peak', ok.peak.median().round(1), 'median rise', D.median().round(1), 'peak>100:', (ok.peak > 100).mean().round(3), 'rise>=10:', (D >= 10).mean().round(3)); print(R.typ.value_counts().head(12).to_string())
