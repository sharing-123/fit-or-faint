"""How many high-grade AV blocks does the main alarm catch? Uses saved version 2 scores.  -> results/heart_block.json"""
import json, numpy as np
from labels import load
th = json.load(open('results/frozen_v2.json'))['th']['12']; r = {}
SUB = {83: 'code 83', 84: 'code 84', 85: 'code 85', 86: 'code 86', 87: 'code 87', 88: 'code 88'}
for k in ('sph', 'georgia'):
    d = np.load(f'data/runs/scores_{k}_v2.npz'); y = d['Y'][:, 0] == 1; f = d['12'][:, 11] > th[11]; b = d['12'][:, 0] > th[0]
    r[k] = dict(n=int(y.sum()), named=int((y & b).sum()), alarm=int((y & f).sum()), either=int((y & (b | f)).sum()))
    if k == 'sph':
        dx = load(k)[2].dx.astype(str).values
        for c in SUB:
            g = np.array([any(p.split('+')[0].strip() == str(c) for p in s.split(';')) for s in dx]); r[k][str(c)] = [int(g.sum()), int((g & f).sum())]
json.dump(r, open('results/heart_block.json', 'w'), indent=1); print(r)
