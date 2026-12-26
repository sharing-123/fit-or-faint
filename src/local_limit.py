"""python src/local_limit.py   Post hoc, from saved version 2 scores: what if each site set its own alarm limit? No network is run or changed.
Half of a site's labelled ECGs set the limit (88% sensitivity), the other half test it, over 200 random splits."""
import json, numpy as np
AIM, B = .88, 200; F = json.load(open('results/frozen_v2.json'))['th']['12'][11]; r = {}
for s in ('code15b', 'cpsc', 'georgia', 'sph'):
    d = np.load(f'data/runs/scores_{s}_v2.npz'); y, z = d['Y'][:, 11] == 1, d['12'][:, 11]; n = len(y); R = []
    for k in range(B):
        i = np.random.RandomState(k).permutation(n); a, b = i[:n // 2], i[n // 2:]; t = np.quantile(z[a][y[a]], 1 - AIM); R.append(((z[b][y[b]] > t).mean(), (z[b][~y[b]] <= t).mean()))
    R = np.array(R); q = lambda j: [round(float(v), 4) for v in np.quantile(R[:, j], [.025, .975])]
    r[s] = dict(n_set=n // 2, frozen=dict(sens=round(float((z[y] > F).mean()), 4), spec=round(float((z[~y] <= F).mean()), 4)), sens=round(float(R[:, 0].mean()), 4), spec=round(float(R[:, 1].mean()), 4), sens_range=q(0), spec_range=q(1))
json.dump(dict(aim=AIM, splits=B, post_hoc=True, sites=r), open('results/local_limit.json', 'w'), indent=1); print(json.dumps(r))
