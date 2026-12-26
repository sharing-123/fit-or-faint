"""Why version 1 failed where it did. Uses the scores already saved, nothing is scored again.  python src/why_v1.py -> results/why_v1.json"""
import json, numpy as np
from scipy.ndimage import uniform_filter1d
from sklearn.metrics import roc_auc_score
from labels import load, HEADS
r = {}; X, _, _ = load('code15'); d = np.load('data/runs/scores_code15.npz'); y, z = d['Y'][:, 11], d['12'][:, 11]; x = X / 1000.; w = uniform_filter1d(x, 60, axis=2).std(2).mean(1); q = np.quantile(w, [0, 1/3, 2/3, 1]); q[-1] += 1
r['brazil_by_wander'] = [dict(mv=[round(float(a), 3), round(float(b), 3)], n=int(((w >= a) & (w < b)).sum()), auc=round(roc_auc_score(y[(w >= a) & (w < b)], z[(w >= a) & (w < b)]), 4)) for a, b in zip(q, q[1:])]
d = np.load('data/runs/scores_georgia.npz'); Y, z = d['Y'], d['12'][:, 11]; y = Y[:, 11]; P = Y[:, :8]; k = HEADS.index('long_qt'); o = (P[:, k] == 1) & (np.delete(P, k, 1).sum(1) == 0)
r['georgia_long_qt_alone'] = dict(n=int(o.sum()), auc_with=round(roc_auc_score(y, z), 4), auc_without=round(roc_auc_score(y[~o], z[~o]), 4))
json.dump(r, open('results/why_v1.json', 'w'), indent=1); print(r)
