"""python src/placebo_trees.py   Twelve tree models on shuffled labels. Their AUROC on tuning patients should scatter around one half."""
import json, numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score
A, B = (np.load(f'data/runs/feat_{s}.npz') for s in ('train', 'tune')); X, y, p = A['X'], A['y'].astype(int), A['p']; J = json.load(open('data/runs/trees.json')); Xt, yt = B['X'], B['y']; D = lgb.Dataset(X, y, free_raw_data=False, params=dict(max_bin=127)).construct(); O = []
for s in range(12):
    r = np.random.RandomState(100 + s); q = r.permutation(y); w = np.zeros(len(y))
    for u in np.unique(p):
        for c in (0, 1): k = (p == u) & (q == c); w[k] = 1 / max(k.sum(), 25)
    for c in (0, 1): w[q == c] /= w[q == c].sum()
    D.set_label(q); D.set_weight(w * len(y)); O.append(roc_auc_score(yt, lgb.train(dict(objective='binary', verbosity=-1, num_threads=5, seed=s, feature_fraction=.3, bagging_fraction=.6, bagging_freq=1, lambda_l2=20, max_bin=127, **J['setting']), D, 150).predict(Xt, raw_score=True))); print(s, round(O[-1], 3), flush=True)
json.dump(dict(auc=[round(float(v), 4) for v in O], mean=float(np.mean(O)), sd=float(np.std(O, ddof=1)), trees=150), open('results/eeg_placebo_trees.json', 'w'), indent=1); print('mean', np.mean(O).round(3), 'sd', np.std(O, ddof=1).round(3))
