"""python src/train_trees_seeds.py   More members with the setting that tuning patients chose: new seeds, plus a round trained harder on the quiet windows the first round got most wrong."""
import json, sys, numpy as np, lightgbm as lgb
sys.argv = sys.argv[:1]
A, B = (np.load(f'data/runs/feat_{s}.npz') for s in ('train', 'tune')); X, y, p = A['X'], A['y'].astype(int), A['p']; J = json.load(open('data/runs/trees.json')); C = J['cols']
from sklearn.metrics import roc_auc_score
w = np.zeros(len(y))
for q in np.unique(p):
    for c in (0, 1): k = (p == q) & (y == c); w[k] = 1 / max(k.sum(), 25)
def norm(w):
    w = w.copy()
    for c in (0, 1): w[y == c] /= w[y == c].sum()
    return w * len(y)
P = lambda s: dict(objective='binary', verbosity=-1, num_threads=5, seed=s, feature_fraction=.3, bagging_fraction=.6, bagging_freq=1, lambda_l2=20, max_bin=127, **J['setting'])
def save(m, n): z = m.predict(B['X'][:, C], raw_score=True); a = roc_auc_score(B['y'], z); m.save_model(f'data/runs/{n}.txt'); json.dump(dict(cols=C, setting=J['setting'], trees=J['trees'], tune=a), open(f'data/runs/{n}.json', 'w')); print(n, round(a, 4), flush=True)
for s in (2, 3): save(lgb.train(P(s), lgb.Dataset(X[:, C], y, weight=norm(w)), J['trees']), f'trees_s{s}')
ps = np.random.RandomState(5).permutation(np.unique(p)); z = np.zeros(len(y))          # errors are measured on people the helper model did not see
for f in np.array_split(ps, 4): k = np.isin(p, f); z[k] = lgb.train(P(9), lgb.Dataset(X[~k][:, C], y[~k], weight=norm(w)[~k]), 150).predict(X[k][:, C], raw_score=True)
print('held-out training AUROC', round(roc_auc_score(y, z), 4), flush=True); h = w.copy(); q = y == 0; h[q] *= 1 + 3 * (z[q] > np.quantile(z[q], .9))
for s in (4, 5): save(lgb.train(P(s), lgb.Dataset(X[:, C], y, weight=norm(h)), J['trees']), f'trees_h{s}')
print('DONE')
