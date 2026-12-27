"""python src/train_trees.py [placebo]   Boosted trees on signal features. Settings are compared on tuning patients only."""
import sys, json, time, numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score
A, B = (np.load(f'data/runs/feat_{s}.npz') for s in ('train', 'tune')); X, y, p = A['X'], A['y'].astype(int), A['p']; Xt, yt, pt = B['X'], B['y'].astype(int), B['p']; placebo = 'placebo' in sys.argv
n = {q: (p == q) for q in np.unique(p)}; w = np.zeros(len(y))
for q, m in n.items():                                            # every person counts the same, on each side
    for c in (0, 1): k = m & (y == c); w[k] = 1 / max(k.sum(), 25)
for c in (0, 1): w[y == c] /= w[y == c].sum()
w *= len(y); R = np.random.RandomState(1)
if placebo: y = R.permutation(y)
def per(z): return float(np.median([roc_auc_score(yt[pt == q], z[pt == q]) for q in np.unique(pt) if 0 < yt[pt == q].sum() < (pt == q).sum()]))
G = [dict(num_leaves=15, min_data_in_leaf=400, learning_rate=.04), dict(num_leaves=31, min_data_in_leaf=800, learning_rate=.03), dict(num_leaves=7, min_data_in_leaf=400, learning_rate=.06), dict(num_leaves=15, min_data_in_leaf=2000, learning_rate=.04)]
rel = np.arange(35, X.shape[1]); best = None
for i, g in enumerate(G[:1] if placebo else G):
    for nm, cols in (('all', np.arange(X.shape[1])), ('relative', rel)):
        t = time.time(); m = lgb.train(dict(objective='binary', verbosity=-1, num_threads=6, seed=1, feature_fraction=.3, bagging_fraction=.6, bagging_freq=1, lambda_l2=20, max_bin=127, **g), lgb.Dataset(X[:, cols], y, weight=w), 500)
        for T in (100, 200, 350, 500):
            z = m.predict(Xt[:, cols], num_iteration=T, raw_score=True); a = roc_auc_score(yt, z); print(i, nm, T, f'AUROC {a:.4f} AP {average_precision_score(yt, z):.4f} median person {per(z):.4f} {time.time() - t:.0f}s', flush=True)
            if best is None or a > best[0]: best = (a, i, nm, T); m.save_model(f"data/runs/{'placebo_' if placebo else ''}trees.txt", num_iteration=T); json.dump(dict(cols=cols.tolist(), setting=g, trees=T, tune=a), open(f"data/runs/{'placebo_' if placebo else ''}trees.json", 'w'))
print('best', best)
