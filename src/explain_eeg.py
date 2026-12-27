"""python src/explain_eeg.py   Deletion test of the Shapley explanation, amendment 4. Runs once, after the internal test."""
import os, json, sys, numpy as np, evaluate_eeg as V
from train_eeg import split, load, windows
from features_eeg import full
def drops(x, sz, T, r, K=10, B=20):
    """Per seizure window: fall in tree score after replacing the top K features, and the mean fall for K random ones."""
    ov = windows(x.shape[2], sz, V.STEP)[1]; i = np.where(ov >= .5)[0]; o = []
    if not len(i): return o
    for s in x:
        F = full(s); typical = np.nanmedian(F, 0); X = F[i]; f = lambda Z: np.mean([m.predict(Z[:, c], raw_score=True, num_threads=4) for m, c in T], 0); P = np.zeros(X.shape)
        for m, c in T: P[:, c] += m.predict(X[:, c], pred_contrib=True, num_threads=4)[:, :-1] / len(T)
        z = f(X); there = ~np.isnan(X); P[~there] = -np.inf; top = np.argsort(-P, 1)[:, :K]; Y = X.copy(); np.put_along_axis(Y, top, typical[top], 1); d = z - f(Y); e = np.zeros(len(X))
        for _ in range(B): q = np.argsort(np.where(there, r.random(X.shape), 9), 1)[:, :K]; Y = X.copy(); np.put_along_axis(Y, q, typical[q], 1); e += (z - f(Y)) / B
        o += list(zip(d, e))
    return o
if __name__ == '__main__':
    out = 'results/eeg_explain.json'; assert os.path.exists('results/eeg_internal.json') and not os.path.exists(out); Z = json.load(open(V.FZ)); T = V.members(Z['files'])[1]; r = np.random.RandomState(0); R = {}
    for p in split()['test']:
        q = [w for x, sz, k, u in load(p) if sz for w in drops(x, sz, T, r)]
        if q: R[p] = np.mean(q, 0).tolist() + [len(q)]
    a = np.array([v[:2] for v in R.values()]); g = a[:, 0] - a[:, 1]; b = [g[r.randint(len(g), size=len(g))].mean() for _ in range(2000)]
    s = dict(people=len(R), windows=sum(v[2] for v in R.values()), top=a[:, 0].mean(), random=a[:, 1].mean(), gap=g.mean(), ci=np.quantile(b, [.025, .975]).tolist(), people_with_gap=int((g > 0).sum())); json.dump(s, open(out, 'w'), indent=1); print(s)
