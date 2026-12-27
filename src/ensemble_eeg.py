"""python src/ensemble_eeg.py cache <weights...> | blend   Tuning patients only. cache stores each member's score for every window; blend compares mixtures."""
import sys, os, json, numpy as np, itertools
import evaluate_eeg as V
from train_eeg import split
C = 'data/runs/tune_scores'
def pieces():
    from train_eeg import load, windows
    return [(p, x, sz, k, u) for p in split()['tune'] for x, sz, k, u in load(p)]
if __name__ == '__main__':
    os.makedirs(C, exist_ok=True); D = pieces()
    if sys.argv[1] == 'cache':
        for f in sys.argv[2:]:
            o = f'{C}/{os.path.basename(f)}.npz'
            if os.path.exists(o): continue
            if f.endswith('.txt'):
                import lightgbm as lgb; from features_eeg import full; m = lgb.Booster(model_file=f); cols = json.load(open(f.replace('.txt', '.json')))['cols']; Z = [np.mean([m.predict(full(s)[:, cols], raw_score=True, num_threads=4) for s in x], 0) for _, x, *_ in D]
            else: n = V.nets([f])[0]; Z = [V.score(n, x, V.STEP)[1] for _, x, *_ in D]
            np.savez(o, *Z); print(os.path.basename(f), 'saved', flush=True)
    else:
        from train_eeg import windows
        M = {f[:-4]: [z for z in (lambda q: [q[f'arr_{i}'] for i in range(len(D))])(np.load(f'{C}/{f}'))] for f in sorted(os.listdir(C)) if 'placebo' not in f}; print(list(M))
        rows = lambda Z: [dict(p=p, k=k, u=u, z=z, ov=windows(x.shape[2], sz, V.STEP)[1], sz=sz, h=x.shape[2] / 360000) for (p, x, sz, k, u), z in zip(D, Z)]
        def show(name, Z):
            R = rows(Z)
            for V.CENTER, k in itertools.product((0, .5), (1, 9, 15, 21)):
                th = V.limit(R, k); Y, z, P = V.flat(R, k); per = [V.roc_auc_score(Y[P == p], z[P == p]) for p in np.unique(P) if 0 < Y[P == p].sum() < (P == p).sum()]; s = V.caught(R, k, th); print(f'{name:26s} center {V.CENTER} smooth {k} AUROC {V.roc_auc_score(Y, z):.4f} AP {V.average_precision_score(Y, z):.3f} person {np.median(per):.4f} caught {np.mean([x[2] for x in s]):.3f} at {V.false_rate(R, k, th):.2f}/h', flush=True)
        tr = [m for m in M if m.startswith('trees')]; nn = [m for m in M if m not in tr]; avg = lambda L: [np.mean(q, 0) for q in zip(*(M[m] for m in L))]
        for m in M: show(m, M[m])
        if tr and nn:
            for w in (.3, .4, .5, .6, .7): show(f'trees {w} nets {1 - w:.2f}', [w * a + (1 - w) * b for a, b in zip(avg(tr), avg(nn))])
