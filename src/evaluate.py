"""python src/evaluate.py freeze          thresholds, calibration and internal test, from development data only
python src/evaluate.py external NAME   scores one external set once, with the frozen file. NAME: georgia | sph | code15"""
import sys, json, os, glob, hashlib, time, numpy as np, torch, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from labels import load, HEADS, PRIMARY
from model import Net
from train import predict, dev_split, dev, a as opt
V = '2' if opt.v2 else ''; FZ = f"results/frozen{'_v2' if opt.v2 else ''}.json"; Q = '_v2' if opt.v2 else ''
N = HEADS + ['red_flag']; MODES = ('12', 'I', 'II'); sig = lambda z: 1 / (1 + np.exp(-z))
def nets(tag='net'):
    tag += V
    o = []
    for f in sorted(glob.glob(f'data/runs/{tag}_s*.pt')): c = torch.load(f); n = Net(c['w']); n.load_state_dict(c['sd']); o.append(n.to(dev).eval())
    return o
def logits(ns, X, mode): return np.mean([predict(n, X, mode) for n in ns], 0)
def boot(y, s, g=None, B=1000, f=roc_auc_score):
    r = np.random.RandomState(0); n = len(y); v = []
    if g is not None:
        _, gi = np.unique(g, return_inverse=True); od = np.argsort(gi, kind='stable'); st = np.r_[0, np.cumsum(np.bincount(gi))]; G = len(st) - 1
    for _ in range(B):
        ix = r.randint(0, n, n) if g is None else np.concatenate([od[st[k]:st[k+1]] for k in r.randint(0, G, G)])
        if 0 < y[ix].sum() < len(ix): v.append(f(y[ix], s[ix]))
    return [round(float(q), 4) for q in np.quantile(v, [.025, .975])]
def summary(Y, Z, th, m, avail):
    out = {}
    for mode in MODES:
        out[mode] = {}
        for j in avail:
            y, z = Y[:, j], Z[mode][:, j]
            if y.sum() < 10: out[mode][N[j]] = dict(n_pos=int(y.sum())); continue
            t = th[mode][j]; p = z > t; g = m.patient_id.values if m.patient_id.duplicated().any() else None
            d = dict(n_pos=int(y.sum()), auc=round(roc_auc_score(y, z), 4), ap=round(average_precision_score(y, z), 4), sens=round(float(p[y == 1].mean()), 4), spec=round(float((~p[y == 0]).mean()), 4),
                     ppv=round(float(y[p].mean()) if p.any() else 0, 4), npv=round(float(1 - y[~p].mean()), 4))
            if mode == '12' or j == 11: d['ci'] = boot(y, z, g); d['sens_ci'] = boot(y, p, g, f=lambda a, b: b[a == 1].mean()); d['spec_ci'] = boot(y, p, g, f=lambda a, b: 1 - b[a == 0].mean())
            out[mode][N[j]] = d
    return out
def subgroups(y, z, t, m):
    age = m.age.values.astype(float); sx = m.sex.astype(str).values; G = {'women': sx == 'F', 'men': sx == 'M', 'under 40': age < 40, '40 to 64': (age >= 40) & (age < 65), '65 to 79': (age >= 65) & (age < 80), '80 and over': (age >= 80) & (age < 120)}
    return {k: dict(n=int(g.sum()), n_pos=int(y[g].sum()), auc=round(roc_auc_score(y[g], z[g]), 4), ci=boot(y[g], z[g], B=300), sens=round(float((z[g][y[g] == 1] > t).mean()), 4), spec=round(float((z[g][y[g] == 0] <= t).mean()), 4)) for k, g in G.items() if g.sum() > 100 and 9 < y[g].sum() < g.sum()}
def reliab(y, p): b = np.clip((p * 10).astype(int), 0, 9); return [dict(p=round(float(p[b == k].mean()), 4), y=round(float(y[b == k].mean()), 4), n=int((b == k).sum())) for k in range(10) if (b == k).sum() > 20]
def freeze():
    X, Y, S, G = dev_split(); ns = nets(); va, te = np.where(S == 1)[0], np.where(S == 2)[0]; F = dict(th={}, cal={}, files={f: hashlib.sha256(open(f, 'rb').read()).hexdigest() for f in sorted(glob.glob(f'data/runs/net{V}_s*.pt'))}, frozen_at=time.strftime('%Y-%m-%d %H:%M'), rule=f'red flag: {95 if V else 90}% sensitivity on tuning data; single heads: largest Youden index')
    ZV = {k: logits(ns, X[va], k) for k in MODES}
    for k in MODES:
        F['th'][k], F['cal'][k] = [], []
        for j in range(12):
            y, z = Y[va, j], ZV[k][:, j]; c = np.unique(np.quantile(z, np.linspace(0, 1, 2000)))
            F['th'][k].append(float(np.quantile(z[y == 1], .05 if V else .10)) if j == 11 else float(c[np.argmax([(z[y == 1] > q).mean() + (z[y == 0] <= q).mean() for q in c])]))
            l = LogisticRegression(C=1e6).fit(z[:, None], y); F['cal'][k].append([float(l.coef_[0, 0]), float(l.intercept_[0])])
    json.dump(F, open(FZ, 'w'), indent=1); r = {}
    for nm, g in (('ptbxl', 0), ('chapman', 1)):
        ix = te[G[te] == g]; m = pd.DataFrame(dict(patient_id=np.arange(len(ix)))); r[nm] = dict(n=len(ix), res=summary(Y[ix], {k: logits(ns, X[ix], k) for k in MODES}, F['th'], m, range(12)))
    json.dump(r, open(f'results/internal{Q}.json', 'w'), indent=1); print({k: {q: v['res'][q]['red_flag'] for q in MODES} for k, v in r.items()})
def external(name):
    o = f'results/external_{name}{Q}.json'; assert not os.path.exists(o), 'already scored once, see protocol rule 1'
    F = json.load(open(FZ))
    for f, h in F['files'].items(): assert hashlib.sha256(open(f, 'rb').read()).hexdigest() == h, 'weights changed'
    X, Y, m = load(name); Y = np.c_[Y, Y[:, PRIMARY].max(1)]; ns = nets(); av = {'georgia': range(12), 'sph': [j for j in range(12) if j != 7], 'code15': [1, 2, 6, 11], 'code15b': [1, 2, 6, 11], 'cpsc': [1, 2, 5, 6, 11]}[name]
    Z = {k: logits(ns, X, k) for k in MODES}; np.savez_compressed(f'data/runs/scores_{name}{Q}.npz', Y=Y, rec=m.rec.values.astype(str), **Z)
    a, b = F['cal']['12'][11]; p = sig(a * Z['12'][:, 11] + b); y = Y[:, 11]
    r = dict(n=len(Y), patients=int(m.patient_id.nunique()), scored_at=time.strftime('%Y-%m-%d %H:%M'), res=summary(Y, Z, F['th'], m, av), subgroups=subgroups(y, Z['12'][:, 11], F['th']['12'][11], m), brier=round(brier_score_loss(y, p), 4), reliability=reliab(y, p))
    json.dump(r, open(o, 'w'), indent=1); print(name, r['n'], {k: r['res'][k]['red_flag'] for k in MODES}); print({k: (v.get('auc'), v['n_pos']) for k, v in r['res']['12'].items()})
if __name__ == '__main__': freeze() if sys.argv[1] == 'freeze' else external(sys.argv[2])
