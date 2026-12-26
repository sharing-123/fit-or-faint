"""Part B. Is this strip ventricular tachycardia, flutter or fibrillation?  python src/part_b.py develop|external
Learns only from contrasts inside VFDB and MIT-BIH. CUDB and SeizeIT2 are opened once, by 'external'."""
import warnings; warnings.filterwarnings('ignore')
import sys, json, glob, os, numpy as np, torch, wfdb, copy
from scipy.signal import resample_poly
from sklearn.metrics import roc_auc_score, average_precision_score
from model import Net
dev = 'xpu' if torch.xpu.is_available() else 'cpu'; W, ST = 1000, 200
BAD = ('(VT', '(VF', '(VFL', '(VFIB')
def r100(x, fs):
    x = np.nan_to_num(np.asarray(x, np.float32)); return resample_poly(x, 100, int(fs)).astype(np.float32) if fs != 100 else x
def hp(x):                                     # remove baseline wander with a 0.6 s moving mean
    k = 60; c = np.convolve(np.pad(x, k // 2, 'edge'), np.ones(k) / k, 'same')[k//2:-(k//2)]; return x - c[:len(x)]
def windows(x, lab, st=ST):
    x = hp(x); X, Y = [], []
    for i in range(0, len(x) - W + 1, st):
        f = lab[i:i+W]; q = (f == 1).mean()
        if (f < 0).mean() > .1 or .0 < q < .5: continue
        X.append(x[i:i+W]); Y.append(int(q >= .5))
    return X, Y
def cardiac(db):
    X, Y, P = [], [], []
    for h in sorted(glob.glob(f'data/strips/{db}/*.hea')):
        r = h[:-4]; s, m = wfdb.rdsamp(r); a = wfdb.rdann(r, 'atr'); fs = m['fs']; lab = np.zeros(len(s), np.int8)
        if db == 'cudb':
            on = None
            for t, y in zip(a.sample, a.symbol):
                if y == '[': on = t
                if y == ']' and on is not None: lab[on:t] = 1; on = None
            if on is not None: lab[on:] = 1
        else:
            t = [(p, u.strip('\x00').strip()) for p, u in zip(a.sample, a.aux_note) if u.strip('\x00').startswith('(')]
            lab[:t[0][0] if t else 0] = 0
            for (p, u), n in zip(t, [v[0] for v in t[1:]] + [len(s)]): lab[p:n] = 1 if u in BAD else (-1 if u in ('(NOISE', '(HGEA', '(VER') else 0)
        L = lab[np.minimum((np.arange(int(len(s) * 100 / fs)) * fs / 100).astype(int), len(s) - 1)]
        for c in range(s.shape[1] if db != 'cudb' else 1):
            x = r100(s[:, c], fs)[:len(L)]; A, B = windows(x, L[:len(x)]); X += A; Y += B
            P += [f"{db}_{'201' if r[-3:] == '202' and db == 'mitdb' else r[-3:]}"] * len(A)     # MIT 201 and 202 are one person
    return np.array(X, np.float32), np.array(Y), np.array(P)
def noise():
    return [hp(r100(wfdb.rdrecord(f'data/strips/nstdb_ok/{k}').p_signal[:, c], 360)) for k in ('em', 'ma', 'bw') for c in (0, 1)]
NZ = None
def batch(X, train):
    x = torch.from_numpy(X).to(dev)
    if train:
        B = len(x); n = np.stack([NZ[k][i:i+W] for k, i in zip(np.random.choice(6, B, p=[.3,.3,.15,.15,.05,.05]), np.random.randint(0, 170000, B))])
        n = torch.from_numpy(n).to(dev); n = n / (n.std(1, keepdim=True) + 1e-6); u = torch.rand(B, 1, device=dev)
        x = x + n * x.std(1, keepdim=True) * torch.where(u < .5, u * 0, (u - .5) * 4)            # up to twice the ECG's own amplitude
        x = x * torch.sign(torch.rand(B, 1, device=dev) - .3)
    x = x / (x.std(1, keepdim=True) + 1e-3) * .25
    y = torch.zeros(len(x), 12, W, device=dev); y[:, 1] = x; return y
def score(net, X):
    net.eval(); o = []
    with torch.no_grad():
        for i in range(0, len(X), 512): o.append(net(batch(X[i:i+512], False))[:, 0].float().cpu())
    return torch.cat(o).numpy()
def fit(X, Y, P, seed, ep=6):
    torch.manual_seed(seed); np.random.seed(seed); ck = torch.load(f'data/runs/net_s{(seed % 3) + 1}.pt'); net = Net(ck['w']); net.load_state_dict(ck['sd'])
    net.fc = torch.nn.Linear(net.fc.in_features, 1); net.to(dev)
    pos, neg = np.where(Y == 1)[0], np.where(Y == 0)[0]; w = lambda ix: (lambda c: c / c.sum())(np.array([1 / cnt[p] ** .5 for p in P[ix]]))
    cnt = dict(zip(*np.unique(P, return_counts=True))); wp, wn = w(pos), w(neg)
    N = ep * 100; opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=.05); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-4, total_steps=N)
    for i in range(N):
        net.train(); ix = np.r_[np.random.choice(pos, 48, p=wp), np.random.choice(neg, 80, p=wn)]
        l = torch.nn.functional.binary_cross_entropy_with_logits(net(batch(X[ix], True))[:, 0], torch.from_numpy(Y[ix]).float().to(dev) * .96 + .02)
        opt.zero_grad(); l.backward(); opt.step(); sch.step()
    return net
def develop():
    global NZ; NZ = noise(); D = [cardiac(d) for d in ('vfdb', 'mitdb')]; X, Y, P = [np.concatenate(v) for v in zip(*D)]
    print('windows', len(X), 'ventricular', Y.sum(), 'patients', len(set(P)), 'with VA', len(set(P[Y == 1])), flush=True)
    pts = np.array(sorted(set(P))); has = np.array([Y[P == p].any() for p in pts]); rs = np.random.RandomState(7); f = np.zeros(len(pts), int)
    for h in (0, 1): k = np.where(has == h)[0]; rs.shuffle(k); f[k] = np.arange(len(k)) % 5
    F = dict(zip(pts, f)); fo = np.array([F[p] for p in P]); O = np.zeros(len(X))
    for k in range(5): O[fo == k] = score(fit(X[fo != k], Y[fo != k], P[fo != k], k), X[fo == k]); print('fold', k, round(roc_auc_score(Y[fo == k], O[fo == k]), 4), flush=True)
    th = float(np.quantile(O[Y == 0], .99))                                             # fixed here: 99% window specificity in cross-validation
    nets = [fit(X, Y, P, s) for s in range(3)]
    torch.save({'w': 64, 'th': th, 'sd': [{k: v.cpu() for k, v in n.state_dict().items()} for n in nets]}, 'data/runs/part_b.pt')
    r = dict(cv_auc=roc_auc_score(Y, O), cv_ap=average_precision_score(Y, O), threshold=th, sens_at_th=float((O[Y == 1] > th).mean()), windows=len(X), positives=int(Y.sum()), patients=len(pts))
    json.dump(r, open('results/part_b_dev.json', 'w'), indent=1); print(r)
def external():
    o = 'results/part_b_external.json'; assert not os.path.exists(o), 'already scored once'
    c = torch.load('data/runs/part_b.pt'); th = c['th']; ns = []
    for sd in c['sd']: n = Net(c['w']); n.fc = torch.nn.Linear(n.fc.in_features, 1); n.load_state_dict(sd); ns.append(n.to(dev).eval())
    S = lambda X: np.mean([score(n, X) for n in ns], 0)
    X, Y, P = cardiac('cudb'); z = S(X); pt = sorted(set(P[Y == 1])); r = {}
    r['cudb'] = dict(windows=len(X), positives=int(Y.sum()), patients=len(set(P)), auc=float(roc_auc_score(Y, z)), sens=float((z[Y == 1] > th).mean()), spec=float((z[Y == 0] <= th).mean()),
                     patients_with_va=len(pt), patients_detected=int(sum((z[(P == p) & (Y == 1)] > th).any() for p in pt)))
    d = np.load('data/strips/seizeit2_ictal.npz', allow_pickle=False); rows = []
    for j, m in enumerate(json.loads(q) for q in d['meta']):
        fs, on, du = float(m['fs']), float(m['on']), float(m['dur']); x = hp(r100(d[f'x{j}'], fs) * (.001 if m['dim'].lower() in ('uv', '\u00b5v') else 1))
        for tag, a, b in (('ictal', on, on + max(du, 10)), ('before', on - 180, on - 60)):
            W10 = [x[i:i+W] for i in range(max(0, int(a * 100)), int(b * 100) - W + 1, 500) if i + W <= len(x)]
            W10 = [w for w in W10 if w.std() > 1e-4]
            if W10: q = S(np.array(W10, np.float32)); rows.append(dict(j=j, sub=m['sub'], typ=m['typ'], tag=tag, n=len(q), alarms=int((q > th).sum()), run=int(max(np.convolve(q > th, [1, 1, 1], 'valid'), default=0) >= 3) if len(q) >= 3 else 0, mx=float(q.max())))
    import pandas as pd; D = pd.DataFrame(rows); D.to_csv('data/runs/seizeit2_scores.csv', index=False)
    for tag, g in D.groupby('tag'): r['seizeit2_' + tag] = dict(seizures=len(g), patients=int(g['sub'].nunique()), windows=int(g.n.sum()), window_false_alarm=float(g.alarms.sum() / g.n.sum()), any_alarm=float((g.alarms > 0).mean()), sustained_alarm=float(g.run.mean()))
    r['by_type'] = {k: dict(n=len(g), any_alarm=float((g.alarms > 0).mean()), sustained=float(g.run.mean())) for k, g in D[D.tag == 'ictal'].groupby('typ')}
    json.dump(r, open(o, 'w'), indent=1); print(json.dumps(r, indent=1))
if __name__ == '__main__': {'develop': develop, 'external': external}[sys.argv[1]]()
