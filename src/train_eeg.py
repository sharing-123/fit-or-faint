"""python src/train_eeg.py [--seed 1] [--placebo] [--epochs 30]   EEG reader, trained on SeizeIT2 only. Internal-test patients are never loaded here."""
import argparse, glob, json, os, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score
W = 1000; dev = torch.device('xpu' if torch.xpu.is_available() else 'cpu')
def split():
    """60% train, 15% tune, 25% test, by patient. Uses the full patient list, so it never depends on what has been downloaded."""
    import pandas as pd; p = np.array(sorted(pd.read_csv('data/strips/seizeit2_events.csv', usecols=['key']).key.str.split('/').str[1].unique())); p = p[np.random.RandomState(2026).permutation(len(p))]; a, b = round(.6 * len(p)), round(.75 * len(p)); return dict(train=p[:a], tune=p[a:b], test=p[b:])
def load(name, both=False):
    """Pieces of one person, each scaled by its own median absolute deviation. Returns [(x: side x 2 x time, seizures, kind)]."""
    d = np.load(f'data/eeg/{name}.npz'); o = []
    for i, m in enumerate(q for q in json.loads(str(d['meta'])) if 'err' not in q):
        x = d[f'x{i}'].astype(np.float32) / 10; u = m['u']; s = np.median(np.abs(x), 1, keepdims=True) * 1.4826; x = np.clip(x / np.maximum(s, 1), -20, 20)
        ears = both or two_ears(name); x = (np.stack([np.stack([x[0], 0 * x[0]]), np.stack([x[1], 0 * x[1]])]) if ears else x.reshape(-1, 2, x.shape[1])); o.append((x, m['sz'], m['k'], u))
    return o
_E = {}
def two_ears(name):
    if not _E: _E.update(json.load(open('data/eeg/two_ears.json')))
    return _E.get(name, False)
def windows(T, sz, step):
    a = np.arange(0, T - W + 1, step); ov = np.zeros(len(a))
    for on, off, _ in sz: ov = np.maximum(ov, np.clip(np.minimum(a + W, off * 100) - np.maximum(a, on * 100), 0, None) / W)
    return a, ov
class B(nn.Module):
    def __init__(s, a, b, k=7, d=1, st=1):
        super().__init__(); s.c = nn.Sequential(nn.Conv1d(a, b, k, st, k // 2 * d, d, bias=False), nn.BatchNorm1d(b), nn.GELU(), nn.Conv1d(b, b, k, 1, k // 2 * d, d, bias=False), nn.BatchNorm1d(b)); s.r = nn.Conv1d(a, b, 1, st, bias=False)
    def forward(s, x): return F.gelu(s.c(x) + s.r(x))
class Net(nn.Module):
    """Small residual network, mean and max over time, so it reads any length of about ten seconds."""
    def __init__(s, w=32, p=.3):
        super().__init__(); s.f = nn.Sequential(nn.Conv1d(2, w, 15, 2, 7, bias=False), nn.BatchNorm1d(w), nn.GELU(), B(w, w, st=2), B(w, 2*w, st=2), B(2*w, 2*w, d=2), B(2*w, 4*w, st=2), B(4*w, 4*w, d=2), B(4*w, 4*w, st=2)); s.o = nn.Sequential(nn.Dropout(p), nn.Linear(8 * w, 1))
    def forward(s, x): h = s.f(x); return s.o(torch.cat([h.mean(2), h.amax(2)], 1))[:, 0]
def aug(x, r):
    n = len(x); x = x * torch.exp(.35 * torch.randn(n, 1, 1, device=x.device, generator=r)); x = x * (1 - 2 * (torch.rand(n, 2, 1, device=x.device, generator=r) < .5).float()); x = x + torch.randn_like(x) * .25 * torch.rand(n, 1, 1, device=x.device, generator=r)
    k = torch.rand(n, device=x.device, generator=r); x[k < .15, 0] = 0; x[(k >= .15) & (k < .3), 1] = 0; return x
@torch.no_grad()
def score(net, x, step=200):
    """x: side x 2 x time. Logit per window, averaged over sides."""
    net.eval(); a = np.arange(0, x.shape[2] - W + 1, step); o = []
    for s in x: t = torch.from_numpy(s).unfold(1, W, step).permute(1, 0, 2); N = len(t); t = torch.cat([t, torch.zeros(-N % 512, 2, W)]); o.append(torch.cat([net(t[i:i+512].to(dev)).cpu() for i in range(0, len(t), 512)]).numpy()[:N])   # one batch size, so the GPU compiles once
    return a, np.mean(o, 0)
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--seed', type=int, default=1); ap.add_argument('--placebo', action='store_true'); ap.add_argument('--epochs', type=int, default=30); ap.add_argument('--steps', type=int, default=400); ap.add_argument('--w', type=int, default=32); ap.add_argument('--tag', default='eeg'); a = ap.parse_args()
    torch.manual_seed(a.seed); R = np.random.RandomState(a.seed); S = split(); have = lambda g: [p for p in S[g] if os.path.exists(f'data/eeg/{p}.npz')]
    tr, tu = have('train'), have('tune'); X, pos, neg = [], [], []
    L0 = time.time()
    for p in tr:
        for x, sz, k, _ in load(p):
            i = len(X); X.append(x); st, ov = windows(x.shape[2], sz, 100); (pos.append((p, i, st[ov >= .5])) if (ov >= .5).any() else None); neg.append((p, i, st[ov == 0]))
    by = lambda L: {p: [(i, s) for q, i, s in L if q == p and len(s)] for p in tr}; P, N = by(pos), by(neg); pp = [p for p in tr if P[p]]; print('train', len(tr), 'with seizures', len(pp), 'tune', len(tu), f'loaded in {time.time() - L0:.0f}s', flush=True)
    def batch(n=128):
        out, y = [], []
        for j in range(n):
            q = j % 2; p = (pp if q else tr)[R.randint(len(pp if q else tr))]; i, s = (P if q else N)[p][R.randint(len((P if q else N)[p]))]; t = s[R.randint(len(s))]; x = X[i]; out.append(x[R.randint(len(x)), :, t:t+W]); y.append(q)
        y = np.array(y, np.float32); R.shuffle(y) if a.placebo else None; return torch.from_numpy(np.stack(out)).to(dev), torch.from_numpy(y).to(dev)
    net = Net(a.w).to(dev); op = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=.02); sc = torch.optim.lr_scheduler.OneCycleLR(op, 3e-3, a.epochs * a.steps); g = torch.Generator(device=dev); g.manual_seed(a.seed); V = [(p, load(p)) for p in tu]; best = (-1,); t0 = time.time()
    for e in range(a.epochs):
        net.train(); L = 0
        for _ in range(a.steps): x, y = batch(); l = F.binary_cross_entropy_with_logits(net(aug(x, g)), y * .95 + .025); op.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1); op.step(); sc.step(); L += l.item()
        if e % 3 != 2: continue
        Y, Z = [], []
        for p, q in V:
            for x, sz, k, _ in q: s, z = score(net, x); ov = windows(x.shape[2], sz, 200)[1]; m = (ov >= .5) | (ov == 0); Y.append(ov[m] >= .5); Z.append(z[m])
        Y, Z = np.concatenate(Y), np.concatenate(Z); r = (roc_auc_score(Y, Z), average_precision_score(Y, Z)); print(e + 1, f'loss {L / a.steps:.3f} tune AUROC {r[0]:.4f} AP {r[1]:.4f} {time.time() - t0:.0f}s', flush=True)
        if r[0] > best[0]: best = r; torch.save(dict(sd={k: v.cpu() for k, v in net.state_dict().items()}, w=a.w, tune=r, epoch=e + 1), f"data/runs/{'placebo_' if a.placebo else ''}{a.tag}_s{a.seed}.pt")
    print('best', best, 'params', sum(p.numel() for p in net.parameters()), 'DONE')
