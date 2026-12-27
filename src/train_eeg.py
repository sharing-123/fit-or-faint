"""python src/train_eeg.py [--seed 1] [--placebo] [--epochs 30]   EEG reader, trained on SeizeIT2 only. Internal-test patients are never loaded here."""
import argparse, glob, json, os, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from model import Block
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
class Net(nn.Module):
    """The same building blocks as the ECG networks, so the page runs both. Two channels plus a mask for each; a missing channel is a row of zeros."""
    def __init__(s, w=48, p=.3):
        super().__init__(); c = [max(16, int(w * k) // 16 * 16) for k in (1, 1, 1.5, 2, 3, 4)]; s.stem = nn.Sequential(nn.Conv1d(4, c[0], 15, 2, 7, bias=False), nn.BatchNorm1d(c[0]), nn.ReLU(inplace=True)); L = []
        for i in range(5): L += [Block(c[i], c[i+1], 2 if i else 1), Block(c[i+1], c[i+1], 1)]
        s.body = nn.Sequential(*L); s.att = nn.Conv1d(c[-1], 1, 1); s.drop = nn.Dropout(p); s.fc = nn.Linear(c[-1] * 3, 1)
    def forward(s, x):
        m = (x.abs().amax(2, keepdim=True) > 0).float().expand(-1, -1, x.shape[2]); h = s.body(s.stem(torch.cat([x / 4, m], 1))); a = torch.softmax(s.att(h), 2); return s.fc(s.drop(torch.cat([h.mean(2), h.amax(2), (h * a).sum(2)], 1)))[:, 0]
def aug(x, r):
    n = len(x); x = x * torch.exp(.35 * torch.randn(n, 1, 1, device=x.device, generator=r)); x = x * (1 - 2 * (torch.rand(n, 2, 1, device=x.device, generator=r) < .5).float()); x = x + torch.randn_like(x) * .25 * torch.rand(n, 1, 1, device=x.device, generator=r) * (x.abs().amax(2, keepdim=True) > 0)
    k = torch.rand(n, device=x.device, generator=r); x[k < .15, 0] = 0; x[(k >= .15) & (k < .3), 1] = 0; return x
@torch.no_grad()
def score(net, x, step=200):
    """x: side x 2 x time. Logit per window, averaged over sides."""
    net.eval(); a = np.arange(0, x.shape[2] - W + 1, step); o = []
    for s in x: t = torch.from_numpy(s).unfold(1, W, step).permute(1, 0, 2); N = len(t); t = torch.cat([t, torch.zeros(-N % 512, 2, W)]); o.append(torch.cat([net(t[i:i+512].to(dev)).cpu() for i in range(0, len(t), 512)]).numpy()[:N])   # one batch size, so the GPU compiles once
    return a, np.mean(o, 0)
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--seed', type=int, default=1); ap.add_argument('--placebo', action='store_true', help='labels shuffled in every batch; the last checkpoint is kept, because choosing the best one would use the true labels'); ap.add_argument('--epochs', type=int, default=21); ap.add_argument('--steps', type=int, default=300); ap.add_argument('--w', type=int, default=48); ap.add_argument('--hard', type=float, default=0, help='share of quiet windows drawn from those the network gets most wrong'); ap.add_argument('--tag', default='eeg'); a = ap.parse_args()
    torch.manual_seed(a.seed); R = np.random.RandomState(a.seed); S = split(); have = lambda g: [p for p in S[g] if os.path.exists(f'data/eeg/{p}.npz')]
    tr, tu = have('train'), have('tune'); X, pos, neg = [], [], []
    L0 = time.time()
    for p in tr:
        for x, sz, k, _ in load(p):
            i = len(X); X.append(x); st, ov = windows(x.shape[2], sz, 100); (pos.append((p, i, st[ov >= .5])) if (ov >= .5).any() else None); neg.append((p, i, st[ov == 0]))
    by = lambda L: {p: [(i, s) for q, i, s in L if q == p and len(s)] for p in tr}; P, N = by(pos), by(neg); pp = [p for p in tr if P[p]]; print('train', len(tr), 'with seizures', len(pp), 'tune', len(tu), f'loaded in {time.time() - L0:.0f}s', flush=True)
    H, quiet = [], {i: s for _, i, s in neg if len(s) > 60}
    def mine():
        """The worst 2% of quiet windows in 60 training pieces drawn at random."""
        for i in R.choice(list(quiet), min(60, len(quiet)), replace=False): at, z = score(net, X[i], 1000); ok = np.isin(at, quiet[i]); at, z = at[ok], z[ok]; H.extend((int(i), int(t)) for t in at[np.argsort(-z)[:max(1, len(z) // 50)]])
        del H[:-2000]
    def batch(n=128):
        out, y = [], []
        for j in range(n):
            q = j % 2
            if not q and H and R.rand() < a.hard: i, t = H[R.randint(len(H))]
            else: p = (pp if q else tr)[R.randint(len(pp if q else tr))]; i, s = (P if q else N)[p][R.randint(len((P if q else N)[p]))]; t = s[R.randint(len(s))]
            x = X[i]; out.append(x[R.randint(len(x)), :, t:t+W]); y.append(q)
        y = np.array(y, np.float32); R.shuffle(y) if a.placebo else None; return torch.from_numpy(np.stack(out)).to(dev), torch.from_numpy(y).to(dev)
    net = Net(a.w).to(dev); op = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=.02); sc = torch.optim.lr_scheduler.OneCycleLR(op, 3e-3, a.epochs * a.steps); g = torch.Generator(device=dev); g.manual_seed(a.seed); V = [(p, load(p)) for p in tu]; best = (-1,); t0 = time.time()
    for e in range(a.epochs):
        net.train(); L = 0; t1 = time.time()
        for _ in range(a.steps):
            x, y = batch()
            with torch.autocast(dev.type, torch.bfloat16): z = net(aug(x, g))
            l = F.binary_cross_entropy_with_logits(z.float(), y * .95 + .025); op.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1); op.step(); sc.step(); L += l.item()
        print(f'epoch {e + 1} loss {L / a.steps:.3f} {(time.time() - t1) / a.steps:.2f}s a step', flush=True)
        if e % 3 != 2: continue
        if a.hard: mine(); net.eval()
        Y, Z = [], []
        for p, q in V:
            for x, sz, k, _ in q: s, z = score(net, x, 500); ov = windows(x.shape[2], sz, 500)[1]; m = (ov >= .5) | (ov == 0); Y.append(ov[m] >= .5); Z.append(z[m])
        Y, Z = np.concatenate(Y), np.concatenate(Z); r = (roc_auc_score(Y, Z), average_precision_score(Y, Z)); print(e + 1, f'loss {L / a.steps:.3f} tune AUROC {r[0]:.4f} AP {r[1]:.4f} {time.time() - t0:.0f}s', flush=True)
        if a.placebo or r[0] > best[0]: best = r; torch.save(dict(sd={k: v.cpu() for k, v in net.state_dict().items()}, w=a.w, tune=r, epoch=e + 1), f"data/runs/{'placebo_' if a.placebo else ''}{a.tag}_s{a.seed}.pt")
    print('best', best, 'params', sum(p.numel() for p in net.parameters()), 'DONE')
