"""python src/train.py --seed 1 [--shuffle]   trains one network on PTB-XL + Chapman-Ningbo. External sets are never opened here."""
import argparse, os, time, json, numpy as np, torch, copy
from sklearn.metrics import roc_auc_score
from labels import load, HEADS, PRIMARY
from model import Net
from clean import clean
p = argparse.ArgumentParser(); A = p.add_argument
A('--seed', type=int, default=1); A('--w', type=int, default=64); A('--ep', type=int, default=16); A('--bs', type=int, default=192); A('--shuffle', action='store_true'); A('--n', type=int, default=0); A('--v2', action='store_true')
a = p.parse_known_args()[0]; dev = 'xpu' if torch.xpu.is_available() else 'cpu'
torch.manual_seed(a.seed); np.random.seed(a.seed); tag = f"{'placebo' if a.shuffle else 'net'}{'2' if a.v2 else ''}_s{a.seed}"; os.makedirs('data/runs', exist_ok=True)

def dev_split():
    Xs, Ys, S, G = [], [], [], []
    for k, n in enumerate(('ptbxl', 'chapman')):
        X, Y, m = load(n)
        if n == 'ptbxl': s = np.where(m.strat_fold <= 8, 0, np.where(m.strat_fold == 9, 1, 2))
        else: u = np.random.RandomState(20261226).rand(len(m)); s = np.where(u < .8, 0, np.where(u < .9, 1, 2))
        Xs.append(X); Ys.append(Y); S.append(s); G.append(np.full(len(s), k))
    X, Y, S, G = map(np.concatenate, (Xs, Ys, S, G)); return X, np.c_[Y, Y[:, PRIMARY].max(1)], S, G

def leads(x, mode):
    if mode == '12': return x
    y = torch.zeros_like(x); i = {'I': 0, 'II': 1}[mode]; y[:, i] = x[:, i]; return y

def augment(x):
    B = x.shape[0]; d = x.device
    x = torch.roll(x, int(torch.randint(0, 1000, (1,))), 2) if torch.rand(1) < .3 else x
    x = x * (1 + .1 * torch.randn(B, 1, 1, device=d))
    t = torch.arange(1000, device=d) / 100
    x = x + .08 * torch.randn(B, 12, 1, device=d) * torch.sin(6.283 * (torch.rand(B, 1, 1, device=d) * .5 * t + torch.rand(B, 12, 1, device=d)))
    x = x + torch.randn_like(x) * .03 * torch.rand(B, 1, 1, device=d) ** 2
    return drop(x)

def drop(x):
    B, d = x.shape[0], x.device; u = torch.rand(B, device=d); M = torch.ones(B, 12, device=d)
    M[(u < .15)] = 0; M[(u < .15), 0] = 1                        # lead I only, as on a watch or phone device
    k = (u >= .15) & (u < .33); M[k] = 0; M[k, 1] = 1             # lead II only, as on a monitor strip
    k = (u >= .33) & (u < .42); M[k, 6:] = 0                      # six limb leads
    k = (u >= .42) & (u < .60); M[k] = (torch.rand(int(k.sum()), 12, device=d) > .3).float()
    return x * M.unsqueeze(2)

def rough(x):
    """Version 2: the ECG as a tired machine in a moving ambulance would record it, then cleaned the way every input is."""
    global NZ
    if NZ is None:
        from part_b import noise; NZ = [q / q.std() for q in noise()]
    B, d = x.shape[0], x.device; r = lambda *s: torch.rand(*s, device=d); g = lambda *s: torch.randn(*s, device=d)
    if torch.rand(1) < .3: x = torch.roll(x, int(torch.randint(0, 1000, (1,))), 2)
    x = x * torch.exp(.3 * g(B, 1, 1)); t = torch.arange(1000, device=d) / 100; bad = (r(B, 1, 1) < .5).float()
    for _ in range(2): x = x + bad * .5 * r(B, 1, 1) * g(B, 12, 1) * torch.sin(6.283 * ((.05 + .6 * r(B, 1, 1)) * t + r(B, 12, 1)))
    x = x + bad * .5 * g(B, 12, 1); k = (r(B) < .35).nonzero()[:, 0].cpu().numpy()
    if len(k):
        o = np.stack([NZ[c][i:i+1000] for c, i in zip(np.random.randint(0, 6, len(k) * 12), np.random.randint(0, 170000, len(k) * 12))]).reshape(len(k), 12, 1000)
        x[k] = x[k] + torch.from_numpy(o.astype(np.float32)).to(d) * .15 * r(len(k), 1, 1) ** 2 * r(len(k), 12, 1)
    x = x + g(*x.shape) * .03 * r(B, 1, 1) ** 2
    if torch.rand(1) < .35: x[:, :, int(np.random.choice([500, 600, 700, 730, 800, 900])):] = 0
    return drop(clean(x))
NZ = None

def predict(net, X, mode, bs=512):
    net.eval(); o = []
    with torch.no_grad():
        for i in range(0, len(X), bs): x = torch.from_numpy(X[i:i+bs]).to(dev).float() / 1000; o.append(net(leads(clean(x) if a.v2 else x, mode)).float().cpu())
    return torch.cat(o).numpy()

if __name__ == '__main__':
    X, Y, S, G = dev_split(); tr = np.where(S == 0)[0]
    if a.n: tr = np.random.permutation(tr)[:a.n]
    Yt = Y.copy()
    if a.shuffle: Yt[tr] = Y[np.random.permutation(tr)]
    print(tag, dev, 'train', len(tr), 'val', (S==1).sum(), 'test', (S==2).sum(), dict(zip(HEADS + ['red_flag'], Y[tr].sum(0).astype(int).tolist())), flush=True)
    net = Net(a.w).to(dev); ema = copy.deepcopy(net); print('params', sum(q.numel() for q in net.parameters()))
    pw = torch.tensor(((1 - Yt[tr].mean(0)) / Yt[tr].mean(0).clip(1e-4)).clip(1, 400) ** .5, device=dev).float()
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.02); st = len(tr) // a.bs
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=st * a.ep, pct_start=.15)
    va = np.where(S == 1)[0]; best = 0; t0 = time.time()
    for e in range(a.ep):
        net.train(); pm = np.random.permutation(tr); L = 0
        for i in range(st):
            ix = np.sort(pm[i*a.bs:(i+1)*a.bs]); x = torch.from_numpy(X[ix]).to(dev, non_blocking=True).float() / 1000; y = torch.from_numpy(Yt[ix]).to(dev)
            l = torch.nn.functional.binary_cross_entropy_with_logits(net((rough if a.v2 else augment)(x)), y * .98 + .01, pos_weight=pw)
            opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 2.); opt.step(); sch.step()
            with torch.no_grad():
                d = min(.998, (e*st+i+1) / (e*st+i+20))
                for q, r in zip(ema.state_dict().values(), net.state_dict().values()): q.copy_(q * d + r * (1 - d)) if q.dtype.is_floating_point else q.copy_(r)
            if i % 50 == 0: L = l.item()
            if e == 0 and i == 60: print('s/step', round((time.time() - t0) / 61, 3), 'steps', st, flush=True)
        P = predict(ema, X[va], '12'); P1 = predict(ema, X[va], 'II')
        r = [roc_auc_score(Y[va, j], P[:, j]) if Y[va, j].any() else np.nan for j in range(12)]
        print(e, round(L, 4), 'red-flag 12L %.4f  II %.4f' % (r[11], roc_auc_score(Y[va, 11], P1[:, 11])), 'mean head %.4f' % np.nanmean(r[:11]), round(time.time() - t0), 's', flush=True)
        torch.save({'w': a.w, 'sd': {k: v.cpu() for k, v in ema.state_dict().items()}}, f'data/runs/{tag}.pt')
    json.dump({'val_auc': dict(zip(HEADS + ['red_flag'], r))}, open(f'data/runs/{tag}.json', 'w'), indent=1); print('DONE')
