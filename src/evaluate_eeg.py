"""python src/evaluate_eeg.py tune | freeze | internal | siena | chb | helsinki
tune compares choices on tuning patients. freeze writes weights hashes and the limit. Each test set is scored once, with the frozen file."""
import sys, json, os, glob, hashlib, time, numpy as np, torch
from sklearn.metrics import roc_auc_score, average_precision_score
from train_eeg import Net, load, score, windows, split, dev
FZ = 'results/frozen_eeg.json'; STEP = 200; sha = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest()
def nets(files):
    o = []
    for f in files: c = torch.load(f, map_location='cpu'); n = Net(c['w']); n.load_state_dict(c['sd']); o.append(n.to(dev).eval())
    return o
def members(files):
    """Networks (.pt) and boosted trees (.txt, with their column list in .json). Frozen files may include the .json."""
    import lightgbm as lgb; t = [f for f in files if f.endswith('.txt')]; return nets([f for f in files if f.endswith('.pt')]), [(lgb.Booster(model_file=f), json.load(open(f[:-4] + '.json'))['cols']) for f in t]
def mix(x, M, w):
    """Trees get weight w, networks 1 - w; each kind is averaged first. x: stretches (S, 2, T)."""
    N, T = M; o = 0
    if N and w < 1: o = o + (1 - w) * np.mean([score(n, x, STEP)[1] for n in N], 0)
    if T and w > 0:
        from features_eeg import full; X = [full(s) for s in x]; o = o + w * np.mean([[m.predict(f[:, c], raw_score=True, num_threads=4) for f in X] for m, c in T], (0, 1))
    return o
CENTER = 0
def smooth(z, k):
    """Moving mean over k windows. With CENTER the middle value of the whole piece is taken off first, times CENTER, so each person is compared with themselves."""
    z = z - CENTER * np.median(z); return z if k == 1 else np.convolve(np.pad(z, k // 2, mode='edge'), np.ones(k) / k, 'valid')
def run(names, M, w):
    """One row per piece: person, kind, ensemble logits, overlap with a seizure, seizures, hours."""
    R = []
    for p in names:
        for x, sz, k, u in load(p): z = mix(x, M, w); R.append(dict(p=p, k=k, u=u, z=z, ov=windows(x.shape[2], sz, STEP)[1], sz=sz, h=x.shape[2] / 360000))
    return R
def alarms(z, th): a = z > th; a = a[1:] & a[:-1]; i = np.where(a)[0] + 1; return i[np.r_[True, np.diff(i) > 15]] if len(i) else i     # two windows in a row; alarms within 30 seconds are one
def flat(R, k):
    Y, Z, P = [], [], []
    for r in R: z = smooth(r['z'], k); m = (r['ov'] >= .5) | (r['ov'] == 0); Y.append(r['ov'][m] >= .5); Z.append(z[m]); P += [r['p']] * int(m.sum())
    return np.concatenate(Y), np.concatenate(Z), np.array(P)
def false_rate(R, k, th): return sum(len(alarms(smooth(r['z'], k), th)) for r in R if r['k'] == 'bg') / max(1e-9, sum(r['h'] for r in R if r['k'] == 'bg'))
def caught(R, k, th):
    o = []
    for r in R:
        z = smooth(r['z'], k); a = z > th; a[1:] &= (z > th)[:-1]; a[0] = False; t = np.arange(len(z)) * STEP / 100
        for on, off, ty in r['sz']: o.append((r['p'], ty, bool(a[(t + 10 > on) & (t < off + 10)].any())))
    return o
def summary(R, k, th, same=None, B=1000):
    Y, Z, P = flat(R, k); P = np.array([(same or {}).get(p, p) for p in P]); ps = sorted(set(P)); I = {p: np.where(P == p)[0] for p in ps}; r = np.random.RandomState(0); C = caught(R, k, th); H = {}; A = []
    for q in R:
        if q['k'] == 'bg': H.setdefault((same or {}).get(q['p'], q['p']), []).append((len(alarms(smooth(q['z'], k), th)), q['h']))
    S = {p: [c for q, _, c in C if (same or {}).get(q, q) == p] for p in ps}; b = dict(auc=[], sens=[], fa=[])
    for _ in range(B):
        d = r.choice(ps, len(ps)); i = np.concatenate([I[p] for p in d]); (b['auc'].append(roc_auc_score(Y[i], Z[i])) if 0 < Y[i].sum() < len(i) else None); s = sum((S[p] for p in d), []); (b['sens'].append(np.mean(s)) if s else None); f = sum((H.get(p, []) for p in d), []); (b['fa'].append(sum(x for x, _ in f) / sum(h for _, h in f)) if f else None)
    q = lambda v: [round(float(x), 4) for x in np.quantile(v, [.025, .975])]; per = {p: round(roc_auc_score(Y[I[p]], Z[I[p]]), 4) for p in ps if 0 < Y[I[p]].sum() < len(I[p])}; ty = sorted({t for _, t, _ in C})
    return dict(people=len(ps), windows=len(Y), seizure_windows=int(Y.sum()), hours=round(sum(x['h'] for x in R), 1), seizures=len(C), auc=round(roc_auc_score(Y, Z), 4), auc_ci=q(b['auc']), ap=round(average_precision_score(Y, Z), 4), auc_by_person=per, auc_person_median=round(float(np.median(list(per.values()))), 4), caught=round(float(np.mean([c for *_, c in C])), 4), caught_ci=q(b['sens']), false_per_hour=round(false_rate(R, k, th), 3), false_ci=q(b['fa']), by_type={t: [sum(c for _, y, c in C if y == t), sum(1 for _, y, _ in C if y == t)] for t in ty})
def limit(R, k):
    v = np.sort(np.concatenate([smooth(r['z'], k) for r in R if r['k'] == 'bg'])); lo, hi = 0, len(v) - 1
    while lo < hi: m = (lo + hi) // 2; lo, hi = (m + 1, hi) if false_rate(R, k, float(v[m])) > 1 else (lo, m)
    return float(v[lo])
if __name__ == '__main__':
    c = sys.argv[1]
    if c in ('tune', 'freeze'):
        F = sorted(sys.argv[2:] or glob.glob('data/runs/eeg_s*.pt')); T = [p for p in split()['tune'] if os.path.exists(f'data/eeg/{p}.npz')]; W = float(os.environ.get('TREES', 0)); assert W > 0 or not any(f.endswith('.txt') for f in F); R = run(T, members(F), W); F += [f[:-4] + '.json' for f in F if f.endswith('.txt')]; print(F, 'tree weight', W, len(T), 'tuning patients')
        for CENTER, k in ((c, k) for c in (0, .5, 1) for k in (1, 5, 9, 15)): th = limit(R, k); Y, Z, _ = flat(R, k); s = caught(R, k, th); print('center', CENTER, 'smooth', k, f'AUROC {roc_auc_score(Y, Z):.4f} AP {average_precision_score(Y, Z):.4f} caught {np.mean([x[2] for x in s]):.3f} at {false_rate(R, k, th):.2f} an hour')
        if c == 'freeze':
            assert not os.path.exists(FZ); k, CENTER = int(os.environ['SMOOTH']), float(os.environ['CENTER']); json.dump(dict(files={f: sha(f) for f in F}, tree_weight=W, smooth=k, center=CENTER, limit=limit(R, k), rule='one false alarm an hour on tuning patients, two windows in a row', tune=summary(R, k, limit(R, k)), frozen_at=time.strftime('%Y-%m-%d %H:%M')), open(FZ, 'w'), indent=1); print('frozen')
    else:
        o = f'results/eeg_{c}.json'; assert not os.path.exists(o), 'already scored once'; Z = json.load(open(FZ)); assert all(sha(f) == h for f, h in Z['files'].items()), 'weights changed'; CENTER = Z['center']
        names = split()['test'] if c == 'internal' else sorted(os.path.basename(f)[:-4] for f in glob.glob(f"data/eeg/{dict(siena='PN', chb='chb', helsinki='hel')[c]}*.npz")); R = run(names, members(Z['files']), Z['tree_weight']); s = summary(R, Z['smooth'], Z['limit'], dict(chb21='chb01')); s['scored_at'] = time.strftime('%Y-%m-%d %H:%M')
        np.savez_compressed(f'data/runs/eeg_scores_{c}.npz', meta=np.array(json.dumps([{a: b for a, b in r.items() if a not in ('z', 'ov')} for r in R])), **{f'z{i}': r['z'] for i, r in enumerate(R)}); json.dump(s, open(o, 'w'), indent=1); print({a: b for a, b in s.items() if a != 'auc_by_person'})
