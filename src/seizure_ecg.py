"""python src/seizure_ecg.py fetch siena|szdb|helsinki   then   python src/seizure_ecg.py score
Amendment 2. The frozen bedside ECG mode and the heart rate on seizures from three more datasets. Same windows and same alarm rule as part_b.py used for SeizeIT2. Scored once."""
import sys, os, re, json, numpy as np
OUT = 'data/strips/seizure_ecg_{}.npz'
def fetch(db):
    import fetch_eeg as F, requests, time; from concurrent.futures import ThreadPoolExecutor; D, M = {}, []
    if db == 'szdb':
        import wfdb; os.makedirs('data/strips/szdb', exist_ok=True); B = F.PN + '/szdb/1.0.0'; sec = lambda t: sum(int(v) * k for v, k in zip(t.split(':'), (3600, 60, 1))); L = [l.split() for l in F.get(B + '/times.seize').decode().splitlines() if l.strip()]
        for r in sorted({l[0] for l in L}):
            for e in ('hea', 'dat'):
                if not os.path.exists(f'data/strips/szdb/{r}.{e}'): open(f'data/strips/szdb/{r}.{e}', 'wb').write(F.get(f'{B}/{r}.{e}'))
            s, m = wfdb.rdsamp(f'data/strips/szdb/{r}')
            for q, a, b in L:
                if q != r: continue
                on, off = sec(a), sec(b); t0 = max(0, on - 300); D[f'x{len(M)}'] = s[int(t0 * m['fs']):int((off + 300) * m['fs']), 0].astype(np.float32); M.append(dict(sub=r, typ='partial, listed by szdb', fs=m['fs'], on=on - t0, dur=off - on))
    else:
        if db == 'helsinki': F.NET = ThreadPoolExecutor(2); g0 = F.get
        def slow(u, **h):                                   # Zenodo limits the request rate
            for _ in range(8):
                try: return g0(u, **h)
                except requests.HTTPError as e:
                    if e.response.status_code != 429: raise
                    time.sleep(max(60, int(e.response.headers.get('Retry-After') or 0)))
            raise RuntimeError('still limited')
        if db == 'helsinki': F.get = slow
        for name, recs, _, _ in getattr(F, db)():
            for u, T, z in recs:
                if not z: continue
                h = F.head(u); c = next((x for x in h['lab'] if re.search(r'EKG|ECG', x, re.I)), None); two = c is None and db == 'siena' and h['lab'][28:30] == ['1', '2']      # Siena lists channels 29 and 30 as EKG 1 and EKG 2
                c = '1' if two else c
                if c is None: print('no ECG', name, u.split('/')[-1], h['lab'][-8:], flush=True); continue
                i = h['lab'].index(c); fs = h['n'][i] / h['dur']; rs = sum(h['n'])
                for on, off, ty in z:
                    r0, r1 = max(0, int((on - 300) // h['dur'])), min(h['nr'], int(np.ceil((off + 300) / h['dur']))); d = np.frombuffer(F.span(h['u'], h['hb'] + r0 * rs * 2, h['hb'] + r1 * rs * 2 - 1), '<i2').reshape(-1, rs)
                    def ch(k): lo, hi, p, q = (float(h[v][k]) for v in ('dmin', 'dmax', 'pmin', 'pmax')); a = sum(h['n'][:k]); return (d[:, a:a + h['n'][k]].ravel().astype(np.float32) - lo) * (q - p) / (hi - lo) + p
                    x = ch(i) - ch(i + 1) if two else ch(i); D[f'x{len(M)}'] = x / 1000; M.append(dict(sub=name, typ=ty, fs=fs, on=on - r0 * h['dur'], dur=off - on, ch='1-2' if two else c))
            print(name, len(M), flush=True)
    np.savez_compressed(OUT.format(db), meta=np.array(json.dumps(M)), **D); print(db, len(M), 'seizures', len({m['sub'] for m in M}), 'people')
def score():
    import torch, part_b as B; from seizure_hr import rate; o = 'results/seizure_ecg.json'; assert not os.path.exists(o), 'already scored once'
    c = torch.load('data/runs/part_b.pt', map_location='cpu'); th, ns, R = c['th'], [], {}
    for sd in c['sd']: n = B.Net(c['w']); n.fc = torch.nn.Linear(n.fc.in_features, 1); n.load_state_dict(sd); ns.append(n.to(B.dev).eval())
    boot = lambda V, f: (lambda G, r: [round(float(f(np.concatenate(list(G.values())))), 3), *[round(float(q), 3) for q in np.quantile([f(np.concatenate([G[k] for k in r.choice(list(G), len(G))])) for _ in range(1000)], [.025, .975])]])({p: np.array([v for q, v in V if q == p]) for p in sorted({q for q, _ in V})}, np.random.RandomState(0))
    for db in ('siena', 'szdb', 'helsinki'):
        d = np.load(OUT.format(db)); T = dict(ictal=[], before=[]); H = []
        for j, m in enumerate(json.loads(str(d['meta']))):
            x = B.hp(B.r100(d[f'x{j}'], m['fs'])); on, du = m['on'], m['dur']
            for tag, a, b in (('ictal', on, on + max(du, 10)), ('before', on - 180, on - 60)):
                W = [w for w in (x[i:i + 1000] for i in range(max(0, int(a * 100)), int(b * 100) - 999, 500)) if len(w) == 1000 and w.std() > 1e-4]
                if W: q = np.mean([B.score(n, np.array(W, np.float32)) for n in ns], 0) > th; T[tag].append((m['sub'], len(q), int(q.sum()), bool(len(q) > 2 and np.convolve(q, [1, 1, 1], 'valid').max() >= 3)))
            g = lambda t: rate(x[int((on + t) * 100):int((on + t) * 100) + 1000]) if on + t >= 0 and int((on + t) * 100) + 1000 <= len(x) else np.nan
            t = np.arange(-120, 121, 5); h = np.array([g(v - 5) for v in t]); pre = h[t < -30]
            if np.isfinite(pre).sum() > 5:
                b = np.nanmedian(pre); s = np.array([g(v) for v in np.arange(0, max(20, min(du, 120)), 5)])
                if np.isfinite(s).any(): late = [v for v in range(0, 121, 5) if all(np.isfinite(g(v + k)) and g(v + k) - b >= 10 for k in (0, 5))]; H.append((m['sub'], m['typ'], float(np.nanmax(s) - b), late[0] if late else None))
        R[db] = {tag: dict(seizures=len(v), people=len({q[0] for q in v}), windows=sum(q[1] for q in v), windows_alarm=sum(q[2] for q in v), any_alarm=sum(q[2] > 0 for q in v), sustained=sum(q[3] for q in v)) for tag, v in T.items()}
        if H: dl = [q[3] for q in H if q[3] is not None]; R[db]['heart'] = dict(seizures=len(H), people=len({q[0] for q in H}), rise=boot([(q[0], q[2]) for q in H], np.median), rise10=boot([(q[0], q[2] >= 10) for q in H], np.mean), delay=dict(seizures=len(dl), median=float(np.median(dl)) if dl else None), by_type={k: dict(n=sum(q[1] == k for q in H), people=len({q[0] for q in H if q[1] == k}), median=round(float(np.median([q[2] for q in H if q[1] == k])), 1)) for k in sorted({q[1] for q in H})})
    json.dump(R, open(o, 'w'), indent=1); print(json.dumps(R, indent=1))
if __name__ == '__main__': fetch(sys.argv[2]) if sys.argv[1] == 'fetch' else score()
