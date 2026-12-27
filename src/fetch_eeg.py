"""python src/fetch_eeg.py seizeit2|chb|siena [N]   Seizures with 5 minutes on both sides, and random seizure-free hours. Byte ranges only, two channels per side, 100 Hz, int16 at 0.1 microvolt."""
import sys, re, os, json, threading, numpy as np, pandas as pd, requests
from concurrent.futures import ThreadPoolExecutor
from math import gcd
from scipy.signal import butter, sosfiltfilt, resample_poly
OUT = 'data/eeg'; loc = threading.local(); PN = 'https://physionet-open.s3.amazonaws.com'; ON = 'https://s3.amazonaws.com/openneuro.org'
def get(u, **h):
    if not hasattr(loc, 's'): loc.s = requests.Session(); loc.s.mount('https://', requests.adapters.HTTPAdapter(max_retries=requests.adapters.Retry(6, backoff_factor=1, status_forcelist=[500, 502, 503, 504])))
    r = loc.s.get(u.replace('+', '%2B'), headers=h, timeout=90); r.raise_for_status(); return r.content
def span(u, a, b):
    c = [(i, min(b, i + 399999)) for i in range(a, b + 1, 400000)]; return b''.join(NET.map(lambda q: get(u, Range=f'bytes={q[0]}-{q[1]}'), c))
NET = ThreadPoolExecutor(48)
def head(u):
    b = get(u, Range='bytes=0-20479'); ns = int(b[252:256]); g = lambda o, w: [b[256+ns*o+i*w:256+ns*o+(i+1)*w].decode('latin1').strip() for i in range(ns)]
    return dict(u=u, hb=int(b[184:192]), nr=int(b[236:244]), dur=float(b[244:252]), lab=g(0, 16), pmin=g(104, 8), pmax=g(112, 8), dmin=g(120, 8), dmax=g(128, 8), n=[int(v) for v in g(216, 8)])
def read(h, a, b, want):
    """want: list of (plus, minus or None) channel names. Returns channels x time at 100 Hz in microvolt."""
    r0, r1 = max(0, int(a // h['dur'])), min(h['nr'], int(np.ceil(b / h['dur']))); rs = sum(h['n']); d = np.frombuffer(span(h['u'], h['hb'] + r0 * rs * 2, h['hb'] + r1 * rs * 2 - 1), '<i2'); d = d[:len(d) // rs * rs].reshape(-1, rs); st = np.cumsum([0] + h['n'])
    def ch(name):
        i = h['lab'].index(name); lo, hi, p, q = (float(h[k][i]) for k in ('dmin', 'dmax', 'pmin', 'pmax')); return (d[:, st[i]:st[i+1]].ravel().astype(np.float32) - lo) * (q - p) / (hi - lo) + p
    fs = h['n'][h['lab'].index(want[0][0][1])] / h['dur']; o = []
    for w in want:
        x = sum(sg * ch(c) for sg, c in w); x = sosfiltfilt(butter(4, [.5, 40], 'band', fs=fs, output='sos'), np.nan_to_num(x)); k = gcd(100, int(fs)); o.append(resample_poly(x, 100 // k, int(fs) // k))
    return np.clip(np.array(o) * 10, -32000, 32000).astype(np.int16), r0 * h['dur']
def plan(recs, blocks, seed):
    """recs: (url, seconds, [(on, off, type)]). Returns pieces (url, a, b, seizures)."""
    P = []
    for u, T, z in recs:
        iv = []
        for on, off, _ in sorted(z):
            a, b = max(0, on - 300), min(T, off + 300)
            if iv and a <= iv[-1][1]: iv[-1][1] = max(b, iv[-1][1])
            else: iv.append([a, b])
        P += [(u, a, b, z, 'sz') for a, b in iv]
    r = np.random.RandomState(seed); free = []
    for u, T, z in recs:
        for a in np.arange(0, T - 3600 + 1, 3600):
            if all(a + 3600 < on - 600 or a > off + 600 for on, off, _ in z): free.append((u, float(a), float(a) + 3600, [], 'bg'))
    return P + [free[i] for i in r.permutation(len(free))[:blocks]]
def person(name, recs, blocks, sides):
    f = f'{OUT}/{name}.npz'
    if os.path.exists(f): return name, 'ada'
    def piece(q):
        u, a, b, z, k = q
        try:
            h = head(u); w = sides(h['lab'])
            if not w: return None, dict(err='channels', u=u)
            x, t0 = read(h, a, b, w); return x, dict(k=k, u=u.split('/')[-1], t0=t0, sz=[(on - t0, off - t0, t) for on, off, t in z if off > t0 and on < t0 + x.shape[1] / 100], n=x.shape)
        except Exception as e: return None, dict(err=str(e)[:90], u=u)
    Q = plan(recs, blocks, int(re.sub(r'\D', '', name)[-4:])); R = list(IN.map(piece, Q))
    for _ in range(3): R = [piece(q) if x is None and m['err'] != 'channels' else (x, m) for q, (x, m) in zip(Q, R)]   # the network drops now and then
    M = [m for x, m in R if x is not None] + [m for x, m in R if x is None]; D = {f'x{i}': x for i, x in enumerate(x for x, _ in R if x is not None)}
    if not D: return name, 'GAGAL', M[:1]
    np.savez(f + '.tmp.npz', meta=np.array(json.dumps(M)), **D); os.replace(f + '.tmp.npz', f); return name, sum('err' in m for m in M)
def seizeit2():
    d = pd.read_csv('data/strips/seizeit2_events.csv', low_memory=False); d['sub'] = d.key.str.split('/').str[1]
    def s(l): e = [x for x in l if x.startswith('BTE')]; return [[(1, e[0])], [(1, 'CROSStop SD')]] if 'CROSStop SD' in l else [[(1, x)] for x in e]
    for sub, g in d.groupby('sub'): yield sub, [(f"{ON}/{k.replace('_events.tsv', '_eeg.edf')}", float(q.recordingDuration.iloc[0]), [(r.onset, r.onset + r.duration, r.eventType) for r in q.itertuples() if str(r.eventType).startswith('sz')]) for k, q in g.groupby('key')], 6, s
def chb():
    B = PN + '/chbmit/1.0.0'; R = get(B + '/RECORDS').decode().split(); S = {'T7-P7', 'T8-P8', 'T7-FT9', 'FT9-FT10', 'FT10-T8'}; cr = [(1, 'T7-FT9'), (1, 'FT9-FT10'), (1, 'FT10-T8')]
    def s(l): return [[(1, 'T7-P7')], cr, [(1, 'T8-P8' if 'T8-P8' in l else 'T8-P8-0')], cr] if S - {'T8-P8'} <= set(l) else None
    for c in sorted({r.split('/')[0] for r in R}):
        t = get(f'{B}/{c}/{c}-summary.txt').decode('latin1'); Z = {}
        for blk in re.split(r'File Name:\s*', t)[1:]:
            v = [int(x) for x in re.findall(r'Seizure\s*\d*\s*(?:Start|End) Time:\s*(\d+)', blk)]; Z[blk.split()[0]] = [(v[i], v[i+1], 'chb') for i in range(0, len(v) - 1, 2)]
        def one(r): h = head(f'{B}/{r}'); return f'{B}/{r}', h['nr'] * h['dur'], Z.get(r.split('/')[1], []), h['lab']
        yield c, [q[:3] for q in IN.map(one, [r for r in R if r.startswith(c + '/') and r.endswith('.edf')]) if s(q[3])], 3, s
def siena():
    B = PN + '/siena-scalp-eeg/1.0.0'; R = [r for r in get(B + '/RECORDS').decode().split() if r.endswith('.edf')]; T = {}
    for l in get(B + '/subject_info.csv').decode().splitlines()[1:]:
        if l.count(',') < 3: continue
        v = l.split(','); T[v[0].strip()] = v[3].strip()
    S = [('T3', 'T5'), ('T3', 'T4'), ('T4', 'T6'), ('T3', 'T4')]; e = lambda l, c: next((x for x in l if re.fullmatch(r'(EEG )?' + c, x, re.I)), None)
    s = lambda l: [[(1, e(l, a)), (-1, e(l, b))] for a, b in S] if all(e(l, c) for c in ('T3', 'T4', 'T5', 'T6')) else None
    sec = lambda t: (lambda v: v[0] * 3600 + v[1] * 60 + v[2])([int(x) for x in re.findall(r'\d+', t)[-3:]])
    for p in sorted({r.split('/')[0] for r in R}):
        F = {r.split('/')[1].lower(): r for r in R if r.startswith(p + '/')}; Z = {r: [] for r in F.values()}; cur = reg = on = None
        for l in get(f'{B}/{p}/Seizures-list-{p}.txt').decode('latin1').splitlines():
            low = l.lower(); m = re.search(r'file name:\s*(\S+)', low)
            if m: k = m[1].replace('pno', 'pn0'); k = k if k.endswith('.edf') else k + '.edf'; cur = F.get(k) or (list(F.values())[0] if len(F) == 1 or k == p.lower() + '.edf' else None); print('  tidak cocok', p, m[1]) if cur is None else None
            elif 'registration start' in low: reg = sec(l)
            elif 'registration' in low: pass
            elif 'start time' in low and cur: on = sec(l)
            elif 'end time' in low and cur and on is not None: a, b = (on - reg) % 86400, (sec(l) - reg) % 86400; b -= 3600 if 3600 < b - a < 4200 else 0; Z[cur].append((a, b, T[p])); on = None   # one listed end time is an hour late
        X = list(IN.map(lambda r: (r, head(f'{B}/{r}')), F.values())); bad = [(r, z) for r, h in X for z in Z[r] if not 0 < z[1] - z[0] < 600 or z[1] > h['nr'] * h['dur']]; print('  daftar', p, sum(map(len, Z.values())), 'kejang; tidak wajar', bad)
        yield p, [(f'{B}/{r}', h['nr'] * h['dur'], Z[r]) for r, h in X if r not in {q for q, _ in bad}], 2, s
def helsinki():
    """Newborns. Seizures are seconds marked by at least two of three experts. Twenty whole recordings with a consensus seizure and ten without, drawn at random."""
    import io; J = json.loads(get('https://zenodo.org/api/records/4940267')); U = {x['key']: x['links']['self'] for x in J['files']}; V = sum(pd.read_csv(io.BytesIO(get(U[f'annotations_2017_{q}.csv']))).fillna(0).values for q in ('A_fixed', 'B', 'C')) >= 2; R = np.random.RandomState(2026).permutation(79); e = lambda l, c: next((x for x in l if re.fullmatch(r'EEG ' + c + r'-REF', x, re.I)), None); S = [('T3', 'T5'), ('T3', 'T4'), ('T4', 'T6'), ('T3', 'T4')]
    s = lambda l: [[(1, e(l, a)), (-1, e(l, b))] for a, b in S] if all(e(l, c) for c in ('T3', 'T4', 'T5', 'T6')) else None
    for i in [k for k in R if V[:, k].any()][:20] + [k for k in R if not V[:, k].any()][:10]:
        d = np.diff(np.r_[0, V[:, i].astype(int), 0]); z = [(float(a), float(b), 'newborn') for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]) if b - a >= 10]; h = head(U[f'eeg{i+1}.edf']); yield f'hel{i+1:03d}', [(U[f'eeg{i+1}.edf'], h['nr'] * h['dur'], z)], 1, s
IN = ThreadPoolExecutor(12)
if __name__ == '__main__':
    G = dict(seizeit2=seizeit2, chb=chb, siena=siena, helsinki=helsinki)[sys.argv[1]](); lim = int(sys.argv[2]) if len(sys.argv) > 2 else 999
    with ThreadPoolExecutor(4) as ex:
        for n, r in enumerate(ex.map(lambda a: person(*a), [g for _, g in zip(range(lim), G)])): print(n + 1, *r, flush=True)
    print('DONE')
