"""Download open 12-lead ECGs and store them as 100 Hz int16 microvolts, shape (N, 12, 1000).
usage: python src/fetch_12lead.py ptbxl|chapman|georgia|cpsc"""
import sys, io, re, time, os
import numpy as np, pandas as pd, requests
from concurrent.futures import ThreadPoolExecutor
from scipy.signal import resample_poly
S3 = 'https://physionet-open.s3.amazonaws.com'; PN = 'https://physionet.org/files'
name = sys.argv[1]; out = 'data/ecg'; os.makedirs(out, exist_ok=True)
W = {'ptbxl': 48, 'chapman': 64, 'georgia': 12, 'cpsc': 12}[name]
s = requests.Session(); s.mount('https://', requests.adapters.HTTPAdapter(pool_maxsize=W, max_retries=4))

def get(u):
    for k in range(6):
        try:
            r = s.get(u, timeout=40)
            if r.status_code == 200: return r.content
            if r.status_code == 404: return None
        except requests.RequestException: pass
        time.sleep(1.5 * (k + 1))
    return None

def to100(raw, fs, gain):
    x = raw.astype(np.float32) / gain * 1000
    if fs != 100: x = resample_poly(x, 100, fs, axis=1)
    y = np.zeros((12, 1000), np.float32); n = min(1000, x.shape[1]); y[:, :n] = x[:, :n]
    return np.clip(y, -32000, 32000).astype(np.int16), n

def one(rec):
    url, off, fs0 = rec
    h = get(url + '.hea')
    if h is None: return None
    h = h.decode('utf8', 'ignore'); L = h.splitlines(); p = L[0].split()
    fs, sig = int(p[2]), L[1:13]
    leads = [l.split()[-1].upper() for l in sig]
    if leads != ['I','II','III','AVR','AVL','AVF','V1','V2','V3','V4','V5','V6']: return None
    gain = float(re.match(r'[\d.]+', sig[0].split()[2]).group())
    b = get(url + ('.dat' if off == 0 else '.mat'))
    if b is None: return None
    a = np.frombuffer(b, '<i2', offset=off); a = a[:len(a)//12*12].reshape(-1, 12).T
    y, n = to100(a, fs, gain)
    f = lambda k: (re.search(rf'#\s*{k}:\s*(.*)', h) or [None, ''])[1].strip()
    return y, dict(rec=url.rsplit('/', 1)[1], n=n, age=f('Age'), sex=f('Sex'), dx=f('Dx'))

if name == 'ptbxl':
    db = pd.read_csv(io.BytesIO(get(f'{S3}/ptb-xl/1.0.3/ptbxl_database.csv'))); db.to_csv(f'{out}/ptbxl_db.csv', index=False)
    open(f'{out}/ptbxl_scp.csv', 'wb').write(get(f'{S3}/ptb-xl/1.0.3/scp_statements.csv'))
    recs = [(f'{S3}/ptb-xl/1.0.3/{f}', 0, 100) for f in db.filename_lr]
elif name == 'chapman':
    keys, tok = [], ''
    while True:
        r = s.get(S3, params={'list-type': 2, 'prefix': 'ecg-arrhythmia/1.0.0/WFDBRecords/', **({'continuation-token': tok} if tok else {})}, timeout=40).text
        keys += re.findall(r'<Key>([^<]*)\.hea</Key>', r); m = re.search(r'<NextContinuationToken>([^<]*)', r)
        if not m: break
        tok = m[1]
    recs = [(f'{S3}/{k}', 24, 500) for k in keys]
else:
    recs = []
    D = 'georgia' if name == 'georgia' else 'cpsc_2018'
    for g in range(1, 12):
        t = get(f'{PN}/challenge-2021/1.0.3/training/{D}/g{g}/')
        if t: recs += [(f'{PN}/challenge-2021/1.0.3/training/{D}/g{g}/{k}', 24, 500) for k in sorted(set(re.findall(r'href="([AE]\d+)\.hea"', t.decode())))]
print(name, 'records', len(recs), flush=True)
os.makedirs(f'{out}/part', exist_ok=True); t0 = time.time(); C = 1000
with ThreadPoolExecutor(W) as ex:
    for c in range(0, len(recs), C):
        fn = f'{out}/part/{name}_{c//C:03d}'
        if os.path.exists(fn + '.csv'): continue
        o = [r for r in ex.map(one, recs[c:c+C]) if r]
        np.save(fn + '.npy', np.stack([r[0] for r in o])); pd.DataFrame([r[1] for r in o]).to_csv(fn + '.csv', index=False)
        print(c + C, len(o), round(time.time() - t0), 's', flush=True)
print('DONE', flush=True)
