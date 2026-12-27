"""python tools/two_organ.py   Weights and samples for the two-organ reader. Run after the internal test has been scored. Samples are drawn at random, with a fixed seed, from internal-test patients."""
import sys, os, json, base64, numpy as np, torch; sys.path.insert(0, 'src')
from scipy.signal import butter
from train_eeg import split, two_ears
from fetch_eeg import head, read, ON
from export import pack
from evaluate_eeg import nets, STEP
from train_eeg import score
FZ = json.load(open('results/frozen_eeg.json')); assert os.path.exists('results/eeg_internal.json'), 'score the internal test first'
C = [torch.load(f, map_location='cpu') for f in FZ['files']]; pack([c['sd'] for c in C], C[0]['w'], dict(th=FZ['limit'], smooth=FZ['smooth'], center=FZ['center']), 'docs/app/eeg.bin')
R = np.random.RandomState(27); b64 = lambda a, k: base64.b64encode(np.clip(np.round(a * k), -32000, 32000).astype('<i2').tobytes()).decode(); O = []; L = 90
def ecg(sub, u, t0):
    ses = u.split('_')[1]; run = u.replace('_eeg.edf', ''); h = head(f'{ON}/ds005873/{sub}/{ses}/ecg/{run}_ecg.edf'); x, s = read(h, t0, t0 + L + 2, [[(1, h['lab'][0])]]); return x[0][int(round((t0 - s) * 100)):][:L * 100] / 10
P = [p for p in split()['test'] if not two_ears(p)]; P = [P[i] for i in R.permutation(len(P))]; want = ['sz', 'bg', 'sz', 'sz', 'bg', 'sz']
N = nets(FZ['files'])
for p in P:
    if len(O) == len(want): break
    k = want[len(O)]; d = np.load(f'data/eeg/{p}.npz'); M = [(i, m) for i, m in enumerate(q for q in json.loads(str(d['meta'])) if 'err' not in q)]; c = [(i, m, z) for i, m in M if m['k'] == k for z in (m['sz'] or [None]) if z is None or (z[1] - z[0] >= 20 and z[0] > 25 and z[0] + 65 < m['n'][1] / 100)]
    if not c: continue
    i, m, z = c[R.randint(len(c))]; a = z[0] - 25 if z else float(R.randint(60, 3400)); x = d[f'x{i}'].astype(np.float32) / 10; s = np.maximum(np.median(np.abs(x), 1) * 1.4826, 1); w = x[:, int(a * 100):int(a * 100) + L * 100] / s[:, None]
    try: e = ecg(p, m['u'], m['t0'] + a)
    except Exception as q: print(p, 'no ECG', str(q)[:80]); continue
    n = len(O) + 1; o = dict(title=f'Recording {n}', sub=p, mid=round(float(np.median(np.mean([score(n, (x / s[:, None]).clip(-20, 20)[None].astype(np.float32), STEP)[1] for n in N], 0))), 4), eeg=b64(np.clip(w, -20, 20), 100), ecg=b64(e / max(np.quantile(np.abs(e), .999), 1e-6), 10000)); (o.update(on=round(z[0] - a, 1), off=round(min(z[1] - a, L), 1)) if z else None); O.append(o); print(o['title'], p, k, z and z[2], w.shape, e.shape)
json.dump(dict(items=O, sos=butter(4, [.5, 40], 'band', fs=100, output='sos').tolist(), note='Four samples hold a seizure and two do not. They were drawn at random, so you may see it miss one.'), open('docs/app/two-organ.json', 'w')); print(os.path.getsize('docs/app/two-organ.json') // 1000, 'kB')
