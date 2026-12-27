"""python tools/two_organ.py   Weights and samples for the two-organ reader. Run after the internal test has been scored. Samples are drawn at random, with a fixed seed, from internal-test patients."""
import sys, os, json, base64, numpy as np, torch; sys.path.insert(0, 'src')
from scipy.signal import butter
from train_eeg import split, two_ears
from fetch_eeg import head, read, ON
from export import pack
from evaluate_eeg import members, mix
from features_eeg import base
from pack_trees import pack as pack_trees
FZ = json.load(open('results/frozen_eeg.json')); assert os.path.exists('results/eeg_internal.json'), 'score the internal test first'
F = list(FZ['files']); N = [f for f in F if f.endswith('.pt')]; T = [f for f in F if f.endswith('.txt')]; tw = FZ['tree_weight']; M = members(F)
if N and tw < 1: C = [torch.load(f, map_location='cpu') for f in N]; pack([c['sd'] for c in C], C[0]['w'], {}, 'docs/app/eeg.bin')
for i, f in enumerate(T): pack_trees(f, f'docs/app/trees-{i}.bin')
R = np.random.RandomState(27); b64 = lambda a, k: base64.b64encode(np.clip(np.round(a * k), -32000, 32000).astype('<i2').tobytes()).decode(); O = []; L, PRE, POST = 90, 80, 50   # the hidden lead-in and tail give the features the same context as in the test
def ecg(sub, u, t0):
    ses = u.split('_')[1]; run = u.replace('_eeg.edf', ''); h = head(f'{ON}/ds005873/{sub}/{ses}/ecg/{run}_ecg.edf'); x, s = read(h, t0, t0 + L + 2, [[(1, h['lab'][0])]]); return x[0][int(round((t0 - s) * 100)):][:L * 100] / 10
P = [p for p in split()['test'] if not two_ears(p)]; P = [P[i] for i in R.permutation(len(P))]; want = ['sz', 'bg', 'sz', 'sz', 'bg', 'sz']
for p in P:
    if len(O) == len(want): break
    k = want[len(O)]; d = np.load(f'data/eeg/{p}.npz'); Q = [(i, m) for i, m in enumerate(q for q in json.loads(str(d['meta'])) if 'err' not in q)]; c = [(i, m, z) for i, m in Q if m['k'] == k for z in (m['sz'] or [None]) if z is None or (z[1] - z[0] >= 20 and z[0] > 25 + PRE and z[0] + 65 + POST < m['n'][1] / 100)]
    if not c: continue
    i, m, z = c[R.randint(len(c))]; a = 2 * int((z[0] - 25) // 2) if z else 2. * R.randint(50, 1700); x = d[f'x{i}'].astype(np.float32) / 10; s = np.maximum(np.median(np.abs(x), 1) * 1.4826, 1); y = (x / s[:, None]).clip(-20, 20).astype(np.float32); w = y[:, int(a - PRE) * 100:int(a + L + POST) * 100]; g = base(y); md = np.nanmedian(g, 0); sp = np.nanmedian(np.abs(g - md), 0) * 1.4826 + 1e-2; zz = mix(y[None], M, tw); j = int(a) // 2; own = zz[j:j + 41]
    try: e = ecg(p, m['u'], m['t0'] + a)
    except Exception as q: print(p, 'no ECG', str(q)[:80]); continue
    n = len(O) + 1; o = dict(title=f'Recording {n}', sub=p, mid=round(float(np.median(zz)), 4), n=L * 100, pad=PRE * 100, ref=dict(md=[round(float(v), 5) for v in md], sp=[round(float(v), 5) for v in sp]), check=[round(float(v), 3) for v in own], sc=[float(v) for v in s * 10], eeg=b64(d[f'x{i}'][:, int(a - PRE) * 100:int(a + L + POST) * 100], 1), ecg=b64(e / max(np.quantile(np.abs(e), .999), 1e-6), 10000)); (o.update(on=round(z[0] - a, 1), off=round(min(z[1] - a, L), 1)) if z else None); O.append(o); print(o['title'], p, k, z and z[2], w.shape, e.shape)
json.dump(dict(rule=dict(th=FZ['limit'], smooth=FZ['smooth'], center=FZ['center'], w=tw), nets=bool(N and tw < 1), trees=len(T), items=O, sos=butter(4, [.5, 40], 'band', fs=100, output='sos').tolist(), note='Four samples hold a seizure and two do not. They were drawn at random, so you may see it miss one.'), open('docs/app/two-organ.json', 'w')); print(os.path.getsize('docs/app/two-organ.json') // 1000, 'kB')
