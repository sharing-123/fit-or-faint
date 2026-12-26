"""Does the reader survive paper? Internal-test ECGs, lead II, rendered as photographs, traced by the browser code, then scored.
Post hoc, and on internal test data only. The external sets are not opened again.  python src/paper_test.py [n]"""
import sys, json, os, subprocess, numpy as np; sys.argv = [sys.argv[0]] + [v for v in sys.argv[1:] if v != '--v2'] + [v for v in sys.argv[1:] if v == '--v2']
from concurrent.futures import ProcessPoolExecutor
from paper_sim import render
T = 'data/tmp/paper'; JS = """import fs from 'fs'; import { gridSize, trace } from '../../docs/app/paper.js';
const M = JSON.parse(fs.readFileSync('data/tmp/paper/m.json')), [, , K, N] = process.argv.map(Number);
for (let j = K; j < M.length; j += N) { const [W, H] = M[j], p = new Uint8Array(fs.readFileSync(`data/tmp/paper/${j}.rgba`)), g = gridSize(p, W, H), r = g ? trace(p, W, H, g) : { mv: [] }; fs.writeFileSync(`data/tmp/paper/${j}.json`, JSON.stringify([...r.mv])); }"""
def one(a):
    j, x = a; im, mm = render(x, np.random.RandomState(9000 + j)); open(f'{T}/{j}.rgba', 'wb').write(im.tobytes()); return [im.width, im.height, mm]
if __name__ == '__main__':
    from sklearn.metrics import roc_auc_score
    from train import dev_split
    from evaluate import nets, logits, boot, FZ, Q
    X, Y, S, G = dev_split(); te = np.random.RandomState(5).permutation(np.where(S == 2)[0])[:int(sys.argv[1]) if len(sys.argv) > 1 else 1500]; x = X[te].astype(np.float32); y = Y[te, 11]; os.makedirs(T, exist_ok=True)
    with ProcessPoolExecutor(8) as ex: M = list(ex.map(one, [(j, x[j, 1] / 1000) for j in range(len(te))], chunksize=20))
    json.dump(M, open(f'{T}/m.json', 'w')); open('data/tmp/pt.mjs', 'w').write(JS); [p.wait() for p in [subprocess.Popen(['node', 'data/tmp/pt.mjs', str(k), '10']) for k in range(10)]]
    P = np.zeros_like(x); L = np.zeros(len(te), int)
    for j in range(len(te)): v = np.array(json.load(open(f'{T}/{j}.json')), np.float32)[:1000]; v = np.nan_to_num(v); P[j, 1, :len(v)] = v * 1000; L[j] = len(v)
    ns = nets(); a, b = (logits(ns, q, 'II')[:, 11] for q in (x, P)); th = json.load(open(FZ))['th']['II'][11]
    r = dict(n=len(te), n_pos=int(y.sum()), read=float((L > 900).mean()), auc_digital=round(roc_auc_score(y, a), 4), auc_photo=round(roc_auc_score(y, b), 4), ci_photo=boot(y, b), sens_photo=round(float((b[y == 1] > th).mean()), 4), spec_photo=round(float((b[y == 0] <= th).mean()), 4), agree=round(float(((a > th) == (b > th)).mean()), 4), data='internal test, lead II, simulated photographs')
    json.dump(r, open(f'results/paper{Q}.json', 'w'), indent=1); print(r)
