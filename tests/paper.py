"""Digitise simulated photographs with the browser code and compare with the true signal."""
import sys, json, subprocess, os, glob, numpy as np; sys.path.insert(0, 'src'); from paper_sim import render
X = np.load(sorted(glob.glob('data/ecg/part/ptbxl_*.npy'))[0], mmap_mode='r'); rs = np.random.RandomState(3); ix = rs.choice(len(X), 32, False); M = []; os.makedirs('data/tmp', exist_ok=True)
for j, i in enumerate(ix):
    im, mm = render(X[i, 1] / 1000, rs); open(f'data/tmp/p{j}.rgba', 'wb').write(im.tobytes()); M.append([im.width, im.height, mm]); 
    if j < 2: im.convert('RGB').save(f'data/tmp/p{j}.png')
json.dump(M, open('data/tmp/pm.json', 'w'))
open('data/tmp/q.mjs', 'w').write("""import fs from 'fs'; import { gridSize, trace } from '../../docs/app/paper.js'; const M = JSON.parse(fs.readFileSync('data/tmp/pm.json')); const o = [], K = +process.argv[2]; let n = 0;
let t = performance.now(); M.forEach(([W, H], j) => { if (j % 4 !== K) return; n++; const p = new Uint8Array(fs.readFileSync(`data/tmp/p${j}.rgba`)), g = gridSize(p, W, H), r = trace(p, W, H, g || 6); o.push({ g, mv: [...r.mv] }); }); console.log(JSON.stringify({ o, ms: (performance.now() - t) / n }));""")
ps = [subprocess.Popen(['node', 'data/tmp/q.mjs', str(k)], stdout=subprocess.PIPE, text=True) for k in range(4)]; rr = [json.loads(p.communicate()[0]) for p in ps]
r = dict(o=[rr[j % 4]['o'][j // 4] for j in range(len(M))], ms=rr[0]['ms']); C, G = [], []
for j, i in enumerate(ix):
    a = X[i, 1] / 1000; b = np.array(r['o'][j]['mv']); G.append(abs(r['o'][j]['g'] / M[j][2] - 1)); best = 0
    if len(b) > 500:
        for s in range(-15, 16): u = a[max(0, s):][:len(b) - max(0, -s)]; v = b[max(0, -s):][:len(u)]; u = u[:len(v)]; best = max(best, np.corrcoef(u, v)[0, 1])
    C.append(best)
C, G = np.array(C), np.array(G); print('grid within 3%:', (G < .03).mean(), ' correlation median', np.median(C).round(3), 'p10', np.quantile(C, .1).round(3), 'worst', C.min().round(3), ' ms', round(r['ms']))
assert (G < .03).mean() >= .9 and np.median(C) > .95
