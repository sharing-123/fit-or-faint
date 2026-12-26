"""The browser runtime must agree with PyTorch. python tests/parity.py [part_a|random]"""
import sys, json, subprocess, os, numpy as np, torch
sys.path.insert(0, 'src'); from model import Net; from export import pack
torch.manual_seed(0); n = Net(64).eval()
for m in n.modules():
    if isinstance(m, torch.nn.BatchNorm1d): m.running_mean.normal_(0, .1); m.running_var.uniform_(.5, 2)
os.makedirs('data/tmp', exist_ok=True); pack([n.state_dict()], 64, {}, 'data/tmp/r.bin')
x = np.random.RandomState(0).randn(3, 12, 1000).astype(np.float32); x[1, 1:] = 0; x[2, 6:] = 0; x.tofile('data/tmp/x.f32')
open('data/tmp/p.mjs', 'w').write("""import fs from 'fs'; import { unpack, run } from '../../docs/app/net.js';
const b = fs.readFileSync('data/tmp/r.bin'), m = unpack(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)), f = fs.readFileSync('data/tmp/x.f32'), x = new Float32Array(f.buffer.slice(f.byteOffset, f.byteOffset + f.length));
run(m, x.subarray(0, 12000)); const t = performance.now(), o = [0,1,2].map(i => run(m, x.subarray(i * 12000, (i + 1) * 12000))); console.log(JSON.stringify({ z: o.map(r => [...r.z]), ms: (performance.now() - t) / 3 }));""")
r = json.loads(subprocess.run(['node', 'data/tmp/p.mjs'], capture_output=True, text=True, check=True).stdout)
with torch.no_grad(): z = n(torch.from_numpy(x)).numpy()
d = np.abs(np.array(r['z']) - z).max(); print('params', sum(p.numel() for p in n.parameters()), 'max logit difference', d, 'ms per ECG per net', round(r['ms'])); assert d < .02
