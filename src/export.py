"""Pack trained networks into one small binary that docs/app/net.js can run. float16 weights, batch norm folded into the convolutions."""
import json, struct, numpy as np, torch
from model import Net
def fold(w, b, sd, k):                       # conv (no bias) followed by batch norm -> conv with bias
    g, s = sd[k + '.weight'].numpy(), 1 / np.sqrt(sd[k + '.running_var'].numpy() + 1e-5)
    return w * (g * s)[:, None, None], sd[k + '.bias'].numpy() - sd[k + '.running_mean'].numpy() * g * s
def pack(sds, w, meta, path):
    T, plan, buf = [], [], bytearray()
    def put(a):
        h = np.asarray(a, np.float32).astype(np.float16); o = len(buf) // 2; buf.extend(h.tobytes()); return [o, h.size]
    for sd in sds:
        n = {}; W, B = fold(sd['stem.0.weight'].numpy(), None, sd, 'stem.1'); n['stem'] = dict(w=put(W), b=put(B), i=W.shape[1], o=W.shape[0], k=W.shape[2], s=2, g=1); n['blocks'] = []
        for j in range(10):
            p = f'body.{j}.'; st = 2 if j % 2 == 0 and j > 0 else 1; b = {}
            for nm, c, bn, s in (('c1', 'a.0', 'a.1', 1), ('c2', 'a.3', 'a.4', st), ('c3', 'a.7', 'a.8', 1)):
                W, B = fold(sd[p + c + '.weight'].numpy(), None, sd, p + bn); b[nm] = dict(w=put(W), b=put(B), i=(W.shape[1] * (W.shape[0] // 16 if nm == 'c2' else 1)), o=W.shape[0], k=W.shape[2], s=s, g=W.shape[0] // 16 if nm == 'c2' else 1)
            b['se'] = [dict(w=put(sd[p + f'se.{q}.weight'].numpy()), b=put(sd[p + f'se.{q}.bias'].numpy()), i=sd[p + f'se.{q}.weight'].shape[1], o=sd[p + f'se.{q}.weight'].shape[0]) for q in (0, 2)]
            if p + 'sk.1.weight' in sd:
                W, B = fold(sd[p + 'sk.1.weight'].numpy(), None, sd, p + 'sk.2'); b['sk'] = dict(w=put(W), b=put(B), i=W.shape[1], o=W.shape[0], k=1, s=1, g=1); b['pool'] = st
            n['blocks'].append(b)
        n['att'] = dict(w=put(sd['att.weight'].numpy()), b=put(sd['att.bias'].numpy()), i=sd['att.weight'].shape[1], o=1, k=1, s=1, g=1)
        F = sd['fc.weight'].numpy(); n['fc'] = dict(w=put(F), b=put(sd['fc.bias'].numpy()), i=F.shape[1], o=F.shape[0]); plan.append(n)
    h = json.dumps({**meta, 'nets': plan}, separators=(',', ':')).encode(); h += b' ' * (-len(h) % 4)
    open(path, 'wb').write(struct.pack('<I', len(h)) + h + buf); print(path, round((len(h) + len(buf)) / 1e6, 2), 'MB')

if __name__ == '__main__':
    F = json.load(open('results/frozen_v2.json'))
    pack([torch.load(f'data/runs/net2_s{s}.pt', map_location='cpu')['sd'] for s in (1, 2, 3)], 64, {'th': F['th'], 'cal': F['cal']}, 'docs/app/attack-after.bin')
    c = torch.load('data/runs/part_b.pt', map_location='cpu'); pack(c['sd'], c['w'], {'th': c['th']}, 'docs/app/attack-during.bin')
