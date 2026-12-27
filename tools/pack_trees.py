"""python tools/pack_trees.py model.txt out.bin   LightGBM model to the small binary that docs/app/trees.js reads."""
import sys, json, struct, numpy as np, lightgbm as lgb
def pack(src, dst, **meta):
    m = lgb.Booster(model_file=src); cols = json.load(open(src.replace('.txt', '.json')))['cols']; J = m.dump_model(); R, N = [], []
    for t in J['tree_info']:
        a = len(N); R.append(a)
        def add(q):
            i = len(N); N.append(None)
            if 'leaf_value' in q: N[i] = (0., q['leaf_value'], q.get('leaf_count', 0), -1, 0, 0, 0); return i - a
            assert q['decision_type'] == '<='; l = add(q['left_child']); r = add(q['right_child']); nan = q['missing_type'] == 'NaN'; N[i] = (q['threshold'], 0., q['internal_count'], cols[q['split_feature']], l, r, int(q['default_left'] if nan else 0. <= q['threshold'])); return i - a
        add(t['tree_structure'])
    h = json.dumps(dict(roots=R, nodes=len(N), width=175, **meta)).encode(); z = list(zip(*N)); b = b''.join(np.array(v, T).tobytes() for v, T in zip(z, ('<f8', '<f4', '<f4', '<i2', '<u2', '<u2', 'u1'))); open(dst, 'wb').write(struct.pack('<I', len(h)) + h + b); print(dst, len(R), 'trees', round((len(h) + len(b)) / 1e6, 2), 'MB')
if __name__ == '__main__': pack(*sys.argv[1:3])
