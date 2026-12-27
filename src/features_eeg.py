"""python src/features_eeg.py train|tune|internal|siena|chb|helsinki   Signal features for every ten-second window, two seconds apart, each person also compared with their own recording."""
import sys, os, glob, json, time, numpy as np
from concurrent.futures import ProcessPoolExecutor
from train_eeg import load, split, windows, W
STEP = 200; BANDS = [(.5, 2), (2, 4), (4, 8), (8, 13), (13, 20), (20, 30), (30, 40)]; HAN = np.hanning(W).astype(np.float32); FR = np.fft.rfftfreq(W, .01)
def base(x):
    """x: 2 x time in background units. Returns windows x features. A channel that is not there gives NaN."""
    a = np.arange(0, x.shape[1] - W + 1, STEP); o = []; S = []
    for c in x:
        w = np.lib.stride_tricks.sliding_window_view(c, W)[::STEP]
        if not np.any(c): o.append(np.full((len(a), 17), np.nan, np.float32)); S.append(None); continue
        S.append(w); F = []
        for i in range(0, len(w), 512):
            q = w[i:i+512].astype(np.float32); m = q - q.mean(1, keepdims=True); p = np.abs(np.fft.rfft(m * HAN, axis=1)) ** 2; k = (FR >= .5) & (FR <= 40); T = p[:, k].sum(1) + 1e-6; d = np.diff(q, axis=1); sd = m.std(1) + 1e-3; n = p[:, k] / T[:, None]; cs = np.cumsum(n, 1)
            sub = np.abs(d).reshape(len(q), -1)[:, :990].reshape(len(q), 10, 99).mean(2)      # line length second by second
            F.append(np.column_stack([np.log(p[:, (FR >= l) & (FR < h)].sum(1) + 1e-3) for l, h in BANDS] + [np.log(np.abs(d).mean(1) + 1e-3), np.log(sd), np.minimum((m ** 4).mean(1) / sd ** 4, 50), np.log(np.abs(q).max(1) + 1e-3), (np.diff(np.signbit(m), axis=1) != 0).mean(1), -(n * np.log(n + 1e-9)).sum(1), FR[k][n.argmax(1)], n.max(1), FR[k][(cs > .9).argmax(1)], np.log(sub.min(1) + 1e-3)]))
        o.append(np.concatenate(F).astype(np.float32))
    r = np.full((len(a), 1), np.nan, np.float32)
    if S[0] is not None and S[1] is not None: u, v = (s - s.mean(1, keepdims=True) for s in S); r[:, 0] = (u * v).mean(1) / (u.std(1) * v.std(1) + 1e-6)
    return np.concatenate(o + [r], 1)
def full(x):
    """Raw features, each against the recording's own middle and spread, and against the minute before and the half minute around."""
    b = base(x); md = np.nanmedian(b, 0) if len(b) else 0; sp = np.nanmedian(np.abs(b - md), 0) * 1.4826 + 1e-2; z = np.clip((b - md) / sp, -15, 15); n = len(z); C = np.vstack([np.zeros((1, z.shape[1])), np.cumsum(np.nan_to_num(z), 0)]); i = np.arange(n)
    mean = lambda l, h: (lambda p, q: (C[q] - C[p]) / np.maximum(q - p, 1)[:, None])(np.clip(i + l, 0, n), np.clip(i + h + 1, 0, n)); ar = mean(-7, 7); wide = mean(-20, 20); pre = mean(-35, -5); g = np.where(np.isnan(z), np.nan, 1)
    return np.concatenate([b, z, ar * g, wide * g, (ar - pre) * g], 1).astype(np.float32)
def one(p):
    import warnings; warnings.filterwarnings('ignore'); return p, [([full(s) for s in x], windows(x.shape[2], sz, STEP)[1], k, sz, u) for x, sz, k, u in load(p)]
def names(s): return split()[s] if s in ('train', 'tune') else split()['test'] if s == 'internal' else sorted(os.path.basename(f)[:-4] for f in glob.glob(f"data/eeg/{dict(siena='PN', chb='chb', helsinki='hel')[s]}*.npz"))
if __name__ == '__main__':
    s = sys.argv[1]; assert s in ('train', 'tune'), 'test sets are read by evaluate_eeg.py'; t = time.time(); X, Y, P = [], [], []; R = np.random.RandomState(0)
    with ProcessPoolExecutor(5) as ex:
        for p, L in ex.map(one, names(s)):
            for sides, ov, k, sz, u in L:
                keep = np.where((ov >= .5) | ((ov == 0) & (R.rand(len(ov)) < .12)))[0]          # all seizure windows, one in eight quiet ones
                for f in sides: X.append(f[keep]); Y.append(ov[keep] >= .5); P += [p] * len(keep)
    X = np.concatenate(X); np.savez(f'data/runs/feat_{s}.npz', X=X, y=np.concatenate(Y), p=np.array(P)); print(s, X.shape, 'seizure windows', int(np.concatenate(Y).sum()), f'{time.time() - t:.0f}s')
