"""Fit or Faint in Python. The same networks as the web page, with numpy as the only requirement.

>>> import fit_or_faint as ff
>>> ff.read(ecg, fs=500)              # ecg: (leads, samples) in millivolts, or {"II": samples}
>>> ff.strip(lead_ii, fs=250)         # one lead during an attack
"""
import json, struct
from functools import lru_cache
from pathlib import Path
import numpy as np

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
FINDINGS = ["High-grade AV block", "First-degree block", "Bundle branch block", "Pre-excitation", "Long QT", "Ventricular beats", "Atrial arrhythmia", "Paced rhythm",
            "Ventricular hypertrophy", "Infarct or Q waves", "T-wave inversion", "Any rhythm red flag"]
__version__ = "1.0.0"
_here = Path(__file__).resolve().parent
APP = next(p for p in (_here / "fit_or_faint_models", _here / "docs" / "app") if (p / "attack-after.bin").exists())


@lru_cache
def _load(name):
    raw = (APP / name).read_bytes()
    n = struct.unpack("<I", raw[:4])[0]
    head, w = json.loads(raw[4:4 + n]), np.frombuffer(raw[4 + n:], np.float16).astype(np.float32)

    def walk(o):
        for v in (o.values() if isinstance(o, dict) else o):
            if isinstance(v, dict) and "w" in v and isinstance(v["w"], list):
                v["w"], v["b"] = (w[v[k][0]:v[k][0] + v[k][1]] for k in ("w", "b"))
            elif isinstance(v, (dict, list)):
                walk(v)
    walk(head["nets"])
    return head


def _conv(x, c):
    k, s, g = c["k"], c["s"], c["g"]
    w = c["w"].reshape(g, c["o"] // g, c["i"] // g, k)
    if k > 1:
        x = np.pad(x, ((0, 0), (k // 2, k // 2)))
    v = np.lib.stride_tricks.sliding_window_view(x, k, axis=1)[:, ::s]
    v = v.reshape(g, c["i"] // g, v.shape[1], k)
    y = np.einsum("goik,gitk->got", w, v, optimize=True)
    return y.reshape(c["o"], -1) + c["b"][:, None]


def _dense(x, c):
    return c["w"].reshape(c["o"], c["i"]) @ x + c["b"]


def _pool(x, s):
    n = -(-x.shape[1] // s)
    return np.stack([x[:, i * s:(i + 1) * s].mean(1) for i in range(n)], 1)


def _net(n, x):
    x = np.clip(x, -5, 5)
    on = (np.abs(x).max(1, keepdims=True) > 0) * np.ones_like(x)
    h = np.maximum(_conv(np.concatenate([x, on]), n["stem"]), 0)
    for b in n["blocks"]:
        y = np.maximum(_conv(h, b["c1"]), 0)
        y = _conv(np.maximum(_conv(y, b["c2"]), 0), b["c3"])
        e = _dense(np.maximum(_dense(y.mean(1), b["se"][0]), 0), b["se"][1])
        y = y / (1 + np.exp(-e))[:, None]
        if "sk" in b:
            h = _conv(_pool(h, b["pool"]) if b["pool"] > 1 else h, b["sk"])
        h = np.maximum(y + h, 0)
    a = _conv(h, n["att"])[0]
    a = np.exp(a - a.max())
    return _dense(np.concatenate([h.mean(1), h.max(1), h @ (a / a.sum())]), n["fc"])


def to_100hz(x, fs):
    """Average down, or interpolate up, to 100 samples a second."""
    x = np.asarray(x, np.float32)
    if fs == 100:
        return x
    n, r = int(len(x) / fs * 100), fs / 100
    if r < 1:
        return np.interp(np.arange(n) * r, np.arange(len(x)), x).astype(np.float32)
    c, i = np.r_[0, np.cumsum(x, dtype=np.float64)], np.arange(n)
    a = np.maximum(0, np.ceil(i * r - r / 2)).astype(int)
    b = np.minimum(len(x), np.ceil(i * r + r / 2)).astype(int)
    return ((c[b] - c[a]) / (b - a)).astype(np.float32)


@lru_cache
def _smoother(n):
    d = np.diff(np.eye(n), 2, axis=0)
    return np.linalg.inv(np.eye(n) + d.T @ d / (2 * np.sin(np.pi * .5 / 100)) ** 4)


def detrend(x):
    """Remove baseline wander below 0.5 Hz (smoothness prior, Tarvainen 2002). x is sampled at 100 Hz."""
    return (x - _smoother(len(x)) @ x).astype(np.float32) if len(x) > 4 else x


def _input(ecg, fs):
    x = np.zeros((12, 1000), np.float32)
    items = ecg.items() if isinstance(ecg, dict) else zip(LEADS, np.atleast_2d(ecg))
    if not isinstance(ecg, dict) and len(np.atleast_2d(ecg)) != 12:
        raise ValueError('Give all 12 leads in the usual order, or a dict such as {"II": samples}.')
    for k, v in items:
        v = to_100hz(v, fs)[:1000]
        x[LEADS.index(k), :len(v)] = detrend(v)
    return x


def read(ecg, fs=500):
    """ECG after an attack. Returns {finding: {"risk", "flag"}}; the last entry is the overall red flag."""
    x, m = _input(ecg, fs), _load("attack-after.bin")
    leads = np.abs(x).max(1) > 0
    mode = "12" if leads.sum() >= 10 else "II" if leads[1] else "I"
    z = np.mean([_net(n, x) for n in m["nets"]], 0)
    cal, th = np.array(m["cal"][mode]), m["th"][mode]
    p = 1 / (1 + np.exp(-(cal[:, 0] * z + cal[:, 1])))
    return {f: {"risk": round(float(p[j]), 3), "flag": bool(z[j] > th[j])} for j, f in enumerate(FINDINGS)}


def strip(x, fs=250):
    """One lead during an attack. True when ten seconds look like a ventricular rhythm."""
    m, x = _load("attack-during.bin"), to_100hz(x, fs)[:1000]
    if len(x) < 1000:
        raise ValueError("Ten seconds are needed.")
    pad = np.pad(x, 30, mode="edge")
    c = np.r_[0, np.cumsum(pad, dtype=np.float64)]
    h = x - ((c[60:] - c[:-60])[:1000] / 60)
    y = np.zeros((12, 1000), np.float32)
    y[1] = h / (h.std() + 1e-3) * .25
    return bool(np.mean([_net(n, y)[0] for n in m["nets"]]) > m["th"])


def samples():
    """Real recordings that ship with the page, as (name, leads in millivolts at 100 Hz, source)."""
    import base64
    s = json.loads((APP / "samples.json").read_text())
    get = lambda q: {LEADS[k]: v / 1000 for k, v in zip(q["leads"], np.frombuffer(base64.b64decode(q["d"]), "<i2").reshape(len(q["leads"]), -1).astype(np.float32))}
    return {k: [(q["en"], get(q), q["src"]) for q in s[k]] for k in s}
