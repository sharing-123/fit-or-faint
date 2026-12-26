"""Baseline remover used by version 2. Smoothness-prior detrending (Tarvainen 2002), half-power point 0.5 Hz at 100 samples a second.
clean(x) takes millivolts, shape (batch, leads, 1000). Trailing zeros are padding and stay zero."""
import numpy as np, torch
LAM2 = 1 / (2 * np.sin(np.pi * .5 / 100)) ** 4; _H = {}
def matrix(n):
    D = np.diff(np.eye(n), 2, axis=0); return np.eye(n) - np.linalg.inv(np.eye(n) + LAM2 * D.T @ D)
def clean(x):
    n = x.shape[2] - (x.abs().amax(1) > 0).flip(1).float().argmax(1); y = torch.zeros_like(x)
    for k in torch.unique(n).tolist():
        if k not in _H: _H[k] = torch.from_numpy(matrix(k).astype(np.float32))
        g = n == k; y[g, :, :k] = x[g][:, :, :k] @ _H[k].to(x.device).T
    return y
