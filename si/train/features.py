"""NumPy mirror of si/sentinel-core.js prepare() and features(). Must stay identical:
tests/sentinel-core.test.mjs compares both on the same image."""
from __future__ import annotations

import math

import numpy as np

WORK_W = 320
FEATURE_NAMES = ['flat', 'flat_s1', 'flat_s2', 'ridge_1', 'ridge_1.6', 'ridge_2.5', 'ridge_4', 'dog_1_4', 'dog_2_8',
                 'red', 'red_s2', 'lum', 'sat', 'lum_s3', 'grad', 'lstd', 'log_scale', 'dog_raw', 'grad_4']


def prepare(rgb):
    H, W = rgb.shape[:2]
    k = max(1, int(math.floor(W / WORK_W + 0.5)))   # JS Math.round
    w, h = W // k, H // k
    x = rgb[: h * k, : w * k].astype(np.float64).reshape(h, k, w, k, 3).sum((1, 3)) / (255.0 * k * k)
    x = x.astype(np.float32)
    return dict(w=w, h=h, k=k, R=x[..., 0], G=x[..., 1], B=x[..., 2])


def _kernel(sigma):
    r = int(math.ceil(3 * sigma))
    i = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-(i * i) / (2 * sigma * sigma))
    return k / k.sum(), r


def blur(a, sigma):
    if not sigma > 0:
        return a.astype(np.float32).copy()
    k, r = _kernel(sigma)
    p = np.pad(a.astype(np.float64), ((0, 0), (r, r)), mode="edge")
    t = np.zeros(a.shape, np.float64)
    for i in range(2 * r + 1):
        t += k[i] * p[:, i:i + a.shape[1]]
    t = t.astype(np.float32).astype(np.float64)
    p = np.pad(t, ((r, r), (0, 0)), mode="edge")
    o = np.zeros(a.shape, np.float64)
    for i in range(2 * r + 1):
        o += k[i] * p[i:i + a.shape[0], :]
    return o.astype(np.float32)


def _sh(a, dx, dy):
    """a[y+dy, x+dx] with clamp-to-edge."""
    p = np.pad(a, 1, mode="edge")
    h, w = a.shape
    return p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w].astype(np.float64)


def ridge(F, sigma):
    S = blur(F, sigma)
    c = S.astype(np.float64)
    hxx = _sh(S, 1, 0) + _sh(S, -1, 0) - 2 * c
    hyy = _sh(S, 0, 1) + _sh(S, 0, -1) - 2 * c
    hxy = (_sh(S, 1, 1) - _sh(S, 1, -1) - _sh(S, -1, 1) + _sh(S, -1, -1)) / 4
    m, d = (hxx + hyy) / 2, np.sqrt(((hxx - hyy) / 2) ** 2 + hxy ** 2)
    return (sigma * sigma * (m + d)).astype(np.float32)


def mad(a):
    s = np.sort(a.astype(np.float32).ravel())
    med = s[len(s) >> 1]
    d = np.sort(np.abs(a.astype(np.float32).ravel() - med).astype(np.float32))
    return 1.4826 * float(d[len(d) >> 1]) + 1e-4


def features(img):
    R, G, B = (img[c].astype(np.float64) for c in "RGB")
    L = (0.3 * R + 0.59 * G + 0.11 * B).astype(np.float32)
    q = ((R - G) / (R + G + 1e-3)).astype(np.float32)
    mx, mn = np.maximum(np.maximum(R, G), B), np.minimum(np.minimum(R, G), B)
    sat = ((mx - mn) / (mx + 1e-3)).astype(np.float32)
    bgL = blur(L, 10)
    F = (L / np.maximum(bgL, 1e-3)).astype(np.float32)
    qf = (q - blur(q, 10)).astype(np.float32)
    F1, F2, F4, F8 = blur(F, 1), blur(F, 2), blur(F, 4), blur(F, 8)
    r1, r16, r25, r4 = ridge(F, 1), ridge(F, 1.6), ridge(F, 2.5), ridge(F, 4)
    dog1 = (F1.astype(np.float64) - F4).astype(np.float32)
    dog2 = (F2.astype(np.float64) - F8).astype(np.float32)
    s = mad(dog1)
    qf2, L3, B15 = blur(qf, 2), blur(L, 3), blur(F, 1.5)
    m2 = blur((F.astype(np.float64) ** 2).astype(np.float32), 4)
    gx = (_sh(B15, 1, 0) - _sh(B15, -1, 0)) / 2
    gy = (_sh(B15, 0, 1) - _sh(B15, 0, -1)) / 2
    f64 = lambda a: a.astype(np.float64)
    cols = [(f64(F) - 1) / s, (f64(F1) - 1) / s, (f64(F2) - 1) / s, f64(r1) / s, f64(r16) / s, f64(r25) / s, f64(r4) / s,
            f64(dog1) / s, f64(dog2) / s, f64(qf), f64(qf2), f64(L), f64(sat), f64(L3), np.hypot(gx, gy) / s,
            np.sqrt(np.maximum(f64(m2) - f64(F4) * f64(F4), 0)) / s, np.full(F.shape, math.log(s)), f64(dog1),
            np.hypot((_sh(F4, 1, 0) - _sh(F4, -1, 0)) / 2, (_sh(F4, 0, 1) - _sh(F4, 0, -1)) / 2) / s]
    X = np.stack(cols, -1).astype(np.float32)
    return X, s
