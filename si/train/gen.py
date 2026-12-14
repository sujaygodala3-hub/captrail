"""Generate the synthetic training and test sets for Captrail Sentinel.

  python si/train/gen.py OUT_DIR [--train 360] [--test 120] [--pairs 60] [--workers 2]

Writes raw RGB frames (*.rgb, uint8, row-major), working-resolution labels (*.lab: 0 skin, 1 capillary,
2 glare) and one truth JSON per frame. Nothing here comes from a real finger."""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import simdata as SD  # noqa: E402

K = 2  # 640 -> 320 working image


def labels(r):
    h, w = r["img"].shape[:2]
    v = r["vessel"][: h // K * K, : w // K * K].reshape(h // K, K, w // K, K).mean((1, 3))
    g = r["glare"][: h // K * K, : w // K * K].reshape(h // K, K, w // K, K).mean((1, 3))
    lab = np.zeros(v.shape, np.uint8)
    lab[v >= 0.4] = 1
    lab[g >= 0.5] = 2
    return lab


def loops_truth(r):
    out = []
    for l in r["loops"]:
        out.append(dict(i=l["i"], cls=l["cls"], apex=[l["apex"][0] / K, l["apex"][1] / K],
                        box=[v / K for v in l["box_px"]],
                        limb=None if l["limb_px"] is None else l["limb_px"] / K,
                        total=None if l["total_px"] is None else l["total_px"] / K))
    return out


def save(out, name, r, extra):
    out.mkdir(parents=True, exist_ok=True)
    r["img"].astype(np.uint8).tofile(out / f"{name}.rgb")
    labels(r).tofile(out / f"{name}.lab")
    h, w = r["img"].shape[:2]
    meta = dict(name=name, W=w, H=h, sigma_px=r["sigma_px"] / K, sigma_px_full=r["sigma_px"], contrast=r["contrast"],
                **r["meta"], loops=loops_truth(r), **extra)
    (out / f"{name}.json").write_text(json.dumps(meta))


def frame(args):
    out, split, i = args
    rng = np.random.default_rng(10_000 * (split == "test") + 50_000 * (split == "val") + i)
    look = SD.random_look(rng)
    blank = rng.random() < 0.05
    objs = [] if blank else SD.place(rng, look)
    r = SD.render(rng, look, objs)
    enh = bool(rng.random() < 0.35)
    if enh:
        r["img"] = SD.enhanced_look(rng, r["img"])
    save(Path(out) / split, f"{split}_{i:04d}", r, dict(enhanced=enh, blank=blank))
    return i


def pair(args):
    out, i, split = args
    rng = np.random.default_rng((90_000 if split == "pairs" else 70_000) + i)
    look = SD.random_look(rng)
    look = SD.replace(look, glare=(0, 0), sigma_um=(1.5, 6.0))     # follow-up scans that passed the quality gate
    objs = SD.place(rng, look)
    factors = []
    objs_b = objs
    for j, o in enumerate(objs):
        f = 1.0
        if o["truth"].get("limb_um") is not None and rng.random() < 0.35:
            f = float(rng.uniform(1.3, 1.7)) if rng.random() < 0.6 else float(rng.uniform(0.6, 0.77))
            objs_b = SD.widen(objs_b, j, f)
        factors.append(f)
    dx, dy = rng.uniform(-60, 60), rng.uniform(-30, 30)                 # finger re-seated: shift in um
    objs_b = SD.shift_objs(objs_b, dx * look.px_um, -dy * look.px_um)  # y up in um, y down in px
    anat = int(rng.integers(1 << 30))                                  # same finger: same loop depths in both visits
    a = SD.render(rng, look, objs, anatomy_seed=anat)
    b = SD.render(rng, look, objs_b, anatomy_seed=anat)
    d = Path(out) / split
    save(d, f"pair_{i:03d}_a", a, dict(factors=factors))
    save(d, f"pair_{i:03d}_b", b, dict(factors=factors, shift_px=[dx / K, dy / K]))
    return i


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--train", type=int, default=360)
    ap.add_argument("--val", type=int, default=60)
    ap.add_argument("--test", type=int, default=120)
    ap.add_argument("--pairs", type=int, default=60)
    ap.add_argument("--train-pairs", type=int, default=0)
    ap.add_argument("--only-pairs", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    jobs = [(a.out, "train", i) for i in range(a.train)] + [(a.out, "val", i) for i in range(a.val)] + [(a.out, "test", i) for i in range(a.test)]
    if a.only_pairs:
        jobs = []
    pj = [(a.out, i, "pairs") for i in range(a.pairs)] + [(a.out, i, "pairs_train") for i in range(a.train_pairs)]
    with Pool(a.workers) as p:
        for n, _ in enumerate(p.imap_unordered(frame, jobs, chunksize=4)):
            if n % 50 == 0:
                print("frames", n, flush=True)
        for n, _ in enumerate(p.imap_unordered(pair, pj, chunksize=2)):
            if n % 20 == 0:
                print("pairs", n, flush=True)
    print("done")
