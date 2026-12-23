"""Simulated follow-up visits with a burst of captures per visit, for the burst change network.

  python si/train/gen_bursts.py OUT_DIR [--train 200] [--test 120] [--frames 5] [--workers 2]

Same finger model as gen.py's pairs (35% of measurable loops widened by 1.3 to 1.7x or narrowed to 0.6 to 0.77x,
finger re-seated between visits). Within one visit the captures share skin, lighting and oil. They differ in focus
(about 15%), a few pixels of finger movement, sensor noise and JPEG. Seeds do not overlap with gen.py."""
from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import simdata as SD  # noqa: E402
from gen import K, save  # noqa: E402

SEED = dict(bursts_train=300_000, bursts_test=400_000)


def burst(args):
    out, split, i, n = args
    if (Path(out) / split / f"burst_{i:03d}_b{n - 1}.json").exists():      # already made: a stopped run can be resumed
        return i
    rng = np.random.default_rng(SEED[split] + i)
    look = SD.replace(SD.random_look(rng), glare=(0, 0))
    objs = SD.place(rng, look)
    factors, objs_b = [], objs
    for j, o in enumerate(objs):
        f = 1.0
        if o["truth"].get("limb_um") is not None and rng.random() < 0.35:
            f = float(rng.uniform(1.3, 1.7)) if rng.random() < 0.6 else float(rng.uniform(0.6, 0.77))
            objs_b = SD.widen(objs_b, j, f)
        factors.append(f)
    dx, dy = rng.uniform(-60, 60), rng.uniform(-30, 30)
    objs_b = SD.shift_objs(objs_b, dx * look.px_um, -dy * look.px_um)
    anat = int(rng.integers(1 << 30))
    for v, obj in (("a", objs), ("b", objs_b)):
        vseed = int(rng.integers(1 << 30))
        focus = float(np.exp(rng.uniform(np.log(1.5), np.log(6.0))))          # this visit's typical focus blur, um
        for c in range(n):
            jx, jy = rng.normal(0, 2.0, 2) if c else (0.0, 0.0)               # small movements between captures, px
            r = SD.render(rng, look, SD.shift_objs(obj, jx * look.px_um, -jy * look.px_um),
                          sigma_um=focus * float(np.exp(rng.normal(0, 0.15))), anatomy_seed=anat, visit_seed=vseed)
            save(Path(out) / split, f"burst_{i:03d}_{v}{c}", r,
                 dict(factors=factors, shift_px=[(dx * (v == "b") + jx) / K, (dy * (v == "b") + jy) / K]))
    return i


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--train", type=int, default=200)
    ap.add_argument("--test", type=int, default=120)
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    jobs = [(a.out, "bursts_train", i, a.frames) for i in range(a.train)] + [(a.out, "bursts_test", i, a.frames) for i in range(a.test)]
    with Pool(a.workers) as p:
        for n, _ in enumerate(p.imap_unordered(burst, jobs)):
            if n % 20 == 0:
                print("bursts", n, flush=True)
    print("done")
