"""Simulated demo scans for the Sentinel page (no real fingers).

  python si/train/make_demos.py si/demo

demo-good.png     in focus, no glare
demo-blurry.png   the same kind of finger, badly out of focus
demo-glare.png    LED glare across part of the frame
demo-pair-a/b     the same capillaries scanned twice: finger re-seated, two loops widened on purpose
truth.json        what was simulated, so anyone can check Sentinel against it"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import simdata as SD  # noqa: E402


def look(rng, **kw):
    lk = SD.random_look(rng)
    return replace(lk, px_um=0.9, limb_len_scale=1.4, n_objects=(6, 7), bubbles=(0, 1), specks=(0, 2), **kw)


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    truth = {}
    rng = np.random.default_rng(2027)
    lk = look(rng, glare=(0, 0), contrast=(0.22, 0.26), bg_names=("peach",))
    objs = SD.place(rng, lk)
    good = SD.render(rng, lk, objs, sigma_um=2.0)
    Image.fromarray(good["img"]).save(out / "demo-good.png", optimize=True)
    truth["demo-good"] = dict(blur_px=good["sigma_px"], loops=len(objs), glare=False)
    blurry = SD.render(rng, lk, objs, sigma_um=11.0)
    Image.fromarray(blurry["img"]).save(out / "demo-blurry.png", optimize=True)
    truth["demo-blurry"] = dict(blur_px=blurry["sigma_px"], loops=len(objs), glare=False)
    lk_g = replace(lk, glare=(4, 4))
    glare = SD.render(np.random.default_rng(25), lk_g, objs, sigma_um=2.0)
    Image.fromarray(glare["img"]).save(out / "demo-glare.png", optimize=True)
    truth["demo-glare"] = dict(blur_px=glare["sigma_px"], loops=len(objs), glare_frac=float((glare["glare"] > 0.5).mean()))

    rng = np.random.default_rng(31)
    lk = look(rng, glare=(0, 0), contrast=(0.22, 0.26), bg_names=("salmon",))
    objs = SD.place(rng, lk)
    hair = [i for i, o in enumerate(objs) if o["truth"].get("limb_um") is not None]
    changed = hair[1:4:2][:2]                       # two loops, widened by 50%
    objs_b = objs
    for i in changed:
        objs_b = SD.widen(objs_b, i, 1.5)
    dx, dy = 22.0, -9.0                              # finger re-seated: pixels
    objs_b = SD.shift_objs(objs_b, dx * lk.px_um, -dy * lk.px_um)
    a = SD.render(rng, lk, objs, sigma_um=2.0, anatomy_seed=5)
    b = SD.render(rng, lk, objs_b, sigma_um=2.4, anatomy_seed=5)
    Image.fromarray(a["img"]).save(out / "demo-pair-a.png", optimize=True)
    Image.fromarray(b["img"]).save(out / "demo-pair-b.png", optimize=True)
    apex = [[round(l["apex"][0]), round(l["apex"][1])] for l in a["loops"]]
    truth["demo-pair"] = dict(shift_px=[dx, dy], widened_by=1.5, widened_loop_apex_px_in_baseline=[apex[i] for i in changed],
                              loops=len(objs), note="All other loops are unchanged. New noise, focus and lighting in the follow-up.")
    (out / "truth.json").write_text(json.dumps(truth, indent=2))
    print(json.dumps(truth, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
