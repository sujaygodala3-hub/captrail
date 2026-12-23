"""Simulated demo scans for the Sentinel page (no real fingers), with their answer key.

  python si/train/make_demos.py si/demo

demo-good.png          in focus, no glare
demo-soft.png          the same finger, a little out of focus: the loops are easy to see, but most widths come out wrong
demo-blurry.png        the same finger, badly out of focus
demo-glare.png         the same finger with LED glare across the frame
demo-truth.png         the capillaries that were drawn (white on black), for the page's answer key
demo-a0..a4.jpg        a baseline visit: five captures in a row
demo-b0..b4.jpg        a follow-up visit: finger re-seated, two loops widened on purpose, five captures
truth.json             every number the demos were made with, so anyone can check Sentinel against it

Loops are drawn about as large in pixels as they look on the team's rig (about 8 px wide, 100 px apart)."""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import simdata as SD  # noqa: E402

UM = 1.6          # um per pixel of the demo scans
WIDEN = 1.5
BURST = 5


def look(rng, bg, **kw):
    return replace(SD.random_look(rng), px_um=UM, limb_len_scale=1.9, n_objects=(6, 6), contrast=(0.24, 0.30), texture=(0.005, 0.02),
                   bubbles=(0, 1), specks=(0, 2), illum=(0.05, 0.15), bg_names=(bg,), **{"glare": (0, 0), **kw})


def loops(r):
    return [dict(apex_px=[round(l["apex"][0]), round(l["apex"][1])], shape=l["cls"],
                 width_um=None if l["limb_px"] is None else round(l["limb_px"] * UM, 2)) for l in r["loops"]]


def png(a, path):
    Image.fromarray(a).save(path, optimize=True)


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    truth = dict(um_per_px=UM)
    rng = np.random.default_rng(2027)
    lk = look(rng, "peach")
    objs = SD.place(rng, lk)
    good = SD.render(np.random.default_rng(1), lk, objs, sigma_um=2.4, anatomy_seed=3)
    blurry = SD.render(np.random.default_rng(2), lk, objs, sigma_um=15.0, anatomy_seed=3)
    soft = SD.render(np.random.default_rng(2), lk, objs, sigma_um=8.0, anatomy_seed=3)
    glare = SD.render(np.random.default_rng(9), replace(lk, glare=(6, 6)), objs, sigma_um=2.4, anatomy_seed=3)
    png(good["img"], out / "demo-good.png")
    png(soft["img"], out / "demo-soft.png")
    png(blurry["img"], out / "demo-blurry.png")
    png(glare["img"], out / "demo-glare.png")
    png(((good["vessel"] >= 0.5) * 255).astype(np.uint8), out / "demo-truth.png")
    truth["demo-good"] = dict(blur_px=good["sigma_px"], loops=loops(good))
    truth["demo-soft"] = dict(blur_px=soft["sigma_px"])
    truth["demo-blurry"] = dict(blur_px=blurry["sigma_px"])
    truth["demo-glare"] = dict(blur_px=glare["sigma_px"], glare_frac=float((glare["glare"] > 0.5).mean()))

    rng = np.random.default_rng(31)
    lk = look(rng, "salmon")
    objs = SD.place(rng, lk)
    hair = [i for i, o in enumerate(objs) if o["truth"].get("limb_um") is not None]
    changed = hair[1:4:2][:2]
    objs_b = objs
    for i in changed:
        objs_b = SD.widen(objs_b, i, WIDEN)
    dx, dy = 22.0, -9.0
    objs_b = SD.shift_objs(objs_b, dx * UM, -dy * UM)
    base = None
    for v, ob, vseed, focus in (("a", objs, 11, 2.4), ("b", objs_b, 12, 2.8)):
        cap = np.random.default_rng(100 + vseed)
        for c in range(BURST):
            jx, jy = cap.normal(0, 2.0, 2) if c else (0.0, 0.0)
            r = SD.render(cap, lk, SD.shift_objs(ob, jx * UM, -jy * UM), sigma_um=focus * float(np.exp(cap.normal(0, 0.12))), anatomy_seed=5, visit_seed=vseed)
            Image.fromarray(r["img"]).save(out / f"demo-{v}{c}.jpg", quality=93)
            if base is None:
                base = r
    apex = loops(base)
    truth["demo-pair"] = dict(captures_per_visit=BURST, shift_px=[dx, dy], widened_by=WIDEN,
                              widened_loop_apex_px_in_baseline=[apex[i]["apex_px"] for i in changed], loops=len(objs),
                              note="All other loops are unchanged. Focus, lighting, oil and noise differ between the visits.")
    (out / "truth.json").write_text(json.dumps(truth, indent=2))
    print(json.dumps(truth, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
