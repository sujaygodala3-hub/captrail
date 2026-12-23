"""How does Sentinel hold up when loops look smaller than in training? Frames at several microscope scales.

  python si/train/scale_sweep.py OUT_DIR [N]

Training frames were drawn at 0.65 to 1.25 um per pixel. A real setup may read a coarser scale (the Captrail
rig reads 3.745), which makes every loop smaller in pixels. In-focus frames, exact truth."""
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import simdata as SD  # noqa: E402
import gen  # noqa: E402
import train as T  # noqa: E402

out, n = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 24
mode = sys.argv[3] if len(sys.argv) > 3 else "native"
rows = []
for px in (0.9, 1.25, 1.75, 2.5, 3.745):
    split = f"scale_{px}"
    for i in range(n):
        if (out / split / f"{split}_{i:04d}.json").exists():
            continue
        rng = np.random.default_rng(500_000 + i)
        look = replace(SD.random_look(rng), px_um=px, glare=(0, 0), contrast=(0.12, 0.40), n_objects=(int(3 * px / 0.9), int(9 * px / 0.9)))
        r = SD.render(rng, look, SD.place(rng, look), sigma_um=float(rng.uniform(1.5, 3.0)))
        gen.save(out / split, f"{split}_{i:04d}", r, dict(enhanced=False, blank=False))
    recs = T.run_js(HERE.parent / "model" / "sentinel-v1.json", out, split, out / f"{split}.jsonl")
    tp = fp = nt = 0
    err = []
    for r in recs:
        m = T.match(r)
        tp += len(m); fp += len(r["loops"]) - len(m); nt += sum(T.visible(t) for t in r["truth"])
        err += [abs(l["widthUm"] - 2 * t["limb"]) / (2 * t["limb"]) for l, t in m if t["limb"] and l["widthUm"]]
    rows.append(dict(um_per_px=px, frames=len(recs), true_loops=nt, recall=round(min(tp / nt, 1), 3), precision=round(tp / max(tp + fp, 1), 3),
                     width_err=round(float(np.median(err)), 3) if err else None, retake=round(np.mean([r["quality"]["verdict"] == "RETAKE" for r in recs]), 3)))
    print(rows[-1], flush=True)
(out / f"scale_{mode}.json").write_text(json.dumps(rows, indent=1))
