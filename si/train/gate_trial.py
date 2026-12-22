"""Does Sentinel's Scan Check keep wrong numbers away from a clinician? A head-to-head on simulated fingers.

  python si/train/gate_trial.py OUT_DIR [--fingers 150] [--tune 50] [--same 60] [--workers 4]

Protocol, written before the full run:
  * One simulated finger, five tries at a scan. The tries share the finger. Each has its own focus (sharp to badly
    out of focus, as in training), its own light and oil, and a 45% chance of up to two LED glare spots.
  * Every policy sees the same five images and uses the same loop measurement (sentinel-core.js), so the only
    thing that differs is which scan gets measured, if any:
      first      measure the first try
      october    what Captrail did before Sentinel: keep the try with the highest sharpness score. It never refuses
      tuned      the same score with the best cut-off we could find for it on separate tuning fingers
      sentinel   keep the try with the least estimated blur among those that pass Scan Check, refuse if none pass
  * Wrong number (primary outcome): a width that is off by more than 25%, or a width reported where there is no loop.
    25% is about the smallest change the Change Tracker is asked to find. Loops with no single true width are left out.
  * Also reported: fingers refused, and correct widths per finger, because refusing everything would score perfectly.
  * One change after an 8-finger smoke test, before any full run: "october" first refused scores of 300 or less, the app's
    "too blurry" note. No simulated frame reached 300 and the app lets you measure anyway, so refusing everything would have
    been an unfair opponent. "october" now never refuses, as in the app.
  * One planned outcome could not be computed: how often each check picks a try with glare over 15% of the frame. The worst
    try had 13%. So the main run is mostly a test of focus, and says little about heavy glare.
  * Added after seeing the main result, as a fairness check: "same_light". The main tries differ in light and oil, which also
    moves the old sharpness score. Here all five tries share one light and one drop of oil, have no glare, and differ only
    in focus, a few pixels of movement and noise, like frames taken seconds apart. That is the easiest case for the old score,
    and the closest to the live "Best of 8". (Its first run had a bug: all five tries shared one focus. Fixed and rerun.)
  * Intervals come from resampling whole fingers. Seeds are not shared with any training, validation or test set.
Simulated scans only. This says nothing yet about real fingers."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import simdata as SD  # noqa: E402
from gen import save  # noqa: E402
from train import match  # noqa: E402

SEED = dict(gate_tune=700_000, gate_test=800_000, gate_same=900_000)
TRIES, WRONG = 5, 0.25


def finger(args):
    out, split, i = args
    if (Path(out) / split / f"f{i:03d}_{TRIES - 1}.json").exists():
        return i
    rng = np.random.default_rng(SEED[split] + i)
    look = SD.random_look(rng)
    objs, anat = SD.place(rng, look), int(rng.integers(1 << 30))
    same = split == "gate_same"                       # every try under one light, one drop of oil and no glare
    vseed = int(rng.integers(1 << 30)) if same else None
    for t in range(TRIES):
        lk = replace(look, glare=(0, 2) if not same and rng.random() < 0.45 else (0, 0))
        # render() would draw focus from the shared visit seed, so give each same-light try its own
        focus = float(np.exp(rng.uniform(*np.log(look.sigma_um)))) if same else None
        r = SD.render(rng, lk, SD.shift_objs(objs, rng.normal(0, 8) * look.px_um, rng.normal(0, 5) * look.px_um), sigma_um=focus, anatomy_seed=anat, visit_seed=vseed)
        save(Path(out) / split, f"f{i:03d}_{t}", r, dict(blank=False, glare_frac=float((r["glare"] > 0.5).mean())))
    return i


def widths(rec):
    """(correct, off by more than 25%, not a loop) for the widths reported on one scan."""
    m = match(rec)
    seen = {tuple(l["apex"]) for l, _ in m}
    err = [abs(l["widthUm"] - 2 * t["limb"]) / (2 * t["limb"]) for l, t in m if t["limb"] is not None and l["widthUm"] is not None]
    ghost = sum(l["widthUm"] is not None and tuple(l["apex"]) not in seen for l in rec["loops"])
    return np.array([sum(e <= WRONG for e in err), sum(e > WRONG for e in err), ghost])


def choose(policy, tries, cutoff=None):
    if policy == "first":
        return tries[0]
    if policy == "sentinel":
        ok = [r for r in tries if r["quality"]["verdict"] != "RETAKE"]
        return min(ok, key=lambda r: r["quality"]["blurPx"]) if ok else None
    best = max(tries, key=lambda r: r["sharpness"])
    return best if policy == "october" or best["sharpness"] > cutoff else None


def table(fingers, policy, cutoff=None):
    return np.array([[*(widths(c) if c else (0, 0, 0)), c is None] for c in (choose(policy, f, cutoff) for f in fingers)], float)


def summary(T):
    def at(t):
        n = t[:, :3].sum()
        return (t[:, 1:3].sum() / n if n else np.nan), t[:, 0].sum() / len(t), t[:, 3].mean()
    rng = np.random.default_rng(0)
    bs = np.array([at(T[rng.integers(0, len(T), len(T))]) for _ in range(2000)])
    ci = np.nanpercentile(bs, [2.5, 97.5], axis=0).T
    keys = ("wrong_share", "correct_per_finger", "refused")
    c, off, ghost = T[:, :3].sum(0)
    return dict(widths=int(c + off + ghost), correct=int(c), off_by_more_than_25pct=int(off), not_a_loop=int(ghost),
                **{k: float(v) for k, v in zip(keys, at(T))}, **{k + "_ci95": [float(x) for x in ci[j]] for j, k in enumerate(keys)})


def gap(fingers):
    """October's share of wrong widths minus Sentinel's, on the same fingers."""
    S, O = table(fingers, "sentinel"), table(fingers, "october")
    share = lambda t: t[:, 1:3].sum() / t[:, :3].sum()
    rng = np.random.default_rng(0)
    d = [share(O[k]) - share(S[k]) for k in (rng.integers(0, len(S), len(S)) for _ in range(2000))]
    return dict(wrong_share=float(share(O) - share(S)), ci95=[float(x) for x in np.percentile(d, [2.5, 97.5])])


def load(out, split, workers):
    parts = [out / f"{split}.{i}.jsonl" for i in range(workers)]
    ps = [subprocess.Popen(["node", str(HERE / "gate_trial.mjs"), str(HERE.parent / "model/sentinel-v1.json"), str(out / split), str(p), f"{i}/{workers}"]) for i, p in enumerate(parts)]
    if any([p.wait() for p in ps]):
        raise SystemExit("gate_trial.mjs failed")
    by = {}
    for r in sorted((json.loads(l) for p in parts for l in p.read_text().splitlines()), key=lambda r: r["name"]):
        by.setdefault(r["name"][:4], []).append(r)
    return list(by.values())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--fingers", type=int, default=150)
    ap.add_argument("--tune", type=int, default=50)
    ap.add_argument("--same", type=int, default=60)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out)
    with Pool(a.workers) as p:
        list(p.imap_unordered(finger, [(a.out, "gate_tune", i) for i in range(a.tune)] + [(a.out, "gate_test", i) for i in range(a.fingers)]
                              + [(a.out, "gate_same", i) for i in range(a.same)]))
    tune, test, same = (load(out, s, a.workers) for s in ("gate_tune", "gate_test", "gate_same"))
    # the fairest version of the old score: the cut-off with the most correct minus wrong widths on the tuning fingers
    cuts = sorted({0, *(r["sharpness"] for f in tune for r in f)})
    net = [(lambda T: T[:, 0].sum() - T[:, 1:3].sum())(table(tune, "tuned", c)) for c in cuts]
    cutoff = cuts[int(np.argmax(net))]
    res = dict(data="simulated fingers, not used in training or in the main test set", fingers=len(test), tries=TRIES, wrong_means="off by more than 25%, or not a loop",
               tuned_cutoff=float(cutoff), policies={p: summary(table(test, p, cutoff)) for p in ("first", "october", "tuned", "sentinel")})
    res["october_minus_sentinel"] = gap(test)
    res["max_glare_frac"] = max(r["glare_frac"] for f in test for r in f)
    res["same_light"] = dict(note="added after the main result: tries differ only in focus, small movement and noise", fingers=len(same),
                             policies={p: summary(table(same, p, cutoff)) for p in ("first", "october", "tuned", "sentinel")}, october_minus_sentinel=gap(same))
    (out / "gate-trial.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
