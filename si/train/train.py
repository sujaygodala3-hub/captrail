"""Train Captrail Sentinel on physics-simulated frames and export one JSON model for the browser.

  python si/train/train.py pixel  DATA OUT_DIR      # 1. pixel network (skin / capillary / glare)
  python si/train/train.py heads  DATA OUT_DIR      # 2. focus and width-calibration models
  python si/train/train.py change BURSTS OUT_DIR    # 3. change networks: one capture per visit, and a burst of captures
  python si/train/train.py eval   DATA OUT_DIR      # 4. test-set metrics (runs the website's own JS)

DATA comes from gen.py, BURSTS from gen_bursts.py. OUT_DIR gets sentinel-v1.json (the model) and metrics.json.
Only synthetic frames are used. Test frames and pairs are never seen in training."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import features as FT  # noqa: E402

MAX_BLUR = 2.0        # working px (sigma). Beyond it a scan is sent back: RETAKE


def frames(data, split):
    d = Path(data) / split
    for j in sorted(d.glob("*.json")):
        m = json.loads(j.read_text())
        img = np.fromfile(d / f"{m['name']}.rgb", np.uint8).reshape(m["H"], m["W"], 3)
        lab = np.fromfile(d / f"{m['name']}.lab", np.uint8)
        yield m, img, lab


def export_mlp(clf, scaler, final):
    return dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(), final=final,
                layers=[dict(**{"in": int(W.shape[0]), "out": int(W.shape[1])}, W=W.ravel().round(7).tolist(), b=b.round(7).tolist())
                        for W, b in zip(clf.coefs_, clf.intercepts_)])


def sample(data, split, rng, per_frame=(2500, 800, 2500)):
    Xs, ys = [], []
    for m, img, lab in frames(data, split):
        X, _ = FT.features(FT.prepare(img))
        X = X.reshape(-1, X.shape[-1])
        for c, k in zip((1, 2, 0), per_frame):
            idx = np.flatnonzero(lab == c)
            if not len(idx):
                continue
            if c == 0:      # half the skin samples are hard negatives: ridge-like skin (bubble rims, streaks, colour edges)
                r = X[idx, 5]
                hard = idx[r > np.percentile(r, 90)]
                idx = np.concatenate([rng.choice(idx, min(k // 2, len(idx)), replace=False), rng.choice(hard, min(k // 2, len(hard)), replace=False)])
            else:
                idx = rng.choice(idx, min(k, len(idx)), replace=False)
            Xs.append(X[idx]); ys.append(np.full(len(idx), c, np.uint8))
    return np.concatenate(Xs), np.concatenate(ys)


def pixel(data, out):
    rng = np.random.default_rng(0)
    t = time.time()
    X, y = sample(data, "train", rng)
    print("train pixels", X.shape, np.bincount(y), f"{time.time() - t:.0f}s", flush=True)
    sc = StandardScaler().fit(X)
    clf = MLPClassifier(hidden_layer_sizes=(32, 24), activation="relu", alpha=1e-4, batch_size=1024, learning_rate_init=2e-3,
                        max_iter=40, early_stopping=True, validation_fraction=0.1, n_iter_no_change=5, random_state=0)
    clf.fit(sc.transform(X), y)
    print("fit", f"{time.time() - t:.0f}s", "iters", clf.n_iter_, flush=True)
    # choose thresholds on the validation frames (full images, true class balance) by pixel F1
    P, L = [], []
    for m, img, lab in frames(data, "val"):
        Xv, _ = FT.features(FT.prepare(img))
        P.append(clf.predict_proba(sc.transform(Xv.reshape(-1, Xv.shape[-1])))); L.append(lab)
    P, L = np.concatenate(P), np.concatenate(L)
    best = {}
    for c, name in ((1, "vessel"), (2, "glare")):
        f1s = []
        for th in np.arange(0.3, 0.96, 0.025):
            pr = P[:, c] > th
            tp, fp, fn = (pr & (L == c)).sum(), (pr & (L != c)).sum(), (~pr & (L == c)).sum()
            f1s.append((2 * tp / max(2 * tp + fp + fn, 1), float(th)))
        best[name] = max(f1s)
        print(name, "val F1 %.3f at threshold %.3f" % best[name])
    model = dict(name="captrail-sentinel", version="1.1.0", features=FT.FEATURE_NAMES, classes=["skin", "capillary", "glare"],
                 pixel=export_mlp(clf, sc, "softmax"),
                 thresholds=dict(vessel=round(best["vessel"][1], 3), glare=round(best["glare"][1], 3)),
                 loops=dict(min_area_px=50, min_height_px=24))
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "stage1.json").write_text(json.dumps(model))
    (Path(out) / "stage1-val.json").write_text(json.dumps({k: v[0] for k, v in best.items()}))


def run_js(model_path, data, split, out_path, partial=False):
    cmd = ["node", str(HERE / "pipeline.mjs"), str(model_path), str(data), split, str(out_path)] + (["--partial"] if partial else [])
    subprocess.run(cmd, check=True)
    return [json.loads(l) for l in Path(out_path).read_text().splitlines()]


def match(rec, tol=12.0):
    """Pair detected loops with true loops: the detection apex inside the true box (grown by 4 px) and nearest apex."""
    pairs = []
    for i, l in enumerate(rec["loops"]):
        ax, ay = l["apex"]
        for t in rec["truth"]:
            x0, y0, x1, y1 = t["box"]
            if x0 - 4 <= ax <= x1 + 4 and y0 - 4 <= ay <= y1 + 4:
                d = np.hypot(ax - t["apex"][0], ay - t["apex"][1])
                pairs.append((d, i, t["i"]))
    pairs.sort()
    used_d, used_t, out = set(), set(), []
    truth = {t["i"]: t for t in rec["truth"]}
    for d, i, j in pairs:
        if d > tol * 3 or i in used_d or j in used_t:
            continue
        used_d.add(i); used_t.add(j)
        out.append((rec["loops"][i], truth[j]))
    return out


def visible(t, h=240, w=320):
    """A true loop counts as findable if its apex is in the frame."""
    return 0 <= t["apex"][0] < w and 2 <= t["apex"][1] < h - 10


def heads(data, out):
    out = Path(out)
    model = json.loads((out / "stage1.json").read_text())
    recs = run_js(out / "stage1.json", data, "train", out / "stage1-train.jsonl", partial=True)
    recs = [r for r in recs if not r["blank"]]
    # focus: global statistics -> log blur sigma (working pixels)
    G = np.array([r["global"] for r in recs]); yb = np.log([r["sigma_px"] for r in recs])
    sg = StandardScaler().fit(G)
    reg = MLPRegressor(hidden_layer_sizes=(16,), alpha=1e-3, max_iter=4000, random_state=0).fit(sg.transform(G), yb)
    print("focus train R2 %.3f" % reg.score(sg.transform(G), yb))
    blur_pred = {r["name"]: float(np.exp(reg.predict(sg.transform([r["global"]]))[0])) for r in recs}
    # width calibration from matched detections
    Wm, Wt, B = [], [], []
    for r in recs:
        for l, t in match(r):
            # calibrate only where the profile carries width information (blur below the RETAKE limit)
            if t["limb"] is not None and l["fwhm"] is not None and r["sigma_px"] < MAX_BLUR:
                Wm.append(l["fwhm"]); Wt.append(t["limb"] * 2); B.append(blur_pred[r["name"]] * 2)   # full-resolution pixels
    Wm, Wt, B = map(np.array, (Wm, Wt, B))
    def design(fw, bl):
        return np.c_[np.ones_like(fw), fw, bl, np.sqrt(np.maximum(fw ** 2 - (2.355 * bl) ** 2, 0))]
    A = design(Wm, B)
    coef, *_ = np.linalg.lstsq(A, Wt, rcond=None)
    print("width corr(fwhm,true)=%.3f  R2=%.3f" % (np.corrcoef(Wm, Wt)[0, 1], 1 - np.var(Wt - A @ coef) / np.var(Wt)))
    res = np.abs(Wt - A @ coef) * np.sqrt(np.pi / 2)          # E|e| = sd*sqrt(2/pi) for normal errors
    sdc, *_ = np.linalg.lstsq(np.c_[np.ones_like(B), B], res, rcond=None)
    sdc = np.maximum(sdc, [0.2, 0.0])
    print("width calib a=%.3f b=%.3f c=%.3f d=%.3f  sd=%.3f+%.3f*blur  (n=%d)" % (*coef, *sdc, len(Wm)))
    # quality thresholds: find the blur where finding and measuring loops breaks down (on train frames)
    rows = []
    for r in recs:
        tv = [t for t in r["truth"] if visible(t)]
        if not tv:
            continue
        m = match(r)
        rel = [abs((design(np.array([l["fwhm"]]), np.array([blur_pred[r["name"]] * 2])) @ coef)[0] - 2 * t["limb"]) / (2 * t["limb"]) for l, t in m if t["limb"] and l["fwhm"] is not None]
        rows.append((r["sigma_px"], len(m) / len(tv), np.median(rel) if rel else 1.0))
    rows = np.array(rows)
    edges = np.array([0, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 8, 12])
    curve = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = rows[(rows[:, 0] >= lo) & (rows[:, 0] < hi)]
        if len(s):
            curve.append(dict(blur_lo=float(lo), blur_hi=float(hi), n=int(len(s)), recall=float(s[:, 1].mean()), width_err=float(np.median(s[:, 2]))))
    # past this blur the width error on training frames passes about 20%, little better than guessing the median width
    max_blur, warn_blur = MAX_BLUR, 1.25
    print("quality curve", json.dumps(curve), "-> max_blur", max_blur, "warn", warn_blur)
    model.update(
        focus=export_mlp(reg, sg, "identity"),
        width=dict(a=float(coef[0]), b=float(coef[1]), c=float(coef[2]), d=float(coef[3]), sd0=float(sdc[0]), sd1=float(sdc[1]), units="full-resolution pixels"),
        quality=dict(max_blur_px=float(max_blur), warn_blur_px=float(min(warn_blur, max_blur)), max_glare_frac=0.15, curve=curve),
        change=dict(match_tol_px=12, min_rel=0.15, p_threshold=0.5, features=['fwhm_ratio', 'deconv_ratio', 'area_ratio', 'depth_ratio', 'abs_fwhm_ratio', 'abs_deconv_ratio', 'blur_mean', 'blur_ratio', 'log_width', 'points'],
                    net=dict(mean=[0.0] * 10, scale=[1.0] * 10, final="logistic", layers=[{"in": 10, "out": 1, "W": [0.0] * 10, "b": [0.0]}])),
        training=dict(data="physics-simulated frames from sims/capsim (si/train/gen.py)", train_frames=len(recs),
                      note="No real finger images used. Widths are calibrated in working pixels; the app converts with the user's µm/px."),
    )
    (out / "sentinel-v1.json").write_text(json.dumps(model, separators=(",", ":")))
    print("wrote", out / "sentinel-v1.json")


MODES = ("single", "best", "burst3", "burst5")


def run_bursts(model_path, data, split, out):
    """Two node processes, one half of the visits each."""
    parts = [out / f"{split}.{i}.jsonl" for i in range(2)]
    ps = [subprocess.Popen(["node", str(HERE / "bursts.mjs"), str(model_path), str(data), split, str(p), f"{i}/2"]) for i, p in enumerate(parts)]
    if any(p.wait() for p in ps):
        raise SystemExit("bursts.mjs failed")
    return [json.loads(l) for p in parts for l in p.read_text().splitlines()]


def fit_change(visits, mode):
    """Logistic change network on ten paired measurements. The threshold comes from out-of-fold scores, with whole
    visits held out together, at 90% specificity or better."""
    X, y, g, f = [], [], [], []
    for i, v in enumerate(visits):
        for m in (v["modes"][mode] or {}).get("matches", []):
            X.append(m["x"]); y.append(m["y"]); g.append(i); f.append(np.log(m["factor"]))
    X, y, g, f = np.array(X), np.array(y), np.array(g), np.array(f)
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(C=0.5, max_iter=2000)
    oof = cross_val_predict(lr, sc.transform(X), y, groups=g, cv=GroupKFold(5), method="predict_proba")[:, 1]
    t = min((t for t in np.arange(0.1, 0.95, 0.01) if (oof[y == 0] < t).mean() >= 0.90), default=0.5)
    lr.fit(sc.transform(X), y)
    rd = Ridge(alpha=1.0).fit(sc.transform(X), f)                       # how large the change is, for display
    w = rd.coef_ / sc.scale_
    effect = dict(w=w.round(7).tolist(), b=round(float(rd.intercept_ - w @ sc.mean_), 7))
    print(f"change[{mode}]: {len(y)} loops, {y.sum()} changed, threshold {t:.2f} -> CV sens {(oof[y == 1] >= t).mean():.2f} spec {(oof[y == 0] < t).mean():.2f}")
    return dict(net=dict(mean=sc.mean_.tolist(), scale=sc.scale_.tolist(), final="logistic",
                         layers=[{"in": X.shape[1], "out": 1, "W": lr.coef_[0].round(7).tolist(), "b": [round(float(lr.intercept_[0]), 7)]}]),
                effect=effect, p_threshold=round(float(t), 3), min_rel=0.0, train_loops=int(len(y)), train_changed=int(y.sum()))


def score(net, x):
    n = net["net"]
    z = (np.array(x) - n["mean"]) / n["scale"]
    return float(1 / (1 + np.exp(-(z @ np.array(n["layers"][0]["W"]) + n["layers"][0]["b"][0]))))


def change_metrics(visits, mode, net):
    """Sensitivity and specificity on unseen visits, 95% intervals from resampling whole visits, and the trade-off curve."""
    rows = [[(score(net, m["x"]), True, m["y"]) for m in v["modes"][mode]["matches"]] for v in visits if v["modes"][mode]]
    def at(rs, t):
        p = np.array([(q >= t and big, y) for r in rs for q, big, y in r], dtype=float)
        pos, neg = p[p[:, 1] == 1, 0], p[p[:, 1] == 0, 0]
        return (pos.mean() if len(pos) else np.nan), (1 - neg.mean() if len(neg) else np.nan)
    sens, spec = at(rows, net["p_threshold"])
    rng = np.random.default_rng(0)
    bs = np.array([at([rows[i] for i in rng.integers(0, len(rows), len(rows))], net["p_threshold"]) for _ in range(1000)])
    lo, hi = np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0)
    curve = [[round(float(1 - at(rows, t)[1]), 4), round(float(at(rows, t)[0]), 4)] for t in np.arange(0.0, 1.001, 0.02)]
    flat = [y for r in rows for _, _, y in r]
    reg = np.array([v["modes"][mode]["regErrPx"] for v in visits if v["modes"][mode]])
    return dict(visits_total=len(visits), visits_passing_check=len(rows), changed_loops=int(sum(flat)), unchanged_loops=int(len(flat) - sum(flat)),
                sensitivity=float(sens), sensitivity_ci95=[float(lo[0]), float(hi[0])], specificity=float(spec), specificity_ci95=[float(lo[1]), float(hi[1])],
                registration_median_err_px=float(np.median(reg)), registration_within_3px=float(np.mean(reg <= 3)), curve=curve)


def change(data, out):
    out = Path(out)
    path = out / "sentinel-v1.json"
    model = json.loads(path.read_text())
    tr = run_bursts(path, data, "bursts_train", out)
    nets = {m: fit_change(tr, m) for m in MODES}
    model["change"] = dict(match_tol_px=12, features=model["change"]["features"], **nets["best"])     # best cross-validated sensitivity on the training visits
    path.write_text(json.dumps(model, separators=(",", ":")))
    te = run_bursts(path, data, "bursts_test", out)          # matching does not depend on the networks; scores are recomputed below
    res = {m: change_metrics(te, m, nets[m]) for m in MODES}
    (out / "change.json").write_text(json.dumps(res, indent=1))
    for m in MODES:
        print(m, {k: v for k, v in res[m].items() if k != "curve"})


def evaluate(data, out):
    out = Path(out)
    model = json.loads((out / "sentinel-v1.json").read_text())
    recs = run_js(out / "sentinel-v1.json", data, "test", out / "test.jsonl")
    tp = sum(r["pix"]["tp"] for r in recs); fp = sum(r["pix"]["fp"] for r in recs); fn = sum(r["pix"]["fn"] for r in recs)
    gtp = sum(r["pix"]["gtp"] for r in recs); gfp = sum(r["pix"]["gfp"] for r in recs); gfn = sum(r["pix"]["gfn"] for r in recs)
    seg = dict(capillary_dice=2 * tp / (2 * tp + fp + fn), capillary_precision=tp / (tp + fp), capillary_recall=tp / (tp + fn),
               glare_dice=2 * gtp / max(2 * gtp + gfp + gfn, 1))
    qmax = model["quality"]["max_blur_px"]
    nb = [r for r in recs if not r["blank"]]
    # focus estimate
    tb, pb = np.array([r["sigma_px"] for r in nb]), np.array([r["quality"]["blurPx"] for r in nb])
    focus = dict(median_abs_rel_err=float(np.median(np.abs(pb - tb) / tb)), spearman=float(np.corrcoef(np.argsort(np.argsort(tb)), np.argsort(np.argsort(pb)))[0, 1]))
    # quality gate vs truth-defined usability (true blur within the limit, and not a blank frame; heavy glare is not scored)
    def usable(r):
        return r["sigma_px"] <= qmax and not r["blank"]
    gate_pass = np.array([r["quality"]["verdict"] != "RETAKE" for r in recs]); truth_ok = np.array([usable(r) for r in recs])
    gate = dict(accuracy=float((gate_pass == truth_ok).mean()), pass_when_usable=float(gate_pass[truth_ok].mean()),
                retake_when_unusable=float((~gate_pass[~truth_ok]).mean()), n=len(recs), blank_frames_rejected=float(np.mean([not p for p, r in zip(gate_pass, recs) if r["blank"]])) if any(r["blank"] for r in recs) else None)
    # loop detection and width on frames the gate passes
    det_tp = det_fp = det_fn = 0
    err, cover = [], []
    for r in recs:
        if r["quality"]["verdict"] == "RETAKE":
            continue
        m = match(r)
        tv = [t for t in r["truth"] if visible(t)]
        det_tp += len(m); det_fp += len(r["loops"]) - len(m); det_fn += max(len(tv) - len(m), 0)
        for l, t in m:
            if t["limb"] is not None and l["widthUm"] is not None:
                wpx, sdp, tl = l["widthUm"], l["widthSdUm"], 2 * t["limb"]   # analyze() ran with 1 µm per original pixel
                err.append((wpx - tl) / tl)
                cover.append(abs(wpx - tl) <= 1.96 * sdp)
    err = np.array(err)
    loops = dict(precision=det_tp / max(det_tp + det_fp, 1), recall=det_tp / max(det_tp + det_fn, 1), n_true=det_tp + det_fn,
                 width_median_abs_rel_err=float(np.median(np.abs(err))), width_bias=float(np.median(err)),
                 width_ci95_coverage=float(np.mean(cover)), n_widths=int(len(err)),
                 )
    change = json.loads((out / "change.json").read_text())
    metrics = dict(model=model["name"] + " " + model["version"], data="synthetic test set, never used in training", test_frames=len(recs),
                   segmentation=seg, focus=focus, quality_gate=gate, loops=loops, change=change,
                   caveat="All numbers are on physics-simulated frames with exact truth. Accuracy on real fingers is not established.")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    step, data, out = sys.argv[1:4]
    dict(pixel=pixel, heads=heads, change=change, eval=evaluate)[step](data, out)
