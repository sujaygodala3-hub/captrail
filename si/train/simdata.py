"""Physics-simulated nailfold frames with exact per-pixel truth, for training Captrail Sentinel.

Built on the team's simulator in sims/capsim (geometry, morphology, optics). This module adds what
training and evaluation need that render_scene() does not return:
  * the vessel (lumen) mask and the LED glare mask at output resolution,
  * the blur actually applied, in output pixels,
  * re-rendering the SAME capillaries a second time (new noise, focus, lighting, finger position,
    and optional width changes on chosen loops), which is how the change tracker is tested.

Everything here is synthetic. No real finger images are used for training.
"""
from __future__ import annotations

import copy
import io
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sims"))
from capsim import geometry as G, morphology as MO, render_rgb as R  # noqa: E402

BG_NAMES = ("peach", "orange", "salmon", "pink", "grey_green", "olive")


def random_look(rng, size=(640, 480)):
    """Domain randomization around the Celestron/Jiusion look of the team's real frames."""
    lk = R.Look.celestron()
    lk = replace(
        lk,
        size=size,
        px_um=float(np.exp(rng.uniform(np.log(0.75), np.log(2.2)))),   # covers the rig: its loops are ~8 px wide, ~99 px apart
        contrast=(0.06, 0.40),
        sigma_um=(1.5, 16.0),                        # sharp to badly out of focus (quality gate needs both)
        sigma_ramp=(0.8, 1.4),
        bg_names=BG_NAMES,
        glare=(0, 2) if rng.random() < 0.45 else (0, 0),
        texture=(0.0, 0.05),
        tint_amp=(0.0, 0.05),
        limb_len_scale=float(rng.uniform(0.9, 1.8)),
        n_objects=(3, 9),
        illum=(0.0, 0.3),
        jpeg_q=(70, 97),
        bubbles=(0, 2),
        specks=(0, 4),
    )
    return lk


def place(rng, look):
    """Loops along the distal row, as capsim's _place, but spaced like a real nailfold row
    (one loop every ~70 to 200 um, not overlapping), so each detected loop is one anatomical loop."""
    W, H = look.size[0] * look.px_um, look.size[1] * look.px_um
    n_max = max(3, int(W / 75.0))
    n = int(rng.integers(min(look.n_objects[0], n_max), min(look.n_objects[1], n_max) + 1))
    probs = MO.class_probs(balance=0.3)
    row, slope = R._u(rng, look.row_y), R._u(rng, look.row_slope)
    gap = W / n
    xs = (np.arange(n) + 0.5) * gap + rng.uniform(-0.2, 0.2, n) * gap
    objs = []
    for x in xs:
        cls = MO.CLASSES[int(rng.choice(len(MO.CLASSES), p=probs))]
        specs, truth = MO.sample_object(cls, rng)
        for sp in specs:
            sp.limb_len *= look.limb_len_scale
            if sp.cross_y >= 0:
                sp.cross_y *= look.limb_len_scale
        top_frac = np.clip(row + slope * (x / W - 0.5) + rng.normal(0, 0.05), 0.05, 0.8)
        _, _, _, y1 = MO.object_bbox(specs)
        base = H * (1 - top_frac) - y1
        for sp in specs:
            sp.cx += x
            sp.y_base += base
        objs.append(dict(cls=cls, specs=specs, truth=truth))
    return objs


def shift_objs(objs, dx_um, dy_um):
    out = copy.deepcopy(objs)
    for o in out:
        for sp in o["specs"]:
            sp.cx += dx_um
            sp.y_base += dy_um
    return out


def widen(objs, idx, factor):
    """Scale the lumen width of object idx (all its loops) by factor. Returns new objs and new truth."""
    out = copy.deepcopy(objs)
    for sp in out[idx]["specs"]:
        sp.width_art *= factor
        sp.width_ven *= factor
        sp.apex_bulge *= factor
    t = out[idx]["truth"]
    if t.get("limb_um") is not None:
        t["limb_um"] *= factor
        sp0 = out[idx]["specs"][0]
        t["apical_um"] = float(G.true_apical_width(sp0))
        t["total_um"] = float(G.true_total_width(sp0))
    return out


def render(rng, look, objs, sigma_um=None, anatomy_seed=None, visit_seed=None):
    """Render objs (placed in um) with `look`. Returns dict(img, vessel, glare, sigma_px, meta, objs).

    Follows capsim.render_rgb.render_scene step for step, keeping the masks. anatomy_seed fixes the
    per-loop visibility field (how deep each loop sits under the skin), which belongs to the finger,
    not to the visit: scanning the same finger twice should reuse it. visit_seed fixes everything that belongs
    to one visit (skin tone, texture, lighting, contrast, bubbles, specks), so several captures from the same
    visit share it and differ only in focus, position, sensor noise and JPEG. Averaging a burst can then only
    remove capture noise, as in real life, never the differences between visits."""
    cap = rng
    if visit_seed is not None:
        rng = np.random.default_rng(visit_seed)
    w_px, h_px = look.size
    px = look.px_um
    f = max(1, math.ceil(px / look.fine_um - 1e-9))
    res = px / f
    W, H = w_px * px, h_px * px
    specs = [sp for o in objs for sp in o["specs"]]
    mask = G.render_mask(specs, (W, H), res).astype(np.float32)
    ny, nx = mask.shape

    bg_name = str(rng.choice(look.bg_names))
    bg = np.array(R.BACKGROUNDS[bg_name], float) + rng.normal(0, 0.02, 3)
    bg = bg.mean() + look.sat * (bg - bg.mean())
    yy = np.linspace(0, 1, ny, dtype=np.float32)[:, None]
    xx = np.linspace(0, 1, nx, dtype=np.float32)[None, :]
    lower = np.array(R.LOWER[bg_name], float)
    lower = lower.mean() + look.sat * (lower - lower.mean())
    ang = math.radians(rng.uniform(-35, 35))
    coord = (yy - 0.5) * math.cos(ang) + (xx - 0.5) * math.sin(ang)
    centre, width = rng.uniform(-0.1, 0.25), rng.uniform(0.08, 0.3)
    m = np.clip((coord - centre) / width * 0.5 + 0.5, 0, 1)
    m = (m * m * (3 - 2 * m))[..., None].astype(np.float32)
    base = bg[None, None, :] * (1 - m) + lower[None, None, :] * m
    base = base * (1.0 + R._u(rng, look.bottom_shift) * yy)[..., None]
    contrast = R._u(rng, look.contrast)
    ks = max(2, int(round(30.0 / res)))
    vrng = rng if anatomy_seed is None else np.random.default_rng(anatomy_seed)
    vis = ndi.zoom(ndi.gaussian_filter(vrng.normal(size=(ny // ks + 3, nx // ks + 3)), 3.0, mode="wrap"), ks, order=1)[:ny, :nx]
    vis = np.clip(0.75 + 0.35 * (vis - vis.mean()) / (vis.std() + 1e-9), 0.25, 1.0)
    weight = (vis * (1.0 - 0.45 * np.clip((yy - 0.35) / 0.65, 0, 1))).astype(np.float32)
    ideal = base * (1.0 - (R.ABSORB * contrast)[None, None, :] * (mask * weight)[..., None])

    tex_amp = R._u(rng, look.texture)
    if tex_amp > 0:
        kt = max(1, int(round(4.0 / res)))
        small = ndi.gaussian_filter(rng.normal(size=(ny // kt + 2, nx // kt + 2)), 25.0 / (res * kt), mode="wrap")
        tex = ndi.zoom(small, kt, order=1)[:ny, :nx]
        tex = ((tex - tex.mean()) / (tex.std() + 1e-9)).astype(np.float32)
        ideal = ideal * (1.0 + tex_amp * tex[..., None] * np.array([1.0, 0.8, 0.6])[None, None, :])
    st = R._u(rng, look.striation)
    if st > 0:
        ks2 = max(1, int(round(2.0 / res)))
        sm = ndi.gaussian_filter(rng.normal(size=(ny // ks2 + 2, nx // ks2 + 2)), (30.0 / (res * ks2), 1.5 / (res * ks2)), mode="wrap")
        sm = ndi.zoom(sm, ks2, order=1)[:ny, :nx]
        ideal = ideal * (1.0 + st * ((sm - sm.mean()) / (sm.std() + 1e-9)))[..., None].astype(np.float32)
    ill = R._u(rng, look.illum)
    if ill > 0:
        a = rng.uniform(0, 2 * math.pi)
        X, Y = np.meshgrid(np.arange(nx, dtype=np.float32) - nx / 2, np.arange(ny, dtype=np.float32) - ny / 2)
        g = X * math.cos(a) + Y * math.sin(a)
        ideal = ideal * (1.0 + ill * g / (np.abs(g).max() * 2.0))[..., None]
        r2 = (X / (nx / 2)) ** 2 + (Y / (ny / 2)) ** 2
        ideal = ideal * (1.0 - 0.12 * rng.uniform(0, 1) * r2)[..., None]

    sg = float(sigma_um) if sigma_um is not None else R._lu(rng, look.sigma_um)
    ramp = R._lu(rng, look.sigma_ramp)
    s_top, s_bot = sg * math.sqrt(ramp), sg / math.sqrt(ramp)
    blurred = [np.stack([ndi.gaussian_filter(ideal[..., c], max(s, 0.05) / res, mode="nearest") for c in range(3)], -1)
               for s in (s_top, s_bot)]
    wy = yy[..., None]
    ideal = blurred[0] * (1 - wy) + blurred[1] * wy

    ny2, nx2 = (ny // f) * f, (nx // f) * f
    img = ideal[:ny2, :nx2].reshape(ny // f, f, nx // f, f, 3).mean(axis=(1, 3))
    vessel = mask[:ny2, :nx2].reshape(ny // f, f, nx // f, f).mean(axis=(1, 3))
    hh, ww = img.shape[:2]

    art = np.zeros_like(img)
    alpha = np.zeros(img.shape[:2], np.float32)
    for _ in range(int(rng.integers(look.bubbles[0], look.bubbles[1] + 1))):
        cy, cx = rng.uniform(0, hh), rng.uniform(0, ww)
        ry, rx = rng.uniform(2, 14), rng.uniform(2, 14)
        Yg, Xg = np.ogrid[:hh, :ww]
        d = ((Yg - cy) / ry) ** 2 + ((Xg - cx) / rx) ** 2
        core, ring = d <= 1.0, (d > 1.0) & (d <= 1.5)
        art[core] = 0.95
        alpha[core] = np.maximum(alpha[core], rng.uniform(0.6, 0.95))
        art[ring] = 0.25
        alpha[ring] = np.maximum(alpha[ring], 0.35)
    for _ in range(int(rng.integers(look.specks[0], look.specks[1] + 1))):
        cy, cx, r = int(rng.integers(0, hh)), int(rng.integers(0, ww)), rng.uniform(0.8, 2.2)
        Yg, Xg = np.ogrid[:hh, :ww]
        mm = (Yg - cy) ** 2 + (Xg - cx) ** 2 <= r * r
        art[mm] = 0.08
        alpha[mm] = 0.9
    alpha = ndi.gaussian_filter(alpha, 0.8)
    img = img * (1 - alpha[..., None]) + art * alpha[..., None]
    glare = np.zeros((hh, ww), np.float32)
    for _ in range(int(rng.integers(look.glare[0], look.glare[1] + 1))):
        cy, cx = rng.uniform(-0.1, 1.1) * hh, rng.uniform(-0.1, 1.1) * ww
        ry, rx = rng.uniform(25, 70), rng.uniform(35, 120)
        th = rng.uniform(0, np.pi)
        Yg, Xg = np.mgrid[:hh, :ww].astype(np.float32)
        u = (Xg - cx) * np.cos(th) + (Yg - cy) * np.sin(th)
        v = -(Xg - cx) * np.sin(th) + (Yg - cy) * np.cos(th)
        d = np.sqrt((u / rx) ** 2 + (v / ry) ** 2)
        a = np.clip((1.06 - d) * 9.0, 0, 1)
        halo = 0.18 * np.clip(1.6 - d, 0, 1)
        a = np.maximum(a, halo)
        glare = np.maximum(glare, a)
        img = img * (1 - a[..., None]) + np.array([1.08, 1.06, 0.98])[None, None, :] * a[..., None]

    if visit_seed is not None:
        rng = cap                                  # from here on: this capture's own noise
    photons = R._lu(rng, look.photons)
    rn = R._lu(rng, look.read_noise)
    img = rng.poisson(np.clip(img, 0, None) * photons) / photons + rng.normal(0, rn, img.shape)
    sh = R._u(rng, look.sharpen)
    if sh > 0:
        img = img + sh * (img - ndi.gaussian_filter(img, (1.2, 1.2, 0)))
    u8 = np.round(np.clip(img, 0, 1) * 255).astype(np.uint8)
    q = int(rng.integers(look.jpeg_q[0], look.jpeg_q[1] + 1))
    buf = io.BytesIO()
    Image.fromarray(u8).save(buf, "JPEG", quality=q)
    u8 = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))

    loops = []
    for i, o in enumerate(objs):
        x0, y0, x1, y1 = MO.object_bbox(o["specs"])
        apex_x = float(np.mean([sp.cx for sp in o["specs"]])) / px
        apex_y = (H - y1) / px
        loops.append(dict(i=i, cls=o["cls"], apex=(apex_x, apex_y), box_px=(x0 / px, (H - y1) / px, x1 / px, (H - y0) / px),
                          limb_px=None if o["truth"].get("limb_um") is None else o["truth"]["limb_um"] / px,
                          total_px=None if o["truth"].get("total_um") is None else o["truth"]["total_um"] / px))
    return dict(img=u8, vessel=vessel, glare=glare, sigma_px=sg / px, contrast=contrast,
                meta=dict(px_um=px, sigma_um=sg, bg=bg_name, jpeg_q=q), loops=loops)


def enhanced_look(rng, img):
    """Mimic the app's 'enhance' views (contrast stretch, reddish tint) so the model sees both looks."""
    x = img.astype(np.float32) / 255.0
    lo = np.percentile(x, 1, axis=(0, 1))
    hi = np.percentile(x, 99, axis=(0, 1))
    x = np.clip((x - lo) / np.maximum(hi - lo, 1e-3), 0, 1)
    if rng.random() < 0.6:                    # grey -> red tint, like the scan page's tinted view
        g = 0.3 * x[..., 0] + 0.59 * x[..., 1] + 0.11 * x[..., 2]
        tint = np.array([0.95, 0.55, 0.50]) + rng.normal(0, 0.04, 3)
        x = np.clip(0.25 + 0.75 * g[..., None] * tint[None, None, :] / tint.max(), 0, 1) * tint / tint.max() * 1.05
    x = x ** rng.uniform(0.8, 1.2)
    return np.round(np.clip(x, 0, 1) * 255).astype(np.uint8)
