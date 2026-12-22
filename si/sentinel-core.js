/* Captrail Sentinel core: the in-browser AI for scan quality, loop mapping and change tracking.
   Pure JavaScript, no dependencies, runs the same in the browser and in Node (tests).
   Every image is processed on this device; nothing is uploaded.

   Pipeline
     1. prepare()      box-average the frame to a ~320 px wide working image
     2. features()     18 hand-designed filters per pixel (flat-field, Hessian ridges, DoG, redness, glare)
     3. classify()     a small neural network (MLP) labels each pixel: skin, capillary or glare
     4. quality()      a second network estimates focus blur from global statistics -> PASS / RETAKE
     5. loops()        connected capillaries -> skeleton -> height, apex, tortuosity
     6. widths         full-resolution intensity profiles across each limb (FWHM), blur-corrected with a
                       calibration fitted on physics simulations, with error bars
     7. compare()      phase correlation aligns two visits, loops are matched and re-measured at the same
                       points, and a small change network gives each loop a probability of real change

   The feature code here is mirrored exactly by si/train/features.py; tests/sentinel-core.test.mjs
   checks that both give the same numbers. */

export const WORK_W = 320;

/* ---------- 1. working image ---------- */
export function prepare(rgba, W, H) {
  const k = Math.max(1, Math.round(W / WORK_W));
  const w = Math.floor(W / k), h = Math.floor(H / k), n = w * h;
  const R = new Float32Array(n), G = new Float32Array(n), B = new Float32Array(n);
  const inv = 1 / (255 * k * k);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let r = 0, g = 0, b = 0;
    for (let j = 0; j < k; j++) {
      let o = ((y * k + j) * W + x * k) * 4;
      for (let i = 0; i < k; i++, o += 4) { r += rgba[o]; g += rgba[o + 1]; b += rgba[o + 2]; }
    }
    const p = y * w + x;
    R[p] = r * inv; G[p] = g * inv; B[p] = b * inv;
  }
  return { w, h, k, R, G, B };
}

/* ---------- 2. filters ---------- */
function kernel(sigma) {
  const r = Math.ceil(3 * sigma), k = new Float64Array(2 * r + 1);
  let s = 0;
  for (let i = -r; i <= r; i++) { k[i + r] = Math.exp(-(i * i) / (2 * sigma * sigma)); s += k[i + r]; }
  for (let i = 0; i < k.length; i++) k[i] /= s;
  return { k, r };
}

export function blur(src, w, h, sigma) {
  if (!(sigma > 0)) return Float32Array.from(src);
  const { k, r } = kernel(sigma), tmp = new Float32Array(w * h), out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let i = -r; i <= r; i++) { let xx = x + i; xx = xx < 0 ? 0 : xx >= w ? w - 1 : xx; s += k[i + r] * src[row + xx]; }
      tmp[row + x] = s;
    }
  }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let s = 0;
    for (let i = -r; i <= r; i++) { let yy = y + i; yy = yy < 0 ? 0 : yy >= h ? h - 1 : yy; s += k[i + r] * tmp[yy * w + x]; }
    out[y * w + x] = s;
  }
  return out;
}

const at = (a, w, h, x, y) => a[(y < 0 ? 0 : y >= h ? h - 1 : y) * w + (x < 0 ? 0 : x >= w ? w - 1 : x)];

/* Largest Hessian eigenvalue, scale-normalized. Dark lines (capillaries) give large positive values. */
export function ridge(F, w, h, sigma) {
  const S = blur(F, w, h, sigma), out = new Float32Array(w * h), s2 = sigma * sigma;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const c = S[y * w + x];
    const hxx = at(S, w, h, x + 1, y) + at(S, w, h, x - 1, y) - 2 * c;
    const hyy = at(S, w, h, x, y + 1) + at(S, w, h, x, y - 1) - 2 * c;
    const hxy = (at(S, w, h, x + 1, y + 1) - at(S, w, h, x + 1, y - 1) - at(S, w, h, x - 1, y + 1) + at(S, w, h, x - 1, y - 1)) / 4;
    const m = (hxx + hyy) / 2, d = Math.sqrt(((hxx - hyy) / 2) ** 2 + hxy * hxy);
    out[y * w + x] = s2 * (m + d);
  }
  return out;
}

function mad(a) {
  const s = Float32Array.from(a).sort(), med = s[s.length >> 1];
  const d = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++) d[i] = Math.abs(a[i] - med);
  d.sort();
  return 1.4826 * d[d.length >> 1] + 1e-4;
}

export const FEATURE_NAMES = ['flat', 'flat_s1', 'flat_s2', 'ridge_1', 'ridge_1.6', 'ridge_2.5', 'ridge_4', 'dog_1_4', 'dog_2_8',
  'red', 'red_s2', 'lum', 'sat', 'lum_s3', 'grad', 'lstd', 'log_scale', 'dog_raw', 'grad_4'];
export const NF = FEATURE_NAMES.length;

/* Per-pixel features, returned as one Float32Array of n*NF values (pixel-major), plus maps reused later. */
export function features(img) {
  const { w, h, R, G, B } = img, n = w * h;
  const L = new Float32Array(n), q = new Float32Array(n), sat = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    L[i] = 0.3 * R[i] + 0.59 * G[i] + 0.11 * B[i];
    q[i] = (R[i] - G[i]) / (R[i] + G[i] + 1e-3);
    const mx = Math.max(R[i], G[i], B[i]), mn = Math.min(R[i], G[i], B[i]);
    sat[i] = (mx - mn) / (mx + 1e-3);
  }
  const bgL = blur(L, w, h, 10), F = new Float32Array(n);
  for (let i = 0; i < n; i++) F[i] = L[i] / Math.max(bgL[i], 1e-3);
  const bq = blur(q, w, h, 10), qf = new Float32Array(n);
  for (let i = 0; i < n; i++) qf[i] = q[i] - bq[i];
  const F1 = blur(F, w, h, 1), F2 = blur(F, w, h, 2), F4 = blur(F, w, h, 4), F8 = blur(F, w, h, 8);
  const r1 = ridge(F, w, h, 1), r16 = ridge(F, w, h, 1.6), r25 = ridge(F, w, h, 2.5), r4 = ridge(F, w, h, 4);
  const dog1 = new Float32Array(n), dog2 = new Float32Array(n);
  for (let i = 0; i < n; i++) { dog1[i] = F1[i] - F4[i]; dog2[i] = F2[i] - F8[i]; }
  const s = mad(dog1), ls = Math.log(s);
  const qf2 = blur(qf, w, h, 2), L3 = blur(L, w, h, 3), B15 = blur(F, w, h, 1.5);
  const FF = new Float32Array(n);
  for (let i = 0; i < n; i++) FF[i] = F[i] * F[i];
  const m2 = blur(FF, w, h, 4);
  const X = new Float32Array(n * NF);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x, o = i * NF;
    const gx = (at(B15, w, h, x + 1, y) - at(B15, w, h, x - 1, y)) / 2, gy = (at(B15, w, h, x, y + 1) - at(B15, w, h, x, y - 1)) / 2;
    X[o] = (F[i] - 1) / s; X[o + 1] = (F1[i] - 1) / s; X[o + 2] = (F2[i] - 1) / s;
    X[o + 3] = r1[i] / s; X[o + 4] = r16[i] / s; X[o + 5] = r25[i] / s; X[o + 6] = r4[i] / s;
    X[o + 7] = dog1[i] / s; X[o + 8] = dog2[i] / s;
    X[o + 9] = qf[i]; X[o + 10] = qf2[i]; X[o + 11] = L[i]; X[o + 12] = sat[i]; X[o + 13] = L3[i];
    X[o + 14] = Math.hypot(gx, gy) / s; X[o + 15] = Math.sqrt(Math.max(m2[i] - F4[i] * F4[i], 0)) / s;
    X[o + 16] = ls; X[o + 17] = dog1[i];
    const ex = (at(F4, w, h, x + 1, y) - at(F4, w, h, x - 1, y)) / 2, ey = (at(F4, w, h, x, y + 1) - at(F4, w, h, x, y - 1)) / 2;
    X[o + 18] = Math.hypot(ex, ey) / s;
  }
  return { X, w, h, F, scale: s, r1, r16, r25, r4 };
}

/* ---------- 3. neural network ---------- */
export function mlp(net, x, out) {
  // net: { mean, scale, layers: [{W: flat in*out row-major by input, b, in, out}], act: 'relu', final: 'softmax'|'identity' }
  let a = new Float64Array(x.length);
  for (let i = 0; i < x.length; i++) a[i] = (x[i] - net.mean[i]) / net.scale[i];
  for (let l = 0; l < net.layers.length; l++) {
    const L = net.layers[l], z = new Float64Array(L.out);
    for (let j = 0; j < L.out; j++) z[j] = L.b[j];
    for (let i = 0; i < L.in; i++) { const ai = a[i]; if (ai === 0) continue; const row = i * L.out; for (let j = 0; j < L.out; j++) z[j] += ai * L.W[row + j]; }
    if (l < net.layers.length - 1) for (let j = 0; j < L.out; j++) z[j] = z[j] > 0 ? z[j] : 0;
    a = z;
  }
  if (net.final === 'softmax') {
    let m = -Infinity; for (const v of a) m = Math.max(m, v);
    let s = 0; for (let j = 0; j < a.length; j++) { a[j] = Math.exp(a[j] - m); s += a[j]; }
    for (let j = 0; j < a.length; j++) a[j] /= s;
  } else if (net.final === 'logistic') { for (let j = 0; j < a.length; j++) a[j] = 1 / (1 + Math.exp(-a[j])); }
  if (out) { for (let j = 0; j < a.length; j++) out[j] = a[j]; return out; }
  return a;
}

export function classify(model, fx) {
  const { X, w, h } = fx, n = w * h, pV = new Float32Array(n), pG = new Float32Array(n), buf = new Float64Array(3);
  for (let i = 0; i < n; i++) {
    mlp(model.pixel, X.subarray(i * NF, i * NF + NF), buf);
    pV[i] = buf[1]; pG[i] = buf[2];
  }
  return { pV, pG, vt: model.thresholds.vessel, gt: model.thresholds.glare };
}

/* ---------- 4. scan quality ---------- */
export const GLOBAL_NAMES = ['log_scale', 'log_ridge_1_over_4', 'log_ridge_16_over_25', 'log_lap_var', 'vessel_frac', 'glare_frac', 'mean_conf', 'log_fine_noise'];

export function globalFeatures(fx, maps) {
  const { w, h, F, scale, r1, r16, r25, r4 } = fx, { pV, pG, vt, gt } = maps, n = w * h;
  let nv = 0, ng = 0, conf = 0;
  for (let i = 0; i < n; i++) { if (pG[i] > gt) ng++; else if (pV[i] > vt) { nv++; conf += pV[i]; } }
  // ridge ratios on the pixels the network calls capillary; fall back to the strongest 2% ridges
  let idx = [];
  if (nv >= 50) { for (let i = 0; i < n; i++) if (pG[i] <= gt && pV[i] > vt) idx.push(i); }
  else { const o = Array.from(r25, (v, i) => [v, i]).sort((a, b) => b[0] - a[0]); idx = o.slice(0, Math.max(50, Math.floor(n * 0.02))).map(p => p[1]); }
  let a1 = 0, a4 = 0, a16 = 0, a25 = 0;
  for (const i of idx) { a1 += Math.max(r1[i], 0); a4 += Math.max(r4[i], 0); a16 += Math.max(r16[i], 0); a25 += Math.max(r25[i], 0); }
  const F1 = blur(F, w, h, 1), fine = new Float32Array(n), lap = new Float32Array(n);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x;
    fine[i] = F[i] - F1[i];
    lap[i] = at(F1, w, h, x + 1, y) + at(F1, w, h, x - 1, y) + at(F1, w, h, x, y + 1) + at(F1, w, h, x, y - 1) - 4 * F1[i];
  }
  let lm = 0; for (let i = 0; i < n; i++) lm += lap[i]; lm /= n;
  let lv = 0; for (let i = 0; i < n; i++) lv += (lap[i] - lm) ** 2; lv /= n;
  return [Math.log(scale), Math.log((a1 + 1e-6) / (a4 + 1e-6)), Math.log((a16 + 1e-6) / (a25 + 1e-6)), Math.log(lv + 1e-9),
    nv / n, ng / n, nv ? conf / nv : 0, Math.log(mad(fine))];
}

export function quality(model, fx, maps, loopsFound) {
  const g = globalFeatures(fx, maps);
  const blurPx = Math.exp(mlp(model.focus, g)[0]);            // estimated focus blur, working-image pixels (sigma)
  const glareFrac = g[5];
  const q = model.quality;
  const reasons = [];
  if (glareFrac > q.max_glare_frac) reasons.push(`LED glare covers ${(glareFrac * 100).toFixed(0)}% of the frame. Add a fresh drop of oil or tilt the light.`);
  if (blurPx > q.max_blur_px) reasons.push('Out of focus. Turn the focus ring slowly until the loops look crisp, then scan again.');
  if (loopsFound === 0) reasons.push('No capillary loops found. Check the oil, the finger position and the focus.');
  const verdict = reasons.length ? 'RETAKE' : blurPx > q.warn_blur_px ? 'USABLE' : 'GOOD';
  return { verdict, reasons, blurPx, glareFrac, vesselFrac: g[4], confidence: g[6], global: g };
}

/* ---------- 5. loops ---------- */
function components(mask, w, h, minArea) {
  const lab = new Int32Array(w * h).fill(-1), comps = [], stack = [];
  for (let s = 0; s < w * h; s++) {
    if (!mask[s] || lab[s] >= 0) continue;
    const px = []; lab[s] = comps.length; stack.push(s);
    while (stack.length) {
      const p = stack.pop(); px.push(p);
      const x = p % w, y = (p - x) / w;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const xx = x + dx, yy = y + dy;
        if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
        const q = yy * w + xx;
        if (mask[q] && lab[q] < 0) { lab[q] = comps.length; stack.push(q); }
      }
    }
    comps.push(px);
  }
  return comps.filter(c => c.length >= minArea);
}

/* Zhang-Suen thinning on a small binary patch. Returns the skeleton mask. */
export function thin(m, w, h) {
  const a = Uint8Array.from(m);
  const P = (x, y) => (x < 0 || y < 0 || x >= w || y >= h ? 0 : a[y * w + x]);
  let changed = true;
  while (changed) {
    changed = false;
    for (let pass = 0; pass < 2; pass++) {
      const del = [];
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        if (!a[y * w + x]) continue;
        const n = [P(x, y - 1), P(x + 1, y - 1), P(x + 1, y), P(x + 1, y + 1), P(x, y + 1), P(x - 1, y + 1), P(x - 1, y), P(x - 1, y - 1)];
        const B = n.reduce((s, v) => s + v, 0);
        if (B < 2 || B > 6) continue;
        let A = 0; for (let i = 0; i < 8; i++) if (!n[i] && n[(i + 1) % 8]) A++;
        if (A !== 1) continue;
        if (pass === 0 ? (n[0] * n[2] * n[4] || n[2] * n[4] * n[6]) : (n[0] * n[2] * n[6] || n[0] * n[4] * n[6])) continue;
        del.push(y * w + x);
      }
      if (del.length) { changed = true; for (const p of del) a[p] = 0; }
    }
  }
  return a;
}

export const LOOP_FEATURE_NAMES = ['width_px', 'height_px', 'bbox_w_px', 'skeleton_px', 'tortuosity', 'endpoints', 'branchpoints', 'fill', 'aspect', 'turns'];

function describe(px, w) {
  let x0 = Infinity, y0 = Infinity, x1 = -1, y1 = -1;
  for (const p of px) { const x = p % w, y = (p - x) / w; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  const bw = x1 - x0 + 3, bh = y1 - y0 + 3, m = new Uint8Array(bw * bh);
  for (const p of px) { const x = p % w, y = (p - x) / w; m[(y - y0 + 1) * bw + (x - x0 + 1)] = 1; }
  const sk = thin(m, bw, bh);
  let len = 0, ends = 0, branches = 0;
  const S = (x, y) => (x < 0 || y < 0 || x >= bw || y >= bh ? 0 : sk[y * bw + x]);
  for (let y = 0; y < bh; y++) for (let x = 0; x < bw; x++) {
    if (!sk[y * bw + x]) continue;
    len++;
    let nb = 0; for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) if ((dx || dy) && S(x + dx, y + dy)) nb++;
    if (nb === 1) ends++; else if (nb >= 3) branches++;
  }
  // horizontal direction changes along each row band (a proxy for tortuosity of the limbs)
  let turns = 0;
  for (let y = 1; y < bh - 1; y += 2) {
    let prev = -1, dir = 0;
    for (let x = 0; x < bw; x++) if (sk[y * bw + x]) { if (prev >= 0) { const d = Math.sign(x - prev); if (d && dir && d !== dir) turns++; if (d) dir = d; } prev = x; break; }
  }
  // apex: the top skeleton rows
  let ax = 0, an = 0;
  for (let y = 0; y < bh && an === 0; y++) for (let x = 0; x < bw; x++) if (sk[y * bw + x]) { ax += x; an++; }
  const height = y1 - y0 + 1, width = px.length / Math.max(len, 1), skel = [];
  for (let y = 0; y < bh; y++) for (let x = 0; x < bw; x++) if (sk[y * bw + x]) skel.push([x + x0 - 1, y + y0 - 1]);
  return {
    box: [x0, y0, x1, y1], apex: [x0 - 1 + (an ? ax / an : bw / 2), y0], area: px.length, skeleton: len, skel,
    feats: [width, height, x1 - x0 + 1, len, len / Math.max(height, 1), ends, branches, px.length / ((x1 - x0 + 1) * height), (x1 - x0 + 1) / height, turns],
  };
}

export function loops(model, fx, maps) {
  const { w, h } = fx, { pV, pG, vt, gt } = maps, n = w * h, mask = new Uint8Array(n);
  for (let i = 0; i < n; i++) mask[i] = pV[i] > vt && pG[i] <= gt ? 1 : 0;
  const comps = components(mask, w, h, model.loops.min_area_px);
  const out = [];
  for (const c of comps) {
    const d = describe(c, w);
    if (d.feats[1] < model.loops.min_height_px) continue;            // too short to be a loop
    // tortuosity: skeleton length / loop height (2 for a straight hairpin, higher when the limbs wind)
    out.push({ ...d, pixels: c, tortuosity: d.feats[4] });
  }
  out.sort((a, b) => a.apex[0] - b.apex[0]);
  out.forEach((l, i) => (l.id = i + 1));
  return out;
}

/* ---------- 6. calibrated widths ---------- */
/* Lumen width from intensity profiles across the vessel, measured on the FULL-resolution image.
   At each skeleton point the vessel direction comes from nearby skeleton points; the profile across it
   is sampled every half pixel and its full width at half depth (FWHM) is taken. The loop's value is
   the median over its limbs (the apex is skipped: it is wider by nature). */
export function fullFlat(rgba, W, H, k) {
  const n = W * H, L = new Float32Array(n);
  for (let i = 0; i < n; i++) L[i] = (0.3 * rgba[4 * i] + 0.59 * rgba[4 * i + 1] + 0.11 * rgba[4 * i + 2]) / 255;
  const bg = blur(L, W, H, 10 * k), F = new Float32Array(n);
  for (let i = 0; i < n; i++) F[i] = L[i] / Math.max(bg[i], 1e-3);
  return { F, W, H, k };
}

function bil(F, W, H, x, y) {
  if (x < 0 || y < 0 || x > W - 1 || y > H - 1) return NaN;
  const x0 = Math.floor(x), y0 = Math.floor(y), x1 = Math.min(x0 + 1, W - 1), y1 = Math.min(y0 + 1, H - 1), fx = x - x0, fy = y - y0;
  return (F[y0 * W + x0] * (1 - fx) + F[y0 * W + x1] * fx) * (1 - fy) + (F[y1 * W + x0] * (1 - fx) + F[y1 * W + x1] * fx) * fy;
}

/* FWHM of the dark dip across a vessel at full-res point (X, Y) along unit normal (nx, ny). NaN if unclear. */
export function fwhmAt(full, X, Y, nx, ny, prof) {
  const { F, W, H, k } = full, R = 7 * k, step = 0.5, ns = Math.round(2 * R / step) + 1;
  for (let i = 0; i < ns; i++) { const t = -R + i * step; prof[i] = bil(F, W, H, X + t * nx, Y + t * ny); if (!(prof[i] === prof[i])) return { w: NaN }; }
  const c0 = Math.round((R - 2 * k) / step), c1 = Math.round((R + 2 * k) / step);
  let im = c0; for (let i = c0; i <= c1; i++) if (prof[i] < prof[im]) im = i;
  const sorted = Array.from(prof.subarray(0, ns)).sort((a, b) => a - b), base = sorted[Math.floor(0.9 * (ns - 1))];
  const depth = base - prof[im];
  if (depth < 0.01) return { w: NaN };
  const lev = prof[im] + depth / 2;
  let l = im; while (l > 0 && prof[l] < lev) l--;
  let r = im; while (r < ns - 1 && prof[r] < lev) r++;
  if (prof[l] < lev || prof[r] < lev) return { w: NaN };
  const xl = l + (lev - prof[l]) / (prof[l + 1] - prof[l]), xr = r - (lev - prof[r]) / (prof[r - 1] - prof[r]);
  // integrated absorption across the vessel: blur spreads the dip but conserves its area, so this tracks lumen width
  const half = Math.max(xr - xl, 2 / step), i0 = Math.max(0, Math.floor(im - 1.5 * half)), i1 = Math.min(ns - 1, Math.ceil(im + 1.5 * half));
  let area = 0; for (let i = i0; i <= i1; i++) area += Math.max(base - prof[i], 0) * step;
  return { w: (xr - xl) * step, depth, area };
}

/* Measurement points along a loop's limbs: full-res position and the normal to the vessel there. */
export function limbPoints(loop, k) {
  const sk = loop.skel, ytop = loop.box[1], hgt = loop.box[3] - loop.box[1] + 1, pts = [];
  for (const [cx, cy] of sk) {
    if (cy < ytop + 0.15 * hgt && sk.length > 12) continue;           // skip the apex: it is wider by nature
    let sxx = 0, syy = 0, sxy = 0, m = 0;
    for (const [x, y] of sk) { const dx = x - cx, dy = y - cy; if (dx * dx + dy * dy <= 9) { sxx += dx * dx; syy += dy * dy; sxy += dx * dy; m++; } }
    if (m < 3) continue;
    const th = 0.5 * Math.atan2(2 * sxy, sxx - syy);
    pts.push([(cx + 0.5) * k - 0.5, (cy + 0.5) * k - 0.5, -Math.sin(th), Math.cos(th)]);
  }
  return pts;
}

const median = a => { const b = a.slice().sort((p, q) => p - q); return b[b.length >> 1]; };

export function profileWidth(loop, full) {
  const prof = new Float64Array(Math.round(28 * full.k) + 2), widths = [], depths = [];
  for (const [X, Y, nx, ny] of limbPoints(loop, full.k)) {
    const r = fwhmAt(full, X, Y, nx, ny, prof);
    if (r.w === r.w) { widths.push(r.w); depths.push(r.depth); }
  }
  if (widths.length < 3) return { fwhm: NaN, depth: NaN, n: widths.length };
  return { fwhm: median(widths), depth: median(depths), n: widths.length };
}

/* Paired measurements for one loop: the same limb points measured in both visits (each frame shifted by its own
   registration), so differences in which pixels were segmented cannot masquerade as a change.
   A visit is a list of frames { full, dx, dy, blur }: one capture, or a burst of captures of the same finger.
   At each point the median over the burst is taken first, which removes capture noise (sensor, focus, JPEG).
   Returns medians over points of log(B/A) for FWHM, blur-deconvolved FWHM, integrated absorption and depth. */
export function pairedRatios(loopA, visitA, visitB) {
  const k = visitA[0].full.k, prof = new Float64Array(Math.round(28 * k) + 2), f = [], dc = [], ar = [], dp = [], wa = [];
  const dec = (w, s) => Math.sqrt(Math.max(w * w - (2.355 * s) ** 2, (0.25 * w) ** 2));
  const at1 = (visit, X, Y, nx, ny) => {
    const w = [], d = [], a = [], h = [];
    for (const fr of visit) {
      const r = fwhmAt(fr.full, X + fr.dx, Y + fr.dy, nx, ny, prof);
      if (!(r.w === r.w) || !(r.area > 0)) continue;
      w.push(Math.log(r.w)); d.push(Math.log(dec(r.w, fr.blur))); a.push(Math.log(r.area)); h.push(Math.log(r.depth));
    }
    return w.length * 2 >= visit.length ? [mid(w), mid(d), mid(a), mid(h)] : null;   // most of the burst must see the vessel here
  };
  for (const [X, Y, nx, ny] of limbPoints(loopA, k)) {
    const a = at1(visitA, X, Y, nx, ny); if (!a) continue;
    const b = at1(visitB, X, Y, nx, ny); if (!b) continue;
    f.push(b[0] - a[0]); dc.push(b[1] - a[1]); ar.push(b[2] - a[2]); dp.push(b[3] - a[3]); wa.push(Math.exp(a[0]));
  }
  if (f.length < 3) return null;
  return { f: median(f), dec: median(dc), area: median(ar), depth: median(dp), wA: median(wa), n: f.length };
}

// median that averages the two middle values, so an even-sized burst is not biased
const mid = a => { const b = a.slice().sort((p, q) => p - q), m = b.length >> 1; return b.length % 2 ? b[m] : (b[m - 1] + b[m]) / 2; };

// true lumen width (full-res px) ≈ a + b·fwhm + c·blur + d·sqrt(max(fwhm² − (2.355·blur)², 0)), fitted on simulations.
// The residual SD grows with blur, which gives each width its error bar.
export function calibrateWidth(model, fwhm, blurFull) {
  const c = model.width;
  const dec = Math.sqrt(Math.max(fwhm * fwhm - (2.355 * blurFull) ** 2, 0));
  const est = c.a + c.b * fwhm + c.c * blurFull + c.d * dec;
  const sd = c.sd0 + c.sd1 * blurFull;
  return { px: Math.max(est, 0.5), sdPx: sd };
}

/* ---------- full analysis ---------- */
export function analyze(model, rgba, W, H, umPerPx) {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const img = prepare(rgba, W, H);
  const fx = features(img);
  const maps = classify(model, fx);
  const L = loops(model, fx, maps);
  const q = quality(model, fx, maps, L.length);
  const um = umPerPx * img.k;                                     // micrometers per working pixel
  const full = fullFlat(rgba, W, H, img.k);
  const blurFull = q.blurPx * img.k;
  for (const l of L) {
    const p = profileWidth(l, full);
    l.fwhm = p.fwhm; l.depth = p.depth;
    if (p.fwhm === p.fwhm) {
      const cw = calibrateWidth(model, p.fwhm, blurFull);
      l.widthUm = cw.px * umPerPx; l.widthSdUm = cw.sdPx * umPerPx;
    } else { l.widthUm = NaN; l.widthSdUm = NaN; }
    l.heightUm = l.feats[1] * um;
  }
  const fovMm = img.w * um / 1000;
  return {
    img, fx, maps, loops: L, quality: q, umPerWorkPx: um, density: L.length / fovMm, fovMm, full,
    ms: (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0,
  };
}

/* ---------- 7. change tracking ----------
   Widths are compared as a PAIRED test-retest statistic: the log ratio of the raw profile widths of the same
   loop in the two visits. Bias in the absolute calibration cancels; what is left is measurement noise, whose
   size (as a function of focus blur) was measured on simulated unchanged loops scanned twice. */
function fft(re, im, inv) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (inv ? 2 : -2) * Math.PI / len, wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let j = 0; j < len / 2; j++) {
        const ar = re[i + j], ai = im[i + j], br = re[i + j + len / 2] * cr - im[i + j + len / 2] * ci, bi = re[i + j + len / 2] * ci + im[i + j + len / 2] * cr;
        re[i + j] = ar + br; im[i + j] = ai + bi; re[i + j + len / 2] = ar - br; im[i + j + len / 2] = ai - bi;
        const t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t;
      }
    }
  }
}

function fft2(re, im, W, H, inv) {
  const rr = new Float64Array(W), ri = new Float64Array(W);
  for (let y = 0; y < H; y++) { for (let x = 0; x < W; x++) { rr[x] = re[y * W + x]; ri[x] = im[y * W + x]; } fft(rr, ri, inv); for (let x = 0; x < W; x++) { re[y * W + x] = rr[x]; im[y * W + x] = ri[x]; } }
  const cr = new Float64Array(H), ci = new Float64Array(H);
  for (let x = 0; x < W; x++) { for (let y = 0; y < H; y++) { cr[y] = re[y * W + x]; ci[y] = im[y * W + x]; } fft(cr, ci, inv); for (let y = 0; y < H; y++) { re[y * W + x] = cr[y]; im[y * W + x] = ci[y]; } }
}

/* Translation that maps image A onto image B, from phase correlation of the capillary probability maps. */
export function register(a, b, w, h, maxShift = 120) {
  let W = 1; while (W < w * 2) W <<= 1;
  let H = 1; while (H < h * 2) H <<= 1;
  const load = m => {
    const re = new Float64Array(W * H), im = new Float64Array(W * H);
    let mean = 0; for (let i = 0; i < w * h; i++) mean += m[i]; mean /= w * h;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const win = (0.5 - 0.5 * Math.cos(2 * Math.PI * (x + 0.5) / w)) * (0.5 - 0.5 * Math.cos(2 * Math.PI * (y + 0.5) / h));
      re[y * W + x] = (m[y * w + x] - mean) * win;
    }
    fft2(re, im, W, H, false);
    return [re, im];
  };
  const [ar, ai] = load(a), [br, bi] = load(b);
  const re = new Float64Array(W * H), im = new Float64Array(W * H);
  for (let i = 0; i < W * H; i++) {
    const r = br[i] * ar[i] + bi[i] * ai[i], c = bi[i] * ar[i] - br[i] * ai[i], m = Math.hypot(r, c) + 1e-12;
    re[i] = r / m; im[i] = c / m;
  }
  fft2(re, im, W, H, true);
  let best = -Infinity, bx = 0, by = 0;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const sx = x < W / 2 ? x : x - W, sy = y < H / 2 ? y : y - H;
    if (Math.abs(sx) > maxShift || Math.abs(sy) > maxShift) continue;
    if (re[y * W + x] > best) { best = re[y * W + x]; bx = sx; by = sy; }
  }
  const v = (sx, sy) => re[((sy + H) % H) * W + ((sx + W) % W)];
  const sub = (m, c, p) => { const d = m - 2 * c + p; return d ? 0.5 * (m - p) / d : 0; };
  const dx = bx + sub(v(bx - 1, by), best, v(bx + 1, by)), dy = by + sub(v(bx, by - 1), best, v(bx, by + 1));
  let mean = 0; for (let i = 0; i < W * H; i++) mean += re[i]; mean /= W * H;
  let sd = 0; for (let i = 0; i < W * H; i++) sd += (re[i] - mean) ** 2; sd = Math.sqrt(sd / (W * H));
  return { dx, dy, peak: best, snr: (best - mean) / (sd + 1e-12) };
}

export const CHANGE_FEATURES = ['fwhm_ratio', 'deconv_ratio', 'area_ratio', 'depth_ratio', 'abs_fwhm_ratio', 'abs_deconv_ratio', 'blur_mean', 'blur_ratio', 'log_width', 'points'];
export function changeFeatures(pr, sh, blurA, blurB) {
  const f = pr.f - sh.f, dc = pr.dec - sh.dec;
  return [f, dc, pr.area - sh.area, pr.depth - sh.depth, Math.abs(f), Math.abs(dc), (blurA + blurB) / 2, Math.log(blurB / blurA), Math.log(pr.wA), Math.log(pr.n)];
}

/* A and B are analyses of one scan each, or arrays of analyses from a burst (several captures in one visit).
   With a burst, the sharpest capture that passes the scan check stands for the visit. opts.combine instead takes the
   median over the whole burst at every point. We tested that and it did not help (see si/README.md), so the page
   does not use it; train/bursts.mjs does, to keep the experiment repeatable. */
export function pickBurst(frames) {
  const ok = frames.filter(r => r.quality.verdict !== 'RETAKE'), use = ok.length ? ok : frames;
  return use.slice().sort((p, q) => p.quality.blurPx - q.quality.blurPx);
}

export function compare(model, visitA, visitB, opts = {}) {
  const cut = v => (opts.combine ? v : v.slice(0, 1));
  const As = cut(pickBurst([].concat(visitA))), Bs = cut(pickBurst([].concat(visitB))), A = As[0], B = Bs[0], change = model.change;
  const { w, h } = A.img;
  const reg = register(A.maps.pV, B.maps.pV, w, h);
  const k = A.img.k, toFrame = (r, g) => ({ full: r.full, dx: g.dx * k, dy: g.dy * k, blur: r.quality.blurPx * k });
  const inA = As.map((r, i) => toFrame(r, i ? register(A.maps.pV, r.maps.pV, w, h) : { dx: 0, dy: 0 }));
  const inB = Bs.map((r, i) => toFrame(r, i ? register(A.maps.pV, r.maps.pV, w, h) : reg));
  const tol = opts.matchTolPx ?? model.change.match_tol_px;
  const pairs = [];
  for (const a of A.loops) for (const b of B.loops) {
    const d = Math.hypot(a.apex[0] + reg.dx - b.apex[0], a.apex[1] + reg.dy - b.apex[1]);
    if (d <= tol) pairs.push([d, a, b]);
  }
  pairs.sort((p, q) => p[0] - q[0]);
  const usedA = new Set(), usedB = new Set(), raw = [];
  const blurA = mid(inA.map(f => f.blur)), blurB = mid(inB.map(f => f.blur));
  for (const [d, a, b] of pairs) {
    if (usedA.has(a) || usedB.has(b)) continue;
    if (!(a.widthUm > 0) || !(b.widthUm > 0)) continue;           // no reliable width on one side: not compared
    usedA.add(a); usedB.add(b);
    const pr = pairedRatios(a, inA, inB);
    if (pr) raw.push({ a, b, d, pr });
  }
  // Focus, lighting, oil and finger pressure shift every loop in a frame together between visits. Most loops do not
  // change, so the median ratio across the frame is that shared shift; it is removed before judging each loop.
  const med = key => (raw.length >= 4 ? mid(raw.map(r => r.pr[key])) : 0);
  const shared = { f: med('f'), dec: med('dec'), area: med('area'), depth: med('depth') };
  const matches = [];
  for (const { a, b, d, pr } of raw) {
    const x = changeFeatures(pr, shared, blurA, blurB);
    const p = mlp(change.net, x)[0];
    // size of the change: a linear estimate of log(width after / width before), trained on simulated visits
    const e = change.effect, lr = e ? e.b + x.reduce((t, v, i) => t + v * e.w[i], 0) : pr.dec - shared.dec, rel = Math.exp(lr) - 1;
    const flag = p >= change.p_threshold && Math.abs(rel) >= change.min_rel;
    matches.push({ a, b, dist: d, p, x, deltaUm: a.widthUm * rel, rel, flag: flag ? (lr > 0 ? 'wider' : 'narrower') : null });
  }
  matches.sort((p, q) => p.a.apex[0] - q.a.apex[0]);                // left to right, as they appear
  // loops present in only one session, ignoring those that fall outside the shared field of view
  const inside = (x, y, m = 8) => x >= m && y >= m && x < w - m && y < h - m;
  const lost = A.loops.filter(a => !usedA.has(a) && inside(a.apex[0] + reg.dx, a.apex[1] + reg.dy));
  const gained = B.loops.filter(b => !usedB.has(b) && inside(b.apex[0] - reg.dx, b.apex[1] - reg.dy));
  return { reg, matches, lost, gained, shared, frames: [As.length, Bs.length], flagged: matches.filter(m => m.flag).length };
}

/* ---------- the check Captrail had before Sentinel ----------
   Same formula as sharpness() in capture-core.js (October 2026): variance of the Laplacian on a 320 px grey copy.
   Kept here only so the page and si/train/gate_trial.py can show what Sentinel changes. Sentinel never uses it. */
export function octoberSharpness(rgba, W, H) {
  const { w, h, R, G, B } = prepare(rgba, W, H), g = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) g[i] = 255 * (0.299 * R[i] + 0.587 * G[i] + 0.114 * B[i]);
  let sum = 0, sum2 = 0, n = 0;
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    const i = y * w + x, l = g[i - 1] + g[i + 1] + g[i - w] + g[i + w] - 4 * g[i];
    sum += l; sum2 += l * l; n++;
  }
  return Math.round(sum2 / n - (sum / n) ** 2);
}
