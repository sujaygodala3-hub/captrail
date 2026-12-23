// Tests for the Captrail Sentinel in-browser AI (si/sentinel-core.js) and its shipped model.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import zlib from 'node:zlib';
import * as S from '../si/sentinel-core.js';

const model = JSON.parse(fs.readFileSync(new URL('../si/model/sentinel-v1.json', import.meta.url)));
const metrics = JSON.parse(fs.readFileSync(new URL('../si/model/metrics.json', import.meta.url)));

/* minimal PNG decoder: 8-bit RGB or RGBA, non-interlaced (what Pillow writes for the demos) */
function decodePNG(buf) {
  let p = 8, W = 0, H = 0, ct = 0;
  const idat = [];
  while (p < buf.length) {
    const len = buf.readUInt32BE(p), type = buf.toString('ascii', p + 4, p + 8), data = buf.subarray(p + 8, p + 8 + len);
    if (type === 'IHDR') { W = data.readUInt32BE(0); H = data.readUInt32BE(4); ct = data[9]; assert.equal(data[8], 8); assert.equal(data[12], 0); }
    if (type === 'IDAT') idat.push(data);
    p += 12 + len;
  }
  const bpp = ct === 6 ? 4 : 3, raw = zlib.inflateSync(Buffer.concat(idat)), stride = W * bpp, out = new Uint8ClampedArray(W * H * 4), prev = new Uint8Array(stride), cur = new Uint8Array(stride);
  for (let y = 0; y < H; y++) {
    const f = raw[y * (stride + 1)], line = raw.subarray(y * (stride + 1) + 1, (y + 1) * (stride + 1));
    for (let i = 0; i < stride; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0, b = prev[i], c = i >= bpp ? prev[i - bpp] : 0;
      let v = line[i];
      if (f === 1) v += a; else if (f === 2) v += b; else if (f === 3) v += (a + b) >> 1;
      else if (f === 4) { const pp = a + b - c, pa = Math.abs(pp - a), pb = Math.abs(pp - b), pc = Math.abs(pp - c); v += pa <= pb && pa <= pc ? a : pb <= pc ? b : c; }
      cur[i] = v & 255;
    }
    for (let x = 0; x < W; x++) { out[(y * W + x) * 4] = cur[x * bpp]; out[(y * W + x) * 4 + 1] = cur[x * bpp + 1]; out[(y * W + x) * 4 + 2] = cur[x * bpp + 2]; out[(y * W + x) * 4 + 3] = 255; }
    prev.set(cur);
  }
  return { data: out, W, H };
}
const demo = name => decodePNG(fs.readFileSync(new URL(`../si/demo/${name}.png`, import.meta.url)));
const truth = JSON.parse(fs.readFileSync(new URL('../si/demo/truth.json', import.meta.url)));

test('model file is complete and its layer sizes chain', () => {
  for (const net of [model.pixel, model.focus, model.change.net]) {
    assert.equal(net.mean.length, net.layers[0].in);
    net.layers.forEach((L, i) => { assert.equal(L.W.length, L.in * L.out); assert.equal(L.b.length, L.out); if (i) assert.equal(L.in, net.layers[i - 1].out); });
  }
  assert.equal(model.pixel.layers[0].in, S.NF);
  assert.equal(model.pixel.layers.at(-1).out, 3);
  assert.equal(model.change.net.layers[0].in, S.CHANGE_FEATURES.length);
  assert.ok(model.thresholds.vessel > 0 && model.thresholds.vessel < 1);
});

test('features match the Python training code (fixture computed by si/train/features.py)', () => {
  const fx = JSON.parse(fs.readFileSync(new URL('./fixtures/sentinel-parity.json', import.meta.url)));
  const W = fx.W, H = fx.H, rgba = new Uint8ClampedArray(W * H * 4);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {          // deterministic test pattern, same formula as the fixture script
    const o = (y * W + x) * 4, v = (Math.sin(x / 7) + Math.cos(y / 5)) * 40, ring = Math.abs(Math.hypot(x - 90, y - 60) - 25) < 3 ? -60 : 0;
    rgba[o] = 180 + v + ring; rgba[o + 1] = 120 + v + ring * 1.5; rgba[o + 2] = 90 + v / 2 + ring; rgba[o + 3] = 255;
  }
  const f = S.features(S.prepare(rgba, W, H));
  const sums = Array(S.NF).fill(0);
  for (let i = 0; i < f.w * f.h; i++) for (let j = 0; j < S.NF; j++) sums[j] += f.X[i * S.NF + j];
  sums.forEach((s, j) => assert.ok(Math.abs(s - fx.sums[j]) <= 1e-3 * Math.max(1, Math.abs(fx.sums[j])), `feature ${S.FEATURE_NAMES[j]}: ${s} vs ${fx.sums[j]}`));
});

test('thinning reduces a thick bar to a one-pixel line', () => {
  const w = 20, h = 9, m = new Uint8Array(w * h);
  for (let y = 2; y < 7; y++) for (let x = 2; x < 18; x++) m[y * w + x] = 1;
  const sk = S.thin(m, w, h);
  const cols = new Set(); let n = 0;
  for (let i = 0; i < w * h; i++) if (sk[i]) { n++; cols.add(i % w); }
  assert.ok(n >= 8 && n <= 16, `skeleton length ${n}`);
  assert.ok(n <= cols.size + 2, 'skeleton should be about one pixel thick');
});

test('phase correlation recovers a known shift', () => {
  const w = 160, h = 120, a = new Float32Array(w * h), b = new Float32Array(w * h);
  const blob = (m, cx, cy) => { for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) m[y * w + x] += Math.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 18); };
  for (const [x, y] of [[30, 40], [70, 35], [110, 60], [50, 90], [130, 25]]) { blob(a, x, y); blob(b, x + 9, y - 4); }
  const r = S.register(a, b, w, h);
  assert.ok(Math.abs(r.dx - 9) < 0.6 && Math.abs(r.dy + 4) < 0.6, `got ${r.dx}, ${r.dy}`);
});

test('demo: a good scan passes, finds its loops and keeps true widths inside the error bars; a blurry one is sent back', () => {
  const t = truth['demo-good'].loops, um = truth.um_per_px, g = demo('demo-good'), rg = S.analyze(model, g.data, g.W, g.H, um);
  assert.notEqual(rg.quality.verdict, 'RETAKE', rg.quality.reasons.join(' '));
  assert.ok(Math.abs(rg.loops.length - t.length) <= 1, `found ${rg.loops.length} of ${t.length}`);
  let inside = 0, n = 0;
  for (const l of rg.loops) {
    const hit = t.find(q => q.width_um && Math.hypot(l.apex[0] * rg.img.k - q.apex_px[0], l.apex[1] * rg.img.k - q.apex_px[1]) < 25);
    if (!hit || !(l.widthUm > 0)) continue;
    n++; if (Math.abs(l.widthUm - hit.width_um) <= 1.96 * l.widthSdUm) inside++;
  }
  assert.ok(n >= 3 && inside >= n - 1, `${inside} of ${n} true widths inside the 95% bar`);
  const b = demo('demo-blurry'), rb = S.analyze(model, b.data, b.W, b.H, um);
  assert.equal(rb.quality.verdict, 'RETAKE');
  assert.ok(rb.quality.blurPx > rg.quality.blurPx * 2, 'blur estimate should rise sharply');
});

test('demo: glare is detected and blocks measurement', () => {
  const d = demo('demo-glare'), r = S.analyze(model, d.data, d.W, d.H, 3.745);
  assert.ok(Math.abs(r.quality.glareFrac - truth['demo-glare'].glare_frac) < 0.06, `glare ${r.quality.glareFrac}`);
  assert.equal(r.quality.verdict, 'RETAKE');
});

test('change tracker: the same scan twice shows no shift and no change, alone or as a burst', () => {
  const g = demo('demo-good'), A = S.analyze(model, g.data, g.W, g.H, truth.um_per_px);
  for (const c of [S.compare(model, A, A), S.compare(model, [A, A, A], [A, A, A]), S.compare(model, [A, A, A], [A, A, A], { combine: true })]) {
    assert.ok(Math.hypot(c.reg.dx, c.reg.dy) < 0.1);
    assert.ok(c.matches.length >= 3);
    assert.equal(c.flagged, 0);
    assert.equal(c.lost.length + c.gained.length, 0);
  }
});

test('a burst drops captures that fail the check and leads with the sharpest', () => {
  const f = (verdict, blurPx) => ({ quality: { verdict, blurPx } });
  const picked = S.pickBurst([f('GOOD', 0.9), f('RETAKE', 0.2), f('GOOD', 0.6), f('USABLE', 1.4)]);
  assert.deepEqual(picked.map(r => r.quality.blurPx), [0.6, 0.9, 1.4]);
});

test('every file the offline worker saves exists', () => {
  const sw = fs.readFileSync(new URL('../sw.js', import.meta.url), 'utf8');
  const files = new Function(sw.match(/const FILES = \[[\s\S]*?\n?.*\)\)\];/)[0] + ' return FILES;')();
  assert.ok(files.length > 20);
  for (const f of files) assert.ok(fs.existsSync(new URL('../' + f, import.meta.url)), f);
});

test('published metrics come from a held-out simulated test set and say so', () => {
  assert.match(metrics.caveat, /simulated/i);
  assert.ok(metrics.test_frames >= 100);
  assert.ok(metrics.change.best.visits_total >= 100);
});

test('the demo story holds: the old sharpness score keeps the glare scan, Sentinel refuses it and measures the good one', () => {
  const um = truth.um_per_px, [soft, glare, good] = ['demo-soft', 'demo-glare', 'demo-good'].map(n => { const d = demo(n); return { old: S.octoberSharpness(d.data, d.W, d.H), v: S.analyze(model, d.data, d.W, d.H, um).quality }; });
  assert.ok(glare.old > soft.old && soft.old > good.old, `${glare.old} ${soft.old} ${good.old}`);
  for (const bad of [soft, glare]) { assert.equal(bad.v.verdict, 'RETAKE'); assert.ok(bad.v.reasons.length, 'a refusal must say why'); }
  assert.notEqual(good.v.verdict, 'RETAKE');
});

test('the head-to-head results say they are simulated and add up', () => {
  const d = JSON.parse(fs.readFileSync(new URL('../si/model/gate-trial.json', import.meta.url)));
  assert.match(d.data, /simulated/);
  for (const P of [d.policies, d.same_light.policies]) for (const p of Object.values(P)) {
    assert.equal(p.correct + p.off_by_more_than_25pct + p.not_a_loop, p.widths);
    assert.ok(Math.abs((p.off_by_more_than_25pct + p.not_a_loop) / p.widths - p.wrong_share) < 1e-9);
    assert.ok(p.wrong_share_ci95[0] <= p.wrong_share && p.wrong_share <= p.wrong_share_ci95[1]);
  }
  // the split of Sentinel into ranking and refusing, and the constant-answer baseline, have to be published with it
  assert.equal(d.policies.rank_only.refused, 0);
  assert.equal(d.policies.refuse_only.refused, d.policies.sentinel.refused);
  assert.equal(d.per_try.passed.tries + d.per_try.refused.tries, d.fingers * d.tries);
  assert.ok(d.constant_answer.constant_within_25pct > 0 && d.max_sharpness > 0);
});
