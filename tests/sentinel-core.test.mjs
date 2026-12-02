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

test('demo: a good scan passes and finds loops; an out-of-focus scan is sent back', () => {
  const g = demo('demo-good'), rg = S.analyze(model, g.data, g.W, g.H, 3.745);
  assert.notEqual(rg.quality.verdict, 'RETAKE', rg.quality.reasons.join(' '));
  assert.ok(rg.loops.length >= truth['demo-good'].loops - 2 && rg.loops.length <= truth['demo-good'].loops + 3, `found ${rg.loops.length}`);
  for (const l of rg.loops) if (l.widthUm === l.widthUm) assert.ok(l.widthSdUm > 0 && l.widthUm > 0);
  const b = demo('demo-blurry'), rb = S.analyze(model, b.data, b.W, b.H, 3.745);
  assert.equal(rb.quality.verdict, 'RETAKE');
  assert.ok(rb.quality.blurPx > rg.quality.blurPx * 2, 'blur estimate should rise sharply');
});

test('demo: glare is detected and blocks measurement', () => {
  const d = demo('demo-glare'), r = S.analyze(model, d.data, d.W, d.H, 3.745);
  assert.ok(Math.abs(r.quality.glareFrac - truth['demo-glare'].glare_frac) < 0.06, `glare ${r.quality.glareFrac}`);
  assert.equal(r.quality.verdict, 'RETAKE');
});

test('demo pair: alignment recovers the re-seated finger and the widened loops are flagged', () => {
  const a = demo('demo-pair-a'), b = demo('demo-pair-b');
  const A = S.analyze(model, a.data, a.W, a.H, 3.745), B = S.analyze(model, b.data, b.W, b.H, 3.745);
  const c = S.compare(model, A, B);
  const [sx, sy] = truth['demo-pair'].shift_px;
  assert.ok(Math.hypot(c.reg.dx * A.img.k - sx, c.reg.dy * A.img.k - sy) < 4, `shift ${c.reg.dx * 2}, ${c.reg.dy * 2}`);
  const widened = truth['demo-pair'].widened_loop_apex_px_in_baseline;
  const hits = c.matches.filter(m => m.flag === 'wider' && widened.some(([x, y]) => Math.hypot(m.a.apex[0] * A.img.k - x, m.a.apex[1] * A.img.k - y) < 40));
  assert.ok(hits.length >= 1, 'at least one widened loop flagged');
  const falseFlags = c.matches.filter(m => m.flag && !widened.some(([x, y]) => Math.hypot(m.a.apex[0] * A.img.k - x, m.a.apex[1] * A.img.k - y) < 40));
  assert.ok(falseFlags.length <= 1, `${falseFlags.length} unchanged loops flagged`);
});

test('published metrics come from a held-out simulated test set and say so', () => {
  assert.match(metrics.caveat, /simulated/i);
  assert.ok(metrics.test_frames >= 100);
  assert.ok(metrics.change.pairs >= 50);
});
