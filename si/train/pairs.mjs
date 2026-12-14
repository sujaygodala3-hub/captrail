// Evaluate the change tracker on held-out simulated session pairs (same capillaries scanned twice).
// node si/train/pairs.mjs MODEL.json DATA_DIR OUT.jsonl
import fs from 'node:fs';
import path from 'node:path';
import * as S from '../sentinel-core.js';

const [, , modelPath, dir, outPath, sub = 'pairs'] = process.argv;
const model = JSON.parse(fs.readFileSync(modelPath, 'utf8'));
const d = path.join(dir, sub);
const ids = [...new Set(fs.readdirSync(d).filter(f => f.endsWith('_a.json')).map(f => f.slice(0, -7)))].sort();
const out = fs.createWriteStream(outPath);

function load(name) {
  const meta = JSON.parse(fs.readFileSync(path.join(d, name + '.json'), 'utf8'));
  const rgb = fs.readFileSync(path.join(d, name + '.rgb')), n = meta.W * meta.H, rgba = new Uint8ClampedArray(n * 4);
  for (let i = 0; i < n; i++) { rgba[4 * i] = rgb[3 * i]; rgba[4 * i + 1] = rgb[3 * i + 1]; rgba[4 * i + 2] = rgb[3 * i + 2]; rgba[4 * i + 3] = 255; }
  return { meta, A: S.analyze(model, rgba, meta.W, meta.H, 1.0) };
}

function truthOf(loop, truth) {
  let best = null, bd = Infinity;
  for (const t of truth) {
    const [x0, y0, x1, y1] = t.box;
    if (loop.apex[0] < x0 - 4 || loop.apex[0] > x1 + 4 || loop.apex[1] < y0 - 4 || loop.apex[1] > y1 + 4) continue;
    const dd = Math.hypot(loop.apex[0] - t.apex[0], loop.apex[1] - t.apex[1]);
    if (dd < bd && dd < 36) { bd = dd; best = t.i; }
  }
  return best;
}

for (const id of ids) {
  const a = load(id + '_a'), b = load(id + '_b');
  const c = S.compare(model, a.A, b.A);
  const truth = a.meta.loops;
  const used = new Set();
  const matches = c.matches.map(m => {
    let ti = truthOf(m.a, truth);
    if (ti !== null && used.has(ti)) ti = null;
    if (ti !== null) used.add(ti);
    return { truth_i: ti, flag: m.flag, p: m.p, x: m.x, deltaUm: m.deltaUm, lr: Math.log(1 + m.rel), blur: (a.A.quality.blurPx + b.A.quality.blurPx), blurA: a.A.quality.blurPx * 2, blurB: b.A.quality.blurPx * 2, sA: a.meta.sigma_px_full, sB: b.meta.sigma_px_full };
  });
  const vis = truth.filter(t => t.apex[0] >= 0 && t.apex[0] < 320 && t.apex[1] >= 2 && t.apex[1] < 230).length;
  out.write(JSON.stringify({ id, reg: c.reg, shift: b.meta.shift_px, factors: a.meta.factors, matches, n_true: vis, matched_true: used.size,
    quality: [a.A.quality.verdict, b.A.quality.verdict] }) + '\n');
}
out.end();
