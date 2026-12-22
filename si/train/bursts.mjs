// Measure every matched loop in simulated burst visits, using the site's own code, for several capture counts.
// node si/train/bursts.mjs MODEL.json DATA_DIR SPLIT OUT.jsonl [part/of]
// Modes: single = first capture only, best = sharpest of the burst, burst3 / burst5 = first 3 / all 5 captures combined.
import fs from 'node:fs';
import path from 'node:path';
import * as S from '../sentinel-core.js';

const [, , modelPath, dir, split, outPath, part = '0/1'] = process.argv;
const [pi, pn] = part.split('/').map(Number);
const model = JSON.parse(fs.readFileSync(modelPath, 'utf8')), d = path.join(dir, split);
const ids = [...new Set(fs.readdirSync(d).filter(f => f.endsWith('_a0.json')).map(f => f.slice(0, -8)))].sort().filter((_, i) => i % pn === pi);
const out = fs.openSync(outPath, 'w');

function load(name) {
  const meta = JSON.parse(fs.readFileSync(path.join(d, name + '.json'), 'utf8'));
  const rgb = fs.readFileSync(path.join(d, name + '.rgb')), n = meta.W * meta.H, rgba = new Uint8ClampedArray(n * 4);
  for (let i = 0; i < n; i++) { rgba[4 * i] = rgb[3 * i]; rgba[4 * i + 1] = rgb[3 * i + 1]; rgba[4 * i + 2] = rgb[3 * i + 2]; rgba[4 * i + 3] = 255; }
  const r = S.analyze(model, rgba, meta.W, meta.H, 1.0);
  r.meta = meta; r.fx = null;
  return r;
}
function truthOf(loop, truth) {
  let best = null, bd = 36;
  for (const t of truth) {
    const [x0, y0, x1, y1] = t.box;
    if (loop.apex[0] < x0 - 4 || loop.apex[0] > x1 + 4 || loop.apex[1] < y0 - 4 || loop.apex[1] > y1 + 4) continue;
    const dd = Math.hypot(loop.apex[0] - t.apex[0], loop.apex[1] - t.apex[1]);
    if (dd < bd) { bd = dd; best = t.i; }
  }
  return best;
}

for (const id of ids) {
  const n = fs.readdirSync(d).filter(f => f.startsWith(id + '_a') && f.endsWith('.json')).length;
  const get = v => Array.from({ length: n }, (_, c) => load(`${id}_${v}${c}`));
  const A = get('a'), B = get('b'), factors = A[0].meta.factors, modes = {};
  const ok = v => v.filter(r => r.quality.verdict !== 'RETAKE').length;
  const pick = { single: [[A[0]], [B[0]], 1], best: [[S.pickBurst(A)[0]], [S.pickBurst(B)[0]], 1], burst3: [A.slice(0, 3), B.slice(0, 3), 2], burst5: [A, B, 3] };
  for (const [mode, [a, b, need]] of Object.entries(pick)) {
    if (ok(a) < need || ok(b) < need) { modes[mode] = null; continue; }     // the visit does not pass the scan check
    const c = S.compare(model, a, b, { combine: true }), lead = S.pickBurst(a)[0], leadB = S.pickBurst(b)[0], used = new Set(), m = [];
    for (const q of c.matches) {
      const t = truthOf(q.a, lead.meta.loops);
      if (t === null || used.has(t)) continue;
      used.add(t);
      m.push({ x: q.x, y: Math.abs(factors[t] - 1) > 0.01 ? 1 : 0, factor: factors[t], rel: q.rel, flag: !!q.flag, p: q.p });
    }
    const s = [leadB.meta.shift_px[0] - lead.meta.shift_px[0], leadB.meta.shift_px[1] - lead.meta.shift_px[1]];
    modes[mode] = { matches: m, regErrPx: Math.hypot(c.reg.dx - s[0], c.reg.dy - s[1]) };
  }
  fs.writeSync(out, JSON.stringify({ id, modes }) + '\n');
}
