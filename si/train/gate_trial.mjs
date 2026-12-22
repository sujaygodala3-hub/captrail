// Run Sentinel and October's sharpness score over the tries made by gate_trial.py.
// node si/train/gate_trial.mjs MODEL.json FRAME_DIR OUT.jsonl [part/of]
import fs from 'node:fs';
import path from 'node:path';
import * as S from '../sentinel-core.js';

const [, , modelPath, dir, outPath, part = '0/1'] = process.argv;
const [pi, pn] = part.split('/').map(Number);
const model = JSON.parse(fs.readFileSync(modelPath, 'utf8'));
const names = fs.readdirSync(dir).filter(f => f.endsWith('.json')).map(f => f.slice(0, -5)).sort().filter((_, i) => i % pn === pi);
const out = fs.openSync(outPath, 'w');
for (const name of names) {
  const meta = JSON.parse(fs.readFileSync(path.join(dir, name + '.json'), 'utf8'));
  const rgb = fs.readFileSync(path.join(dir, name + '.rgb')), n = meta.W * meta.H, rgba = new Uint8ClampedArray(n * 4);
  for (let i = 0; i < n; i++) { rgba[4 * i] = rgb[3 * i]; rgba[4 * i + 1] = rgb[3 * i + 1]; rgba[4 * i + 2] = rgb[3 * i + 2]; rgba[4 * i + 3] = 255; }
  const r = S.analyze(model, rgba, meta.W, meta.H, 1.0);
  fs.writeSync(out, JSON.stringify({
    name, truth: meta.loops, sigma_px: meta.sigma_px, glare_frac: meta.glare_frac, px_um: meta.px_um, sharpness: S.octoberSharpness(rgba, meta.W, meta.H),
    quality: { verdict: r.quality.verdict, blurPx: r.quality.blurPx, glareFrac: r.quality.glareFrac },
    loops: r.loops.map(l => ({ apex: l.apex, widthUm: l.widthUm })),
  }) + '\n');
}
