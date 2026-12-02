// Run the in-browser Sentinel pipeline (same code the website runs) over a folder of simulated frames.
// node si/train/pipeline.mjs MODEL.json DATA_DIR SPLIT OUT.jsonl [--partial]
// --partial: the model only has the pixel network yet; skip the focus and width models.
import fs from 'node:fs';
import path from 'node:path';
import * as S from '../sentinel-core.js';

const [, , modelPath, dir, split, outPath, flag] = process.argv;
const model = JSON.parse(fs.readFileSync(modelPath, 'utf8'));
const partial = flag === '--partial';
const d = path.join(dir, split);
const names = fs.readdirSync(d).filter(f => f.endsWith('.json')).map(f => f.slice(0, -5)).sort();
const out = fs.createWriteStream(outPath);

function load(name) {
  const meta = JSON.parse(fs.readFileSync(path.join(d, name + '.json'), 'utf8'));
  const rgb = fs.readFileSync(path.join(d, name + '.rgb')), n = meta.W * meta.H, rgba = new Uint8ClampedArray(n * 4);
  for (let i = 0; i < n; i++) { rgba[4 * i] = rgb[3 * i]; rgba[4 * i + 1] = rgb[3 * i + 1]; rgba[4 * i + 2] = rgb[3 * i + 2]; rgba[4 * i + 3] = 255; }
  const lab = fs.readFileSync(path.join(d, name + '.lab'));
  return { meta, rgba, lab };
}

for (const name of names) {
  const { meta, rgba, lab } = load(name);
  let rec;
  if (partial) {
    const img = S.prepare(rgba, meta.W, meta.H), fx = S.features(img), maps = S.classify(model, fx);
    const g = S.globalFeatures(fx, maps);
    const comps = S.loops(model, fx, maps);
    const full = S.fullFlat(rgba, meta.W, meta.H, img.k);
    for (const l of comps) { const p = S.profileWidth(l, full); l.fwhm = p.fwhm; l.depth = p.depth; }
    rec = { maps, loops: comps, global: g, quality: null };
  } else {
    const r = S.analyze(model, rgba, meta.W, meta.H, 1.0);
    rec = { maps: r.maps, loops: r.loops, global: r.quality.global, quality: r.quality };
  }
  // pixel confusion against the label (0 skin, 1 capillary, 2 glare)
  const { pV, pG, vt, gt } = rec.maps;
  let tp = 0, fp = 0, fn = 0, gtp = 0, gfp = 0, gfn = 0;
  for (let i = 0; i < lab.length; i++) {
    const pg = pG[i] > gt, pv = !pg && pV[i] > vt;
    if (pv && lab[i] === 1) tp++; else if (pv) fp++; else if (lab[i] === 1) fn++;
    if (pg && lab[i] === 2) gtp++; else if (pg) gfp++; else if (lab[i] === 2) gfn++;
  }
  out.write(JSON.stringify({
    name, sigma_px: meta.sigma_px, blank: meta.blank, enhanced: meta.enhanced, truth: meta.loops, shift: meta.shift_px || null, factors: meta.factors || null,
    global: rec.global, quality: rec.quality && { verdict: rec.quality.verdict, blurPx: rec.quality.blurPx, glareFrac: rec.quality.glareFrac },
    pix: { tp, fp, fn, gtp, gfp, gfn },
    loops: rec.loops.map(l => ({ apex: l.apex, box: l.box, feats: l.feats, fwhm: l.fwhm ?? null, depth: l.depth ?? null, tortuosity: l.tortuosity, widthUm: l.widthUm, widthSdUm: l.widthSdUm })),
  }) + '\n');
}
out.end();
