// Runs Sentinel off the main thread so the page stays responsive. Module worker.
import * as S from './sentinel-core.js';

let model = null;
const cache = new Map();

function summary(key, r) {
  return {
    key, w: r.img.w, h: r.img.h, k: r.img.k, pV: r.maps.pV, pG: r.maps.pG, vt: r.maps.vt, gt: r.maps.gt,
    quality: { verdict: r.quality.verdict, reasons: r.quality.reasons, blurPx: r.quality.blurPx, glareFrac: r.quality.glareFrac, vesselFrac: r.quality.vesselFrac, confidence: r.quality.confidence },
    limits: model.quality, density: r.density, fovMm: r.fovMm, umPerWorkPx: r.umPerWorkPx, ms: r.ms,
    loops: r.loops.map(l => ({ id: l.id, apex: l.apex, box: l.box, tortuosity: l.tortuosity, widthUm: l.widthUm, widthSdUm: l.widthSdUm, heightUm: l.heightUm })),
  };
}

self.onmessage = async ({ data: m }) => {
  try {
    if (m.type === 'load') {
      const res = await fetch(m.url);
      if (!res.ok) throw new Error('The model file could not be loaded.');
      model = await res.json();
      self.postMessage({ type: 'ready', version: model.version });
    } else if (m.type === 'analyze') {
      const r = S.analyze(model, m.data, m.width, m.height, m.umPerPx);
      r.fx = null;                                   // the pixel features are large and not needed again
      cache.set(m.key, r);
      const s = summary(m.key, r);
      if (m.october) s.october = S.octoberSharpness(m.data, m.width, m.height);   // for the side-by-side only
      self.postMessage({ type: 'analyzed', id: m.id, result: s });
    } else if (m.type === 'compare') {
      // a and b are lists of keys: one capture, or a burst from the same visit
      const A = m.a.map(k => cache.get(k)), B = m.b.map(k => cache.get(k)), all = [...A, ...B];
      if (all.some(r => !r)) throw new Error('Both visits need to be analyzed first.');
      if (all.some(r => r.img.w !== A[0].img.w || r.img.h !== A[0].img.h || r.img.k !== A[0].img.k)) throw new Error('All captures must have the same size. Use the same microscope settings for both visits.');
      const c = S.compare(model, A, B);
      self.postMessage({
        type: 'compared', id: m.id, result: {
          reg: c.reg, flagged: c.flagged,
          leadA: m.a[A.indexOf(S.pickBurst(A)[0])], leadB: m.b[B.indexOf(S.pickBurst(B)[0])],
          matches: c.matches.map(x => ({ a: x.a.id, b: x.b.id, aW: x.a.widthUm, bW: x.b.widthUm, deltaUm: x.deltaUm, p: x.p, rel: x.rel, flag: x.flag })),
          lost: c.lost.map(l => l.id), gained: c.gained.map(l => l.id),
        },
      });
    } else if (m.type === 'forget') {
      for (const k of m.keys) cache.delete(k);
    }
  } catch (e) {
    self.postMessage({ type: 'error', id: m.id, message: e.message || String(e) });
  }
};
