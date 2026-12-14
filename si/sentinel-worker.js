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
      model = await (await fetch(m.url)).json();
      self.postMessage({ type: 'ready', version: model.version });
    } else if (m.type === 'analyze') {
      const r = S.analyze(model, m.data, m.width, m.height, m.umPerPx);
      cache.set(m.key, r);
      const s = summary(m.key, r);
      self.postMessage({ type: 'analyzed', id: m.id, result: s });
    } else if (m.type === 'compare') {
      const A = cache.get(m.a), B = cache.get(m.b);
      if (!A || !B) throw new Error('Both scans need to be analyzed first.');
      if (A.img.w !== B.img.w || A.img.h !== B.img.h) throw new Error('The two scans must have the same size. Use the same microscope settings for both visits.');
      const c = S.compare(model, A, B);
      self.postMessage({
        type: 'compared', id: m.id, result: {
          reg: c.reg, flagged: c.flagged,
          matches: c.matches.map(x => ({ a: x.a.id, b: x.b.id, aW: x.a.widthUm, bW: x.b.widthUm, deltaUm: x.deltaUm, p: x.p, rel: x.rel, flag: x.flag })),
          lost: c.lost.map(l => l.id), gained: c.gained.map(l => l.id),
        },
      });
    }
  } catch (e) {
    self.postMessage({ type: 'error', id: m.id, message: e.message || String(e) });
  }
};
