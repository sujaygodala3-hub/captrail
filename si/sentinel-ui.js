// Captrail Sentinel page: inputs, worker calls and drawing.
const $ = s => document.querySelector(s);
const $$ = s => [...document.querySelectorAll(s)];
const BASE = new URL('.', import.meta.url);
const worker = new Worker(new URL('sentinel-worker.js', BASE), { type: 'module' });
let seq = 0;
const pending = new Map();
const ready = new Promise((res, rej) => {
  worker.addEventListener('message', ({ data }) => {
    if (data.type === 'ready') return res(data);
    const p = pending.get(data.id);
    if (!p) return;
    pending.delete(data.id);
    data.type === 'error' ? p.rej(new Error(data.message)) : p.res(data.result);
  });
  worker.addEventListener('error', e => rej(e));
});
worker.postMessage({ type: 'load', url: new URL('model/sentinel-v1.json', BASE).href });
const call = msg => new Promise((res, rej) => { const id = ++seq; pending.set(id, { res, rej }); worker.postMessage({ ...msg, id }); });

const state = { frames: {}, results: {}, compare: null, view: 'ai', tview: 'overlay' };
const fmt = (v, d = 1) => (Number.isFinite(v) ? v.toFixed(d) : '–');
const umPerPx = () => { const v = parseFloat($('#umPerPx').value); return v > 0 ? v : 3.745; };
try { const s = localStorage.getItem('captrail.sentinel.umPerPx'); if (s) $('#umPerPx').value = s; } catch {}

/* ---------- inputs ---------- */
function toFrame(source, w, h) {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  const g = c.getContext('2d', { willReadFrequently: true });
  g.drawImage(source, 0, 0, w, h);
  return { canvas: c, data: g.getImageData(0, 0, w, h) };
}

async function loadImage(src) {
  const img = new Image();
  img.decoding = 'async';
  img.src = src;
  await img.decode();
  let w = img.naturalWidth, h = img.naturalHeight;
  const max = 1920;                                   // keep big phone photos fast
  if (w > max) { h = Math.round(h * max / w); w = max; }
  return toFrame(img, w, h);
}

// Demo scans were simulated at 0.9 µm per pixel; your own scans use your calibration.
const DEMO_UM = 0.9, CAL_HELP = $('#calHelp').textContent;
function useScale(demo) {
  let mine = 3.745;
  try { const s = parseFloat(localStorage.getItem('captrail.sentinel.umPerPx')); if (s > 0) mine = s; } catch {}
  $('#umPerPx').value = demo ? DEMO_UM : mine;
  $('#calHelp').textContent = demo ? `Demo scans were simulated at ${DEMO_UM} µm/px. Your own scans use your calibration.` : CAL_HELP;
}

async function setFrame(slot, frame, demo = false) {
  useScale(demo);
  state.frames[slot] = frame;
  await analyze(slot);
}

$$('input[type=file][data-slot]').forEach(inp => inp.addEventListener('change', async () => {
  const f = inp.files[0];
  if (!f) return;
  const url = URL.createObjectURL(f);
  try { await setFrame(inp.dataset.slot, await loadImage(url)); } catch (e) { alert('Could not read that image: ' + e.message); } finally { URL.revokeObjectURL(url); inp.value = ''; }
}));

$$('[data-demo]').forEach(b => b.addEventListener('click', async () => {
  await setFrame(b.dataset.demo, await loadImage(new URL('demo/' + b.dataset.file, BASE).href), true);
}));
$('#demoPair').addEventListener('click', async () => {
  const [a, b] = await Promise.all([loadImage(new URL('demo/demo-pair-a.png', BASE).href), loadImage(new URL('demo/demo-pair-b.png', BASE).href)]);
  useScale(true);
  state.frames.a = a; state.frames.b = b;
  await Promise.all([analyze('a'), analyze('b')]);
});

/* camera: the USB microscope shows up as a webcam */
let stream = null;
async function startCamera(slot) {
  stopCamera();
  const box = $('#camera-' + slot), video = box.querySelector('video');
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 } }, audio: false });
  } catch (e) { alert('Camera not available: ' + e.message); return; }
  video.srcObject = stream;
  await video.play();
  box.hidden = false;
}
function stopCamera() {
  if (stream) stream.getTracks().forEach(t => t.stop());
  stream = null;
  $$('.sn-camera').forEach(b => { b.hidden = true; b.querySelector('video').srcObject = null; });
}
$$('[data-camera]').forEach(b => b.addEventListener('click', () => startCamera(b.dataset.camera)));
$$('[data-stop]').forEach(b => b.addEventListener('click', stopCamera));
$$('[data-snap]').forEach(b => b.addEventListener('click', async () => {
  const slot = b.dataset.snap, video = $('#camera-' + slot + ' video');
  const frame = toFrame(video, video.videoWidth, video.videoHeight);
  stopCamera();
  await setFrame(slot, frame);
}));

/* ---------- analysis ---------- */
async function analyze(slot) {
  const fr = state.frames[slot];
  if (!fr) return;
  const busy = slot === 'scan' ? $('#panel-scan') : $('#slot-' + slot);
  busy.classList.add('sn-busy');
  try {
    await ready;
    const { data, width, height } = fr.data;
    const r = await call({ type: 'analyze', key: slot, data, width, height, umPerPx: umPerPx() });
    state.results[slot] = r;
    if (slot === 'scan') renderScan(); else { renderSlot(slot); await maybeCompare(); }
  } catch (e) { alert('Sentinel could not analyze this image: ' + e.message); } finally { busy.classList.remove('sn-busy'); }
}

let calTimer;
$('#umPerPx').addEventListener('input', () => {
  clearTimeout(calTimer);
  calTimer = setTimeout(() => {
    try { localStorage.setItem('captrail.sentinel.umPerPx', String(umPerPx())); } catch {}
    Object.keys(state.frames).forEach(analyze);
  }, 350);
});

/* ---------- drawing ---------- */
function overlayCanvas(r, mode) {
  const { w, h, pV, pG, vt, gt } = r, c = document.createElement('canvas');
  c.width = w; c.height = h;
  const g = c.getContext('2d'), im = g.createImageData(w, h), d = im.data;
  for (let i = 0; i < w * h; i++) {
    const o = i * 4;
    if (mode === 'heat') { const v = pV[i]; d[o] = 255; d[o + 1] = 77 + 150 * (1 - v); d[o + 2] = 90; d[o + 3] = Math.round(220 * v); continue; }
    if (pG[i] > gt) { d[o] = 61; d[o + 1] = 139; d[o + 2] = 253; d[o + 3] = 150; }
    else if (pV[i] > vt) { d[o] = 255; d[o + 1] = 77; d[o + 2] = 90; d[o + 3] = 170; }
  }
  g.putImageData(im, 0, 0);
  return c;
}

function labelLoops(g, r, scale, opts = {}) {
  g.font = `600 ${Math.max(12, Math.round(13 * scale / 2))}px Inter, system-ui, sans-serif`;
  g.textAlign = 'center';
  for (const l of r.loops) {
    const x = (l.apex[0] + 0.5 + (opts.dx || 0)) * scale, y = (l.apex[1] + (opts.dy || 0)) * scale;
    const hot = opts.flags?.has(l.id);
    g.beginPath(); g.arc(x, y, hot ? 9 : 4, 0, 7);
    g.fillStyle = hot ? '#FFD54A' : '#fff'; g.fill();
    if (hot) { g.lineWidth = 2; g.strokeStyle = '#17110F'; g.stroke(); }
    const label = String(opts.labels?.get(l.id) ?? l.id);
    g.lineWidth = 4; g.strokeStyle = 'rgba(20,10,11,.85)'; g.strokeText(label, x, y - 12);
    g.fillStyle = hot ? '#FFD54A' : '#fff'; g.fillText(label, x, y - 12);
  }
}

function drawScan() {
  const r = state.results.scan, fr = state.frames.scan, cv = $('#canvas-scan');
  cv.width = fr.canvas.width; cv.height = fr.canvas.height;
  const g = cv.getContext('2d');
  g.drawImage(fr.canvas, 0, 0);
  if (state.view === 'orig') return;
  g.fillStyle = 'rgba(20,10,11,.25)'; g.fillRect(0, 0, cv.width, cv.height);
  g.imageSmoothingEnabled = true;
  g.drawImage(overlayCanvas(r, state.view), 0, 0, r.w * r.k, r.h * r.k);
  if (state.view === 'ai') labelLoops(g, r, r.k);
}

function renderScan() {
  const r = state.results.scan, q = r.quality;
  $('#result-scan').hidden = false;
  drawScan();
  const v = $('#verdict-scan');
  v.className = 'sn-verdict ' + q.verdict.toLowerCase();
  v.innerHTML = { GOOD: 'Good scan', USABLE: 'Usable', RETAKE: 'Retake' }[q.verdict] + ` <small>${q.verdict === 'RETAKE' ? 'Measurements below are not reliable' : 'Ready to measure'}</small>`;
  $('#reasons-scan').innerHTML = q.reasons.map(t => `<li>${t}</li>`).join('');
  const blurUm = q.blurPx * r.umPerWorkPx;
  $('#m-blur').textContent = `${fmt(blurUm, 1)} µm`;
  const bmax = r.limits.max_blur_px * 1.6;
  $('#bar-blur').style.width = Math.min(100, q.blurPx / bmax * 100) + '%';
  $('#bar-blur').classList.toggle('over', q.blurPx > r.limits.max_blur_px);
  $('#lim-blur').style.left = (r.limits.max_blur_px / bmax * 100) + '%';
  $('#m-glare').textContent = `${fmt(q.glareFrac * 100, 1)}%`;
  const gmax = r.limits.max_glare_frac * 2;
  $('#bar-glare').style.width = Math.min(100, q.glareFrac / gmax * 100) + '%';
  $('#bar-glare').classList.toggle('over', q.glareFrac > r.limits.max_glare_frac);
  $('#lim-glare').style.left = '50%';
  $('#m-loops').textContent = r.loops.length;
  $('#m-density').textContent = `${fmt(r.density, 1)} / mm`;
  const ws = r.loops.map(l => l.widthUm).filter(v => v > 0).sort((a, b) => a - b);
  $('#m-width').textContent = ws.length ? `${fmt(ws[ws.length >> 1], 1)} µm` : '–';
  $('#time-scan').textContent = `${r.w * r.k}×${r.h * r.k} px · analyzed on this device in ${Math.round(r.ms)} ms`;
  $('#table-scan tbody').innerHTML = r.loops.map(l => `<tr><td>${l.id}</td><td class="mono">${l.widthUm > 0 ? `${fmt(l.widthUm)} ± ${fmt(1.96 * l.widthSdUm)} µm` : 'unclear'}</td><td class="mono">${fmt(l.heightUm, 0)} µm</td><td class="mono">${fmt(l.tortuosity, 2)}</td><td class="mono">${Math.round(l.apex[0] * r.k)}, ${Math.round(l.apex[1] * r.k)}</td></tr>`).join('')
    || '<tr><td colspan="5">No capillary loops found.</td></tr>';
}

$$('[data-view]').forEach(b => b.addEventListener('click', () => {
  state.view = b.dataset.view;
  $$('[data-view]').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
  if (state.results.scan) drawScan();
}));

function renderSlot(slot) {
  const r = state.results[slot], fr = state.frames[slot], cv = $('#canvas-' + slot);
  cv.width = fr.canvas.width; cv.height = fr.canvas.height;
  const g = cv.getContext('2d');
  g.drawImage(fr.canvas, 0, 0);
  g.drawImage(overlayCanvas(r, 'ai'), 0, 0, r.w * r.k, r.h * r.k);
  labelLoops(g, r, r.k);
  const q = r.quality;
  $('#q-' + slot).innerHTML = `<b class="${q.verdict.toLowerCase()}">${q.verdict}</b> · ${r.loops.length} loops · ${fmt(r.density, 1)} / mm${q.reasons.length ? ' · ' + q.reasons[0] : ''}`;
}

/* ---------- change tracker ---------- */
async function maybeCompare() {
  if (!state.results.a || !state.results.b) return;
  try {
    state.compare = await call({ type: 'compare', a: 'a', b: 'b' });
    renderTrack();
  } catch (e) { alert(e.message); }
}

function drawTrack() {
  const A = state.results.a, B = state.results.b, c = state.compare, cv = $('#canvas-track');
  const frA = state.frames.a, frB = state.frames.b, k = B.k;
  cv.width = frB.canvas.width; cv.height = frB.canvas.height;
  const g = cv.getContext('2d');
  const flagsB = new Set(c.matches.filter(m => m.flag).map(m => m.b)), flagsA = new Set(c.matches.filter(m => m.flag).map(m => m.a));
  const labels = new Map(c.matches.map((m, i) => [m.b, i + 1])), labelsA = new Map(c.matches.map((m, i) => [m.a, i + 1]));
  const tint = (r, rgb) => {
    const t = document.createElement('canvas'); t.width = r.w; t.height = r.h;
    const tg = t.getContext('2d'), im = tg.createImageData(r.w, r.h);
    for (let i = 0; i < r.w * r.h; i++) if (r.pV[i] > r.vt && r.pG[i] <= r.gt) { im.data.set([...rgb, 200], i * 4); }
    tg.putImageData(im, 0, 0); return t;
  };
  if (state.tview === 'a') {
    g.fillStyle = '#140A0B'; g.fillRect(0, 0, cv.width, cv.height);
    g.drawImage(frA.canvas, c.reg.dx * k, c.reg.dy * k);
    labelLoops(g, A, k, { dx: c.reg.dx, dy: c.reg.dy, flags: flagsA, labels: labelsA });
    return;
  }
  g.drawImage(frB.canvas, 0, 0);
  if (state.tview === 'overlay') {
    g.fillStyle = 'rgba(20,10,11,.55)'; g.fillRect(0, 0, cv.width, cv.height);
    g.globalCompositeOperation = 'lighter';
    g.drawImage(tint(A, [77, 208, 225]), c.reg.dx * k, c.reg.dy * k, A.w * k, A.h * k);
    g.drawImage(tint(B, [255, 77, 90]), 0, 0, B.w * k, B.h * k);
    g.globalCompositeOperation = 'source-over';
  }
  labelLoops(g, B, k, { flags: flagsB, labels });
}

function renderTrack() {
  const c = state.compare, A = state.results.a, B = state.results.b;
  $('#result-track').hidden = false;
  const um = A.umPerWorkPx;
  $('#t-shift').textContent = `${fmt(Math.hypot(c.reg.dx, c.reg.dy) * um, 0)} µm`;
  $('#t-snr').textContent = `x ${fmt(c.reg.dx * um, 0)}, y ${fmt(c.reg.dy * um, 0)} µm · peak strength ${fmt(c.reg.snr, 0)}`;
  $('#t-matched').textContent = `${c.matches.length}`;
  $('#t-flagged').textContent = `${c.flagged}`;
  $('#t-onesided').textContent = `${c.lost.length} lost · ${c.gained.length} new`;
  const aById = new Map(A.loops.map(l => [l.id, l])), bById = new Map(B.loops.map(l => [l.id, l]));
  $('#table-track tbody').innerHTML = c.matches.map((m, i) => {
    const a = aById.get(m.a), b = bById.get(m.b);
    const say = m.flag ? `<span class="sn-pill ${m.flag === 'wider' ? 'up' : 'down'}">${m.flag === 'wider' ? 'Wider' : 'Narrower'}: review</span>` : '<span class="sn-pill same">Within noise</span>';
    return `<tr class="${m.flag ? 'flag' : ''}"><td>${i + 1}</td><td class="mono">${fmt(a.widthUm)} ± ${fmt(1.96 * a.widthSdUm)} µm</td><td class="mono">${fmt(b.widthUm)} ± ${fmt(1.96 * b.widthSdUm)} µm</td><td class="mono">${m.rel > 0 ? '+' : ''}${fmt(m.rel * 100, 0)}%</td><td class="mono">${Math.round(m.p * 100)}%</td><td>${say}</td></tr>`;
  }).join('') || '<tr><td colspan="6">No loops could be matched between the two visits.</td></tr>';
  drawTrack();
}

$$('[data-tview]').forEach(b => b.addEventListener('click', () => {
  state.tview = b.dataset.tview;
  $$('[data-tview]').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
  if (state.compare) drawTrack();
}));

/* ---------- tabs ---------- */
const tabs = $$('[role=tab]');
tabs.forEach((t, i) => {
  t.addEventListener('click', () => select(t));
  t.addEventListener('keydown', e => { if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') { const n = tabs[(i + (e.key === 'ArrowRight' ? 1 : tabs.length - 1)) % tabs.length]; select(n); n.focus(); } });
});
function select(t) {
  tabs.forEach(x => { const on = x === t; x.setAttribute('aria-selected', String(on)); x.tabIndex = on ? 0 : -1; $('#' + x.getAttribute('aria-controls')).hidden = !on; });
  stopCamera();
}

/* ---------- reports ---------- */
function download(name, obj) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(obj, null, 2)], { type: 'application/json' }));
  a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
const loopRows = r => r.loops.map(l => ({ id: l.id, width_um: l.widthUm > 0 ? +l.widthUm.toFixed(2) : null, width_ci95_um: l.widthUm > 0 ? +(1.96 * l.widthSdUm).toFixed(2) : null, height_um: +l.heightUm.toFixed(1), tortuosity: +l.tortuosity.toFixed(3), apex_px: [Math.round(l.apex[0] * r.k), Math.round(l.apex[1] * r.k)] }));
$('#dl-scan').addEventListener('click', () => {
  const r = state.results.scan;
  download('captrail-sentinel-scan.json', { tool: 'Captrail Sentinel 1.0', created: new Date().toISOString(), um_per_px: umPerPx(), quality: r.quality, loops_found: r.loops.length, density_per_mm: +r.density.toFixed(2), loops: loopRows(r), note: 'Research prototype. Not a diagnosis.' });
});
$('#dl-track').addEventListener('click', () => {
  const c = state.compare;
  download('captrail-sentinel-comparison.json', { tool: 'Captrail Sentinel 1.0', created: new Date().toISOString(), um_per_px: umPerPx(), alignment_px: { dx: c.reg.dx * state.results.b.k, dy: c.reg.dy * state.results.b.k }, matches: c.matches, lost: c.lost, gained: c.gained, baseline: loopRows(state.results.a), follow_up: loopRows(state.results.b), note: 'Research prototype. Not a diagnosis.' });
});

/* ---------- model card ---------- */
(async () => {
  try {
    const [m, model] = await Promise.all([fetch(new URL('model/metrics.json', BASE)).then(r => r.json()), fetch(new URL('model/sentinel-v1.json', BASE)).then(r => r.blob())]);
    const pct = v => `${Math.round(v * 100)}%`;
    const cards = [
      ['Capillary pixels', `${m.segmentation.capillary_dice.toFixed(2)}`, `Dice score. Precision ${pct(m.segmentation.capillary_precision)}, recall ${pct(m.segmentation.capillary_recall)}.`],
      ['Loops found', pct(m.loops.recall), `Recall on scans that pass the check. Precision ${pct(m.loops.precision)}.`],
      ['Width error', `${(m.loops.width_median_abs_rel_err * 100).toFixed(0)}%`, `Median error of loop width vs exact truth (${m.loops.n_widths} loops).`],
      ['Error bars', pct(m.loops.width_ci95_coverage), 'Share of true widths inside the 95% error bar. Ideal is 95%.'],
      ['Scan check', pct(m.quality_gate.accuracy), `Agreement with the truth on whether a scan is measurable. Catches ${pct(m.quality_gate.retake_when_unusable)} of unusable scans.`],
      ['Change detection', pct(m.change.sensitivity), `Changed loops flagged. ${pct(m.change.specificity)} of unchanged loops correctly left alone.`],
      ['Alignment', `${m.change.registration_median_err_px.toFixed(1)} px`, `Median error re-aligning a re-seated finger (${pct(m.change.registration_within_3px)} within 3 px).`],
      ['Loops found, precision', pct(m.loops.precision), 'Share of loops Sentinel reports that are real loops.'],
    ];
    $('#metrics').innerHTML = cards.map(([t, v, p]) => `<div class="sn-metric"><small>${t}</small><b>${v}</b><p>${p}</p></div>`).join('');
    $$('[data-m=dice]').forEach(e => (e.textContent = m.segmentation.capillary_dice.toFixed(2)));
    $$('[data-m=sens]').forEach(e => (e.textContent = pct(m.change.sensitivity)));
    $$('[data-m=test_frames]').forEach(e => (e.textContent = m.test_frames));
    $$('[data-m=pairs]').forEach(e => (e.textContent = m.change.pairs));
    $$('[data-m=size]').forEach(e => (e.textContent = `${Math.round(model.size / 1024)} KB`));
  } catch { $('#metrics').innerHTML = '<p>Model metrics could not be loaded.</p>'; }
})();
