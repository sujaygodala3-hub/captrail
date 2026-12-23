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
    if (data.type === 'error' && data.id === undefined) return rej(new Error(data.message));   // the model did not load
    const p = pending.get(data.id);
    if (!p) return;
    pending.delete(data.id);
    data.type === 'error' ? p.rej(new Error(data.message)) : p.res(data.result);
  });
  worker.addEventListener('error', e => { const err = new Error(e.message || 'Sentinel stopped.'); rej(err); for (const p of pending.values()) p.rej(err); pending.clear(); });
});
worker.postMessage({ type: 'load', url: new URL('model/sentinel-v1.json', BASE).href });
const call = msg => new Promise((res, rej) => { const id = ++seq; pending.set(id, { res, rej }); worker.postMessage({ ...msg, id }); });

// frames.scan is one frame; frames.a and frames.b are lists, one to five captures per visit. results[key] is one analysis.
const state = { frames: {}, results: {}, compare: null, view: 'ai', tview: 'overlay', demo: null, truth: null, truthMask: null };
const BURST = 5;
const keysOf = slot => (slot === 'scan' ? ['scan'] : (state.frames[slot] || []).map((_, i) => slot + i));
const leadOf = slot => state.lead?.[slot] ?? 0;
const fmt = (v, d = 1) => (Number.isFinite(v) ? v.toFixed(d) : '–');
let myUm = 1.875;                                     // your own calibration, for your own scans
try { const v = parseFloat(localStorage.getItem('captrail.sentinel.umPerPx')); if (v > 0) myUm = v; } catch {}
$('#umPerPx').value = myUm;

/* ---------- inputs ---------- */
function toFrame(source, w, h) {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  const g = c.getContext('2d', { willReadFrequently: true });
  g.drawImage(source, 0, 0, w, h);
  return { canvas: c, data: g.getImageData(0, 0, w, h), shrink: 1 };
}

async function loadImage(src) {
  const img = new Image();
  img.decoding = 'async';
  img.src = src;
  await img.decode();
  const W = img.naturalWidth, H = img.naturalHeight, f = Math.min(1, 1280 / Math.max(W, H));   // keep big phone photos fast
  const fr = toFrame(img, Math.max(1, Math.round(W * f)), Math.max(1, Math.round(H * f)));
  fr.shrink = W / fr.canvas.width;                    // the scale is per pixel of the original image, so widths must be scaled back
  fr.from = f < 1 ? `${W}×${H}` : null;
  return fr;
}

// Demo scans were simulated at their own scale (demo/truth.json); your own scans use your calibration.
const CAL_HELP = $('#calHelp').textContent;
const demoUrl = f => new URL('demo/' + f, BASE).href;
const demoTruth = async () => (state.truth ??= await fetch(demoUrl('truth.json')).then(r => r.json()));
const isDemo = slot => !!(slot === 'scan' ? state.demo : state.pairDemo);
const scaleOf = slot => (isDemo(slot) ? state.truth.um_per_px : myUm);
// the scale box always describes the tab you can see, whatever is still loading on the other one
function showScale() {
  const slot = slotsOnScreen()[0], demo = isDemo(slot), um = scaleOf(slot);
  $('#umPerPx').value = um; $('#umPerPx').readOnly = demo;
  $('#calHelp').textContent = demo ? `Locked for demo scans, simulated at ${um} µm/px. Load your own image to set your scale.` : CAL_HELP;
}

async function setScan(frame, demo = null) {
  state.frames.scan = frame; state.demo = demo;
  showScale();
  if (state.view === 'key' && demo !== 'demo-good') setView('ai');
  await analyze('scan');
}
async function setVisit(slot, frames, demo = false) {
  const other = slot === 'a' ? 'b' : 'a', mixed = !!state.frames[other] && !!state.pairDemo !== demo;
  $('#result-track').hidden = true; state.compare = null;
  if (mixed) {                                        // never compare your own finger with the simulated one
    worker.postMessage({ type: 'forget', keys: keysOf(other) });
    state.frames[other] = null; delete state.results[other];
    const c = $('#canvas-' + other); c.width = c.width;
    $('#q-' + other).textContent = 'No scan yet.';
  }
  state.pairDemo = demo;
  showScale();
  worker.postMessage({ type: 'forget', keys: keysOf(slot) });
  state.frames[slot] = frames.slice(0, BURST);
  await analyze(slot);
  if (mixed && !demo) say(`The simulated ${other === 'a' ? 'baseline' : 'follow-up'} was removed. Add your own to compare.`);
}

$$('input[type=file][data-slot]').forEach(inp => inp.addEventListener('change', async () => {
  const files = [...inp.files].slice(0, BURST), slot = inp.dataset.slot;
  if (!files.length) return;
  const urls = files.map(f => URL.createObjectURL(f)), t = slot === 'scan' ? claimScan() : 0;
  try {
    const frames = await Promise.all(urls.map(loadImage));
    if (t && t !== scanTicket) return;
    if (slot === 'scan') await setScan(frames[0]); else await setVisit(slot, frames);
  } catch (e) { say('That image could not be read. Use a JPEG or PNG from the microscope.'); } finally { urls.forEach(u => URL.revokeObjectURL(u)); inp.value = ''; }
}));

let scanTicket = 0;                                   // only the latest request may change the scan on screen
const claimScan = () => { $('#panel-scan').classList.remove('sn-busy'); return ++scanTicket; };   // and it ends the wait of the one it replaces
async function demoScan(file) {
  const t = claimScan(), panel = $('#panel-scan');
  panel.classList.add('sn-busy');
  try {
    await demoTruth();
    const fr = await loadImage(demoUrl(file));
    if (t === scanTicket) await setScan(fr, file.replace('.png', ''));
  } finally { if (t === scanTicket) panel.classList.remove('sn-busy'); }
}
async function demoPair() {
  await demoTruth();
  const get = v => Promise.all(Array.from({ length: BURST }, (_, i) => loadImage(demoUrl(`demo-${v}${i}.jpg`))));
  const [a, b] = await Promise.all([get('a'), get('b')]);
  state.results = { scan: state.results.scan };
  state.frames.b = null;
  await setVisit('a', a, true); await setVisit('b', b, true);
}
const guard = fn => async () => { try { await fn(); } catch (e) { say('The demo could not load. Check your connection and try again.'); console.error(e); } };
$$('[data-demo]').forEach(b => b.addEventListener('click', guard(() => demoScan(b.dataset.file))));
$('#demoPair').addEventListener('click', guard(async () => {
  const b = $('#demoPair'), panel = $('#panel-track');
  if (b.disabled) return;
  b.disabled = true; panel.classList.add('sn-busy');
  try { await demoPair(); } finally { b.disabled = false; panel.classList.remove('sn-busy'); }
}));

/* one place for problems, next to the tools, instead of a browser alert */
function say(text) { const n = $('#labNote'); n.textContent = text; n.hidden = !text; }

/* camera: the USB microscope shows up as a webcam */
let stream = null, camTicket = 0;
const camFail = () => say('The microscope did not open. Plug it in, allow camera access for this site, and close other apps that use it.');
async function startCamera(slot) {
  stopCamera(); say('');
  const t = ++camTicket, box = $('#camera-' + slot), video = box.querySelector('video');
  let s;
  try {
    s = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 } }, audio: false });
  } catch { if (t === camTicket) camFail(); return; }
  if (t !== camTicket) { s.getTracks().forEach(x => x.stop()); return; }   // closed or reopened while waiting for permission
  stream = s; video.srcObject = s;
  try { await video.play(); } catch { if (t === camTicket) { stopCamera(); camFail(); } return; }
  if (t === camTicket) box.hidden = false;
}
function stopCamera() {
  camTicket++;
  if (stream) stream.getTracks().forEach(t => t.stop());
  stream = null;
  $$('.sn-camera').forEach(b => { b.hidden = true; b.querySelector('video').srcObject = null; });
}
$$('[data-camera]').forEach(b => b.addEventListener('click', () => startCamera(b.dataset.camera)));
$$('[data-stop]').forEach(b => b.addEventListener('click', stopCamera));
$$('[data-snap]').forEach(b => b.addEventListener('click', async () => {
  const slot = b.dataset.snap, video = $('#camera-' + slot + ' video'), n = slot === 'scan' ? 1 : BURST, frames = [], label = b.textContent;
  b.disabled = true;
  try {
    for (let i = 0; i < n; i++) {
      if (i) await new Promise(r => setTimeout(r, 350));               // let the finger and sensor noise vary a little
      if (!stream || !video.videoWidth) return;                        // stopped part way through
      if (n > 1) b.textContent = `Hold still ${i + 1} of ${n}`;
      frames.push(toFrame(video, video.videoWidth, video.videoHeight));
    }
  } finally { b.disabled = false; b.textContent = label; }
  stopCamera();
  if (slot === 'scan') { claimScan(); await setScan(frames[0]); } else await setVisit(slot, frames);
}));

/* ---------- analysis ---------- */
const running = {};
async function analyze(slot) {
  const mine = state.frames[slot], list = [].concat(mine || []);
  if (!list.length) return;
  const busy = slot === 'scan' ? $('#panel-scan') : $('#slot-' + slot), t = (running[slot] = (running[slot] || 0) + 1), um = scaleOf(slot);
  busy.classList.add('sn-busy'); say('');
  const slow = setTimeout(() => { $('#working').textContent = 'Analyzing on this device. Large images take a few seconds.'; }, 600);
  try {
    await ready;
    const rs = await Promise.all(list.map((fr, i) => call({ type: 'analyze', key: keysOf(slot)[i], data: fr.data.data, width: fr.data.width, height: fr.data.height, umPerPx: um * fr.shrink })));
    if (state.frames[slot] !== mine || running[slot] !== t) return;    // a newer scan or scale replaced this one
    rs.forEach(r => { r.um = um; });
    if (slot === 'scan') { state.results.scan = rs[0]; renderScan(); } else {
      state.results[slot] = rs;
      (state.lead ??= {})[slot] = sharpest(rs);
      renderSlot(slot); await maybeCompare();
    }
  } catch (e) { say('Sentinel could not analyze this image: ' + e.message); } finally {
    clearTimeout(slow);
    if (running[slot] === t) { busy.classList.remove('sn-busy'); $('#working').textContent = ''; }
  }
}
// same choice as pickBurst() in sentinel-core.js: the sharpest capture that passes the check
function sharpest(rs) {
  const idx = rs.map((_, i) => i), ok = idx.filter(i => rs[i].quality.verdict !== 'RETAKE');
  return (ok.length ? ok : idx).reduce((p, i) => (rs[i].quality.blurPx < rs[p].quality.blurPx ? i : p));
}

const slotsOnScreen = () => ($('#panel-scan').hidden ? ['a', 'b'] : ['scan']);
let calTimer;
$('#umPerPx').addEventListener('input', () => {
  const v = parseFloat($('#umPerPx').value);
  myUm = v > 0 ? v : 1.875;
  try { localStorage.setItem('captrail.sentinel.umPerPx', String(myUm)); } catch {}
  clearTimeout(calTimer);
  calTimer = setTimeout(() => slotsOnScreen().forEach(analyze), 350);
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
  if (state.view === 'key' && state.demo === 'demo-good' && state.truthMask) g.drawImage(state.truthMask, 0, 0, cv.width, cv.height);
  if (state.view !== 'heat') labelLoops(g, r, r.k);
}

// the capillaries that were drawn, as a green outline over Sentinel's red map
async function loadTruthMask() {
  if (state.truthMask) return;
  const f = await loadImage(demoUrl('demo-truth.png')), { width: w, height: h, data: d } = f.data, on = i => d[i * 4] > 127, out = f.canvas.getContext('2d'), im = out.createImageData(w, h);
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    const i = y * w + x;
    if (on(i) && !(on(i - 1) && on(i + 1) && on(i - w) && on(i + w))) im.data.set([94, 255, 160, 255], i * 4);
  }
  out.putImageData(im, 0, 0);
  state.truthMask = f.canvas;
}
function trueWidth(l, r) {
  let best = null, bd = 25;
  for (const t of state.truth['demo-good'].loops) { const d = Math.hypot(l.apex[0] * r.k - t.apex_px[0], l.apex[1] * r.k - t.apex_px[1]); if (d < bd) { bd = d; best = t; } }
  return best;
}
const yes = '<span class="sn-ok">inside the bar</span>', no = '<span class="sn-miss">outside the bar</span>';
function truthCell(l, r) {
  const t = trueWidth(l, r);
  if (!t) return 'not matched to a loop';
  if (t.width_um == null) return 'not defined for this shape';
  return `${fmt(t.width_um)} µm ${l.widthUm > 0 ? (Math.abs(l.widthUm - t.width_um) <= 1.96 * l.widthSdUm ? yes : no) : ''}`;
}

function renderScan() {
  const r = state.results.scan, q = r.quality;
  const key = state.demo === 'demo-good', refused = q.verdict === 'RETAKE', fr = state.frames.scan;
  $('#result-scan').hidden = false;
  $('#keyBtn').hidden = $('#thTrue').hidden = !key;
  drawScan();
  const v = $('#verdict-scan');
  v.className = 'sn-verdict ' + q.verdict.toLowerCase();
  v.innerHTML = { GOOD: 'Good scan', USABLE: 'Usable', RETAKE: 'Retake' }[q.verdict] + ` <small>${q.verdict === 'RETAKE' ? 'Widths withheld until the scan passes' : 'Ready to measure'}</small>`;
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
  $('#m-density').textContent = refused ? 'Withheld' : `${fmt(r.density, 1)} / mm`;
  const ws = r.loops.map(l => l.widthUm).filter(v => v > 0).sort((a, b) => a - b);
  $('#m-width').textContent = refused ? 'Withheld' : ws.length ? `${fmt(ws[ws.length >> 1], 1)} µm` : '–';
  const bar = l => (l.widthUm > 0 ? `${fmt(l.widthUm)} ± ${fmt(1.96 * l.widthSdUm)} µm` : 'unclear');
  $('#widths-scan').hidden = $('#loopmap').hidden = refused;
  $('#widths-scan').innerHTML = `<li><span>Loop</span><span>Width ± 95% bar</span>${key ? '<span class="tw">True</span>' : ''}</li>` + r.loops.map(l => { const t = key && trueWidth(l, r); return `<li><span>${l.id}</span><b>${bar(l)}</b>${key ? `<b class="tw">${t?.width_um != null ? fmt(t.width_um) + ' µm' : t ? 'tangle' : 'no match'}</b>` : ''}</li>`; }).join('');
  $('#scanLive').textContent = refused ? `Retake. ${q.reasons.join(' ')} Widths withheld.` : `${q.verdict === 'GOOD' ? 'Good scan' : 'Usable'}. ${r.loops.length} loops found.`;
  $('#time-scan').textContent = `${r.w * r.k}×${r.h * r.k} px${fr.from ? ` (reduced from ${fr.from})` : ''} · analyzed on this device in ${Math.round(r.ms)} ms`;
  $('#table-scan tbody').innerHTML = r.loops.map(l => `<tr><td>${l.id}</td><td class="mono">${bar(l)}</td>${key ? `<td class="mono">${truthCell(l, r)}</td>` : ''}<td class="mono">${fmt(l.heightUm, 0)} µm</td><td class="mono">${fmt(l.tortuosity, 2)}</td><td class="mono">${Math.round(l.apex[0] * r.k * fr.shrink)}, ${Math.round(l.apex[1] * r.k * fr.shrink)}</td></tr>`).join('')
    || '<tr><td colspan="5">No capillary loops found.</td></tr>';
}

async function setView(v) {
  if (v === 'key') { await loadTruthMask(); if (state.demo !== 'demo-good') return; }   // the scan may have changed while loading
  state.view = v;
  $('#panel-scan .sn-legend').dataset.v = v;
  $('#result-scan').classList.toggle('show-true', v === 'key');
  $('#keyLegend').hidden = v !== 'key';
  $$('[data-view]').forEach(x => x.setAttribute('aria-pressed', String(x.dataset.view === v)));
  if (state.results.scan) drawScan();
}
$$('[data-view]').forEach(b => b.addEventListener('click', () => setView(b.dataset.view)));

function renderSlot(slot) {
  const rs = state.results[slot], lead = leadOf(slot), r = rs[lead], fr = state.frames[slot][lead], cv = $('#canvas-' + slot);
  cv.width = fr.canvas.width; cv.height = fr.canvas.height;
  const g = cv.getContext('2d');
  g.drawImage(fr.canvas, 0, 0);
  g.drawImage(overlayCanvas(r, 'ai'), 0, 0, r.w * r.k, r.h * r.k);
  labelLoops(g, r, r.k);
  const q = r.quality;
  const used = rs.filter(x => x.quality.verdict !== 'RETAKE').length;
  $('#q-' + slot).innerHTML = (rs.length > 1 ? `${used} of ${rs.length} captures pass the check. Showing the sharpest.<br>` : '') + `<b class="${q.verdict.toLowerCase()}">${q.verdict}</b> · ${q.verdict === 'RETAKE' ? 'measurements withheld' : `${r.loops.length} loops · ${fmt(r.density, 1)} / mm`}${q.reasons.length ? ' · ' + q.reasons[0] : ''}`;
}

/* ---------- change tracker ---------- */
async function maybeCompare() {
  $('#result-track').hidden = true; state.compare = null;
  if (!state.results.a || !state.results.b) return;
  const bad = ['a', 'b'].filter(s => state.results[s].every(r => r.quality.verdict === 'RETAKE'));
  if (bad.length) { say(`The ${bad[0] === 'a' ? 'baseline' : 'follow-up'} visit did not pass the scan check, so Sentinel will not compare it. Retake it first.`); return; }
  if (new Set(['a', 'b'].flatMap(s => state.frames[s].map(f => f.shrink))).size > 1) { say('All captures must have the same size. Use the same microscope settings for both visits.'); return; }
  try {
    state.compare = await call({ type: 'compare', a: keysOf('a'), b: keysOf('b') });
    renderTrack();
  } catch (e) { say(e.message); }
}

function drawTrack() {
  const la = leadOf('a'), lb = leadOf('b'), A = state.results.a[la], B = state.results.b[lb], c = state.compare, cv = $('#canvas-track');
  const frA = state.frames.a[la], frB = state.frames.b[lb], k = B.k;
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
  const c = state.compare, A = state.results.a[leadOf('a')], B = state.results.b[leadOf('b')];
  $('#result-track').hidden = false;
  const um = A.umPerWorkPx;
  $('#t-shift').textContent = `${fmt(Math.hypot(c.reg.dx, c.reg.dy) * um, 0)} µm`;
  $('#t-snr').textContent = `x ${fmt(c.reg.dx * um, 0)}, y ${fmt(c.reg.dy * um, 0)} µm · peak strength ${fmt(c.reg.snr, 0)}`;
  $('#t-matched').textContent = `${c.matches.length}`;
  $('#t-mode').textContent = `sharpest of ${state.frames.a.length} and ${state.frames.b.length} captures`;
  $('#t-flagged').textContent = `${c.flagged}`;
  $('#t-onesided').textContent = `${c.lost.length} lost · ${c.gained.length} new`;
  const aById = new Map(A.loops.map(l => [l.id, l])), bById = new Map(B.loops.map(l => [l.id, l]));
  $('#table-track tbody').innerHTML = c.matches.map((m, i) => {
    const a = aById.get(m.a), b = bById.get(m.b);
    const say = m.flag ? `<span class="sn-pill ${m.flag === 'wider' ? 'up' : 'down'}">${m.flag === 'wider' ? 'Wider' : 'Narrower'}: review</span>` : '<span class="sn-pill same">Within noise</span>';
    return `<tr class="${m.flag ? 'flag' : ''}"><td>${i + 1}</td><td class="mono">${fmt(a.widthUm)} ± ${fmt(1.96 * a.widthSdUm)} µm</td><td class="mono">${fmt(b.widthUm)} ± ${fmt(1.96 * b.widthSdUm)} µm</td><td class="mono">${m.rel > 0 ? '+' : ''}${fmt(m.rel * 100, 0)}%</td><td class="mono">${Math.round(m.p * 100)}%</td><td>${say}</td></tr>`;
  }).join('') || '<tr><td colspan="6">No loops could be matched between the two visits.</td></tr>';
  drawTrack();
  const box = $('#trackKey');
  box.hidden = !state.pairDemo;
  if (state.pairDemo) {
    const apex = state.truth['demo-pair'].widened_loop_apex_px_in_baseline, hit = m => { const a = aById.get(m.a); return apex.some(([x, y]) => Math.hypot(a.apex[0] * A.k - x, a.apex[1] * A.k - y) < 30); };
    const nums = f => c.matches.map((m, i) => (f(m) ? i + 1 : 0)).filter(Boolean).join(' and ') || 'none';
    const missed = c.matches.filter(m => hit(m) && !m.flag).length, extra = c.matches.filter(m => !hit(m) && m.flag).length;
    box.innerHTML = `<b>Answer key:</b> we widened loops ${nums(hit)} by 50% and left the rest alone. Sentinel flagged ${nums(m => m.flag)}. ${missed || extra ? `Missed ${missed}, false alarms ${extra}.` : 'Every loop is right this time.'} Across all test visits it catches ${state.sens || 'about half'} of changed loops.`;
  }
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
  const slots = slotsOnScreen();
  showScale();
  for (const x of slots) if ([].concat(state.results[x] || []).some(r => r.um !== scaleOf(x))) analyze(x);   // the scale changed on the other tab
}

/* ---------- reports ---------- */
function download(name, obj) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(obj, null, 2)], { type: 'application/json' }));
  a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
const loopRows = (r, shrink = 1) => r.loops.map(l => (r.quality.verdict === 'RETAKE' ? { id: l.id, width_um: null, width_ci95_um: null, height_um: null, tortuosity: null } : { id: l.id, width_um: l.widthUm > 0 ? +l.widthUm.toFixed(2) : null, width_ci95_um: l.widthUm > 0 ? +(1.96 * l.widthSdUm).toFixed(2) : null, height_um: +l.heightUm.toFixed(1), tortuosity: +l.tortuosity.toFixed(3), apex_px: [Math.round(l.apex[0] * r.k * shrink), Math.round(l.apex[1] * r.k * shrink)] }));
$('#dl-scan').addEventListener('click', () => {
  const r = state.results.scan, refused = r.quality.verdict === 'RETAKE';
  download('captrail-sentinel-scan.json', { tool: 'Captrail Sentinel 1.1', created: new Date().toISOString(), simulated: !!state.demo, um_per_px: r.um, quality: r.quality, loops_found: r.loops.length, density_per_mm: refused ? null : +r.density.toFixed(2), loops: loopRows(r, state.frames.scan.shrink), note: (refused ? 'Refused: measurements withheld. ' : '') + 'Research prototype. Not a diagnosis.' });
});
$('#dl-track').addEventListener('click', () => {
  if (!state.compare) return;
  const c = state.compare, A = state.results.a[leadOf('a')], B = state.results.b[leadOf('b')];
  download('captrail-sentinel-comparison.json', { tool: 'Captrail Sentinel 1.1', created: new Date().toISOString(), simulated: !!state.pairDemo, um_per_px: B.um, captures: [state.frames.a.length, state.frames.b.length], alignment_px: { dx: c.reg.dx * B.k * state.frames.b[0].shrink, dy: c.reg.dy * B.k * state.frames.b[0].shrink }, matches: c.matches, lost: c.lost, gained: c.gained, baseline: loopRows(A, state.frames.a[0].shrink), follow_up: loopRows(B, state.frames.b[0].shrink), note: 'Research prototype. Not a diagnosis.' });
});

/* ---------- model card ---------- */
(async () => {
  try {
    const [m, model] = await Promise.all([fetch(new URL('model/metrics.json', BASE)).then(r => r.json()), fetch(new URL('model/sentinel-v1.json', BASE)).then(r => r.blob())]);
    const pct = v => `${Math.round(v * 100)}%`;
    const one = m.change.single, five = m.change.burst5, best = m.change.best, set = (k, v) => $$(`[data-m=${k}]`).forEach(e => (e.textContent = v));
    const cards = [
      ['Loops found', pct(m.loops.recall), `Of ${m.loops.n_true} loops on scans that pass the check. ${pct(m.loops.precision)} of what it reports are real loops.`],
      ['Width error', `${(m.loops.width_median_abs_rel_err * 100).toFixed(0)}%`, `Median, against the exact width (${m.loops.n_widths} loops).`],
      ['Honest error bars', pct(m.loops.width_ci95_coverage), 'Of true widths fall inside the 95% error bar. The target is 95%.'],
      ['Scan Check', pct(m.quality_gate.accuracy), `Right about whether a scan is sharp enough to measure. It sends back ${pct(m.quality_gate.retake_when_unusable)} of the ones that are not. Heavy glare is not part of this score.`],
      ['Changed loops caught', pct(best.sensitivity), `Loops that changed width by 23% or more (95% interval ${pct(best.sensitivity_ci95[0])} to ${pct(best.sensitivity_ci95[1])}, ${best.changed_loops} loops). It still misses many.`],
      ['Unchanged loops left alone', pct(best.specificity), `About 1 in ${Math.round(1 / (1 - best.specificity))} gets a false flag (95% interval ${pct(best.specificity_ci95[0])} to ${pct(best.specificity_ci95[1])}, ${best.unchanged_loops} loops).`],
      ['Re-seated finger', `${best.registration_median_err_px.toFixed(1)} px`, `Median alignment error between visits, in working pixels. ${pct(best.registration_within_3px)} land within 3.`],
      ['Capillary pixels', m.segmentation.capillary_dice.toFixed(2), `Dice score. Precision ${pct(m.segmentation.capillary_precision)}, recall ${pct(m.segmentation.capillary_recall)}.`],
    ];
    $('#metrics').innerHTML = cards.map(([t, v, p]) => `<div class="sn-metric"><h3>${t}</h3><b>${v}</b><p>${p}</p></div>`).join('');
    set('test_frames', m.test_frames); set('test_visits', best.visits_total); set('size', `${Math.round(model.size / 1024)} KB`);
    state.sens = pct(best.sensitivity);
    $('#trackWarn').textContent = `Early experiment, not part of our main claim. On simulated visits it catches only ${state.sens} of the loops that really changed.`;
    $('#burst').hidden = false;
    $('#burstText').innerHTML = `<p>We expected that combining five captures per visit would cancel noise and catch more changes. We built it and tested it on the same unseen visits. One capture caught <b>${pct(one.sensitivity)}</b> of changed loops. Five combined caught <b>${pct(five.sensitivity)}</b>, and the two curves sit on top of each other. The noise that matters comes from the visit itself: new oil, new light, new finger position. More photos cannot remove that.</p><p>So Sentinel does the simple thing and uses the sharpest of the captures. That is just as accurate, and ${best.visits_passing_check} of ${best.visits_total} pairs of visits were usable instead of ${one.visits_passing_check}.</p>`;
    $('#roc').innerHTML = roc([['One capture', one, '#8f8582'], ['Five combined', five, '#B5171F']]);
  } catch { $('#metrics').innerHTML = '<p>Model metrics could not be loaded.</p>'; }
})();

function roc(series) {
  const W = 460, H = 360, L = 52, B = 46, T = 14, R = 24, x = v => L + v * (W - L - R), y = v => H - B - v * (H - B - T), pc = v => `${v * 100}%`;
  const grid = [0, 0.25, 0.5, 0.75, 1].map(v => `<path d="M${L} ${y(v)}H${W - R}" class="g"/><text x="${L - 8}" y="${y(v) + 4}" text-anchor="end">${pc(v)}</text><text x="${x(v)}" y="${H - B + 18}" text-anchor="middle">${pc(v)}</text>`).join('');
  const lines = series.map(([n, m, c], i) => {
    const pts = [...m.curve].sort((p, q) => p[0] - q[0] || p[1] - q[1]);
    return `<path d="M${x(0)} ${y(0)}L${pts.map(p => `${x(p[0])} ${y(p[1])}`).join('L')}" fill="none" stroke="${c}" stroke-width="2.5" stroke-linejoin="round"/>`
      + `<circle cx="${x(1 - m.specificity)}" cy="${y(m.sensitivity)}" r="6" fill="${c}" stroke="#fff" stroke-width="2"/>`
      + `<rect x="${x(0.52)}" y="${y(0.2) + i * 22 - 9}" width="18" height="4" rx="2" fill="${c}"/><text class="k" x="${x(0.52) + 26}" y="${y(0.2) + i * 22 - 3}">${n}</text>`;
  }).join('');
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Changed loops caught against false alarms, for one and five captures per visit">${grid}${lines}<text x="${(L + W - R) / 2}" y="${H - 6}" text-anchor="middle">Unchanged loops flagged by mistake</text><text transform="translate(12 ${(H - B + T) / 2}) rotate(-90)" text-anchor="middle">Changed loops caught</text></svg>`;
}

/* ---------- one finger, three tries: October's check against Sentinel, live ---------- */
const TRIES = [['demo-soft', 'Try 1'], ['demo-glare', 'Try 2'], ['demo-good', 'Try 3']];
const WRONG = 0.25;                                                        // same rule as si/train/gate_trial.py
// how many of the widths reported on a demo scan are right, checked against the drawn finger
function grade(r) {
  const used = new Set(); let right = 0, wrong = 0;
  for (const l of r.loops) {
    if (!(l.widthUm > 0)) continue;
    const t = trueWidth(l, r);
    if (t && !used.has(t)) { used.add(t); if (t.width_um == null) continue; Math.abs(l.widthUm - t.width_um) <= WRONG * t.width_um ? right++ : wrong++; } else wrong++;
  }
  return { right, wrong, n: right + wrong };
}
const tryJobs = TRIES.map(async ([file, name]) => {
    const fr = await loadImage(demoUrl(file + '.png'));
    await demoTruth(); await ready;
    const r = await call({ type: 'analyze', key: 'try-' + file, october: true, data: fr.data.data, width: fr.data.width, height: fr.data.height, umPerPx: state.truth.um_per_px });
    worker.postMessage({ type: 'forget', keys: ['try-' + file] });
    r.um = state.truth.um_per_px;
    return { file, name, fr, r, ...grade(r) };
});
const tries = Promise.all(tryJobs);
tries.then(ts => {
  const grid = $('#tryGrid');
  for (const t of ts) {
    const el = document.createElement('article');
    el.className = 'sn-try'; el.dataset.file = t.file;
    el.innerHTML = `<h3>${t.name}</h3><div class="sn-try-img"></div><button class="btn btn-ghost sn-small" type="button" aria-label="Measure this one: ${t.name}">Measure this one</button>
      <dl hidden><div class="oct"><dt>Old check (October)</dt><dd></dd></div><div class="sen"><dt>Sentinel</dt><dd></dd></div><div class="res"><dt>Widths you would get with no check</dt><dd></dd></div></dl>`;
    const cv = t.fr.canvas; cv.setAttribute('role', 'img'); cv.setAttribute('aria-label', `${t.name}: a simulated scan of the same finger`);
    el.querySelector('.sn-try-img').append(cv);
    el.querySelector('button').addEventListener('click', () => reveal(2, t.file));
    grid.append(el);
  }
}).catch(e => { $('#tryGrid').innerHTML = '<p>The three tries could not load.</p>'; console.error(e); });

// level 0 hides the answers, 1 shows only October's choice, 2 shows everything
async function reveal(level, picked = null) {
  const ts = await tries, old = ts.reduce((p, t) => (t.r.october > p.r.october ? t : p)), ok = ts.filter(t => t.r.quality.verdict !== 'RETAKE');
  const mine = ok.length ? ok.reduce((p, t) => (t.r.quality.blurPx < p.r.quality.blurPx ? t : p)) : null;
  for (const t of ts) {
    const el = $(`.sn-try[data-file=${t.file}]`), dd = c => el.querySelector(`.${c} dd`), q = t.r.quality;
    el.classList.toggle('kept', level === 1 ? t === old : level === 2 && t === mine);
    el.classList.toggle('right', level === 2 && t === mine);
    el.classList.toggle('picked', t.file === picked);
    el.querySelector('dl').hidden = !level;
    el.querySelector('.sen').hidden = el.querySelector('.res').hidden = level < 2;
    dd('oct').innerHTML = `Sharpness ${t.r.october}${t === old ? ' <b class="sn-miss">Keeps this one</b>' : ''}`;
    dd('sen').innerHTML = q.verdict === 'RETAKE' ? `<b class="sn-miss">Refuses it.</b> ${q.reasons[0] || ''}` : `<b class="sn-ok">Measures it.</b> ${t.r.loops.filter(l => l.widthUm > 0).length} widths, each with an error bar`;
    dd('res').innerHTML = `<b class="${t.wrong > t.right ? 'sn-miss' : 'sn-ok'}">${t.wrong} of ${t.n}</b> we can check are wrong`;
  }
  const out = $('#tryOut'), name = t => t.name;
  $('#tryGrid').dataset.level = level;
  out.hidden = !level;
  // on a phone the cards are stacked, so the answer goes right under the one you picked
  (picked && innerWidth <= 900 ? $(`.sn-try[data-file=${picked}]`) : $('#tryGrid')).after(out);
  if (level === 1) out.textContent = `The old check keeps the scan with the highest sharpness score: ${name(old)}, at ${old.r.october}. Bright glare has crisp edges, so it scores as sharp.`;
  if (level === 2) {
    const p = ts.find(t => t.file === picked);
    out.textContent = (p ? (p === mine ? `Good eye: ${name(p)} is the one to measure. ` : `${name(p)} would have given you ${p.wrong} wrong widths out of ${p.n}. `) : '')
      + `The old check keeps ${name(old)}, where ${old.wrong} of ${old.n} widths are wrong. Sentinel refuses ${ts.filter(t => !ok.includes(t)).map(name).join(' and ') || 'none'} and measures ${mine ? name(mine) : 'nothing'}${mine ? `, where ${mine.wrong} of ${mine.n} are wrong` : ''}.`;
    if (picked) out.scrollIntoView({ block: 'nearest' });
  }
}

/* ---------- hero: two real runs, right after the page loads: a scan it refuses, then one it measures ---------- */
(async () => {
  const cap = $('#heroCap'), stamp = $('#heroStamp');
  try {
    const cv = $('#heroCanvas'), g = cv.getContext('2d'), sweep = $('#heroSweep'), still = matchMedia('(prefers-reduced-motion: reduce)').matches;
    const bad = await tryJobs[0].catch(() => null);
    if (bad?.r.quality.verdict === 'RETAKE') {
      g.drawImage(bad.fr.canvas, 0, 0);
      stamp.innerHTML = `<b>Refused.</b> ${bad.r.quality.reasons[0]}`; stamp.hidden = false;
      cap.textContent = `Simulated scan, checked on this device. Measured anyway, ${bad.wrong} of the ${bad.n} widths we can check would be wrong.`;
      await new Promise(res => setTimeout(res, 3500));
    }
    const { fr, r } = await tryJobs[2];
    stamp.hidden = true;
    g.drawImage(fr.canvas, 0, 0);
    const done = document.createElement('canvas'); done.width = cv.width; done.height = cv.height;
    const d = done.getContext('2d');
    d.drawImage(fr.canvas, 0, 0); d.fillStyle = 'rgba(20,10,11,.28)'; d.fillRect(0, 0, cv.width, cv.height);
    d.drawImage(overlayCanvas(r, 'ai'), 0, 0, cv.width, cv.height);
    d.textAlign = 'center'; d.font = '600 17px Inter, system-ui, sans-serif'; d.lineWidth = 5; d.strokeStyle = 'rgba(20,10,11,.85)'; d.fillStyle = '#fff';
    for (const l of r.loops) if (l.widthUm > 0) {
      const x = Math.min(Math.max(l.apex[0] * r.k, 54), cv.width - 54), y = l.apex[1] * r.k - 14, text = `${fmt(l.widthUm)} ± ${fmt(1.96 * l.widthSdUm)} µm`;
      const up = l.id % 2 ? 0 : 24;                                      // neighbours alternate height so labels do not touch
      d.strokeText(text, x, y - up); d.fillText(text, x, y - up);
    }
    cap.textContent = `The same finger, back in focus. Sentinel measures it: ${r.loops.length} loops, each with a width and a 95% error bar. Simulated scan.`;
    if (still) { g.drawImage(done, 0, 0); return; }
    const t0 = performance.now(), dur = 1500;
    sweep.style.opacity = 1;
    (function step(now) {
      const k = Math.min(Math.max((now - t0) / dur, 0), 1), px = Math.round(cv.width * k);
      if (px) g.drawImage(done, 0, 0, px, cv.height, 0, 0, px, cv.height);
      sweep.style.left = k * 100 + '%';
      if (k < 1) requestAnimationFrame(step); else sweep.style.opacity = 0;
    })(t0);
  } catch (e) { cap.textContent = 'Sentinel could not start. Check your connection, or try a current version of Chrome, Edge, Safari or Firefox.'; console.error(e); }
})();

/* ---------- the same question on 150 fingers ---------- */
(async () => {
  try {
    const d = await fetch(new URL('model/gate-trial.json', BASE)).then(r => { if (!r.ok) throw new Error(r.status); return r.json(); });
    const pc = v => `${Math.round(v * 100)}%`, P = d.policies, set = (k, v) => $$(`[data-t="${k}"]`).forEach(e => (e.textContent = v));
    set('october.wrong', pc(P.october.wrong_share)); set('fingers', d.fingers); set('glare', pc(d.max_glare_frac));
    const rows = [['first', 'Measure the first try', 'No check at all'], ['october', 'Keep the sharpest', 'Old check (October)'], ['tuned', 'Sharpest, with a cut-off', 'Old check, tuned on other fingers'], ['sentinel', 'Sentinel', 'Picks the clearest try, refuses if none pass']];
    $('#trialRows').innerHTML = `<table><caption class="sn-vh">Wrong widths by way of choosing a scan</caption><thead><tr><th scope="col">Which scan gets measured</th><th scope="col">Widths that are wrong</th><th scope="col">Correct widths per finger</th><th scope="col">Fingers refused</th></tr></thead><tbody>${rows.map(([k, n, sub]) => {
      const r = P[k], [lo, hi] = r.wrong_share_ci95;
      return `<tr class="${k}"><th scope="row">${n}<small>${sub}</small></th><td><div class="tb"><i style="width:${r.wrong_share * 100}%"></i><u style="left:${lo * 100}%;width:${(hi - lo) * 100}%"></u></div><b>${pc(r.wrong_share)}</b><small>${pc(lo)} to ${pc(hi)}</small></td><td data-l="Correct per finger">${r.correct_per_finger.toFixed(1)}</td><td data-l="Refused">${pc(r.refused)}</td></tr>`;
    }).join('')}</tbody></table>`;
    const s = P.sentinel, o = P.october, L = d.same_light.policies, T = d.per_try, C = d.constant_answer;
    set('max', d.max_sharpness); set('const', C.width_um); set('constIn', pc(C.constant_within_25pct)); set('sentIn', pc(C.sentinel_within_25pct));
    $('#trialNote1').innerHTML = `<b>It is not just saying no.</b> Refusing everything would also avoid wrong numbers. Sentinel gave up on ${pc(s.refused)} of fingers and still returned more correct widths than the old check: ${s.correct_per_finger.toFixed(1)} per finger instead of ${o.correct_per_finger.toFixed(1)}. ${pc(s.wrong_share)} of its widths were still wrong.`;
    $('#trialNote2').innerHTML = `<b>Where the gain comes from.</b> Mostly from judging blur better than the old score did. Always taking Sentinel’s clearest try, never refusing, gives ${pc(P.rank_only.wrong_share)} wrong and ${P.rank_only.correct_per_finger.toFixed(1)} correct per finger. Taking the first try it accepts gives ${pc(P.refuse_only.wrong_share)} wrong. Refusing matters most when there is only one scan: ${pc(T.refused.wrong_share)} of widths on tries it refuses are wrong, against ${pc(T.passed.wrong_share)} on tries it passes.`;
    $('#trialNote3').innerHTML = `<b>We also tried steadier conditions.</b> With one light, one drop of oil and no glare, but focus still ranging from sharp to very blurred, the gap shrinks: ${pc(L.october.wrong_share)} wrong with the old check, ${pc(L.sentinel.wrong_share)} with Sentinel, on ${d.same_light.fingers} more fingers. We added this check after seeing the main result.`;
  } catch (e) { $('#trialRows').innerHTML = '<p>The test results could not be loaded.</p>'; console.error(e); }
})();

/* ---------- guided demo ---------- */
const tryOf = async f => (await tries).find(t => t.file === f);
const TOUR = [
  ['One finger, three tries. Imagine you only had the first one. Would you know it was too blurry to measure?', () => reveal(0), '#tryGrid'],
  ['The old check keeps the highest sharpness score. Look which one that is.', () => reveal(1), '#tryGrid'],
  [async () => { const t = await tryOf('demo-soft'); return `Sentinel refuses two and says how to fix each. You can still see the loops in Try 1, but ${t.wrong} of the ${t.n} widths we can check are wrong.`; }, () => reveal(2), '#tryGrid'],
  [async () => { const w = (await tryOf('demo-good')).r.loops.filter(l => l.widthUm > 0).map(l => 1.96 * l.widthSdUm).sort((a, b) => a - b); return `Here is Try 3 up close. Each loop gets a width and an error bar. The bar is wide, about ${Math.round(w[w.length >> 1])} micrometers either way, because one loop on its own is a rough measurement.`; },
    async () => {
      select(tabs[0]); await demoTruth();
      const t = await tryOf('demo-good');
      claimScan();
      state.demo = t.file; state.frames.scan = t.fr; state.results.scan = t.r;
      showScale();
      renderScan(); await setView('ai');
    }, '#result-scan'],
  ['Now check its work. Green is what we really drew. Red is what Sentinel marked. The loose red specks are mistakes, and it does not measure them.', () => setView('key'), '#result-scan'],
  [async () => {
    const { r } = await tryOf('demo-good'), L = r.loops.filter(l => l.widthUm > 0).map(l => [l, trueWidth(l, r)]), known = L.filter(([, t]) => t?.width_um != null), tangle = L.filter(([, t]) => t && t.width_um == null).map(([l]) => l.id);
    const inside = known.filter(([l, t]) => Math.abs(l.widthUm - t.width_um) <= 1.96 * l.widthSdUm).length;
    return `Its widths next to the true ones. ${inside === known.length ? `All ${inside}` : `${inside} of ${known.length}`} loops with a known width fall inside the error bar.${tangle.length ? ` Loop ${tangle.join(' and ')} is a tangle with no single width, so we do not grade it.` : ''}`;
  }, () => {}, '#loopmap'],
];
let step = -1;
async function go(i) {
  const from = step, on = i >= 0 && i < TOUR.length, box = $('#tour'), next = $('#tourNext'), text = $('#tourText');
  step = i;
  document.body.classList.toggle('touring', on);
  if (!on) {
    box.hidden = true;
    if (i > 0) { $('#trial').scrollIntoView(); $('#trial h2').focus({ preventScroll: true }); } else $('#startTour').focus({ preventScroll: true });
    return;
  }
  box.hidden = false; next.disabled = true;
  try {
    const [t, act, target] = TOUR[i], words = typeof t === 'string' ? t : await t();
    if (step !== i) return;
    await act();
    if (step !== i) return;
    $('#tourStep').textContent = `${i + 1} of ${TOUR.length}`;
    text.textContent = words;
    next.textContent = i === TOUR.length - 1 ? 'Now the bigger test' : 'Next';
    // steps 3 to 4 jump past the big test, which comes at the end, so do not scroll through it
    scrollTo({ top: $(target).getBoundingClientRect().top + scrollY - 24, behavior: i === 3 && from === 2 ? 'instant' : 'auto' });
    next.disabled = false; next.focus({ preventScroll: true });
  } catch (e) { if (step === i) text.textContent = 'The demo could not load. Check your connection and reload the page.'; console.error(e); }
}
$('#startTour').addEventListener('click', () => { $('#tourStep').textContent = ''; $('#tourText').textContent = 'Starting the demo…'; go(0); });
$('#tourNext').addEventListener('click', () => go(step + 1));
$('#tourStop').addEventListener('click', () => go(-1));
document.addEventListener('keydown', e => { if (e.key === 'Escape' && !$('#tour').hidden) go(-1); });

/* ---------- offline ---------- */
if ('serviceWorker' in navigator && location.protocol !== 'file:') {
  navigator.serviceWorker.register('sw.js').then(() => navigator.serviceWorker.ready).then(() => { $('#offline').textContent = 'It is saved on this device now.'; }).catch(() => {});
}
