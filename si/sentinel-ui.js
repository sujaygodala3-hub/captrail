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

// frames.scan is one frame; frames.a and frames.b are lists, one to five captures per visit. results[key] is one analysis.
const state = { frames: {}, results: {}, compare: null, view: 'ai', tview: 'overlay', demo: null, truth: null, truthMask: null };
const BURST = 5;
const keysOf = slot => (slot === 'scan' ? ['scan'] : (state.frames[slot] || []).map((_, i) => slot + i));
const leadOf = slot => state.lead?.[slot] ?? 0;
const fmt = (v, d = 1) => (Number.isFinite(v) ? v.toFixed(d) : '–');
const umPerPx = () => { const v = parseFloat($('#umPerPx').value); return v > 0 ? v : 1.875; };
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

// Demo scans were simulated at their own scale (demo/truth.json); your own scans use your calibration.
const CAL_HELP = $('#calHelp').textContent;
const demoUrl = f => new URL('demo/' + f, BASE).href;
const demoTruth = async () => (state.truth ??= await fetch(demoUrl('truth.json')).then(r => r.json()));
function useScale(demo) {
  let mine = 1.875;
  try { const s = parseFloat(localStorage.getItem('captrail.sentinel.umPerPx')); if (s > 0) mine = s; } catch {}
  const um = demo ? state.truth.um_per_px : mine;
  $('#umPerPx').value = um;
  $('#calHelp').textContent = demo ? `Demo scans were simulated at ${um} µm/px. Your own scans use your calibration.` : CAL_HELP;
}

async function setScan(frame, demo = null) {
  useScale(!!demo);
  state.frames.scan = frame; state.demo = demo;
  if (state.view === 'key' && demo !== 'demo-good') setView('ai');
  await analyze('scan');
}
async function setVisit(slot, frames, demo = false) {
  useScale(demo);
  state.pairDemo = demo;
  worker.postMessage({ type: 'forget', keys: keysOf(slot) });
  state.frames[slot] = frames.slice(0, BURST);
  await analyze(slot);
}

$$('input[type=file][data-slot]').forEach(inp => inp.addEventListener('change', async () => {
  const files = [...inp.files].slice(0, BURST), slot = inp.dataset.slot;
  if (!files.length) return;
  const urls = files.map(f => URL.createObjectURL(f));
  try {
    const frames = await Promise.all(urls.map(loadImage));
    if (slot === 'scan') await setScan(frames[0]); else await setVisit(slot, frames);
  } catch (e) { say('That image could not be read. Use a JPEG or PNG from the microscope.'); } finally { urls.forEach(u => URL.revokeObjectURL(u)); inp.value = ''; }
}));

async function demoScan(file) {
  await demoTruth();
  await setScan(await loadImage(demoUrl(file)), file.replace('.png', ''));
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
$('#demoPair').addEventListener('click', guard(demoPair));

/* one place for problems, next to the tools, instead of a browser alert */
function say(text) { const n = $('#labNote'); n.textContent = text; n.hidden = !text; }

/* camera: the USB microscope shows up as a webcam */
let stream = null;
async function startCamera(slot) {
  stopCamera();
  const box = $('#camera-' + slot), video = box.querySelector('video');
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 } }, audio: false });
  } catch { say('The microscope did not open. Plug it in, allow camera access for this site, and close other apps that use it.'); return; }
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
  const slot = b.dataset.snap, video = $('#camera-' + slot + ' video'), n = slot === 'scan' ? 1 : BURST, frames = [], label = b.textContent;
  b.disabled = true;
  for (let i = 0; i < n; i++) {
    if (i) await new Promise(r => setTimeout(r, 350));                 // let the finger and sensor noise vary a little
    if (n > 1) b.textContent = `Hold still ${i + 1} of ${n}`;
    frames.push(toFrame(video, video.videoWidth, video.videoHeight));
  }
  b.disabled = false; b.textContent = label;
  stopCamera();
  if (slot === 'scan') await setScan(frames[0]); else await setVisit(slot, frames);
}));

/* ---------- analysis ---------- */
async function analyze(slot) {
  const list = [].concat(state.frames[slot] || []);
  if (!list.length) return;
  const busy = slot === 'scan' ? $('#panel-scan') : $('#slot-' + slot);
  busy.classList.add('sn-busy'); say('');
  try {
    await ready;
    const rs = await Promise.all(list.map((fr, i) => call({ type: 'analyze', key: keysOf(slot)[i], data: fr.data.data, width: fr.data.width, height: fr.data.height, umPerPx: umPerPx() })));
    if (slot === 'scan') { state.results.scan = rs[0]; renderScan(); } else {
      state.results[slot] = rs;
      (state.lead ??= {})[slot] = sharpest(rs);
      renderSlot(slot); await maybeCompare();
    }
  } catch (e) { say('Sentinel could not analyze this image: ' + e.message); } finally { busy.classList.remove('sn-busy'); }
}
// same choice as pickBurst() in sentinel-core.js: the sharpest capture that passes the check
function sharpest(rs) {
  const idx = rs.map((_, i) => i), ok = idx.filter(i => rs[i].quality.verdict !== 'RETAKE');
  return (ok.length ? ok : idx).reduce((p, i) => (rs[i].quality.blurPx < rs[p].quality.blurPx ? i : p));
}

let calTimer;
$('#umPerPx').addEventListener('input', () => {
  clearTimeout(calTimer);
  calTimer = setTimeout(() => {
    try { localStorage.setItem('captrail.sentinel.umPerPx', String(umPerPx())); } catch {}
    ['scan', 'a', 'b'].forEach(analyze);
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
  if (state.view === 'key' && state.truthMask) g.drawImage(state.truthMask, 0, 0, cv.width, cv.height);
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
  if (!t) return 'no loop here';
  if (t.width_um == null) return 'not defined for this shape';
  return `${fmt(t.width_um)} µm ${l.widthUm > 0 ? (Math.abs(l.widthUm - t.width_um) <= 1.96 * l.widthSdUm ? yes : no) : ''}`;
}

function renderScan() {
  const r = state.results.scan, q = r.quality;
  const key = state.demo === 'demo-good';
  $('#result-scan').hidden = false;
  $('#keyBtn').hidden = $('#thTrue').hidden = !key;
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
  $('#table-scan tbody').innerHTML = r.loops.map(l => `<tr><td>${l.id}</td><td class="mono">${l.widthUm > 0 ? `${fmt(l.widthUm)} ± ${fmt(1.96 * l.widthSdUm)} µm` : 'unclear'}</td>${key ? `<td class="mono">${truthCell(l, r)}</td>` : ''}<td class="mono">${fmt(l.heightUm, 0)} µm</td><td class="mono">${fmt(l.tortuosity, 2)}</td><td class="mono">${Math.round(l.apex[0] * r.k)}, ${Math.round(l.apex[1] * r.k)}</td></tr>`).join('')
    || '<tr><td colspan="5">No capillary loops found.</td></tr>';
}

async function setView(v) {
  if (v === 'key') await loadTruthMask();
  state.view = v;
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
  $('#q-' + slot).innerHTML = (rs.length > 1 ? `${used} of ${rs.length} captures pass the check. Showing the sharpest.<br>` : '') + `<b class="${q.verdict.toLowerCase()}">${q.verdict}</b> · ${r.loops.length} loops · ${fmt(r.density, 1)} / mm${q.reasons.length ? ' · ' + q.reasons[0] : ''}`;
}

/* ---------- change tracker ---------- */
async function maybeCompare() {
  if (!state.results.a || !state.results.b) return;
  const bad = ['a', 'b'].filter(s => state.results[s].every(r => r.quality.verdict === 'RETAKE'));
  $('#result-track').hidden = bad.length > 0;
  if (bad.length) { say(`The ${bad[0] === 'a' ? 'baseline' : 'follow-up'} visit did not pass the scan check, so Sentinel will not compare it. Retake it first.`); return; }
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
  download('captrail-sentinel-scan.json', { tool: 'Captrail Sentinel 1.1', created: new Date().toISOString(), um_per_px: umPerPx(), quality: r.quality, loops_found: r.loops.length, density_per_mm: +r.density.toFixed(2), loops: loopRows(r), note: 'Research prototype. Not a diagnosis.' });
});
$('#dl-track').addEventListener('click', () => {
  const c = state.compare, A = state.results.a[leadOf('a')], B = state.results.b[leadOf('b')];
  download('captrail-sentinel-comparison.json', { tool: 'Captrail Sentinel 1.1', created: new Date().toISOString(), um_per_px: umPerPx(), captures: [state.frames.a.length, state.frames.b.length], alignment_px: { dx: c.reg.dx * B.k, dy: c.reg.dy * B.k }, matches: c.matches, lost: c.lost, gained: c.gained, baseline: loopRows(A), follow_up: loopRows(B), note: 'Research prototype. Not a diagnosis.' });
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
      ['Scan Check', pct(m.quality_gate.accuracy), `Right about whether a scan is usable. It sends back ${pct(m.quality_gate.retake_when_unusable)} of unusable scans.`],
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
  const W = 460, H = 360, L = 52, B = 46, T = 14, R = 14, x = v => L + v * (W - L - R), y = v => H - B - v * (H - B - T), pc = v => `${v * 100}%`;
  const grid = [0, 0.25, 0.5, 0.75, 1].map(v => `<path d="M${L} ${y(v)}H${W - R}" class="g"/><text x="${L - 8}" y="${y(v) + 4}" text-anchor="end">${pc(v)}</text><text x="${x(v)}" y="${H - B + 18}" text-anchor="middle">${pc(v)}</text>`).join('');
  const lines = series.map(([n, m, c], i) => {
    const pts = [...m.curve].sort((p, q) => p[0] - q[0] || p[1] - q[1]);
    return `<path d="M${x(0)} ${y(0)}L${pts.map(p => `${x(p[0])} ${y(p[1])}`).join('L')}" fill="none" stroke="${c}" stroke-width="2.5" stroke-linejoin="round"/>`
      + `<circle cx="${x(1 - m.specificity)}" cy="${y(m.sensitivity)}" r="6" fill="${c}" stroke="#fff" stroke-width="2"/>`
      + `<rect x="${x(0.52)}" y="${y(0.2) + i * 22 - 9}" width="18" height="4" rx="2" fill="${c}"/><text class="k" x="${x(0.52) + 26}" y="${y(0.2) + i * 22 - 3}">${n}</text>`;
  }).join('');
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Changed loops caught against false alarms, for one and five captures per visit">${grid}${lines}<text x="${(L + W - R) / 2}" y="${H - 6}" text-anchor="middle">Unchanged loops flagged by mistake</text><text transform="translate(12 ${(H - B + T) / 2}) rotate(-90)" text-anchor="middle">Changed loops caught</text></svg>`;
}

/* ---------- hero: a real run on the demo scan, right after the page loads ---------- */
(async () => {
  const cap = $('#heroCap');
  try {
    const cv = $('#heroCanvas'), g = cv.getContext('2d'), sweep = $('#heroSweep');
    const [fr, t] = await Promise.all([loadImage(demoUrl('demo-good.png')), demoTruth()]);
    g.drawImage(fr.canvas, 0, 0);
    await ready;
    const r = await call({ type: 'analyze', key: 'hero', data: fr.data.data, width: fr.data.width, height: fr.data.height, umPerPx: t.um_per_px });
    worker.postMessage({ type: 'forget', keys: ['hero'] });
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
    cap.textContent = `Simulated scan, analyzed on this device in ${Math.round(r.ms)} ms: ${r.loops.length} loops, each with a width and a 95% error bar.`;
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) { g.drawImage(done, 0, 0); return; }
    const t0 = performance.now(), dur = 1500;
    sweep.style.opacity = 1;
    (function step(now) {
      const k = Math.min(Math.max((now - t0) / dur, 0), 1), px = Math.round(cv.width * k);
      if (px) g.drawImage(done, 0, 0, px, cv.height, 0, 0, px, cv.height);
      sweep.style.left = k * 100 + '%';
      if (k < 1) requestAnimationFrame(step); else sweep.style.opacity = 0;
    })(t0);
  } catch (e) { cap.textContent = 'Sentinel could not start in this browser. Try a current version of Chrome, Edge, Safari or Firefox.'; console.error(e); }
})();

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
const tries = (async () => {
  await demoTruth(); await ready;
  return Promise.all(TRIES.map(async ([file, name]) => {
    const fr = await loadImage(demoUrl(file + '.png'));
    const r = await call({ type: 'analyze', key: 'try-' + file, october: true, data: fr.data.data, width: fr.data.width, height: fr.data.height, umPerPx: state.truth.um_per_px });
    worker.postMessage({ type: 'forget', keys: ['try-' + file] });
    return { file, name, fr, r, ...grade(r) };
  }));
})();
tries.then(ts => {
  const grid = $('#tryGrid');
  for (const t of ts) {
    const el = document.createElement('article');
    el.className = 'sn-try'; el.dataset.file = t.file;
    el.innerHTML = `<h3>${t.name}</h3><div class="sn-try-img"></div><button class="btn btn-ghost sn-small" type="button">Measure this one</button>
      <dl hidden><div class="oct"><dt>October’s check</dt><dd></dd></div><div class="sen"><dt>Sentinel</dt><dd></dd></div><div class="res"><dt>Widths you would get</dt><dd></dd></div></dl>`;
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
    el.classList.toggle('picked', t.file === picked);
    el.querySelector('dl').hidden = !level;
    el.querySelector('.sen').hidden = el.querySelector('.res').hidden = level < 2;
    dd('oct').innerHTML = `Sharpness ${t.r.october}${t === old ? ' <b class="sn-miss">Keeps this one</b>' : ''}`;
    dd('sen').innerHTML = q.verdict === 'RETAKE' ? `<b class="sn-miss">Refuses it.</b> ${q.reasons[0] || ''}` : `<b class="sn-ok">Measures it.</b> ${t.r.loops.filter(l => l.widthUm > 0).length} widths, each with an error bar`;
    dd('res').innerHTML = `<b class="${t.wrong > t.right ? 'sn-miss' : 'sn-ok'}">${t.wrong} of ${t.n}</b> we can check are wrong`;
  }
  const out = $('#tryOut'), name = t => t.name;
  out.hidden = !level;
  if (level === 1) out.textContent = `Before Sentinel, Captrail kept the scan with the highest sharpness score: ${name(old)}, at ${old.r.october}. Bright glare has crisp edges, so it scores as sharp.`;
  if (level === 2) {
    const p = ts.find(t => t.file === picked);
    out.textContent = (p ? (p === mine ? `Good eye: ${name(p)} is the one to measure. ` : `${name(p)} would have given you ${p.wrong} wrong widths out of ${p.n}, with no warning. `) : '')
      + `October’s check keeps ${name(old)}, where ${old.wrong} of ${old.n} widths are wrong. Sentinel refuses ${ts.filter(t => !ok.includes(t)).map(name).join(' and ') || 'none'} and measures ${mine ? name(mine) : 'nothing'}${mine ? `, where ${mine.wrong} of ${mine.n} are wrong` : ''}.`;
  }
}

/* ---------- the same question on 150 fingers ---------- */
(async () => {
  try {
    const d = await fetch(new URL('model/gate-trial.json', BASE)).then(r => { if (!r.ok) throw new Error(r.status); return r.json(); });
    const pc = v => `${Math.round(v * 100)}%`, P = d.policies, set = (k, v) => $$(`[data-t="${k}"]`).forEach(e => (e.textContent = v));
    set('october.wrong', pc(P.october.wrong_share)); set('fingers', d.fingers); set('glare', pc(d.max_glare_frac));
    const rows = [['first', 'Measure the first try', 'No check at all'], ['october', 'Keep the sharpest', 'Captrail in October'], ['tuned', 'Sharpest, with a cut-off', 'October’s score, tuned as well as we could'], ['sentinel', 'Sentinel', 'Refuses a try it cannot measure']];
    $('#trialRows').innerHTML = `<table><caption class="sn-vh">Wrong widths by way of choosing a scan</caption><thead><tr><th scope="col">Which scan gets measured</th><th scope="col">Widths that are wrong</th><th scope="col">Correct widths per finger</th><th scope="col">Fingers refused</th></tr></thead><tbody>${rows.map(([k, n, sub]) => {
      const r = P[k], [lo, hi] = r.wrong_share_ci95;
      return `<tr class="${k}"><th scope="row">${n}<small>${sub}</small></th><td><div class="tb"><i style="width:${r.wrong_share * 100}%"></i><u style="left:${lo * 100}%;width:${(hi - lo) * 100}%"></u></div><b>${pc(r.wrong_share)}</b><small>${pc(lo)} to ${pc(hi)}</small></td><td data-l="Correct per finger">${r.correct_per_finger.toFixed(1)}</td><td data-l="Refused">${pc(r.refused)}</td></tr>`;
    }).join('')}</tbody></table>`;
    const s = P.sentinel, o = P.october, L = d.same_light.policies;
    $('#trialNote1').innerHTML = `<b>It is not just saying no.</b> Refusing everything would also avoid wrong numbers. Sentinel gave up on ${pc(s.refused)} of fingers and still returned more correct widths than the old check: ${s.correct_per_finger.toFixed(1)} per finger instead of ${o.correct_per_finger.toFixed(1)}. ${pc(s.wrong_share)} of its widths were still wrong.`;
    $('#trialNote2').innerHTML = `<b>We gave the old check its best case too.</b> With one steady light and no glare, as when eight frames are taken in a row, the gap shrinks: ${pc(L.october.wrong_share)} wrong with the old check, ${pc(L.sentinel.wrong_share)} with Sentinel, on ${d.same_light.fingers} more fingers. We added this check after seeing the main result.`;
  } catch (e) { $('#trialRows').innerHTML = '<p>The test results could not be loaded.</p>'; console.error(e); }
})();

/* ---------- guided demo ---------- */
const TOUR = [
  ['One finger, three tries. You have to measure one of them. Which would you pick?', () => reveal(0), '#tryGrid'],
  ['Before Sentinel, Captrail kept the highest sharpness score. Look which one that is.', () => reveal(1), '.sn-try.kept'],
  ['Sentinel refuses two. Try 1 looked fine, but its widths are wrong. It says how to fix each, then measures Try 3.', () => reveal(2), '#tryGrid'],
  ['Here is that good scan up close. Every loop gets a width and an error bar.', async () => { select(tabs[0]); await demoScan('demo-good.png'); await setView('ai'); }, '#result-scan'],
  ['Now check its work. Green is what we really drew. The table shows each true width.', () => setView('key'), '#result-scan'],
];
let step = -1;
async function go(i) {
  step = i;
  const box = $('#tour'), next = $('#tourNext');
  if (i < 0 || i >= TOUR.length) { box.hidden = true; if (i > 0) $('#trial').scrollIntoView(); return; }
  box.hidden = false; next.disabled = true;
  $('#tourStep').textContent = `${i + 1} of ${TOUR.length}`;
  $('#tourText').textContent = TOUR[i][0];
  next.textContent = i === TOUR.length - 1 ? 'See it on 150 fingers' : 'Next';
  try { await TOUR[i][1](); const el = $(TOUR[i][2]); if (!el.hidden) scrollTo({ top: el.getBoundingClientRect().top + scrollY - 90 }); }
  catch (e) { say('The demo could not load. Check your connection and try again.'); console.error(e); }
  if (step === i) { next.disabled = false; next.focus({ preventScroll: true }); }
}
$('#startTour').addEventListener('click', () => go(0));
$('#tourNext').addEventListener('click', () => go(step + 1));
$('#tourStop').addEventListener('click', () => go(-1));

/* ---------- offline ---------- */
if ('serviceWorker' in navigator && location.protocol !== 'file:') {
  navigator.serviceWorker.register('sw.js').then(() => navigator.serviceWorker.ready).then(() => { $('#offline').textContent = 'It is saved on this device now.'; }).catch(() => {});
}
