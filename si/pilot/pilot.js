// Real-scan check: how many real scans does Sentinel accept and refuse? Runs from one offline file (build.mjs).
// It reports no widths on purpose: nobody measured the true width of these loops, so a width here proves nothing.
import * as S from '../sentinel-core.js';

const IMAGE = /\.(jpe?g|jpe|jfif|png|webp|avif|bmp|gif|tiff?|heic|heif)$/i;
// Saving in the Captrail app writes NAME_raw.png plus one of these (LOOKS and btnDownload in capture-core.js).
const PROCESSED = /_(enhanced|annotated|warm|sharp|capillary|gray)( ?\(\d+\))?\.\w+$/i;
const base = p => p.split('/').pop();
export const folderOf = p => (p.includes('/') ? p.slice(0, p.lastIndexOf('/')) : '');

// Sort a folder's files before anything is decoded. Processed copies are made by the app, not taken by the microscope.
export function sortFiles(paths) {
  const out = { images: [], processed: 0, zips: 0, other: 0, folders: 0 }, folders = new Set();
  for (const p of [...paths].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0))) {
    const n = base(p);
    if (n.startsWith('.')) continue;                                  // hidden system files
    const zip = /\.zip$/i.test(n);
    if (!zip && !IMAGE.test(n)) { out.other++; continue; }
    folders.add(folderOf(p));                                         // a folder with only a zip still counts as a folder
    if (zip) out.zips++; else if (PROCESSED.test(n)) out.processed++; else out.images.push(p);
  }
  out.folders = folders.size;
  return out;
}

// Exact copies of a scan must not be counted twice. FNV-1a over the pixels, with two seeds.
export function pixelKey(data, W, H) {
  const px = new Uint32Array(data.buffer, data.byteOffset, data.byteLength >> 2);
  let a = 2166136261, b = 3339451269;
  for (let i = 0; i < px.length; i++) { a = Math.imul(a ^ px[i], 16777619); b = Math.imul(b ^ (px[i] >>> 7) ^ i, 709607); a ^= a >>> 13; b ^= b >>> 15; }
  return `${W}x${H}:${a >>> 0}:${b >>> 0}`;
}

// One scan, judged by the same code and limits as the Sentinel page.
export function judge(model, rgba, W, H) {
  const r = S.analyze(model, rgba, W, H, 1), q = r.quality, lim = model.quality;
  return { verdict: q.verdict, blurPx: q.blurPx, glareFrac: q.glareFrac, loops: r.loops.length, focus: q.blurPx > lim.max_blur_px, glare: q.glareFrac > lim.max_glare_frac, noLoops: r.loops.length === 0 };
}

export function tally(rows) {
  const n = f => rows.filter(f).length, folders = new Map();
  for (const r of rows) { const f = folderOf(r.path); folders.set(f, folders.get(f) || r.verdict !== 'RETAKE'); }
  return {
    checked: rows.length, good: n(r => r.verdict === 'GOOD'), usable: n(r => r.verdict === 'USABLE'), refused: n(r => r.verdict === 'RETAKE'),
    focus: n(r => r.focus), glare: n(r => r.glare), noLoops: n(r => r.noLoops),
    foldersChecked: folders.size, foldersPassed: [...folders.values()].filter(Boolean).length,
  };
}

export const pct = (a, b) => (b ? `${Math.round(100 * a / b)}%` : 'n/a');

// Counts only. No file names, folder names or images, so this is the part that can go in the entry.
export function summaryText(t, left, version, run = 1) {
  const ok = t.good + t.usable, L = [
    `Captrail Sentinel ${version}, check of real scans`, '',
    `Scans checked: ${t.checked}`,
    `Accepted: ${ok} of ${t.checked} (${pct(ok, t.checked)}): ${t.good} good, ${t.usable} usable`,
    `Refused: ${t.refused} of ${t.checked} (${pct(t.refused, t.checked)})`,
    `  Out of focus: ${t.focus}`, `  Too much glare: ${t.glare}`, `  No loops found: ${t.noLoops}`, '  (one scan can have more than one reason)',
  ];
  if (left.folders > 1) {
    const none = left.folders - t.foldersChecked;
    L.push(`Folders with at least one accepted scan: ${t.foldersPassed} of ${left.folders}${none ? ` (${none} had no scan to check)` : ''}`);
  }
  if (run > 1) L.push('', `This is run ${run}. Results had already been seen when its scans were chosen. Quote the first full run.`);
  L.push('', 'Left out:',
    `  Marked by hand as not a finger scan: ${left.byHand}`, `  Exact copies: ${left.copies}`, `  Copies processed by the Captrail app: ${left.processed}`,
    `  Files that would not open: ${left.unreadable}`, `  Zip files not opened: ${left.zips}`, `  Files that are not images: ${left.other}`, '',
    'This shows how often Sentinel accepts real scans. It does not show that its decisions or widths are right:',
    'nobody has compared these results with an expert. Sentinel does not diagnose anything.');
  return L.join('\n');
}

const cell = v => { let s = String(v); if (/^[=+\-@\t\r]/.test(s)) s = "'" + s; return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; };
export function detailCsv(rows) {
  const L = [['file', 'answer', 'out_of_focus', 'glare', 'no_loops', 'blur_px', 'glare_percent', 'loops_found']];
  for (const r of rows) L.push([r.path, r.verdict, r.focus ? 1 : 0, r.glare ? 1 : 0, r.noLoops ? 1 : 0, r.blurPx.toFixed(2), (100 * r.glareFrac).toFixed(1), r.loops]);
  return L.map(r => r.map(cell).join(',')).join('\r\n') + '\r\n';
}

/* ---------- page ---------- */
export function start(model) {
  const $ = s => document.querySelector(s), pause = () => new Promise(r => setTimeout(r));
  let items = [], left = null, rows = [], job = 0, shown = 0;

  // same steps as loadImage() in sentinel-ui.js: big photos are reduced to 1280 px
  async function pixels(file) {
    const url = URL.createObjectURL(file), img = new Image();
    try {
      img.src = url; await img.decode();
      const W = img.naturalWidth, H = img.naturalHeight, f = Math.min(1, 1280 / Math.max(W, H)), c = document.createElement('canvas');
      c.width = Math.max(1, Math.round(W * f)); c.height = Math.max(1, Math.round(H * f));
      const g = c.getContext('2d', { willReadFrequently: true });
      g.drawImage(img, 0, 0, c.width, c.height);
      return { canvas: c, data: g.getImageData(0, 0, c.width, c.height).data };
    } finally { URL.revokeObjectURL(url); }
  }
  const say = t => { $('#progress').textContent = ''; $('#status').textContent = t; };
  const progress = t => { $('#status').textContent = ''; $('#progress').textContent = t; };      // not read aloud for every file
  const show = (id, on) => { $(id).hidden = !on; };

  async function load(files) {
    const mine = ++job, byPath = new Map(files.map(f => [f.webkitRelativePath || f.name, f])), s = sortFiles(byPath.keys()), seen = new Set();
    const out = { byHand: 0, copies: 0, unreadable: 0, processed: s.processed, zips: s.zips, other: s.other, folders: s.folders };
    items = []; rows = []; left = out; $('#run').disabled = false;
    $('#grid').replaceChildren(); show('#pick', false); show('#results', false);
    for (const [i, path] of s.images.entries()) {
      progress(`Opening ${i + 1} of ${s.images.length}…`);
      await pause();
      const p = await pixels(byPath.get(path)).catch(() => null);
      if (mine !== job) return;                                       // another folder was chosen meanwhile
      if (!p) { out.unreadable++; continue; }
      const key = pixelKey(p.data, p.canvas.width, p.canvas.height);
      if (seen.has(key)) { out.copies++; continue; }
      seen.add(key);
      const th = document.createElement('canvas'), h = Math.max(1, Math.round(160 * p.canvas.height / p.canvas.width));
      th.width = 160; th.height = h; th.getContext('2d').drawImage(p.canvas, 0, 0, 160, h);
      const lab = document.createElement('label'), box = document.createElement('input'), name = document.createElement('span'), dir = document.createElement('small');
      box.type = 'checkbox'; name.textContent = base(path); dir.textContent = folderOf(path).split('/').slice(1).join('/'); name.append(dir);
      lab.append(th, box, name); $('#grid').append(lab);
      items.push({ path, file: byPath.get(path), box });
    }
    if (mine !== job) return;
    const notes = [];
    if (s.zips) notes.push(`${s.zips} zip ${s.zips === 1 ? 'file was' : 'files were'} not opened. Unzip first, then choose the folder again.`);
    if (s.processed) notes.push(`${s.processed} processed ${s.processed === 1 ? 'copy' : 'copies'} from the Captrail app left out.`);
    if (left.copies) notes.push(`${left.copies} exact ${left.copies === 1 ? 'copy' : 'copies'} left out.`);
    if (left.unreadable) notes.push(`${left.unreadable} would not open. iPhone HEIC photos need converting to JPEG.`);
    if (s.other) notes.push(`${s.other} other ${s.other === 1 ? 'file is not an image' : 'files are not images'}.`);
    say(items.length ? `${items.length} ${items.length === 1 ? 'scan' : 'scans'} ready. ${notes.join(' ')}` : `No scans found. ${notes.join(' ')}`);
    show('#pick', items.length > 0);
  }

  async function run() {
    const mine = job, use = items.filter(i => !i.box.checked);
    if (!use.length) return say('Every scan is marked as left out.');
    $('#run').disabled = true; items.forEach(i => { i.box.disabled = true; });      // no changing the list once answers can be seen
    left.byHand = items.length - use.length; rows = []; const t0 = performance.now();
    try {
      for (const [i, it] of use.entries()) {
        const min = i > 1 ? Math.ceil((performance.now() - t0) / i * (use.length - i) / 60000) : 0;
        progress(`Checking ${i + 1} of ${use.length}…${min > 1 ? ` About ${min} minutes left. Keep this tab open.` : ''}`);
        await pause();
        const p = await pixels(it.file);
        if (mine !== job) return;
        rows.push({ path: it.path, ...judge(model, p.data, p.canvas.width, p.canvas.height) });
      }
      const t = tally(rows);
      $('#accepted').textContent = `${t.good + t.usable} of ${t.checked}`; $('#refused').textContent = `${t.refused} of ${t.checked}`;
      $('#summary').textContent = summaryText(t, left, model.version, ++shown);
      say(`Done. ${t.good + t.usable} accepted, ${t.refused} refused.`); show('#results', true); $('#resultTitle').focus();
    } catch (e) { if (mine !== job) return; rows = []; say(`Stopped, no result. A scan could not be checked: ${e.message}`); } finally { if (mine === job && !rows.length) $('#run').disabled = false; }
  }

  function save(name, text, type) {
    const a = document.createElement('a'), url = URL.createObjectURL(new Blob([text], { type }));
    a.href = url; a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  for (const id of ['#folder', '#files']) $(id).addEventListener('change', e => { const f = [...e.target.files]; e.target.value = ''; if (f.length) load(f); });
  $('#run').addEventListener('click', run);
  $('#saveSummary').addEventListener('click', () => save('sentinel-real-scan-summary.txt', $('#summary').textContent + '\n', 'text/plain'));
  $('#saveDetail').addEventListener('click', () => save('PRIVATE-sentinel-file-list.csv', '\ufeff' + detailCsv(rows), 'text/csv'));
}
