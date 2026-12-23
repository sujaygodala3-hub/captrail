// Tests for the offline real-scan check (si/real-scan-check.html).
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import * as P from '../si/pilot/pilot.js';
import { build, OUT } from '../si/pilot/build.mjs';

const row = (path, verdict, o = {}) => ({ path, verdict, blurPx: 1, glareFrac: 0, loops: 5, focus: false, glare: false, noLoops: false, ...o });

test('the packed page matches its sources (run node si/pilot/build.mjs after a change)', () => {
  assert.equal(fs.readFileSync(OUT, 'utf8'), build());
});

test('the packed page cannot use the network and loads nothing from outside', () => {
  const html = fs.readFileSync(OUT, 'utf8');
  assert.match(html, /default-src 'none'/); assert.match(html, /connect-src 'none'/);
  assert.doesNotMatch(html, /\b(src|href)="?https?:/i);
  assert.doesNotMatch(html, /\bfetch\(|XMLHttpRequest|sendBeacon|WebSocket/);
});

test('copies processed by the app, zips and other files are not checked as scans', () => {
  const app = fs.readFileSync(new URL('../capture-core.js', import.meta.url), 'utf8').match(/const LOOKS = \{([\s\S]*?)\n  \};/)[1];
  const looks = [...app.matchAll(/^    (\w+):/gm)].map(m => m[1]).filter(l => l !== 'off');
  assert.equal(looks.length, 4);
  for (const l of [...looks, 'annotated', 'enhanced']) assert.equal(P.sortFiles([`p/a_${l}.png`, `p/a_${l} (1).png`]).processed, 2, l);
  assert.equal(P.sortFiles(['p/unenhanced.png', 'p/a_raw.png', 'p/photo.jfif']).images.length, 3);
  const s = P.sortFiles(['p/b_raw.png', 'p/b_enhanced.png', 'p/a.JPG', 'p/x.zip', 'p/notes.txt', 'p/.DS_Store', 'enhanced set/c.png']);
  assert.deepEqual(s, { images: ['enhanced set/c.png', 'p/a.JPG', 'p/b_raw.png'], processed: 1, zips: 1, other: 1, folders: 2 });
});

test('identical pixels get one key, different pixels another', () => {
  const a = new Uint8ClampedArray(64).fill(9), b = a.slice(); assert.equal(P.pixelKey(a, 4, 4), P.pixelKey(b, 4, 4));
  b[40]++; assert.notEqual(P.pixelKey(a, 4, 4), P.pixelKey(b, 4, 4)); assert.notEqual(P.pixelKey(a, 4, 4), P.pixelKey(a, 2, 8));
});

test('counts and summary add up, and the summary names no file or folder', () => {
  const rows = [row('Jane Doe/1.png', 'GOOD'), row('Jane Doe/2.png', 'RETAKE', { focus: true, noLoops: true }), row('John/1.png', 'USABLE'), row('Ann/1.png', 'RETAKE', { glare: true })];
  const t = P.tally(rows);
  assert.deepEqual(t, { checked: 4, good: 1, usable: 1, refused: 2, focus: 1, glare: 1, noLoops: 1, foldersChecked: 3, foldersPassed: 2 });
  const left = { byHand: 2, copies: 1, processed: 3, unreadable: 0, zips: 1, other: 0, folders: 4 }, s = P.summaryText(t, left, '1.1.0');
  assert.match(s, /Accepted: 2 of 4 \(50%\)/); assert.match(s, /accepted scan: 2 of 4 \(1 had no scan to check\)/); assert.match(s, /Zip files not opened: 1/);
  assert.doesNotMatch(s, /This is run/); assert.match(P.summaryText(t, left, '1.1.0', 2), /This is run 2\. Results had already been seen/); assert.match(s, /not a finger scan: 2/);
  assert.doesNotMatch(s, /Jane|John|Ann|png|µm/);
});

test('the private list is safe to open in a spreadsheet', () => {
  assert.match(P.detailCsv([row('=cmd,"x".png', 'GOOD')]), /"'=cmd,""x""\.png",GOOD/);
});
