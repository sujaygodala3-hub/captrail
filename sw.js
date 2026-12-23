// Lets the Sentinel page work with no internet after one visit. Only Sentinel's own files are handled here:
// always the network first, so a new deploy shows up at once, and the saved copy only when offline.
const CACHE = 'captrail-sentinel-1.3';
const FILES = ['sentinel.html', 'site.css', 'site.js', 'favicon.svg', 'images/brand/captrail-logo.svg', 'images/brand/captrail-logo-white.svg',
  'si/sentinel.css', 'si/sentinel-ui.js', 'si/sentinel-core.js', 'si/sentinel-worker.js', 'si/model/sentinel-v1.json', 'si/model/metrics.json', 'si/model/gate-trial.json',
  'si/demo/demo-good.png', 'si/demo/demo-soft.png', 'si/demo/demo-blurry.png', 'si/demo/demo-glare.png', 'si/demo/demo-truth.png', 'si/demo/truth.json',
  ...['a', 'b'].flatMap(v => [0, 1, 2, 3, 4].map(i => `si/demo/demo-${v}${i}.jpg`))];
const urls = new Set(FILES.map(f => new URL(f, self.registration.scope).href));

self.addEventListener('install', e => e.waitUntil(caches.open(CACHE).then(c => c.addAll([...urls])).then(() => self.skipWaiting())));
self.addEventListener('activate', e => e.waitUntil(caches.keys()
  .then(ks => Promise.all(ks.filter(k => k.startsWith('captrail-sentinel') && k !== CACHE).map(k => caches.delete(k)))).then(() => self.clients.claim())));
self.addEventListener('fetch', e => {
  const url = e.request.url.split(/[?#]/)[0];
  if (e.request.method !== 'GET' || !urls.has(url)) return;
  e.respondWith(fetch(e.request).then(r => {
    if (r.ok && !r.redirected) { const copy = r.clone(); caches.open(CACHE).then(c => c.put(url, copy)); }
    return r;
  }).catch(() => caches.match(url)));
});
