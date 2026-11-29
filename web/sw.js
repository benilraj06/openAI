// Service worker: pre-caches the whole app (including the .wasm engine) so it
// installs and runs fully offline. Bump VERSION whenever assets change.
const VERSION = 'neurowasm-v1';
const ASSETS = [
  './',
  'index.html',
  'manifest.webmanifest',
  'nn.wasm',
  'css/styles.css',
  'js/app.js',
  'js/nn.js',
  'js/playground.js',
  'js/datasets.js',
  'js/charts.js',
  'js/digits.js',
  'js/digit-data.js',
  'js/digits-worker.js',
  'js/store.js',
  'js/bench.js',
  'icons/icon.svg',
  'icons/icon-192.png',
  'icons/icon-512.png',
  'icons/maskable-512.png',
];

self.addEventListener('install', (event) => {
  event.waitUntil(caches.open(VERSION).then((c) => c.addAll(ASSETS)));
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    (async () => {
      const keys = await caches.keys();
      await Promise.all(keys.filter((k) => k !== VERSION).map((k) => caches.delete(k)));
      await self.clients.claim();
    })(),
  );
});

self.addEventListener('message', (event) => {
  if (event.data === 'skipWaiting') self.skipWaiting();
});

// Cache-first for app assets; navigation requests fall back to the cached shell.
self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET' || new URL(req.url).origin !== location.origin) return;
  event.respondWith(
    (async () => {
      const cache = await caches.open(VERSION);
      const hit = await cache.match(req, { ignoreSearch: true });
      if (hit) return hit;
      try {
        const res = await fetch(req);
        if (res.ok) cache.put(req, res.clone());
        return res;
      } catch (err) {
        if (req.mode === 'navigate') return cache.match('index.html');
        throw err;
      }
    })(),
  );
});
