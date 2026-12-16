// Offline cache: after the first visit the app and model work with no signal.
const CACHE = "lanot-v11";
const FILES = [
  "./", "index.html", "style.css", "app.js", "manifest.webmanifest", "icon.svg", "icon-192.png", "icon-512.png", "apple-touch-icon.png", "leaves.webp",
  "vendor/ort.wasm.min.js", "vendor/ort-wasm-simd-threaded.mjs", "vendor/ort-wasm-simd-threaded.wasm",
  "vendor/qrcode.js", "model/meta.json", "model/lanot.onnx",
  "fonts/atkinson-hyperlegible-next-latin-400-normal.woff2", "fonts/atkinson-hyperlegible-next-latin-500-normal.woff2", "fonts/atkinson-hyperlegible-next-latin-600-normal.woff2", "fonts/atkinson-hyperlegible-next-latin-700-normal.woff2",
];
// New versions take over at once, so a reload always shows the latest app.
self.addEventListener("install", (e) => e.waitUntil(caches.open(CACHE).then((c) => c.addAll(FILES)).then(() => self.skipWaiting())));
self.addEventListener("activate", (e) => e.waitUntil(
  caches.keys().then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k)))).then(() => self.clients.claim())));
self.addEventListener("fetch", (e) => e.respondWith(caches.match(e.request).then((hit) => hit || fetch(e.request))));
