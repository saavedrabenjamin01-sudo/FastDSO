const CACHE = 'fastwms-v1';

// Recursos estáticos del shell — se cachean en instalación
const SHELL = [
  '/static/manifest.json',
];

self.addEventListener('install', e => {
  e.waitUntil(
    caches.open(CACHE).then(c => c.addAll(SHELL)).then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', e => {
  e.waitUntil(
    caches.keys().then(keys =>
      Promise.all(keys.filter(k => k !== CACHE).map(k => caches.delete(k)))
    ).then(() => self.clients.claim())
  );
});

// Network-first para rutas WMS (siempre datos frescos del servidor)
self.addEventListener('fetch', e => {
  const url = new URL(e.request.url);

  // Solo interceptar mismo origen
  if (url.origin !== location.origin) return;

  // Assets estáticos: cache-first
  if (url.pathname.startsWith('/static/')) {
    e.respondWith(
      caches.match(e.request).then(cached => cached || fetch(e.request))
    );
    return;
  }

  // Todo lo demás (rutas Flask): network-first, sin caché
  e.respondWith(fetch(e.request));
});
