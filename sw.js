const CACHE_NAME = "esp32-voice-v2";
const SHELL_ASSETS = [
    "/",
    "/index.html",
    "/manifest.json",
    "/icon.svg",
    "/icon-180.png",
    "/icon-192.png",
    "/icon-512.png",
];

self.addEventListener("install", (e) => {
    e.waitUntil(
        caches.open(CACHE_NAME).then((cache) => cache.addAll(SHELL_ASSETS)).then(() => self.skipWaiting())
    );
});

self.addEventListener("activate", (e) => {
    e.waitUntil(
        caches.keys().then((keys) =>
            Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
        ).then(() => self.clients.claim())
    );
});

self.addEventListener("fetch", (e) => {
    const url = new URL(e.request.url);

    // 放行跨域请求、非 GET 请求，以及 SSE / 调试 / 对话接口，避免干扰流式传输
    if (
        url.origin !== self.location.origin ||
        e.request.method !== "GET" ||
        url.pathname.startsWith("/events") ||
        url.pathname.startsWith("/debug/") ||
        url.pathname.startsWith("/chat/")
    ) {
        return;
    }

    // 网络优先，离线时回退缓存（ignoreSearch 确保 /?mode=simple 命中 /）
    e.respondWith(
        fetch(e.request)
        .then((resp) => {
            if (resp.ok && SHELL_ASSETS.includes(url.pathname)) {
                const clone = resp.clone();
                caches.open(CACHE_NAME).then((c) => c.put(url.pathname, clone));
            }
            return resp;
        })
        .catch(() => caches.match(e.request, { ignoreSearch: true }))
    );
});
