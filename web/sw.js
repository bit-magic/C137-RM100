const CACHE_NAME = "esp32-voice-v9";
const SHELL_ASSETS = [
    "/",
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

    // 放行跨域请求、非 GET 请求，以及 SSE / 调试 / 推送 / 对话接口，避免干扰流式传输
    if (
        url.origin !== self.location.origin ||
        e.request.method !== "GET" ||
        url.pathname.startsWith("/events") ||
        url.pathname.startsWith("/agui/") ||
        url.pathname.startsWith("/agent/") ||
        url.pathname.startsWith("/debug/") ||
        url.pathname.startsWith("/push/") ||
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

self.addEventListener("push", (e) => {
    let payload = {};
    try {
        payload = e.data ? e.data.json() : {};
    } catch {
        payload = { body: e.data ? e.data.text() : "来自 C137-RM100 的 Herdr 提醒" };
    }

    const title = payload.title || "C137-RM100";
    const options = {
        body: payload.body || "",
        icon: "/icon-192.png",
        badge: "/icon-192.png",
        tag: payload.tag || "c137-rm100-alert",
        renotify: true,
        requireInteraction: Boolean(payload.requireInteraction),
        data: {
            url: payload.url || "/?mode=simple",
            pane_id: payload.pane_id || "",
            alertKind: payload.alertKind || "",
        },
    };

    e.waitUntil(
        self.clients.matchAll({ type: "window", includeUncontrolled: true }).then((windowClients) => {
            if (payload.skipIfFocused && windowClients.some((c) => c.visibilityState === "visible")) {
                return undefined;
            }
            return self.registration.showNotification(title, options);
        })
    );
});

self.addEventListener("notificationclick", (e) => {
    e.notification.close();
    const targetUrl = (e.notification.data && e.notification.data.url) || "/?mode=simple";
    e.waitUntil(
        self.clients.matchAll({ type: "window", includeUncontrolled: true }).then((windowClients) => {
            for (const client of windowClients) {
                if (client.url.startsWith(self.location.origin) && "focus" in client) {
                    return client.focus();
                }
            }
            if (self.clients.openWindow) {
                return self.clients.openWindow(targetUrl);
            }
            return undefined;
        })
    );
});
