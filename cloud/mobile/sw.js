self.addEventListener("push", (e) => {
  const { message, key, expires } = e.data.json();
  if (Date.now() > expires * 1000) return;
  e.waitUntil(
    self.registration.showNotification("猎龙台 · 观察提醒", {
      body: message,
      tag: key,
      icon: "/icon192.png",
    }),
  );
});
self.addEventListener("notificationclick", (e) => {
  e.notification.close();
  e.waitUntil(clients.openWindow("/#events"));
});
