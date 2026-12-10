// Mini LM background service worker: proxies requests to the local server and owns the context menus.
const SERVER = "http://127.0.0.1:5005";

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (msg.type !== "api") return false;
  fetch(SERVER + msg.path, {
    method: msg.body ? "POST" : "GET",
    headers: { "Content-Type": "application/json" },
    body: msg.body ? JSON.stringify(msg.body) : undefined,
  })
    .then((r) => r.json())
    .then((data) => sendResponse({ ok: true, data }))
    .catch((e) => sendResponse({ ok: false, error: String(e) }));
  return true; // async response
});

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.create({ id: "minilm-alternatives", title: 'Mini LM: alternatives for "%s"', contexts: ["selection"] });
  chrome.contextMenus.create({ id: "minilm-continue", title: "Mini LM: continue writing", contexts: ["editable"] });
});

chrome.contextMenus.onClicked.addListener((info, tab) => {
  if (tab && tab.id !== undefined) {
    chrome.tabs.sendMessage(tab.id, { type: "menu", id: info.menuItemId }, { frameId: info.frameId });
  }
});
