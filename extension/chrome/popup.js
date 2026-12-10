const DEFAULTS = { enabled: true, lm: "kn4", corrector: "t1+freq", typo_tolerance: true, phrase: true, cache: true, punctuation: true, masked: "kn+nb" };
const FIELDS = Object.keys(DEFAULTS);

chrome.storage.sync.get(DEFAULTS, (cfg) => {
  for (const k of FIELDS) {
    const el = document.getElementById(k);
    if (el.type === "checkbox") el.checked = cfg[k];
    else el.value = cfg[k];
    el.addEventListener("change", () => chrome.storage.sync.set({ [k]: el.type === "checkbox" ? el.checked : el.value }));
  }
});

chrome.runtime.sendMessage({ type: "api", path: "/health" }, (r) => {
  const ok = r && r.ok && r.data && r.data.ok;
  document.getElementById("dot").classList.toggle("ok", !!ok);
  document.getElementById("status").textContent = ok
    ? "server running on localhost:5005"
    : "server not running: python extension/server/server.py";
  if (ok && !r.data.masked.includes("kn+nb")) document.querySelector('#masked option[value="kn+nb"]').disabled = true;
});
