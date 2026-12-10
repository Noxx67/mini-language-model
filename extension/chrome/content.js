// Mini LM content script: ghost-text autocomplete, phrase completion, typo dropdown, alternatives, continuation.
// Works on <textarea>, text-like <input>, and rich-text editors (contenteditable: Telegram, Discord, Gmail,
// WhatsApp Web, Notion, ...), including fields inside shadow DOM and iframes. The models run on the local server.
(() => {
  const DEFAULTS = { enabled: true, lm: "kn4", corrector: "t1+freq", typo_tolerance: true, phrase: true, cache: true, punctuation: true, masked: "kn+nb" };
  let cfg = { ...DEFAULTS };
  chrome.storage.sync.get(DEFAULTS, (v) => (cfg = v));
  chrome.storage.onChanged.addListener((changes) => {
    for (const k in changes) cfg[k] = changes[k].newValue;
    if (!cfg.enabled) clearAll();
  });

  const S = {
    f: null,           // adapter of the focused field
    ghost: null,       // {from, completion, display, caret, text}
    pred: null,        // {ctxText, words, phrase}: likely next words for the current context, for instant matching
    menu: null,        // {el, kind: "typo"|"alt", items, start, end, word}
    ignored: new Set(),
    timer: null,
    seq: 0,
    programmatic: false,
    mirror: null,      // overlay for <textarea>/<input> (ghost inline + typo underline)
    float: null,       // floating ghost for rich-text editors
    underline: null,   // floating typo underline for rich-text editors
  };

  const INPUT_TYPES = new Set(["text", "search", "email", "url", ""]);
  const isValueField = (el) =>
    el && (el.tagName === "TEXTAREA" || (el.tagName === "INPUT" && INPUT_TYPES.has((el.getAttribute("type") || "text").toLowerCase())));

  function editableRoot(el) {
    if (!el || !el.isContentEditable) return null;
    let r = el;
    while (r.parentElement && r.parentElement.isContentEditable) r = r.parentElement;
    return r;
  }

  function fieldOf(target) {
    if (isValueField(target)) return target;
    return editableRoot(target);
  }

  function api(path, body) {
    return new Promise((resolve) => {
      try {
        chrome.runtime.sendMessage({ type: "api", path, body }, (r) => {
          if (chrome.runtime.lastError || !r || !r.ok) resolve(null);
          else resolve(r.data);
        });
      } catch (e) {
        resolve(null); // extension reloaded: the page must be refreshed
      }
    });
  }
  const serverConfig = () => ({
    lm: cfg.lm, corrector: cfg.corrector, typo_tolerance: cfg.typo_tolerance, phrase: cfg.phrase, cache: cfg.cache, punctuation: cfg.punctuation, masked: cfg.masked,
  });

  function insertText(text) {
    // insert at the current selection through the browser's editing pipeline (keeps undo, notifies the page/editor)
    let ok = false;
    try {
      ok = document.execCommand("insertText", false, text);
    } catch (e) {
      ok = false;
    }
    return ok;
  }

  // =================================================================== adapter: <textarea> / <input>
  const COPY = ["fontStyle", "fontVariant", "fontWeight", "fontStretch", "fontSize", "fontFamily", "lineHeight", "textAlign",
    "textTransform", "textIndent", "letterSpacing", "wordSpacing", "tabSize", "direction", "paddingTop", "paddingRight",
    "paddingBottom", "paddingLeft", "borderTopWidth", "borderRightWidth", "borderBottomWidth", "borderLeftWidth"];

  function valueAdapter(el) {
    const A = {
      el,
      kind: "value",
      text: () => el.value,
      caret: () => (el.selectionStart === el.selectionEnd ? el.selectionStart : null),
      selection: () => [el.selectionStart, el.selectionEnd],
      setCaret: (o) => el.setSelectionRange(o, o),
      replace(start, end, text) {
        el.focus();
        el.setSelectionRange(start, end);
        if (!insertText(text)) {
          el.setRangeText(text, start, end, "end");
          el.dispatchEvent(new Event("input", { bubbles: true }));
        }
      },
      ensureMirror() {
        if (!S.mirror) {
          S.mirror = document.createElement("div");
          S.mirror.className = "minilm-mirror";
          document.body.appendChild(S.mirror);
        }
        const cs = getComputedStyle(el), m = S.mirror.style;
        for (const p of COPY) m[p] = cs[p];
        const isInput = el.tagName === "INPUT";
        m.whiteSpace = isInput ? "pre" : "pre-wrap";
        m.overflowWrap = isInput ? "normal" : "break-word";
        m.borderStyle = "solid";
        m.borderColor = "transparent";
        m.boxSizing = "border-box";
        const r = el.getBoundingClientRect();
        m.top = r.top + window.scrollY + "px";
        m.left = r.left + window.scrollX + "px";
        m.width = r.width + "px";
        m.height = r.height + "px";
        if (isInput) {
          m.lineHeight = el.clientHeight - parseFloat(cs.paddingTop) - parseFloat(cs.paddingBottom) + "px";
        } else {
          const sb = el.offsetWidth - el.clientWidth - parseFloat(cs.borderLeftWidth) - parseFloat(cs.borderRightWidth);
          if (sb > 0) m.paddingRight = parseFloat(cs.paddingRight) + sb + "px";
        }
        return S.mirror;
      },
      rectAt(index) {
        const m = A.ensureMirror();
        m.textContent = el.value.slice(0, index);
        const marker = document.createElement("span");
        marker.textContent = "​";
        m.appendChild(marker);
        m.style.display = "block";
        m.scrollTop = el.scrollTop;
        m.scrollLeft = el.scrollLeft;
        const r = marker.getBoundingClientRect();
        A.draw();
        return { x: r.left + window.scrollX, top: r.top + window.scrollY, bottom: r.bottom + window.scrollY };
      },
      draw() {
        // ghost text inline + red underline of the flagged word, drawn on a transparent copy of the field
        const typo = S.menu && S.menu.kind === "typo" ? S.menu : null;
        if (!S.ghost && !typo) {
          if (S.mirror) S.mirror.style.display = "none";
          return;
        }
        const m = A.ensureMirror(), v = el.value, caret = S.ghost ? S.ghost.caret : v.length;
        m.textContent = "";
        const add = (txt, cls) => {
          if (!txt) return;
          if (!cls) return m.appendChild(document.createTextNode(txt));
          const s = document.createElement("span");
          s.className = cls;
          s.textContent = txt;
          m.appendChild(s);
        };
        if (typo && typo.end <= caret) {
          add(v.slice(0, typo.start));
          add(v.slice(typo.start, typo.end), "minilm-typo");
          add(v.slice(typo.end, caret));
        } else add(v.slice(0, caret));
        if (S.ghost) add(S.ghost.display, "minilm-ghost");
        add(v.slice(caret) + " ");
        m.style.display = "block";
        m.scrollTop = el.scrollTop;
        m.scrollLeft = el.scrollLeft;
      },
      contains: (node) => node === el,
    };
    return A;
  }

  // =================================================================== adapter: contenteditable (rich-text editors)
  const BLOCK = /^(P|DIV|LI|H[1-6]|BLOCKQUOTE|PRE|TR|TD|TH|SECTION|ARTICLE|UL|OL|TABLE|HEADER|FOOTER)$/;

  function ceAdapter(root) {
    const getSel = () => {
      const rn = root.getRootNode();
      return (rn.getSelection && rn.getSelection()) || window.getSelection(); // shadow DOM aware (Chromium)
    };
    function blockOf(node) {
      let e = node.parentElement;
      while (e && e !== root && !BLOCK.test(e.tagName)) e = e.parentElement;
      return e || root;
    }
    function model() {
      // the editor's text as one string, with "\n" between blocks / at <br>, and where each text node starts in it
      const segs = [];
      let text = "", lastBlock = null;
      const w = document.createTreeWalker(root, NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT);
      let n;
      while ((n = w.nextNode())) {
        if (n.nodeType === 1) {
          if (n.tagName === "BR") text += "\n";
          continue;
        }
        const block = blockOf(n);
        if (lastBlock && block !== lastBlock && text && !text.endsWith("\n")) text += "\n";
        lastBlock = block;
        segs.push({ node: n, start: text.length });
        text += n.data;
      }
      return { text, segs };
    }
    function offsetOf(M, node, offset) {
      if (node.nodeType === 3) {
        const seg = M.segs.find((s) => s.node === node);
        if (seg) return seg.start + Math.min(offset, node.data.length);
      }
      const r = document.createRange();
      try {
        r.setStart(node, offset);
      } catch (e) {
        return M.text.length;
      }
      for (const seg of M.segs) if (r.comparePoint(seg.node, 0) >= 0) return seg.start;
      return M.text.length;
    }
    function pointAt(M, o) {
      let best = null;
      for (const seg of M.segs) {
        if (seg.start <= o) best = seg;
        else break;
      }
      if (!best) return M.segs.length ? [M.segs[0].node, 0] : [root, 0];
      return [best.node, Math.min(o - best.start, best.node.data.length)];
    }
    function rangeOf(M, s, e) {
      const r = document.createRange();
      r.setStart(...pointAt(M, s));
      r.setEnd(...pointAt(M, e));
      return r;
    }
    const A = {
      el: root,
      kind: "ce",
      text: () => model().text,
      caret() {
        const sel = getSel();
        if (!sel || !sel.rangeCount || !sel.isCollapsed || !root.contains(sel.anchorNode)) return null;
        return offsetOf(model(), sel.anchorNode, sel.anchorOffset);
      },
      selection() {
        const sel = getSel();
        if (!sel || !sel.rangeCount) return [0, 0];
        const r = sel.getRangeAt(0), M = model();
        return [offsetOf(M, r.startContainer, r.startOffset), offsetOf(M, r.endContainer, r.endOffset)];
      },
      setCaret(o) {
        const sel = getSel(), M = model();
        sel.removeAllRanges();
        sel.addRange(rangeOf(M, o, o));
      },
      replace(start, end, text) {
        const sel = getSel(), M = model();
        root.focus();
        sel.removeAllRanges();
        sel.addRange(rangeOf(M, start, end));
        if (!insertText(text)) {
          const r = sel.getRangeAt(0);
          r.deleteContents();
          r.insertNode(document.createTextNode(text));
          root.dispatchEvent(new InputEvent("input", { bubbles: true, inputType: "insertText", data: text }));
        }
      },
      rectAt(o) {
        const M = model();
        let r = rangeOf(M, o, o).getBoundingClientRect();
        if (!r.height && o > 0) {
          // a collapsed range at a node boundary can be empty: use the previous character's right edge
          const p = rangeOf(M, o - 1, o).getBoundingClientRect();
          if (p.height) r = { left: p.right, top: p.top, bottom: p.bottom };
        }
        if (!r.height) {
          const b = root.getBoundingClientRect(), cs = getComputedStyle(root);
          const lh = parseFloat(cs.lineHeight) || parseFloat(cs.fontSize) * 1.3;
          r = { left: b.left + parseFloat(cs.paddingLeft), top: b.top + parseFloat(cs.paddingTop), bottom: b.top + parseFloat(cs.paddingTop) + lh };
        }
        return { x: r.left + window.scrollX, top: r.top + window.scrollY, bottom: r.bottom + window.scrollY };
      },
      wordRect(s, e) {
        const r = rangeOf(model(), s, e).getBoundingClientRect();
        return { x: r.left + window.scrollX, bottom: r.bottom + window.scrollY, width: r.width };
      },
      draw() {
        // floating grey ghost at the caret + floating wavy underline under the flagged word
        if (S.ghost) {
          if (!S.float) {
            S.float = document.createElement("div");
            S.float.className = "minilm-float";
            document.body.appendChild(S.float);
          }
          const sel = getSel();
          const anchor = sel && sel.anchorNode ? (sel.anchorNode.nodeType === 1 ? sel.anchorNode : sel.anchorNode.parentElement) : root;
          const cs = getComputedStyle(anchor || root);
          for (const p of ["fontStyle", "fontWeight", "fontSize", "fontFamily", "letterSpacing", "lineHeight"]) S.float.style[p] = cs[p];
          const c = A.rectAt(S.ghost.caret);
          S.float.textContent = S.ghost.display;
          S.float.style.left = c.x + "px";
          S.float.style.top = c.top + "px";
          S.float.style.height = c.bottom - c.top + "px";
          S.float.style.lineHeight = c.bottom - c.top + "px";
          S.float.style.display = "block";
        } else if (S.float) S.float.style.display = "none";
        const typo = S.menu && S.menu.kind === "typo" ? S.menu : null;
        if (typo) {
          if (!S.underline) {
            S.underline = document.createElement("div");
            S.underline.className = "minilm-underline";
            document.body.appendChild(S.underline);
          }
          const w = A.wordRect(typo.start, typo.end);
          Object.assign(S.underline.style, { left: w.x + "px", top: w.bottom - 3 + "px", width: w.width + "px", display: "block" });
        } else if (S.underline) S.underline.style.display = "none";
      },
      contains: (node) => node === root || root.contains(node),
    };
    return A;
  }

  // =================================================================== shared behaviour
  function attach(fieldEl) {
    if (S.f && S.f.el === fieldEl) return;
    clearAll();
    S.f = isValueField(fieldEl) ? valueAdapter(fieldEl) : ceAdapter(fieldEl);
  }

  const draw = () => S.f && S.f.draw();

  function hideGhost() {
    S.ghost = null;
    draw();
  }

  function scheduleComplete(delay = 80) {
    clearTimeout(S.timer);
    S.timer = setTimeout(requestComplete, delay);
  }

  function setGhost(alts, caret, text) {
    // alts: [{from, completion, display}], the first one is shown; Up/Down cycle through them
    if (!alts.length) return false;
    S.ghost = { ...alts[0], alts, idx: 0, caret, text };
    draw();
    return true;
  }

  function cycleGhost(step) {
    const g = S.ghost;
    g.idx = (g.idx + step + g.alts.length) % g.alts.length;
    Object.assign(g, g.alts[g.idx]);
    draw();
  }

  const matchCase = (w, typed) => (typed && typed[0] !== typed[0].toLowerCase() ? w[0].toUpperCase() + w.slice(1) : w);

  function localSuggest() {
    // instant suggestion without a server round trip: match the typed letters against the predicted next words
    const f = S.f, P = S.pred;
    if (!f || !P || !cfg.enabled) return false;
    const caret = f.caret();
    if (caret === null) return false;
    const text = f.text();
    if (caret < text.length && !/\s/.test(text[caret])) return false;
    const m = text.slice(0, caret).match(/[A-Za-z][A-Za-z']*$/);
    if (!m) return false;
    const typed = m[0], ws = caret - typed.length, q = typed.toLowerCase();
    if (P.ctxText !== text.slice(0, ws)) return false;
    const alts = [];
    if (P.phrase && P.phrase.toLowerCase().startsWith(q) && P.phrase.length > q.length) {
      const rest = P.phrase.slice(typed.length);
      alts.push({ from: ws, completion: typed + rest + " ", display: rest });
    }
    // each prediction is [word, continuation]: suggest the rest of the word and the expression that follows it
    for (const [w, cont] of P.words) {
      if (!w.startsWith(q) || (w.length === q.length && !cont)) continue;
      const display = w.slice(q.length) + cont;
      if (!alts.some((a) => a.display === display)) alts.push({ from: ws, completion: matchCase(w, typed) + cont + " ", display });
      if (alts.length === 10) break;
    }
    return setGhost(alts, caret, text);
  }

  async function requestComplete() {
    const f = S.f;
    if (!f || !cfg.enabled) return;
    const caret = f.caret();
    if (caret === null) return;
    const text = f.text();
    if (caret < text.length && !/\s/.test(text[caret])) return; // only at the end of a word / of the text
    const id = ++S.seq;
    const r = await api("/complete", { text: text.slice(0, caret), field_text: text.slice(-2000), config: serverConfig() });
    if (!r || f !== S.f) return;
    if (r.next_words) {
      // keep the predictions even if the user kept typing: they are valid for the whole word being typed
      const plainPhrase = r.kind === "phrase" && r.replace_from === r.context_len; // not starting with punctuation
      S.pred = { ctxText: text.slice(0, r.context_len), words: r.next_words, phrase: plainPhrase ? r.display : null };
    }
    if (id !== S.seq) return;
    if (f.text() !== text || f.caret() !== caret) {
      localSuggest();
      return;
    }
    if (!r.kind) return;
    const alts = [{ from: r.replace_from, completion: r.completion, display: r.display }];
    if (r.kind === "phrase" && r.next_words) {
      // after a space: the other top predictions are one arrow key away
      const cap = text.trim() === "" || /[.!?]\s*$/.test(text);
      for (const [w, cont] of r.next_words) {
        const word = cap ? w[0].toUpperCase() + w.slice(1) : w;
        const display = word + cont;
        if (!alts.some((a) => a.display === display)) alts.push({ from: text.length, completion: display + " ", display });
        if (alts.length === 10) break;
      }
    }
    setGhost(alts, caret, text);
  }

  function acceptGhost() {
    const g = S.ghost, f = S.f;
    if (!g || !f) return;
    if (f.text() !== g.text || f.caret() !== g.caret) return hideGhost();
    S.ghost = null;
    draw();
    S.programmatic = true;
    f.replace(g.from, g.caret, g.completion);
    S.programmatic = false;
    scheduleComplete(30);
  }

  async function requestContinue() {
    const f = S.f;
    if (!f) return;
    const caret = f.selection()[1], text = f.text();
    const r = await api("/continue", { text: text.slice(0, caret), config: serverConfig() });
    if (!r || !r.completion || f !== S.f || f.text() !== text) return;
    f.setCaret(caret);
    setGhost([{ from: caret, completion: r.completion, display: r.completion }], caret, text);
  }

  // ------------------------------------------------------------------- dropdown (typo fixes, alternatives)
  function closeMenu() {
    if (S.menu) S.menu.el.remove();
    S.menu = null;
    draw();
  }

  const MENU_ROWS = 8;

  function showMenu(kind, items, start, end, word, hint) {
    // `items` may be long (alternatives): the dropdown shows the first MENU_ROWS that match the typed filter
    if (S.menu) S.menu.el.remove();
    const box = document.createElement("div");
    box.className = "minilm-menu";
    document.body.appendChild(box);
    S.menu = { el: box, kind, all: items, items: [], start, end, word, sel: 0, filter: "", hint };
    renderMenu();
    positionMenu();
    draw();
  }

  function renderMenu() {
    const M = S.menu, box = M.el;
    M.items = M.all.filter((w) => w.toLowerCase().startsWith(M.filter)).slice(0, MENU_ROWS);
    M.sel = 0;
    box.textContent = "";
    if (M.filter) {
      const f = document.createElement("div");
      f.className = "minilm-filter";
      f.textContent = "starts with: " + M.filter;
      box.appendChild(f);
    }
    M.items.forEach((w, i) => {
      const d = document.createElement("div");
      d.className = "minilm-item" + (i === 0 ? " minilm-first minilm-active" : "");
      d.textContent = w;
      d.addEventListener("mousedown", (e) => {
        e.preventDefault(); // keep the focus in the field
        e.stopPropagation();
        applyMenu(i);
      });
      box.appendChild(d);
    });
    if (!M.items.length) {
      const d = document.createElement("div");
      d.className = "minilm-item minilm-none";
      d.textContent = "no word starting with \"" + M.filter + "\"";
      box.appendChild(d);
    }
    const h = document.createElement("div");
    h.className = "minilm-hint";
    h.textContent = M.hint;
    box.appendChild(h);
  }

  function moveMenu(step) {
    const M = S.menu, n = M.items.length;
    if (!n) return;
    M.sel = (M.sel + step + n) % n;
    [...M.el.querySelectorAll(".minilm-item")].forEach((d, i) => d.classList.toggle("minilm-active", i === M.sel));
  }

  function positionMenu() {
    if (!S.menu || !S.f) return;
    const c = S.f.rectAt(S.menu.start);
    S.menu.el.style.left = c.x + "px";
    S.menu.el.style.top = c.bottom + 2 + "px";
  }

  function applyMenu(i) {
    const M = S.menu, f = S.f;
    if (!M || !f || !M.items.length) return;
    if (f.text().slice(M.start, M.end) !== M.word) return closeMenu();
    let w = M.items[i];
    if (M.kind === "comp") {
      w = (M.word && M.word[0] !== M.word[0].toLowerCase() ? w[0].toUpperCase() + w.slice(1) : w) + " ";
    }
    const caret = f.selection()[1], delta = w.length - (M.end - M.start);
    closeMenu();
    S.ghost = null;
    draw();
    S.programmatic = true;
    f.replace(M.start, M.end, w);
    const nc = M.kind === "typo" && caret >= M.end ? caret + delta : M.start + w.length;   // comp/alt: after the word
    f.setCaret(nc);
    S.programmatic = false;
    scheduleComplete(30);
  }

  async function checkTypo(start, end) {
    const f = S.f, text = f.text(), word = text.slice(start, end);
    if (cfg.corrector === "off" || S.ignored.has(word.toLowerCase())) return;
    const r = await api("/correct", { text, word_start: start, word_end: end, config: serverConfig() });
    if (!r || !r.suggestions || !r.suggestions.length || f !== S.f) return;
    if (f.text().slice(start, end) !== word) return;
    showMenu("typo", r.suggestions, start, end, word, "Tab/Enter: fix · ↑↓: choose · Esc: ignore");
  }

  async function showCompletions() {
    // completion list for the word being typed: all words starting with its letters, narrowed while typing
    const f = S.f, caret = f.caret();
    if (caret === null) return;
    const text = f.text(), m = text.slice(0, caret).match(/[A-Za-z][A-Za-z']*$/);
    const typed = m ? m[0] : "", ws = caret - typed.length;
    const r = await api("/completions", { text: text.slice(0, caret), field_text: text.slice(-2000), k: 300, config: serverConfig() });
    if (!r || !r.words || f !== S.f || f.text() !== text) return;
    S.ghost = null;
    showMenu("comp", r.words, ws, caret, typed, "keep typing to narrow · Tab/Enter: fill in · ↑↓: choose · space/Esc: close");
    S.menu.filter = typed.toLowerCase();
    renderMenu();
  }

  let compTimer = null;
  function updateCompletions() {
    // called on every input while the completion list is open
    const M = S.menu, f = S.f, caret = f.caret();
    if (caret === null) return closeMenu();
    const text = f.text(), before = text.slice(0, caret);
    if (caret < M.start || /[\s.,!?;:)]$/.test(before)) return closeMenu(); // space / punctuation closes it
    const typed = before.slice(M.start);
    if (!/^[A-Za-z']*$/.test(typed)) return closeMenu();
    M.end = caret;
    M.word = typed;
    M.filter = typed.toLowerCase();
    renderMenu();
    if (M.items.length < MENU_ROWS) {
      // the cached list ran short for this longer prefix: fetch a fresh one
      clearTimeout(compTimer);
      compTimer = setTimeout(async () => {
        const r = await api("/completions", { text: before, field_text: text.slice(-2000), k: 300, config: serverConfig() });
        if (r && r.words && S.menu === M && f.text() === text) {
          M.all = r.words;
          renderMenu();
        }
      }, 60);
    }
  }

  async function showAlternatives() {
    const f = S.f;
    if (!f) return;
    let [s, e] = f.selection();
    const v = f.text();
    if (s === e) {
      // no selection and the caret ends a word being typed: completion list instead of alternatives
      if (s > 0 && /[A-Za-z']/.test(v[s - 1]) && (s === v.length || !/[A-Za-z']/.test(v[s]))) return showCompletions();
      while (s > 0 && /[A-Za-z']/.test(v[s - 1])) s--;
      while (e < v.length && /[A-Za-z']/.test(v[e])) e++;
    }
    const word = v.slice(s, e).trim();
    if (!word || !/^[A-Za-z']+$/.test(word)) return;
    const r = await api("/alternatives", { left: v.slice(0, s), word, right: v.slice(e), k: 300, config: serverConfig() });
    if (!r || !r.words || !r.words.length || f !== S.f || f.text() !== v) return;
    S.ghost = null;
    showMenu("alt", r.words, s, e, word, "type letters to filter · Tab/Enter: replace · ↑↓: choose · Esc: close");
  }

  function clearAll() {
    S.ghost = null;
    if (S.menu) S.menu.el.remove();
    S.menu = null;
    for (const el of [S.mirror, S.float, S.underline]) if (el) el.style.display = "none";
  }

  // ------------------------------------------------------------------- events (capture phase, shadow DOM aware)
  const realTarget = (e) => (e.composedPath && e.composedPath()[0]) || e.target;

  document.addEventListener("focusin", (e) => {
    const fe = fieldOf(realTarget(e));
    if (fe) attach(fe);
  }, true);

  document.addEventListener("focusout", (e) => {
    if (S.f && S.f.contains(realTarget(e))) {
      // the focus may move inside the same editor (e.g. between paragraphs): check after it settles
      setTimeout(() => {
        const a = document.activeElement;
        const deep = a && a.shadowRoot && a.shadowRoot.activeElement ? a.shadowRoot.activeElement : a;
        if (!S.f || !(S.f.contains(deep) || S.f.contains(a))) clearAll();
      }, 0);
    }
  }, true);

  document.addEventListener("input", (e) => {
    const t = realTarget(e);
    const fe = fieldOf(t) || fieldOf(t && t.parentElement);
    if (!fe || S.programmatic || !cfg.enabled) return;
    attach(fe);
    S.ghost = null;
    if (S.menu && S.menu.kind === "alt") closeMenu();
    if (S.menu && S.menu.kind === "comp") {
      updateCompletions();
      if (S.menu) return draw();
    }
    const f = S.f, v = f.text(), c = f.caret();
    // a word was just finished (space, punctuation, new line): check it for a typo
    if (c !== null && (!e.inputType || e.inputType.startsWith("insert")) && c >= 2 &&
        /[\s.,!?;:)]/.test(v[c - 1]) && /[A-Za-z']/.test(v[c - 2])) {
      let start = c - 1;
      while (start > 0 && /[A-Za-z']/.test(v[start - 1])) start--;
      if (S.menu && S.menu.kind === "typo") closeMenu();
      checkTypo(start, c - 1);
    }
    // instant local match first; ask the server only when nothing matches (or at a word boundary)
    if (localSuggest()) return;
    draw();
    scheduleComplete(30);
  }, true);

  document.addEventListener("keydown", (e) => {
    if (!S.f || !cfg.enabled || !S.f.contains(realTarget(e))) return;
    const plain = !e.shiftKey && !e.ctrlKey && !e.altKey && !e.metaKey;
    const stop = () => {
      e.preventDefault();
      e.stopPropagation();
      e.stopImmediatePropagation();
    };
    if (S.menu && plain && (e.key === "ArrowDown" || e.key === "ArrowUp")) {
      return stop(), moveMenu(e.key === "ArrowDown" ? 1 : -1);
    }
    if (S.menu && plain && e.key === "Enter") return stop(), applyMenu(S.menu.sel);
    if (S.menu && S.menu.kind === "alt" && !e.ctrlKey && !e.altKey && !e.metaKey) {
      // typing while the alternatives are open filters them instead of editing the text
      if (e.key.length === 1 && /[A-Za-z']/.test(e.key)) {
        stop();
        S.menu.filter += e.key.toLowerCase();
        return renderMenu();
      }
      if (e.key === "Backspace" && S.menu.filter) {
        stop();
        S.menu.filter = S.menu.filter.slice(0, -1);
        return renderMenu();
      }
    }
    if (S.ghost && plain && (e.key === "ArrowDown" || e.key === "ArrowUp") && S.ghost.alts && S.ghost.alts.length > 1) {
      return stop(), cycleGhost(e.key === "ArrowDown" ? 1 : -1);
    }
    if (e.key === "Tab" && plain) {
      if (S.menu) return stop(), applyMenu(S.menu.sel);
      if (S.ghost) return stop(), acceptGhost();
    } else if (e.key === "Escape") {
      if (S.menu) {
        stop();
        if (S.menu.kind === "typo") S.ignored.add(S.menu.word.toLowerCase());
        return closeMenu();
      }
      if (S.ghost) return stop(), hideGhost();
    } else if (e.altKey && (e.key === "r" || e.key === "R" || e.code === "KeyR")) {
      stop();
      showAlternatives();
    } else if (e.altKey && e.key === "Enter") {
      stop();
      requestContinue();
    } else if (["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Home", "End", "PageUp", "PageDown"].includes(e.key)) {
      hideGhost();
    }
  }, true);

  // clicking elsewhere in the field moves the caret: hide the ghost
  document.addEventListener("mousedown", (e) => {
    if (S.f && S.f.contains(realTarget(e))) {
      hideGhost();
      if (S.menu && S.menu.kind === "comp") closeMenu();
    }
  }, true);

  const redraw = () => {
    if (S.ghost || S.menu) {
      draw();
      positionMenu();
    }
  };
  document.addEventListener("scroll", redraw, true);
  window.addEventListener("resize", redraw);

  chrome.runtime.onMessage.addListener((msg) => {
    if (msg.type !== "menu") return;
    let a = document.activeElement;
    while (a && a.shadowRoot && a.shadowRoot.activeElement) a = a.shadowRoot.activeElement;
    const fe = fieldOf(a);
    if (!fe) return;
    attach(fe);
    if (msg.id === "minilm-alternatives") showAlternatives();
    if (msg.id === "minilm-continue") requestContinue();
  });
})();
