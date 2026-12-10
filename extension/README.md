# Mini LM Chrome extension

Brings the classical (non-neural) models of this project to any text box in Chrome:

| Feature | What you see | Model (from the notebooks) |
|---|---|---|
| **Word completion** | grey ghost text after the cursor from the **first letter**; **Tab** fills in the word | after each word the server sends the 50 most likely next words (4-gram KN + cache), and the extension matches typed letters against them **instantly, with no server round trip**; when nothing matches, the server searches the whole vocabulary with typo-tolerant prefixes (experiment A1) |
| **Phrase completion** | after a finished word, a confident expression of **up to 3 words** appears in grey, and stays while you type its first letters; **Tab** inserts it | most frequent continuation in the n-gram counts, each word with confidence ≥ 0.25 (A1). Longer continuations of a 4-gram model drift into nonsense |
| **Typo fixes** | a finished misspelled word is underlined and a dropdown shows the fix; **Tab** fixes it, **Esc** ignores it | T1 typo-only corrector (+ a frequency-ratio rule by default). **Slang is never corrected** |
| **Alternatives** | select a word, then **Alt+R** (or right-click): words that fit both sides; typing letters filters the list | M1 bidirectional masked model (4-gram KN chain rule + bag of context, W = 20) |
| **Completion list** | **Alt+R** while typing a word (no selection): every word starting with the typed letters, ranked for the context; it narrows as you keep typing, Tab/Enter fills in the highlighted word, space/punctuation/Esc closes it | 4-gram KN over the whole vocabulary (`/completions`) |
| **Continue writing** | **Alt+Enter** (or right-click): up to 5 generated words in grey; **Tab** accepts them | 4-gram sampling (temperature 0.5, top-10) |

**Keys:** **Tab** accepts the grey suggestion or the highlighted fix. **↑ / ↓** cycle through the other top predictions (up to 10) while a grey suggestion is shown, or move in a dropdown, where **Enter** picks. **Esc** dismisses. **Alt+R** shows alternatives, **Alt+Enter** continues writing.

Every model can be switched in the extension popup. The choice is sent with each request, so switching is instant:
- autocomplete LM: 4-gram KN, 3-gram KN, Stupid Backoff, unigram;
- toggles: typo tolerance, phrase completion, cache, punctuation in suggestions (a suggestion always stops after a punctuation mark);
- corrector: T1 + frequency rule, T1, noisy channel, Norvig, off;
- alternatives: KN + context bag, or KN only.

Works in `<textarea>`, text `<input>` fields and rich-text editors (`contenteditable`: Telegram, Discord, Gmail, WhatsApp Web, Notion, ...), including fields inside shadow DOM and iframes. In rich-text editors the grey suggestion floats at the caret instead of being drawn inline. Not supported: Google Docs (it draws text on a canvas) and editors that block programmatic text insertion.

## Run it

1. **Train the models once:** run `mini_lm.ipynb`, which fills `data/` and `models/`. For the "KN + context bag" alternatives, also run the ⏱ cell of `tests_better_models.ipynb` §5.5, which writes `models/mlm_cooc_w20.npz`.
2. **Start the server** from the project folder. It loads in about 10 s, uses about 1 GB of RAM, and listens on `http://127.0.0.1:5005`.
   ```
   python extension/server/server.py
   ```
   Requires `flask`, `flask-cors`, `numpy`, `pandas`, `scipy`, `scikit-learn` and `joblib`.
3. **Load the extension:** open `chrome://extensions`, turn on *Developer mode*, click *Load unpacked*, and select `extension/chrome/`.
4. **Try it:** open `extension/demo.html` in Chrome, or any page with a text box. The popup shows whether the server is running.

## API (local server)

| Endpoint | Body | Returns |
|---|---|---|
| `GET /health` | – | the available models and the defaults |
| `POST /complete` | `{text, field_text, config}`: `text` is the field up to the caret | `{kind: "word" / "fix" / "phrase" / null, replace_from, completion, display}` |
| `POST /correct` | `{text, word_start, word_end, config}` | `{suggestions: [...]}` (empty: leave the word alone) |
| `POST /completions` | `{text, k, config}` | `{prefix, words: [...]}`: every word starting with the letters being typed, ranked by the LM |
| `POST /alternatives` | `{left, word, right, config}` | `{words: [...]}` |
| `POST /continue` | `{text, config}` | `{completion}` |

`config` (all optional): `{"lm": "kn4", "corrector": "t1+freq", "typo_tolerance": true, "phrase": true, "cache": true, "punctuation": true, "masked": "kn+nb"}`.

## Note on the default corrector
- **T1** is the corrector validated in `tests_better_models.ipynb` §6. On the test sets it has 94% precision and only about 1 wrong change per 1,000 tokens, but it fixes only 45% of typos. On its own it misses common misspellings that occur a few times in the training data (`becuase`, `teh`, `recieved`).
- **The extension's default adds a frequency-ratio rule:** a rare word (seen < 50 times) whose 1-edit neighbour is at least 100× more frequent is flagged, with that neighbour as the fix. Names such as `benitez` and `anfield` have no such neighbour and are left alone.
- This rule is a heuristic chosen for the demo. It has **not** been evaluated on the benchmarks.
