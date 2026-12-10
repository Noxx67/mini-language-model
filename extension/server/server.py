"""
Mini LM local server for the Chrome extension.

Loads the models trained in mini_lm.ipynb (no training here) and serves:
  GET  /health        -> server status and the available models
  POST /complete      -> ghost-text completion of the current word, or a confident phrase after a finished word
  POST /correct       -> typo suggestions for a finished word (slang and known words are never flagged)
  POST /alternatives  -> words that fit both sides of a selected word (bidirectional masked model, M1)
  POST /continue      -> a few generated words (4-gram sampling)

Models are switchable per request through `config` (see DEFAULT_CONFIG and the registries LMS / CORRECTORS).
The definitions below are copied from the notebooks (mini_lm.ipynb, tests_better_models.ipynb, tests_autocomplete.ipynb).

Run from anywhere:  python extension/server/server.py
"""
import os
import re
import sys
import html
import json
import math
import time
import bisect
import pickle
import random
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count()))
import joblib                                   # noqa: E402  (after the env var)
from flask import Flask, request, jsonify       # noqa: E402
from flask_cors import CORS                     # noqa: E402

PORT = 5005
SEED = 42
DEFAULT_CONFIG = {
    "lm": "kn4",                 # autocomplete language model, see LMS
    "corrector": "t1+freq",      # typo corrector: "t1+freq" (default), "t1", "noisy_channel", "norvig", "off"
    "typo_tolerance": True,      # A1: fuzzy prefixes (1 edit), penalty EPSILON
    "phrase": True,              # A1: phrase continuation after a finished word, threshold TAU
    "cache": True,               # A1: boost words already typed in the field, weight MU
    "punctuation": True,         # include punctuation in suggestions (a suggestion always stops after it)
    "masked": "kn+nb",           # M1 alternatives: "kn" (bidirectional 4-gram) or "kn+nb" (+ bag of context, W = 20)
}
EPSILON, MU, TAU = 0.003, 0.1, 0.25          # chosen on validation in tests_autocomplete.ipynb
TAU_FIRST = 0.05                             # after a space: show the next word if >= 5% of continuations
TAU_EXT = 0.2                                # extend a suggestion with more words only if each is >= 20%
T1_THETA = 0.3                               # chosen on validation in tests_better_models.ipynb §6
MAX_PHRASE_WORDS = 3                         # longer n-gram continuations drift into nonsense


def path(*p):
    return os.path.join(ROOT, *p)


# ----------------------------------------------------------------------------------------------
# Preprocessing (mini_lm.ipynb §2)
# ----------------------------------------------------------------------------------------------
URL_RE, USER_RE = re.compile(r"https?://\S+|www\.\S+"), re.compile(r"@\w+|/?\bu/\w+")
NUM_RE, ELONG_RE = re.compile(r"\b\d+(?:[.,:]\d+)*\b"), re.compile(r"(\w)\1{2,}")
TOKEN_RE = re.compile(r"<(?:url|user|num)>|[^\W_]+(?:'[^\W_]+)*|[^\w\s]")
WORD_RE = re.compile(r"[a-z][a-z']*")
TOKEN_OK_RE = re.compile(r"[a-z0-9][a-z0-9']*")
SENT_END = {".", "!", "?"}
PUNCT_ATTACH = {",", ".", "!", "?", ";", ":", ")", "'s", "n't"}


def clean_text(t):
    t = html.unescape(t)
    t = unicodedata.normalize("NFKC", t).replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').lower()
    t = NUM_RE.sub(" <num> ", USER_RE.sub(" <user> ", URL_RE.sub(" <url> ", t)))
    return re.sub(r"\s+", " ", ELONG_RE.sub(r"\1\1", t)).strip()


def tokenize(s):
    return TOKEN_RE.findall(s)


def sentence_tokens(text):
    """Tokens of the current sentence: after the last newline and the last . ! ?"""
    toks = tokenize(clean_text(text.split("\n")[-1]))
    cut = max([i + 1 for i, t in enumerate(toks) if t in SENT_END], default=0)
    return toks[cut:]


def detokenize(tokens):
    out = ""
    for t in tokens:
        out += t if (t in PUNCT_ATTACH or not out) else " " + t
    return out


def match_case(word, typed):
    if typed[:1].isupper():
        return word.upper() if len(typed) > 1 and typed.isupper() else word[:1].upper() + word[1:]
    return word


# ----------------------------------------------------------------------------------------------
# Count tables and language models (mini_lm.ipynb §4; class names must match the pickled objects)
# ----------------------------------------------------------------------------------------------
BOS, EOS, UNK = 0, 1, 2


class Vocab:
    def __len__(self):
        return len(self.itos)

    def encode(self, tokens):
        return [self.stoi.get(t, UNK) for t in tokens]


class CountTable:
    def __len__(self):
        return len(self.keys)

    def get(self, q):
        idx = np.minimum(np.searchsorted(self.keys, q), len(self.keys) - 1)
        return np.where(self.keys[idx] == q, self.counts[idx], 0)


class NGramCounts:
    pass


def pack_matrix(mat, bits):
    key = np.zeros(len(mat), dtype=np.uint64)
    for j in range(mat.shape[1]):
        key = (key << np.uint64(bits)) | mat[:, j].astype(np.uint64)
    return key


def kn_discount(cnts):
    n1, n2 = (cnts == 1).sum(), (cnts == 2).sum()
    return n1 / (n1 + 2 * n2) if n1 + n2 > 0 else 0.75


class LanguageModel:
    def __init__(self, counts, order):
        self.c, self.vocab, self.order = counts, counts.vocab, order
        self.bits = np.uint64(counts.vocab.bits)

    def keys(self, ctx, w, k):
        h = pack_matrix(ctx[:, ctx.shape[1] - (k - 1):] if k > 1 else ctx[:, :0], self.vocab.bits)
        return h, (h << self.bits) | w.astype(np.uint64)


class KneserNey(LanguageModel):
    def __init__(self, counts, order):
        super().__init__(counts, order)
        self.V = len(self.vocab) - 1
        self.D = {k: kn_discount(counts.cont[k].counts) for k in range(1, order)}
        self.D[order] = kn_discount(counts.ngram[order].counts)

    def prob(self, ctx, w):
        cont1, D = self.c.cont[1], self.D[1]
        p = np.maximum(cont1.get(w.astype(np.uint64)) - D, 0) / cont1.total + D * len(cont1) / cont1.total / self.V
        for k in range(2, self.order + 1):
            if k == self.order:
                table, total, types = self.c.ngram[k], self.c.ctx_total[k], self.c.ctx_types[k]
            else:
                table, total, types = self.c.cont[k], self.c.cont_total[k], self.c.cont_types[k]
            h, hw = self.keys(ctx, w, k)
            num, den, n1p = table.get(hw), total.get(h), types.get(h)
            p = np.where(den > 0, (np.maximum(num - self.D[k], 0) + self.D[k] * n1p * p) / np.maximum(den, 1), p)
        return p


class StupidBackoff(LanguageModel):
    def prob(self, ctx, w, alpha=0.4):
        s = self.c.ngram[1].get(w.astype(np.uint64)) / self.c.ngram[1].total
        for k in range(2, self.order + 1):
            h, hw = self.keys(ctx, w, k)
            c_hw, c_h = self.c.ngram[k].get(hw), self.c.ctx_total[k].get(h)
            s = np.where(c_hw > 0, c_hw / np.maximum(c_h, 1), alpha * s)
        return s


class Unigram(LanguageModel):
    def prob(self, ctx, w):
        return self.c.ngram[1].get(w.astype(np.uint64)) / self.c.ngram[1].total


# ----------------------------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------------------------
t_start = time.time()
print("loading models ...", flush=True)
with open(path("models", "word_ngram_counts.pkl"), "rb") as f:
    counts = pickle.load(f)
with open(path("models", "char_ngram_counts.pkl"), "rb") as f:
    char_counts = pickle.load(f)
vocab, char_vocab = counts.vocab, char_counts.vocab
V = len(vocab)
ITOS = vocab.itos                                   # ids >= 3 sorted alphabetically
WORD_LEN = np.array([len(w) for w in ITOS])
TARGETS = np.arange(1, V)                           # column j <-> id j + 1
SPECIAL_IDS = {vocab.stoi[t] for t in ["<num>", "<url>", "<user>"] if t in vocab.stoi}

LMS = {                                             # autocomplete language models (switchable)
    "kn4": KneserNey(counts, 4),
    "kn3": KneserNey(counts, 3),
    "stupid_backoff": StupidBackoff(counts, 4),
    "unigram": Unigram(counts, 1),
}
CHAR_LM = KneserNey(char_counts, 6)

sentences = pd.read_parquet(path("data", "sentences.parquet"), columns=["split", "text"])
train_text = sentences.loc[sentences.split == "train", "text"].tolist()
del sentences
train_counts = Counter(t for s in train_text for t in s.split())
DICTIONARY = {w: c for w, c in train_counts.items() if c >= 3 and WORD_RE.fullmatch(w)}

# slang lexicon (mini_lm.ipynb §3.8 / §5.1): built exactly as for the trained ranker
SLANG = {
    "lol": "laughing out loud", "lmao": "laughing my ass off", "omg": "oh my god", "idk": "i don't know",
    "ngl": "not gonna lie", "tbh": "to be honest", "imo": "in my opinion", "imho": "in my humble opinion",
    "btw": "by the way", "smh": "shaking my head", "rn": "right now", "fr": "for real", "irl": "in real life",
    "wtf": "what the fuck", "afaik": "as far as i know", "iirc": "if i remember correctly", "tho": "though",
    "u": "you", "ur": "your", "r": "are", "ya": "you", "pls": "please", "plz": "please", "thx": "thanks",
    "bc": "because", "cuz": "because", "gonna": "going to", "wanna": "want to", "gotta": "got to",
    "2day": "today", "gr8": "great", "b4": "before", "2nite": "tonight",
    "im": "i'm", "dont": "don't", "cant": "can't", "didnt": "didn't", "thats": "that's", "ive": "i've",
}
SLANG_NORM = {k: v for k, v in SLANG.items() if k not in {"gonna", "wanna", "gotta"}}
with open(path("data", "lexnorm2015", "lexnorm2015", "train_data.json"), encoding="utf-8") as f:
    _lex = [([t.lower() for t in d["input"]], [t.lower() for t in d["output"]]) for d in json.load(f)]
_lex = random.Random(SEED).sample(_lex, len(_lex))
lexnorm_train = _lex[len(_lex) // 10:]
NORM_LEX = defaultdict(Counter)
for abbr, full in SLANG_NORM.items():
    NORM_LEX[abbr][full] += 1
_pairs = [(a, b) for noisy, gold in lexnorm_train for a, b in zip(noisy, gold)]
for a, b in _pairs:
    if a != b and b and TOKEN_OK_RE.fullmatch(a):
        NORM_LEX[a][b] += 1
for a, b in _pairs:
    if a == b and a in NORM_LEX:
        NORM_LEX[a][a] += 1
NORM_LEX = dict(NORM_LEX)

RANKER_LR = joblib.load(path("models", "ranker_logreg.joblib"))
print(f"  counts, vocabulary ({V:,}), dictionary ({len(DICTIONARY):,}), lexicon ({len(NORM_LEX):,}) "
      f"in {time.time() - t_start:.0f}s", flush=True)


# ----------------------------------------------------------------------------------------------
# Autocomplete building blocks (tests_autocomplete.ipynb §2)
# ----------------------------------------------------------------------------------------------
def prefix_ids(prefix):
    lo = bisect.bisect_left(ITOS, prefix, 3)
    hi = bisect.bisect_left(ITOS, prefix + "￿", 3)
    return np.arange(lo, hi)


LETTERS = "abcdefghijklmnopqrstuvwxyz'"


def edits1(w):
    splits = [(w[:i], w[i:]) for i in range(len(w) + 1)]
    return ({a + b[1:] for a, b in splits if b}
            | {a + b[1] + b[0] + b[2:] for a, b in splits if len(b) > 1}
            | {a + c + b[1:] for a, b in splits if b for c in LETTERS}
            | {a + c + b for a, b in splits for c in LETTERS}) - {w}


@lru_cache(maxsize=20_000)
def fuzzy_prefix_ids(prefix):
    if len(prefix) < 3 or not WORD_RE.fullmatch(prefix):
        return np.array([], dtype=np.int64)
    found = np.unique(np.concatenate([prefix_ids(v) for v in edits1(prefix)] + [np.array([], np.int64)]))
    exact = prefix_ids(prefix)
    return found[(found < exact[0]) | (found > exact[-1])] if len(exact) else found


B, LOW = np.uint64(vocab.bits), np.uint64((1 << vocab.bits) - 1)


@lru_cache(maxsize=200_000)
def top_continuation(c1, c2, c3, min_ctx=5):
    # most frequent next word after (c1, c2, c3) in the sorted 4/3/2-gram keys, with confidence c(h,w)/c(h)
    ctx = (c1, c2, c3)
    for k in (4, 3, 2):
        h = np.uint64(0)
        for x in ctx[-(k - 1):]:
            h = (h << B) | np.uint64(x)
        table = counts.ngram[k]
        lo, hi = np.searchsorted(table.keys, h << B), np.searchsorted(table.keys, (h + np.uint64(1)) << B)
        if hi <= lo:
            continue
        cnt = table.counts[lo:hi].copy()
        words = table.keys[lo:hi] & LOW
        total = cnt.sum()
        if total < min_ctx:
            continue
        cnt[(words == UNK) | (words == EOS) | np.isin(words, list(SPECIAL_IDS))] = 0
        j = int(np.argmax(cnt))
        return int(words[j]), float(cnt[j] / total)
    return EOS, 0.0


@lru_cache(maxsize=128)
def next_dist(lm_name, ctx):
    """P(w | last 3 ids) for every id in TARGETS, under the selected LM (cached for the keystrokes of a word)."""
    p = LMS[lm_name].prob(np.tile(np.array(ctx, dtype=np.int64), (len(TARGETS), 1)), TARGETS).astype(np.float32)
    p[UNK - 1] = 0
    return p


def context_ids(tokens):
    return tuple(([BOS] * 3 + vocab.encode(tokens))[-3:])


STOP_PUNCT = {",", ".", "!", "?", ";", ":", ")"}


def continuation(seq, tau=TAU_EXT, max_words=MAX_PHRASE_WORDS, punct=True):
    """Greedy continuation after the ids `seq`: the most frequent next word while its confidence is >= tau.
    It stops after a punctuation mark (or before it, when punct=False)."""
    seq, words = list(seq), []
    while len(words) < max_words:
        nxt, conf = top_continuation(*seq[-3:])
        w = ITOS[nxt] if nxt < V else ""
        if conf < tau or nxt in (EOS, UNK) or nxt in SPECIAL_IDS or not (WORD_RE.fullmatch(w) or w in PUNCT_ATTACH):
            break                                     # stop at stray symbols such as - " ( #
        if w in STOP_PUNCT and not punct:
            break
        words.append(w); seq.append(nxt)
        if w in STOP_PUNCT:
            break
    return words


def join_after(words):
    """Text of `words` as it follows a previous word: punctuation sticks to it, other words get a space."""
    return "".join(w if w in PUNCT_ATTACH else " " + w for w in words)


def complete(text, field_text, cfg):
    """Ghost text for `text` (the field up to the caret): the rest of the word + its likely continuation,
    or, after a finished word, the most likely next words."""
    m = re.search(r"[A-Za-z][A-Za-z']*$", text)
    if m:                                                            # a word is being typed
        typed = m.group(0)
        q = typed.lower()
        ctx = context_ids(sentence_tokens(text[:m.start()]))
        p = next_dist(cfg["lm"], ctx)
        E = prefix_ids(q)
        F = fuzzy_prefix_ids(q) if cfg["typo_tolerance"] else np.array([], np.int64)
        cand = np.concatenate([E, F])
        if len(cand) == 0:
            return None
        s = p[cand - 1].astype(np.float64)
        if cfg["cache"]:
            ids = np.array(vocab.encode(tokenize(clean_text(field_text))), dtype=np.int64)
            if len(ids):
                pc = np.bincount(ids, minlength=V)[cand] / len(ids)
                s = (1 - MU) * s + MU * pc
        s[len(E):] *= EPSILON
        best = int(cand[int(np.argmax(s))])
        word = ITOS[best]
        if s.max() <= 0:
            return None
        cont = join_after(continuation(list(ctx) + [best], punct=cfg["punctuation"])) if cfg["phrase"] else ""
        if word == q and not cont:
            return None
        word = match_case(word, typed)
        completion = word + cont + " "
        if word.lower().startswith(q):
            return {"kind": "word", "replace_from": m.start(), "completion": completion, "display": word[len(typed):] + cont}
        return {"kind": "fix", "replace_from": m.start(), "completion": completion, "display": " → " + word + cont}
    if cfg["phrase"] and (text == "" or text[-1].isspace()):           # a word was just finished
        toks = sentence_tokens(text)
        ctx = list(context_ids(toks))
        first, conf = top_continuation(*ctx[-3:])
        if conf < TAU_FIRST or first in (EOS, UNK) or first in SPECIAL_IDS or not (
                WORD_RE.fullmatch(ITOS[first]) or ITOS[first] in PUNCT_ATTACH):
            return None
        if ITOS[first] in PUNCT_ATTACH and not cfg["punctuation"]:
            return None                               # the top-50 word list is used instead (see /complete)
        words = [ITOS[first]] + ([] if ITOS[first] in STOP_PUNCT else continuation(ctx + [first], punct=cfg["punctuation"]))
        if text.strip() == "" or text.rstrip()[-1:] in SENT_END:          # start of a sentence
            words[0] = words[0][:1].upper() + words[0][1:]
        if words[0] in PUNCT_ATTACH:
            # punctuation sticks to the previous word: accepting it removes the space(s) typed before it
            start = len(text.rstrip())
            return {"kind": "phrase", "replace_from": start, "completion": join_after(words) + " ", "display": join_after(words).lstrip()}
        phrase = detokenize(words)
        return {"kind": "phrase", "replace_from": len(text), "completion": phrase + " ", "display": phrase}
    return None


# ----------------------------------------------------------------------------------------------
# Typo correction (tests_better_models.ipynb §1.5 and §6)
# ----------------------------------------------------------------------------------------------
@lru_cache(maxsize=500_000)
def osa_distance(a, b):
    prev2, prev = None, list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        prev2, prev = prev, cur
    return prev[-1]


def deletes(word, max_d):
    out, frontier = {word}, {word}
    for _ in range(max_d):
        frontier = {w[:i] + w[i + 1:] for w in frontier for i in range(len(w))}
        out |= frontier
    return out


class SymSpell:
    def __init__(self, dictionary, max_d=2):
        self.index = defaultdict(list)
        for w in dictionary:
            for d in deletes(w, max_d):
                self.index[d].append(w)

    def lookup(self, token, max_d):
        found = {c for d in deletes(token, max_d) for c in self.index.get(d, ())}
        return [(c, osa_distance(token, c)) for c in found if osa_distance(token, c) <= max_d]


t0 = time.time()
symspell = SymSpell(DICTIONARY, max_d=2)
print(f"  SymSpell index in {time.time() - t0:.0f}s", flush=True)


def is_correctable(token):
    return bool(TOKEN_OK_RE.fullmatch(token)) and not token.isdigit()


def candidates_for(token):
    out = {token: "identity"}
    for norm in NORM_LEX.get(token, {}):
        if norm:
            out.setdefault(norm, "lexicon")
    if WORD_RE.fullmatch(token):
        max_d = 1 if len(token) <= 3 else 2
        found = sorted(symspell.lookup(token, max_d), key=lambda cd: (cd[1], -DICTIONARY[cd[0]]))
        for cand, _ in found[:15]:
            out.setdefault(cand, "spelling")
    return out


@lru_cache(maxsize=300_000)
def char_logprob(word):
    ids = char_vocab.encode(list(" " + word + " "))
    n = CHAR_LM.order
    padded = [BOS] * (n - 1) + ids
    ctx = np.array([padded[j:j + n - 1] for j in range(1, len(ids))])
    return float(np.log(CHAR_LM.prob(ctx, np.array(ids[1:]))).sum())


def char_lp_per_char(word):
    return char_logprob(word) / (len(word) + 1)


SOUNDEX_CODES = {**dict.fromkeys("bfpv", "1"), **dict.fromkeys("cgjkqsxz", "2"), **dict.fromkeys("dt", "3"),
                 "l": "4", **dict.fromkeys("mn", "5"), "r": "6"}


def soundex(word):
    w = re.sub(r"[^a-z]", "", word)
    if not w:
        return ""
    out, last = w[0], SOUNDEX_CODES.get(w[0], "")
    for ch in w[1:]:
        code_ = SOUNDEX_CODES.get(ch, "")
        if code_ and code_ != last:
            out += code_
        if ch not in "hw":
            last = code_
    return (out + "000")[:4]


def lm_token(t):
    if t.startswith("@") and len(t) > 1:
        return "<user>"
    if t.startswith(("http", "www.")):
        return "<url>"
    if NUM_RE.fullmatch(t):
        return "<num>"
    return t


WORD_LM = LMS["kn4"]


def lm_logprob(contexts, targets):
    ctx = np.array([vocab.encode(c) for c in contexts], dtype=np.int64).reshape(len(contexts), 3)
    tgt = np.array(vocab.encode(targets), dtype=np.int64)
    logp = np.log(WORD_LM.prob(ctx, tgt))
    for k in np.nonzero(tgt == UNK)[0]:
        if targets[k] != "<unk>":
            logp[k] += char_logprob(targets[k])
    return logp


FEATURES = ["is_identity", "from_lexicon", "lex_share", "edit_dist", "len_diff", "same_first", "soundex_match",
            "n_words", "token_known", "token_logfreq", "token_char_lp", "cand_known", "cand_logfreq", "cand_char_lp",
            "lm_cand", "lm_right", "lm_total", "lm_gap_identity", "lm_rank"]


def candidate_table(tokens, i):
    """Feature rows of every candidate for tokens[i] (mini_lm.ipynb §5.5)."""
    t = tokens[i]
    lm_toks = [lm_token(x) for x in tokens]
    left = (["<s>"] * 3 + lm_toks[:i])[-3:]
    right = lm_toks[i + 1] if i + 1 < len(tokens) else "</s>"
    lex = NORM_LEX.get(t, Counter())
    lex_total = sum(lex.values()) or 1
    rows, lm_ctx, lm_tgt, lm_row, lm_kind = [], [], [], [], []
    for cand, origin in candidates_for(t).items():
        r, phrase = len(rows), cand.split()
        seq = left + phrase
        for j, w in enumerate(phrase):
            lm_ctx.append(seq[j:j + 3]); lm_tgt.append(w); lm_row.append(r); lm_kind.append(0)
        lm_ctx.append(seq[-3:]); lm_tgt.append(right); lm_row.append(r); lm_kind.append(1)
        rows.append({
            "candidate": cand, "origin": origin,
            "is_identity": int(origin == "identity"), "from_lexicon": int(cand in lex and cand != t),
            "lex_share": lex[cand] / lex_total, "edit_dist": osa_distance(t, cand),
            "len_diff": len(cand) - len(t), "same_first": int(cand[:1] == t[:1]),
            "soundex_match": int(soundex(cand) == soundex(t)), "n_words": len(phrase),
            "token_known": int(t in DICTIONARY), "token_logfreq": math.log1p(train_counts.get(t, 0)),
            "token_char_lp": char_lp_per_char(t),
            "cand_known": int(all(w in DICTIONARY for w in phrase)),
            "cand_logfreq": float(np.mean([math.log1p(train_counts.get(w, 0)) for w in phrase])),
            "cand_char_lp": char_lp_per_char(cand),
        })
    table = pd.DataFrame(rows)
    lm = np.zeros((len(rows), 2))
    np.add.at(lm, (np.array(lm_row), np.array(lm_kind)), lm_logprob(lm_ctx, lm_tgt))
    table["lm_cand"], table["lm_right"] = lm[:, 0], lm[:, 1]
    table["lm_total"] = table["lm_cand"] + table["lm_right"]
    table["lm_gap_identity"] = table["lm_total"] - table.loc[table["is_identity"] == 1, "lm_total"].max()
    table["lm_rank"] = table["lm_total"].rank(ascending=False, method="first")
    return table


def channel_score(table, a=6, b=4, d=6):           # C3 weights from mini_lm.ipynb §5.5
    spelling = (table["origin"] == "spelling").to_numpy()
    return (table["lm_total"].to_numpy() + a * table["is_identity"].to_numpy()
            + b * table["from_lexicon"].to_numpy() - d * table["edit_dist"].to_numpy() * spelling)


def norvig_suggestions(t):
    found = sorted(symspell.lookup(t, 1 if len(t) <= 3 else 2), key=lambda cd: (cd[1], -DICTIONARY[cd[0]]))
    return [c for c, _ in found[:3]]


FREQ_RULE_MAX_COUNT, FREQ_RULE_RATIO = 50, 100


def frequent_neighbour(t):
    """Frequency-ratio rule (heuristic, not validated on the benchmarks): a rare word whose 1-edit neighbour is
    >= 100x more frequent is probably a misspelling of it (teh -> the, becuase -> because, recieved -> received)."""
    cnt = train_counts.get(t, 0)
    if cnt >= FREQ_RULE_MAX_COUNT:
        return None
    nbrs = [(train_counts.get(c, 0), c) for c, d in symspell.lookup(t, 1) if c != t and c not in NORM_LEX]
    if not nbrs:
        return None
    best_cnt, best = max(nbrs)
    return best if best_cnt >= FREQ_RULE_RATIO * (cnt + 1) else None


def correct(left_text, word, right_text, cfg):
    """Suggestions for a finished word, or [] if it should be left alone."""
    t = word.lower()
    # never touch slang, numbers, mentions...: only letter-only words are typo candidates
    if cfg["corrector"] == "off" or not WORD_RE.fullmatch(t) or t in NORM_LEX or len(t) < 2:
        return []
    freq_fix = frequent_neighbour(t) if cfg["corrector"] == "t1+freq" else None
    if t in DICTIONARY and not freq_fix:              # known words are left alone (unless the frequency rule fires)
        return []
    if cfg["corrector"] == "norvig":
        return [match_case(c, word) for c in norvig_suggestions(t)]
    left = sentence_tokens(left_text)[-6:]
    right = tokenize(clean_text(right_text))[:1]
    table = candidate_table(left + [t] + right, len(left))
    if len(table) < 2:
        return []
    if cfg["corrector"] in ("t1", "t1+freq"):
        score = RANKER_LR.predict_proba(table[FEATURES].to_numpy())[:, 1]
        theta = T1_THETA
    else:                                          # "noisy_channel": plain argmax of C3
        score = channel_score(table)
        theta = 0.0
    ident = score[table["is_identity"].to_numpy() == 1].max()
    order = [table["candidate"].iat[k] for k in np.argsort(-score) if table["is_identity"].iat[k] == 0]
    flagged = bool(order) and score[table["is_identity"].to_numpy() == 0].max() - ident > theta
    if freq_fix:
        order = [freq_fix] + [c for c in order if c != freq_fix]
        flagged = True
    if not flagged:
        return []
    return [match_case(c, word) for c in order[:3]]


# ----------------------------------------------------------------------------------------------
# Masked alternatives (tests_better_models.ipynb §5.4 / §5.7) and continuation (mini_lm.ipynb §4)
# ----------------------------------------------------------------------------------------------
def kn_masked_logp(model, left, right):
    n, T = model.order, len(TARGETS)
    left = ([BOS] * (n - 1) + list(left))[-(n - 1):]
    cols = [np.full(T, x, np.int64) for x in left]
    score = np.log(model.prob(np.stack(cols, 1), TARGETS))
    cols.append(TARGETS)
    for r in list(right)[:n - 1]:
        score += np.log(model.prob(np.stack(cols[-(n - 1):], 1), np.full(T, r, np.int64)))
        cols.append(np.full(T, r, np.int64))
    return score


MLM = {}


def load_mlm():
    """Bag-of-context model of M1 (W = 20), loaded on first use if models/mlm_cooc_w20.npz exists."""
    if MLM or not os.path.exists(path("models", "mlm_cooc_w20.npz")):
        return MLM
    import scipy.sparse as sp
    ids = [i for s in train_text for i in vocab.encode(s.split()) + [EOS]]
    unigram = np.bincount(np.array(ids, dtype=np.int64), minlength=V)
    by_freq = [i for i in np.argsort(-unigram) if i not in (BOS, UNK)]
    ctx_ids = np.array(by_freq[:10_000])
    ctx_index = np.full(V, -1, np.int64)
    ctx_index[ctx_ids] = np.arange(len(ctx_ids))
    C = sp.load_npz(path("models", "mlm_cooc_w20.npz"))
    alpha = 0.1                                     # alpha and lambda chosen on validation at W = 20 (M1 sweep)
    L = C.astype(np.float32)
    L.data = np.log1p(L.data / alpha)
    MLM.update(Lt=L.T.tocsr(), ctx_index=ctx_index, n_ctx=len(ctx_ids), lam=0.1,
               log_norm=np.log(np.asarray(C.sum(axis=1)).ravel() + alpha * len(ctx_ids))[1:].astype(np.float32))
    return MLM


def alternatives(left_text, word, right_text, cfg, k=5, W=20):
    left_all = tokenize(clean_text(left_text))
    right_all = tokenize(clean_text(right_text))
    left = sentence_tokens(left_text)
    end = next((i + 1 for i, t in enumerate(right_all) if t in SENT_END), len(right_all))
    score = kn_masked_logp(LMS["kn4"], vocab.encode(left), vocab.encode(right_all[:end]) + [EOS])
    if cfg.get("masked") == "kn+nb" and load_mlm():
        import scipy.sparse as sp
        S = np.argpartition(-score, 500)[:500]
        ctx = MLM["ctx_index"][np.array(vocab.encode(left_all[-W:] + right_all[:W]), dtype=np.int64)]
        ctx = ctx[ctx >= 0]
        x = sp.csr_matrix((np.ones(len(ctx), np.float32), (np.zeros(len(ctx), int), ctx)), shape=(1, MLM["n_ctx"]))
        ll = (x @ MLM["Lt"]).toarray()[0, 1:] - len(ctx) * MLM["log_norm"]
        combined = np.full_like(score, -np.inf)
        combined[S] = score[S] + MLM["lam"] * ll[S]
        score = combined
    out = []
    for c in np.argsort(-score):
        w = ITOS[c + 1]
        if c + 1 > UNK and c + 1 not in SPECIAL_IDS and WORD_RE.fullmatch(w) and w != word.lower():
            out.append(match_case(w, word))
        if len(out) == k:
            break
    return out


def continue_text(text, cfg, max_tokens=5, temperature=0.5, top_k=10, seed=None):
    rng = np.random.default_rng(seed)
    toks = sentence_tokens(text)
    out = []
    for _ in range(max_tokens):
        p = next_dist(cfg["lm"], context_ids(toks + out)).astype(np.float64).copy()
        p[[i - 1 for i in SPECIAL_IDS]] = 0
        cutoff = np.partition(p, -top_k)[-top_k]
        p = np.where(p >= cutoff, p, 0) ** (1 / temperature)
        nxt = int(rng.choice(TARGETS, p=p / p.sum()))
        if nxt == EOS:
            break
        out.append(ITOS[nxt])
        if out[-1] in SENT_END:
            break
    s = detokenize(out)
    if s and text and not text[-1].isspace() and out[0] not in PUNCT_ATTACH:
        s = " " + s
    return s


# ----------------------------------------------------------------------------------------------
# HTTP API
# ----------------------------------------------------------------------------------------------
app = Flask(__name__)
CORS(app)


def config_of(body):
    cfg = dict(DEFAULT_CONFIG)
    cfg.update({k: v for k, v in (body.get("config") or {}).items() if k in DEFAULT_CONFIG})
    if cfg["lm"] not in LMS:
        cfg["lm"] = DEFAULT_CONFIG["lm"]
    return cfg


@app.get("/health")
def health():
    return jsonify({"ok": True, "lms": list(LMS), "correctors": ["t1+freq", "t1", "noisy_channel", "norvig", "off"],
                    "masked": ["kn", "kn+nb"] if os.path.exists(path("models", "mlm_cooc_w20.npz")) else ["kn"],
                    "defaults": DEFAULT_CONFIG})


def next_words(context_text, field_text, cfg, k=50):
    """The k most likely next words (letters only) after `context_text`, for instant prefix matching in the browser."""
    p = next_dist(cfg["lm"], context_ids(sentence_tokens(context_text))).astype(np.float64)
    if cfg["cache"]:
        ids = np.array(vocab.encode(tokenize(clean_text(field_text))), dtype=np.int64)
        if len(ids):
            p = (1 - MU) * p + MU * np.bincount(ids, minlength=V)[1:] / len(ids)
    ctx = list(context_ids(sentence_tokens(context_text)))
    out = []
    for c in np.argsort(-p)[:2000]:
        w = ITOS[c + 1]
        if c + 1 > UNK and WORD_RE.fullmatch(w):
            out.append([w, join_after(continuation(ctx + [c + 1], punct=cfg["punctuation"])) if cfg["phrase"] else ""])
            if len(out) == k:
                break
    return out


@app.post("/complete")
def api_complete():
    body = request.get_json(force=True)
    cfg = config_of(body)
    text = body.get("text", "")
    field_text = body.get("field_text", text)
    out = complete(text, field_text, cfg) or {"kind": None}
    m = re.search(r"[A-Za-z][A-Za-z']*$", text)
    ctx_text = text[:m.start()] if m else text
    out["context_len"] = len(ctx_text)                  # the list below is for the word starting at this offset
    out["next_words"] = next_words(ctx_text, field_text, cfg)
    at_boundary = not m and (text == "" or text[-1].isspace())
    if at_boundary and out["kind"] is None and out["next_words"]:
        # after a space, always suggest something: the best of the top-50 next words + its continuation
        prev = (sentence_tokens(text) or [""])[-1]
        w, cont = next((e for e in out["next_words"] if e[0] != prev), out["next_words"][0])   # no "hello hello"
        if text.strip() == "" or text.rstrip()[-1:] in SENT_END:
            w = w[:1].upper() + w[1:]
        out.update(kind="phrase", replace_from=len(text), completion=w + cont + " ", display=w + cont)
    return jsonify(out)


@app.post("/correct")
def api_correct():
    body = request.get_json(force=True)
    text, ws, we = body.get("text", ""), int(body["word_start"]), int(body["word_end"])
    return jsonify({"suggestions": correct(text[:ws], text[ws:we], text[we:], config_of(body))})


def completions(text, field_text, cfg, k=300):
    """Every vocabulary word starting with the letters being typed, ranked by the LM for this context."""
    m = re.search(r"[A-Za-z][A-Za-z']*$", text)
    q = m.group(0).lower() if m else ""
    p = next_dist(cfg["lm"], context_ids(sentence_tokens(text[:m.start()] if m else text))).astype(np.float64)
    if cfg["cache"]:
        ids = np.array(vocab.encode(tokenize(clean_text(field_text))), dtype=np.int64)
        if len(ids):
            p = (1 - MU) * p + MU * np.bincount(ids, minlength=V)[1:] / len(ids)
    cand = prefix_ids(q) if q else np.arange(3, V)
    cand = cand[cand > UNK]
    out = []
    for c in cand[np.argsort(-p[cand - 1])]:
        w = ITOS[c]
        if WORD_RE.fullmatch(w) and w != q:          # the typed letters themselves are not a suggestion
            out.append(w)
            if len(out) == k:
                break
    return {"prefix": q, "words": out}


@app.post("/completions")
def api_completions():
    body = request.get_json(force=True)
    text = body.get("text", "")
    k = max(1, min(int(body.get("k", 300)), 1000))
    return jsonify(completions(text, body.get("field_text", text), config_of(body), k=k))


@app.post("/alternatives")
def api_alternatives():
    body = request.get_json(force=True)
    k = max(1, min(int(body.get("k", 5)), 500))
    return jsonify({"words": alternatives(body.get("left", ""), body.get("word", ""), body.get("right", ""), config_of(body), k=k)})


@app.post("/continue")
def api_continue():
    body = request.get_json(force=True)
    return jsonify({"completion": continue_text(body.get("text", ""), config_of(body))})


if __name__ == "__main__":
    t0 = time.time()
    if load_mlm():
        print(f"  M1 context bag (W = 20) in {time.time() - t0:.0f}s", flush=True)
    print(f"ready in {time.time() - t_start:.0f}s on http://localhost:{PORT}", flush=True)
    app.run(host="127.0.0.1", port=PORT, threaded=False)
