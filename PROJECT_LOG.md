# Project Log: Mini Language Model without Neural Networks

**Author:** Nox
**Date:** 2026-12-08 (experiments added 2026-12-10)
**Notebooks:** `mini_lm.ipynb`, `tests_better_models.ipynb`, `tests_autocomplete.ipynb` (HTML exports in `outputs/`)

The goal is a small self-supervised language model that does text generation, autocomplete / next-word suggestion and typo + slang correction, using **classical machine learning only (no neural networks)**.

---

## 1. Change log

| Commit | Change |
|---|---|
| `38bf024` | **Steps 1–2.** Data loading (Wikipedia, tweets, Reddit, 1.5M words each), preprocessing pipeline, train/val/test split, text analysis (Section 3) |
| `af2fb41` | **Step 3.** Language models (Section 4): MLE, Laplace/add-k, Stupid Backoff, Kneser-Ney 2–4-gram, character 6-gram Markov chain, Naive Bayes / Logistic Regression next-word classifiers |
| `b95d9bf` | Training-time logging (`models/train_times.json`, `outputs/train_times.csv`) |
| `c1b8dbd` | **Step 4.** Section 4 results discussion; correction models (Section 5): lexicon, Norvig, SymSpell, noisy channel, LR/RF/GB rankers, CRF detector |
| `9db6034` | **Step 5.** Final evaluation (Section 6) with external benchmarks, limitations (Section 7), conclusion |
| `733a370` | Experiment notebooks: **H1** hybrid normalizer and **M1** masked LM setup (`tests_better_models.ipynb`), **A1** smart autocomplete (`tests_autocomplete.ipynb`) |
| `02807ed` | **M1** results: context-window sweep from 1 to 30 tokens per side |
| (this commit) | **T1** typo-only corrector; every result table exported to `outputs/results/`; README and log updated |

### Design decisions
- **Data**:
  - WikiText-103, plus TweetEval and `tweet_sentiment_extraction` tweets (Sentiment140 is no longer loadable from the HF Hub), plus Reddit `webis/tldr-17`.
  - The corpus is split **by document**, 80/10/10, stratified by source, to avoid leakage between sets.
- **Preprocessing**:
  - lowercase; mask URLs, mentions and numbers (`<url>`, `<user>`, `<num>`); squash elongations;
  - keep slang, contractions and emojis.
- **Vocabulary**: `MIN_FREQ = 2` gives 54,789 types; rarer words become `<unk>`.
- **Model order**: n-gram models stop at **n = 4**, because 85% of validation 4-grams are unseen.
- **Storage**: n-grams are packed into 64-bit integers in sorted numpy arrays, which makes every model vectorized and memory-light (323 MB for all 4-gram counts).
- **Kneser-Ney**: interpolated KN is implemented by hand, and every model checks that its probabilities sum to 1.
- **Self-supervision for correction**: a corruption generator (keyboard-neighbour typos + abbreviations) creates (noisy → clean) pairs from our own sentences.
- **Lexicon**: the normalization lexicon stores P(normal form | token) **including keeping the token**, so tokens such as `rt` or `n` are not over-corrected.

### Bugs found and fixed
- Tweets contained literal `’` escape sequences → added a decoding step.
- WikiText splits contractions (`it 's`, `do n't`), which created a spurious `s` token → contractions are re-joined.
- The lexicon applied LexNorm's occasional normalizations every time (precision 15%) → added counts of how often each token was kept (precision 90%).
- An empty normalization in LexNorm crashed candidate features → empty candidates are skipped.

---

## 2. Data & text analysis (Section 3)

| | Wikipedia | Tweets | Reddit | All |
|---|---|---|---|---|
| train tokens | 1.19M | 1.50M | 1.40M | 4.09M |
| avg sentence length | 25.4 | 11.8 | 20.1 | 16.7 |
| TTR @1M tokens | 0.048 | 0.061 | 0.035 | – |
| hapax % of types | 43.4 | 63.6 | 42.9 | 55.5 |
| Zipf α | 1.06 | 1.22 | 1.25 | – |
| Heaps β | 0.65 | 0.68 | 0.63 | – |

- Validation n-grams never seen in training: 1-gram 2%, 2-gram 24%, **3-gram 61%, 4-gram 85%, 5-gram 94%**.
- A Wikipedia vocabulary covers only **88.8%** of tweet tokens. The pooled vocabulary covers 97–99% of every source.
- Slang is concentrated in tweets (`u` 950 per million tokens, `lol` 668). Recent slang (`ngl`, `fr`) is almost absent.

---

## 3. Language models (Sections 4 & 6)

**Perplexity** (lower is better):

| Model | Validation | Test | WikiText-103 test | Penn Treebank test |
|---|---|---|---|---|
| 1-gram MLE | 811.2 | 809.9 | 1014.2 | 1192.9 |
| 2-gram MLE | ∞ (16.3% zero-prob) | – | – | – |
| 2-gram Laplace | 1588.1 | 1582.4 | 2195.1 | 4040.4 |
| 2-gram add-k (k=0.003) | 388.2 | 388.6 | 586.7 | 1324.4 |
| 3-gram add-k (k=0.001) | 1856.1 | 1864.9 | 3033.2 | 8589.0 |
| 2-gram Kneser-Ney | 230.9 | 231.1 | 325.2 | 644.1 |
| 3-gram Kneser-Ney | 185.3 | 185.7 | 264.4 | 593.5 |
| **4-gram Kneser-Ney** | **178.6** | **179.1** | **255.5** | **589.3** |

- **Test perplexity of the 4-gram KN per source**: tweets 140.1, Reddit 193.2, Wikipedia 224.6.
- **Character 6-gram KN** (test): 1.91 bits/char (Wikipedia), 2.09 (tweets), 1.92 (Reddit).
- **Reference**: a 5-gram KN on PTB scores 141.2 (Mikolov et al., 2011), but it was trained on PTB with a 10k vocabulary, so it is not comparable with our 589.3.

**Next-word prediction** (accuracy, top-1 / top-5):

| Model | Validation (3k positions) | Test (2k) | Penn Treebank (1k) |
|---|---|---|---|
| Naive Bayes | 13.8 / 26.7 | 14.3 / 28.2 | 4.6 / 12.6 |
| Logistic Regression | 16.4 / 31.1 | 17.4 / 32.1 | 5.2 / 15.3 |
| 3-gram add-k | 17.1 / 31.2 | 19.7 / 33.4 | 8.2 / 15.1 |
| 4-gram Stupid Backoff | 20.3 / 38.3 | 24.2 / 40.6 | 8.2 / 19.7 |
| **4-gram Kneser-Ney** | **21.1 / 40.2** | **24.7 / 41.9** | **8.8 / 21.3** |

**Autocomplete** (top-3 suggestions, 240 test sentences):

| Model | Keystrokes saved: Wikipedia | Tweets | Reddit |
|---|---|---|---|
| 1-gram (frequency only) | 39.6% | 35.9% | 38.1% |
| 4-gram Stupid Backoff | 50.1% | 45.1% | 46.7% |
| **4-gram Kneser-Ney** | **50.9%** | **45.6%** | **48.0%** |

---

## 4. Correction / normalization (Sections 5 & 6)

**Candidate recall** (the right answer is among the candidates): 94.0% on synthetic data, 85.8% on LexNorm dev.

| System | Synthetic test ERR | LexNorm 2015 test P / R / F1 | LexNorm 2015 test ERR |
|---|---|---|---|
| C1 Lexicon | 10.0 | 92.5 / 74.3 / **82.4** | **68.3** |
| C2 Norvig | 16.8 | 49.9 / 79.0 / 61.2 | −0.3 |
| C3 Noisy channel + 4-gram KN | **52.7** | 60.8 / 40.1 / 48.4 | 14.3 |
| C4 Logistic Regression ranker | 49.1 | 70.0 / 49.1 / 57.7 | 28.0 |
| C4 Random Forest ranker | 25.5 | 42.5 / 50.8 / 46.3 | −18.1 |
| C4 Gradient Boosting ranker | 28.2 | 43.5 / 56.1 / 49.0 | −16.6 |
| C5 CRF detector + GB ranker | 10.3 | 88.8 / 71.7 / 79.4 | 62.7 |

- **CRF detection** on the LexNorm 2015 test: NORM precision 0.95, recall 0.77, F1 0.85.
- **Reference**: W-NUT 2015 second-place constrained system: 81.75 F1 (Min & Mott, 2015). Our setting is closer to the unconstrained track.

**Isolated-word spelling benchmarks** (Mitton corpora), top-1 / top-5 accuracy:

| System | Birkbeck (5,000) | Wikipedia (2,438) | Aspell (514) |
|---|---|---|---|
| C2 Norvig | 31.6 / – | 68.0 / – | 45.1 / – |
| C3 Noisy channel | 32.0 / 44.4 | 68.0 / 80.6 | 46.9 / 62.6 |
| C4 Logistic Regression | 31.8 / 43.8 | 61.1 / 78.5 | 43.0 / 59.5 |
| C4 Random Forest | 23.6 / 45.4 | 41.3 / 81.1 | 31.9 / 63.2 |
| C4 Gradient Boosting | 25.7 / 46.0 | 47.2 / 81.6 | 37.0 / 64.0 |
| *candidate recall (upper bound)* | *49.4* | *83.1* | *67.3* |

---

## 5. Training times

Machine: Intel64 Family 6 Model 165, 16 logical cores, Python 3.11.9.

| Model / step | Time |
|---|---|
| Next-word Logistic Regression (400k examples, 1,000 classes) | 121.9 s |
| Ranker training table (synthetic corruption + features) | 53.9 s |
| Random Forest ranker | 45.5 s |
| Noisy channel grid search (288 points) | 15.0 s |
| Next-word Naive Bayes | 11.0 s |
| Character n-gram counts (orders 1–6, 10.1M chars) | 9.6 s |
| Word n-gram counts (orders 1–4, 4.3M tokens) | 5.4 s |
| CRF detector | 4.6 s |
| SymSpell index | 4.4 s |
| Gradient Boosting ranker | 2.8 s |
| Logistic Regression ranker | 1.0 s |
| Kneser-Ney discount estimation (2/3/4-gram) | < 0.1 s |
| **Total** | **≈ 4.6 min** |

---

## 6. Key findings

1. **Smoothing matters most.** Kneser-Ney beats Laplace by about 9× in perplexity (179 vs 1,582). Even tuned add-k gets worse as the order grows.
2. **Counting beats classifiers for next-word prediction.** It is also ~23× cheaper to train (5.4 s vs 122 s).
3. **Domain shift is the biggest weakness.** Perplexity is 3.3× worse on Penn Treebank.
4. **Autocomplete saves about half of all keystrokes** with only 3 suggestions.
5. **There is no single best normalizer.**
   - The models trained on synthetic typos excel at typos but transfer poorly to real tweets.
   - The models trained on LexNorm excel at slang but ignore typos.
   - Detection (CRF) is the key to precision on real data.
6. **Candidate generation caps spelling correction.** Only 49% of Birkbeck misspellings are within 2 edits.

## 7. Experiments (`tests_better_models.ipynb`, `tests_autocomplete.ipynb`)

Rules: no retraining of existing models; every choice made on validation data; the test sets read once.

**H1, hybrid normalizer** (lexicon for slang, noisy channel with margin θ = 4 for unknown words):

| System | synthetic test ERR | LexNorm 2015 test ERR | LexNorm F1 | mean ERR |
|---|---|---|---|---|
| **H1 Hybrid router** | **52.9** | 67.2 | **82.47** | **60.1** |
| C1 Lexicon | 10.0 | **68.3** | 82.40 | 39.1 |
| C3 Noisy channel | 52.7 | 14.3 | 48.4 | 33.5 |

- Combining the two specialists removes the trade-off: +21 points of mean ERR, with no training.
- The CRF never flags a token outside the lexicon, so it adds nothing on top of it.

**Design decision (2026-12-10): slang is not corrected.** `u`, `idk`, `lol` are a style, not errors. Only typos are fixed.

**T1, typo-only corrector** (LR ranker, margin θ = 0.3, unknown words only). Test results, with slang counted as correct:

| System | synthetic test ERR (precision) | LexNorm test ERR | wrong changes per 1,000 tokens (synthetic / tweets) |
|---|---|---|---|
| **T1** | **41.9 (94.2%)** | **+3.6** | **1.0 / 1.3** |
| C3 Noisy channel | 28.9 (62.2%) | −287.8 | 17.1 / 58.4 |
| C4 Logistic Regression | 28.1 (63.2%) | −300.7 | 14.9 / 61.6 |

- Every earlier system expands slang, so on real tweets it now makes the text worse. T1 is the only one that helps in both settings, at the cost of recall (45% of synthetic typos fixed).

**M1, masked language model without neural networks** (bidirectional KN chain rule + Naive Bayes bag of co-occurrences, window W tokens per side, 1,050 test positions):

| W | masked word: perplexity / top-1 | next word (left-only): perplexity / top-1 |
|---|---|---|
| 3 (KN only) | 79.5 / 35.3% | 265.0 / 17.6% |
| 20 (KN + NB) | 74.6 / 36.0% | 246.4 / 17.8% |
| 30 (KN + NB) | 74.4 / 36.5% | 242.1 / 18.3% |

- Seeing both sides doubles top-1 accuracy, with the same counts.
- The long window lowers perplexity by 6–7% but barely changes accuracy. The bag of words alone degrades as W grows (19.1% → 5.8% top-1).
- Co-occurrence counts for W = 20: 17 s, 14.0M pairs.

**A1, smart autocomplete** (typing simulation on 120 test documents, 4,932 words, top-3 suggestions):

| System | keystrokes saved (clean) | keystrokes saved (15% typos) | words fixed by hand |
|---|---|---|---|
| baseline: 4-gram KN | 49.0% | 40.8% | 3.65% |
| + cache model (μ = 0.1) | 49.5% | 41.3% | 3.61% |
| + typo-tolerant prefixes (ε = 0.003) | 49.2% | 46.8% | 1.09% |
| **+ phrase completion (τ = 0.25)** | **50.1%** | **47.7%** | 1.09% |

- Typo tolerance is the big win: savings with typos +5.5 points, and 70% fewer words fixed by hand.
- Ranking by expected keystrokes saved did not help.

## 8. Open items
- Cell 6.9 of `mini_lm.ipynb` has still not been executed (not enough memory for a full re-run). Its tables were instead extracted from the saved cell outputs into `outputs/results/*.csv`, at the displayed precision.
- Browser extension (`extension/`): the models are switchable from its popup. Default corrector = T1 + a frequency-ratio rule (heuristic, not evaluated on the benchmarks).
- Longer context for autocomplete: M1 showed only −7% perplexity at W = 20. Options to try next: plug the M1 context bag into autocomplete, a cross-page cache, distance-aware trigger pairs, a topic model (LSA/LDA), more data with pruning.
- Possible future work: a hybrid normalizer (CRF for slang + synthetic-trained ranker for out-of-dictionary typos), with **its own validation-based tuning** (not on the test sets).

## References
- Brants et al. (2007). Large Language Models in Machine Translation (Stupid Backoff).
- Kneser & Ney (1995). Improved backing-off for m-gram language modeling.
- Mikolov et al. (2011). Empirical evaluation and combination of advanced language modeling techniques.
- Merity et al. (2016). Pointer Sentinel Mixture Models (WikiText-103).
- Marcus et al. (1993). Building a large annotated corpus of English: the Penn Treebank.
- Baldwin et al. (2015). Shared Tasks of the 2015 Workshop on Noisy User-generated Text (LexNorm 2015).
- Min & Mott (2015). W-NUT 2015 lexical normalization system.
- Norvig, P. How to Write a Spelling Corrector.
- Mitton, R. Birkbeck spelling error corpus (Birkbeck, Wikipedia and Aspell misspelling lists).
