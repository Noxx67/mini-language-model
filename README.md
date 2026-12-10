# Mini Language Model

A small self-supervised language model built with **classical machine learning only (no neural networks)**. It does:

- short text generation
- word and phrase autocomplete, and next-word suggestion
- typo correction (slang such as `u`, `idk`, `lol` is a style and is left as typed)

## Notebooks

| Notebook | Content | HTML export |
|---|---|---|
| [`mini_lm.ipynb`](mini_lm.ipynb) | the full pipeline: data, preprocessing, text analysis, language models, correction models, evaluation, limitations | [`outputs/mini_lm.html`](outputs/mini_lm.html) |
| [`tests_better_models.ipynb`](tests_better_models.ipynb) | experiments: **H1** hybrid normalizer, **M1** masked ("BERT-style") language model with a context window of up to 30 tokens, **T1** typo-only corrector | [`outputs/tests_better_models.html`](outputs/tests_better_models.html) |
| [`tests_autocomplete.ipynb`](tests_autocomplete.ipynb) | experiment **A1**: typo-tolerant autocomplete, phrase completion, cache model | [`outputs/tests_autocomplete.html`](outputs/tests_autocomplete.html) |

Design decisions, results and training times are in [`PROJECT_LOG.md`](PROJECT_LOG.md). Every result table is in [`outputs/results/`](outputs/results).

`data/` and `models/` are not in the repository. Running `mini_lm.ipynb` downloads the data and trains every model (≈ 5 minutes on a CPU).

## Tasks

- [ ] **Optimize**: make training and lookup faster and use less memory (for example, n-gram pruning).
- [ ] **Better data**: more varied and more recent data (FineWeb-Edu, more Reddit, full Wikipedia articles).
- [x] **Better model**: improve autocomplete and correction quality (experiments H1, M1, A1, T1).
- [ ] **Inference**: add a simple way to use the trained models outside the notebook.
- [ ] **Implementations**: use the model in a real app (Chrome extension in progress).
