# Mini Language Model

A small self-supervised language model built with **classical machine learning only (no neural networks)**. It does:

- short text generation
- word autocomplete and next-word suggestion
- typo and slang correction

Everything is in [`mini_lm.ipynb`](mini_lm.ipynb). There is an HTML export at [`outputs/mini_lm.html`](outputs/mini_lm.html). Design decisions, results and training times are in [`PROJECT_LOG.md`](PROJECT_LOG.md).

## Tasks

- [ ] **Optimize**: make training and lookup faster and use less memory.
- [ ] **Better data**: get more data, and cleaner data.
- [ ] **Better model**: improve generation, autocomplete and correction quality.
- [ ] **Inference**: add a simple way to use the trained models outside the notebook.
- [ ] **Implementations**: use the model in a real app, for example a Chrome extension or a keyboard app.
