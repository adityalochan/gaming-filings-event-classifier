---
title: Gaming 8-K Event Classifier
emoji: 🎰
colorFrom: indigo
colorTo: green
sdk: gradio
sdk_version: 6.31.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Suggests the event type of a gaming company 8-K release
---

# gaming-filings-event-classifier

Feasibility prototype: classifies gaming-industry SEC 8-K press releases into earnings, partnership/contract, leadership, M&A and other, comparing a keyword rule, TF-IDF and a pretrained Hugging Face model, with a Gradio demo on Hugging Face Spaces.

## Set up the environment

You need [conda](https://docs.conda.io/) (Anaconda or Miniconda). From the repository folder:

```bash
conda env create -f environment.yml
conda activate gaming-filings
```

This creates one environment, `gaming-filings`, with Python 3.12 and the pinned packages in `requirements.txt` (scikit-learn, PyTorch, Hugging Face Transformers, sentence-transformers, Gradio) plus the tools in `requirements-dev.txt` (pytest, ruff, ipykernel).

Check that it works:

```bash
python -c "import torch, transformers, sentence_transformers, sklearn, gradio; print('ok')"
python -m ruff format --check .
python -m ruff check .
```

**If `requirements.txt` changes** after you created the environment, update it with:

```bash
conda env update -f environment.yml --prune
```

**To start again from scratch:**

```bash
conda deactivate
conda env remove -n gaming-filings
conda env create -f environment.yml
```

**Notebooks.** To use the environment in VS Code or Jupyter, pick the `gaming-filings` kernel. If it is not listed, run `python -m ipykernel install --user --name gaming-filings`.

**Adding a package.** Add it to `requirements.txt` with an exact version (`name==x.y.z`), run `conda env update -f environment.yml --prune`, and include the change in your pull request so everyone stays on the same versions.
