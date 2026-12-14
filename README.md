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

# Gaming Filings Event Classifier

A feasibility prototype for our capstone: it reads a gaming company's SEC 8-K press release and suggests the event it announces: **earnings**, **partnership_contract**, **leadership**, **m_and_a** or **other**. It compares a keyword rule, TF-IDF + logistic regression, MiniLM embeddings and a zero-shot model, and serves the chosen model in a Gradio app.

**Verdict: feasible with conditions.** Test macro-F1 0.638 (0.797 without the rare m_and_a class) for TF-IDF + logistic regression, against 0.553 for a keyword rule on validation. Details, conditions and risks are in [REPORT.md](REPORT.md).

| | Link |
|---|---|
| Live app (Hugging Face Space) | https://huggingface.co/spaces/adityalochan25/gaming-filings-event-classifier |
| Demonstration video | [Gaming filings demo (video)](https://humberital-my.sharepoint.com/:v:/r/personal/n10041441_humber_ca/_layouts/15/stream.aspx?id=%2Fpersonal%2Fn10041441%5Fhumber%5Fca%2FDocuments%2FGaming%20filings%20demo%2Emp4&share=cQoMZh3a7dzWRrMTb7JewiJLEgUCZ8vOYGmJBWk%5F3sigCvEQmw) |
| Technical report | [REPORT.md](REPORT.md) |
| Scope | [SCOPE.md](SCOPE.md) |
| Data card | [DATA.md](DATA.md) |

## Team

| Member | GitHub | Owned parts |
|---|---|---|
| Ana Corsi | `anamatiascorsi` | A: Data. `filings/data.py`, label mapping, cleaning, data fingerprint, `DATA.md` |
| Oleg Shukhov | `OlegShukhovHumber` | B: Models. `configs/base.yaml` (model settings), `filings/features.py`, `models.py`, `train.py`, `evaluate.py`, `reports/results.csv`, `reports/final.json`, error analysis |
| Aditya Sharma | `adityalochan` | C: App and pipeline. `app.py`, `filings/config.py`, `predictor.py`, `registry.py`, `card.py`, `tracking.py`, GitHub Actions, Hugging Face Space, environment files |
| Gerardo Ahuatzin Galicia | `GerardoAhuatzin741` | D: Quality and docs. `tests/test_data.py`, `tests/test_split.py`, `tests/test_models.py`, `tests/data/`, `SCOPE.md`, `REPORT.md`, `README.md`, video editing, fresh-clone check |

## Quick start

```bash
git clone https://github.com/adityalochan/gaming-filings-event-classifier.git
cd gaming-filings-event-classifier
conda env create -f environment.yml
conda activate gaming-filings
cp .env.example .env            # then put your name and email in SEC_USER_AGENT
python app.py                   # opens the app at http://127.0.0.1:7860
```

Use `python app.py`, not `gradio app.py`. The app loads the model version named in `MODEL_VERSION` (default: the latest in `registry/`).

## Reproduce everything

| Step | Command | What it does |
|---|---|---|
| 1. Data (optional) | `python -m filings.data` | Downloads the 8-K press releases from SEC EDGAR into `data/raw/` (a few minutes, needs `SEC_USER_AGENT` in `.env`) and rebuilds `data/processed/filings.csv` and `reports/data_fingerprint.json`. The processed CSV is already committed, so you can skip this. |
| 2. Train | `python -m filings.train` | Splits by time, trains and compares all five approaches, writes `reports/results.csv`, `reports/split.csv`, a row in `reports/runs.csv`, and a new version in `registry/`. The first run downloads the two Hugging Face models; MiniLM and zero-shot take a few minutes on a CPU. |
| 3. Test score | `python -m filings.train --final` | Same as step 2, then scores the chosen model on the test rows **once** and writes `reports/final.json`. It refuses to run again unless you add `--force`. |
| 4. Model card | `python -m filings.card` | Rewrites `MODEL_CARD.md` of the latest version with the test score from `final.json`. |
| 5. Checks | `python -m ruff format --check .`<br>`python -m ruff check .`<br>`python -m pytest` | Formatting, lint and the tests (94 tests; 12 test functions are parametrized). |
| 6. App | `python app.py` | Starts the Gradio page. |

Every setting (seed, split sizes, paths, model settings, app limits) comes from `configs/base.yaml`; personal values come from `.env` (see `.env.example`).

## Repository layout

```
app.py                  Gradio page (uses the package only)
filings/                the package
  config.py             load_config(): configs/base.yaml + .env
  data.py               SEC download, cleaning, labels, fingerprint
  features.py           preparation, time split, keyword lists
  models.py             the five approaches, one interface
  train.py              one command: python -m filings.train
  evaluate.py           macro-F1, per-class F1, confusion matrix
  tracking.py           run log -> reports/runs.csv
  registry.py           registry/v0001, v0002 ... never overwritten
  card.py               model card written from metadata
  predictor.py          input checks and predict()
configs/base.yaml       every setting
data/processed/         the cleaned dataset (raw downloads are not committed)
registry/               model versions: model, metadata, model card
reports/                results.csv, final.json, runs.csv, split.csv, fingerprint
space/requirements.txt  the lighter package list the Space installs (no torch)
tests/                  pytest tests and a 15-row data sample
```

## Tests

`python -m pytest` runs 94 tests with no network access:

- **Data** (`test_data.py`): required columns, the five labels, Item code → label mapping (parametrized), cleaning removes emails, phone numbers, links and "Item x.xx" text (parametrized), no Item code or email in the whole dataset (leakage guards), no duplicate texts, the press release is found by its type and not its file name.
- **Split** (`test_split.py`): no row in two parts, train before validation before test, the same split every run and the same as `reports/split.csv`, time folds never train on the future, the exhibit file name is removed.
- **Models** (`test_models.py`): the keyword rule gets one example per label right (parametrized), the config has every key the code reads, probabilities cover all five labels, are between 0 and 1 and sum to 1 (parametrized over the models), `results.csv` has every model.
- **Input checks, model loading and app** (`test_predictor.py`, `test_predict.py`, `test_registry.py`, `test_card.py`, `test_tracking.py`, `test_app.py`): bad input gets a clear message, a missing version names the available ones, a saved model reloads with the same prediction and a changed file is refused, the model card has the required headings.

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
