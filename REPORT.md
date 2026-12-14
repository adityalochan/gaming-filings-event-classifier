# Gaming Filings Event Classifier: technical report

AIGC 5005 Final Project · Capstone feasibility prototype · December 2026

## Summary

**Verdict: feasible with conditions.** On 891 public 8-K press releases from 12 US-listed gaming companies, a TF-IDF + logistic regression model labels the event type with a macro-F1 of **0.638 on the held-out test set** (179 releases, June 2024 to November 2026, scored once), against **0.553** for a keyword rule and **0.142** for "always earnings" on validation; without the rare m_and_a class the model reaches **0.797** on test. The conditions are: (1) m_and_a cannot be learned from 17 examples (test F1 0.00) and must get more data or be merged into "other"; (2) partnership_contract is the weakest real class (test F1 0.53) and needs more and cleaner examples; (3) the label taken from the 8-K Item code is wrong for some releases, so a sample must be checked by hand before the capstone relies on the numbers.

## Problem and capstone link

Our capstone sponsor, a digital lottery and gaming technology company, wants a platform that gives its business teams timely competitive intelligence: what competitors announced, counted and summarized per competitor. Today an analyst reads press releases one by one and sorts them by hand, so news is missed or found late.

Every count and summary on that platform depends on one step: reading an announcement and knowing what kind of event it is. If that step fails, nothing built on it works. This prototype tests exactly that step. The user is the competitive-intelligence analyst; the output is one of five labels (earnings, partnership_contract, leadership, m_and_a, other) for each press release, which decides what the analyst reads first and what goes into the weekly competitor summary. A missed contract or leadership change means the business reacts late; a false alarm costs a few minutes of reading.

The question we answer: **does a machine-learning model clearly beat a simple keyword rule at this task?** In SCOPE.md we set "worth continuing" as the best model beating the keyword rule by at least 0.10 macro-F1, with no class except m_and_a below 0.5 F1.

## Data availability and quality

**Source and access.** SEC EDGAR, the free public database of the US Securities and Exchange Commission. `python -m filings.data` reads each company's filing list from `data.sec.gov`, keeps the 8-K forms, downloads the attached press release (the exhibit of type EX-99.x, found by type, not by file name), cleans it and saves `data/processed/filings.csv`. It sends a User-Agent from `.env`, makes 5 requests per second (the SEC limit is 10) and caches every download in `data/raw/`, which is not committed. SEC filings are public information. No sponsor data was used.

**Size.** 893 press releases from 12 companies (Light & Wonder, Churchill Downs, PENN Entertainment, Bally's, Inspired Entertainment, Everi, Accel Entertainment, PlayAGS, Rush Street Interactive, Lottery.com, GAN, DraftKings), filed from 2014-04-24 to 2026-11-17. After removing two texts that appear twice with different labels, 891 rows are modelled, well above the course minimum of 300 for text with a pretrained model. Data fingerprint (SHA-256 of the committed CSV): `db4639fb5817d6c83aa7d3495639d60d9cfc5d9681ee506515eda068ca5269a5`, the same hash stored with the model version.

**Label.** We did not label anything ourselves. The company picks an Item code when it files the 8-K, and we map the first listed Item that is in our table to a label: 2.02 → earnings, 1.01 → partnership_contract, 5.02 → leadership, 2.01 → m_and_a, 7.01 and 8.01 → other. The mapping lives in `configs/base.yaml`. The label is official and consistent, but it describes the filing, not always the press release: a filing with several Items gets only the first one, and "other" is a catch-all. The error analysis below shows that this costs real accuracy.

**Balance.** earnings 383, other 287, partnership_contract 123, leadership 83, m_and_a 17. Because the classes are unequal we score with macro-F1, which weighs every class equally, not with accuracy.

**Quality and leakage.** No missing values in the final file. Exact duplicates are removed. The text is cut at 4,000 characters (the event is stated in the headline and first paragraph). To stop the answer from leaking into the input, the cleaning removes "Item x.xx", "EX-99.x" and the exhibit file name (names such as `q22026earningsrelease.htm` give the label away). Tests check that no "Item x.xx" text and no email address remain in the whole dataset.

**Privacy.** Press releases name executives; this is public business information the companies chose to publish. Contact blocks, emails, phone numbers and web links are removed by regular expressions. A test on the committed data found that **4 releases (GAN 2021–2022, PENN 2018) still contain investor-relations phone numbers** of a company or its IR agency. They are business contact lines, not private data, but they should not be there; the cleaning function now removes them (tested), and the dataset will be rebuilt in the capstone. We did not rebuild it now because the numbers were frozen on 10 December.

**What we could not get.** 8-Ks are filed only by US-listed companies. Several of the sponsor's largest competitors are not US-listed, so they are not in the data. We used the closest US-listed lottery, gaming-technology and online-gaming companies instead. The task (reading the event type from the text) does not depend on which company speaks, but the wording of non-US releases and news articles may differ.

## Approach and why

**Split.** Time-ordered, made once: the oldest 60% of filing dates train (534 rows, 2014-04 to 2022-05), the next 20% validate (178 rows, 2022-05 to 2024-06), the newest 20% test (179 rows, 2024-06 to 2026-11). The cuts are dates, so one filing date is never in two parts. A time split suits the data because the platform will always classify news that is newer than anything it learned from; a random split would let the model learn from the future (for example, a company's 2025 earnings template while scoring its 2024 release). The split is saved in `reports/split.csv`, and a test checks that the code recreates it exactly.

**Features.** Only the cleaned press-release text goes into the models. Excluded: `items` (the label is built from it), `company` and `cik` (the model should learn events, not companies), `filing_date` (used only for the split; the app gets only text), `accession` and `n_chars` (identifiers and a quality check).

**What we compared.** Every model has the same `fit / predict / predict_proba` interface and is scored on the same validation rows.

| Role | Approach |
|---|---|
| Trivial baseline | Always predict the commonest class (earnings) |
| Rule baseline | Keyword rule on the first 300 characters (revenue, quarter → earnings; appoint, chief → leadership; acqui, merger → m_and_a; agreement, contract → partnership_contract; else other) |
| Classical model | TF-IDF words and bigrams + logistic regression (scikit-learn, balanced class weights) |
| Framework model | `sentence-transformers/all-MiniLM-L6-v2` embeddings (Hugging Face, PyTorch) + logistic regression |
| Third approach | Zero-shot NLI with `MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33`, no training; tests whether the sponsor could skip labelling |

**Spread.** The models are deterministic, so different seeds give the same score. Instead we measure the spread on three rolling time folds inside train + validation (fold k trains on blocks 0..k and is scored on block k+1), which also shows how stable each model is across the years.

**Choice.** TF-IDF and MiniLM are effectively tied: TF-IDF is ahead on validation (0.637 vs 0.620), MiniLM on the fold mean (0.640 vs 0.603), and their fold ranges overlap. We chose **TF-IDF + logistic regression** because it is simpler, trains in 1.8 s instead of 13 s, predicts in about 4 ms per release on a laptop CPU and needs no PyTorch on the free Space. The simpler model winning is itself a finding: for headline-driven announcements, word features are enough, and a pretrained encoder does not pay for its size. The choice was fixed in `configs/base.yaml` before the test rows were scored.

## Baseline and final results

Validation (178 rows) and the spread across three time folds, from `reports/results.csv`:

| Approach | Val macro-F1 | Val macro-F1 without m_and_a | Folds mean [min–max] | F1 earnings | F1 partnership | F1 leadership | F1 m_and_a | F1 other |
|---|---|---|---|---|---|---|---|---|
| Always earnings | 0.142 | 0.178 | 0.120 [0.108–0.142] | 0.710 | 0.000 | 0.000 | 0.000 | 0.000 |
| Keyword rule | 0.553 | 0.635 | 0.566 [0.553–0.587] | 0.975 | 0.222 | 0.762 | 0.222 | 0.582 |
| **TF-IDF + LR (chosen)** | **0.637** | **0.796** | 0.603 [0.564–0.637] | 0.990 | 0.581 | 0.824 | 0.000 | 0.791 |
| MiniLM + LR | 0.620 | 0.775 | 0.640 [0.572–0.728] | 0.958 | 0.462 | 0.895 | 0.000 | 0.787 |
| Zero-shot NLI | 0.520 | 0.614 | 0.477 [0.454–0.520] | 0.880 | 0.235 | 0.857 | 0.143 | 0.484 |

**Test score of the chosen model, scored once** (`reports/final.json`; TF-IDF retrained on train + validation, 179 test rows):

| Measure | Test |
|---|---|
| Macro-F1 (all five labels) | **0.638** |
| Macro-F1 without m_and_a | **0.797** |
| F1 earnings / partnership_contract / leadership / m_and_a / other | 0.982 / 0.533 / 0.857 / 0.000 / 0.816 |

Confusion matrix on test (rows = true label, columns = predicted):

| True \ Predicted | earnings | partnership | leadership | m_and_a | other |
|---|---|---|---|---|---|
| earnings (84) | 84 | 0 | 0 | 0 | 0 |
| partnership_contract (22) | 2 | 12 | 1 | 0 | 7 |
| leadership (16) | 0 | 0 | 15 | 0 | 1 |
| m_and_a (4) | 1 | 2 | 1 | 0 | 0 |
| other (53) | 0 | 9 | 2 | 0 | 42 |

**What the numbers mean.** The test score (0.638) is almost the same as validation (0.637), so the model did not get worse on the newest two years. Against our "worth continuing" rule: on all five labels the gain over the keyword rule on validation is **+0.08**, below the 0.10 we asked for, and the fold ranges of the two overlap. Without m_and_a the gain is **+0.16** on validation and **+0.11** on the fold mean, and every remaining class is above 0.5 F1 (partnership_contract just: 0.58 validation, 0.53 test). Earnings and leadership are close to solved; partnership_contract vs other is where the work is. Zero-shot is below the keyword rule, so the sponsor cannot skip labelled data.

**Two findings from the error analysis** (the 10 test errors with the lowest probability for the true label, listed in `reports/final.json`):

1. **Part of the error is in the label, not the model.** In 3 of the 10 worst cases the model reads the release correctly and the 8-K Item disagrees with it: a PENN release titled "Appoints Three New Independent Directors to Board" is labelled partnership_contract because its filing lists Item 1.01 before 5.02, and the model says leadership; a DraftKings third-quarter revenue release is labelled partnership_contract because its filing lists 1.01 before 2.02, and the model says earnings; an Accel "Q3 2024 Operating Results" release is attached to a 2.01 (acquisition) filing, so it is labelled m_and_a, and the model says earnings. One filing can report a deal and another event at the same time, and our rule takes the first listed Item, which is not always the event the attached release is about. The true accuracy of the model is therefore somewhat higher than measured, and the measurement itself is noisy.
2. **Deal vocabulary blurs contracts, other corporate news and acquisitions.** All 4 completed acquisitions in the test set are missed: they are predicted partnership_contract, leadership or earnings, because with only 13 training examples the model has not learned what an acquisition looks like, and acquisition releases use the same words as contracts (agreement, transaction, partner). The same problem runs between partnership_contract and other: 9 of 53 "other" releases are predicted partnership_contract and 7 of 22 contracts are predicted other. The worst cases are financing and asset-sale news (a term-loan commitment letter, a proposed sale of a business unit, a shareholder letter), which talk about agreements without being a commercial contract.

## Deployment

The application is a Gradio page (`app.py`) on a public Hugging Face Space, because all the data is public: https://huggingface.co/spaces/adityalochan25/gaming-filings-event-classifier (free ZeroGPU hardware, since a free account can no longer host a Gradio Space on CPU). An analyst pastes a press release and sees the label with a probability for each of the five classes. Empty text, text shorter than 20 words or longer than 20,000 characters gets a clear message, and a missing or corrupted model gets "The model could not be loaded", never a traceback. Prediction takes about 4 ms per release on a laptop CPU, far below the 5-second limit.

**How a stranger starts it locally:**

```bash
git clone https://github.com/adityalochan/gaming-filings-event-classifier.git
cd gaming-filings-event-classifier
conda env create -f environment.yml && conda activate gaming-filings
python app.py
```

**Which version ships.** Models are saved in `registry/` as versions that are never overwritten (v0001, v0002, ...). Each holds `model.joblib`, `metadata.json` (settings, validation scores, data fingerprint, library versions, Git commit and the SHA-256 of the model file) and a `MODEL_CARD.md` written by code. The app loads the version named in the `MODEL_VERSION` environment variable (default: the latest) and refuses a model file whose hash does not match its metadata. The shipped model is **v0002**, the TF-IDF version retrained on train + validation and scored in `reports/final.json`; its model card shows the test score. v0001 is the same model saved by an earlier run, before the test rows were scored. The Space installs only `space/requirements.txt` (scikit-learn, numpy, pandas, joblib, pyyaml), without PyTorch.

**Reproducibility.** `python -m filings.train --final` retrains every model, rewrites `reports/results.csv`, `reports/split.csv` and `reports/runs.csv`, saves a new registry version and scores the chosen model on test (it refuses to re-score unless `--force` is given). Settings come from `configs/base.yaml` and `.env`; seeds are fixed and versions pinned. GitHub Actions run `ruff format --check`, `ruff check` and `pytest` (94 tests) on every push and pull request.

**What a sponsor needs to host it.** Any machine that runs Python 3.12 with the five packages above, about 3 MB for the model file, and no GPU. In production it would sit behind the data collector as a function call rather than a web page.

## Technical risks that remain

| Risk | Evidence | Likelihood / impact | What we would do in the first three weeks of the capstone |
|---|---|---|---|
| The label (first 8-K Item) does not match the release | 3 of the 10 worst test errors are label problems; "other" mixes many topics | High / High: the scores and the training signal are both noisy | Two team members hand-label the same 200 releases, measure their agreement and the Item label's agreement with them; retrain and re-score on the checked labels |
| m_and_a cannot be learned | 17 rows in total, 4 in test, test F1 0.00 | High / Medium: acquisitions are rare but important to the sponsor | Add more companies and years to reach about 100 acquisition releases; until then, merge m_and_a into other and show a "possible deal" flag from keywords |
| partnership_contract is confused with other | Test F1 0.53; 9 + 7 errors between the two classes | Medium / High: contracts are the sponsor's most watched signal | More labelled contract releases; separate financing and asset sales into their own label; try MiniLM, which was tied, on the larger set |
| The sponsor's main competitors are not in the data | 8-Ks cover only US-listed companies | High / High: the platform must cover them | Collect a small set of their press releases from company websites and news, label 100, and measure how much the score drops on this new source |
| Contact details survive the cleaning | Investor-relations phone numbers in 4 committed releases | Low / Medium: business contacts, but a privacy rule is broken | Rebuild the dataset with the fixed cleaning, add a test over the full data, re-score |
| Wording changes over time | Test (2024–26) equals validation now, but fold scores range from 0.56 to 0.64 | Medium / Medium | Re-score every quarter on the newest releases and retrain when macro-F1 drops by more than 0.05 |

## Plan for the capstone

**What to build next.** Keep the TF-IDF classifier as the first version of the tagging step and build the rest of the platform around it: a collector for new releases, the per-competitor counts and a simple dashboard that links every count to its source. Treat the label as a suggestion that an analyst confirms with one click, so the confirmed labels become clean training data over time.

**What data to ask for.** The list of competitors the sponsor's teams actually follow, and, if the sponsor agrees in writing, a sample of announcements their analysts have already sorted by hand. That sample would tell us how far the 8-K Item labels are from the labels the sponsor really uses. Everything else (news, company websites) is public.

**What would change the verdict.** It becomes **feasible** if, on 200 hand-checked labels, the model beats the keyword rule by at least 0.10 macro-F1 with partnership_contract at 0.70 F1 or better. It becomes **not feasible as stated** if, on press releases from the non-US competitors, the model falls to the level of the keyword rule; the sponsor should then use rules plus human review for those sources.

**One recommendation for the first weeks.** Fix the label before anything else: hand-check 200 releases in week 1. Every other improvement is measured against the label, and today we know the label is wrong for part of the data.

## Team and sources

| Member | GitHub | Owned |
|---|---|---|
| Ana Corsi | `anamatiascorsi` | A: Data. `filings/data.py` (EDGAR download, cache, cleaning, contact removal), label mapping, duplicates, fingerprint, DATA.md |
| Oleg Shukhov | `OlegShukhovHumber` | B: Models. `configs/base.yaml` model settings, `features.py`, `models.py`, `train.py`, `evaluate.py`, results.csv, final.json, error analysis |
| Aditya Sharma | `adityalochan` | C: App and pipeline. `app.py`, `config.py`, `predictor.py`, `registry.py`, `card.py`, `tracking.py`, GitHub Actions, Hugging Face Space, environment files |
| Gerardo Ahuatzin Galicia | `GerardoAhuatzin741` | D: Quality and docs. `tests/test_data.py`, `tests/test_split.py`, `tests/test_models.py` and the test sample, SCOPE.md, REPORT.md, README.md, video editing, fresh-clone check |

**Sources.**

- U.S. Securities and Exchange Commission, EDGAR full-text filings and the submissions API, `https://www.sec.gov/edgar`, retrieved December 2026. SEC filings are public information.
- Pedregosa et al., *Scikit-learn: Machine Learning in Python*, JMLR 12, 2011 (TF-IDF, logistic regression, metrics).
- Reimers and Gurevych, *Sentence-BERT*, EMNLP 2019; model `sentence-transformers/all-MiniLM-L6-v2` from the Hugging Face Hub.
- Laurer et al., zero-shot model `MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33` from the Hugging Face Hub.
- Gradio and Hugging Face Spaces documentation for the app and its deployment.
- Géron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*, O'Reilly (course textbook).
- AI assistant: Claude (Anthropic) was used to draft the team plan, and by Gerardo Ahuatzin Galicia to draft the tests in `tests/test_data.py`, `tests/test_split.py` and `tests/test_models.py`, and drafts of SCOPE.md, REPORT.md and README.md. Aditya Sharma used Claude to help write and review the app and pipeline code (`registry.py`, `tracking.py`, `card.py`, `predictor.py`, `app.py`, the CI workflow and their tests) and the Space deployment. Oleg Shukhov used Claude to help review the model code for errors (`features.py`, `models.py`, `train.py`, `evaluate.py`) and to help choose the training hyperparameters in `configs/base.yaml`. Ana Corsi used Claude to review and simplify the data download and cleaning code (`filings/data.py`), to draft the data card (`DATA.md`) and to check the company CIKs on the SEC website. All numbers were checked against the files in `reports/`, and every member can explain the code they submitted. 
