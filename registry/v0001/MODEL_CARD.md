# Model card: gaming-filings-event-classifier v0001

## Intended use
Suggests the event type of a press release filed with an SEC 8-K by a gaming
company: earnings, partnership_contract, leadership, m_and_a, other. An analyst pastes the text and gets a label with
a probability for every class, so releases can be sorted and routed faster.
It is a feasibility prototype, not a production system.

## Model
- Type: `tfidf_lr`
- Settings: ngram_range=[1, 2], min_df=2, sublinear_tf=True, C=1.0, class_weight=balanced, max_iter=2000
- Trained on: train + validation
- Saved: 2026-12-10T00:05:51+00:00 (Git commit `6183d41`)
- Model file SHA-256: `4685669f0aa5520c2be25766392581d4c53a019b0762309cd2242729b83d8ef7`
- Libraries: scikit-learn 1.9.1, numpy 2.5.3, joblib 1.6.0, sentence-transformers 6.3.0, torch 2.15.0

## Data
- Source: public SEC EDGAR 8-K filings (exhibit 99 press releases) of 12
  gaming companies, built by `python -m filings.data`; see DATA.md.
- Split: time-ordered (oldest rows train, then validation, newest test), so
  the model never learns from releases newer than the ones it is scored on.
- Data fingerprint (SHA-256 of data/processed/filings.csv):
  `db4639fb5817d6c83aa7d3495639d60d9cfc5d9681ee506515eda068ca5269a5`

## Results
| Measure (validation rows) | Score |
|---|---|
| Macro-F1 (all labels) | 0.637 |
| Macro-F1 without m_and_a | 0.796 |
| F1 earnings | 0.990 |
| F1 partnership_contract | 0.581 |
| F1 leadership | 0.824 |
| F1 m_and_a | 0.000 |
| F1 other | 0.791 |

The test rows were **not scored** for this version. They are scored once, for the chosen model, with `python -m filings.train --final`.

## Limits
- Trained only on public 8-K press releases from 12 US-listed gaming companies.
  Releases from other companies, other countries or other sources (news,
  social media) may be worded differently and classified worse.
- The label comes from the 8-K Item codes the company filed, not from a person
  reading the release. A release filed under several Items gets the first
  matching one, so some labels are debatable.
- m_and_a has only 17 rows in the whole dataset; treat its predictions as
  unreliable. The second macro-F1 leaves it out for this reason.
- It reads at most the first part of a release (the data keeps 4,000
  characters). It does not know the company, the date or the share price.
- It suggests a label for a person to check; it does not decide anything.
