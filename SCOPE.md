# Scope: Gaming Filings Event Classifier

Written by the group before building. Nobody signs it off, so we checked it against the constraints in the Final Project handout.

## Team
Ana Corsi (`anamatiascorsi`), Oleg Shukhov (`OlegShukhovHumber`), Gerardo Galicia (`TODO`), Aditya Sharma (`adityalochan`). Capstone project: competitive-intelligence platform for a digital lottery and gaming technology company (Winter 2027). Who owned what is listed in the README.

## Problem and user
"Our business teams follow dozens of competitors, and every week they publish contracts, executive changes, acquisitions and results. Today an analyst reads the press releases one by one and sorts them by hand into a spreadsheet, so news is missed or found late." The user is the competitive-intelligence analyst. The output is the event type of each announcement, which the platform will count and summarize per competitor.

## Decision it supports
Which announcements an analyst reads first and which go into the weekly competitor summary. A missed contract or leadership change means the business team reacts late to a competitor's move; a false alarm costs a few minutes of reading.

## Task and target
Classify the text of one press release into one of five labels: **earnings, partnership_contract, leadership, m_and_a, other**. The label is not typed by us: it comes from the Item code the company itself files on its SEC 8-K form (2.02 → earnings, 1.01 → partnership_contract, 5.02 → leadership, 2.01 → m_and_a, 7.01/8.01 → other). The first listed Item that is in this map decides the label.

## Data
SEC EDGAR 8-K filings and their attached press releases (EX-99.x) from 12 US-listed gaming, lottery and digital-gaming companies. Public data, free to use; the SEC asks for a User-Agent with a contact and under 10 requests per second, which our script follows. `python -m filings.data` downloads, caches and cleans everything with no manual step. At prediction time only the text is known; the Item codes are excluded and "Item x.xx" is stripped from the text so the answer cannot leak. Contact names, emails and phone numbers are removed; executive names in the news are public business information. Details are in [DATA.md](DATA.md).

**Opened and checked (2026-12-05):** 893 rows, 8 columns, filed 2014-04-24 to 2026-11-17. Labels: earnings 383, other 287, partnership_contract 123, leadership 83, m_and_a 17. First rows:

| company | filing_date | items | label | n_chars |
|---|---|---|---|---|
| PENN Entertainment | 2014-04-24 | 2.02,9.01 | earnings | 4000 |
| Churchill Downs | 2014-05-13 | 8.01,9.01 | other | 4000 |
| Churchill Downs | 2014-05-28 | 8.01,9.01 | other | 4000 |

## Success
**Measure:** macro-F1 on a time-ordered split (oldest filings train, newest ~20% test, test scored once), because the classes are unequal. **Baselines:** always "earnings", and a keyword rule (revenue → earnings, appoint → leadership, agreement → partnership_contract, acquire → m_and_a). **Worth continuing:** the best model beats the keyword rule by at least 0.10 macro-F1, with no class except m_and_a below 0.5 F1, because the platform's counts are only useful if each event type is reliable. **Not feasible:** no model beats the keyword rule by more than its seed spread; then the sponsor should use rules.

## Deployment
A Gradio app on a public Hugging Face Space, since all data is public. An analyst pastes a press release and sees the label with a confidence for each class; empty or too-short text gets a clear message.

## Risks

| Risk | Fallback |
|------|----------|
| m_and_a has only 17 rows, so its F1 is unreliable | Report it separately with its count; merge into "other" if it has no test rows |
| "other" (7.01/8.01) mixes many topics, and some earnings news is filed as 7.01 | Error analysis on the worst cases; report as a label limit |
| A pretrained model is too slow on the free CPU Space (over 5 s per input) | Use the smaller embedding model or LinearSVC instead of zero-shot |
| Contact details survive the regex cleaning | Tests for emails and phone numbers; widen the patterns |

## Out of scope
LLM summaries, entity extraction and sentiment; forecasting; news sites, app stores and non-US filings; live data feeds, dashboards and APIs; large fine-tuning; non-English text; any sponsor data.

## Capstone link
This tests the first step of our capstone sponsor's competitive-intelligence platform: if announcements cannot be labelled automatically, the counts and summaries built on them cannot work. **Coverage limit:** 8-Ks are filed only by US-listed companies, and the sponsor's largest lottery competitors are not US-listed, so they are not in the data. We use the closest US-listed lottery, gaming-technology and digital-gaming companies instead. The task tests whether event types can be read from press-release text, which does not depend on which company is speaking. Covering the real competitors needs other sources (news, company websites, non-US filings), which we leave to the capstone.
