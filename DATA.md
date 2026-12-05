# Data card: Gaming Filings Event Classifier

## Source and licence
The data comes from SEC EDGAR, the public database of the US Securities and Exchange Commission. We use two parts of it:
 
- the filing list of each company, from `https://data.sec.gov/submissions/CIK##########.json`
- the press release attached to each 8-K filing (the exhibit of type EX-99.x), downloaded from `https://www.sec.gov/Archives/...`
 
We use 12 companies from the gaming and gambling industry. We find each one by its CIK number (the SEC company number), not by its stock ticker, because some of the companies are no longer listed on a stock exchange and a ticker would not find them. The CIKs are in `configs/base.yaml`:
 
| Company | CIK |
|---------|-----|
| Light & Wonder | 750004 |
| Churchill Downs | 20212 |
| Inspired Entertainment | 1615063 |
| Everi | 1318568 |
| PlayAGS | 1593548 |
| DraftKings | 1883685 |
| Lottery.com (SEGG) | 1673481 |
| Rush Street Interactive | 1793659 |
| Bally's | 1747079 |
| GAN | 1799332 |
| PENN Entertainment | 921738 |
| Accel Entertainment | 1698991 |
 
On 2026-12-05 we checked on the SEC website that each of these CIKs has 8-K filings that belong to the right company. We also opened one filing index page and confirmed that the press release is listed there with the type EX-99.1, which is how the script finds it.
 
Delisted companies: some of these companies have stopped filing. For example, the newest filings we found for Everi and PlayAGS are from December 2024 and March 2025. Everi was acquired by another company, and PlayAGS went private. Their older filings are still on EDGAR, so we keep them. SEC filings are public information and free to use. The SEC asks that automated downloads send a User-Agent with a name and contact email, and that we make fewer than 10 requests per second. Our script does both (5 requests per second, and the User-Agent is read from `.env`). Every download is saved in `data/raw/`, so a second run makes no network calls.

## Kind of data
Real public data. No synthetic data and no sponsor data. Nothing was generated or approved by a sponsor.

## Size and columns
Rows: `893` press releases from 12 companies, filed between `2014-04-24` and `2026-11-17`. Columns: 8.
 
Each row is one 8-K press release. The file is `data/processed/filings.csv`.
 
| Column | Meaning | Known at prediction time? | Used? | Reason if not used |
|--------|---------|---------------------------|-------|--------------------|
| cik | SEC company number | Yes | No | Only an identifier. It would let a model learn companies instead of events. |
| company | Company name | Yes | No | The app only receives the press release text, and we want the model to learn the event, not the company. |
| filing_date | Date the 8-K was filed | No (the app has only the text) | Only for the split | Used to order rows in time (oldest = train, newest = test). Never a model input. |
| accession | Unique SEC filing number | Yes | No | Only an identifier. Also used to remove duplicates in a fixed order. |
| items | The 8-K Item codes, for example `2.02,9.01` | No | **No, never** | The label is built from this column. Using it would be leakage (the answer is in the input). |
| label | Our target: earnings, partnership_contract, leadership, m_and_a or other | No (it is what we predict) | Target | |
| n_chars | Number of characters in the cleaned text | Yes | No | Only a quality check. It does not describe the event. |
| text | Cleaned press release text, cut to 4000 characters | Yes | **Yes** | This is the model input. |
 

## Label
The label is not typed by a person. It comes from the Item code that the company itself writes on the 8-K form. Each Item is a standard SEC category, so the company decides the category when it files:
 
| 8-K Item | Label | Meaning |
|----------|-------|---------|
| 2.02 | earnings | Results of operations |
| 1.01 | partnership_contract | Entry into a material agreement |
| 5.02 | leadership | Director or officer change |
| 2.01 | m_and_a | Completed acquisition |
| 7.01, 8.01 | other | Reg FD and other events |
 
An 8-K can list several Items (for example `2.02,9.01`). We go through them in the order they are listed and the first Item that is in the table above gives the label. Items that are not in the table, such as 9.01 (exhibits) and 5.07 (vote results), are skipped. If no Item is in the table, the filing is dropped. The mapping lives in `configs/base.yaml`, not in the code.
 
How reliable is it? The Item code is official, so it is a consistent label and we did not have to label by hand. It is not perfect:
- `other` is a catch-all. A 7.01 release can be about almost anything, and some companies put earnings news under 7.01.
- A filing with two meaningful Items (for example 5.02 and 1.01) gets only one label.
- We did not check the labels by reading the press releases.

## Quality
- **Missing values:** none in the final file. A filing with no press release exhibit, or with a cleaned text shorter than 200 characters, is dropped before it is saved.
- **Duplicates:** exact duplicate texts (compared after lowercasing) are removed and the earliest filing is kept. Near-duplicates, such as the same template with different numbers, can still be there.
- **Text length:** the text is cut at 4000 characters. The event is normally stated in the headline and first paragraph, so the important part is kept. Very long releases lose their end.
- **Class balance:** `{'earnings': 383, 'other': 287, 'partnership_contract': 123, 'leadership': 83, 'm_and_a': 17}`. The earnings class is the largest with 383 samples, while the m_and_a class is the smallest with 17 samples. Because the classes are not equal, we will report macro-F1 and compare with an "always the most common label" baseline, not only accuracy.
- **Things that look odd:**  the `other` class mixes many different topics.
- **Outliers:** none removed. Text length is limited by the 200 and 4000 character limits.
## Bias and privacy
Who is missing: the data covers only 12 US-listed gaming and gambling companies and English text. It does not cover other industries or other countries. Companies that were delisted stop filing, so they have older filings only, and this can change the mix of events across time. Only filings that have a press release exhibit are included, so filings with no press release are not represented.
 
Personal information: press releases name executives, mostly in `leadership` news. This is public business information that the company chose to publish. Private contact details are removed during cleaning: the media and investor contact block, email addresses, phone numbers and web links. This removal uses regular expressions, so it is best-effort and a few cases may remain.
 
We also remove the text "Item x.xx", "EX-99.x" and "FOR IMMEDIATE RELEASE", so that the label cannot be read from the text.

## Fingerprint
SHA-256 of `data/processed/filings.csv`: `<full sha256 from reports/data_fingerprint.json>`
 
The script writes it to `reports/data_fingerprint.json` together with the row count, label counts, company counts and date range. The hash of the training rows used for the final reported results is saved with the model version in `registry/` and in `reports/final.json`.
## Confidentiality statement
Everything in this dataset is public SEC data. The repository does not contain `.env`, access tokens, the raw downloads in `data/raw/` (git-ignored), or any material from the sponsor, and the sponsor's name is not used anywhere. The processed CSV is committed only if it is under 50 MB; otherwise `python -m filings.data` recreates it. The team agreed to these rules in the Final Project Team Plan.