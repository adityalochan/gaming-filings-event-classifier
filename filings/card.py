"""Write MODEL_CARD.md for a saved version, from its metadata.json.

    python -m filings.card            # rewrite the card of the latest version
    python -m filings.card v0002      # or of one version

If reports/final.json holds the one-time test score of this same model (same
model name and data fingerprint), the card shows it too.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from filings.config import load_config, resolve
from filings.registry import read_metadata, resolve_version

LIMITS = """\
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
- It suggests a label for a person to check; it does not decide anything."""


def _f1_table(scores: dict, labels: list[str], prefix: str) -> list[str]:
    rows = [
        f"| Macro-F1 (all labels) | {scores[f'{prefix}macro_f1']:.3f} |",
        f"| Macro-F1 without m_and_a | {scores[f'{prefix}macro_f1_secondary']:.3f} |",
    ]
    rows += [
        f"| F1 {label} | {scores[f'{prefix}f1_{label}']:.3f} |" for label in labels
    ]
    return rows


def _flat_test(final: dict) -> dict:
    flat = {
        "test_macro_f1": final["macro_f1"],
        "test_macro_f1_secondary": final["macro_f1_secondary"],
    }
    flat.update({f"test_f1_{k}": v for k, v in final["per_class"].items()})
    return flat


def matching_test_score(meta: dict, final_path: Path | None = None) -> dict | None:
    """reports/final.json if it scored this model on this data, else None."""
    if final_path is None:
        final_path = resolve(load_config()["paths"]["final_json"])
    if not Path(final_path).exists():
        return None
    final = json.loads(Path(final_path).read_text(encoding="utf-8"))
    same_model = final.get("model") == meta.get("model")
    same_data = final.get("data_sha256") == meta.get("data_sha256")
    return final if same_model and same_data else None


def card_text(meta: dict, final: dict | None = None) -> str:
    labels = meta.get("labels", [])
    settings = ", ".join(f"{k}={v}" for k, v in (meta.get("settings") or {}).items())
    libs = ", ".join(f"{k} {v}" for k, v in meta["libraries"].items())

    if meta.get("validation"):
        results = ["| Measure (validation rows) | Score |", "|---|---|"]
        results += _f1_table(meta["validation"], labels, "val_")
    else:
        results = ["No validation scores were saved with this version."]
    if final:
        results += [
            "",
            f"| Measure (test rows, scored once: {final['test_rows']} releases "
            f"from {final['test_dates'][0]} to {final['test_dates'][1]}) | Score |",
            "|---|---|",
        ]
        results += _f1_table(_flat_test(final), labels, "test_")
    else:
        results += [
            "",
            "The test rows were **not scored** for this version. They are scored "
            "once, for the chosen model, with `python -m filings.train --final`.",
        ]
    results = "\n".join(results)

    return f"""# Model card: gaming-filings-event-classifier {meta["version"]}

## Intended use
Suggests the event type of a press release filed with an SEC 8-K by a gaming
company: {", ".join(labels)}. An analyst pastes the text and gets a label with
a probability for every class, so releases can be sorted and routed faster.
It is a feasibility prototype, not a production system.

## Model
- Type: `{meta["model"]}`
- Settings: {settings or "none"}
- Trained on: {meta.get("trained_on", "not recorded")}
- Saved: {meta["created"]} (Git commit `{meta.get("git_commit")}`)
- Model file SHA-256: `{meta["model_sha256"]}`
- Libraries: {libs}

## Data
- Source: public SEC EDGAR 8-K filings (exhibit 99 press releases) of 12
  gaming companies, built by `python -m filings.data`; see DATA.md.
- Split: time-ordered (oldest rows train, then validation, newest test), so
  the model never learns from releases newer than the ones it is scored on.
- Data fingerprint (SHA-256 of data/processed/filings.csv):
  `{meta.get("data_sha256", "not recorded")}`

## Results
{results}

## Limits
{LIMITS}
"""


def write_card(name: str = "latest", root: Path | str | None = None) -> Path:
    """Write MODEL_CARD.md into the version folder and return its path."""
    folder = resolve_version(name, root)
    meta = read_metadata(folder)
    path = folder / "MODEL_CARD.md"
    path.write_text(card_text(meta, matching_test_score(meta)), encoding="utf-8")
    return path


if __name__ == "__main__":
    print(write_card(sys.argv[1] if len(sys.argv) > 1 else "latest"))
