"""Train and compare every model with one command.

    python -m filings.train            # validation results -> reports/results.csv
    python -m filings.train --final    # also score the chosen model on test, once

Steps:
1. load and prepare data/processed/filings.csv, split it by time
2. for every model in configs/base.yaml: train on train, score on validation,
   and measure the spread on rolling time folds inside train + validation
3. write reports/split.csv and reports/results.csv
4. retrain the chosen model (selection.final_model) on train + validation and
   save it as a new registry/ version
5. only with --final: score that model on test and write reports/final.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time

import numpy as np
import pandas as pd

from filings.config import load_config, resolve
from filings.evaluate import confusion, evaluate, flat_row
from filings.features import load_dataset, split_table, time_folds, time_split
from filings.models import build_model


def data_fingerprint(config: dict) -> str:
    """SHA-256 of the processed CSV the run was trained on."""
    return hashlib.sha256(
        resolve(config["paths"]["processed_csv"]).read_bytes()
    ).hexdigest()


def fit_and_score(model, config, train, val):
    """(Re)train ``model`` on ``train`` and score it on ``val``."""
    model.fit(train["text"].tolist(), train["label"].tolist())
    pred = model.predict(val["text"].tolist())
    scores = evaluate(
        val["label"].tolist(),
        pred,
        config["labels"],
        config["evaluation"]["secondary_exclude"],
    )
    return model, pred, scores


def compare_models(config, train, val, folds) -> pd.DataFrame:
    """One row per model: validation scores and the spread across time folds."""
    rows = []
    for name in config["models"]:
        start = time.perf_counter()
        # one instance per model: fit() retrains it from scratch, while cached
        # embeddings / zero-shot scores are reused across the folds
        model = build_model(name, config)
        _, _, val_scores = fit_and_score(model, config, train, val)
        fold_scores = [fit_and_score(model, config, tr, va)[2] for tr, va in folds]
        main = [s["macro_f1"] for s in fold_scores]
        second = [s["macro_f1_secondary"] for s in fold_scores]

        rows.append(
            {
                "model": name,
                **flat_row("val", val_scores),
                "folds_macro_f1_mean": float(np.mean(main)),
                "folds_macro_f1_min": float(np.min(main)),
                "folds_macro_f1_max": float(np.max(main)),
                "folds_macro_f1_secondary_mean": float(np.mean(second)),
                "seconds": round(time.perf_counter() - start, 2),
            }
        )
        print(
            f"  {name:<10} val macro-F1 {val_scores['macro_f1']:.3f}  "
            f"folds {np.mean(main):.3f} [{np.min(main):.3f}-{np.max(main):.3f}]"
        )
    return pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False)


def save_to_registry(model, metadata: dict) -> None:
    """Save the final model with registry.save_version() (role C's module)."""
    try:
        from filings import registry
    except ImportError:
        print("  filings/registry.py is not in this branch yet: model not saved")
        return
    path = registry.save_version(model, metadata)
    print(f"  saved {path}")


def log_to_tracking(settings: dict, fingerprint: str, metrics: dict) -> None:
    """Append the run to reports/runs.csv with tracking.log_run() (role C's module)."""
    try:
        from filings import tracking
    except ImportError:
        print("  filings/tracking.py is not in this branch yet: run not logged")
        return
    tracking.log_run(settings, fingerprint, metrics)


def score_on_test(model, config, test, fingerprint: str) -> dict:
    """The one-time test score: metrics, confusion matrix and the 10 worst errors."""
    labels = config["labels"]
    texts, truth = test["text"].tolist(), test["label"].tolist()
    pred = model.predict(texts)
    proba = model.predict_proba(texts)

    # worst errors: wrong predictions with the lowest probability for the true label
    p_true = proba[np.arange(len(truth)), [labels.index(t) for t in truth]]
    errors = test.assign(pred=pred, p_true=p_true).query("label != pred")
    worst = errors.nsmallest(10, "p_true")

    return {
        "model": config["selection"]["final_model"],
        "trained_on": "train + validation",
        "test_rows": len(test),
        "test_dates": [str(test["date"].min().date()), str(test["date"].max().date())],
        "data_sha256": fingerprint,
        **evaluate(truth, pred, labels, config["evaluation"]["secondary_exclude"]),
        "confusion": confusion(truth, pred, labels),
        "worst_errors": [
            {
                "accession": r.accession,
                "company": r.company,
                "date": str(r.date.date()),
                "label": r.label,
                "pred": r.pred,
                "p_true": round(float(r.p_true), 4),
                "text_start": r.text[:200],
            }
            for r in worst.itertuples()
        ],
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--final", action="store_true", help="score the chosen model on test (once)"
    )
    parser.add_argument(
        "--force", action="store_true", help="overwrite an existing final.json"
    )
    args = parser.parse_args(argv)

    config = load_config()
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    paths = config["paths"]
    fingerprint = data_fingerprint(config)

    df = load_dataset(config)
    train, val, test = time_split(df, config)
    dev = pd.concat([train, val], ignore_index=True)
    folds = time_folds(dev, config["spread"]["n_folds"])
    print(
        f"Data: {len(df)} rows -> train {len(train)}, val {len(val)}, test {len(test)}"
    )

    reports_dir = resolve(paths["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    split_table({"train": train, "val": val, "test": test}).to_csv(
        resolve(paths["split_csv"]), index=False
    )

    print("Comparing models on validation:")
    results = compare_models(config, train, val, folds)
    results.round(4).to_csv(resolve(paths["results_csv"]), index=False)
    print(f"Wrote {paths['results_csv']} and {paths['split_csv']}")

    name = config["selection"]["final_model"]
    print(f"Final model '{name}': retraining on train + validation")
    final = build_model(name, config).fit(dev["text"].tolist(), dev["label"].tolist())
    val_row = results.set_index("model").loc[name].to_dict()
    metadata = {
        "model": name,
        "settings": config["models"][name],
        "labels": config["labels"],
        "trained_on": "train + validation",
        "data_sha256": fingerprint,
        "validation": {k: v for k, v in val_row.items() if k.startswith("val_")},
    }
    save_to_registry(final, metadata)
    log_to_tracking(metadata["settings"], fingerprint, metadata["validation"])

    if args.final:
        final_path = resolve(paths["final_json"])
        if final_path.exists() and not args.force:
            raise SystemExit(
                f"{paths['final_json']} already exists: the test set is scored once. "
                "Use --force only if the team agreed to re-score."
            )
        report = score_on_test(final, config, test, fingerprint)
        final_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Test macro-F1 {report['macro_f1']:.3f}. Wrote {paths['final_json']}")


if __name__ == "__main__":
    main()
