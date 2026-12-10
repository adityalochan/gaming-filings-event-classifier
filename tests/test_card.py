"""The model card: written by code, with the five headings and the right scores."""

import json

import pytest

from filings.card import card_text, matching_test_score, write_card
from filings.models import MajorityBaseline
from filings.registry import save_version

LABELS = ["earnings", "partnership_contract", "leadership", "m_and_a", "other"]
VALIDATION = {"val_macro_f1": 0.637, "val_macro_f1_secondary": 0.7963} | {
    f"val_f1_{label}": 0.5 for label in LABELS
}
META = {
    "model": "tfidf_lr",
    "settings": {"C": 1.0},
    "labels": LABELS,
    "trained_on": "train + validation",
    "data_sha256": "abc",
    "validation": VALIDATION,
}
FINAL = {
    "model": "tfidf_lr",
    "data_sha256": "abc",
    "test_rows": 179,
    "test_dates": ["2024-01-01", "2026-11-17"],
    "macro_f1": 0.612,
    "macro_f1_secondary": 0.75,
    "per_class": {label: 0.6 for label in LABELS},
}


@pytest.fixture
def saved(tmp_path):
    model = MajorityBaseline(LABELS).fit(["a"], ["earnings"])
    folder = save_version(model, META, tmp_path)
    return tmp_path, json.loads((folder / "metadata.json").read_text())


@pytest.mark.parametrize(
    "heading", ["Intended use", "Model", "Data", "Results", "Limits"]
)
def test_card_has_every_heading(saved, heading):
    _, meta = saved
    assert f"\n## {heading}\n" in card_text(meta)


def test_card_without_test_score_says_so(saved):
    _, meta = saved
    text = card_text(meta)
    assert "0.637" in text
    assert "not scored" in text


def test_card_with_test_score_shows_it(saved):
    _, meta = saved
    text = card_text(meta, FINAL)
    assert "scored once: 179 releases" in text
    assert "0.612" in text


@pytest.mark.parametrize(
    ("change", "matches"),
    [({}, True), ({"model": "minilm_lr"}, False), ({"data_sha256": "zzz"}, False)],
)
def test_test_score_is_used_only_for_the_same_model_and_data(
    saved, tmp_path, change, matches
):
    _, meta = saved
    path = tmp_path / "final.json"
    path.write_text(json.dumps(FINAL | change))
    assert (matching_test_score(meta, path) is not None) == matches


def test_write_card_puts_it_in_the_version_folder(saved):
    root, _ = saved
    path = write_card("v0001", root)
    assert path == root / "v0001" / "MODEL_CARD.md"
    assert path.read_text().startswith("# Model card")


def test_card_for_a_version_without_scores(tmp_path):
    model = MajorityBaseline(LABELS).fit(["a"], ["earnings"])
    folder = save_version(model, {"model": "majority"}, tmp_path)
    assert "No validation scores" in (folder / "MODEL_CARD.md").read_text()
