"""predict(): a saved version is loaded from the environment and gives a label."""

import pytest

from filings import predictor
from filings.models import TfidfLogReg
from filings.registry import VersionNotFound, save_version

LABELS = ["earnings", "partnership_contract", "leadership", "m_and_a", "other"]
SETTINGS = {"min_words": 20, "max_chars": 20000}
TEXTS = {
    "earnings": "Company reports third quarter revenue and net income results",
    "partnership_contract": "Company signs a supply agreement with a partner",
    "leadership": "Company appoints a new chief executive officer to the board",
    "m_and_a": "Company completes the acquisition of a rival studio and merger",
    "other": "Company will present at an investor conference next month",
}
EARNINGS = (
    "The company today reported third quarter revenue of 817 million dollars and "
    "net income of 64 million dollars, with quarter results ahead of last year "
    "and revenue growth in every segment."
)


@pytest.fixture
def registry(tmp_path, monkeypatch):
    texts = [t for t in TEXTS.values() for _ in range(3)]
    labels = [label for label in TEXTS for _ in range(3)]
    model = TfidfLogReg(LABELS, min_df=1, random_state=0).fit(texts, labels)
    save_version(model, {"model": "tfidf_lr", "labels": LABELS}, tmp_path)
    monkeypatch.setenv("MODEL_ROOT", str(tmp_path))
    monkeypatch.setenv("MODEL_VERSION", "v0001")
    predictor._models.clear()
    yield tmp_path
    predictor._models.clear()


def test_predict_returns_a_label_and_probabilities(registry):
    result = predictor.predict(EARNINGS, SETTINGS)
    assert result["label"] == "earnings"
    assert result["version"] == "v0001"
    assert set(result["probabilities"]) == set(LABELS)
    assert sum(result["probabilities"].values()) == pytest.approx(1.0)
    assert result["confidence"] == max(result["probabilities"].values())


def test_bad_text_is_refused_before_the_model_is_loaded(registry, monkeypatch):
    monkeypatch.setenv("MODEL_VERSION", "v0009")  # would fail if it were loaded
    with pytest.raises(ValueError, match="too short"):
        predictor.predict("Too short.", SETTINGS)


def test_a_missing_version_names_the_available_ones(registry, monkeypatch):
    monkeypatch.setenv("MODEL_VERSION", "v0009")
    with pytest.raises(VersionNotFound, match="Available: v0001"):
        predictor.predict(EARNINGS, SETTINGS)
