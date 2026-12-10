"""The app: a label for good text, a clear message (not a traceback) otherwise."""

import gradio as gr
import pytest

import app
from filings import predictor
from filings.models import TfidfLogReg
from filings.registry import save_version

LABELS = ["earnings", "partnership_contract", "leadership", "m_and_a", "other"]
TEXTS = {
    "earnings": "Company reports third quarter revenue and net income results",
    "partnership_contract": "Company signs a supply agreement with a partner",
    "leadership": "Company appoints a new chief executive officer to the board",
    "m_and_a": "Company completes the acquisition of a rival studio and merger",
    "other": "Company will present at an investor conference next month",
}


@pytest.fixture
def served(tmp_path, monkeypatch):
    texts = [t for t in TEXTS.values() for _ in range(3)]
    labels = [label for label in TEXTS for _ in range(3)]
    model = TfidfLogReg(LABELS, min_df=1, random_state=0).fit(texts, labels)
    save_version(model, {"model": "tfidf_lr", "labels": LABELS}, tmp_path)
    monkeypatch.setenv("MODEL_ROOT", str(tmp_path))
    monkeypatch.setenv("MODEL_VERSION", "v0001")
    predictor._models.clear()
    yield
    predictor._models.clear()


def test_example_gets_a_probability_for_every_label(served):
    probabilities = app.answer(app.EXAMPLE)
    assert set(probabilities) == set(LABELS)
    assert all(0.0 <= p <= 1.0 for p in probabilities.values())
    assert max(probabilities, key=probabilities.get) == "earnings"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "paste the text"),
        ("Short text.", "too short"),
        ("word " * 5000, "too long"),
    ],
)
def test_bad_text_gets_a_clear_message(served, text, message):
    with pytest.raises(gr.Error, match=message):
        app.answer(text)


def test_missing_model_gets_a_clear_message(served, monkeypatch):
    monkeypatch.setenv("MODEL_VERSION", "v0009")
    with pytest.raises(gr.Error, match="could not be loaded.*Available: v0001"):
        app.answer(app.EXAMPLE)
    assert app.version_line().startswith("No model loaded")


def test_the_page_builds(served):
    assert isinstance(app.build_app(), gr.Interface)
