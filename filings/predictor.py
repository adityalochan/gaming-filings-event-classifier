"""Check the text a user pastes into the app, then predict its event label."""

from __future__ import annotations

import os
import re

from filings.config import load_config
from filings.registry import load_version

WORD_RE = re.compile(r"[A-Za-z]{2,}")
_models: dict = {}


def check_text(text: object, settings: dict | None = None) -> str:
    """Return the text stripped of outer spaces, or raise ValueError with a
    message a user can act on (never a traceback in the app)."""
    if settings is None:
        settings = load_config()["app"]
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Please paste the text of a press release first.")
    text = text.strip()
    if len(text) > settings["max_chars"]:
        raise ValueError(
            f"The text is too long ({len(text):,} characters). "
            f"Please paste at most {settings['max_chars']:,} characters."
        )
    n_words = len(WORD_RE.findall(text))
    if n_words < settings["min_words"]:
        raise ValueError(
            f"The text is too short to classify ({n_words} words). "
            f"Please paste at least {settings['min_words']} words of a press release."
        )
    return text


def model_settings() -> tuple[str | None, str]:
    """Which saved version to serve: MODEL_ROOT (default: the config's registry
    folder) and MODEL_VERSION (default: latest), as on a deployed Space."""
    return os.environ.get("MODEL_ROOT"), os.environ.get("MODEL_VERSION", "latest")


def get_model():
    """Load the version named by the environment once, after its hash check."""
    key = model_settings()
    if key not in _models:
        root, name = key
        _models[key] = load_version(name, root)
    return _models[key]


def predict(text: object, settings: dict | None = None) -> dict:
    """Check the text, then return the predicted label, its probability and the
    probability of every label (highest first)."""
    text = check_text(text, settings)
    model, meta = get_model()
    labels = meta["labels"]
    proba = model.predict_proba([text])[0]
    ranked = sorted(zip(labels, proba, strict=True), key=lambda p: -p[1])
    return {
        "label": ranked[0][0],
        "confidence": float(ranked[0][1]),
        "probabilities": {label: float(p) for label, p in ranked},
        "version": meta["version"],
    }
