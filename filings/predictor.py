"""Check the text a user pastes into the app, then predict its event label."""

from __future__ import annotations

import re

from filings.config import load_config

WORD_RE = re.compile(r"[A-Za-z]{2,}")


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
