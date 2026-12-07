"""Input checks for text pasted into the app."""

import pytest

from filings.config import load_config
from filings.predictor import check_text

SETTINGS = load_config()["app"]
GOOD_TEXT = (
    "Light and Wonder reports third quarter revenue of 817 million dollars, "
    "up eleven percent compared with the same quarter last year, driven by "
    "strong growth in its gaming and digital businesses."
)


def test_app_limits_are_in_the_config():
    assert SETTINGS["min_words"] > 0
    assert SETTINGS["max_chars"] > SETTINGS["min_words"]


def test_good_text_passes_and_is_stripped():
    assert check_text(f"  {GOOD_TEXT}\n", SETTINGS) == GOOD_TEXT


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "paste the text"),
        ("   \n\t ", "paste the text"),
        (None, "paste the text"),
        (12345, "paste the text"),
        ("Revenue was up.", "too short"),
        ("$ 1,234 567 -- ### 89", "too short"),
        ("word " * 5000, "too long"),
    ],
)
def test_bad_text_gets_a_clear_message(text, message):
    with pytest.raises(ValueError, match=message):
        check_text(text, SETTINGS)
