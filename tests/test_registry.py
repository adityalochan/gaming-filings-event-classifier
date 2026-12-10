"""Model versions: saved without overwriting, loaded by name, checked by hash."""

import json

import pytest

from filings.models import MajorityBaseline
from filings.registry import (
    IntegrityError,
    VersionNotFound,
    list_versions,
    load_version,
    read_metadata,
    save_version,
)

LABELS = ["earnings", "partnership_contract", "leadership", "m_and_a", "other"]


def fitted(label):
    return MajorityBaseline(LABELS).fit(["a", "b"], [label, label])


def test_two_saves_make_two_versions(tmp_path):
    first = save_version(fitted("earnings"), {"model": "majority"}, tmp_path)
    second = save_version(fitted("other"), {"model": "majority"}, tmp_path)
    assert (first.name, second.name) == ("v0001", "v0002")
    assert list_versions(tmp_path) == ["v0001", "v0002"]
    # the first version was not touched by the second save
    assert load_version("v0001", tmp_path)[0].predict(["x"]) == ["earnings"]


def test_load_by_name_and_latest(tmp_path):
    save_version(fitted("earnings"), {"model": "majority"}, tmp_path)
    save_version(fitted("leadership"), {"model": "majority"}, tmp_path)
    model, meta = load_version("latest", tmp_path)
    assert meta["version"] == "v0002"
    assert model.predict(["x"]) == ["leadership"]


def test_metadata_keeps_what_train_passed_and_adds_provenance(tmp_path):
    folder = save_version(
        fitted("earnings"), {"model": "majority", "data_sha256": "abc"}, tmp_path
    )
    meta = read_metadata(folder)
    assert meta["model"] == "majority"
    assert meta["data_sha256"] == "abc"
    for key in ("version", "created", "git_commit", "libraries", "model_sha256"):
        assert key in meta
    assert "scikit-learn" in meta["libraries"]


def test_changed_model_file_is_refused(tmp_path):
    folder = save_version(fitted("earnings"), {"model": "majority"}, tmp_path)
    # replace the file with another valid model: only the hash check can tell
    other = save_version(fitted("other"), {"model": "majority"}, tmp_path / "x")
    (folder / "model.joblib").write_bytes((other / "model.joblib").read_bytes())
    with pytest.raises(IntegrityError, match="does not match"):
        load_version("v0001", tmp_path)


def test_missing_version_names_the_available_ones(tmp_path):
    save_version(fitted("earnings"), {"model": "majority"}, tmp_path)
    with pytest.raises(VersionNotFound, match="Available: v0001"):
        load_version("v0009", tmp_path)


def test_empty_registry_says_so(tmp_path):
    with pytest.raises(VersionNotFound, match="No model versions"):
        load_version("latest", tmp_path)


def test_metadata_is_valid_json(tmp_path):
    folder = save_version(fitted("earnings"), {"model": "majority"}, tmp_path)
    json.loads((folder / "metadata.json").read_text(encoding="utf-8"))


def test_a_save_writes_the_model_card(tmp_path):
    meta = {
        "model": "majority",
        "labels": LABELS,
        "data_sha256": "abc",
        "validation": {"val_macro_f1": 0.1, "val_macro_f1_secondary": 0.1}
        | {f"val_f1_{label}": 0.1 for label in LABELS},
    }
    folder = save_version(fitted("earnings"), meta, tmp_path)
    assert (folder / "MODEL_CARD.md").read_text().startswith("# Model card")
