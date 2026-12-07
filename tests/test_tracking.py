"""The run log: one row per run, read back with settings and metrics intact."""

from filings.tracking import log_run, read_runs

SETTINGS = {"C": 1.0, "ngram_range": [1, 2]}
METRICS = {"val_macro_f1": 0.63701, "val_f1_earnings": 0.98984}


def test_runs_are_appended_with_new_ids(tmp_path):
    path = tmp_path / "runs.csv"
    first = log_run(SETTINGS, "abc", METRICS, model="tfidf_lr", path=path)
    second = log_run(SETTINGS, "abc", METRICS, model="tfidf_lr", path=path)
    assert (first, second) == ("run-0001", "run-0002")
    assert len(read_runs(path)) == 2


def test_a_run_reads_back_what_was_logged(tmp_path):
    path = tmp_path / "runs.csv"
    log_run(SETTINGS, "abc", METRICS, model="tfidf_lr", path=path)
    run = read_runs(path)[0]
    assert run["model"] == "tfidf_lr"
    assert run["data_sha256"] == "abc"
    assert run["settings"] == SETTINGS
    assert run["metrics"] == {"val_macro_f1": 0.637, "val_f1_earnings": 0.9898}


def test_the_call_train_py_makes_still_works(tmp_path):
    # train.py calls log_run(settings, fingerprint, metrics) without a model name
    path = tmp_path / "runs.csv"
    log_run(SETTINGS, "abc", METRICS, path=path)
    assert read_runs(path)[0]["model"] == ""


def test_no_log_yet_means_no_runs(tmp_path):
    assert read_runs(tmp_path / "runs.csv") == []
