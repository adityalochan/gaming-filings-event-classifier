"""The models compared in this project.

Every model has the same interface, so train.py, the registry and the app can
use any of them:

    fit(texts, labels) -> self
    predict(texts) -> list[str]
    predict_proba(texts) -> array (n_texts, n_labels), columns in config label order
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from filings.features import KEYWORD_RULES


def _one_hot(predicted: list[str], labels: list[str]) -> np.ndarray:
    proba = np.zeros((len(predicted), len(labels)))
    for i, label in enumerate(predicted):
        proba[i, labels.index(label)] = 1.0
    return proba


def _reorder(raw: np.ndarray, classes: list[str], labels: list[str]) -> np.ndarray:
    # sklearn orders predict_proba columns by classes_ (alphabetical);
    # the contract is config label order. A label missing from train stays 0.
    proba = np.zeros((raw.shape[0], len(labels)))
    for j, label in enumerate(labels):
        if label in classes:
            proba[:, j] = raw[:, classes.index(label)]
    return proba


class MajorityBaseline:
    """Always predicts the most common training label. The floor to beat."""

    def __init__(self, labels: list[str]):
        self.labels = list(labels)
        self.label_ = None

    def fit(self, texts, labels):
        self.label_ = Counter(labels).most_common(1)[0][0]
        return self

    def predict(self, texts) -> list[str]:
        return [self.label_] * len(texts)

    def predict_proba(self, texts) -> np.ndarray:
        return _one_hot(self.predict(texts), self.labels)


class KeywordBaseline:
    """The first rule whose keyword appears in the opening of the text wins.

    What the sponsor could do without machine learning. Only the first
    ``head_chars`` characters are read: the event is in the headline, while
    words like "quarter" or "agreement" appear in the body of almost any release.
    """

    def __init__(
        self,
        labels: list[str],
        head_chars: int | None,
        rules: dict | None = None,
        default: str = "other",
    ):
        self.labels = list(labels)
        self.head_chars = head_chars
        self.rules = rules or KEYWORD_RULES
        self.default = default

    def fit(self, texts, labels=None):
        return self  # nothing to learn

    def _predict_one(self, text: str) -> str:
        head = (text[: self.head_chars] if self.head_chars else text).lower()
        for label, words in self.rules.items():
            if any(word in head for word in words):
                return label
        return self.default

    def predict(self, texts) -> list[str]:
        return [self._predict_one(t) for t in texts]

    def predict_proba(self, texts) -> np.ndarray:
        return _one_hot(self.predict(texts), self.labels)


class TfidfLogReg:
    """TF-IDF word and bigram features + logistic regression.

    The vocabulary is learned in fit() only, so validation and test texts are
    transformed, never learned from.
    """

    def __init__(
        self,
        labels: list[str],
        ngram_range=(1, 2),
        min_df: int = 2,
        sublinear_tf: bool = True,
        C: float = 1.0,
        class_weight: str | None = "balanced",
        max_iter: int = 2000,
        random_state: int | None = None,
    ):
        self.labels = list(labels)
        self.pipe = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        ngram_range=tuple(ngram_range),
                        min_df=min_df,
                        sublinear_tf=sublinear_tf,
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        C=C,
                        class_weight=class_weight,
                        max_iter=max_iter,
                        random_state=random_state,
                    ),
                ),
            ]
        )

    def fit(self, texts, labels):
        self.pipe.fit(list(texts), list(labels))
        return self

    def predict(self, texts) -> list[str]:
        return [str(p) for p in self.pipe.predict(list(texts))]

    def predict_proba(self, texts) -> np.ndarray:
        raw = self.pipe.predict_proba(list(texts))
        return _reorder(raw, list(self.pipe.classes_), self.labels)


def pick_device() -> str:
    """cuda on a GPU machine, mps on Apple Silicon, otherwise cpu."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class MiniLMLogReg:
    """Frozen sentence embeddings (MiniLM) + logistic regression.

    Only the logistic regression is trained. MiniLM reads at most 256 tokens,
    i.e. the headline and the start of the release. Embeddings are cached per
    text, so refitting on other folds does not encode the same texts again.
    """

    def __init__(
        self,
        labels: list[str],
        model_name: str,
        C: float = 1.0,
        class_weight: str | None = "balanced",
        max_iter: int = 2000,
        batch_size: int = 32,
        random_state: int | None = None,
    ):
        self.labels = list(labels)
        self.model_name = model_name
        self.batch_size = batch_size
        self.clf = LogisticRegression(
            C=C, class_weight=class_weight, max_iter=max_iter, random_state=random_state
        )
        self._encoder = None
        self._cache: dict[str, np.ndarray] = {}

    def _encode(self, texts) -> np.ndarray:
        texts = list(texts)
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            if self._encoder is None:
                from sentence_transformers import SentenceTransformer

                self._encoder = SentenceTransformer(
                    self.model_name, device=pick_device()
                )
            vectors = self._encoder.encode(
                missing,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            self._cache.update(zip(missing, vectors, strict=True))
        return np.vstack([self._cache[t] for t in texts])

    def fit(self, texts, labels):
        self.clf.fit(self._encode(texts), list(labels))
        return self

    def predict(self, texts) -> list[str]:
        return [str(p) for p in self.clf.predict(self._encode(texts))]

    def predict_proba(self, texts) -> np.ndarray:
        raw = self.clf.predict_proba(self._encode(texts))
        return _reorder(raw, list(self.clf.classes_), self.labels)

    def __getstate__(self):
        # save only the trained regression; the encoder is reloaded by name
        state = self.__dict__.copy()
        state["_encoder"] = None
        state["_cache"] = {}
        return state


class ZeroShotNLI:
    """Zero-shot classification with an NLI model: no training at all.

    Each label becomes a hypothesis ("This press release is about ...") and
    the label with the highest probability wins. Tests whether the sponsor
    could skip labelling. The model's weights are stored in fp16, which is
    ~11x slower on a CPU, so outside CUDA the model is converted to fp32.
    """

    def __init__(
        self,
        labels: list[str],
        model_name: str,
        descriptions: dict[str, str],
        template: str,
        head_chars: int = 1000,
        batch_size: int = 16,
    ):
        self.labels = list(labels)
        self.model_name = model_name
        self.descriptions = dict(descriptions)
        self.template = template
        self.head_chars = head_chars
        self.batch_size = batch_size
        self._desc_to_label = {d: label for label, d in self.descriptions.items()}
        self._pipe = None
        self._cache: dict[str, np.ndarray] = {}

    def _get_pipe(self):
        if self._pipe is None:
            from transformers import pipeline

            device = pick_device()
            self._pipe = pipeline(
                "zero-shot-classification", model=self.model_name, device=device
            )
            if device != "cuda":
                self._pipe.model = self._pipe.model.float()
        return self._pipe

    def fit(self, texts, labels=None):
        return self  # nothing to learn

    def predict_proba(self, texts) -> np.ndarray:
        texts = list(texts)
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            outputs = self._get_pipe()(
                [t[: self.head_chars] for t in missing],
                candidate_labels=list(self.descriptions.values()),
                hypothesis_template=self.template,
                batch_size=self.batch_size,
            )
            if isinstance(outputs, dict):  # a single text returns a dict
                outputs = [outputs]
            for text, out in zip(missing, outputs, strict=True):
                row = np.zeros(len(self.labels))
                for desc, score in zip(out["labels"], out["scores"], strict=True):
                    row[self.labels.index(self._desc_to_label[desc])] = score
                self._cache[text] = row
        return np.vstack([self._cache[t] for t in texts])

    def predict(self, texts) -> list[str]:
        proba = self.predict_proba(texts)
        return [self.labels[j] for j in proba.argmax(axis=1)]

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_pipe"] = None
        state["_cache"] = {}
        return state


MODEL_CLASSES = {
    "majority": MajorityBaseline,
    "keyword": KeywordBaseline,
    "tfidf_lr": TfidfLogReg,
    "minilm_lr": MiniLMLogReg,
    "zero_shot": ZeroShotNLI,
}


def build_model(name: str, config: dict):
    """Create a fresh, untrained model from its settings in configs/base.yaml."""
    if name not in MODEL_CLASSES:
        raise ValueError(f"Unknown model '{name}'. Known: {sorted(MODEL_CLASSES)}")
    settings = dict(config["models"].get(name) or {})
    if name in ("tfidf_lr", "minilm_lr"):
        settings.setdefault("random_state", config["seed"])
    return MODEL_CLASSES[name](labels=config["labels"], **settings)
