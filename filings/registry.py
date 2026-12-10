"""Save and load model versions: registry/v0001, registry/v0002, ...

Each version folder holds:
    model.joblib    the trained model (a pickle: only load versions we saved)
    metadata.json   what train.py passed in, plus the version, the time, the
                    Git commit, library versions and the SHA-256 of model.joblib
    MODEL_CARD.md   written by filings/card.py from metadata.json

A save always makes a new folder and never overwrites one. A load refuses a
model file whose hash does not match its metadata.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import joblib

from filings.config import ROOT, load_config, resolve

VERSION_RE = re.compile(r"^v(\d{4})$")
LIBRARIES = ("scikit-learn", "numpy", "joblib", "sentence-transformers", "torch")


class VersionNotFound(LookupError):
    """The requested version does not exist."""


class IntegrityError(RuntimeError):
    """model.joblib does not match the hash saved in metadata.json."""


def default_root() -> Path:
    return resolve(load_config()["paths"]["registry_dir"])


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def library_versions() -> dict:
    found = {}
    for name in LIBRARIES:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            pass
    return found


def list_versions(root: Path | str | None = None) -> list[str]:
    root = Path(root) if root else default_root()
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if VERSION_RE.match(p.name))


def resolve_version(name: str = "latest", root: Path | str | None = None) -> Path:
    """Return the folder of a version ("v0002") or of the newest ("latest")."""
    root = Path(root) if root else default_root()
    versions = list_versions(root)
    if name == "latest":
        if not versions:
            raise VersionNotFound(f"No model versions in {root}/ yet.")
        name = versions[-1]
    if name not in versions:
        available = ", ".join(versions) or "none"
        raise VersionNotFound(
            f"Model version '{name}' not found in {root}/. Available: {available}."
        )
    return root / name


def save_version(model, metadata: dict, root: Path | str | None = None) -> Path:
    """Save ``model`` as the next version and return its folder."""
    root = Path(root) if root else default_root()
    root.mkdir(parents=True, exist_ok=True)
    versions = list_versions(root)
    number = int(versions[-1][1:]) + 1 if versions else 1
    folder = root / f"v{number:04d}"
    folder.mkdir()  # raises if it exists: a version is never overwritten

    model_path = folder / "model.joblib"
    joblib.dump(model, model_path)
    meta = {
        "version": folder.name,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "libraries": library_versions(),
        **metadata,
        "model_sha256": sha256_file(model_path),
    }
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    from filings.card import write_card  # card imports registry, so import here

    write_card(folder.name, root)
    return folder


def read_metadata(folder: Path) -> dict:
    return json.loads((Path(folder) / "metadata.json").read_text(encoding="utf-8"))


def load_version(name: str = "latest", root: Path | str | None = None):
    """Return (model, metadata) after checking the model file's hash."""
    folder = resolve_version(name, root)
    meta = read_metadata(folder)
    model_path = folder / "model.joblib"
    if sha256_file(model_path) != meta["model_sha256"]:
        raise IntegrityError(
            f"{model_path} does not match the hash in its metadata.json; "
            "refusing to load it."
        )
    return joblib.load(model_path), meta
