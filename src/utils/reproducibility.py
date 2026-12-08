import hashlib
import importlib.metadata
import json
import platform

import numpy as np


def versions() -> dict:
    names = ["numpy", "scipy", "pandas", "scikit-learn", "mne", "moabb", "pyriemann"]
    return {
        "python": platform.python_version(),
        **{name: importlib.metadata.version(name) for name in names},
    }


def identifier(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()[:16]


def data_digest(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> str:
    h = hashlib.sha256()
    for value in (X, y, groups):
        h.update(str(value.shape).encode())
        h.update(np.ascontiguousarray(value).tobytes())
    return h.hexdigest()


def source_digest() -> str:
    from src.utils.paths import ROOT

    h = hashlib.sha256()
    for path in sorted((ROOT / "src").rglob("*.py")):
        h.update(str(path.relative_to(ROOT)).encode())
        h.update(path.read_bytes())
    return h.hexdigest()
