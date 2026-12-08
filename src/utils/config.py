import argparse
import json
from pathlib import Path

import yaml

from src.utils.paths import ROOT


def load_config(directory: Path | None = None) -> dict:
    directory = directory or ROOT / "configs"
    config = {
        name: yaml.safe_load((directory / f"{name}.yaml").read_text())
        for name in ("dataset", "preprocessing", "experiments")
    }
    p, e, d = (config[k] for k in ("preprocessing", "experiments", "dataset"))
    if not 0 <= p["tmin"] < p["tmax"] <= 4:
        raise ValueError("Epoch window must lie in the documented 0–4 s MI interval")
    if p["target_sfreq"] <= 60 or p["filter_order"] < 1:
        raise ValueError("Invalid sampling rate or filter order")
    from src.preprocessing.filtering import validate_bands

    validate_bands(p["filter_bank"], p["target_sfreq"])
    for band in p["bands"].values():
        validate_bands([band], p["target_sfreq"])
    if e["inner_splits"] < 2 or e["n_jobs"] < 1 or e["components"] < 2:
        raise ValueError("Invalid experiment configuration")
    if d["quick_subjects"] < 3 or d["invalid_trials"] not in {"drop", "raise"}:
        raise ValueError("Invalid dataset configuration")
    if not {5, 15, 49}.issubset(d["exclude_subjects"]):
        raise ValueError("Known derived recordings must be excluded")
    if d["name"] != "Liu2024" or e["full_candidates"] < 1:
        raise ValueError("Unsupported dataset or invalid full search budget")
    if e["bootstrap_samples"] < 100:
        raise ValueError("Use at least 100 bootstrap samples")
    return config


def main():
    parser = argparse.ArgumentParser(description="Validate experiment YAML configurations")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--config-dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(load_config(args.config_dir), indent=2))


if __name__ == "__main__":
    main()
