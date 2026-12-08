"""MOABB download/metadata with an audited MNE reader for the pinned Liu2024 release.

MOABB 1.2.0 reverses hand labels, uses interval (2,6), and truncates all nonzero
stimuli to the label count. We deliberately bypass those three transformations.
Events are selected by marker value 2, mapped using the source events TSV, and
windowed [0,4) relative to MI onset. See docs/dataset_audit.md.
"""

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from moabb.datasets import Liu2024, liu2024

from src.data.metadata import describe
from src.data.validation import EEGData, encode_labels, valid_trials
from src.preprocessing.epoching import extract_epochs
from src.utils.config import load_config
from src.utils.paths import ROOT
from src.utils.reproducibility import identifier, versions

LOG = logging.getLogger(__name__)
DERIVED_SUBJECTS = {5: 4, 15: 11, 49: 47}


def make_dataset():
    # Same immutable Figshare file IDs; current host fixes empty legacy redirects.
    liu2024.LIU2024_URL = "https://ndownloader.figshare.com/files/38516654"
    liu2024.LIU2024_ELECTRODES = "https://ndownloader.figshare.com/files/38516078"
    liu2024.LIU2024_EVENTS = "https://ndownloader.figshare.com/files/38516084"
    return Liu2024()


def configure_data_dir(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    os.environ["MNE_DATA"] = str(directory.resolve())
    os.environ["MNE_DATASETS_LIU2024_PATH"] = str(directory.resolve())
    os.environ["MNE_DONTWRITE_HOME"] = "true"


def dataset_metadata(excluded=(5, 15, 49)) -> dict:
    dataset = make_dataset()
    return {
        "source": "Liu2024",
        "versions": versions(),
        "available_subjects": list(dataset.subject_list),
        "eligible_subjects": [
            s for s in dataset.subject_list if s not in set(excluded) | DERIVED_SUBJECTS.keys()
        ],
        "event_id": dataset.event_id,
        "installed_interval": list(dataset.interval),
        "used_interval": [0, 4],
        "derived_subjects": DERIVED_SUBJECTS,
        "distributed_preprocessing": "EEGLAB baseline removal and 0.5–40 Hz FIR",
        "adapter": "MOABB download + source-TSV labels + break-anchored MI reader v3",
    }


def marker_onsets(stim: np.ndarray, marker: int = 2) -> np.ndarray:
    rounded = np.rint(stim).astype(int)
    active = rounded == marker
    return np.flatnonzero(active & ~np.r_[False, active[:-1]])


def imagery_onsets(
    stim: np.ndarray, expected_trials: int, sfreq: float
) -> tuple[np.ndarray, dict[str, list[int]]]:
    """Recover MI starts from the protocol's break-anchored event structure.

    The released EDF stimulus channel contains occasional one-sample duplicate
    instruction/MI values and trailing values after the final break. Break markers
    are intact in all audited eligible recordings. For each break, the protocol
    places MI onset four seconds earlier; choose the value-2 onset closest to that
    expected position, within a conservative 0.5-second tolerance. Every discarded
    marker remains in provenance.
    """
    instructions = marker_onsets(stim, 1)
    imagery = marker_onsets(stim, 2)
    breaks = marker_onsets(stim, 3)
    if len(breaks) != expected_trials:
        raise ValueError("Break count does not match source TSV trial count")
    selected = []
    previous_break = -1
    for rest in breaks:
        candidates = imagery[(imagery > previous_break) & (imagery < rest)]
        if not len(candidates):
            raise ValueError("Missing imagery marker before break")
        expected = rest - round(4.0 * sfreq)
        distances = np.abs(candidates - expected)
        chosen = int(candidates[np.argmin(distances)])
        if abs(chosen - expected) > round(0.5 * sfreq):
            raise ValueError("No imagery marker near the protocol-defined onset")
        selected.append(chosen)
        previous_break = int(rest)
    return np.array(selected, dtype=int), {
        "observed_instruction_onsets": sorted(set(map(int, instructions))),
        "discarded_imagery_onsets": sorted(set(map(int, imagery)) - set(selected)),
        "observed_break_onsets": sorted(set(map(int, breaks))),
    }


def load_liu2024(mode="quick", config=None, data_dir=None) -> EEGData:
    config = config or load_config()
    data_dir = Path(data_dir or os.environ.get("BCI_DATA_DIR", ROOT / "data"))
    configure_data_dir(data_dir)
    audit = dataset_metadata(config["dataset"]["exclude_subjects"])
    subjects = audit["eligible_subjects"]
    if mode == "quick":
        subjects = subjects[: config["dataset"]["quick_subjects"]]
    elif mode != "full":
        raise ValueError("Mode must be quick or full")
    p = config["preprocessing"]
    cache_key = identifier(
        {
            "audit": audit,
            "subjects": subjects,
            "window": [p["tmin"], p["tmax"]],
            "invalid": config["dataset"]["invalid_trials"],
        }
    )
    cache = data_dir / "cache" / cache_key
    cache.mkdir(parents=True, exist_ok=True)
    npz = cache / "epochs.npz"
    if npz.exists() and (cache / "metadata.json").exists():
        info = json.loads((cache / "metadata.json").read_text())
        with np.load(npz, allow_pickle=False) as z:
            data = EEGData(
                z["X"],
                z["y"],
                z["groups"],
                info["sfreq"],
                info["channels"],
                pd.DataFrame(info["trials"]),
                info["provenance"],
            )
        return data.validate()
    dataset = make_dataset()
    _, event_path = dataset.data_infos()
    if Path(event_path).stat().st_size == 0:
        raise ValueError(f"Empty event download: remove {event_path} and retry")
    events = pd.read_csv(event_path, sep="\t")
    if not {"value", "trial_type"}.issubset(events.columns):
        raise ValueError("Downloaded event file is not the expected TSV")
    mi = events.loc[events.value == 2]
    if not set(mi.trial_type.unique()).issubset({1, 2}) or mi.empty:
        raise ValueError("Unrecognized source TSV motor imagery labels")
    labels = encode_labels(mi.trial_type.map({1: "left_hand", 2: "right_hand"}))
    arrays, targets, groups, records, recording_info = [], [], [], [], []
    channels, sfreq, hashes = None, None, {}
    for subject in subjects:
        LOG.info("Loading patient %s", subject)
        path = Path(dataset.data_path(subject)[0])
        if not recording_info:
            archive = data_dir / "MNE-liu2024-data/files/38516654"
            if archive.exists():
                checksum = hashlib.md5()
                with archive.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                        checksum.update(chunk)
                # Published Figshare checksum for immutable file ID 38516654.
                expected = "aa4f96a0e8456f377f30d1ee8f41be40"
                if checksum.hexdigest() != expected:
                    raise ValueError("EDF archive differs from audited Figshare release 38516654")
                audit["archive_md5"] = checksum.hexdigest()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in hashes:
            raise ValueError(f"Duplicate EDF for patients {hashes[digest]} and {subject}")
        hashes[digest] = subject
        raw = mne.io.read_raw_edf(
            path, preload=True, infer_types=True, stim_channel="", verbose="ERROR"
        )
        marker_names = [n for n in raw.ch_names if n.strip() in {"", "STI", "STI 014"}]
        if len(marker_names) != 1:
            raise ValueError(f"Cannot identify unique stimulus channel: {raw.ch_names}")
        rate = float(raw.info["sfreq"])
        onsets, ignored_markers = imagery_onsets(
            raw.get_data(picks=marker_names)[0], len(labels), rate
        )
        if len(onsets) != len(labels):
            raise ValueError(
                f"Patient {subject}: {len(onsets)} MI markers vs {len(labels)} TSV labels"
            )
        excluded = set(marker_names) | {"CPz", "HEOR", "HEOL", "VEOR", "VEOL"}
        names = [n for n in raw.ch_names if n not in excluded]
        raw.pick(names)
        if not names or any(n.upper().startswith("EOG") for n in names):
            raise ValueError("Unexpected EEG channel schema")
        if channels is None:
            channels, sfreq = names, rate
        if set(names) != set(channels) or rate != sfreq:
            raise ValueError(f"Inconsistent channels/sampling rate for patient {subject}")
        raw.reorder_channels(channels)
        X = extract_epochs(raw.get_data(), onsets, rate, p["tmin"], p["tmax"])
        good = valid_trials(X)
        if not good.all() and config["dataset"]["invalid_trials"] == "raise":
            raise ValueError(f"Invalid trials in patient {subject}")
        if set(labels[good]) != {0, 1}:
            raise ValueError(f"Patient {subject} lacks two usable classes")
        arrays.append(X[good])
        targets.extend(labels[good].tolist())
        groups.extend([subject] * int(good.sum()))
        for trial in np.flatnonzero(good):
            records.append(
                {
                    "subject": subject,
                    "session": "0",
                    "run": "0",
                    "trial_id": f"liu2024-{subject}-{trial}",
                    "source_trial": int(trial),
                    "onset_sample": int(onsets[trial]),
                }
            )
        recording_info.append(
            {
                "subject": subject,
                "sha256": digest,
                "recording_seconds": raw.n_times / rate,
                "samples": int(raw.n_times),
                "channels": names,
                "sfreq": rate,
                "observed_highpass": raw.info["highpass"],
                "observed_lowpass": raw.info["lowpass"],
                "nonfinite_samples": int((~np.isfinite(X)).sum()),
                "dropped_trials": np.flatnonzero(~good).tolist(),
                "event_marker_audit": ignored_markers,
            }
        )
    audit.update(
        {
            "included_subjects": subjects,
            "recordings": recording_info,
            "epoch_window": [p["tmin"], p["tmax"]],
            "mode": mode,
        }
    )
    data = EEGData(
        np.concatenate(arrays),
        np.array(targets),
        np.array(groups),
        sfreq,
        channels,
        pd.DataFrame(records),
        audit,
    ).validate()
    np.savez_compressed(npz, X=data.X, y=data.y, groups=data.groups)
    (cache / "metadata.json").write_text(
        json.dumps(
            {"sfreq": sfreq, "channels": channels, "trials": records, "provenance": audit}, indent=2
        )
    )
    return data


def main():
    parser = argparse.ArgumentParser(description="Inspect or download audited Liu2024 recordings")
    parser.add_argument("--mode", choices=["quick", "full"], default="quick")
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    report = dataset_metadata() if args.metadata_only else describe(load_liu2024(args.mode))
    destination = ROOT / "experiments/report/supporting/dataset_metadata.json"
    destination.write_text(json.dumps(report, indent=2))
    print(destination)


if __name__ == "__main__":
    main()
