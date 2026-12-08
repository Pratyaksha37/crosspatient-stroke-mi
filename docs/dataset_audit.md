# Dataset audit

## Evidence and version boundary

Inspected the [dataset paper](https://www.nature.com/articles/s41597-023-02787-8), [Figshare source](https://doi.org/10.6084/m9.figshare.21679035.v5), [installed-release source](https://raw.githubusercontent.com/NeuroTechX/moabb/v1.2.0/moabb/datasets/liu2024.py) and [current upstream source](https://github.com/NeuroTechX/moabb/blob/develop/moabb/datasets/liu2024.py). The installed metadata is saved in `experiments/reports/dataset_metadata.json`; actual recording metadata is only verified when recordings successfully load.

The paper describes 50 participants, 29 scalp channels, 500 Hz acquisition and 40 trials. Its usage notes also contain wording about 20 trials, so counts are measured from recordings rather than imposed. The original MAT and distributed EDF are different products. EDF has mean removal and 0.5–40 Hz FIR preprocessing. We do not claim those EDFs are acquisition-raw.

MOABB 1.2.0 declares IDs 1–50. Current upstream excludes 5, 15, 49 (derived from 4, 11, 47). These are protocol-level exclusions regardless of installed version; exact-byte duplicate detection alone cannot catch reprocessed copies. Do not put related recordings into different patient folds.

## Three pinned-loader issues

The pinned loader's `encoding` maps source `trial_type=2` to left despite the paper/TSV definition 1=left, 2=right. Its event builder truncates all nonzero stimulus sample indices to the count of MI labels, potentially including instruction/break markers. Its declared interval is `(2,6)`, while current upstream uses `(0,4)` relative to MI onset.

The adapter uses MOABB for dataset metadata and acquisition/cache layout, but bypasses these transformations. MNE reads each EDF. The unnamed stimulus channel or `STI` is identified explicitly. Source TSV rows with `value=2` supply left/right labels in recording order. The full audit found exactly 40 break markers in every eligible recording, while instruction and imagery values sometimes contain one-sample duplicates. Each break anchors one trial; the chosen imagery onset is the value-2 onset nearest the protocol-defined position four seconds before that break, with a maximum 0.5-second tolerance. Every discarded marker is saved in provenance. Half-open windows `[onset+tmin,onset+tmax)` produce exactly 2,000 samples for four seconds at 500 Hz, then 1,000 at 250 Hz.

CPz (constant reference), horizontal/vertical EOG and stimulus channels are excluded. Channel names and sampling rates are validated across recordings, channel order is normalized to the first recording, and each trial retains patient, session, run, source-trial and onset indices. A malformed event stream stops loading rather than guessing labels from alternating order.

## Downloads and provenance

The old `figshare.com/ndownloader/` URLs returned empty files during verification. Current official `ndownloader.figshare.com/files/` endpoints returned valid metadata; the adapter substitutes the hostname while retaining immutable file IDs 38516654 (EDF archive), 38516078 (electrodes), 38516084 (events).

MOABB 1.2.0's downloader disables TLS verification internally; this is inherited upstream behavior, not a claim of authenticated source integrity. The adapter checks the archive against the published MD5 for immutable file 38516654. Runtime SHA256 hashes identify exactly which local EDFs were analyzed; the archive/source metadata should also be retained when independently validating provenance. Do not reuse an empty/corrupt cached file: remove that failed download and retry. The loader rejects empty event files and malformed TSVs.

Known limitations: the event TSV is shared across patients; the reader validates marker counts but cannot prove historical experimental intent. Standard montage plots are illustrative; no individual digitization is asserted. Other near-duplicate recordings, undocumented preprocessing or label errors may remain. Channel/reference and artifact policy must be disclosed with any published results.

## Recording-level finding during implementation

The 47-patient audit found exactly 40 break markers per recording. Some instruction channels contained 41–45 rising runs; some imagery channels contained 41–43. Examples include trailing imagery values in patients 10 and 11 and near-break one-sample values in patients 20 and 43. The reader uses the intact break series and documented four-second MI duration to select the temporally compatible onset, records every extra instruction/imagery marker, and rejects any trial without a candidate inside the tolerance. This correction is tested on an EDF fixture and synthetic marker streams; it does not invent extra labels. The complete observed counts are saved in `experiments/reports/event_audit.json`.
