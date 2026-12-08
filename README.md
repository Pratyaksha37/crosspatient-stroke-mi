# crosspatient-stroke-mi

**Cross-patient motor imagery decoding in acute stroke: an honest evaluation.**

> **Result in one line:** a leakage-safe model trained on other stroke patients tells left- from right-hand imagery in a new patient with a mean balanced accuracy of **0.545** (chance 0.50; 47 patients). That is statistically above chance but far too weak for rehabilitation feedback. The identical pipeline reaches **0.71** on healthy volunteers, so the weak result reflects the stroke recordings rather than a bug.
>
> **Read the report:** [`experiments/report/final_report.md`](experiments/report/final_report.md)

![Healthy vs stroke](experiments/report/figures/01_healthy_vs_stroke.png)

## Repository layout

```text
src/            data, preprocessing, features, models, evaluation, visualization
  experiments/  method comparison + signal checks, lesion mirroring, tree models, healthy control
  analyses/     patient calibration, confidence calibration, statistics
app/            offline Streamlit replay with simulated hand feedback
experiments/
  method_comparison/    17 methods × 47 held-out patients (run db7121e295a236d9)
  patient_calibration/  does a little data from the new patient help?
  confidence/           are probability/confidence scores reliable?
  statistics/           bootstrap, permutation, paired tests, feature stability
  signal_checks/        within-patient decoding, brain pattern, signal origin, re-centring
  lesion_mirroring/     aligning patients by lesion side
  tree_models/          Random Forest / gradient boosting vs logistic regression
  healthy_control/      same pipeline on 50 healthy PhysioNet volunteers
  report/               final report, figures, detailed supporting reports
docs/           dataset audit, methodology, maths, limitations, verification
tests/          unit, integration and analysis tests
```

## About

An offline research prototype comparing EEG decoding across previously unseen patients. The research question is whether a model trained on other patients can distinguish **left-hand versus right-hand imagery** for a held-out patient. The Streamlit interface replays recordings and shows simulated hand feedback. It does not acquire EEG, stimulate muscles, diagnose disease, or deliver validated therapy.

## Install

Use Python 3.11 (tested on Apple Silicon). From this directory:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock.txt
python -m pip install --no-deps -e .
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
```

`requirements.txt` pins direct dependencies; `requirements.lock.txt` freezes the actual tested environment including transitive dependencies. The package uses the requested `src.*` module names. Installing editable also makes Streamlit imports work regardless of the launch directory. No TensorFlow or PyTorch is used.

## First run without patient data

```bash
python -m src.utils.config --validate
pytest -q
ruff check .
python -m src.experiments.run_all --mode quick --synthetic
python -m streamlit run app/streamlit_app.py
```

Synthetic signals are deterministic test fixtures, with a deliberately learnable class pattern. Their scores measure software behavior, not decoding performance in patients. Every output records its source and mode. **QUICK is never final research.**

## Liu2024 data

The [paper](https://doi.org/10.1038/s41597-023-02787-8) describes 50 acute-stroke participants; the [dataset](https://doi.org/10.6084/m9.figshare.21679035.v5) contains processed EDFs and separate source recordings. EDFs already have baseline removal and 0.5–40 Hz filtering. Expected recordings use 29 scalp channels at 500 Hz, with 40 alternating trials and a four-second imagery period. These are expectations, not hardcoded observed counts.

**Critical audit:** the installed MOABB 1.2.0 exposes 50 IDs but has event alignment/label problems. The current upstream implementation excludes derived recordings 5→4, 15→11 and 49→47. This project queries the installed subject list, excludes these IDs, uses MOABB acquisition paths with the current official Figshare hostname, and parses EDFs through MNE using source-TSV labels. It uses each intact break marker as a trial boundary, selects the value-2 onset nearest the documented four-second MI start, audits stray markers, and epochs `[0,4)` rather than applying the older `(2,6)` offset. Read [the dataset audit](docs/dataset_audit.md) before modifying this adapter.

```bash
python -m src.data.loader --metadata-only
python -m src.data.loader --mode quick
python -m src.experiments.run_all --mode quick
python -m src.experiments.run_all --mode full
```

The source EDF archive is about 463 MB compressed and downloads as one archive even for QUICK. `data/` caches the archive, extracted EDFs and validated epochs; it is ignored by Git. Set `BCI_DATA_DIR` to use another local location. No dataset upload is performed. Do not commit patient data, replay arrays or model artifacts.

Runtime reports record available/eligible/included subject IDs, usable class counts, dropped trial indices, recording durations, channel names, rates and per-file SHA256 checksums. Invalid trials can be dropped with an audit trail or cause a hard error. Missing classes, inconsistent channels, duplicate EDFs, malformed markers and missing files stop the run. Exact duplicates are detected; known reprocessed duplicates are excluded independently of their hashes.

## Architecture and inference contract

```text
MOABB acquisition + audited MNE EDF reader
  → EEGData(X in volts, y, patient groups, trial metadata)
  → outer LeaveOneGroupOut
      → inner GroupKFold search on training patients only
          → per-trial filter/resample
          → CSP / FBCSP / covariance + tangent space
          → StandardScaler → fold-fitted selector → classifier
      → unseen-patient predictions, metrics, model and checkpoint
  → CSV/JSON analysis, PNG/PDF plots, report, offline replay
```

`src/data` owns loading and validation; `preprocessing` owns epoching/filtering/resampling; `features` implements extractors/selectors; `models` constructs pipelines and searches; `evaluation` implements group boundaries, metrics, inference and statistics; `experiments` orchestrates reproducible runs; `visualization` produces figures. Notebooks import these modules rather than duplicating algorithms.

Inputs are trials × channels × samples in volts. Inference requires the exact training channel order, sampling rate and epoch length. Patient IDs and truth labels never enter model features. Each saved model excludes one patient; the app only permits replaying that patient. There is no automatic all-patient deployment refit and no automatic selection of a winner using outer-test results.

## Methods

- Preprocessing: four-second half-open imagery windows; fourth-order Butterworth prototype in SOS form, applied forward/backward with odd-reflection padding; polyphase resampling to 250 Hz. Filtering is per epoch, so padding creates edge uncertainty. These fixed label-free operations are cached once per signal representation before grouped CV; every learned operation remains fold-fitted. Saved inference wrappers apply the same operations to raw trials. No added ICA, re-reference or redundant broad 0.5–40 Hz filter.
- Bands: mu 8–13, beta 13–30, combined 8–30 Hz. FBCSP starts from broadband epochs and applies 8–12, 12–16, 16–20, 20–24, 24–30 Hz separately, avoiding a duplicate combined filter.
- CSP: MNE, OAS regularization, log variance, initially six components. FBCSP concatenates independent CSP blocks. Riemannian features use regularized covariance and a tangent reference fitted only on training patients, with `tsupdate=False`.
- Selection: none, ANOVA, mutual information, L1 coefficient ranking and extra-trees SelectFromModel. Feature counts are capped to the actual dimensionality; selected indices are saved. L1 ranking always retains the requested count, even when coefficients tie at zero; it is not a claim that all retained coefficients are nonzero.
- Classifiers: shrinkage LDA, logistic regression, linear SVM, RBF SVM. The common scaler is appropriate for linear penalties and SVM distances; it is fitted inside each pipeline before selection.
- Tuning: QUICK exhausts a small two-candidate grid. FULL samples at most eight candidates (configurable) from the declared finite grid with a fixed seed. Every candidate uses inner grouped validation; selected pipelines refit only on outer training patients. The explicitly untuned control skips search.

All methods use identical outer patient folds. Primary metric: balanced accuracy, with per-patient accuracy, precision, recall, F1, hand-specific recalls, ROC-AUC and confusion matrices. RIGHT is positive for binary metrics. Patient means and pooled trial metrics are labeled separately. Model scores are **not calibrated on unseen patients**, so the app reports decision scores and withholds probability/confidence claims.

## Experiments and commands

```bash
python -m src.experiments.baseline --mode quick
python -m src.experiments.frequency_comparison --mode quick
python -m src.experiments.feature_comparison --mode quick
python -m src.experiments.feature_selection --mode quick
python -m src.experiments.hyperparameter_comparison --mode quick
python -m src.evaluation.cross_patient --mode quick
python -m src.experiments.run_all --mode full --resume
```

The all-method suite has 17 predeclared configurations: four classifier baselines, three frequency bands, three feature families, five selectors, and default/nested tuning controls. The comparison experiments use fixed predeclared settings so that they isolate the named factor and do not repeat the same costly search. The explicit tuning experiment performs patient-grouped nested optimization. Patient error analysis and exploratory paired statistics are derived from actual out-of-fold results. No clinical causes are inferred from poor performance.

YAML files in `configs/` control bands, sample rate, component counts, inner folds, candidate budget, CPU workers and seeds. Use `--config-dir DIR` for a separate protocol. `--help` documents each CLI. Default concurrency is one worker, with BLAS threads capped during training.

## Results, resume and compute

The method-comparison run lives in `experiments/method_comparison/`; its deterministic run ID is recorded in `manifest.json` and `experiment_metadata.json`. The ID includes source code, dependency versions, full configuration, mode, requested experiments and signal/label/group hashes. A changed implementation produces a different ID, and resuming into a directory with a different ID is refused (use `--output DIR` for a new run). Existing runs require `--resume`; completed fold JSON files are written atomically and reused. Only one process should write a given run at a time.

Outputs include all requested comparison CSVs, `patient_level_results.csv`, `predictions.csv`, `experiment_metadata.json`, `final_summary.json`, `statistical_comparisons.csv`, `patient_error_analysis.csv`, `selection_stability.json`, dataset audit, per-fold models, replay data, figures in PNG/PDF and `research_report.md`. Empty comparison CSVs indicate an experiment outside the requested suite; `completion.json` is authoritative for missing folds. The final research report is emitted only after the full all-method suite completes on all eligible patients. Completed run reports are retained; a portable copy is placed in `experiments/report/supporting/final_research_report.md`.

The verified Liu2024 FULL run is `db7121e295a236d9`: all 17 methods × 47 held-out patients completed, producing 31,960 out-of-fold predictions. Mean patient balanced accuracy was 0.4872–0.5181; Riemannian features had the highest descriptive mean (0.5181), but no paired method comparison survived Holm correction. Treat these as offline exploratory results, not clinical validation or a prospective winner estimate. See `experiments/report/final_report.md` and `docs/verification.md`.

## Patient calibration and reliability

These analyses preserve the method-comparison run and reuses its source-only Riemannian fold representations. It evaluates balanced target calibration at 4, 8 and 12 trials, with 20 deterministic repetitions per patient and four classifier-adaptation strategies. Every calibration ID and untouched target-test ID is saved. It also runs 10,000-replicate patient bootstraps, 1,000 complete supervised-training permutations, source-grouped sigmoid/isotonic probability calibration, selective prediction, patient variability/feature stability, and affected/unaffected-hand analysis from the official Figshare participant metadata.

```bash
python -m src.analyses.run_all --mode quick
python -m src.analyses.run_all --mode full --resume
```

The completed FULL result found no evidence against the tested cross-patient permutation null (`p=0.8382`). Target-weighted calibration gained only 0.85, 1.04 and 0.28 percentage points at 4, 8 and 12 trials and harmed 21–22 of 47 patients; no calibration comparison survived Holm correction. Sigmoid calibration improved descriptive probability metrics, but confidence abstention did not reliably isolate an accurate subset. See `experiments/report/supporting/research_extension_report.md` for the complete evidence and limitations.

## Signal checks and controls

These follow-up experiments read cached epochs and answer whether there is anything to decode at all. Results are summarised in the [final report](experiments/report/final_report.md).

```bash
python -m src.experiments.signal_checks      # within-patient decoding, C3/C4 pattern, signal origin, re-centring
python -m src.experiments.lesion_mirroring   # align patients by paralysis side
python -m src.experiments.tree_models        # Random Forest / gradient boosting vs logistic regression
python -m src.experiments.healthy_control    # PhysioNet EEGMMIDB positive control (subjects 1-50)
python -m src.visualization.report_figures   # report figures from saved results
```

The healthy control expects PhysioNet EEGMMIDB runs 4, 8 and 12 under `data/physionet/MNE-eegbci-data/files/eegmmidb/1.0.0/`. MOABB/MNE download them automatically, or fetch them from https://physionet.org/content/eegmmidb/1.0.0/. Patient and volunteer data are never committed.

Use a bounded run when testing available compute:

```bash
python -m src.experiments.run_all --mode full --max-seconds 600
python -m src.experiments.run_all --mode full --resume
```

The budget is checked **between outer folds**, so one fit can exceed it. Incomplete runs exit with code 2 and list exact missing patients/methods. Failures exit nonzero and log a traceback. Full nested FBCSP on all patients can take hours on a laptop. The program never silently substitutes QUICK for FULL.

Wilcoxon tests pair identical patients and use Holm correction across computed comparisons. Effect sizes are rank-biserial correlations; confidence intervals bootstrap paired patient differences. Small samples and overlapping training sets make these exploratory. CSP index stability is descriptive only because fitted bases vary between folds.

## Documentation and limitations

- [Dataset audit](docs/dataset_audit.md)
- [Methodology and leakage boundaries](docs/methodology.md)
- [Mathematical foundations](docs/mathematical_foundations.md)
- [Architecture](docs/architecture.md)
- [Experiment protocol](docs/experiments.md)
- [Reproducibility](docs/reproducibility.md)
- [Limitations](docs/limitations.md)
- [Implementation verification](docs/verification.md)

The prototype does not establish rehabilitation benefit. The distributed files contain artifacts and prior preprocessing; imagery is video-guided, not a pure isolated motor task. Patients are few and each has few trials. This dataset alone cannot establish generalization to other hospitals, devices or stroke populations. Load only trusted locally produced joblib files: serialization can execute code.

## References

0. [Schalk et al. (2004), BCI2000](https://doi.org/10.1109/TBME.2004.827072) and [Goldberger et al. (2000), PhysioNet](https://doi.org/10.1161/01.CIR.101.23.e215): PhysioNet EEGMMIDB healthy-volunteer control.
1. [Liu et al. (2024), An EEG motor imagery dataset for brain computer interface in acute stroke patients](https://doi.org/10.1038/s41597-023-02787-8).
2. [Liu2024 documentation](https://moabb.neurotechx.com/docs/generated/moabb.datasets.Liu2024.html).
3. [MOABB source and derived-recording exclusions](https://github.com/NeuroTechX/moabb/blob/develop/moabb/datasets/liu2024.py).
4. [MNE CSP documentation](https://mne.tools/stable/generated/mne.decoding.CSP.html).
5. [pyRiemann TangentSpace documentation](https://pyriemann.readthedocs.io/en/latest/generated/pyriemann.tangentspace.TangentSpace.html).
6. [Scikit-learn grouped cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data).
