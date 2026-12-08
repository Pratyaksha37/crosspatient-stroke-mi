# Implementation verification

Verification is based on commands actually executed in this workspace on Python 3.11. It is not a clinical validation record.

## Completed checks

- The official 462,843,633-byte Figshare EDF archive matched published MD5 `aa4f96a0e8456f377f30d1ee8f41be40`.
- The audited loader read all 47 eligible independent subject IDs (1–50 excluding 5, 15 and 49), producing 1,880 trials, 29 channels, 2,000 samples per four-second epoch at 500 Hz, 20 left and 20 right trials per patient, and zero nonfinite samples.
- The full stimulus-channel audit found exactly 40 break markers per eligible recording. All extra instruction/imagery markers are retained in provenance; the observed counts are in `experiments/reports/event_audit.json`.
- The unit/integration suite passed 37 tests after the fixed-preprocessing cache and raw-inference wrapper were added. Tests cover real EDF parsing, label mapping, filtering, epoch bounds, resampling, CSP, prefiltered FBCSP, Riemannian covariance/tangent features, every selector/classifier, actual inner-search fit scopes, group separation, every-trial out-of-fold coverage, model serialization, resume behavior, bounded FULL search and Streamlit replay.
- `ruff check .`, `pip check`, configuration validation, import of all source modules, CLI help for all documented entry points, and compilation of all notebook code cells passed.
- Streamlit startup and held-out-patient prediction replay passed both its isolated integration test and a saved-run smoke test.
- The synthetic all-method QUICK run completed 17 configurations, 68 outer folds and 816 predictions. These outputs are software checks, not biomedical evidence.
- The Liu2024 QUICK run completed 17 configurations, 68 outer folds and 2,720 out-of-fold predictions. It is explicitly labeled development-only.
- Cached fixed preprocessing was compared with the original fold-by-fold implementation on Liu2024 QUICK: predicted labels agreed for every trial/method; maximum absolute decision-score difference was 0.000258.
- The Liu2024 FULL run `db7121e295a236d9` completed all 17 predeclared methods and all 47 LeaveOneGroupOut folds: 799 patient-method rows, 31,960 out-of-fold predictions, 799 fold records and 799 serialized models. Every model trained on exactly 46 other patients; the held-out patient was absent from every recorded training list. There were no duplicate patient-method or method-trial keys, and all decision scores and core metrics were finite.
- The completed FULL artifacts passed a saved-model Streamlit replay using the actual `band_beta` model held out for subject 1.

Expected warnings are limited to dependency deprecations, single-class metric behavior exercised by a unit test, small-sample Wilcoxon approximations in QUICK, and Matplotlib layout notices. No test was disabled.

## Research-result status

The FULL all-patient run is complete. Its run report is `experiments/method_comparison/research_report.md` (run ID `db7121e295a236d9`); a portable copy is `experiments/report/supporting/final_research_report.md`. The overall findings, including signal checks and the healthy-volunteer control, are in `experiments/report/final_report.md`. `completion.json` marks every method complete with no missing subjects.

Mean patient balanced accuracy ranged from 0.4872 to 0.5181. Riemannian features had the highest descriptive mean (0.5181, SD 0.0669), but this is an exploratory comparison rather than an unbiased winner-selection estimate. No paired comparison survived Holm correction (all adjusted p-values were 1.0). Nested tuning (0.5085, SD 0.0604) did not improve on its default control (0.5090, SD 0.0522; paired mean difference 0.00053 for default minus nested, unadjusted p=0.6680).
