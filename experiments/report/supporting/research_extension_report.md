# Phase 2 research extension report

**FULL EVALUATION COMPLETE**

## 1. Abstract

This study tests whether limited labelled target-patient calibration improves offline left/right motor-imagery decoding beyond a zero-shot cross-patient model in acute-stroke EEG. It preserves the Phase 1 run and uses patient-separated training, deterministic balanced calibration samples, untouched target tests, source-only probability calibration, and patient-level inference.

## 2. Introduction and motivation

Phase 1 found near-chance cross-patient results. A useful research question is therefore not which numerical winner to promote, but whether target calibration measurably and consistently reduces cross-patient mismatch.

## 3. Research questions

RQ1 tests evidence against a within-source-patient label-permutation null. RQ2 describes feature and patient variability. RQ3–RQ4 test adaptation and sample efficiency. RQ5 evaluates probability calibration and selective prediction.

## 4. Existing baseline audit

The immutable Phase 1 run `db7121e295a236d9` contains 47 patients, 17 methods, 799 patient-method rows and 31960 predictions. Its Riemannian mean patient balanced accuracy reproduces as 0.5181. Held-out-in-training violations: 0; duplicate method-trial predictions: 0.

Direct saved-prediction aggregation reproduced Phase 1. Riemannian features ranked highest descriptively (mean 0.5181, SD 0.0669), while CSP was less variable (mean 0.5090, SD 0.0522); Phase 1 paired comparisons did not establish statistical superiority. Numerical rank is not treated as a winning model.

## 5. Dataset and preprocessing

The same 47 eligible Liu2024 patients and audited four-second, 29-channel epochs are reused. Fixed 8–30 Hz filtering/resampling is applied independently per trial. The Phase 1 source-only Riemannian covariance/tangent transform for each outer fold is reused; the target patient was absent when that representation was fitted.

## 6. Cross-patient methodology

Each outer fold contains 46 source patients and one target patient. The Phase 2 classifier uses a source-fitted ANOVA selection of 20 tangent coordinates, source/allowed-calibration scaling, and logistic regression. This is a separately identified Phase 2 baseline and does not overwrite Phase 1.

## 7. Statistical validation

The observed Phase 2 zero-shot mean patient balanced accuracy is **0.4894**. Training labels were permuted within each source patient, every supervised selector/scaler/classifier was refitted, and target labels remained untouched. The finite-permutation p-value is **0.838162**.

**RQ1 conclusion:** Evidence of above-null performance was not found. The Phase 2 bootstrap interval includes 0.5. The Phase 1 Riemannian interval also touches/includes 0.5 at its lower bound, so the existing numerical mean does not by itself establish above-chance generalization.

| condition | statistic | estimate | ci95_low | ci95_high | replicates | seed | unit | method |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| phase2_zero_shot | mean | 0.4894 | 0.4681 | 0.5106 | 10000 | 20261121 | patient | percentile bootstrap |
| phase2_zero_shot | median | 0.5000 | 0.4750 | 0.5000 | 10000 | 20261121 | patient | percentile bootstrap |
| phase1_riemannian | mean | 0.5181 | 0.4984 | 0.5367 | 10000 | 20261121 | patient | percentile bootstrap |
| phase1_riemannian | median | 0.5250 | 0.5000 | 0.5500 | 10000 | 20261121 | patient | percentile bootstrap |

The permutation assumptions require within-patient label exchangeability under the null and do not make overlapping LOSO training sets independent.

## 8. Patient variability and feature stability

Amplitude, channel variance, band power, descriptive PCA, fold-pair Riemannian coordinate overlap, and CSP activation-pattern similarity are provided in the Phase 2 generalization files and figures. Embeddings are descriptive, not biological proof. CSP component indices are not electrode importance.

**RQ2 conclusion:** Riemannian features had the largest Phase 1 mean, but CSP had the lowest between-patient score dispersion and no feature-family contrast survived multiplicity correction. The evidence supports patient heterogeneity, not a statistically superior representation.

## 9. Patient-specific calibration methodology

Balanced target calibration uses 2+2, 4+4, or 6+6 labelled trials, repeated with 20 deterministic seeds in FULL mode. Calibration IDs and untouched test IDs are stored for every repetition. Strategies are source only, unweighted source+target, target only, and target-weighted source+target. Target weighting gives the small target set total weight equal to all source trials; it is predeclared domain weighting, not selected using target-test performance.

## 10. Calibration sample efficiency and results

| calibration_trials | strategy | mean_balanced_accuracy | sd_balanced_accuracy | mean_gain | median_gain | improved | worsened | unchanged | patients |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | target_weighted | 0.4981 | 0.0363 | 0.0085 | 0.0153 | 26 | 21 | 0 | 47 |
| 8 | target_weighted | 0.4986 | 0.0404 | 0.0104 | 0.0031 | 25 | 22 | 0 | 47 |
| 12 | target_weighted | 0.4924 | 0.0484 | 0.0028 | 0.0161 | 25 | 22 | 0 | 47 |

Matched patient-level gains always compare identical untouched trials. Positive and negative patient outcomes are both retained.

**RQ3–RQ4 conclusion:** target weighting produced small mean gains but did not improve patients consistently. It helped 25–26 and harmed 21–22 patients depending on size. There was no monotonic dose response or supported plateau/minimum: 12 trials was not better than 8. Statistical support for calibration improvement: **False**.

## 11. Paired statistical comparisons

| a_trials | b_trials | patients | mean_difference | median_difference | rank_biserial | ci95_low | ci95_high | p_value | p_holm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 4 | 47 | 0.0085 | 0.0153 | 0.1090 | -0.0108 | 0.0280 | 0.5151 | 1.0000 |
| 0 | 8 | 47 | 0.0104 | 0.0031 | 0.1073 | -0.0111 | 0.0329 | 0.5220 | 1.0000 |
| 0 | 12 | 47 | 0.0028 | 0.0161 | 0.0071 | -0.0198 | 0.0266 | 0.9662 | 1.0000 |
| 4 | 8 | 47 | 0.0005 | 0.0035 | 0.0647 | -0.0064 | 0.0073 | 0.6993 | 1.0000 |
| 8 | 12 | 47 | -0.0062 | -0.0016 | -0.2757 | -0.0122 | -0.0002 | 0.0999 | 0.4993 |

Wilcoxon tests pair repetition-averaged patient results. Rank-biserial effects, patient-bootstrap intervals and Holm-adjusted p-values are reported. These are exploratory rather than clinical efficacy tests.

## 12. Uncertainty estimation

Sigmoid and isotonic calibration use source-patient grouped out-of-fold decision scores only. No target labels enter probability calibration.

| method | brier_score | log_loss | ece |
| --- | --- | --- | --- |
| isotonic | 0.2567 | 0.7077 | 0.1023 |
| sigmoid | 0.2547 | 0.7028 | 0.0902 |
| uncalibrated | 0.2622 | 0.7191 | 0.1329 |

Risk–coverage curves report both retained coverage and selective risk. No confidence threshold is claimed safe for care.

**RQ5 conclusion:** sigmoid calibration improved Brier score, log loss and ECE descriptively relative to uncalibrated logistic probabilities, but selective accuracy did not rise consistently as coverage decreased. Confidence therefore did not reliably identify a high-accuracy subset.

## 13. Stroke-specific analysis

The official participant table provides paralysis side for 47 eligible rows. The mapping is: left paralysis -> left-hand imagery affected; right paralysis -> right-hand imagery affected.

| condition | calibration_trials | hand_status | recall |
| --- | --- | --- | --- |
| phase2_zero_shot | 0 | affected | 0.4053 |
| phase2_zero_shot | 0 | unaffected | 0.5734 |
| target_weighted | 4 | affected | 0.5041 |
| target_weighted | 4 | unaffected | 0.4922 |
| target_weighted | 8 | affected | 0.5060 |
| target_weighted | 8 | unaffected | 0.4912 |
| target_weighted | 12 | affected | 0.4990 |
| target_weighted | 12 | unaffected | 0.4859 |

Hand-level trials are repeated within patients; this descriptive analysis does not infer impairment from classifier outputs.

## 14. Discussion and contribution

The supported contribution is a systematic evaluation of zero-shot generalization, calibration sample efficiency, patient heterogeneity, and uncertainty—not a new decoding algorithm. Numerical improvements are interpreted only with their patient consistency, confidence interval, and multiplicity-adjusted test.

## 15. Limitations

There are only 40 trials per patient. Calibration reduces test-set size, and repetitions reuse trials. Source models share most training patients. The released EEG was already preprocessed; medication, fatigue, lesion anatomy, and recording quality may confound variability. The target-weighting rule and 20-coordinate selector are predeclared but not guaranteed optimal. Probability calibration is evaluated retrospectively and is not a safety claim.

## 16. Research contribution and future work

Future work should pre-register adaptation rules, validate on a separate hospital/device cohort, collect more target calibration trials, and use hierarchical uncertainty models. Prospective rehabilitation benefit remains untested.

## 17. Conclusion

The evidence above answers all five research questions at the patient level. Cross-patient decoding was not distinguishable from the tested null. Calibration effects were small, heterogeneous and non-significant after correction; more calibration trials did not yield monotonic improvement. Source-only sigmoid probability calibration improved descriptive reliability metrics, but uncertainty ranking did not produce a dependable selective-prediction benefit. The contribution is therefore a rigorous negative/inconclusive calibration study and a reproducible framework for future external validation—not evidence of reliable decoding, clinical validity, or therapeutic efficacy.

## 18. References

1. Liu et al. (2024), *Scientific Data*, doi:10.1038/s41597-023-02787-8.
2. Liu2024 Figshare dataset v5, doi:10.6084/m9.figshare.21679035.v5.
3. Phase 1 report: `../../method_comparison/research_report.md`.
