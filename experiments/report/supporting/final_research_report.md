# Cross-patient motor imagery research report

FULL EVALUATION COMPLETE

Available run: **Liu2024 / FULL**. Complete requested run: True.

## Abstract

This offline prototype tests patient-independent hand motor imagery classification. Only measured outputs below are reported; synthetic and QUICK runs are engineering checks.

## Introduction

EEG reflects electrical activity recorded at the scalp. Generalizing across patients is harder than splitting trials from the same patient.

## Research question

Can training on other patients predict left versus right imagery for an unseen patient?

## Dataset description

Source: Liu2024. Included subjects: [1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 50]. Trials: 1880. See dataset_overview.json for exact counts, channel names, checksums and exclusions.

## Methodology

All comparisons share LeaveOneGroupOut outer folds. No metadata or patient ID enters the signal tensor. Model definitions are predeclared.

## Preprocessing

Source epochs use the configured MI window. Per-trial Butterworth SOS zero-phase filtering and polyphase resampling are serialized inside each fitted pipeline. FBCSP applies only its own subbands.

## Feature extraction methods

MNE OAS-regularized log-variance CSP; separate CSP per filter-bank band; pyRiemann OAS covariance and training-reference tangent mapping.

## Classifiers

Shrinkage LDA, logistic regression, linear SVM, RBF SVM. Uncalibrated decision scores are never displayed as confidence probabilities.

## Feature selection

None, ANOVA, mutual information, L1 coefficient ranking and extra-trees SelectFromModel. All fitted inside folds; selected indices/counts recorded.

## Hyperparameter optimization

GridSearchCV (QUICK) or bounded RandomizedSearchCV (FULL) uses patient-grouped inner folds and balanced accuracy. The default comparison is untuned. Full grids are intentionally more expensive.

## Validation strategy

Outer LeaveOneGroupOut; inner GroupKFold with up to 3 folds. Expected patients per method: 47. See completion.json for missing methods/patients. Features, scaling, selection and classifiers fit only within training boundaries.

## Evaluation metrics

Report mean patient balanced accuracy separately from pooled trial metrics. Precision, recall and F1 treat RIGHT as positive. Undefined ROC-AUC is null.

## Actual experimental results

| Model | Patients | Mean patient BA | Pooled BA |
| --- | --- | --- | --- |
| band_beta | 47 | 0.5016 | 0.5016 |
| band_combined | 47 | 0.509 | 0.509 |
| band_mu | 47 | 0.5106 | 0.5106 |
| csp_lda | 47 | 0.509 | 0.509 |
| csp_linear_svm | 47 | 0.5096 | 0.5096 |
| csp_logistic | 47 | 0.509 | 0.509 |
| csp_rbf_svm | 47 | 0.5032 | 0.5032 |
| features_csp | 47 | 0.509 | 0.509 |
| features_fbcsp | 47 | 0.5037 | 0.5037 |
| features_riemannian | 47 | 0.5181 | 0.5181 |
| selection_anova | 47 | 0.4915 | 0.4915 |
| selection_l1 | 47 | 0.4872 | 0.4872 |
| selection_mi | 47 | 0.508 | 0.508 |
| selection_model | 47 | 0.5021 | 0.5021 |
| selection_none | 47 | 0.5037 | 0.5037 |
| tuning_default | 47 | 0.509 | 0.509 |
| tuning_nested | 47 | 0.5085 | 0.5085 |

## Model comparison

Exploratory comparisons only. No best-model selection is claimed as an unbiased prospective estimate.

## Patient-level analysis

See patient_error_analysis.csv, predictions.csv and selection_stability.json. Differences are descriptive; no clinical cause is inferred. Decision-score scales differ across models.

## Statistical analysis

| experiment | a | b | patients | mean_difference | rank_biserial | ci95_low | ci95_high | p_value | p_holm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | csp_lda | csp_linear_svm | 47 | -0.00053 | -0.09524 | -0.00426 | 0.00266 | 0.83303 | 1.0 |
| baseline | csp_lda | csp_logistic | 47 | 0.0 | 0.33333 | -0.00372 | 0.0032 | 0.37088 | 1.0 |
| baseline | csp_lda | csp_rbf_svm | 47 | 0.00585 | 0.12195 | -0.01277 | 0.02447 | 0.50062 | 1.0 |
| baseline | csp_linear_svm | csp_logistic | 47 | 0.00053 | 0.52381 | -0.00213 | 0.00266 | 0.24229 | 1.0 |
| baseline | csp_linear_svm | csp_rbf_svm | 47 | 0.00638 | 0.11795 | -0.01278 | 0.025 | 0.51994 | 1.0 |
| baseline | csp_logistic | csp_rbf_svm | 47 | 0.00585 | 0.10796 | -0.01383 | 0.02553 | 0.56142 | 1.0 |
| feature | features_csp | features_fbcsp | 47 | 0.00532 | 0.06131 | -0.02394 | 0.03511 | 0.72601 | 1.0 |
| feature | features_csp | features_riemannian | 47 | -0.00904 | -0.15563 | -0.03191 | 0.01436 | 0.38485 | 1.0 |
| feature | features_fbcsp | features_riemannian | 47 | -0.01436 | -0.21142 | -0.04415 | 0.01543 | 0.22661 | 1.0 |
| frequency | band_beta | band_combined | 47 | -0.00745 | -0.07539 | -0.02819 | 0.01277 | 0.68896 | 1.0 |
| frequency | band_beta | band_mu | 47 | -0.00904 | -0.12791 | -0.03457 | 0.01702 | 0.46377 | 1.0 |
| frequency | band_combined | band_mu | 47 | -0.0016 | -0.03415 | -0.02074 | 0.01757 | 0.85052 | 1.0 |
| selection | selection_anova | selection_l1 | 47 | 0.00426 | 0.01341 | -0.01915 | 0.02926 | 0.94102 | 1.0 |
| selection | selection_anova | selection_mi | 47 | -0.01649 | -0.18261 | -0.04149 | 0.00904 | 0.28541 | 1.0 |
| selection | selection_anova | selection_model | 47 | -0.01064 | -0.14396 | -0.03351 | 0.01117 | 0.4159 | 1.0 |
| selection | selection_anova | selection_none | 47 | -0.01223 | -0.11667 | -0.03778 | 0.01277 | 0.52496 | 1.0 |
| selection | selection_l1 | selection_mi | 47 | -0.02074 | -0.35628 | -0.04096 | -0.00213 | 0.05433 | 1.0 |
| selection | selection_l1 | selection_model | 47 | -0.01489 | -0.13621 | -0.03883 | 0.00851 | 0.44127 | 1.0 |
| selection | selection_l1 | selection_none | 47 | -0.01649 | -0.13171 | -0.04628 | 0.0117 | 0.46778 | 1.0 |
| selection | selection_mi | selection_model | 47 | 0.00585 | 0.07782 | -0.01383 | 0.02555 | 0.66328 | 1.0 |
| selection | selection_mi | selection_none | 47 | 0.00426 | 0.04268 | -0.02287 | 0.02979 | 0.81384 | 1.0 |
| selection | selection_model | selection_none | 47 | -0.0016 | 0.00244 | -0.02234 | 0.02021 | 0.98926 | 1.0 |
| tuning | tuning_default | tuning_nested | 47 | 0.00053 | -0.08966 | -0.01384 | 0.01703 | 0.66804 | 1.0 |

Wilcoxon comparisons use Holm correction across all computed pairs; intervals bootstrap paired patient differences. Shared training sets and repeated exploratory comparisons limit inference.

## Figures

- [baseline_comparison](../../method_comparison/figures/baseline_comparison.png)
- [confusion_roc_band_beta](../../method_comparison/figures/confusion_roc_band_beta.png)
- [confusion_roc_band_combined](../../method_comparison/figures/confusion_roc_band_combined.png)
- [confusion_roc_band_mu](../../method_comparison/figures/confusion_roc_band_mu.png)
- [confusion_roc_csp_lda](../../method_comparison/figures/confusion_roc_csp_lda.png)
- [confusion_roc_csp_linear_svm](../../method_comparison/figures/confusion_roc_csp_linear_svm.png)
- [confusion_roc_csp_logistic](../../method_comparison/figures/confusion_roc_csp_logistic.png)
- [confusion_roc_csp_rbf_svm](../../method_comparison/figures/confusion_roc_csp_rbf_svm.png)
- [confusion_roc_features_csp](../../method_comparison/figures/confusion_roc_features_csp.png)
- [confusion_roc_features_fbcsp](../../method_comparison/figures/confusion_roc_features_fbcsp.png)
- [confusion_roc_features_riemannian](../../method_comparison/figures/confusion_roc_features_riemannian.png)
- [confusion_roc_selection_anova](../../method_comparison/figures/confusion_roc_selection_anova.png)
- [confusion_roc_selection_l1](../../method_comparison/figures/confusion_roc_selection_l1.png)
- [confusion_roc_selection_mi](../../method_comparison/figures/confusion_roc_selection_mi.png)
- [confusion_roc_selection_model](../../method_comparison/figures/confusion_roc_selection_model.png)
- [confusion_roc_selection_none](../../method_comparison/figures/confusion_roc_selection_none.png)
- [confusion_roc_tuning_default](../../method_comparison/figures/confusion_roc_tuning_default.png)
- [confusion_roc_tuning_nested](../../method_comparison/figures/confusion_roc_tuning_nested.png)
- [feature_comparison](../../method_comparison/figures/feature_comparison.png)
- [feature_distribution](../../method_comparison/figures/feature_distribution.png)
- [frequency_comparison](../../method_comparison/figures/frequency_comparison.png)
- [frequency_spectrum](../../method_comparison/figures/frequency_spectrum.png)
- [model_comparison](../../method_comparison/figures/model_comparison.png)
- [patient_performance](../../method_comparison/figures/patient_performance.png)
- [raw_vs_filtered](../../method_comparison/figures/raw_vs_filtered.png)
- [selection_comparison](../../method_comparison/figures/selection_comparison.png)
- [training_time](../../method_comparison/figures/training_time.png)
- [trial_distribution](../../method_comparison/figures/trial_distribution.png)
- [trial_examples](../../method_comparison/figures/trial_examples.png)
- [tuning_comparison](../../method_comparison/figures/tuning_comparison.png)

## Limitations

No clinical validation, stimulation, acquisition or proven rehabilitation benefit. EDFs are preprocessed and artifact-contaminated; source event metadata are shared across subjects. Known derived patients are excluded. Model scores are not calibrated confidence. QUICK and synthetic results cannot answer the clinical research question.

## Conclusion

The tables document measured patient-independent performance for this predeclared suite. External validation remains necessary.

## References

[Liu et al., Scientific Data](https://doi.org/10.1038/s41597-023-02787-8); [MOABB Liu2024](https://moabb.neurotechx.com/docs/generated/moabb.datasets.Liu2024.html).
