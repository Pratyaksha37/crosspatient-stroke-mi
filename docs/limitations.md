# Limitations

This is an offline methodological prototype. There is no evidence from this implementation of rehabilitation efficacy, clinical diagnostic value, safe stimulation, or prospective real-time operation.

The public EDFs have already been processed. Their filter details and artifact history are not fully recoverable from EDF headers. No additional learned artifact rejection is claimed. Per-epoch zero-phase filtering and reflective boundaries can distort edge power. Actual montage digitizations are not used in the illustrative standard-location plots.

The pinned MOABB 1.2.0 API has known event bugs; the audited reader explicitly corrects them using the source TSV and imagery marker value. The code does not simply trust that loader's labels or interval. Known derived subjects are excluded; byte hashes do not detect all possible reprocessed duplicates.

Source events are shared across participants. The loader checks marker counts and schema, but historical annotation correctness ultimately depends on the data release. Alternating imagery order and video guidance may introduce confounds. Public participant characteristics are not used for clinical subgroup explanations.

QUICK uses a small ordered subset solely for debugging. Synthetic data have an artificial class signal and cannot support biomedical conclusions. FULL searches a limited, seeded candidate budget rather than proving global hyperparameter optimality. The whole suite can require substantial laptop time.

No patient-domain probability calibration is established. Decision scores are displayed without probabilistic interpretation. Fold-specific score scales make pooled ROC descriptive. Wilcoxon and patient bootstrap outputs are exploratory; shared outer-training sets and small samples weaken independence/asymptotic assumptions.

Feature index overlap across folds is not stability of anatomical importance. L1 top-k may retain zero coefficients when few survive, and tree importances have known biases. Choosing a model based on the final table and reporting its same score as unbiased would require additional model-selection validation.

No external dataset, unseen hospital or prospective patient cohort is evaluated. Final verification status and unavailable experiments are recorded separately in docs/verification.md and experiments/reports. No unavailable performance values are imputed.
