# Predeclared experiment protocol

A: CSP with LDA, logistic, linear SVM and RBF SVM; same combined frequency band and no selection.

B: mu, beta and combined bands with CSP/LDA. Frequencies are fixed before observing held-out performance.

C: CSP, FBCSP and Riemannian tangent space with logistic regression and no selection, isolating feature-family changes.

D: FBCSP/logistic with none, ANOVA, mutual information, L1 ranking and tree importance selection. QUICK selects four features (capped to available dimensions). FULL searches declared counts including all. Fold-specific feature indices/counts are saved. Comparing CSP index overlap is not electrode stability.

E: default CSP/logistic versus nested search. Default means no inner optimization; it still fits all transformations only on outer training patients.

F: derive patient error tables, hand-specific recall, class counts, decision scores and selection-index overlap from saved out-of-fold predictions. Patient averages across methods are descriptive and can over-weight repeated baseline configurations. No clinical interpretation is inferred.

The all-method protocol has 17 configurations. Baseline, band, feature-family and selector comparisons use fixed predeclared parameters; this isolates the named factor and avoids repeating identical optimization work. The explicit nested-tuning condition is the one optimized model in the suite. QUICK uses the first four eligible installed subjects and two tuning candidates. The deterministic synthetic fixture uses four generated groups. FULL uses every eligible patient and seeded RandomizedSearchCV capped at eight parameter combinations per outer fold. This cap keeps the multi-dimensional grid from exploding; increase it explicitly for a separate protocol. Inner splits default to three, limited by training-patient availability. Outer folds are always LeaveOneGroupOut.

Metrics are recorded for each held-out patient. Summary standard deviation uses ddof=1. Pooled precision/recall/F1 use right as positive, with zero_division=0 documented. Missing ROC-AUC is null when there are no usable scores or only one truth class; group-validation protocols normally reject single-class patients instead.

Statistics pair identical subjects within an experiment. Wilcoxon uses an approximate null with zeros dropped; all-zero differences receive p=1 and effect=0. Holm correction covers all computed pairwise tests. Bootstraps resample patients, not trials. Small QUICK samples make asymptotic p-values unreliable; they exercise code only. Shared training data across outer folds limit independence assumptions.

Every run records full configuration, versions, hashes, exact subjects and mode. `completion.json` records missing patients and methods after a time-bounded run. Figures and reports never fill missing performance with simulated values.
