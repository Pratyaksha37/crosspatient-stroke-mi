# Mathematical foundations for an AI student

## EEG, samples and epochs

EEG electrodes measure voltage differences at the scalp. A sampling frequency of 500 Hz means one sample every 2 ms. A four-second window therefore has 2,000 samples when represented as the half-open interval [0,4). An epoch is one such trial window, preserving its class and patient identity. In Python, X has shape (trials, channels, samples); patient metadata belongs beside X, not among its channels.

Motor imagery can change oscillatory power in sensorimotor rhythms. Mu (8–13 Hz) and beta (13–30 Hz) are conventional bands, not unique signatures of successful imagery or recovery. A bandpass attenuates signals outside a chosen interval. Nyquist requires the highest retained frequency below half the sampling rate.

Butterworth filters have smooth passbands. SOS form improves numerical stability. A fourth-order lowpass prototype becomes an eighth-order bandpass transfer function; forward/backward application squares its magnitude response and removes phase delay. It is acausal: future samples are used. Reflection padding reduces edge discontinuities but does not eliminate boundary uncertainty. Polyphase resampling includes anti-alias filtering; slicing every second sample without filtering would alias high-frequency noise.

## Covariance and shrinkage

For a centered trial matrix Z with C channels and T samples, S = ZZᵀ/(T−1) summarizes how channel amplitudes co-vary. With short/noisy recordings S can be poorly conditioned. Shrinkage forms a weighted combination of S and a scaled identity matrix. OAS estimates the weighting from training observations, producing positive definite covariance estimates suitable for eigendecompositions and logarithms. Covariances computed independently per trial are not a population standardizer.

## Common Spatial Patterns

Let C₀ and C₁ be class-average covariance estimates. CSP seeks spatial projections w maximizing wᵀC₀w / wᵀ(C₀+C₁)w. This yields a generalized eigenproblem. Filters near the two ends of the spectrum emphasize variance differences between classes. Features are logarithms of projected trial power. The logarithm reduces skew and turns multiplicative scale changes into additive offsets.

CSP uses class labels. Fitting it before cross-validation would reveal test-class structure and inflate accuracy. A spatial filter combines electrodes; a component index does not denote one electrode. Spatial patterns are interpretable only with care and have arbitrary sign/scale. Across folds, component order and basis can change.

Filter Bank CSP repeats CSP in several frequency intervals and concatenates the feature vectors. This expands dimensionality and creates correlated features, motivating fold-fitted selection and regularization. Filtering the signal once at 8–30 Hz and then again per band unnecessarily modifies band-edge response, so this implementation avoids that extra combined filter.

## Riemannian tangent features

Positive definite covariance matrices form a curved space. A training reference R is estimated by a Riemannian mean. Conceptually, each matrix C is whitened around R and mapped using log(R⁻¹ᐟ² C R⁻¹ᐟ²). Vectorizing the symmetric result (with the appropriate off-diagonal weighting) produces C(C+1)/2 Euclidean coordinates. A linear classifier can then work with covariance geometry. pyRiemann implements the geometry; it is not replaced by a fake covariance flattening fallback.

The tangent reference is learned. Fitting it using held-out patients, or enabling test-batch reference updates, would change the strict inductive protocol. Hence `tsupdate=False`.

## Classifiers and feature selection

LDA estimates class means and a shared covariance, giving a linear decision boundary under a Gaussian model. Shrinkage helps when features outnumber stable observations. Logistic regression optimizes log loss with L1 or L2 regularization; C controls inverse regularization strength. Linear SVM maximizes a regularized margin. RBF SVM uses a kernel exp(−gamma ||x−x′||²) to express nonlinear boundaries. Scaling matters for penalty and kernel distances.

ANOVA ranks each feature by between-class separation relative to within-class variability. Mutual information estimates dependence without assuming a linear relationship. L1 coefficients can suppress features; here SelectFromModel ranks absolute fitted coefficients and retains a controlled top count. A tree-based model ranks impurity-based importances, which can be biased and should not be treated as causal biology.

Selection is supervised training. Even selecting just two features using all labels before splitting is leakage. Scaling and selection therefore stay in the cloned pipeline during every inner and outer fit.

## Validation, metrics and statistics

A trial-random split puts the same patient's characteristic noise and physiology into both train and test. LeaveOneGroupOut asks the actual research question by excluding that patient entirely. Nested validation separates parameter selection (inner folds) from performance assessment (outer folds).

Accuracy is correct predictions / trials. Balanced accuracy = (left recall + right recall)/2, assigning equal importance to both classes. Precision answers how many predicted right trials were right; recall answers how many actual right trials were recovered. F1 is their harmonic mean. ROC-AUC measures score ordering, not calibration. A decision score of 3 is not a 95% probability.

Mean patient balanced accuracy weights patients equally. Pooled trial metrics weight trials; with unequal trial counts they differ. Standard deviation describes patient variability. A bootstrap interval resamples patients to describe sampling variability, subject to dependence assumptions. A Wilcoxon paired test uses ranks of nonzero patient-wise differences. Holm correction adjusts multiple p-values to control family-wise error under its assumptions. Statistical differences in decoding do not prove rehabilitation benefit.
