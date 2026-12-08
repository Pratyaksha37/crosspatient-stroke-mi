# Cross-Patient Motor Imagery Decoding in Acute Stroke: An Honest Evaluation

**Question.** Can a model trained on EEG from some stroke patients tell whether a *new, unseen* patient is imagining moving the left or the right hand?

**Short answer.** Only barely. The best leakage-safe model reaches a mean balanced accuracy of **0.545** across 47 unseen patients, where chance is 0.50. That is statistically above chance but far too weak to drive rehabilitation feedback. The same code reaches **0.71** on healthy volunteers, so the weak result reflects the stroke recordings, not a bug in the pipeline.

All numbers below are measured from saved outputs in `experiments/`. Nothing is estimated or invented. Figures are in [`figures/`](figures/), and older, more detailed reports are in [`supporting/`](supporting/).

---

## Key findings

1. **Cross-patient decoding barely beats a coin flip.** The best model (Riemannian tangent space + logistic regression, with each patient's data re-centred without labels) scored **0.545** (95% CI 0.521–0.569). Shuffling the labels 200 times gave a null of 0.500, whose 95th percentile was 0.522 (p = 0.005). I chose this model after comparing several, so that p-value is optimistic.
2. **The original 17-method comparison was comparing noise.** Every combination of features, band, selector, classifier and tuning scored between 0.487 and 0.518, and no difference survived multiple-comparison correction.
3. **Even within one patient the signal is weak.** Training and testing on a patient's own 40 trials gave only about 0.53 on average. **7 of 47** patients beat their own shuffled-label test, against about 2 expected by luck.
4. **The textbook brain signature is missing.** Right-hand imagery should lower mu power over C3 relative to C4. Only **24 of 47** stroke patients show that direction, against **38 of 50** healthy volunteers.
5. **What little signal exists comes from the motor strip, not the eyes.** Motor channels in 8–30 Hz decoded best (0.554). Frontal (eye) and posterior (visual) channels decoded worse, and slow 1–8 Hz activity over the motor strip was at chance.
6. **Fancier models did not help.** Random Forest and gradient boosting scored about 1.00 on training patients and 0.515–0.540 on the unseen patient, which is classic overfitting. Aligning patients by lesion side did nothing (0.542). Calibrating on 4–12 trials from the new patient gained at most 1 percentage point and made about half the patients worse.
7. **The pipeline works.** On 50 healthy PhysioNet volunteers, with the same electrodes, band and code and about 45 trials each, it reached **0.71** cross-subject. 34 of 50 people cleared the single-person chance range, against 8 of 47 stroke patients.

![Healthy vs stroke](figures/01_healthy_vs_stroke.png)

---

## What surprised me

I expected the classic CSP + LDA pipeline to be the dependable baseline. On stroke data it sat exactly at chance (0.497), across patients and almost within patients too. On healthy data, the same CSP + LDA was the best model (0.71). The method is fine; the stroke recordings carry very little consistent left/right information.

The one thing that helped was not a cleverer classifier but a simple, label-free step: re-centring each person's covariance matrices on that person's own average before training. It added about 2 points on stroke data and about 5–9 points on healthy data. That says much of the difficulty is that every person's EEG "lives in a different place" (domain shift), and fixing that matters more than the choice of model.

When I first saw within-patient accuracy near 0.53 and no C3/C4 lateralisation, I assumed I had a bug. I checked these things and ruled them out:

- **Labels:** perfectly balanced, 940 left and 940 right.
- **Trial order:** strictly alternating left/right in every patient.
- **Shuffled-label runs:** centred on 0.50, as they should be.
- **Chronological split:** training on the first half of trials and testing on the second gave 0.545, so this is not a cross-validation artifact.
- **The healthy-volunteer control:** it settled the question, because the identical code finds a clear signal there.

I also expected that strokes on different sides of the brain might cancel the signal out when patients are pooled. I tested that directly by mirroring the electrodes of left-paralysed patients, and it made no difference. That idea was wrong.

---

## 1. Data

**Main dataset.** Liu et al. (2024), *An EEG motor imagery dataset for brain computer interface in acute stroke patients*:

- **Recording:** 29 scalp channels at 500 Hz.
- **Trials:** 40 trials per patient (20 left, 20 right), each with a 4-second imagery window, guided by a video of a moving hand.
- **Patients:** the release has 50 patients. Three are reprocessed duplicates (5, 15 and 49) and are excluded, leaving **47 patients and 1,880 trials**.
- **Loading:** the installed MOABB 1.2.0 loader has known event/label problems, so trials are read with an audited EDF reader that takes labels from the source files. See [`docs/dataset_audit.md`](../../docs/dataset_audit.md).

The classes are perfectly balanced, so accuracy and balanced accuracy coincide here. The trap in this dataset is not class imbalance. It is the tiny number of trials per person and the large differences between people.

**Control dataset.** PhysioNet EEG Motor Movement/Imagery Database (Schalk et al., 2004):

- **Subjects:** healthy volunteers 1–50, imagined left vs right hand (runs 4, 8 and 12), about 45 trials each at 160 Hz.
- **Electrodes:** the same 29 positions as Liu2024 (10-10 equivalents: T3→T7, T4→T8, T5→P7, T6→P8).
- **Purpose:** it serves only as a positive control, to show the pipeline can find a signal when one exists.

## 2. Preprocessing

- **Supplied data:** the Liu2024 files are already baseline-corrected and 0.5–40 Hz filtered. No extra ICA or re-referencing is applied.
- **Filtering:** a 4th-order zero-phase Butterworth band-pass to 8–30 Hz (mu + beta), plus separate 8–13 Hz and 13–30 Hz bands for the band-power features. Then resampling to 250 Hz.
- **Covariance:** one shrinkage (OAS) covariance matrix per trial.
- **Leakage control:** anything learned from data (CSP filters, the tangent-space reference point, scalers, classifiers) is fitted **inside each training fold only**.
- **Re-centring:** each patient's covariances are whitened by that patient's own Riemannian mean. This uses that patient's **unlabeled** trials, which makes it transductive: a real system would first need a short unlabeled recording from the new patient. Results are reported with and without it.

## 3. Models

| Family | Features | Classifier |
|---|---|---|
| Classic | CSP (6 filters, log-variance) | Shrinkage LDA |
| Riemannian | Tangent-space projection of covariances | Logistic regression (L2, C = 0.1) |
| Simple, interpretable | Log band power at FC3/FC4/C3/C4/CP3/CP4 | Logistic regression |
| Tree ensembles | Tangent space | Random Forest (unlimited / min 20 per leaf), gradient boosting (default / regularised) |
| Method comparison | CSP, filter-bank CSP, Riemannian × 3 bands × 5 selectors | LDA, logistic, linear SVM, RBF SVM; default and nested tuning |

## 4. Validation

- **Across patients:** leave-one-patient-out, giving 47 folds for stroke and 50 for healthy. The held-out patient's trials never touch training, tuning or feature fitting. Automated tests check this group separation.
- **Within a patient:** 10 × 5-fold stratified cross-validation on that patient's 40 trials, plus a chronological first-half → second-half split.
- **Significance:** label permutation, not just comparison with 0.5:
  - 1,000 shuffles per patient for the within-patient tests
  - 200 shuffles of the entire 47-fold evaluation (labels shuffled inside each patient) for the cross-patient tests
- **Single-person chance range:** with 40 balanced trials, a coin flip lands between about 0.35 and 0.65 (95%). So any one patient's score is very noisy, and only means across many patients are informative.

## 5. Results

### 5.1 Is there a signal within one patient?

![Within-patient](figures/06_within_patient.png)

| | Stroke (47) | Healthy (50) |
|---|---|---|
| Mean within-patient accuracy (Riemannian + LR) | 0.530 | 0.642 |
| Beat their own shuffled-label test (p < 0.05) | 7 | 19 |
| Expected by luck | 2.4 | 2.5 |

For most stroke patients, even a model trained on their own trials finds nothing.

### 5.2 Is the expected brain pattern there?

![Brain pattern](figures/02_brain_pattern.png)

The healthy group shows the textbook pattern in 38 of 50 people (sign test p = 0.0002). The stroke group shows it in 24 of 47, which is exactly a coin flip (p = 0.50). The pattern is equally absent in left-paralysed (13/25) and right-paralysed (11/22) patients.

### 5.3 Cross-patient decoding

![Everything tried](figures/03_everything_tried.png)

| Model (stroke, leave-one-patient-out) | Mean balanced accuracy | 95% CI | Patients ≥ 0.65 |
|---|---|---|---|
| **Riemannian + LR, re-centred** | **0.545** | 0.521–0.569 | 8 / 47 |
| Riemannian + LR, re-centred, lesion-mirrored | 0.542 | 0.517–0.569 | 7 / 47 |
| Random Forest (min 20 per leaf), re-centred | 0.540 | 0.518–0.562 | 5 / 47 |
| Riemannian + LR, raw | 0.527 | 0.507–0.547 | 4 / 47 |
| C3/C4 band power + LR, per-patient z | 0.518 | 0.493–0.544 | 3 / 47 |
| Best of original 17-method comparison (Riemannian) | 0.518 | — | — |
| CSP + LDA (raw or re-centred) | 0.497 | 0.478–0.515 | 0–1 / 47 |

Calibrating on a few of the new patient's own trials gave the following gains over no calibration:

| Calibration trials | Gain |
|---|---|
| 4 | +0.85 points |
| 8 | +1.04 points |
| 12 | +0.28 points |

It made 21–22 of 47 patients worse, and no comparison survived correction. The model used for those calibration experiments, which had no re-centring, scored 0.489 without calibration (permutation p = 0.84). Details are in [`supporting/research_extension_report.md`](supporting/research_extension_report.md).

### 5.4 Simple vs complex models

![Overfitting](figures/04_overfitting.png)

The tree ensembles fit the training patients almost perfectly and generalise worse than plain logistic regression. The unlimited Random Forest is significantly worse (paired Wilcoxon p = 0.008). Limiting leaf size closes most of the gap but never beats the linear model. The forests' training scores are inflated, because each tree has already seen most of the training trials.

### 5.5 Where does the signal come from?

![Signal origin](figures/05_signal_origin.png)

The task was video-guided, so eye movements or visual responses could in principle leak the class. They do not explain the result: the motor strip at 8–30 Hz is best (0.554), while posterior/visual channels (0.531) and slow activity over the motor strip (0.509) are weaker. A small effect in frontal 1–8 Hz channels (0.531) means a minor eye-movement contribution cannot be completely ruled out.

### 5.6 Positive control: healthy volunteers

| Model (healthy, leave-one-subject-out) | Mean balanced accuracy | 95% CI | Subjects ≥ 0.65 |
|---|---|---|---|
| CSP + LDA, re-centred | **0.710** | 0.673–0.747 | 34 / 50 |
| Riemannian + LR, re-centred | 0.694 | 0.655–0.733 | 31 / 50 |
| Riemannian + LR, raw | 0.640 | 0.605–0.677 | 22 / 50 |
| CSP + LDA, raw | 0.620 | 0.587–0.654 | 18 / 50 |

Label permutation gave p = 0.005, the smallest value 200 shuffles can produce. The two datasets also differ in recording equipment, sampling rate (160 vs 500 Hz), window length (3 vs 4 s) and cue type (on-screen target vs video). So the gap cannot be put down to stroke alone. It does show that the code finds the signal when it is there.

## 6. Interpretation

There is a small, statistically detectable, mostly motor-cortex left/right signal in these acute-stroke recordings. It is far too weak to be useful. At 0.545, roughly **9 of every 20** feedback events would show the wrong hand, and only 8 of 47 patients reach the 0.65 that a single person needs just to clear chance. Most of the signal comes from a minority of patients. How well a patient decodes on their own data correlates only weakly with how well they decode across patients (r = 0.17).

The bottleneck is the data, not the modelling. Every classifier, feature family, band, selector, tuning scheme, alignment and mirroring choice tried here lands within 0.05 of chance on stroke data. The same code works on healthy data.

## 7. Limitations

- **Noisy estimates.** There are 40 trials per patient, so each patient's score carries about ±0.15 of chance variation.
- **Selection after the fact.** The headline model was picked after comparing about six candidates, so its p-value is optimistic. A crude ×6 correction still leaves p ≈ 0.03, but the comparison is exploratory.
- **Transductive re-centring.** It needs unlabeled data from the new patient before use.
- **One site.** All data comes from one hospital with video-guided imagery. Results may differ for other sites, equipment, chronic stroke or different cueing.
- **Imperfect proxy.** Paralysis side was used as a stand-in for lesion side; some lesions (for example cerebellar or bilateral ones) do not map simply.
- **No published comparison.** I have not compared these numbers with those reported by the dataset's authors.
- **No clinical claims.** Nothing here is a diagnostic or therapeutic claim, and the demonstration app replays recorded data only.

## 8. If I did it again

- **Better transfer methods:** try stronger alignment and transfer, such as Riemannian Procrustes analysis or domain-adversarial training, still evaluated leave-one-patient-out.
- **Pre-screen patients:** check which patients are decodable inside the cross-validation, and report results for that subgroup separately.
- **Chronic stroke with simple cues:** test on a chronic-stroke dataset recorded with simple cues, to separate "acute stroke weakens the signal" from "this recording setup does".
- **Compare with the authors:** check these numbers against those the dataset's authors published, using the same evaluation scheme.

## Reproduce

These commands read cached epochs and run on a laptop CPU:

```bash
python -m src.experiments.signal_checks         # within-patient, brain pattern, signal origin, re-centring (~50 min)
python -m src.experiments.lesion_mirroring      # lesion-side mirroring (~40 min)
python -m src.experiments.tree_models           # Random Forest / gradient boosting (~3 min)
python -m src.experiments.healthy_control       # PhysioNet positive control (~50 min)
python -m src.visualization.report_figures      # figures from saved results (seconds)
```

## References

1. Liu, H. et al. (2024). An EEG motor imagery dataset for brain computer interface in acute stroke patients. *Scientific Data*. https://doi.org/10.1038/s41597-023-02787-8
2. Schalk, G. et al. (2004). BCI2000: a general-purpose brain-computer interface system. *IEEE Trans. Biomed. Eng.* 51(6), 1034–1043.
3. Goldberger, A. et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. *Circulation* 101(23), e215–e220.
4. Jayaram, V. & Barachant, A. (2018). MOABB: trustworthy algorithm benchmarking for BCIs. *J. Neural Eng.* 15, 066011.
5. Barachant, A. et al. (2012). Multiclass brain–computer interface classification by Riemannian geometry. *IEEE Trans. Biomed. Eng.* 59(4), 920–928.
6. Zanini, P. et al. (2018). Transfer learning: a Riemannian geometry framework with applications to brain–computer interfaces. *IEEE Trans. Biomed. Eng.* 65(5), 1107–1116.
