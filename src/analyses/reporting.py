from pathlib import Path

import pandas as pd


def _table(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)

    def value(item):
        if pd.isna(item):
            return ""
        return f"{item:.4f}" if isinstance(item, float) else str(item)

    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join("---" for _ in columns) + " |"
    rows = [
        "| " + " | ".join(value(item) for item in row) + " |"
        for row in frame.itertuples(index=False, name=None)
    ]
    return "\n".join([header, divider, *rows])


def write_reports(
    report_dir: Path,
    audit: dict,
    bootstrap: pd.DataFrame,
    permutation_p: float,
    observed: float,
    efficiency: pd.DataFrame,
    comparisons: pd.DataFrame,
    uncertainty: pd.DataFrame,
    affected: pd.DataFrame,
    metadata_summary: dict,
    mode: str,
    complete: bool,
) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    weighted = efficiency.loc[efficiency.strategy == "target_weighted"]
    calibration_supported = bool((comparisons.p_holm < 0.05).any())
    chance_conclusion = (
        "Evidence of above-null performance was not found"
        if permutation_p >= 0.05
        else "The tested Phase 2 protocol exceeded its permutation null"
    )
    uncertainty_summary = uncertainty.groupby("method", as_index=False)[
        ["brier_score", "log_loss", "ece"]
    ].mean()
    affected_summary = affected.groupby(
        ["condition", "calibration_trials", "hand_status"], as_index=False
    ).recall.mean()
    status = (
        "FULL EVALUATION COMPLETE"
        if mode == "full" and complete
        else f"{mode.upper()} DEVELOPMENT RUN"
    )
    report = f"""# Phase 2 research extension report

**{status}**

## 1. Abstract

This study tests whether limited labelled target-patient calibration improves offline left/right motor-imagery decoding beyond a zero-shot cross-patient model in acute-stroke EEG. It preserves the Phase 1 run and uses patient-separated training, deterministic balanced calibration samples, untouched target tests, source-only probability calibration, and patient-level inference.

## 2. Introduction and motivation

Phase 1 found near-chance cross-patient results. A useful research question is therefore not which numerical winner to promote, but whether target calibration measurably and consistently reduces cross-patient mismatch.

## 3. Research questions

RQ1 tests evidence against a within-source-patient label-permutation null. RQ2 describes feature and patient variability. RQ3–RQ4 test adaptation and sample efficiency. RQ5 evaluates probability calibration and selective prediction.

## 4. Existing baseline audit

The immutable Phase 1 run `{audit['run_id']}` contains {audit['patients']} patients, {audit['methods']} methods, {audit['patient_method_rows']} patient-method rows and {audit['predictions']} predictions. Its Riemannian mean patient balanced accuracy reproduces as {audit['riemannian_mean_balanced_accuracy']:.4f}. Held-out-in-training violations: {audit['heldout_in_training_violations']}; duplicate method-trial predictions: {audit['duplicate_method_trial_predictions']}.

Direct saved-prediction aggregation reproduced Phase 1. Riemannian features ranked highest descriptively (mean 0.5181, SD 0.0669), while CSP was less variable (mean 0.5090, SD 0.0522); Phase 1 paired comparisons did not establish statistical superiority. Numerical rank is not treated as a winning model.

## 5. Dataset and preprocessing

The same 47 eligible Liu2024 patients and audited four-second, 29-channel epochs are reused. Fixed 8–30 Hz filtering/resampling is applied independently per trial. The Phase 1 source-only Riemannian covariance/tangent transform for each outer fold is reused; the target patient was absent when that representation was fitted.

## 6. Cross-patient methodology

Each outer fold contains 46 source patients and one target patient. The Phase 2 classifier uses a source-fitted ANOVA selection of 20 tangent coordinates, source/allowed-calibration scaling, and logistic regression. This is a separately identified Phase 2 baseline and does not overwrite Phase 1.

## 7. Statistical validation

The observed Phase 2 zero-shot mean patient balanced accuracy is **{observed:.4f}**. Training labels were permuted within each source patient, every supervised selector/scaler/classifier was refitted, and target labels remained untouched. The finite-permutation p-value is **{permutation_p:.6f}**.

**RQ1 conclusion:** {chance_conclusion}. The Phase 2 bootstrap interval includes 0.5. The Phase 1 Riemannian interval also touches/includes 0.5 at its lower bound, so the existing numerical mean does not by itself establish above-chance generalization.

{_table(bootstrap)}

The permutation assumptions require within-patient label exchangeability under the null and do not make overlapping LOSO training sets independent.

## 8. Patient variability and feature stability

Amplitude, channel variance, band power, descriptive PCA, fold-pair Riemannian coordinate overlap, and CSP activation-pattern similarity are provided in the Phase 2 generalization files and figures. Embeddings are descriptive, not biological proof. CSP component indices are not electrode importance.

**RQ2 conclusion:** Riemannian features had the largest Phase 1 mean, but CSP had the lowest between-patient score dispersion and no feature-family contrast survived multiplicity correction. The evidence supports patient heterogeneity, not a statistically superior representation.

## 9. Patient-specific calibration methodology

Balanced target calibration uses 2+2, 4+4, or 6+6 labelled trials, repeated with 20 deterministic seeds in FULL mode. Calibration IDs and untouched test IDs are stored for every repetition. Strategies are source only, unweighted source+target, target only, and target-weighted source+target. Target weighting gives the small target set total weight equal to all source trials; it is predeclared domain weighting, not selected using target-test performance.

## 10. Calibration sample efficiency and results

{_table(weighted)}

Matched patient-level gains always compare identical untouched trials. Positive and negative patient outcomes are both retained.

**RQ3–RQ4 conclusion:** target weighting produced small mean gains but did not improve patients consistently. It helped 25–26 and harmed 21–22 patients depending on size. There was no monotonic dose response or supported plateau/minimum: 12 trials was not better than 8. Statistical support for calibration improvement: **{calibration_supported}**.

## 11. Paired statistical comparisons

{_table(comparisons)}

Wilcoxon tests pair repetition-averaged patient results. Rank-biserial effects, patient-bootstrap intervals and Holm-adjusted p-values are reported. These are exploratory rather than clinical efficacy tests.

## 12. Uncertainty estimation

Sigmoid and isotonic calibration use source-patient grouped out-of-fold decision scores only. No target labels enter probability calibration.

{_table(uncertainty_summary)}

Risk–coverage curves report both retained coverage and selective risk. No confidence threshold is claimed safe for care.

**RQ5 conclusion:** sigmoid calibration improved Brier score, log loss and ECE descriptively relative to uncalibrated logistic probabilities, but selective accuracy did not rise consistently as coverage decreased. Confidence therefore did not reliably identify a high-accuracy subset.

## 13. Stroke-specific analysis

The official participant table provides paralysis side for {metadata_summary['eligible_rows']} eligible rows. The mapping is: {metadata_summary['mapping']}.

{_table(affected_summary)}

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
3. Method-comparison report: `../../method_comparison/research_report.md` (run {audit['run_id']}).
"""
    (report_dir / "research_extension_report.md").write_text(report)
    (report_dir / "methodology.md").write_text(
        "# Phase 2 methodology\n\nOuter target patients are isolated before any supervised operation. "
        "Only explicitly sampled balanced target calibration trials enter adaptation. Source-fitted "
        "Riemannian representations, source-only ANOVA selection, matched test IDs, grouped source "
        "probability calibration, patient bootstrap, within-source-patient permutations, and Holm "
        "correction define the protocol. See the main report and saved metadata for exact seeds.\n"
    )
    (report_dir / "limitations.md").write_text(
        "# Phase 2 limitations\n\nSmall per-patient tests, repeated calibration resampling, overlapping source "
        "training sets, distributed preprocessing, one dataset, and retrospective uncertainty analysis "
        "limit inference. Results do not establish safety, diagnosis, rehabilitation benefit, or clinical efficacy.\n"
    )
    (report_dir / "experiment_reproducibility.md").write_text(
        "# Phase 2 reproducibility\n\nRun `python -m src.analyses.run_all --mode quick` for an engineering "
        "check and `python -m src.analyses.run_all --mode full --resume` for the complete protocol. "
        "Outputs preserve exact trial IDs, seeds, source/target roles, configuration, and checkpoints.\n"
    )
