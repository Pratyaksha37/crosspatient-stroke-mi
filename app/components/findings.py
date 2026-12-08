"""Overview and Results views, read only from committed result files."""

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from app.components.style import BLUE, GREY, LIGHT_BLUE, ORANGE, cards, method_name

CHANCE_LO, CHANCE_HI = 0.35, 0.65  # 95% range of a coin flip on 40 balanced trials


@st.cache_data
def _csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def _json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _load(root: Path):
    exp = root / "experiments"
    need = [exp / "signal_checks/summary.json", exp / "healthy_control/summary.json",
            exp / "signal_checks/per_patient.csv", exp / "healthy_control/per_subject.csv"]
    if not all(p.exists() for p in need):
        return None
    return {
        "stroke": _json(need[0]), "healthy": _json(need[1]),
        "stroke_pp": _csv(str(need[2])), "healthy_pp": _csv(str(need[3])),
        "trees": _csv(str(exp / "tree_models/per_patient.csv")),
        "mirror": _csv(str(exp / "lesion_mirroring/per_patient.csv")),
        "grid": _csv(str(exp / "method_comparison/patient_level_results.csv")),
        "figures": exp / "report" / "figures",
    }


def healthy_vs_stroke_chart(d) -> alt.Chart:
    cols = {"loso_csp_lda_recentred": "CSP + LDA", "loso_ts_lr_recentred": "Riemannian + LR"}
    rows = []
    for group, df in [("Healthy", d["healthy_pp"]), ("Stroke", d["stroke_pp"])]:
        for col, model in cols.items():
            rows += [{"Group": group, "Model": model, "Person": int(s), "Accuracy": float(v),
                      "Column": f"{group} · {model}"} for s, v in zip(df.subject, df[col])]
    data = pd.DataFrame(rows)
    order = ["Healthy · CSP + LDA", "Stroke · CSP + LDA",
             "Healthy · Riemannian + LR", "Stroke · Riemannian + LR"]
    x = alt.X("Column:N", sort=order, title=None, axis=alt.Axis(labelAngle=0, labelLimit=200))
    color = alt.Color("Group:N", scale=alt.Scale(domain=["Healthy", "Stroke"],
                                                 range=[BLUE, ORANGE]),
                      legend=alt.Legend(orient="top", title=None))
    band = alt.Chart(pd.DataFrame({"lo": [CHANCE_LO], "hi": [CHANCE_HI]})).mark_rect(
        color="#eceff3").encode(y=alt.Y("lo:Q", scale=alt.Scale(domain=[0.3, 1.0])), y2="hi:Q")
    dots = alt.Chart(data).mark_circle(size=58, opacity=0.85, stroke="white",
                                       strokeWidth=0.8).encode(
        x=x, xOffset=alt.XOffset("jitter:Q", scale=alt.Scale(domain=[-1, 1])),
        y=alt.Y("Accuracy:Q", scale=alt.Scale(domain=[0.3, 1.0]),
                title="Balanced accuracy on an unseen person"),
        color=color,
        tooltip=["Group", "Model", "Person", alt.Tooltip("Accuracy:Q", format=".3f")],
    ).transform_calculate(jitter="random() * 1.4 - 0.7")
    means = alt.Chart(data).mark_tick(color="#1f2933", thickness=3, size=70).encode(
        x=x, y="mean(Accuracy):Q",
        tooltip=[alt.Tooltip("Column:N", title="Group"),
                 alt.Tooltip("mean(Accuracy):Q", format=".3f", title="Mean")])
    chance = alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(
        strokeDash=[5, 4], color=GREY).encode(y=alt.Y("y:Q", scale=alt.Scale(domain=[0.3, 1.0])))
    return (band + chance + dots + means).properties(height=380)


def methods_chart(d) -> alt.Chart:
    grid = d["grid"].groupby("name").balanced_accuracy.mean()
    rows = [{"Method": method_name(k), "Mean": v, "Source": "Original 17-method comparison"}
            for k, v in grid.items()]
    stroke = d["stroke_pp"]
    named = {
        "loso_csp_lda_raw": "CSP + LDA (re-run)",
        "loso_csp_lda_recentred": "CSP + LDA, re-centred",
        "loso_bp_lr_raw": "C3/C4 band power + LR",
        "loso_bp_lr_patient_z": "C3/C4 band power + LR, per-patient z",
        "loso_ts_lr_raw": "Riemannian + LR (re-run)",
        "loso_ts_lr_recentred": "Riemannian + LR, re-centred",
    }
    rows += [{"Method": n, "Mean": stroke[c].mean(), "Source": "Follow-up checks"}
             for c, n in named.items()]
    rows.append({"Method": "Riemannian + LR, lesion-mirrored",
                 "Mean": d["mirror"].all_channels_lesion_mirrored.mean(),
                 "Source": "Follow-up checks"})
    trees = d["trees"].groupby("model").test_bacc.mean()
    for key, name in [("random_forest_unlimited", "Random Forest (unlimited)"),
                      ("random_forest_leaf20", "Random Forest (min 20 per leaf)"),
                      ("gradient_boosting_default", "Gradient boosting"),
                      ("gradient_boosting_regularised", "Gradient boosting (regularised)")]:
        rows.append({"Method": name, "Mean": trees[key], "Source": "Follow-up checks"})
    data = pd.DataFrame(rows)
    data["Start"] = 0.45
    bars = alt.Chart(data).mark_bar(cornerRadiusEnd=4, height=15).encode(
        y=alt.Y("Method:N", sort="-x", title=None,
                axis=alt.Axis(labelLimit=300, labelOverlap=False, labelFontSize=11)),
        x=alt.X("Mean:Q", scale=alt.Scale(domain=[0.45, 0.6]),
                title="Mean balanced accuracy, 47 unseen stroke patients"),
        x2="Start:Q",
        color=alt.Color("Source:N", scale=alt.Scale(
            domain=["Original 17-method comparison", "Follow-up checks"], range=[GREY, ORANGE]),
            legend=alt.Legend(orient="top", title=None, labelLimit=320)),
        tooltip=["Method", "Source", alt.Tooltip("Mean:Q", format=".3f")],
    )
    chance = alt.Chart(pd.DataFrame({"x": [0.5]})).mark_rule(
        strokeDash=[5, 4], color="#1f2933").encode(x="x:Q")
    return (bars + chance).properties(height=len(data) * 24)


def overfitting_chart(d) -> alt.Chart:
    names = {"logistic_regression": "Logistic regression",
             "random_forest_unlimited": "Random Forest (unlimited)",
             "random_forest_leaf20": "Random Forest (leaf ≥ 20)",
             "gradient_boosting_default": "Gradient boosting",
             "gradient_boosting_regularised": "Boosting (regularised)"}
    g = d["trees"].groupby("model")[["train_bacc", "test_bacc"]].mean()
    data = pd.concat([
        pd.DataFrame({"Model": [names[m] for m in g.index], "Set": "Training patients",
                      "Accuracy": g.train_bacc.to_numpy()}),
        pd.DataFrame({"Model": [names[m] for m in g.index], "Set": "Unseen patient",
                      "Accuracy": g.test_bacc.to_numpy()}),
    ])
    return alt.Chart(data).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("Model:N", sort=list(names.values()), title=None,
                axis=alt.Axis(labelAngle=0, labelLimit=150)),
        xOffset=alt.XOffset("Set:N"),
        y=alt.Y("Accuracy:Q", scale=alt.Scale(domain=[0, 1]), title="Balanced accuracy"),
        color=alt.Color("Set:N", scale=alt.Scale(range=[LIGHT_BLUE, ORANGE]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["Model", "Set", alt.Tooltip("Accuracy:Q", format=".3f")],
    ).properties(height=330)


def overview(root: Path) -> None:
    d = _load(root)
    if d is None:
        st.info("Result summaries are missing. Run the signal checks and healthy control first.")
        return
    best = d["stroke"]["methods"]["loso_ts_lr_recentred"]
    h_best = d["healthy"]["methods"]["loso_csp_lda_recentred"]
    phys, h_phys = (d["stroke"]["physiology_mu_lateralisation"],
                    d["healthy"]["physiology_mu_lateralisation"])
    st.markdown(
        '<div class="answer"><b>Short answer: only barely.</b> A model trained on other stroke '
        f"patients picks the right hand {best['mean']:.1%} of the time for a new patient, where "
        "a coin flip gets 50%. The same code reaches "
        f"{h_best['mean']:.0%} on healthy volunteers, so the weak result reflects the stroke "
        "recordings, not a bug.</div>", unsafe_allow_html=True)
    cards([
        ("Stroke · unseen patient", f"{best['mean']:.3f}",
         f"95% CI {best['ci95'][0]:.3f}–{best['ci95'][1]:.3f} · 47 patients", ORANGE),
        ("Healthy · unseen person", f"{h_best['mean']:.3f}",
         f"95% CI {h_best['ci95'][0]:.3f}–{h_best['ci95'][1]:.3f} · 50 people", BLUE),
        ("Expected brain pattern", f"{phys['patients_with_expected_sign']}/{phys['n']}",
         f"stroke patients · vs {h_phys['expected_sign']}/{h_phys['n']} healthy", ORANGE),
        ("Chance level", "0.500", "coin flip · balanced classes", GREY),
    ])
    st.markdown("#### Every person, tested on a model that never saw them")
    st.caption("Grey band: the range a coin flip reaches for one person with 40 trials (95%). "
               "Black ticks are group means. Hover a dot for details.")
    st.altair_chart(healthy_vs_stroke_chart(d), use_container_width=True)

    st.markdown("#### Key findings")
    within = d["stroke"]["within_patient_permutation"]
    items = [
        f"Cross-patient decoding barely beats chance: <b>{best['mean']:.3f}</b> "
        "(label-shuffle test p = 0.005, optimistic because the model was picked after "
        "comparing several).",
        "The original 17-method comparison scored 0.487–0.518. It was comparing noise.",
        f"Even within one patient the signal is weak: only <b>{within['patients_p_lt_0.05']} of "
        "47</b> patients beat their own shuffled-label test (about 2 expected by luck).",
        f"The textbook C3/C4 pattern appears in <b>{phys['patients_with_expected_sign']} of 47</b>"
        f" stroke patients, a coin flip, against {h_phys['expected_sign']} of 50 healthy people.",
        "Fancier models did not help. Tree ensembles hit about 1.00 on training patients and "
        "0.515–0.540 on new ones. Lesion-side mirroring and few-trial calibration did not help.",
        f"The pipeline works: <b>{h_best['mean']:.3f}</b> on healthy volunteers with the same code.",
    ]
    st.markdown("".join(
        f'<div class="finding"><div class="n">{i}</div><div class="t">{t}</div></div>'
        for i, t in enumerate(items, 1)), unsafe_allow_html=True)


def results(root: Path) -> None:
    d = _load(root)
    if d is None:
        st.info("Result summaries are missing. Run the signal checks and healthy control first.")
        return
    st.markdown("#### 1 · Is there a signal at all?")
    left, right = st.columns(2)
    with left:
        st.image(str(d["figures"] / "06_within_patient.png"), use_container_width=True,
                 caption="Trained and tested on each person's own trials.")
    with right:
        st.image(str(d["figures"] / "02_brain_pattern.png"), use_container_width=True,
                 caption="Right-hand imagery should lower mu power over C3 relative to C4.")

    st.markdown("#### 2 · Everything tried on the stroke data")
    st.caption("All methods use leave-one-patient-out evaluation. Dashed line is chance. "
               "Hover a bar for the exact value.")
    st.altair_chart(methods_chart(d), use_container_width=True)

    st.markdown("#### 3 · Simple vs complex models")
    st.caption("Tree models memorise the training patients and generalise worse than "
               "logistic regression.")
    st.altair_chart(overfitting_chart(d), use_container_width=True)

    st.markdown("#### 4 · Where does the small signal come from?")
    left, right = st.columns([3, 2])
    with left:
        st.image(str(d["figures"] / "05_signal_origin.png"), use_container_width=True)
    with right:
        st.markdown(
            "The task was video-guided, so eye movements or visual responses could leak the "
            "answer. They don't explain it: the **motor strip at 8–30 Hz** decodes best, while "
            "eye and visual channels do worse. Slow activity over the motor strip is at chance.")
    st.caption("Full write-up: experiments/report/final_report.md in the repository.")
