"""Original 17-method comparison as a readable, sortable table."""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from app.components.style import METHOD_GROUPS, method_name


@st.cache_data
def _table(path: str, modified: int) -> pd.DataFrame:
    rows = pd.read_csv(path)
    out = []
    rng = np.random.default_rng(0)
    for name, g in rows.groupby("name"):
        b = g.balanced_accuracy.to_numpy()
        boots = rng.choice(b, size=(5000, b.size)).mean(1)
        out.append({
            "Varied factor": METHOD_GROUPS.get(name.split("_")[0], "Other"),
            "Method": method_name(name),
            "Mean balanced accuracy": b.mean(),
            "95% CI": f"{np.percentile(boots, 2.5):.3f}–{np.percentile(boots, 97.5):.3f}",
            "Patients ≥ 0.65": int((b >= 0.65).sum()),
            "Patients": int(b.size),
        })
    return pd.DataFrame(out).sort_values("Mean balanced accuracy", ascending=False)


def performance_dashboard(run: Path) -> None:
    path = run / "patient_level_results.csv"
    if not path.exists():
        st.info("This run has no patient-level results yet.")
        return
    table = _table(str(path), path.stat().st_mtime_ns)
    st.markdown("#### The original 17-method comparison")
    st.caption(
        "Each row changes one factor of the pipeline and is tested on all 47 patients, one "
        "held-out patient at a time. All rows sit within 0.02 of chance (0.50), and no "
        "difference survived multiple-comparison correction.")
    st.dataframe(
        table, hide_index=True, use_container_width=True,
        column_config={
            "Mean balanced accuracy": st.column_config.ProgressColumn(
                format="%.3f", min_value=0.4, max_value=0.6),
        },
        height=640,
    )
