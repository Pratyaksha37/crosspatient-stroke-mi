import json

import pandas as pd
import streamlit as st


def performance_dashboard(run):
    path = run / "final_summary.json"
    if path.exists():
        values = json.loads(path.read_text())
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Model": name,
                        "Mean patient balanced accuracy": value["patient_balanced_accuracy"][
                            "mean"
                        ],
                        "Evaluated patients": value["patient_balanced_accuracy"]["n"],
                    }
                    for name, value in values.items()
                ]
            ),
            hide_index=True,
        )
    else:
        st.info("This run has no aggregate results yet.")
