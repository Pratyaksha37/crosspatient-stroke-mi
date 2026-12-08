import numpy as np
import pandas as pd

from src.data.validation import EEGData


def describe(data: EEGData) -> dict:
    frame = pd.DataFrame({"subject": data.groups, "label": data.y})
    counts = pd.crosstab(frame.subject, frame.label).reindex(columns=[0, 1], fill_value=0)
    return {
        "patients": len(counts),
        "subjects": counts.index.tolist(),
        "trials": len(data.y),
        "shape": list(data.X.shape),
        "sfreq": data.sfreq,
        "channels": data.channels,
        "epoch_seconds": data.X.shape[-1] / data.sfreq,
        "nonfinite_samples": int((~np.isfinite(data.X)).sum()),
        "trials_per_subject": {
            str(s): {"left": int(r[0]), "right": int(r[1])} for s, r in counts.iterrows()
        },
        "provenance": data.provenance,
    }
