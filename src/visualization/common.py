from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_figure(fig, directory: Path, name: str, caption: str):
    directory.mkdir(parents=True, exist_ok=True)
    context = directory / "context.txt"
    if context.exists():
        fig.text(0.01, 0.005, context.read_text(), fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    for suffix in ("png", "pdf"):
        fig.savefig(directory / f"{name}.{suffix}", dpi=180, bbox_inches="tight")
    (directory / f"{name}.txt").write_text(caption)
    plt.close(fig)
