from __future__ import annotations

from pathlib import Path
import io
import matplotlib.pyplot as plt
import numpy as np

DATA = Path(r"A:\Data\Figure 2")
OUTPUT = Path(r"A:\Figures v4.0\Figure 2")
COLORS = ("#d92f2f", "#b88b00", "#208c30", "#2460ae", "#7133a6")


def configure() -> None:
    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 7,
        "axes.labelsize": 7, "axes.titlesize": 7,
        "xtick.labelsize": 6, "ytick.labelsize": 6,
        "axes.linewidth": .8, "lines.linewidth": .8,
        "svg.fonttype": "none",
    })


def load(name: str) -> dict[str, np.ndarray]:
    with np.load(DATA / name, allow_pickle=True) as saved:
        return {key: np.asarray(saved[key]) for key in saved.files}


def style(axis, frame: bool = False) -> None:
    if not frame:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    axis.tick_params(length=2.5, width=.8, pad=1.5)


def save(figure, stem: str, dpi: int = 600) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        target = OUTPUT / f"{stem}.{extension}"
        with io.BytesIO() as buffer:
            figure.savefig(buffer, format=extension, dpi=dpi, facecolor="white")
            temporary = target.with_name(target.name + ".tmp")
            temporary.write_bytes(buffer.getvalue())
            temporary.replace(target)

