"""Plots from saved coordinates. Nothing here computes an embedding."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .colorings import CATEGORICAL, COLORINGS

MAX_CATEGORIES = 10


def plot_run(coords, meta: dict, coloring: str, out: Path, dpi=150, size=None, cmap="plasma"):
    n = len(coords)
    values = COLORINGS[coloring](n)
    size = size or 20_000 / n
    fig, ax = plt.subplots(figsize=(8, 8), facecolor="black")
    style = dict(s=size, marker="o", linewidths=0)
    if coloring in CATEGORICAL:
        found, counts = np.unique(values, return_counts=True)
        top = np.sort(found[np.argsort(-counts, kind="stable")[:MAX_CATEGORIES]])
        rest = ~np.isin(values, top)
        if rest.any():
            ax.scatter(*coords[rest].T, color="#555555", label="other", **style)
        for i, value in enumerate(top):
            pick = values == value
            ax.scatter(*coords[pick].T, color=plt.cm.tab10(i), label=str(value), **style)
        legend = ax.legend(
            title=coloring,
            loc="upper left",
            bbox_to_anchor=(1, 1),
            fontsize=8,
            framealpha=0.3,
            facecolor="black",
            labelcolor="white",
        )
        legend.get_title().set_color("white")
        for handle in legend.legend_handles:
            handle.set_sizes([25])
    else:
        ax.scatter(*coords.T, c=values, cmap=cmap, **style)
    ax.set_aspect("equal")
    ax.axis("off")
    out.parent.mkdir(parents=True, exist_ok=True)
    # The full run record travels inside the PNG, so a figure can always be traced.
    fig.savefig(
        out,
        dpi=dpi,
        facecolor="black",
        bbox_inches="tight",
        metadata={"Title": f"{out.stem}", "Description": json.dumps(meta)},
    )
    plt.close(fig)


def plot_sheet(runs, labels, out: Path, dpi=100):
    """Runs side by side. Top: colour by row order. Bottom: ten most common cofactor groups."""
    fig, axes = plt.subplots(
        2, len(runs), figsize=(4 * len(runs), 8.4), facecolor="black", squeeze=False
    )
    for (stem, coords, _), groups, (top, bottom) in zip(runs, labels, axes.T, strict=True):
        style = dict(s=10_000 / len(coords), linewidths=0)
        top.scatter(*coords.T, c=np.arange(len(coords)), cmap="plasma", **style)
        found, counts = np.unique(groups, return_counts=True)
        common = found[np.argsort(-counts, kind="stable")[:MAX_CATEGORIES]]
        rest = ~np.isin(groups, common)
        bottom.scatter(*coords[rest].T, color="#555555", **style)
        for i, group in enumerate(common):
            bottom.scatter(*coords[groups == group].T, color=plt.cm.tab10(i), **style)
        top.set_title(stem, color="white", fontsize=9)
        for ax in (top, bottom):
            ax.set_aspect("equal", adjustable="datalim")
            ax.axis("off")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out,
        dpi=dpi,
        facecolor="black",
        metadata={"Description": json.dumps({s: m for s, _, m in runs})},
    )
    plt.close(fig)
