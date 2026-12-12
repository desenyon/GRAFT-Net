"""Plot paired MSE differences and measured coverage in the two forecast periods."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def plot(source: Path, destination: Path) -> None:
    study = json.loads(source.read_text())
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.8), sharex="col", sharey="row")
    series = [("test", "First period", "#185f96", -0.10), ("tail", "Later period", "#b24b29", 0.10)]
    for column, (dataset, rows) in enumerate(study["results"].items()):
        top, bottom = axes[:, column]
        top.set_title(dataset, loc="left", weight="bold", pad=10)
        top.axhline(0, color="#586978", linewidth=1)
        bottom.axhline(study["nominal_coverage"], color="#586978", linewidth=1, linestyle="--")
        for key, label, color, offset in series:
            records = [rec[key]["models"]["adaptive"] for rec in rows.values()]
            x = [i + offset for i in range(len(records))]
            top.vlines(
                x,
                [r["paired_95"][0] for r in records],
                [r["paired_95"][1] for r in records],
                color=color,
                lw=2,
            )
            top.scatter(x, [r["delta"] for r in records], s=32, color=color, label=label, zorder=3)
            bottom.scatter(x, [r["coverage"] for r in records], s=32, color=color)
        bottom.set_yticks([0.80, 0.85, 0.90, 0.95])
        bottom.yaxis.set_major_formatter(PercentFormatter(1, 0))
        bottom.set_xticks(range(len(rows)), list(rows))
        bottom.set_xlabel("Forecast horizon (hours)")
        for ax in (top, bottom):
            ax.set_axisbelow(True)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.grid(axis="y", color="#e5eaef")
            ax.tick_params(length=0, pad=6)
            ax.margins(x=0.1, y=0.12)
    axes[0, 0].set_ylabel("MSE difference from ridge")
    axes[1, 0].set_ylabel("Observed coverage")
    fig.suptitle(
        "Adaptive forecasts across two evaluation periods",
        x=0.1,
        y=0.99,
        ha="left",
        weight="bold",
        fontsize=16,
    )
    fig.text(
        0.1,
        0.934,
        "Negative differences favor adaptation. Bars show paired 95% block bootstrap intervals.",
        fontsize=10,
    )
    fig.text(
        0.1,
        0.905,
        "The dashed line marks the nominal 90% prediction interval coverage.",
        fontsize=10,
    )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.98, 0.91),
        ncol=2,
        frameon=False,
    )
    fig.subplots_adjust(top=0.82, bottom=0.10, left=0.11, right=0.97, hspace=0.18, wspace=0.09)
    destination.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    plot(args.source, args.destination)
