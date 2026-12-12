"""Draw lead-wise test errors from a recorded forecast study."""

import argparse
import json
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt


def plot_study(path: Path, output: Path) -> None:
    study = json.loads(path.read_text())
    results = study["results"]
    horizon = study["config"]["task"]["horizon"]
    styles = [
        ("graft", "GRAFT", "#7F529C", "-"),
        ("transformer", "Transformer", "#586778", "--"),
        ("graft_ridge", "GRAFT + ridge", "#CB5427", "-"),
        ("centered_ridge", "Centered ridge", "#006D6B", "--"),
    ]
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 3.9), squeeze=False)
    for ax, (dataset, data) in zip(axes[0], results.items(), strict=True):
        for variant, label, color, style in styles:
            runs = [r["test"]["mse_by_lead"] for r in data["runs"] if r["variant"] == variant]
            if runs:
                curve = [mean(values) for values in zip(*runs, strict=True)]
                ax.plot(range(1, horizon + 1), curve, label=label, color=color, ls=style, lw=1.9)
        ax.set_title(dataset, loc="left", weight="bold")
        ax.set_xlabel("Hours ahead")
        ax.set_xticks([1, *range(12, horizon + 1, 12)])
        ax.set_ylabel("Test MSE")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DBE0E4", lw=0.7)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot_study(args.study, args.output)
