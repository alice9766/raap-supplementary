#!/usr/bin/env python3
"""Rebuild the approved two-panel Figure 3 from the packaged display CSV."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch, Rectangle


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "figure3_configuration_regions.csv"

BLUE = "#0b6fa4"
ORANGE = "#cf5a00"
NEUTRAL = "#767676"
INK = "#171717"
PAPER = "#ffffff"

STYLES = {
    "both": {"face": BLUE, "hatch": "", "open": False},
    "score_only": {"face": "#a9cfe3", "hatch": "\\\\\\", "open": False},
    "allowance_only": {"face": ORANGE, "hatch": "///", "open": False},
    "neither": {"face": PAPER, "hatch": "", "open": True},
}


def displayed_configuration(row):
    score_on = row.score_conditional_state == "positive"
    allowance_on = row.allowance_conditional_state == "positive"
    if score_on and allowance_on:
        return "both"
    if score_on:
        return "score_only"
    if allowance_on:
        return "allowance_only"
    return "neither"


def draw_panel(ax, data, x_name, x_values, title, xlabel):
    rho_values = [round(-0.4 + 0.1 * i, 1) for i in range(9)]
    expected = {(rho, x) for rho in rho_values for x in x_values}
    observed = {(round(float(r.rho), 1), float(r[x_name])) for _, r in data.iterrows()}
    if observed != expected:
        raise ValueError(f"Incomplete panel {title}")

    for _, row in data.iterrows():
        x = x_values.index(float(row[x_name]))
        y = rho_values.index(round(float(row.rho), 1))
        style = STYLES[row.display_category]
        ax.add_patch(Rectangle(
            (x - 0.5, y - 0.5), 1, 1,
            facecolor=style["face"],
            edgecolor=NEUTRAL if style["open"] else PAPER,
            linewidth=0.80 if style["open"] else 1.05,
        ))
        if style["hatch"]:
            ax.add_patch(Rectangle(
                (x - 0.5, y - 0.5), 1, 1,
                facecolor="none", edgecolor=INK, linewidth=0.25,
                hatch=style["hatch"], alpha=0.30,
            ))

    ax.set_xlim(-0.5, len(x_values) - 0.5)
    ax.set_ylim(-0.5, len(rho_values) - 0.5)
    ax.set_xticks(range(len(x_values)), [f"{x:g}" for x in x_values])
    ax.set_yticks(
        range(len(rho_values)),
        [f"{rho:+.1f}" if rho else "0.0" for rho in rho_values],
    )
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", fontweight="bold", pad=7)
    ax.tick_params(direction="out", length=3.0, width=0.70)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.72)
    ax.spines["bottom"].set_linewidth(0.72)


def main():
    data = pd.read_csv(SOURCE)
    lambda_values = [2, 6, 10]
    panel_a = data[data["panel"].eq("a_exposure_weight_C12")].copy().sort_values(["lambda", "rho"])
    panel_b = data[data["panel"].eq("b_capacity_lambda6")].copy().sort_values(["capacity", "rho"])
    panel_a["display_category"] = panel_a.apply(displayed_configuration, axis=1)
    panel_b["display_category"] = panel_b.apply(displayed_configuration, axis=1)

    if panel_a.display_category.value_counts().to_dict() != {"both": 20, "allowance_only": 7}:
        raise ValueError("Unexpected category counts in Panel (a)")
    if panel_b.display_category.value_counts().to_dict() != {"both": 22, "allowance_only": 5}:
        raise ValueError("Unexpected category counts in Panel (b)")

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.labelsize": 8.8,
        "axes.titlesize": 9.0,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "text.color": INK,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "figure.facecolor": PAPER,
        "axes.facecolor": PAPER,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.65), gridspec_kw={"width_ratios": [1.0, 1.0]})
    draw_panel(
        axes[0], panel_a, "lambda", lambda_values,
        r"(a) Exposure weight at $C=12$", r"Exposure weight $\lambda$",
    )
    draw_panel(
        axes[1], panel_b, "capacity", [8, 12, 14],
        r"(b) Budget at $\lambda=6$", r"Budget $C$",
    )
    axes[0].set_ylabel(r"Dependence $\rho$")

    legend = [
        Patch(facecolor=PAPER, edgecolor=NEUTRAL, linewidth=0.8, label="Neither capability"),
        Patch(facecolor="#a9cfe3", edgecolor=INK, linewidth=0.3, hatch="\\\\\\", label="Score only"),
        Patch(facecolor=ORANGE, edgecolor=INK, linewidth=0.3, hatch="///", label="Allowance only"),
        Patch(facecolor=BLUE, edgecolor=INK, linewidth=0.3, label="Both capabilities"),
    ]
    fig.legend(
        handles=legend, loc="lower center", ncol=4, frameon=False,
        bbox_to_anchor=(0.5, 0.012), handlelength=1.35,
        handletextpad=0.42, columnspacing=1.00, fontsize=7.8,
    )
    fig.subplots_adjust(left=0.085, right=0.995, top=0.92, bottom=0.21, wspace=0.23)

    for suffix in ("pdf", "png"):
        fig.savefig(ROOT / f"figure3_configuration_regions.{suffix}", dpi=420, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


if __name__ == "__main__":
    main()
