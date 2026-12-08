#!/usr/bin/env python3
"""Build the S7-B11 external-robustness figure from the frozen E3 table."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "evidence_inputs" / "e3_primary_comparisons_simultaneous.csv"
OUTPUT = ROOT / "figures" / "fig_section6_3_external_robustness.pdf"

RHO_ORDER = (-0.4, 0.0, 0.4)
STYLE = {
    -0.4: {"label": r"Conflict ($\rho=-0.4$)", "color": "#1769AA", "marker": "o", "ls": "-", "mfc": "#1769AA"},
    0.0: {"label": r"Independence ($\rho=0$)", "color": "#5F6368", "marker": "s", "ls": "--", "mfc": "white"},
    0.4: {"label": r"Alignment ($\rho=0.4$)", "color": "#D55E00", "marker": "^", "ls": "-.", "mfc": "white"},
}


def load_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with INPUT.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            row: dict[str, object] = dict(raw)
            for key in (
                "n_buyers",
                "rho",
                "value_sigma",
                "delta_percent_mean_of_root_ratios",
                "delta_percent_simultaneous_low",
                "delta_percent_simultaneous_high",
            ):
                row[key] = float(raw[key])
            row["scale_block"] = raw["scale_block"] == "True"
            row["dispersion_block"] = raw["dispersion_block"] == "True"
            rows.append(row)
    return rows


def panel(
    ax: plt.Axes,
    rows: list[dict[str, object]],
    comparison: str,
    block: str,
    title: str,
    x_label: str,
) -> None:
    flag = "scale_block" if block == "scale" else "dispersion_block"
    x_key = "n_buyers" if block == "scale" else "value_sigma"
    x_values = (8.0, 16.0, 32.0) if block == "scale" else (0.55, 0.85, 1.15)
    offsets = {-0.4: -0.018, 0.0: 0.0, 0.4: 0.018}

    for rho in RHO_ORDER:
        selected = [
            row
            for row in rows
            if row["comparison"] == comparison
            and row[flag]
            and float(row["rho"]) == rho
        ]
        by_x = {float(row[x_key]): row for row in selected}
        points = [by_x[x] for x in x_values]
        means = [float(row["delta_percent_mean_of_root_ratios"]) for row in points]
        lows = [float(row["delta_percent_simultaneous_low"]) for row in points]
        highs = [float(row["delta_percent_simultaneous_high"]) for row in points]
        errors = ([m - lo for m, lo in zip(means, lows)], [hi - m for m, hi in zip(means, highs)])

        if block == "scale":
            plotted_x = [x + offsets[rho] * 20 for x in x_values]
        else:
            plotted_x = [x + offsets[rho] for x in x_values]

        style = STYLE[rho]
        ax.errorbar(
            plotted_x,
            means,
            yerr=errors,
            color=style["color"],
            linestyle=style["ls"],
            marker=style["marker"],
            markerfacecolor=style["mfc"],
            markeredgecolor=style["color"],
            markeredgewidth=1.0,
            markersize=4.5,
            linewidth=1.35,
            elinewidth=0.9,
            capsize=2.4,
            zorder=3,
        )

    ax.axhline(0, color="#333333", linewidth=0.8, zorder=1)
    ax.grid(axis="y", color="#D8DADD", linewidth=0.55, alpha=0.9)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=9.3, fontweight="semibold", pad=5)
    ax.set_xlabel(x_label, fontsize=8.5)
    ax.set_xticks(x_values)
    ax.tick_params(axis="both", labelsize=7.8, length=3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#555555")
    ax.spines["bottom"].set_color("#555555")


def main() -> None:
    rows = load_rows()
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "dejavuserif",
            "pdf.fonttype": 42,
            "axes.unicode_minus": True,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(7.35, 5.15), sharey="row")

    panel(
        axes[0, 0], rows, "score_conditioning", "scale",
        "(a) Score conditioning by buyer scale", r"Buyers $n$ ($C/n=0.75$)",
    )
    panel(
        axes[0, 1], rows, "score_conditioning", "dispersion",
        "(b) Score conditioning by value dispersion", r"Value dispersion $\sigma$ (mean matched)",
    )
    panel(
        axes[1, 0], rows, "allowance_differentiation", "scale",
        "(c) Allowance differentiation by buyer scale", r"Buyers $n$ ($C/n=0.75$)",
    )
    panel(
        axes[1, 1], rows, "allowance_differentiation", "dispersion",
        "(d) Allowance differentiation by value dispersion", r"Value dispersion $\sigma$ (mean matched)",
    )

    axes[0, 0].set_ylabel("Relative provider-objective difference (%)", fontsize=8.5)
    axes[1, 0].set_ylabel("Relative provider-objective difference (%)", fontsize=8.5)
    axes[0, 0].set_ylim(-1.0, 15.4)
    axes[1, 0].set_ylim(0.0, 37.0)

    handles = [
        Line2D(
            [0], [0],
            color=STYLE[rho]["color"],
            linestyle=STYLE[rho]["ls"],
            marker=STYLE[rho]["marker"],
            markerfacecolor=STYLE[rho]["mfc"],
            markeredgecolor=STYLE[rho]["color"],
            linewidth=1.35,
            markersize=4.5,
            label=STYLE[rho]["label"],
        )
        for rho in RHO_ORDER
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=3,
        frameon=False,
        fontsize=8.0,
        handlelength=2.7,
        columnspacing=1.5,
    )
    fig.subplots_adjust(left=0.10, right=0.985, bottom=0.095, top=0.915, wspace=0.18, hspace=0.34)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


if __name__ == "__main__":
    main()
