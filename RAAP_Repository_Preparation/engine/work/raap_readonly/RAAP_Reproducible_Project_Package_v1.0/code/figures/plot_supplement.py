#!/usr/bin/env python3
"""Build Appendix Figures D.1 and D.2 from frozen summary files."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "source_data"
FIGURES = ROOT / "figures"

BLUE = "#0b6fa4"
ORANGE = "#cf5a00"
NEUTRAL = "#767676"
INK = "#171717"
GRID = "#d8d8d8"
PAPER = "#ffffff"


def set_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.labelsize": 8.8,
        "axes.titlesize": 9.0,
        "legend.fontsize": 7.2,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "axes.linewidth": 0.72,
        "axes.edgecolor": INK,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "figure.facecolor": PAPER,
        "axes.facecolor": PAPER,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 180,
        "savefig.dpi": 600,
    })


def quiet_axes(ax, grid_axis="y") -> None:
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.48, alpha=0.82)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3.0, width=0.70)


def build_figure_d1() -> None:
    source = pd.read_csv(DATA / "campaign_a_lambda_policy_differences_summary_omega1.csv")
    expected = {"diff_joint", "diff_rep", "diff_allow"}
    if set(source["metric"]) != expected:
        raise ValueError("Unexpected policy-difference metrics")

    colors = {-0.4: BLUE, 0.0: NEUTRAL, 0.4: ORANGE}
    styles = {-0.4: "-", 0.0: "--", 0.4: "-."}
    markers = {-0.4: "o", 0.0: "s", 0.4: "^"}
    labels = {-0.4: "Conflict", 0.0: "Independence", 0.4: "Alignment"}
    panels = [
        ("diff_joint", "(a) RAAP minus posted policy"),
        ("diff_rep", "(b) RAAP minus rank--allowance"),
        ("diff_allow", "(c) RAAP minus reputation--uniform"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(7.20, 2.68))
    for axis, (metric, title) in zip(axes, panels):
        for rho in (-0.4, 0.0, 0.4):
            frame = source[source["metric"].eq(metric) & np.isclose(source["rho"], rho)].sort_values("lam")
            if len(frame) != 6:
                raise ValueError(f"Incomplete D.1 series for {metric}, rho={rho}")
            x = frame["lam"].to_numpy(dtype=float)
            mean = frame["mean"].to_numpy(dtype=float)
            low = frame["lo"].to_numpy(dtype=float)
            high = frame["hi"].to_numpy(dtype=float)
            axis.fill_between(x, low, high, color=colors[rho], alpha=0.10, linewidth=0, zorder=1)
            axis.plot(x, mean, color=colors[rho], linestyle=styles[rho], linewidth=1.65, zorder=2)
            axis.plot(
                x, mean, linestyle="none", marker=markers[rho], markersize=4.4,
                markerfacecolor=PAPER, markeredgecolor=colors[rho], markeredgewidth=1.0,
                label=labels[rho], zorder=3,
            )
        axis.axhline(0, color="#4d4d4d", linewidth=0.80, zorder=0)
        axis.set_xticks([0, 2, 4, 6, 8, 10])
        axis.set_xlabel(r"Exposure weight $\lambda$")
        axis.set_title(title, loc="left", fontweight="bold", pad=7)
        quiet_axes(axis)
    axes[0].set_ylabel("Objective-unit difference")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=3,
        frameon=False, bbox_to_anchor=(0.5, 0.005), handlelength=2.1,
        handletextpad=0.5, columnspacing=1.25,
    )
    fig.subplots_adjust(left=0.075, right=0.995, top=0.90, bottom=0.25, wspace=0.34)
    for suffix in ("pdf", "png"):
        fig.savefig(FIGURES / f"figure_D1_policy_differences.{suffix}", bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)
    source.to_csv(DATA / "figure_D1_policy_differences.csv", index=False)


def build_figure_d2() -> None:
    cell = pd.read_csv(DATA / "formal_summary_by_cell.csv")
    floor = pd.read_csv(DATA / "floor_gradient_paired_summary.csv")

    omega_values = [1, 10, 100, 300, 1000, 3000, 10000]
    iid = cell[
        np.isclose(cell["rho"], -0.4)
        & np.isclose(cell["tau"], 0.0)
        & cell["sla_method"].eq("point_alpha")
        & np.isclose(cell["quota_floor"], 0.5)
        & cell["omega"].isin(omega_values)
    ].sort_values("omega")
    if iid["omega"].tolist() != omega_values:
        raise ValueError("Incomplete excess-weight series")

    selected = floor[
        floor["metric"].eq("J")
        & np.isclose(floor["quota_floor"], 0.0)
        & np.isclose(floor["omega"], 1.0)
        & np.isclose(floor["tau"], 0.0)
        & floor["sla_method"].eq("point_alpha")
    ].copy()
    selected["display_label"] = selected["rho"].round(1).map(
        {-0.4: "Conflict", 0.0: "Independence", 0.4: "Alignment"}
    )
    order = ["Conflict", "Independence", "Alignment"]
    selected["display_order"] = selected["display_label"].map({label: i for i, label in enumerate(order)})
    selected = selected.sort_values("display_order")
    if selected["display_label"].tolist() != order:
        raise ValueError("Incomplete minimum-service comparison")

    fig, axes = plt.subplots(1, 2, figsize=(5.45, 2.90))

    axes[0].fill_between(
        iid["omega"].to_numpy(dtype=float),
        iid["O_mc_t_interval_low"].to_numpy(dtype=float),
        iid["O_mc_t_interval_high"].to_numpy(dtype=float),
        color=BLUE, alpha=0.10, linewidth=0,
    )
    axes[0].plot(iid["omega"], iid["O_mean"], color=BLUE, linewidth=1.75)
    axes[0].plot(
        iid["omega"], iid["O_mean"], linestyle="none", marker="o", markersize=4.6,
        markerfacecolor=PAPER, markeredgecolor=BLUE, markeredgewidth=1.05,
    )
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1,000", "10,000"])
    axes[0].set_xlabel(r"Excess weight $\omega$")
    axes[0].set_ylabel(r"Mean expected excess $O_C$")
    axes[0].set_title("(a) Expected excess", loc="left", fontweight="bold", pad=7)
    quiet_axes(axes[0])

    y = np.arange(len(selected))
    means = selected["mean_difference_vs_floor_0p5"].to_numpy(dtype=float)
    lows = selected["mc_t_interval_low"].to_numpy(dtype=float)
    highs = selected["mc_t_interval_high"].to_numpy(dtype=float)
    bar_colors = [BLUE, NEUTRAL, ORANGE]
    edges = [BLUE, NEUTRAL, ORANGE]
    hatches = [None, None, None]
    bars = axes[1].barh(y, means, color=bar_colors, edgecolor=edges, linewidth=0.9)
    for bar, hatch in zip(bars, hatches):
        if hatch:
            bar.set_hatch(hatch)
    axes[1].errorbar(
        means, y, xerr=np.vstack([means - lows, highs - means]), fmt="none",
        ecolor=INK, elinewidth=0.85, capsize=2.3, capthick=0.85,
    )
    axes[1].set_yticks(y, selected["display_label"])
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Objective-unit gain")
    axes[1].set_title("(b) Minimum-service floor", loc="left", fontweight="bold", pad=7)
    quiet_axes(axes[1], grid_axis="x")

    fig.subplots_adjust(left=0.10, right=0.995, top=0.90, bottom=0.22, wspace=0.52)
    for suffix in ("pdf", "png"):
        fig.savefig(FIGURES / f"figure_D2_capacity_controls.{suffix}", bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)

    display = pd.concat([
        iid.assign(panel="a_expected_excess"),
        selected.assign(panel="b_minimum_service"),
    ], ignore_index=True, sort=False)
    display.to_csv(DATA / "figure_D2_capacity_controls.csv", index=False)


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    set_style()
    build_figure_d1()
    build_figure_d2()
