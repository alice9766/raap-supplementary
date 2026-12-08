#!/usr/bin/env python3
"""Rebuild Figure 4 from the packaged operating-boundary CSV."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
BLUE = "#0b6fa4"
ORANGE = "#cf5a00"
NEUTRAL = "#767676"
INK = "#171717"
GRID = "#d8d8d8"
PAPER = "#ffffff"


def plot_figure4(data: pd.DataFrame) -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.labelsize": 8.8,
        "axes.titlesize": 9.0,
        "legend.fontsize": 7.0,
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

    def quiet_axes(ax, grid_axis="y"):
        ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.48, alpha=0.82)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(direction="out", length=3.0, width=0.70)

    fig = plt.figure(figsize=(7.20, 5.00))
    gs = fig.add_gridspec(
        2, 2, height_ratios=[1.0, 0.94],
        left=0.085, right=0.985, bottom=0.095, top=0.96,
        hspace=0.56, wspace=0.56,
    )
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])

    omega_summary = data[
        (data["panel"] == "a_expected_excess_by_omega")
        & (data["record_type"] == "summary")
    ].sort_values("x")
    omega_runs = data[
        (data["panel"] == "a_expected_excess_by_omega")
        & (data["record_type"] == "run")
    ]
    for _, group in omega_runs.groupby("root_seed", sort=True):
        group = group.sort_values("x")
        values = group["value"].to_numpy(dtype=float, copy=True)
        values[values <= 0] = np.nan
        ax_a.plot(group["x"], values, color=BLUE, alpha=0.095, linewidth=0.70, zorder=1)
    ax_a.fill_between(
        omega_summary["x"].to_numpy(dtype=float),
        omega_summary["lo"].to_numpy(dtype=float),
        omega_summary["hi"].to_numpy(dtype=float),
        color=BLUE, alpha=0.105, linewidth=0, zorder=2,
    )
    ax_a.plot(
        omega_summary["x"], omega_summary["mean"],
        color=BLUE, linewidth=2.05, solid_capstyle="round", zorder=3,
    )
    yerr = np.vstack([
        omega_summary["mean"] - omega_summary["lo"],
        omega_summary["hi"] - omega_summary["mean"],
    ])
    ax_a.errorbar(
        omega_summary["x"], omega_summary["mean"], yerr=yerr, fmt="o",
        color=BLUE, markerfacecolor=PAPER, markeredgecolor=BLUE,
        markeredgewidth=1.25, markersize=5.2, capsize=2.8,
        elinewidth=0.95, capthick=0.95, linewidth=0, zorder=4,
    )
    ax_a.set_xscale("symlog", linthresh=1, linscale=0.7)
    ax_a.set_yscale("log")
    ax_a.set_xticks(omega_summary["x"].tolist(), [f"{x:g}" for x in omega_summary["x"]])
    ax_a.set_ylabel(r"Mean expected excess $O_C$")
    ax_a.set_xlabel(r"Excess weight $\omega$")
    ax_a.set_title("(a) Expected excess across excess weights", loc="left", fontweight="bold", pad=7)
    ax_a.axvspan(10, 100, color=NEUTRAL, alpha=0.075, linewidth=0, zorder=0)
    ax_a.text(31.6, 0.026, "First policy-change interval", ha="center", va="top", fontsize=7.0, color=NEUTRAL)
    ax_a.set_ylim(3.6e-5, 3.0e-2)
    quiet_axes(ax_a)

    colors = {"score_proxy": BLUE, "incident_informed": ORANGE}
    labels = {"score_proxy": "Noisy score", "incident_informed": "Incident-informed"}
    markers = {"score_proxy": "o", "incident_informed": "s"}
    linestyles = {"score_proxy": "-", "incident_informed": "--"}
    gain_summary = data[
        (data["panel"] == "b_score_conditioning_gain")
        & (data["record_type"] == "summary")
    ]
    gain_runs = data[
        (data["panel"] == "b_score_conditioning_gain")
        & (data["record_type"] == "run")
    ]
    for series in ["score_proxy", "incident_informed"]:
        for _, group in gain_runs[gain_runs["series"] == series].groupby("root_seed", sort=True):
            group = group.sort_values("x")
            ax_b.plot(
                group["x"], group["value"], color=colors[series],
                linestyle=linestyles[series], alpha=0.085, linewidth=0.65, zorder=1,
            )
        series_data = gain_summary[gain_summary["series"] == series].sort_values("x")
        ax_b.fill_between(
            series_data["x"].to_numpy(dtype=float),
            series_data["lo"].to_numpy(dtype=float),
            series_data["hi"].to_numpy(dtype=float),
            color=colors[series], alpha=0.095, linewidth=0, zorder=2,
        )
        ax_b.plot(
            series_data["x"], series_data["mean"], color=colors[series],
            linestyle=linestyles[series], linewidth=1.75,
            solid_capstyle="round", zorder=3,
        )
        yerr = np.vstack([
            series_data["mean"] - series_data["lo"],
            series_data["hi"] - series_data["mean"],
        ])
        ax_b.errorbar(
            series_data["x"], series_data["mean"], yerr=yerr,
            fmt=markers[series], color=colors[series], markerfacecolor=PAPER,
            markeredgecolor=colors[series], markeredgewidth=1.05,
            markersize=4.7, capsize=2.4, elinewidth=0.85,
            capthick=0.85, linewidth=0, label=labels[series], zorder=4,
        )
    ax_b.axhline(0, color="#4d4d4d", linewidth=0.85, zorder=1)
    ax_b.set_xticks([0, 0.2, 0.4, 0.8])
    ax_b.set_xlabel(r"Score noise $\sigma_s$")
    ax_b.set_ylabel("Relative objective difference (%)")
    ax_b.set_title("(b) Score-conditioning difference", loc="left", fontweight="bold", pad=7)
    ax_b.set_ylim(-10.0, 14.0)
    quiet_axes(ax_b)
    ax_b.legend(frameon=False, loc="lower left", handlelength=2.6)

    kappa_summary = data[
        (data["panel"] == "c_selected_kappa")
        & (data["record_type"] == "summary")
    ]
    kappa_runs = data[
        (data["panel"] == "c_selected_kappa")
        & (data["record_type"] == "run")
    ]
    for series in ["score_proxy", "incident_informed"]:
        for _, group in kappa_runs[kappa_runs["series"] == series].groupby("root_seed", sort=True):
            group = group.sort_values("x")
            ax_c.plot(
                group["x"], group["value"], color=colors[series],
                linestyle=linestyles[series], alpha=0.085, linewidth=0.65, zorder=1,
            )
        series_data = kappa_summary[kappa_summary["series"] == series].sort_values("x")
        ax_c.fill_between(
            series_data["x"].to_numpy(dtype=float),
            series_data["lo"].to_numpy(dtype=float),
            series_data["hi"].to_numpy(dtype=float),
            color=colors[series], alpha=0.105, linewidth=0, zorder=2,
        )
        ax_c.plot(
            series_data["x"], series_data["mean"], color=colors[series],
            linestyle=linestyles[series], linewidth=1.75,
            solid_capstyle="round", zorder=3,
        )
        ax_c.plot(
            series_data["x"], series_data["mean"], linestyle="none",
            marker=markers[series], markerfacecolor=PAPER,
            markeredgecolor=colors[series], markeredgewidth=1.05,
            markersize=4.7, zorder=4,
        )
    ax_c.set_xticks([0, 0.2, 0.4, 0.8])
    ax_c.set_ylim(-0.02, 1.05)
    ax_c.set_xlabel(r"Score noise $\sigma_s$")
    ax_c.set_ylabel(r"Mean selected $\widehat\kappa$")
    ax_c.set_title("(c) Selected score weight", loc="left", fontweight="bold", pad=7)
    quiet_axes(ax_c)

    for suffix in ("pdf", "png"):
        fig.savefig(ROOT / f"figure4_operating_boundaries.{suffix}", bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


if __name__ == "__main__":
    plot_figure4(pd.read_csv(ROOT / "figure4_operating_boundaries.csv"))
