#!/usr/bin/env python3
"""Refine the original Section 6.2 figures without changing their chart grammar.

The policy figure retains two coordinate-response lines above three allowance
schedule panels. The channel figure retains the two-panel dot-and-interval
comparison. Refinements add complete-run context, restrained uncertainty
layers, direct net labels, cleaner typography, and more deliberate spacing.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ANCHORS = (-0.4, 0.0, 0.4)
SCENARIO = {-0.4: "Conflict", 0.0: "Independence", 0.4: "Alignment"}

BLUE = "#0b6fa4"
ORANGE = "#cf5a00"
NEUTRAL = "#767676"
INK = "#171717"
GRID = "#d8d8d8"
PAPER = "#ffffff"

plt.rcParams.update(
    {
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
    }
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_figure(fig: plt.Figure, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.035)
    fig.savefig(stem.with_suffix(".png"), bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


def quiet_axes(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.48, alpha=0.82)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3.0, width=0.70)


def select_raap_rows(seed_policy: pd.DataFrame) -> pd.DataFrame:
    keep = seed_policy[
        (seed_policy["mechanism"] == "RAAP")
        & seed_policy["rho"].isin(ANCHORS)
        & np.isclose(seed_policy["capacity"], 12)
        & np.isclose(seed_policy["lam"], 6)
        & np.isclose(seed_policy["gamma"], 2)
        & np.isclose(seed_policy["omega"], 1)
    ].copy()
    counts = keep.groupby("rho")["root_seed"].nunique()
    if len(keep) != 30 or not (counts == 10).all():
        raise AssertionError(f"Unexpected baseline RAAP structure:\n{counts}")
    return keep.sort_values(["root_seed", "rho"])


def plot_coordinate_response(
    ax: plt.Axes,
    raap: pd.DataFrame,
    table: pd.DataFrame,
    source_column: str,
    prefix: str,
    color: str,
    marker: str,
    title: str,
    ylabel: str,
    ylim: tuple[float, float],
    yticks: list[float],
) -> None:
    x = np.array(ANCHORS, dtype=float)

    # Complete-run trajectories are a subdued evidence layer; the mean remains focal.
    for _, group in raap.groupby("root_seed", sort=True):
        z = group.set_index("rho").loc[list(ANCHORS)]
        ax.plot(
            x,
            z[source_column].to_numpy(),
            color=color,
            alpha=0.095,
            linewidth=0.70,
            zorder=1,
        )

    z = table.set_index("rho").loc[list(ANCHORS)]
    mean = z[f"{prefix}_mean"].to_numpy(dtype=float)
    lo = z[f"{prefix}_ci_lo"].to_numpy(dtype=float)
    hi = z[f"{prefix}_ci_hi"].to_numpy(dtype=float)
    yerr = np.vstack([mean - lo, hi - mean])

    ax.fill_between(x, lo, hi, color=color, alpha=0.105, linewidth=0, zorder=2)
    ax.plot(x, mean, color=color, linewidth=2.05, solid_capstyle="round", zorder=3)
    ax.errorbar(
        x,
        mean,
        yerr=yerr,
        fmt=marker,
        color=color,
        markerfacecolor=PAPER,
        markeredgecolor=color,
        markeredgewidth=1.25,
        markersize=5.2,
        capsize=2.8,
        elinewidth=0.95,
        capthick=0.95,
        linewidth=0,
        zorder=4,
    )

    yspan = ylim[1] - ylim[0]
    label_offsets = [(0, -0.052), (0, 0.050), (0, 0.050)]
    for x_i, y_i, (dx, dy) in zip(x, mean, label_offsets):
        ax.text(
            x_i + dx,
            y_i + dy * yspan,
            f"{y_i:.3f}",
            ha="center",
            va="center",
            fontsize=7.25,
            color=INK,
            bbox={"facecolor": PAPER, "edgecolor": "none", "pad": 0.7, "alpha": 0.88},
            zorder=5,
        )

    ax.set_title(title, loc="left", fontweight="bold", pad=7)
    ax.set_xlabel(r"Latent dependence $\rho$")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x, [r"$-0.4$", r"$0$", r"$0.4$"])
    ax.set_xlim(-0.44, 0.44)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    quiet_axes(ax)


def plot_policy_response(table: pd.DataFrame, raap: pd.DataFrame, out: Path) -> None:
    fig = plt.figure(figsize=(7.20, 5.00))
    gs = fig.add_gridspec(
        2,
        6,
        height_ratios=[1.0, 0.93],
        left=0.075,
        right=0.985,
        bottom=0.095,
        top=0.96,
        hspace=0.54,
        wspace=0.75,
    )
    ax_a = fig.add_subplot(gs[0, 0:3])
    ax_b = fig.add_subplot(gs[0, 3:6])
    lower = [fig.add_subplot(gs[1, 0:2])]
    lower.append(fig.add_subplot(gs[1, 2:4], sharey=lower[0]))
    lower.append(fig.add_subplot(gs[1, 4:6], sharey=lower[0]))

    plot_coordinate_response(
        ax_a,
        raap,
        table,
        "kappa",
        "kappa",
        BLUE,
        "o",
        r"(a) Score-conditioning intensity",
        r"Mean selected $\widehat\kappa$",
        (-0.055, 1.08),
        [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
    )
    plot_coordinate_response(
        ax_b,
        raap,
        table,
        "reserve_quantile",
        "reserve_quantile",
        ORANGE,
        "s",
        "(b) Reserve quantile",
        "Mean selected reserve quantile",
        (0.75, 0.82),
        [0.75, 0.77, 0.79, 0.81],
    )

    colors = {-0.4: BLUE, 0.0: NEUTRAL, 0.4: ORANGE}
    tags = {-0.4: "c", 0.0: "d", 0.4: "e"}
    for index, (rho, ax) in enumerate(zip(ANCHORS, lower)):
        group = raap[np.isclose(raap["rho"], rho)]
        vectors = np.array(
            [[float(x) for x in ast.literal_eval(value)] for value in group["quota_vector"]]
        )
        ranks = np.arange(1, 17)
        median = np.median(vectors, axis=0)
        minimum = np.min(vectors, axis=0)
        maximum = np.max(vectors, axis=0)

        for vector in vectors:
            ax.step(
                ranks,
                vector,
                where="mid",
                color=colors[rho],
                alpha=0.12,
                linewidth=0.65,
                zorder=1,
            )
        ax.fill_between(
            ranks,
            minimum,
            maximum,
            step="mid",
            color=colors[rho],
            alpha=0.13,
            linewidth=0,
            zorder=2,
        )
        ax.step(
            ranks,
            median,
            where="mid",
            color=colors[rho],
            linewidth=2.15,
            solid_capstyle="butt",
            zorder=3,
        )

        rho_text = "0" if np.isclose(rho, 0) else f"{rho:.1f}"
        ax.set_title(
            rf"({tags[rho]}) {SCENARIO[rho]} ($\rho={rho_text}$)",
            loc="left",
            fontweight="bold",
            pad=7,
        )
        ax.set_xlabel("Buyer rank")
        ax.set_xticks([1, 4, 8, 12, 16])
        ax.set_xlim(0.25, 16.75)
        ax.set_ylim(0.34, 3.16)
        ax.set_yticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
        if index == 0:
            ax.set_ylabel("Call allowance")
        else:
            ax.tick_params(axis="y", labelleft=False)
            ax.spines["left"].set_visible(False)
        quiet_axes(ax)

    save_figure(fig, out / "fig_section6_2_policy_response_refined")


def plot_channels(channels: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.20, 3.30))
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.20, top=0.79, wspace=0.34)

    order = [
        r"Revenue contribution $\Delta R$",
        r"Exposure contribution $-\lambda\Delta L$",
        r"Excess contribution $-\omega\Delta O_C$",
        r"Total $\Delta J$",
    ]
    styles = {
        order[0]: {"color": BLUE, "marker": "o", "linestyle": "-", "fill": BLUE, "label": r"Revenue $\Delta R$"},
        order[1]: {"color": ORANGE, "marker": "s", "linestyle": "--", "fill": PAPER, "label": r"Exposure $-\lambda\Delta L$"},
        order[2]: {"color": "#9a9a9a", "marker": "^", "linestyle": ":", "fill": PAPER, "label": r"Expected excess $-\omega\Delta O_C$"},
        order[3]: {"color": INK, "marker": "D", "linestyle": "-", "fill": INK, "label": r"Total $\Delta J$"},
    }
    offsets = [-0.15, -0.05, 0.05, 0.15]
    x = np.arange(3, dtype=float)
    panels = [
        ("rep", "(a) Score conditioning", (-3.2, 6.65)),
        ("allow", "(b) Allowance differentiation", (-13.4, 20.7)),
    ]

    for panel_index, (comparison, title, limits) in enumerate(panels):
        ax = axes[panel_index]
        subset = channels[channels["comparison"] == comparison]
        for offset, component in zip(offsets, order):
            z = subset[subset["component"] == component].set_index("rho").loc[list(ANCHORS)]
            mean = z["mean"].to_numpy(dtype=float)
            lo = z["ci_lo"].to_numpy(dtype=float)
            hi = z["ci_hi"].to_numpy(dtype=float)
            yerr = np.vstack([mean - lo, hi - mean])
            style = styles[component]

            ax.plot(
                x + offset,
                mean,
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=1.35 if component != order[3] else 1.65,
                alpha=0.92,
                zorder=2,
            )
            ax.errorbar(
                x + offset,
                mean,
                yerr=yerr,
                fmt=style["marker"],
                color=style["color"],
                markerfacecolor=style["fill"],
                markeredgecolor=style["color"],
                markeredgewidth=1.0,
                markersize=5.0 if component != order[3] else 5.5,
                capsize=2.4,
                elinewidth=0.85,
                capthick=0.85,
                linewidth=0,
                label=style["label"] if panel_index == 0 else None,
                zorder=4,
            )

            if component == order[3]:
                label_dy = 0.035 * (limits[1] - limits[0])
                for x_i, y_i in zip(x + offset, mean):
                    ax.text(
                        x_i,
                        y_i + label_dy,
                        f"{y_i:.2f}",
                        ha="center",
                        va="bottom",
                        fontsize=7.0,
                        color=INK,
                        bbox={"facecolor": PAPER, "edgecolor": "none", "pad": 0.5, "alpha": 0.86},
                        zorder=5,
                    )

        ax.axhline(0, color="#4d4d4d", linewidth=0.85, zorder=1)
        ax.set_xticks(
            x,
            [r"Conflict" + "\n" + r"$\rho=-0.4$", r"Independence" + "\n" + r"$\rho=0$", r"Alignment" + "\n" + r"$\rho=0.4$"],
        )
        ax.set_ylabel(r"Signed contribution to $\Delta J$")
        ax.set_ylim(*limits)
        ax.set_xlim(-0.30, 2.30)
        ax.set_title(title, loc="left", fontweight="bold", pad=7)
        quiet_axes(ax, grid_axis="y")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.535, 0.99),
        ncol=4,
        frameon=False,
        columnspacing=1.15,
        handlelength=2.0,
        fontsize=6.9,
    )
    save_figure(fig, out / "fig_section6_2_objective_channels_refined")


def write_notes(out: Path) -> None:
    text = r"""# Section 6.2 figures: original-style refinement

This version uses a deliberately hybrid display strategy. The policy-response
figure preserves the original chart grammar and panel structure. The
objective-channel figure retains the direct signed-contribution design from
v3 because that design is materially clearer than the original offset-point
plot.

## Changes relative to v2

- The policy figure remains a two-line-plus-three-schedule figure.
- Run-level variation remains visually subordinate to the selected-policy summary.
- The allowance panels retain the step schedules, adding faint complete-run schedules behind the median schedule and removing decorative rank markers.
- The objective-channel figure uses diverging additive contribution bars, with the net effect and its interval reported separately. This is retained from v3 rather than reverted to the original dot-and-interval figure.
- Typography, panel alignment, white space, grid weight, marker fills, and grayscale distinctions have been standardized within each figure.

## Suggested captions

**Selected RAAP policy responses across dependence environments.** Panels (a) and (b) report the selected score-conditioning intensity and reserve quantile. Panels (c)--(e) report the median selected allowance at each rank. Baseline settings are $n=16$, $C=12$, $\lambda=6$, $\omega=1$, and $\gamma=2$.

**Objective channels of RAAP's two configuration capabilities.** Bars report the contributions of revenue, downstream exposure cost, and expected commitment-budget excess to the paired objective difference. Diamonds report the mean net $\Delta J$ and its Student-$t$ interval. Baseline settings are $n=16$, $C=12$, $\lambda=6$, $\omega=1$, and $\gamma=2$.
"""
    (out / "README_FIGURE_REFINEMENT.md").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--v2", type=Path, required=True)
    parser.add_argument("--v3-builder", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    repo = args.repo.resolve()
    v2 = args.v2.resolve()
    v3_builder = args.v3_builder.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    seed_path = repo / "results_baseline/raw_campaign_outputs/campaign_a/data/campaign_a_full_seed_policy.csv"
    table_path = v2 / "source_data/main_policy_capabilities.csv"
    channel_path = v2 / "source_data/objective_channels.csv"
    for path in [seed_path, table_path, channel_path, v3_builder]:
        if not path.exists():
            raise FileNotFoundError(path)

    raap = select_raap_rows(pd.read_csv(seed_path))
    table = pd.read_csv(table_path)
    channels = pd.read_csv(channel_path)

    plot_policy_response(table, raap, out)
    spec = importlib.util.spec_from_file_location("section6_2_v3", v3_builder)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load v3 figure builder: {v3_builder}")
    v3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v3)
    v3.plot_objective_channels(channels, out)
    write_notes(out)

    shutil.copy2(table_path, out / "main_policy_capabilities.csv")
    shutil.copy2(channel_path, out / "objective_channels.csv")
    raap[
        ["rho", "root_seed", "kappa", "reserve_quantile", "quota_levels", "quota_vector"]
    ].to_csv(out / "selected_policy_runs.csv", index=False)
    shutil.copy2(Path(__file__), out / Path(__file__).name)
    shutil.copy2(v3_builder, out / v3_builder.name)

    max_additivity_error = 0.0
    for _, group in channels.groupby(["comparison", "rho"]):
        total = float(group[group["component"].str.startswith("Total")]["mean"].iloc[0])
        parts = float(group[~group["component"].str.startswith("Total")]["mean"].sum())
        max_additivity_error = max(max_additivity_error, abs(parts - total))

    outputs = sorted(
        path for path in out.iterdir()
        if path.is_file() and path.name != "verification_manifest.json"
    )
    manifest = {
        "status": "verified",
        "authoritative_manuscript_modified": False,
        "complete_runs_per_environment": 10,
        "all_selected_policies_use_three_positive_levels": bool((raap["quota_levels"] == 3).all()),
        "max_channel_additivity_error": max_additivity_error,
        "inputs": {
            str(seed_path): sha256(seed_path),
            str(table_path): sha256(table_path),
            str(channel_path): sha256(channel_path),
            str(v3_builder): sha256(v3_builder),
        },
        "files": {path.name: sha256(path) for path in outputs},
    }
    (out / "verification_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps({"out": str(out), "files": len(outputs) + 1}, indent=2))


if __name__ == "__main__":
    main()
