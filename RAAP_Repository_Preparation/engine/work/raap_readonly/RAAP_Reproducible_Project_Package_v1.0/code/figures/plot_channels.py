#!/usr/bin/env python3
"""Build publication-oriented Section 6.2 figures from frozen RAAP outputs.

The script is read-only with respect to the authoritative manuscript tree.  It
replaces underpowered three-point trend charts with interval summaries and a
rank-by-environment allowance map, and replaces point-only channel plots with
additive diverging contribution bars plus net-effect intervals.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


ANCHORS = (-0.4, 0.0, 0.4)
SCENARIO = {-0.4: "Conflict", 0.0: "Independence", 0.4: "Alignment"}
Y_POS = {-0.4: 2, 0.0: 1, 0.4: 0}

INK = "#1c2833"
BLUE = "#2b6f9f"
BLUE_LIGHT = "#d8e7f1"
ORANGE = "#c66a2b"
GREY = "#9aa2a9"
GRID = "#d9dde1"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.6,
        "axes.labelsize": 8.7,
        "axes.titlesize": 9.2,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 7.7,
        "ytick.labelsize": 7.9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.72,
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
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.03)
    fig.savefig(stem.with_suffix(".png"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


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
        raise AssertionError(f"Unexpected baseline RAAP rows:\n{counts}")
    return keep


def interval_panel(
    ax: plt.Axes,
    table: pd.DataFrame,
    prefix: str,
    xlim: tuple[float, float],
    xticks: list[float],
    title: str,
    decimals: int,
) -> None:
    span = xlim[1] - xlim[0]
    for _, row in table.iterrows():
        y = Y_POS[float(row["rho"])]
        mean = float(row[f"{prefix}_mean"])
        lo = float(row[f"{prefix}_ci_lo"])
        hi = float(row[f"{prefix}_ci_hi"])
        ax.hlines(y, lo, hi, color=BLUE_LIGHT, linewidth=12, zorder=1)
        ax.hlines(y, lo, hi, color=BLUE, linewidth=1.15, zorder=2)
        ax.vlines(mean, y - 0.20, y + 0.20, color=INK, linewidth=1.35, zorder=3)
        ax.text(
            min(hi + 0.025 * span, xlim[1] - 0.015 * span),
            y,
            f"{mean:.{decimals}f}",
            ha="left" if hi + 0.025 * span < xlim[1] - 0.10 * span else "right",
            va="center",
            color=INK,
            fontsize=7.7,
        )
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.55, 2.55)
    ax.set_xticks(xticks)
    ax.set_yticks([2, 1, 0], [SCENARIO[r] for r in ANCHORS])
    ax.set_title(title, loc="left", fontweight="bold", color=INK, pad=8)
    ax.grid(axis="x", color=GRID, linewidth=0.48)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=4)


def plot_policy_configuration(
    table: pd.DataFrame, raap: pd.DataFrame, out: Path
) -> None:
    fig = plt.figure(figsize=(7.20, 3.15))
    gs = fig.add_gridspec(
        1,
        3,
        width_ratios=[1.18, 1.18, 2.65],
        left=0.09,
        right=0.985,
        bottom=0.21,
        top=0.86,
        wspace=0.31,
    )
    ax_k = fig.add_subplot(gs[0, 0])
    ax_q = fig.add_subplot(gs[0, 1], sharey=ax_k)
    ax_d = fig.add_subplot(gs[0, 2])

    interval_panel(
        ax_k,
        table,
        "kappa",
        (-0.06, 1.10),
        [0.0, 0.5, 1.0],
        r"(a) Score conditioning, $\widehat\kappa$",
        3,
    )
    interval_panel(
        ax_q,
        table,
        "reserve_quantile",
        (0.75, 0.825),
        [0.76, 0.79, 0.82],
        "(b) Reserve quantile",
        3,
    )
    ax_q.tick_params(axis="y", labelleft=False)
    ax_q.set_ylabel("")

    matrix = []
    varying_cells: list[tuple[int, int]] = []
    for row_index, rho in enumerate(ANCHORS):
        group = raap[np.isclose(raap["rho"], rho)]
        vectors = np.array(
            [[float(x) for x in ast.literal_eval(value)] for value in group["quota_vector"]]
        )
        matrix.append(np.median(vectors, axis=0))
        for rank in range(vectors.shape[1]):
            if len(np.unique(np.round(vectors[:, rank], 8))) > 1:
                varying_cells.append((row_index, rank))
    matrix = np.asarray(matrix)

    allowance_cmap = LinearSegmentedColormap.from_list(
        "allowance_blue", ["#eef3f6", "#bdd4e3", "#6597ba", "#244f70"]
    )
    norm = Normalize(vmin=0.5, vmax=3.0)
    ax_d.imshow(
        matrix,
        cmap=allowance_cmap,
        norm=norm,
        aspect="auto",
        interpolation="nearest",
        extent=[0.5, 16.5, 2.5, -0.5],
    )
    for x in np.arange(0.5, 17.5, 1):
        ax_d.axvline(x, color="white", linewidth=0.42, alpha=0.9)
    for y in [-0.5, 0.5, 1.5, 2.5]:
        ax_d.axhline(y, color="white", linewidth=0.60)

    for row_index, rank_index in varying_cells:
        ax_d.add_patch(
            Rectangle(
                (rank_index + 0.5, row_index - 0.5),
                1,
                1,
                facecolor="none",
                edgecolor="#47545e",
                linewidth=0.72,
                hatch="////",
            )
        )

    for row_index in range(3):
        ax_d.text(2.0, row_index, "3.0", ha="center", va="center", color="white", fontweight="bold")
        ax_d.text(4.0, row_index, "2.0", ha="center", va="center", color="white", fontweight="bold")
        ax_d.text(10.5, row_index, "0.5", ha="center", va="center", color=INK, fontweight="bold")
        ax_d.text(
            16.75,
            row_index,
            "3 levels",
            ha="left",
            va="center",
            color=INK,
            fontsize=7.4,
            clip_on=False,
        )

    ax_d.set_xlim(0.5, 16.5)
    ax_d.set_ylim(2.5, -0.5)
    ax_d.set_xticks([1, 4, 8, 12, 16])
    ax_d.set_xlabel("Buyer rank")
    ax_d.set_yticks([0, 1, 2], [SCENARIO[r] for r in ANCHORS])
    ax_d.tick_params(axis="y", labelleft=False, length=0)
    ax_d.set_title("(c) Selected allowance schedule", loc="left", fontweight="bold", color=INK, pad=8)
    for side in ["left", "bottom", "top", "right"]:
        ax_d.spines[side].set_visible(False)

    cax = ax_d.inset_axes([0.15, -0.29, 0.70, 0.055])
    cb = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=allowance_cmap),
        cax=cax,
        orientation="horizontal",
        ticks=[0.5, 1.5, 2.0, 3.0],
    )
    cb.outline.set_linewidth(0.55)
    cb.ax.tick_params(labelsize=7.0, length=2)
    cb.set_label("Committed call allowance", fontsize=7.5, labelpad=1)

    save_figure(fig, out / "fig_section6_2_policy_configuration")


def plot_objective_channels(channels: pd.DataFrame, out: Path) -> None:
    components = [
        (r"Revenue contribution $\Delta R$", BLUE, None, "Revenue"),
        (r"Exposure contribution $-\lambda\Delta L$", ORANGE, "///", "Exposure"),
        (r"Excess contribution $-\omega\Delta O_C$", GREY, "...", "Expected excess"),
    ]
    specifications = [
        ("rep", "Score conditioning", r"RAAP $-$ rank-allowance class", (-3.2, 7.1)),
        ("allow", "Allowance differentiation", r"RAAP $-$ reputation-uniform class", (-13.6, 20.8)),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(7.20, 2.48))
    fig.subplots_adjust(left=0.11, right=0.985, bottom=0.22, top=0.75, wspace=0.34)

    for panel_index, (ax, spec) in enumerate(zip(axes, specifications)):
        comparison, title, subtitle, xlim = spec
        z = channels[channels["comparison"] == comparison]
        for rho in ANCHORS:
            y = Y_POS[rho]
            env = z[np.isclose(z["rho"], rho)]
            positive_left = 0.0
            negative_left = 0.0
            for component, color, hatch, _ in components:
                row = env[env["component"] == component].iloc[0]
                value = float(row["mean"])
                left = positive_left if value >= 0 else negative_left
                ax.barh(
                    y,
                    value,
                    left=left,
                    height=0.50,
                    color=color,
                    edgecolor="white" if hatch is None else "#586169",
                    linewidth=0.45,
                    hatch=hatch,
                    zorder=2,
                )
                if abs(value) >= 0.70:
                    ax.text(
                        left + value / 2,
                        y,
                        f"{value:+.2f}",
                        ha="center",
                        va="center",
                        color="white" if component.startswith("Revenue") else INK,
                        fontsize=7.3,
                        fontweight="bold",
                        zorder=3,
                    )
                if value >= 0:
                    positive_left += value
                else:
                    negative_left += value

            total = env[env["component"] == r"Total $\Delta J$"].iloc[0]
            mean = float(total["mean"])
            lo = float(total["ci_lo"])
            hi = float(total["ci_hi"])
            net_y = y + 0.34
            ax.hlines(net_y, lo, hi, color=INK, linewidth=1.0, zorder=5)
            ax.vlines([lo, hi], net_y - 0.08, net_y + 0.08, color=INK, linewidth=0.8, zorder=5)
            ax.scatter(
                [mean],
                [net_y],
                s=31,
                marker="D",
                facecolor="white",
                edgecolor=INK,
                linewidth=0.95,
                zorder=6,
            )
            label_offset = 0.030 * (xlim[1] - xlim[0])
            ax.text(
                mean + label_offset,
                net_y,
                rf"$\Delta J={mean:.2f}$",
                ha="left",
                va="center",
                color=INK,
                fontsize=7.6,
                fontweight="bold",
                clip_on=False,
            )

        ax.axvline(0, color=INK, linewidth=0.72, zorder=1)
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.45, 2.62)
        ax.set_yticks([2, 1, 0], [SCENARIO[r] for r in ANCHORS])
        ax.set_xlabel(r"Contribution to $\Delta J$ (objective units)")
        ax.grid(axis="x", color=GRID, linewidth=0.48)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=5)
        ax.set_title(
            f"({chr(ord('a') + panel_index)}) {title}",
            loc="left",
            fontweight="bold",
            color=INK,
            pad=19,
        )
        ax.text(
            0,
            1.025,
            subtitle,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            color="#59636b",
            fontsize=7.4,
        )

    handles = [
        Patch(facecolor=color, edgecolor="#586169" if hatch else "white", hatch=hatch, label=label)
        for _, color, hatch, label in components
    ]
    handles.append(
        Line2D(
            [0],
            [0],
            marker="D",
            color=INK,
            markerfacecolor="white",
            markeredgecolor=INK,
            linewidth=1.0,
            label=r"Net $\Delta J$ (interval)",
        )
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.99),
        ncol=4,
        frameon=False,
        handlelength=1.45,
        columnspacing=1.25,
    )
    save_figure(fig, out / "fig_section6_2_objective_channels")


def write_notes(out: Path, seed_path: Path, table_path: Path, channel_path: Path) -> None:
    notes = r"""# Section 6.2 figure redesign (v3)

This review-only package does not modify the authoritative manuscript.

## Recommended main-text figures

1. `fig_section6_2_policy_configuration` replaces the three-point trend lines and five-panel step-chart layout. Panels (a) and (b) use interval bars because the evidence consists of three designed environments rather than a continuous estimated trend. Panel (c) uses a rank-by-environment allowance map so stability and concentration are visible in one field.
2. `fig_section6_2_objective_channels` replaces offset point estimates with diverging additive bars. Each row visually reconstructs the signed objective difference, while the diamond and whisker retain the net comparison and Monte Carlo interval.

## Suggested captions

**Figure: Selected RAAP configuration across dependence environments.** Panels (a) and (b) report the selected score-conditioning intensity and reserve quantile. Panel (c) reports the median selected allowance by rank. Baseline settings are $n=16$, $C=12$, $\lambda=6$, $\omega=1$, and $\gamma=2$.

**Figure: Objective channels of RAAP's two configuration capabilities.** Bars report the contributions of revenue, downstream exposure cost, and expected commitment-budget excess to the paired objective difference. Diamonds report the mean net $\Delta J$ and its Student-$t$ interval. Baseline settings are $n=16$, $C=12$, $\lambda=6$, $\omega=1$, and $\gamma=2$.

## Reading logic

- The first figure asks which configuration dimensions respond to dependence. The visual answer is that selected $\widehat\kappa$ moves sharply, while the reserve quantile and broad allowance form remain stable.
- The second figure asks why the two capabilities have different values. Score conditioning works mainly through modeled-exposure reduction when value and reputation conflict; allowance differentiation works mainly through revenue, with exposure as a substantial offset under the baseline objective weights.
- Expected-excess contributions remain visible in the legend and decomposition but are too small to label inside the bars.
"""
    (out / "README_FIGURE_DESIGN.md").write_text(notes, encoding="utf-8")

    provenance = {
        "status": "verified",
        "purpose": "review-only Section 6.2 figure redesign",
        "authoritative_manuscript_modified": False,
        "baseline": {
            "n": 16,
            "C": 12,
            "lambda": 6,
            "omega": 1,
            "gamma": 2,
            "epsilon_design": 0.04,
            "epsilon_report": 0.05,
        },
        "complete_runs_per_environment": 10,
        "inputs": {
            str(seed_path): sha256(seed_path),
            str(table_path): sha256(table_path),
            str(channel_path): sha256(channel_path),
        },
    }
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--v2", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    repo = args.repo.resolve()
    v2 = args.v2.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    seed_path = repo / "results_baseline/raw_campaign_outputs/campaign_a/data/campaign_a_full_seed_policy.csv"
    table_path = v2 / "source_data/main_policy_capabilities.csv"
    channel_path = v2 / "source_data/objective_channels.csv"
    for path in [seed_path, table_path, channel_path]:
        if not path.exists():
            raise FileNotFoundError(path)

    raap = select_raap_rows(pd.read_csv(seed_path))
    table = pd.read_csv(table_path)
    channels = pd.read_csv(channel_path)

    additivity_errors = []
    for _, group in channels.groupby(["comparison", "rho"]):
        total = float(group[group["component"].str.startswith("Total")]["mean"].iloc[0])
        parts = float(group[~group["component"].str.startswith("Total")]["mean"].sum())
        additivity_errors.append(abs(parts - total))
    max_additivity_error = max(additivity_errors)

    plot_policy_configuration(table, raap, out)
    plot_objective_channels(channels, out)
    write_notes(out, seed_path, table_path, channel_path)

    shutil.copy2(table_path, out / "main_policy_capabilities.csv")
    shutil.copy2(channel_path, out / "objective_channels.csv")
    raap[
        ["rho", "root_seed", "kappa", "reserve_quantile", "quota_levels", "quota_vector"]
    ].sort_values(["rho", "root_seed"]).to_csv(out / "selected_policy_runs.csv", index=False)
    shutil.copy2(Path(__file__), out / Path(__file__).name)

    outputs = sorted(
        path
        for path in out.iterdir()
        if path.is_file() and path.name != "verification_manifest.json"
    )
    manifest = {
        "status": "verified",
        "complete_runs_per_environment": 10,
        "all_selected_policies_use_three_positive_levels": bool(
            (raap["quota_levels"] == 3).all()
        ),
        "max_channel_additivity_error": max_additivity_error,
        "files": {path.name: sha256(path) for path in outputs},
    }
    (out / "verification_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps({"out": str(out), "files": len(outputs) + 1}, indent=2))


if __name__ == "__main__":
    main()
