#!/usr/bin/env python3
"""Build the revised Appendix D figures from the frozen final evaluation."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Rectangle


REVISION_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REVISION_ROOT / "results" / "final_shared_evaluation_v1" / "economic" / "economic_results.csv"
FIGURES = REVISION_ROOT / "manuscript_revision_v1" / "figures"
SOURCE_DATA = REVISION_ROOT / "revision_generated_data"

BLUE = "#0b6fa4"
ORANGE = "#cf5a00"
NEUTRAL = "#767676"
INK = "#171717"
GRID = "#d8d8d8"
PAPER = "#ffffff"
T975_DF9 = 2.2621571628540993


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


def mean_interval(values: pd.Series) -> tuple[float, float, float]:
    values = values.astype(float)
    mean = float(values.mean())
    half = T975_DF9 * float(values.std(ddof=1)) / np.sqrt(len(values))
    return mean, mean - half, mean + half


def paired_summary(frame: pd.DataFrame, left: str, right: str) -> tuple[float, float, float]:
    pivot = frame.pivot(index="root_seed", columns="policy_class", values="J")
    if len(pivot) != 10 or left not in pivot or right not in pivot:
        raise ValueError(f"Incomplete comparison: {left} minus {right}")
    return mean_interval(pivot[left] - pivot[right])


def quiet_axes(ax, grid_axis: str = "y") -> None:
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.48, alpha=0.82)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3.0, width=0.70)


def campaign_frame(data: pd.DataFrame, rho: float, capacity: float, lam: float) -> pd.DataFrame:
    return data[
        data["task"].eq("campaign_a")
        & np.isclose(data["rho"], rho)
        & np.isclose(data["capacity"], capacity)
        & np.isclose(data["lambda"], lam)
        & np.isclose(data["omega"], 1.0)
        & np.isclose(data["gamma"], 2.0)
        & data["policy_class"].isin(["RAAP", "posted_price", "rank_allowance", "reputation_uniform"])
    ]


def build_policy_map(data: pd.DataFrame) -> None:
    records = []
    rhos = [round(-0.4 + 0.1 * i, 1) for i in range(9)]
    panels = [
        ("a_exposure_weight_C12", "lambda", [2.0, 6.0, 10.0], 12.0),
        ("b_capacity_lambda6", "capacity", [8.0, 12.0, 14.0], 6.0),
    ]
    for panel, x_name, x_values, fixed in panels:
        for x_value in x_values:
            for rho in rhos:
                capacity = fixed if x_name == "lambda" else x_value
                lam = x_value if x_name == "lambda" else fixed
                frame = campaign_frame(data, rho, capacity, lam)
                score = paired_summary(frame, "RAAP", "rank_allowance")
                allowance = paired_summary(frame, "RAAP", "reputation_uniform")
                score_state = "positive" if score[1] > 0 else "nonpositive"
                allowance_state = "positive" if allowance[1] > 0 else "nonpositive"
                records.append({
                    "panel": panel,
                    "x_variable": x_name,
                    "x_value": x_value,
                    "rho": rho,
                    "capacity": capacity,
                    "lambda": lam,
                    "score_conditional_state": score_state,
                    "allowance_conditional_state": allowance_state,
                    "score_conditional_delta_mean": score[0],
                    "score_conditional_delta_lo": score[1],
                    "score_conditional_delta_hi": score[2],
                    "allowance_conditional_delta_mean": allowance[0],
                    "allowance_conditional_delta_lo": allowance[1],
                    "allowance_conditional_delta_hi": allowance[2],
                })
    source = pd.DataFrame(records)
    source.to_csv(SOURCE_DATA / "figure3_configuration_regions.csv", index=False)

    styles = {
        "both": {"face": BLUE, "hatch": "", "open": False},
        "score_only": {"face": "#a9cfe3", "hatch": "\\\\\\", "open": False},
        "allowance_only": {"face": ORANGE, "hatch": "///", "open": False},
        "neither": {"face": PAPER, "hatch": "", "open": True},
    }

    def category(row) -> str:
        score_on = row.score_conditional_state == "positive"
        allowance_on = row.allowance_conditional_state == "positive"
        if score_on and allowance_on:
            return "both"
        if score_on:
            return "score_only"
        if allowance_on:
            return "allowance_only"
        return "neither"

    source["display_category"] = source.apply(category, axis=1)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.65))
    for ax, (panel, x_name, x_values, _) in zip(axes, panels):
        frame = source[source["panel"].eq(panel)]
        for _, row in frame.iterrows():
            x = x_values.index(float(row[x_name]))
            y = rhos.index(round(float(row.rho), 1))
            style = styles[row.display_category]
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
        ax.set_ylim(-0.5, len(rhos) - 0.5)
        ax.set_xticks(range(len(x_values)), [f"{x:g}" for x in x_values])
        ax.set_yticks(range(len(rhos)), [f"{rho:+.1f}" if rho else "0.0" for rho in rhos])
        ax.tick_params(direction="out", length=3.0, width=0.70)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_title(r"(a) Exposure weight at $C=12$", loc="left", fontweight="bold", pad=7)
    axes[0].set_xlabel(r"Exposure weight $\lambda$")
    axes[0].set_ylabel(r"Dependence $\rho$")
    axes[1].set_title(r"(b) Budget at $\lambda=6$", loc="left", fontweight="bold", pad=7)
    axes[1].set_xlabel(r"Budget $C$")
    legend = [
        Patch(facecolor=PAPER, edgecolor=NEUTRAL, linewidth=0.8, label="Neither gain detected"),
        Patch(facecolor="#a9cfe3", edgecolor=INK, linewidth=0.3, hatch="\\\\\\", label="Score gain only"),
        Patch(facecolor=ORANGE, edgecolor=INK, linewidth=0.3, hatch="///", label="Allowance gain only"),
        Patch(facecolor=BLUE, edgecolor=INK, linewidth=0.3, label="Both gains detected"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.012), handlelength=1.35,
               handletextpad=0.42, columnspacing=1.00, fontsize=7.8)
    fig.subplots_adjust(left=0.085, right=0.995, top=0.92, bottom=0.21, wspace=0.23)
    for suffix in ("pdf", "png"):
        fig.savefig(FIGURES / f"figure3_configuration_regions.{suffix}", dpi=420,
                    bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


def build_policy_differences(data: pd.DataFrame) -> None:
    colors = {-0.4: BLUE, 0.0: NEUTRAL, 0.4: ORANGE}
    styles = {-0.4: "-", 0.0: "--", 0.4: "-."}
    markers = {-0.4: "o", 0.0: "s", 0.4: "^"}
    labels = {-0.4: "Conflict", 0.0: "Independence", 0.4: "Alignment"}
    comparisons = [
        ("diff_joint", "posted_price", "(a) RAAP minus posted policy"),
        ("diff_rep", "rank_allowance", "(b) RAAP minus rank--allowance"),
        ("diff_allow", "reputation_uniform", "(c) RAAP minus reputation--uniform"),
    ]
    records = []
    for rho in (-0.4, 0.0, 0.4):
        for lam in (0, 2, 4, 6, 8, 10):
            frame = campaign_frame(data, rho, 12.0, float(lam))
            for metric, comparator, _ in comparisons:
                mean, low, high = paired_summary(frame, "RAAP", comparator)
                records.append({"rho": rho, "lam": lam, "metric": metric,
                                "mean": mean, "lo": low, "hi": high, "n": 10})
    source = pd.DataFrame(records)
    source.to_csv(SOURCE_DATA / "figure_D1_policy_differences.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(7.20, 2.68))
    for axis, (metric, _, title) in zip(axes, comparisons):
        for rho in (-0.4, 0.0, 0.4):
            frame = source[source["metric"].eq(metric) & np.isclose(source["rho"], rho)].sort_values("lam")
            x = frame["lam"].to_numpy(float)
            mean = frame["mean"].to_numpy(float)
            low = frame["lo"].to_numpy(float)
            high = frame["hi"].to_numpy(float)
            axis.fill_between(x, low, high, color=colors[rho], alpha=0.10, linewidth=0)
            axis.plot(x, mean, color=colors[rho], linestyle=styles[rho], linewidth=1.65)
            axis.plot(x, mean, linestyle="none", marker=markers[rho], markersize=4.4,
                      markerfacecolor=PAPER, markeredgecolor=colors[rho], markeredgewidth=1.0,
                      label=labels[rho])
        axis.axhline(0, color="#4d4d4d", linewidth=0.80)
        axis.set_xticks([0, 2, 4, 6, 8, 10])
        axis.set_xlabel(r"Exposure weight $\lambda$")
        axis.set_title(title, loc="left", fontweight="bold", pad=7)
        quiet_axes(axis)
    axes[0].set_ylabel("Objective-unit difference")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3,
               frameon=False, bbox_to_anchor=(0.5, 0.005), handlelength=2.1,
               handletextpad=0.5, columnspacing=1.25)
    fig.subplots_adjust(left=0.075, right=0.995, top=0.90, bottom=0.25, wspace=0.34)
    for suffix in ("pdf", "png"):
        fig.savefig(FIGURES / f"figure_D1_policy_differences.{suffix}",
                    bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


def build_capacity_controls(data: pd.DataFrame) -> None:
    base = data[
        data["task"].eq("g3_capacity")
        & data["policy_class"].eq("RAAP")
        & data["sla_method"].eq("point_alpha")
        & np.isclose(data["tau"], 0.0)
    ]
    omega_records = []
    for omega in (1, 10, 100, 300, 1000, 3000, 10000):
        frame = base[np.isclose(base["rho"], -0.4) & np.isclose(base["quota_floor"], 0.5)
                     & np.isclose(base["omega"], omega)]
        mean, low, high = mean_interval(frame["O_C"])
        omega_records.append({"omega": omega, "mean": mean, "lo": low, "hi": high})
    omega_source = pd.DataFrame(omega_records)

    floor_records = []
    for rho in (-0.4, 0.0, 0.4):
        frame = base[np.isclose(base["rho"], rho) & np.isclose(base["omega"], 1.0)]
        pivot = frame.pivot(index="root_seed", columns="quota_floor", values="J")
        mean, low, high = mean_interval(pivot[0.0] - pivot[0.5])
        floor_records.append({"rho": rho, "mean": mean, "lo": low, "hi": high})
    floor_source = pd.DataFrame(floor_records)
    pd.concat([omega_source.assign(panel="a_expected_excess"),
               floor_source.assign(panel="b_minimum_service")],
              ignore_index=True, sort=False).to_csv(
        SOURCE_DATA / "figure_D2_capacity_controls.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(5.45, 2.90))
    axes[0].fill_between(omega_source["omega"], omega_source["lo"], omega_source["hi"],
                         color=BLUE, alpha=0.10, linewidth=0)
    axes[0].plot(omega_source["omega"], omega_source["mean"], color=BLUE, linewidth=1.75)
    axes[0].plot(omega_source["omega"], omega_source["mean"], linestyle="none", marker="o",
                 markersize=4.6, markerfacecolor=PAPER, markeredgecolor=BLUE, markeredgewidth=1.05)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1,000", "10,000"])
    axes[0].set_xlabel(r"Excess weight $\omega$")
    axes[0].set_ylabel(r"Mean expected excess $O_C$")
    axes[0].set_title("(a) Expected excess", loc="left", fontweight="bold", pad=7)
    quiet_axes(axes[0])

    labels = ["Conflict", "Independence", "Alignment"]
    y = np.arange(3)
    means = floor_source["mean"].to_numpy(float)
    lows = floor_source["lo"].to_numpy(float)
    highs = floor_source["hi"].to_numpy(float)
    axes[1].barh(y, means, color=[BLUE, NEUTRAL, ORANGE],
                 edgecolor=[BLUE, NEUTRAL, ORANGE], linewidth=0.9)
    axes[1].errorbar(means, y, xerr=np.vstack([means - lows, highs - means]), fmt="none",
                     ecolor=INK, elinewidth=0.85, capsize=2.3, capthick=0.85)
    axes[1].set_yticks(y, labels)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Objective-unit gain")
    axes[1].set_title("(b) Minimum-service floor", loc="left", fontweight="bold", pad=7)
    quiet_axes(axes[1], grid_axis="x")
    fig.subplots_adjust(left=0.10, right=0.995, top=0.90, bottom=0.22, wspace=0.52)
    for suffix in ("pdf", "png"):
        fig.savefig(FIGURES / f"figure_D2_capacity_controls.{suffix}",
                    bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    SOURCE_DATA.mkdir(parents=True, exist_ok=True)
    set_style()
    data = pd.read_csv(RESULTS)
    build_policy_map(data)
    build_policy_differences(data)
    build_capacity_controls(data)


if __name__ == "__main__":
    main()
