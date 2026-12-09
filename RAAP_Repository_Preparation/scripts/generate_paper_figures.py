#!/usr/bin/env python3
"""Rebuild six historical-layout figure previews from retained evaluation records.

No simulation or policy search is run. Archived plotting functions are reused
with explicitly selected current inputs; their old default data are never used.
Frozen manuscript assets are read only and are not replaced by this command.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import ast
from contextlib import contextmanager
from decimal import Decimal, ROUND_HALF_UP

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def module(path, name):
    plt.rcdefaults()
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def interval(series):
    x = np.asarray(series, dtype=float)
    if len(x) != 10 or not np.isfinite(x).all():
        raise ValueError("The reference figure requires ten finite replications")
    mean = x.mean()
    half = t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(mean), float(mean-half), float(mean+half)


def paired_values(frame, column, right):
    pivot = frame.pivot(index="root_seed", columns="policy_class", values=column)
    if len(pivot) != 10 or pivot[["RAAP", right]].isna().any().any():
        raise ValueError(f"Incomplete paired records: {right}, {column}")
    return pivot["RAAP"] - pivot[right]


def external_figure(m, out):
    """Use the retained E3 panel logic with the current frozen figure's styling.

    The archived standalone main() predates the STIX font and negative lower
    limit used in the frozen manuscript. Preserve these visible final settings.
    """
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "pdf.fonttype": 42,
                         "axes.unicode_minus": True})
    rows = m.load_rows()
    fig, axes = plt.subplots(2, 2, figsize=(7.35, 5.15), sharey="row")
    for ax, comparison, block, title, xlabel in [
        (axes[0, 0], "score_conditioning", "scale", "(a) Score conditioning by buyer scale", r"Buyers $n$ ($C/n=0.75$)"),
        (axes[0, 1], "score_conditioning", "dispersion", "(b) Score conditioning by value dispersion", r"Value dispersion $\sigma$ (mean matched)"),
        (axes[1, 0], "allowance_differentiation", "scale", "(c) Allowance differentiation by buyer scale", r"Buyers $n$ ($C/n=0.75$)"),
        (axes[1, 1], "allowance_differentiation", "dispersion", "(d) Allowance differentiation by value dispersion", r"Value dispersion $\sigma$ (mean matched)"),
    ]:
        m.panel(ax, rows, comparison, block, title, xlabel)
    for ax in axes[:, 0]:
        ax.set_ylabel("Relative provider-objective difference (%)", fontsize=8.5)
    axes[0, 0].set_ylim(-1., 15.4)
    axes[1, 0].set_ylim(-1.5, 37.)
    handles = [Line2D([0], [0], color=m.STYLE[rho]["color"], linestyle=m.STYLE[rho]["ls"],
                      marker=m.STYLE[rho]["marker"], markerfacecolor=m.STYLE[rho]["mfc"],
                      markeredgecolor=m.STYLE[rho]["color"], linewidth=1.35,
                      markersize=4.5, label=m.STYLE[rho]["label"]) for rho in m.RHO_ORDER]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, 1.005), ncol=3,
               frameon=False, fontsize=8., handlelength=2.7, columnspacing=1.5)
    fig.subplots_adjust(left=.10, right=.985, bottom=.095, top=.915, wspace=.18, hspace=.34)
    fig.savefig(out / "fig_section6_3_external_robustness.pdf", bbox_inches="tight", pad_inches=.03)
    fig.savefig(out / "fig_section6_3_external_robustness.png", dpi=420, bbox_inches="tight", pad_inches=.03)
    plt.close(fig)



OUTPUT_NAMES = {
    'fig_section6_2_policy_response_refined': 'fig2',
    'fig_section6_2_objective_channels': 'fig3',
    'fig_section6_3_external_robustness': 'fig4',
    'figure3_configuration_regions': 'figD1',
    'figure_D1_policy_differences': 'figD2',
    'figure_D2_capacity_controls': 'figD3',
}
LABEL_REPLACEMENTS = (
    ('Score-conditioning intensity', 'Reputation-weighting parameter'),
    ('Score conditioning', 'Reputation weighting'),
    ('Exposure weight', 'Exposure price'),
    ('Excess weight', 'Excess price'),
    ('objective units', 'payoff units'),
    ('Objective-unit difference', 'Payoff difference'),
    ('Objective-unit gain', 'Payoff gain'),
    ('Relative provider-objective difference (%)', 'Relative payoff difference (%)'),
    ('Independence', 'Independent'),
    ('Alignment', 'Aligned'),
    ('Latent dependence', 'Latent correlation parameter'),
    ('Dependence', 'Latent correlation parameter'),
    ('Buyers ', 'Number of buyers '),
    ('by buyer scale', 'by market size'),
    ('Minimum-service floor', 'Minimum allowance'),
    ('Selected allowance schedule', 'Selected rank-allowance vector'),
    ('Mean selected reserve quantile', 'Mean selected reserve-price quantile'),
    ('Reserve quantile', 'Reserve-price quantile'),
    ('Score gain only', 'Reputation weighting only'),
    ('Allowance gain only', 'Allowance differentiation only'),
    ('Neither gain detected', 'No positive gain detected'),
    ('Both gains detected', 'Both capabilities'),
    ('posted policy', 'posted'),
    ('rank--allowance', 'rank-allowance'),
    ('reputation--uniform', 'reputation-uniform'),
)
LABEL_AUDIT = []


def renamed_label(text):
    for old, new in LABEL_REPLACEMENTS:
        text = text.replace(old, new)
    return text


def plot_data_signature(fig):
    """Snapshot numerical artists and axes before changing text labels."""
    h = hashlib.sha256()
    for ax in fig.axes:
        for value in (ax.get_xlim(), ax.get_ylim(), ax.get_position().bounds):
            h.update(np.asarray(value, dtype=float).tobytes())
        for line in ax.lines:
            h.update(np.asarray(line.get_xydata(), dtype=float).tobytes())
        for coll in ax.collections:
            for path in coll.get_paths():
                h.update(path.vertices.tobytes())
            h.update(np.asarray(coll.get_offsets(), dtype=float).tobytes())
        for patch in ax.patches:
            h.update(patch.get_path().vertices.tobytes())
            h.update(patch.get_transform().get_matrix().tobytes())
    return h.hexdigest()


@contextmanager
def finalized_figure_labels():
    """Apply final labels to Matplotlib artists, keeping archived code intact."""
    from matplotlib.figure import Figure
    from matplotlib.text import Text
    from matplotlib.patches import Patch
    original_savefig = Figure.savefig

    def savefig(fig, fname, *args, **kwargs):
        path = Path(fname)
        original_stem = path.stem
        if original_stem not in OUTPUT_NAMES:
            return original_savefig(fig, fname, *args, **kwargs)
        if not getattr(fig, '_raap_labels_finalized', False):
            fig.canvas.draw()
            before = plot_data_signature(fig)
            changes = []
            # Fixed tick formatters otherwise restore old strings during savefig.
            for ax in fig.axes:
                xlim, ylim = ax.get_xlim(), ax.get_ylim()
                for axis, setter, getter in ((ax.xaxis, ax.set_xticks, ax.get_xticks),
                                             (ax.yaxis, ax.set_yticks, ax.get_yticks)):
                    old_labels = [text.get_text() for text in axis.get_majorticklabels()]
                    new_labels = [renamed_label(text) for text in old_labels]
                    if old_labels != new_labels:
                        setter(getter(), new_labels)
                        changes.extend({'before': a, 'after': b} for a, b in zip(old_labels, new_labels) if a != b)
                ax.set_xlim(xlim); ax.set_ylim(ylim)
            for artist in fig.findobj(match=Text):
                old = artist.get_text()
                new = renamed_label(old)
                if original_stem == 'figure3_configuration_regions':
                    new = {
                        'No positive gain detected': 'No positive\ngain detected',
                        'Reputation weighting only': 'Reputation\nweighting only',
                        'Allowance differentiation only': 'Allowance\ndifferentiation only',
                        'Both capabilities': 'Both\ncapabilities',
                    }.get(new, new)
                if old != new:
                    artist.set_text(new)
                    changes.append({'before': old, 'after': new})
            linewidth_updates = 0
            if original_stem == 'figure3_configuration_regions':
                for patch in fig.findobj(match=Patch):
                    width = patch.get_linewidth()
                    if 0 < width < .5:
                        patch.set_linewidth(.5)
                        linewidth_updates += 1
            after = plot_data_signature(fig)
            if before != after:
                raise AssertionError('Numerical plot data or axes changed while updating labels')
            LABEL_AUDIT.append({'figure': OUTPUT_NAMES[original_stem],
                                'changes': changes,
                                'linewidths_raised_to_0_5_pt': linewidth_updates,
                                'plot_data_and_axes_unchanged': before == after})
            fig._raap_labels_finalized = True
        target = path.with_name(OUTPUT_NAMES[original_stem] + path.suffix)
        return original_savefig(fig, target, *args, **kwargs)

    Figure.savefig = savefig
    try:
        yield
    finally:
        Figure.savefig = original_savefig


def plot_current_policy_response(m, table, raap, out):
    """Final two-upper/one-lower Figure 2 arrangement, from retained records.

    The archived response plotter contains three duplicate lower panels. The
    accepted figure combines the identical schedules into one full-width panel.
    These axes rectangles are the accepted PDF's coordinates in points; the
    original response primitives, plot values, colors, limits and intervals are
    retained. Fonts can still render differently across Matplotlib releases.
    """
    width, height = 506.2183837890625, 318.2300109863281
    fig = plt.figure(figsize=(width / 72, height / 72))
    boxes = ((31.954374313354492, 16.27001953125, 240.69065856933594, 144.59910583496094),
             (294.96209716796875, 16.27001953125, 503.6983642578125, 144.59910583496094),
             (31.954374313354492, 209.0459747314453, 503.6983642578125, 288.6100158691406))
    axes = [fig.add_axes((x0 / width, (height-y1) / height,
                         (x1-x0) / width, (y1-y0) / height)) for x0,y0,x1,y1 in boxes]
    m.plot_coordinate_response(axes[0], raap, table, 'kappa', 'kappa', m.BLUE, 'o',
                               '(a) Score-conditioning intensity', r'Mean selected $\widehat\kappa$',
                               (-.055, 1.08), [0., .2, .4, .6, .8, 1.])
    m.plot_coordinate_response(axes[1], raap, table, 'reserve_quantile', 'reserve_quantile', m.ORANGE, 's',
                               '(b) Reserve quantile', 'Mean selected reserve quantile',
                               (.75, .82), [.75, .77, .79, .81])
    # Printed means in the accepted figure use half-up at three decimals.
    # Strip floating-point noise at 12 decimals before handling an exact tie.
    # The numerical means, confidence intervals and plotted coordinates do not change.
    for ax, prefix in zip(axes[:2], ('kappa', 'reserve_quantile')):
        means = table.set_index('rho').loc[list(m.ANCHORS), prefix + '_mean']
        for artist, value in zip(ax.texts, means):
            artist.set_text(str(Decimal(str(round(float(value), 12))).quantize(
                Decimal('0.001'), rounding=ROUND_HALF_UP)))
    vectors = np.array([ast.literal_eval(x) for x in raap.quota_vector], dtype=float)
    if vectors.shape != (30, 16) or not np.allclose(vectors, vectors[0], atol=1e-12, rtol=0):
        raise ValueError('The common schedule panel requires all 30 retained policies to agree')
    expected_schedule = np.array([3., 3., 3., 2.] + [.5] * 12)
    if not np.allclose(vectors[0], expected_schedule, atol=1e-12, rtol=0):
        raise ValueError('The retained reference schedule differs from the accepted Figure 2')
    ax = axes[2]
    ax.step(np.arange(1, 17), vectors[0], where='mid', color=m.INK, linewidth=2.15, solid_capstyle='butt')
    ax.set_xlim(.25, 16.75); ax.set_ylim(0, 3.4)
    ax.set_xticks(np.arange(1, 17)); ax.set_yticks([.5, 1., 1.5, 2., 2.5, 3.])
    ax.set_xlabel('Buyer rank'); ax.set_ylabel('Call allowance')
    ax.set_title('(c) Selected allowance schedule (all 30 policies)', loc='left', fontweight='bold', pad=7)
    for x, y, label in [(2, 3.18, '3'), (4, 2.18, '2'), (10.5, .68, '0.5')]:
        ax.text(x, y, label, ha='center', va='center', fontsize=7.25, color=m.INK)
    m.quiet_axes(ax)
    fig.savefig(out / 'fig_section6_2_policy_response_refined.pdf', bbox_inches=None, pad_inches=0)
    fig.savefig(out / 'fig_section6_2_policy_response_refined.png', dpi=420, bbox_inches=None, pad_inches=0)
    plt.close(fig)


def validate_plot_source_tables(data_out, reference):
    """Compare regenerated plotting inputs against retained final inputs."""
    checks = []
    for path in sorted(data_out.glob('*.csv')):
        target = reference / path.name
        if not target.exists():
            raise FileNotFoundError(f'Missing retained plot input: {target}')
        got, expected = pd.read_csv(path), pd.read_csv(target)
        pd.testing.assert_frame_equal(got, expected, check_dtype=False,
                                      check_exact=False, rtol=1e-12, atol=1e-12)
        checks.append({'file': path.name, 'rows': len(got),
                       'columns': len(got.columns), 'matches_retained_input': True})
    return checks



def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--output", "--out", "--output-dir", type=Path)
    args = ap.parse_args()
    root = args.root.resolve()
    out = (args.output or root / "results_recomputed" / "figures").resolve()
    for protected in (root / "paper_assets", root / "documentation", root / "engine", root / "extensions"):
        if out == protected or protected in out.parents:
            raise ValueError("Output must not overwrite retained source data or paper assets")
    if out == root:
        raise ValueError("Choose a separate output directory")
    out.mkdir(parents=True, exist_ok=True)
    data_out = out / "source_data"
    data_out.mkdir(exist_ok=True)
    engine = root / "engine/work/raap_readonly/RAAP_Reproducible_Project_Package_v1.0"
    revision = root / "engine/work/raap_ecra_revision_v1"
    current = root / "extensions/consistency/data"
    scripts = engine / "code/figures"
    inputs = [current / x for x in ["c1_refined121_seed_policy_results.csv", "economic_results.csv",
                                    "main_figure4_current_data.csv"]]
    input_scripts = [scripts / x for x in ["plot_responses.py", "plot_channels.py",
                                           "build_external_robustness_figure.py"]]
    input_scripts.append(revision / "revision_tools/build_supplement_figures.py")
    economic = pd.read_csv(current / "economic_results.csv")
    selected = pd.read_csv(current / "c1_refined121_seed_policy_results.csv")
    raap = selected[selected.mechanism.eq("RAAP")].copy().sort_values(["root_seed", "rho"])
    if len(raap) != 30 or set(raap.rho) != {-.4, 0., .4}:
        raise ValueError("Expected the 30 current RAAP policies")
    table = []
    for rho, frame in raap.groupby("rho"):
        row = {"rho": rho}
        for metric in ["kappa", "reserve_quantile"]:
            mean, low, high = interval(frame[metric])
            row.update({metric + "_mean": mean, metric + "_ci_lo": low, metric + "_ci_hi": high})
        table.append(row)
    table = pd.DataFrame(table)
    table.to_csv(data_out / "figure2_policy_summary.csv", index=False)
    raap.to_csv(data_out / "figure2_selected_policies.csv", index=False)
    m = module(scripts / "plot_responses.py", "raap_plot_responses_current")
    plot_current_policy_response(m, table, raap, out)

    headline = economic[economic.task.eq("headline")]
    channel_rows = []
    for comparison, right in [("rep", "rank_allowance"), ("allow", "reputation_uniform")]:
        for rho in [-.4, 0., .4]:
            frame = headline[np.isclose(headline.rho, rho)]
            components = [
                ("R", 1., r"Revenue contribution $\Delta R$"),
                ("L", -6., r"Exposure contribution $-\lambda\Delta L$"),
                ("O_C", -1., r"Excess contribution $-\omega\Delta O_C$"),
                ("J", 1., r"Total $\Delta J$"),
            ]
            for metric, multiplier, label in components:
                mean, low, high = interval(multiplier * paired_values(frame, metric, right))
                channel_rows.append(dict(comparison=comparison, benchmark=right, rho=rho,
                                         component=label, mean=mean, ci_lo=low, ci_hi=high, n=10))
    channels = pd.DataFrame(channel_rows)
    channels.to_csv(data_out / "figure3_objective_channels.csv", index=False)
    m = module(scripts / "plot_channels.py", "raap_plot_channels_current")
    m.plot_objective_channels(channels, out)

    # Current E3 intervals are joined to the unchanged design metadata by explicit
    # cell and comparison keys. Old numerical columns are replaced, never plotted.
    metadata_path = root / "paper_assets/figure_inputs/figure4_current_e3.csv"
    metadata = pd.read_csv(metadata_path)
    current_e3 = pd.read_csv(current / "main_figure4_current_data.csv")
    cols = ["cell_id", "comparison", "n_buyers", "capacity", "rho", "value_sigma", "scale_block", "dispersion_block"]
    e3 = current_e3.merge(metadata[cols], on=["cell_id", "comparison"], validate="one_to_one")
    if len(e3) != 30 or len(current_e3) != 30:
        raise ValueError("Expected all thirty current E3 comparisons")
    e3 = e3.rename(columns={"mean_pct": "delta_percent_mean_of_root_ratios",
                           "low_pct": "delta_percent_simultaneous_low",
                           "high_pct": "delta_percent_simultaneous_high"})
    e3_path = data_out / "figure4_current_e3.csv"
    e3.to_csv(e3_path, index=False)
    m = module(scripts / "build_external_robustness_figure.py", "raap_external_current")
    m.INPUT, m.OUTPUT = e3_path, out / "fig_section6_3_external_robustness.pdf"
    external_figure(m, out)

    m = module(input_scripts[-1], "raap_supplement_current")
    m.FIGURES, m.SOURCE_DATA = out, data_out
    m.set_style()
    m.build_policy_map(economic)
    m.build_policy_differences(economic)
    m.build_capacity_controls(economic)

    figure_map = {
        "main_figure_2": "fig_section6_2_policy_response_refined",
        "main_figure_3": "fig_section6_2_objective_channels",
        "main_figure_4": "fig_section6_3_external_robustness",
        "appendix_figure_D1": "figure3_configuration_regions",
        "appendix_figure_D2": "figure_D1_policy_differences",
        "appendix_figure_D3": "figure_D2_capacity_controls",
    }
    references = root / "paper_assets/figures"
    current_figure_names = {"fig2": "Fig3", "fig3": "Fig5", "fig4": "Fig7",
                            "figD1": "FigS1", "figD2": "FigS2", "figD3": "FigS3"}
    source_table_checks = validate_plot_source_tables(data_out, root / "paper_assets/figure_inputs")
    report = {
        "mode": "current retained data; no simulation or policy search",
        "source_table_checks": source_table_checks,
        "label_checks": LABEL_AUDIT,
        "figure2_annotation_rounding": "Decimal half-up at three places after 12-decimal float-noise normalization; plotted values unchanged.",
        "figure_number_to_filename": {key: OUTPUT_NAMES[value] for key, value in figure_map.items()},
        "inputs": [{"path": str(p.relative_to(root)), "sha256": sha256(p)}
                   for p in inputs + input_scripts + [metadata_path]],
        "outputs": [{"name": p.name, "sha256": sha256(p)} for p in sorted(out.glob("*.pdf"))],
        "legacy_output_to_current_figure": current_figure_names,
        "frozen_reference_assets": [{"name": name + ".pdf", "sha256": sha256(references / (name + ".pdf"))}
                                    for name in current_figure_names.values()],
        "note": "The regenerated source tables are checked against the retained inputs. The plots use historical layouts, not all current approved panel arrangements. These previews must not replace the current frozen PDFs in paper_assets/figures.",
    }
    (out / "figure_generation_manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"figures": len(figure_map), "output": str(out), "simulation_run": False}, ensure_ascii=False))


if __name__ == "__main__":
    with finalized_figure_labels():
        main()
