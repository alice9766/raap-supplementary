#!/usr/bin/env python3
"""Rebuild the seven current manuscript figures from retained data and TeX.

No simulation or policy search is run. Historical plotting functions are reused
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
import shutil
import subprocess
import tempfile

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


def export_timing(main_tex, out, compile_tex):
    text = main_tex.read_text(encoding="utf-8")
    found = [b for b in re.findall(r"\\begin\{figure\}.*?\\end\{figure\}", text, re.S)
             if r"\label{fig:timing}" in b]
    if len(found) != 1:
        raise ValueError("Expected the unique Figure 1 timing environment")
    table = re.search(r"\\begin\{tabular\}.*?\\end\{tabular\}", found[0], re.S).group()
    source = (r"\documentclass[preprint,12pt,authoryear]{elsarticle}" + "\n"
              r"\usepackage[T1]{fontenc}" + "\n"
              r"\IfFileExists{lmodern.sty}{\usepackage{lmodern}}{}" + "\n"
              r"\usepackage[active,tightpage]{preview}" + "\n"
              r"\setlength{\PreviewBorder}{3pt}" + "\n"
              r"\begin{document}\begin{preview}\scriptsize" + "\n"
              + table + "\n" + r"\end{preview}\end{document}" + "\n")
    target = out / "figure1_timing.tex"
    target.write_text(source, encoding="utf-8")
    if not compile_tex:
        return "tex_only_requested"
    if not shutil.which("pdflatex"):
        return "tex_only_pdflatex_unavailable"
    # Run in a temporary directory so logs and class copies do not pollute output.
    with tempfile.TemporaryDirectory(prefix="raap_figure1_") as temp:
        temp = Path(temp)
        shutil.copy2(target, temp / target.name)
        classfile = main_tex.parent / "elsarticle.cls"
        if classfile.exists():
            shutil.copy2(classfile, temp / classfile.name)
        command = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", target.name]
        run = subprocess.run(command, cwd=temp, capture_output=True, text=True)
        if run.returncode:
            (out / "figure1_compile_error.log").write_text(run.stdout + run.stderr)
            raise RuntimeError("Figure 1 TeX compilation failed; see figure1_compile_error.log")
        shutil.copy2(temp / "figure1_timing.pdf", out / "figure1_timing.pdf")
    return "pdf_generated_from_exact_manuscript_tabular"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--output", "--out", type=Path)
    ap.add_argument("--no-tex", action="store_true", help="Export Figure 1 TeX without compiling it")
    args = ap.parse_args()
    root = args.root.resolve()
    out = (args.output or root / "build" / "figures").resolve()
    manuscript = root / "manuscript"
    if out == manuscript or manuscript in out.parents:
        raise ValueError("Output must be outside the frozen manuscript directory")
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
    m.plot_policy_response(table, raap, out)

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
    metadata_path = engine / "evidence_inputs/e3_primary_comparisons_simultaneous.csv"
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
    timing_status = export_timing(manuscript / "main.tex", out, not args.no_tex)

    figure_map = {
        "main_figure_1": "figure1_timing",
        "main_figure_2": "fig_section6_2_policy_response_refined",
        "main_figure_3": "fig_section6_2_objective_channels",
        "main_figure_4": "fig_section6_3_external_robustness",
        "appendix_figure_D1": "figure3_configuration_regions",
        "appendix_figure_D2": "figure_D1_policy_differences",
        "appendix_figure_D3": "figure_D2_capacity_controls",
    }
    references = root / "reference_assets/figures"
    if not references.is_dir():
        references = manuscript / "figures"
    report = {
        "mode": "current retained data; no simulation or policy search",
        "figure_1": timing_status,
        "figure_number_to_filename": figure_map,
        "inputs": [{"path": str(p.relative_to(root)), "sha256": sha256(p)}
                   for p in inputs + input_scripts + [metadata_path, manuscript / "main.tex"]],
        "outputs": [{"name": p.name, "sha256": sha256(p)} for p in sorted(out.glob("*.pdf"))],
        "frozen_reference_assets": [{"name": stem + ".pdf", "sha256": sha256(references / (stem + ".pdf"))}
                                    for stem in figure_map.values() if (references / (stem + ".pdf")).exists()],
        "note": "PDF metadata/font rendering may differ across environments. Original frozen assets remain unchanged.",
    }
    (out / "figure_generation_manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"figures": len(figure_map), "output": str(out), "figure_1": timing_status}, ensure_ascii=False))


if __name__ == "__main__":
    main()
