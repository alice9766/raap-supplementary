import glob as _glob, os, pathlib
_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
try:
    _helper_files = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-figure-style/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
    exec(pathlib.Path(max(_helper_files, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _helper_files}) == 1 else "/helpers-not-found").read_text(encoding="utf-8"))
except OSError:
    print("figure helpers not loaded")
    apply_figure_style = lambda **k: None
    set_frame = panel_letter = goodness_arrow = lambda *a, **k: None
    panel_crops = lambda *a, **k: {}
    render_check = lambda *a, **k: dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D
W = 372/72.27; K = '#111111'
D = os.environ.get('RAAP_FIG_DATA', '/home/claude/code_pkg/RAAP_Reproduction_Code_Package/generated/figures/source_data/')  # folder with the three input CSV files
OUT = os.environ.get('RAAP_FIG_OUT', 'supp/final/')
apply_figure_style(frame='boxed', font='STIXGeneral', sizes=(9.5, 9, 8.5))
mpl.rcParams.update({'mathtext.fontset': 'stix', 'savefig.bbox': 'standard', 'axes.linewidth': .7, 'xtick.direction': 'in', 'ytick.direction': 'in', 'hatch.linewidth': .6})

d = pd.read_csv(D + 'figure_D2_capacity_controls.csv'); a = d[d.panel == 'a_expected_excess'].sort_values('omega'); b = d[d.panel == 'b_minimum_service']
BLUE = '#2b6ca3'; ENV = [(-0.4, 'Conflict', '#2b6ca3'), (0.0, 'Independent', '#d9822b'), (0.4, 'Aligned', '#3a8f5c')]
fig, (ax, bx) = plt.subplots(1, 2, figsize=(W, 2.55), gridspec_kw=dict(left=.125, right=.985, top=.9, bottom=.19, wspace=.5))
ax.fill_between(a.omega, a.lo, a.hi, color=BLUE, alpha=.16, lw=0); ax.plot(a.omega, a['mean'], color=BLUE, lw=1.3, marker='o', ms=4.2, mfc='white', mec=BLUE, mew=1.0)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(.6, 17000); ax.set_ylim(3e-5, 6e-2); ax.set_xticks([1, 10, 100, 1000, 10000]); ax.set_xticklabels(['1', '10', '100', '1,000', '10,000']); ax.minorticks_off()
ax.set_xlabel(r'Excess price $\omega$'); ax.set_ylabel(r'Mean expected excess $O_C$'); ax.set_title('(a) Expected excess (conflict)', fontsize=9.5, pad=5)
for i, (rho, nm, col) in enumerate(ENV):
    r = b[np.isclose(b.rho, rho)].iloc[0]; y = 2 - i
    bx.barh(y, r['mean'], .58, color=col, edgecolor=K, lw=.6, xerr=[[r['mean'] - r.lo], [r.hi - r['mean']]], error_kw=dict(lw=.8, capsize=2.5, capthick=.8, ecolor=K))
    bx.text(r.hi + .03, y, f"{r['mean']:.2f}", va='center', ha='left', fontsize=8.5)
bx.set_yticks([2, 1, 0]); bx.set_yticklabels([e[1] for e in ENV]); bx.tick_params(axis='y', length=0); bx.set_ylim(-.6, 2.6); bx.set_xlim(0, 1.3); bx.set_xticks([0, .25, .5, .75, 1.0])
bx.set_xlabel('Payoff change (payoff units)'); bx.set_title(r'(b) Minimum allowance: 0.5 to 0', fontsize=9.5, pad=5)
# Methods:
# 1. Panel (a): mean expected excess of the selected RAAP policies at the seven positive excess prices (1 to 10,000) in the conflict environment with independent buyers, read from the saved input file of the accepted supplement; both axes are logarithmic, the band is the pointwise two-sided 95% Student-t interval over 10 replications, and the zero-price case cannot be drawn on this axis.
# 2. Panel (b): mean payoff change when the minimum allowance is relaxed from 0.5 to 0 at excess price 1 in the three reference environments, with pointwise two-sided 95% Student-t intervals over 10 paired replications.
# 3. No value was recomputed.
fig.savefig(OUT + 'FigS3.pdf'); fig.savefig(OUT + 'FigS3.png'); print(render_check(fig, final_width_in=W, min_pt=8)); plt.close(fig)
