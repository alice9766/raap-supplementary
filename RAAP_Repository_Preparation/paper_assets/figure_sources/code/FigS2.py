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

dd = pd.read_csv(D + 'figure_D1_policy_differences.csv')
ENV = [(-0.4, 'Conflict', '#2b6ca3', 'o', '-'), (0.0, 'Independent', '#d9822b', 's', (0, (5, 2))), (0.4, 'Aligned', '#3a8f5c', '^', (0, (5, 1.5, 1, 1.5)))]
fig, axs = plt.subplots(1, 3, figsize=(W, 2.35), gridspec_kw=dict(left=.118, right=.99, top=.8, bottom=.19, wspace=.27))
for ax, (m, tt) in zip(axs, [('diff_joint', '(a) Posted'), ('diff_rep', '(b) Rank-allowance'), ('diff_allow', '(c) Reputation-uniform')]):
    ax.axhline(0, color=K, lw=.6)
    for rho, nm, col, mk, ls in ENV:
        g = dd[(dd.metric == m) & np.isclose(dd.rho, rho)].sort_values('lam')
        ax.fill_between(g.lam, g.lo, g.hi, color=col, alpha=.16, lw=0)
        ax.plot(g.lam, g['mean'], color=col, lw=1.3, ls=ls, marker=mk, ms=4.2, mfc='white', mec=col, mew=1.0)
    ax.set_xticks([0, 2, 4, 6, 8, 10]); ax.set_xlim(-.6, 10.6); ax.set_xlabel(r'Exposure price $\lambda$'); ax.set_title(tt, fontsize=9.5, pad=5)
axs[0].set_ylim(-1, 18.5); axs[0].set_yticks([0, 5, 10, 15]); axs[1].set_ylim(-.5, 7.5); axs[1].set_yticks([0, 2, 4, 6]); axs[2].set_ylim(-1, 17); axs[2].set_yticks([0, 5, 10, 15])
axs[0].set_ylabel('RAAP minus baseline\n(payoff units)')
fig.legend(handles=[Line2D([], [], color=c, lw=1.3, ls=ls, marker=mk, ms=4.2, mfc='white', mec=c, label=nm) for _, nm, c, mk, ls in ENV], loc='upper center', ncol=3, fontsize=8.5, handlelength=2.6, columnspacing=1.8, bbox_to_anchor=(.55, 1.0))
# Methods:
# 1. Points are mean paired payoff differences between the selected RAAP policy and the selected baseline policy (posted, rank-allowance, reputation-uniform) at exposure prices 0, 2, 4, 6, 8 and 10, read from the saved input file of the accepted supplement.
# 2. Bands are pointwise two-sided 95% Student-t intervals over 10 paired replications; lines connect the evaluated parameter values.
# 3. No value was recomputed.
fig.savefig(OUT + 'FigS2.pdf'); fig.savefig(OUT + 'FigS2.png'); print(render_check(fig, final_width_in=W, min_pt=8)); plt.close(fig)
