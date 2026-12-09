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

reg = pd.read_csv(D + 'figure3_configuration_regions.csv')
reg['cls'] = np.select([(reg.score_conditional_state == 'positive') & (reg.allowance_conditional_state == 'positive'), reg.score_conditional_state == 'positive', reg.allowance_conditional_state == 'positive'], ['both', 'rep', 'allow'], 'none')
LAB = {'none': 'No positive gain detected', 'rep': 'Reputation weighting only', 'allow': 'Allowance differentiation only', 'both': 'Both capabilities'}
st = {'none': dict(fc='white'), 'rep': dict(fc='#a8d5d5', hatch='\\\\\\'), 'allow': dict(fc='#c9bbe0', hatch='///'), 'both': dict(fc='#c4c7cc')}
rhos = np.round(np.arange(-.4, .41, .1), 1)
fig, axs = plt.subplots(1, 2, figsize=(W, 3.25), sharey=True, gridspec_kw=dict(left=.115, right=.985, top=.92, bottom=.3, wspace=.1))
for ax, (pn, xs, xl, tt) in zip(axs, [('a_exposure_weight_C12', [2, 6, 10], r'Exposure price $\lambda$', r'(a) Exposure price at $C = 12$'), ('b_capacity_lambda6', [8, 12, 14], r'Commitment budget $C$', r'(b) Commitment budget at $\lambda = 6$')]):
    d = reg[reg.panel == pn]
    for _, r in d.iterrows():
        i = xs.index(int(r.x_value)); j = int(np.argmin(np.abs(rhos - r.rho)))
        ax.add_patch(Rectangle((i - .5, j - .5), 1, 1, ec=K, lw=.5, **st[r['cls']]))
    ax.set_xlim(-.5, 2.5); ax.set_ylim(-.5, 8.5); ax.set_xticks(range(3)); ax.set_xticklabels(xs); ax.set_yticks(range(9)); ax.set_yticklabels([f'{v:.1f}'.replace('-', '−') if abs(v) > 1e-9 else '0' for v in rhos])
    ax.tick_params(length=0); ax.set_xlabel(xl); ax.set_title(tt, fontsize=9.5, pad=5)
axs[0].set_ylabel(r'Latent correlation $\rho$')
fig.legend(handles=[Patch(ec=K, lw=.5, label=LAB[c], **st[c]) for c in ['both', 'rep', 'allow', 'none']], loc='lower center', ncol=2, fontsize=8.5, handlelength=1.6, handleheight=1.0, columnspacing=2.2, bbox_to_anchor=(.55, 0.0))
# Methods:
# 1. Each cell is one parameter setting (nine latent correlations by three exposure prices at C = 12, or by three budgets at lambda = 6), read from the saved classification file of the accepted supplement.
# 2. A capability is counted as a positive gain when the lower end of the pointwise two-sided 95% Student-t interval of its paired payoff difference (10 replications) is above zero; the four categories combine the two capabilities.
# 3. No value was recomputed.
fig.savefig(OUT + 'FigS1.pdf'); fig.savefig(OUT + 'FigS1.png'); print(render_check(fig, final_width_in=W, min_pt=8)); plt.close(fig)
