from pathlib import Path
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

BASE=Path('/mnt/data/ECR_RAAP_V8_OMEGA_STEP7_2_D_CAMPAIGN_C_ASSET_BUILD')
C=pd.read_csv(BASE/'data/CAMPAIGN_C_TOLERANCE_SENSITIVITY_OMEGA1_SUMMARY.csv')
B=pd.read_csv(BASE/'companion_b2/CAMPAIGN_B2_CURVATURE_SENSITIVITY_OMEGA1_SUMMARY.csv')
FIG=BASE/'figures'

plt.rcParams.update({
    'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],
    'mathtext.fontset':'stix','font.size':8.3,'axes.labelsize':8.3,
    'legend.fontsize':7.0,'xtick.labelsize':7.4,'ytick.labelsize':7.4,
    'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,
    'axes.spines.right':False,'axes.linewidth':.72,'lines.linewidth':1.45,
    'figure.dpi':180,'savefig.dpi':360,
})
colors={-0.4:'#1f4e79',0.4:'#a65d23'}
styles={-0.4:'-',0.4:'-.'}
marks={-0.4:'o',0.4:'^'}
labs={-0.4:'Conflict',0.4:'Alignment'}
text_width=float(os.environ.get('RAAP_TEXT_WIDTH_IN','6.50'))
fig,axs=plt.subplots(1,2,figsize=(text_width,2.60))

# Panel a: tolerance
ax=axs[0]
for rho in [-.4,.4]:
    s=C[np.isclose(C.rho,rho)].sort_values('eps')
    x=s.eps.to_numpy(float); y=s.mean_relative_difference_pct.to_numpy(float)
    lo=s.ci95_lo_pct.to_numpy(float); hi=s.ci95_hi_pct.to_numpy(float)
    ax.plot(x,y,color=colors[rho],ls=styles[rho],marker=marks[rho],label=labs[rho],ms=4.0)
    ax.fill_between(x,lo,hi,color=colors[rho],alpha=.10,lw=0)
ax.set_xlabel(r'Reported exceedance tolerance $\varepsilon$')
ax.set_ylabel(r'RAAP--posted difference (\%)')
ax.set_xticks([.01,.025,.05,.10]); ax.set_xticklabels(['0.01','0.025','0.05','0.10'])
ax.set_xlim(.005,.105)
ax.grid(True,color='#d5d5d5',lw=.42,alpha=.85); ax.set_axisbelow(True)
ax.legend(frameon=False,loc='upper right')
ax.text(-.12,1.04,'(a)',transform=ax.transAxes,fontsize=10,fontweight='bold')

# Panel b: curvature
ax=axs[1]
for rho in [-.4,.4]:
    s=B[np.isclose(B.rho,rho)].sort_values('gamma_override')
    x=s.gamma_override.to_numpy(float); y=s.mean_relative_difference_pct.to_numpy(float)
    lo=s.ci95_lo_pct.to_numpy(float); hi=s.ci95_hi_pct.to_numpy(float)
    ax.plot(x,y,color=colors[rho],ls=styles[rho],marker=marks[rho],label=labs[rho],ms=4.0)
    ax.fill_between(x,lo,hi,color=colors[rho],alpha=.10,lw=0)
ax.set_xlabel(r'Exposure curvature $\gamma$')
ax.set_ylabel(r'RAAP--posted difference (\%)')
ax.set_xticks([1,1.5,2,2.5,3])
ax.grid(True,color='#d5d5d5',lw=.42,alpha=.85); ax.set_axisbelow(True)
ax.legend(frameon=False,loc='upper left')
ax.text(-.12,1.04,'(b)',transform=ax.transAxes,fontsize=10,fontweight='bold')

fig.subplots_adjust(left=.095,right=.985,bottom=.22,top=.93,wspace=.40)
fig.savefig(FIG/'fig_app_sensitivity_summary_omega1.pdf',bbox_inches='tight')
fig.savefig(FIG/'fig_app_sensitivity_summary_omega1.png',bbox_inches='tight')
plt.close(fig)
