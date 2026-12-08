from __future__ import annotations

from pathlib import Path
import hashlib, json, os, shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.stats import t
from scipy.interpolate import RegularGridInterpolator

ROOT = Path('/mnt/data/ECR_RAAP_V8_OMEGA_STEP7_2_D_CAMPAIGN_A_ASSET_BUILD')
DATA = ROOT/'data'; FIG=ROOT/'figures'; QA=ROOT/'qa'; SRC=ROOT/'source'
for p in (ROOT,DATA,FIG,QA,SRC): p.mkdir(parents=True,exist_ok=True)
RERUN=Path('/mnt/data/ECR_RAAP_V8_OMEGA_STEP7_2_D_CAMPAIGN_A_RERUN')
GATE2=Path('/mnt/data/campaignA_source/raap_v8_omega_step_4_5_3_f')
FULL=pd.read_csv(RERUN/'campaign_a_full_seed_policy.csv')
FULL['rho']=pd.to_numeric(FULL.rho).round(12)
D=FULL[np.isclose(FULL.omega,1.0)].copy()
RAAP=D[D.mechanism.eq('RAAP')].copy()
PV=pd.read_csv(RERUN/'policy_value_cube_omega1.csv')
PV['rho']=pd.to_numeric(PV.rho).round(12)
PV['diff_joint']=PV.RAAP-PV.posted_price
PV['diff_rep']=PV.RAAP-PV.rank_allowance
PV['diff_allow']=PV.RAAP-PV.reputation_uniform

ANCHORS=[-0.4,0.0,0.4]; CAPS=[8.0,12.0,14.0]; LAMS=[0.0,2.0,4.0,6.0,8.0,10.0]
rho_short={-0.4:'Conflict',0.0:'Independence',0.4:'Alignment'}
colors_rho={-0.4:'#1f4e79',0.0:'#666666',0.4:'#a65d23'}
styles_rho={-0.4:'-',0.0:'--',0.4:'-.'}
markers_rho={-0.4:'o',0.0:'s',0.4:'^'}
colors_c={8.0:'#4472C4',12.0:'#222222',14.0:'#C55A11'}
styles_c={8.0:'--',12.0:'-',14.0:'-.'}
markers_c={8.0:'^',12.0:'o',14.0:'s'}
TEXT_W=float(os.environ.get('RAAP_TEXT_WIDTH_IN','6.50'))
plt.rcParams.update({
    'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],'mathtext.fontset':'stix',
    'font.size':8.1,'axes.labelsize':8.1,'axes.titlesize':8.3,'legend.fontsize':6.5,
    'xtick.labelsize':7.0,'ytick.labelsize':7.0,'pdf.fonttype':42,'ps.fonttype':42,
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':0.70,
    'lines.linewidth':1.35,'figure.dpi':180,'savefig.dpi':360,
})

def mean_ci(x):
    x=np.asarray(pd.Series(x).dropna(),float); m=float(x.mean())
    if len(x)<=1: return m,m,m
    h=float(t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)))
    return m,m-h,m+h

def summary(df,groups,val):
    rows=[]
    for key,g in df.groupby(groups,dropna=False):
        if not isinstance(key,tuple): key=(key,)
        m,lo,hi=mean_ci(g[val])
        rows.append({**dict(zip(groups,key)),'mean':m,'lo':lo,'hi':hi,'n':len(g)})
    return pd.DataFrame(rows)

def grid(ax):
    ax.grid(True,color='#d5d5d5',lw=.40,alpha=.85); ax.set_axisbelow(True)

def panel(ax,label,dx=1,dy=5):
    ax.annotate(f'({label})',xy=(0,1),xycoords='axes fraction',xytext=(dx,dy),textcoords='offset points',ha='left',va='bottom',fontweight='bold',fontsize=8.0,annotation_clip=False)

def save(fig,name):
    fig.savefig(FIG/f'{name}.pdf',format='pdf',bbox_inches=None,pad_inches=0)
    fig.savefig(FIG/f'{name}.png',format='png',bbox_inches=None,pad_inches=0)
    plt.close(fig)

def sha(path):
    h=hashlib.sha256();
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

# summary data common
map_summary=(RAAP[RAAP.rho.isin(ANCHORS)&RAAP.capacity.isin(CAPS)&RAAP.lam.isin(LAMS)]
             .groupby(['rho','capacity','lam'],as_index=False)
             .agg(kappa=('kappa','mean'),reserve_quantile=('reserve_quantile','mean'),
                  J=('confirmation_J','mean'),R=('confirmation_R','mean'),
                  lambda_L=('confirmation_lambda_L','mean'),omega_O=('confirmation_omega_O','mean'),
                  L=('confirmation_L','mean'),O=('confirmation_O','mean'),n=('root_seed','nunique')))
map_summary.to_csv(DATA/'campaign_a_map_and_decomposition_summary_omega1.csv',index=False,float_format='%.17g')

# FIG A1 KAPPA MAPS -- retain old layout
full_k=map_summary.copy()
fig=plt.figure(figsize=(TEXT_W,2.75)); gs=GridSpec(1,3,figure=fig,wspace=.48,left=.095,right=.990,bottom=.280,top=.895)
axs=[fig.add_subplot(gs[0,i]) for i in range(3)]
levels_fill=np.linspace(0,1,121); contour_levels=[.25,.5,.75]
rho_fine=np.linspace(-.4,.4,121); lam_fine=np.linspace(0,10,181); RR,LL=np.meshgrid(rho_fine,lam_fine); pts=np.column_stack([LL.ravel(),RR.ravel()]); ims=[]
for ax,c,lab in zip(axs,CAPS,'abc'):
    h=full_k[np.isclose(full_k.capacity,c)]
    z_anchor=h.pivot(index='lam',columns='rho',values='kappa').loc[LAMS,ANCHORS].values
    interp=RegularGridInterpolator((np.array(LAMS),np.array(ANCHORS)),z_anchor,bounds_error=False,fill_value=None)
    z=interp(pts).reshape(len(lam_fine),len(rho_fine))
    im=ax.contourf(rho_fine,lam_fine,z,levels=levels_fill,cmap='magma',vmin=0,vmax=1); ims.append(im)
    for lev in contour_levels:
        cs=ax.contour(rho_fine,lam_fine,z,levels=[lev],colors='#f2f2f2',linewidths=.55,alpha=.95)
        if cs.allsegs[0]: ax.clabel(cs,inline=True,fmt={lev:f'{lev:.2f}'},fontsize=4.7,colors='#f2f2f2')
    xx,yy=np.meshgrid(ANCHORS,LAMS); ax.scatter(xx.ravel(),yy.ravel(),s=7,c='white',edgecolors='none',alpha=.42,zorder=5)
    ax.set_xlabel(r'Dependence parameter $\rho$'); ax.set_ylabel(r'Exposure price $\lambda$')
    ax.set_xticks([-.4,-.2,0,.2,.4]); ax.set_yticks(LAMS); ax.set_box_aspect(1); ax.set_ylim(-.05,10.35)
    panel(ax,lab,dx=-7,dy=7); ax.set_title(rf'$C={int(c)}$',fontweight='bold',pad=8)
    ax.tick_params(pad=1.2)
cax=fig.add_axes([.230,.105,.640,.025]); cb=fig.colorbar(ims[0],cax=cax,orientation='horizontal',ticks=[0,.2,.4,.6,.8,1]); cb.ax.tick_params(labelsize=6.6,pad=1.5); cb.set_label(r'Mean selected $\widehat\kappa$',fontsize=7,labelpad=2)
save(fig,'fig_app_kappa_maps_omega1')

# FIG A2 RESERVE MAPS -- retain old layout
fig=plt.figure(figsize=(TEXT_W,2.75)); gs=GridSpec(1,3,figure=fig,wspace=.48,left=.095,right=.990,bottom=.280,top=.895); axs=[fig.add_subplot(gs[0,i]) for i in range(3)]
rmin=float(map_summary.reserve_quantile.min()); rmax=float(map_summary.reserve_quantile.max()); vmin=np.floor(rmin*100)/100; vmax=np.ceil(rmax*100)/100; fill_levels=np.linspace(vmin,vmax,121); line_levels=[x for x in [.70,.80,.85] if vmin<x<vmax]; ims=[]
for ax,r,lab in zip(axs,ANCHORS,'abc'):
    h=map_summary[np.isclose(map_summary.rho,r)]
    z=h.pivot(index='lam',columns='capacity',values='reserve_quantile').loc[LAMS,CAPS].values
    im=ax.contourf(CAPS,LAMS,z,levels=fill_levels,cmap='cividis',vmin=vmin,vmax=vmax); ims.append(im)
    for lev in line_levels:
        cs=ax.contour(CAPS,LAMS,z,levels=[lev],colors='#f4f4f4',linewidths=.55,alpha=.95)
        if cs.allsegs[0]: ax.clabel(cs,inline=True,fmt={lev:f'{lev:.2f}'},fontsize=4.7,colors='#f4f4f4')
    xx,yy=np.meshgrid(CAPS,LAMS); ax.scatter(xx.ravel(),yy.ravel(),s=3,c='white',edgecolors='none',alpha=.45,zorder=5)
    ax.set_xlabel(r'Planned capacity $C$'); ax.set_ylabel(r'Exposure price $\lambda$'); ax.set_xticks(CAPS); ax.set_yticks(LAMS); ax.set_box_aspect(1); ax.set_ylim(-.05,10.35)
    panel(ax,lab,dx=-7,dy=7); ax.set_title(rho_short[r],fontweight='bold',pad=8); ax.tick_params(pad=1.2)
cax=fig.add_axes([.230,.105,.640,.025]); cb=fig.colorbar(ims[0],cax=cax,orientation='horizontal'); cb.ax.tick_params(labelsize=6.6,pad=1.5); cb.set_label(r'Mean selected reserve quantile',fontsize=7,labelpad=2)
save(fig,'fig_app_reserve_maps_omega1')

# decomposition summary with CIs at all anchor cells
metrics=[('confirmation_J',r'Adjusted objective $\widehat J_1$'),('confirmation_R',r'Payment revenue $\widehat R$'),('confirmation_lambda_L',r'Exposure adjustment $\lambda\widehat L$'),('confirmation_omega_O',r'Expected-excess charge $\omega\widehat O_C$')]
rows=[]
for rho in ANCHORS:
  for c in CAPS:
    for lam in LAMS:
      g=RAAP[np.isclose(RAAP.rho,rho)&np.isclose(RAAP.capacity,c)&np.isclose(RAAP.lam,lam)]
      for col,label in metrics:
        m,lo,hi=mean_ci(g[col]); rows.append({'rho':rho,'capacity':c,'lam':lam,'metric':col,'mean':m,'lo':lo,'hi':hi,'n':len(g)})
decomp=pd.DataFrame(rows); decomp.to_csv(DATA/'campaign_a_lambda_decomposition_summary_omega1.csv',index=False,float_format='%.17g')
# 4 rows x 3 cols: columns dependence, rows components
rho_order=[.4,0,-.4]; fig,axs=plt.subplots(4,3,figsize=(TEXT_W,6.95)); fig.subplots_adjust(left=.145,right=.995,bottom=.090,top=.925,wspace=.46,hspace=.48)
letters=[chr(ord('a')+i) for i in range(12)]
for row,(metric,label) in enumerate(metrics):
  for col,r in enumerate(rho_order):
    ax=axs[row,col]
    for c in CAPS:
      s=decomp[(decomp.metric==metric)&np.isclose(decomp.rho,r)&np.isclose(decomp.capacity,c)].sort_values('lam')
      ax.plot(s.lam,s['mean'],color=colors_c[c],ls=styles_c[c],marker=markers_c[c],ms=2.35,label=rf'$C={int(c)}$')
      ax.fill_between(s.lam,s.lo,s.hi,color=colors_c[c],alpha=.055,lw=0)
    ax.set_xticks(LAMS)
    if row==3: ax.set_xlabel(r'Exposure price $\lambda$')
    else: ax.tick_params(labelbottom=False)
    if col==0: ax.set_ylabel(label)
    grid(ax); ax.margins(y=.12); panel(ax,letters[row*3+col],dx=0,dy=4)
    if row==0: ax.set_title(rho_short[r],fontweight='bold',pad=7)
handles,labels=axs[0,0].get_legend_handles_labels(); fig.legend(handles,labels,loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.57,.995),fontsize=6.3,handlelength=1.5,columnspacing=.8)
save(fig,'fig_app_lambda_objective_decomposition_omega1')

# signed policy differences at C=12 across lambda
rows=[]
for rho in ANCHORS:
  for lam in LAMS:
    g=PV[np.isclose(PV.rho,rho)&np.isclose(PV.capacity,12)&np.isclose(PV.lam,lam)]
    for metric in ['diff_joint','diff_rep','diff_allow']:
      m,lo,hi=mean_ci(g[metric]); rows.append({'rho':rho,'lam':lam,'metric':metric,'mean':m,'lo':lo,'hi':hi,'n':len(g)})
diffs=pd.DataFrame(rows); diffs.to_csv(DATA/'campaign_a_lambda_policy_differences_summary_omega1.csv',index=False,float_format='%.17g')
fig,axs=plt.subplots(1,3,figsize=(TEXT_W,2.42)); fig.subplots_adjust(left=.105,right=.990,bottom=.215,top=.875,wspace=.48)
metric_labels=[('diff_joint','RAAP - posted price'),('diff_rep','RAAP - rank allowance'),('diff_allow','RAAP - reputation-uniform')]
for j,(metric,title) in enumerate(metric_labels):
    ax=axs[j]
    for r in ANCHORS:
        s=diffs[(diffs.metric==metric)&np.isclose(diffs.rho,r)].sort_values('lam')
        ax.plot(s.lam,s['mean'],color=colors_rho[r],ls=styles_rho[r],marker=markers_rho[r],ms=2.7,label=rho_short[r])
        ax.fill_between(s.lam,s.lo,s.hi,color=colors_rho[r],alpha=.075,lw=0)
    ax.axhline(0,color='#555555',lw=.7)
    ax.set_xlabel(r'Exposure price $\lambda$'); ax.set_xticks(LAMS); ax.set_ylabel('Objective-unit difference'); ax.set_title(title,fontsize=7.35,pad=7)
    grid(ax); ax.annotate(f'({chr(ord("a")+j)})',xy=(0,1),xycoords='axes fraction',xytext=(-8,8),textcoords='offset points',ha='right',va='bottom',fontweight='bold',fontsize=8.0,annotation_clip=False)
    ax.legend(frameon=False,loc='best',fontsize=5.6,handlelength=1.5,labelspacing=.15)
save(fig,'fig_app_lambda_policy_differences_omega1')

# Claim/pattern audit: compare qualitative paths at omega0 and omega1.
D0=pd.read_csv(RERUN/'expanded_master_cube_omega0_reproduction.csv'); D0['rho']=pd.to_numeric(D0.rho).round(12); R0=D0[D0.mechanism.eq('RAAP')]
PV0=pd.read_csv(RERUN/'policy_value_cube_omega0_reproduction.csv'); PV0['rho']=pd.to_numeric(PV0.rho).round(12); PV0['diff_joint']=PV0.RAAP-PV0.posted_price; PV0['diff_rep']=PV0.RAAP-PV0.rank_allowance; PV0['diff_allow']=PV0.RAAP-PV0.reputation_uniform
claim=[]
for omega,rr,pp in [(0,R0,PV0),(1,RAAP,PV)]:
    mm=(rr[rr.rho.isin(ANCHORS)&rr.capacity.isin(CAPS)&rr.lam.isin(LAMS)]
        .groupby(['capacity','rho','lam'],as_index=False).agg(kappa=('kappa','mean'),reserve=('reserve_quantile','mean')))
    k_paths=[]; r_paths=[]
    for _,g in mm.groupby(['capacity','rho']):
        g=g.sort_values('lam'); k_paths.append(bool(np.all(np.diff(g.kappa)>=-1e-12))); r_paths.append(bool(np.all(np.diff(g.reserve)>=-1e-12)))
    p12=pp[pp.capacity.eq(12)].copy()
    diff_dirs={}
    for met in ['diff_joint','diff_rep','diff_allow']:
        vals=[]
        for r,g in p12.groupby('rho'):
            arr=g.groupby('lam')[met].mean().sort_index().values
            vals.append({'rho':r,'nondecreasing':bool(np.all(np.diff(arr)>=-1e-12)),'nonincreasing':bool(np.all(np.diff(arr)<=1e-12))})
        diff_dirs[met]=vals
    claim.append({'omega':omega,'kappa_nondecreasing_paths':sum(k_paths),'kappa_paths':len(k_paths),'reserve_nondecreasing_paths':sum(r_paths),'reserve_paths':len(r_paths),'difference_path_directions':json.dumps(diff_dirs,sort_keys=True)})
pd.DataFrame(claim).to_csv(DATA/'CAMPAIGN_A_QUALITATIVE_PATTERN_AUDIT.csv',index=False)

# Asset manifest
assets=[]
for f in sorted(FIG.glob('*')):
    assets.append({'asset':f.stem,'file':str(f.relative_to(ROOT)),'sha256':sha(f),'bytes':f.stat().st_size,'omega_domain':'omega=1','role':'economic appendix asset'})
pd.DataFrame(assets).to_csv(ROOT/'CAMPAIGN_A_ASSET_MANIFEST.csv',index=False)
print('assets built',len(assets))
