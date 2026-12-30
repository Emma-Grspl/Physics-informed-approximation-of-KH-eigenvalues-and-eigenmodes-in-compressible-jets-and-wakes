from __future__ import annotations
import csv, json, math, os
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from matplotlib.patches import Patch
from jet_sillage_style import COLORS, add_panel_label, apply_publication_style, export_figure

ROOT=Path(os.environ.get('ARTICLE_JET_SILLAGE_ROOT', Path(__file__).resolve().parents[2])).resolve(); OUT=Path(os.environ.get('ARTICLE_JET_SILLAGE_OUTPUT', ROOT/'assets_article/generated')).resolve(); apply_publication_style()
F06=ROOT/'results/shooting/PARTIII_P2_SHOOTING_RUN_V1_20261219/FINAL'; F07=ROOT/'results/ablations/PARTIII_P9_MATCHED_ABLATION_RUN_V1_20261223/FINAL'; F08=ROOT/'results/benchmarks/PARTIII_P3_CPU_BENCHMARK_RUN_V1_20261220/FINAL'; P2=ROOT/'results/classical_references/PARTIII_P2_CLASSICAL_FULL_RUN_V1_20261216/FINAL'; R=ROOT/'results/robustness/PARTIII_P4_P5_P6_POSTPROCESS_RUN_V1_20261222/FINAL'; I=ROOT/'results/interface/PARTIII_P10_INTERFACE_RUN_V1_20261222/FINAL'; DOC=ROOT/'documentation/final_postprocessing'
METHOD_COL={'PINN_SEEDED':COLORS['pinn_branch_a'],'NEAREST':COLORS['nearest_anchor_shooting'],'IDW':COLORS['idw_shooting'],'RANDOM':COLORS['random_shooting'],'RANDOM_LOGUNIFORM_V1':COLORS['random_shooting']}
METHOD_LAB={'PINN_SEEDED':'PINN','NEAREST':'nearest','IDW':'IDW','RANDOM':'random U','RANDOM_LOGUNIFORM_V1':'random log-U'}
MODEL_BRANCH={'A27':'A','B46':'B','B50':'B','A_COMMON':'A','B_COMMON':'B'}
MODEL_COL={'A27':COLORS['pinn_branch_a'],'B46':COLORS['pinn_branch_b'],'B50':COLORS['pinn_branch_b']}
def method_color(model, method):
 if method=='PINN_SEEDED': return COLORS['pinn_branch_b'] if MODEL_BRANCH.get(model)=='B' else COLORS['pinn_branch_a']
 return METHOD_COL[method]
SEEDS={12345:'-',23456:'--',34567:':',54321:'-.'}

def read(path):
 with Path(path).open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def n(v):
 try:return float(v)
 except:return np.nan
def cast(rs,bools=()):
 for r in rs:
  for k in list(r):
   if k in bools:r[k]=str(r[k]).lower()=='true'
   elif k not in {'model','method','branch','seed','sample_id','pipeline','cert_status','arm','outcome','region','support','contract','cohort','failure_class','scope','zone','category','comparison','source','kind','status','task','physical_id','p2_physical_id','current_certificate','strict_P3_check','strict_failures'}:
    x=n(r[k]); r[k]=x if np.isfinite(x) else r[k]
  if 'seed' in r:
   try:r['seed']=int(float(r['seed']))
   except:pass
 return rs
def finish(ax):
 ax.grid(True,alpha=.18,lw=.6); ax.set_facecolor('white'); ax.tick_params(axis='both',labelsize=9)
 ax.xaxis.label.set_size(11); ax.yaxis.label.set_size(11)
def label(ax,i):add_panel_label(ax,f'({chr(96+i)})')
def save_all(fid,composite,panel_count,panel_builder):
 d=OUT/fid; pd=d/'panels'; pd.mkdir(parents=True,exist_ok=True)
 for titled in (True,False):
  suf='titled' if titled else 'notitle'; export_figure(composite(titled),d/f'{fid}_{suf}')
  for i in range(1,panel_count+1):export_figure(panel_builder(i,titled),pd/f'{fid}_P{i:02d}_{suf}')

def asymerr(vals):
 vals=np.asarray(vals,float); med=np.nanmedian(vals); return med-np.nanpercentile(vals,25),np.nanpercentile(vals,75)-med

def short_group(model,method):
 branch=MODEL_BRANCH.get(model,model.replace('_COMMON',''))
 short={'PINN_SEEDED':'PINN','NEAREST':'near','IDW':'IDW','RANDOM':'rand U','RANDOM_LOGUNIFORM_V1':'rand log-U'}[method]
 return f'{branch}\n{short}'
def f06_data():
 p=cast(read(F06/'POINTWISE.csv'),{'raw_root_accepted','raw_modal_available','numerically_certified','spectral_pipeline_pass','spectral','joint','strict_joint'})
 s=cast(read(F06/'SUMMARY.csv'))
 for r in s:r['seed']=int(float(r['seed']));r['n']=int(float(r['n']))
 q=cast(read(F06/'PIPELINES.csv'),{'raw_root_accepted','raw_modal_available','numerically_certified','spectral_pipeline_pass','spectral','joint','strict_joint','permissive_joint','common241_joint','storedq_joint'})
 return p,s,q

def f06_groups(s,branch):
 order=[('A27','PINN_SEEDED'),('A27','NEAREST'),('A27','IDW'),('A_COMMON','RANDOM'),('A_COMMON','RANDOM_LOGUNIFORM_V1')] if branch=='A' else [('B46','PINN_SEEDED'),('B50','PINN_SEEDED'),('B46','NEAREST'),('B50','NEAREST'),('B46','IDW'),('B50','IDW'),('B_COMMON','RANDOM'),('B_COMMON','RANDOM_LOGUNIFORM_V1')]
 return [(m,me,[r for r in s if r['model']==m and r['method']==me]) for m,me in order]

def initial_err(p,m,me):
 v=[]
 for r in p:
  if r['model']==m and r['method']==me:
   a,b,c,d=[n(r[k]) for k in ('seed_cr','seed_ci','cr_ref','ci_ref')]
   if np.all(np.isfinite([a,b,c,d])):v.append(math.hypot(a-c,b-d))
 return np.asarray(v)

def final_err(p,m,me):
 v=[]
 for r in p:
  if r['model']==m and r['method']==me:
   a,b=[n(r[k]) for k in ('cr_abs','ci_abs')]
   if np.all(np.isfinite([a,b])):v.append(math.hypot(a,b))
 return np.asarray(v)

def box(ax,groups,getter,ylabel,note,ylim=None):
 vals=[];labs=[];cols=[];hats=[]
 for m,me,_ in groups:
  v=getter(m,me); v=v[np.isfinite(v)]
  if len(v):
   vals.append(np.maximum(v,1e-14)); labs.append(short_group(m,me)); cols.append(method_color(m,me)); hats.append('//' if me=='RANDOM_LOGUNIFORM_V1' else '')
 bp=ax.boxplot(vals,positions=np.arange(1,len(vals)+1),widths=.6,patch_artist=True,showfliers=False,whis=1.5,medianprops={'color':'black','lw':1.3})
 for b,c,h in zip(bp['boxes'],cols,hats):b.set_facecolor(c);b.set_edgecolor('black');b.set_alpha(.8);b.set_hatch(h)
 ax.set_yscale('log');
 if ylim is not None: ax.set_ylim(*ylim)
 ax.set_ylabel(ylabel);ax.set_xticks(np.arange(1,len(labs)+1),labs,rotation=35,ha='right',fontsize=7.5);ax.text(.98,.03,note,transform=ax.transAxes,ha='right',va='bottom',fontsize=7.5);finish(ax)

def f06_error_limits(p, getter):
 vals=[]
 for branch in ('A','B'):
  for m,me,_ in f06_groups(cast(read(F06/'SUMMARY.csv')),branch):
   v=getter(p,m,me); vals.extend(v[np.isfinite(v)])
 vals=np.asarray(vals,float)
 return 10**np.floor(np.log10(np.nanmin(vals))), 10**np.ceil(np.log10(np.nanmax(vals)*1.05))

def f06_plot(ax,branch,col):
 p,s,q=f06_data(); groups=f06_groups(s,branch)
 if col==0:box(ax,groups,lambda m,me:initial_err(p,m,me),r'initial spectral error $||\Delta(c_r,c_i)||_2$','IQR box; whiskers = 1.5×IQR',f06_error_limits(p,initial_err))
 elif col==1:
  x=np.arange(len(groups))
  for i,(m,me,sub) in enumerate(groups):
   if not sub:continue
   ax.bar(i,np.median([r['spectral_rate'] for r in sub]),.62,color=method_color(m,me),edgecolor='black',hatch='//' if me=='RANDOM_LOGUNIFORM_V1' else '')
   ax.plot(i,np.median([r['joint_rate'] for r in sub]),'o',mfc='white',mec='black',ms=6)
  ax.set_ylim(0,1.08);ax.set_ylabel('success rate');ax.set_xticks(x,[short_group(m,me) for m,me,_ in groups],rotation=35,ha='right',fontsize=7.0)
  ax.legend(handles=[Patch(color='.7',label='spectral'),mlines.Line2D([],[],marker='o',mfc='white',mec='black',ls='',label='joint')],frameon=False,fontsize=8)
  ax.text(.98,.03,'median across retained seeds; denominators in caption/table',transform=ax.transAxes,ha='right',va='bottom',fontsize=7.5);finish(ax)
 else:box(ax,groups,lambda m,me:final_err(p,m,me),r'final spectral error $||\Delta(c_r,c_i)||_2$','finite corrected outputs; counts in caption/table',f06_error_limits(p,final_err))

def f06_panel(i,t):
 fig,ax=plt.subplots(figsize=(6.1,4.4)); branch='A' if i<=3 else 'B'; col=(i-1)%3;f06_plot(ax,branch,col);label(ax,i)
 if t:ax.set_title(['initial spectral error','shooting success','final spectral error'][col] + f' — branch {branch}',fontsize=13)
 fig.tight_layout();return fig

def f06_comp(t):
 fig,axs=plt.subplots(2,3,figsize=(16,9.3),constrained_layout=False)
 for i,branch in enumerate(('A','B')):
  for j in range(3):f06_plot(axs[i,j],branch,j);label(axs[i,j],i*3+j+1)
 if t:fig.suptitle('Neural-assisted shooting and classical baselines',fontsize=20,y=.985)
 fig.subplots_adjust(top=.93 if t else .97,bottom=.21,left=.07,right=.985,hspace=.46,wspace=.31);return fig

def f07_data():
 s=cast(read(F07/'SUMMARY.csv'))
 for r in s:r['seed']=int(float(r['seed']));r['n']=int(float(r['n']))
 out=[]
 for m in ('A27','B46','B50'):
  for seed in sorted({r['seed'] for r in s if r['model']==m}):
   p=next(r for r in s if r['model']==m and r['seed']==seed and r['arm']=='PINN');d=next(r for r in s if r['model']==m and r['seed']==seed and r['arm']=='DATA_ONLY')
   out.append({'model':m,'seed':seed,'spectral':p['spectral_rate']-d['spectral_rate'],'joint':p['joint_rate']-d['joint_rate'],'p':p['native_p_rel_median']-d['native_p_rel_median'],'q':p['native_q_rel_median']-d['native_q_rel_median'],'pinn_spectral':p['spectral_rate'],'data_spectral':d['spectral_rate'],'pinn_p':p['native_p_rel_median'],'data_p':d['native_p_rel_median'],'pinn_q':p['native_q_rel_median'],'data_q':d['native_q_rel_median']})
 return out,s

def paired_plot(ax,pairs,kind):
 x=np.arange(len(pairs))
 if kind in ('spectral','joint'):
  for i,p in enumerate(pairs):ax.plot([i-.14,i+.14],[p[f'data_{kind}'],p[f'pinn_{kind}']],color=MODEL_COL[p['model']],lw=1.2);ax.scatter(i-.14,p[f'data_{kind}'],color='.45',s=28);ax.scatter(i+.14,p[f'pinn_{kind}'],color=MODEL_COL[p['model']],s=28)
  ax.set_ylim(0,1.05);ax.set_ylabel('success rate')
 elif kind in ('p','q'):
  for i,p in enumerate(pairs):ax.plot([i-.14,i+.14],[p[f'data_{kind}'],p[f'pinn_{kind}']],color=MODEL_COL[p['model']],lw=1.2);ax.scatter(i-.14,p[f'data_{kind}'],color='.45',s=28);ax.scatter(i+.14,p[f'pinn_{kind}'],color=MODEL_COL[p['model']],s=28)
  ax.set_yscale('log');ax.set_ylabel(('pressure error' if kind=='p' else 'derivative error'))
 ax.set_xticks(x,[f'{p["model"]}\n{p["seed"]}' for p in pairs],rotation=45,ha='right',fontsize=6.5);finish(ax)

def _f07_diff(ax,pairs,key,ylabel):
 vals=np.array([p[key] for p in pairs]);x=np.arange(len(pairs));ax.axhline(0,color='black',lw=1);ax.scatter(x,vals,c=[MODEL_COL[p['model']] for p in pairs],s=36);pad=max(np.nanmax(np.abs(vals))*0.12,.001);ax.set_ylim(np.nanmin(vals)-pad,np.nanmax(vals)+pad);ax.set_ylabel(ylabel);ax.set_xticks(x,[f'{p["model"]}\n{p["seed"]}' for p in pairs],rotation=45,ha='right',fontsize=6.5);finish(ax)

def f07_panel(i,t):
 pairs,_=f07_data();fig,ax=plt.subplots(figsize=(6.1,4.4))
 if i==1:paired_plot(ax,pairs,'spectral');title='Matched spectral success (spectral = joint in P9)'
 elif i==2:paired_plot(ax,pairs,'p');title='Matched pressure errors'
 elif i==3:paired_plot(ax,pairs,'q');title='Matched derivative errors'
 elif i==4:_f07_diff(ax,pairs,'spectral','Δ success rate');title='Paired success-rate differences'
 elif i==5:_f07_diff(ax,pairs,'p','Δ pressure error');title='Paired pressure-error differences'
 else:_f07_diff(ax,pairs,'q','Δ derivative error');title='Paired derivative-error differences'
 label(ax,i)
 if t:ax.set_title(title,fontsize=12)
 fig.tight_layout();return fig

def _f07_legend(fig):
 fig.legend(handles=[Patch(facecolor='.55',edgecolor='black',label='DATA_ONLY'),Patch(facecolor=COLORS['pinn_branch_a'],edgecolor='black',label='PINN A'),Patch(facecolor=COLORS['pinn_branch_b'],edgecolor='black',label='PINN B')],loc='upper center',ncol=3,frameon=False,fontsize=9,bbox_to_anchor=(.5,.965))

def f07_comp(t):
 pairs,_=f07_data();fig,axs=plt.subplots(2,3,figsize=(16,9.3),constrained_layout=False)
 for i,ax in enumerate(axs.flat,1):
  if i==1:paired_plot(ax,pairs,'spectral')
  elif i==2:paired_plot(ax,pairs,'p')
  elif i==3:paired_plot(ax,pairs,'q')
  elif i==4:_f07_diff(ax,pairs,'spectral','Δ success rate')
  elif i==5:_f07_diff(ax,pairs,'p','Δ pressure error')
  else:_f07_diff(ax,pairs,'q','Δ derivative error')
  label(ax,i)
 _f07_legend(fig)
 if t:fig.suptitle('Contribution of physics-informed training',fontsize=20,y=.985)
 fig.subplots_adjust(top=.88 if t else .93,bottom=.18,left=.07,right=.985,hspace=.42,wspace=.27);return fig

def f08_data():
 direct=cast(read(F08/'DIRECT_SUMMARY.csv')); init=cast(read(F08/'INITIALIZATION_SUMMARY.csv')); shoot=cast(read(F08/'SHOOTING_LOGICAL_MEDIANS.csv'))
 shoot_main=[r for r in shoot if not (r.get('branch')=='B' and r.get('sample_id')=='11805')]
 return [direct,init,shoot_main,shoot]

def write_f08_timing_summary():
 d=OUT/'F08'; old=d/'F08_TIMING_SUMMARY.csv'; existing=read(old) if old.exists() else []; rows=[r for r in existing if r.get('scope')!='shooting']; shoot=f08_data()[2]
 for comp in ('end_to_end_s','initialization_s','raw_kernel_s','root_search_s','raw_modal_s','certification_s'):
  vals=[n(r.get(comp)) for r in shoot]; vals=[v for v in vals if np.isfinite(v)]
  if not vals:continue
  rows.append({'scope':'shooting','group':'all retained P3 logical rows after B/11805 exclusion','contract_or_component':comp,'n_rows':len(vals),'median_s':float(np.median(vals)),'q25_s':float(np.percentile(vals,25)),'q75_s':float(np.percentile(vals,75)),'p95_s':float(np.percentile(vals,95)),'policy':'P3 main aggregate; B sample_id=11805 excluded; complete control in S07'})
 headers=['scope','group','contract_or_component','n_rows','median_s','q25_s','q75_s','p95_s','policy']
 with old.open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=headers);w.writeheader();w.writerows(rows)

MODEL_MARK={'A27':'o','B46':'s','B50':'^','A_COMMON':'D','B_COMMON':'v'}
def point_summary(ax,groups,colors,labels,ylabel,log=True):
 x=np.arange(len(groups))
 for i,(name,vals,model) in enumerate(groups):
  vals=np.asarray(vals,float);vals=vals[np.isfinite(vals)&(vals>0)]
  if not len(vals):continue
  med=np.median(vals);lo,hi=asymerr(vals);ax.errorbar(i,med,yerr=[[lo],[hi]],fmt=MODEL_MARK.get(model,'o'),color=colors[i],mec='black',ms=7,capsize=3)
 ax.set_xticks(x,labels,rotation=30,ha='right',fontsize=7.5);ax.set_ylabel(ylabel)
 if log:ax.set_yscale('log')
 ax.text(.99,.025,'median [Q1,Q3]; finite rows only',transform=ax.transAxes,ha='right',va='bottom',fontsize=7.5);finish(ax)

def f08_plot_direct(ax,direct):
 contracts=['SPECTRAL_ONLY','NATIVE751_FD4','NATIVE751_AD','COMMON241_AD']; labs=['spectral','native FD4','native AD','common-grid AD'];groups=[];cols=[];x=[]
 for ci,c in enumerate(contracts):
  for model in ('A27','B46','B50'):
   v=[r['median_s'] for r in direct if r['contract']==c and r['model']==model];groups.append((f'{c}-{model}',v,model));cols.append(MODEL_COL[model]);x.append(f'{labs[ci]}\n{model}')
 point_summary(ax,groups,cols,x,'CPU wall-clock latency (s), median [Q1,Q3]')

def f08_plot_init(ax,init):
 groups=[];cols=[];labs=[]
 for me in ('PINN_SEEDED','NEAREST','IDW','RANDOM','RANDOM_LOGUNIFORM_V1'):
  for model in ('A27','B46','B50','A_COMMON','B_COMMON'):
   v=[r['median_s'] for r in init if r['model']==model and r['method']==me]
   if v:groups.append((f'{model}-{me}',v,model));cols.append(method_color(model,me));labs.append(f'{model}\n{METHOD_LAB[me]}')
 point_summary(ax,groups,cols,labs,'CPU wall-clock latency (s), median [Q1,Q3]')

def f08_plot_components(ax,shoot):
 groups=[];cols=[];labs=[]
 for me in ('PINN_SEEDED','NEAREST','IDW','RANDOM','RANDOM_LOGUNIFORM_V1'):
  for model in ('A27','B46','B50','A_COMMON','B_COMMON'):
   v=[n(r['end_to_end_s']) for r in shoot if r['model']==model and r['method']==me and np.isfinite(n(r['end_to_end_s']))]
   if v:groups.append((f'{model}-{me}',v,model));cols.append(method_color(model,me));labs.append(f'{model}\n{METHOD_LAB[me]}')
 point_summary(ax,groups,cols,labs,'CPU wall-clock latency (s), median [Q1,Q3]')

def f08_plot_cert(ax,shoot):
 groups=[];cols=[];labs=[];zero_counts=[]
 for me in ('PINN_SEEDED','NEAREST','IDW','RANDOM','RANDOM_LOGUNIFORM_V1'):
  for model in ('A27','B46','B50','A_COMMON','B_COMMON'):
   allv=[n(r['certification_s']) for r in shoot if r['model']==model and r['method']==me and np.isfinite(n(r['certification_s']))];v=[x for x in allv if x>0]
   if v:groups.append((f'{model}-{me}',v,model));cols.append(method_color(model,me));labs.append(f'{model}\n{METHOD_LAB[me]}');zero_counts.append(sum(x==0 for x in allv))
 point_summary(ax,groups,cols,labs,'CPU wall-clock latency (s), median [Q1,Q3]')

def _f08_legend(fig):
 fig.legend(handles=[mlines.Line2D([],[],marker=MODEL_MARK[m],color=MODEL_COL[m],ls='',mec='black',label=m) for m in ('A27','B46','B50')],loc='upper center',ncol=3,frameon=False,fontsize=9,bbox_to_anchor=(.5,.965))

def f08_label(ax,i):
 ax.text(-.19,1.03,f'({chr(96+i)})',transform=ax.transAxes,ha='left',va='bottom',fontsize=15,fontweight='bold',clip_on=False)

def f08_panel(i,t):
 d=f08_data();fig,ax=plt.subplots(figsize=(6.4,4.7));
 if i==1:f08_plot_direct(ax,d[0]);title='Direct prediction contracts'
 elif i==2:f08_plot_init(ax,d[1]);title='Initialization'
 elif i==3:f08_plot_components(ax,d[2]);title='Shooting'
 else:f08_plot_cert(ax,d[2]);title='Certification'
 f08_label(ax,i); ax.yaxis.labelpad=18
 if t:ax.set_title(title,fontsize=13)
 fig.tight_layout();return fig

def f08_comp(t):
 d=f08_data();fig,axs=plt.subplots(2,2,figsize=(16,10),constrained_layout=False);f08_plot_direct(axs[0,0],d[0]);f08_plot_init(axs[0,1],d[1]);f08_plot_components(axs[1,0],d[2]);f08_plot_cert(axs[1,1],d[2])
 for i,ax in enumerate(axs.flat,1):
  f08_label(ax,i); ax.yaxis.labelpad=18
  ax.set_title(['Direct prediction','Initialization','Shooting','Certification'][i-1],fontsize=12,pad=7)
 _f08_legend(fig)
 if t:fig.suptitle('Computational performance',fontsize=20,y=.985)
 fig.subplots_adjust(top=.88 if t else .93,bottom=.22,left=.07,right=.985,hspace=.46,wspace=.28);return fig

# supplementary figures

def _s01_draw(ax,i):
 rows=read(P2/'SPECTRUM_CERTIFIED.csv');cols={'A':COLORS['pinn_branch_a'],'B':COLORS['pinn_branch_b']}
 if i==1:
  for b in ('A','B'):
   sub=[r for r in rows if r['branch']==b];ax.scatter([n(r['Mach']) for r in sub],[n(r['alpha']) for r in sub],s=11,c=cols[b],label=f'branch {b}')
  ax.set(xlabel='Mach number $M$',ylabel='wave number $\\alpha$');ax.legend(frameon=False,fontsize=8);title='Certified P2 coordinates'
 else:
  counts=Counter(r['branch'] for r in rows);ax.bar(list(counts),list(counts.values()),color=[cols[k] for k in counts],edgecolor='black');ax.set(xlabel='branch',ylabel='certified P2 references');ax.text(.98,.03,'count panel; detailed denominator in T02',transform=ax.transAxes,ha='right',va='bottom',fontsize=7.5);title='Certification counts'
 return title

def _s02_draw(ax,i):
 if i==1:
  vals=[]
  for N in ('N042','N046','N050'):
   r=read(ROOT/f'reproduction/stage/results/analysis/C46_B_CANONICAL_BUDGET_ABLATION_V1/{N}/{N}_seed12345/SUMMARY.csv')[0];vals.append((N,float(r['spectral'])/float(r['n']),float(r['joint'])/float(r['n'])))
  x=np.arange(3);ax.bar(x-.18,[v[1] for v in vals],.36,label='spectral',color=COLORS['pinn_branch_b'],hatch='//');ax.bar(x+.18,[v[2] for v in vals],.36,label='joint',color=COLORS['pinn_branch_b'],hatch='..');ax.set(xticks=x,xticklabels=[f'{v[0]}\nB branch' for v in vals],ylabel='rate in historical C46 study');ax.legend(frameon=False,fontsize=8);title='Historical C46 budget checkpoints'
 else:
  rows=read(ROOT/'results/computational_cost/PARTIII_P11_COST_AUDIT_RUN_V1_2_20261222/FINAL/ANCHOR_BUDGETS.csv');models=[r['model'] for r in rows];ax.bar(models,[int(r['paired_spectral_modal_unique']) for r in rows],color=[MODEL_COL.get(m,COLORS['pinn_branch_b']) for m in models],edgecolor='black');ax.set(xlabel='canonical model',ylabel='unique anchor budget');ax.text(.98,.03,'development-informed selection; not a P2 denominator',transform=ax.transAxes,ha='right',va='bottom',fontsize=7.5);title='Canonical anchor budgets'
 return title

def _s03_draw(ax,i):
 direct=cast(read(ROOT/'results/direct_predictions/PARTIII_P2_DIRECT_PREDICTIONS_RUN_V1_20261218/FINAL/POINTWISE.csv'),{'spectral','joint','strict_joint'})
 if i==1:
  styles={12345:'-',23456:'--',34567:':',54321:'-.'}; marks={'A27':'o','B46':'s','B50':'^'}
  for model,color in [('A27',COLORS['pinn_branch_a']),('B46',COLORS['pinn_branch_b']),('B50',COLORS['pinn_branch_b'])]:
   for seed in sorted({r['seed'] for r in direct if r['model']==model}):
    v=np.sort([math.hypot(n(r['cr_abs']),n(r['ci_abs'])) for r in direct if r['model']==model and int(r['seed'])==int(seed) and np.isfinite(n(r['cr_abs'])+n(r['ci_abs']))])
    if len(v):ax.plot(v,np.arange(1,len(v)+1)/len(v),label=f'{model} {seed}',lw=1.2,ls=styles.get(seed,'-'),color=color,marker=marks[model],markevery=max(1,len(v)//8),ms=3)
  ax.set(xscale='log',xlabel='direct spectral error',ylabel='empirical CDF');ax.legend(frameon=False,fontsize=7,ncol=2);title='Direct P2 inter-seed error CDFs'
 else:
  rows=read(F06/'SUMMARY.csv'); order=[('A27','PINN_SEEDED'),('A27','NEAREST'),('A27','IDW'),('A_COMMON','RANDOM'),('A_COMMON','RANDOM_LOGUNIFORM_V1'),('B46','PINN_SEEDED'),('B50','PINN_SEEDED'),('B46','NEAREST'),('B50','NEAREST'),('B46','IDW'),('B50','IDW'),('B_COMMON','RANDOM'),('B_COMMON','RANDOM_LOGUNIFORM_V1')]; data=[]
  for model,method in order:
   sub=[r for r in rows if r['model']==model and r['method']==method];
   if sub:data.append((model,method,sum(int(float(r['n']))-int(float(r['spectral_pass'])) for r in sub),sum(int(float(r['n'])) for r in sub)))
  x=np.arange(len(data));bars=ax.bar(x,[d[2]/d[3] for d in data],color=[method_color(d[0],d[1]) for d in data],edgecolor='black',hatch=['//' if d[1]=='RANDOM_LOGUNIFORM_V1' else '' for d in data]);short={'PINN_SEEDED':'PINN','NEAREST':'near','IDW':'IDW','RANDOM':'rand U','RANDOM_LOGUNIFORM_V1':'rand log'}
  ax.set(xticks=x,xticklabels=[f'{d[0]}\n{short[d[1]]}' for d in data],ylabel='failure proportion');ax.tick_params(axis='x',rotation=45,labelsize=6.5)
  for b,d in zip(bars,data):ax.text(b.get_x()+b.get_width()/2,b.get_height()+.015,f'{d[2]}/{d[3]}',ha='center',va='bottom',fontsize=6,rotation=90)
  title='Frozen shooting failures (exact n/N; random banks shared per branch)'
 return title

def _s04_draw(ax,i):
 if i==1:
  rows=read(ROOT/'results/direct_predictions/PARTIII_P2_DIRECT_PREDICTIONS_RUN_V1_20261218/FINAL/SUMMARY.csv');models=['A27','B46','B50'];x=np.arange(len(models));w=.24
  for j,(key,lab) in enumerate((('strict_joint_rate','strict'),('joint_rate','canonical'),('permissive_joint_rate','permissive'))):ax.bar(x+(j-1)*w,[n(next(r[key] for r in rows if r['model']==m and r['seed']=='12345')) for m in models],w,label=lab,color=[MODEL_COL[m] for m in models],alpha=.85,edgecolor='black',hatch=['//' if j==0 else '..' if j==2 else '' for _ in models])
  ax.set(xticks=x,xticklabels=models,ylabel='P2 direct pass rate');ax.legend(frameon=False,fontsize=8);title='Frozen P2 threshold comparison (seed 12345)'
 else:
  rows=read(R/'P6_REFERENCE_FD4_REGIONS.csv');ax.bar(np.arange(len(rows)),[n(r['reference_FD4_vs_ODE_rel_p95']) for r in rows],color=[COLORS['pinn_branch_a'] if r['branch']=='A' else COLORS['pinn_branch_b'] for r in rows]);shortreg=[f"{r['branch']}-{r['region'].replace('_HIGH','H').replace('_LOW','L')}" for r in rows]
  ax.set(yscale='log',xticks=np.arange(len(rows)),xticklabels=shortreg,ylabel='FD4–ODE rel. error, p95');ax.tick_params(axis='x',rotation=45,labelsize=7);title='FD4 versus stored ODE derivative (P6 reference)'
 return title

def _s05_draw(ax,i):
 summ=[r for r in read(I/'INTERFACE_SUMMARY.csv') if r['support']=='C11_SUPPORTED'];neigh=read(I/'NEIGHBORHOOD_SUMMARY.csv')
 if i==1:
  x=np.arange(len(summ));w=.22;ax.bar(x-w,[n(r['agreement_strict_rate']) for r in summ],w,label='strict',color='.55');ax.bar(x,[n(r['agreement_canonical_rate']) for r in summ],w,label='canonical',color=COLORS['pinn_branch_b']);ax.bar(x+w,[n(r['agreement_permissive_rate']) for r in summ],w,label='permissive',color=COLORS['pinn_branch_a']);ax.set(xticks=x,xticklabels=[f"{r['model']}\n{r['seed']}" for r in summ],ylabel='local interface agreement rate');ax.tick_params(axis='x',rotation=35,labelsize=7.5);ax.text(.99,.03,'n=103 supported coordinates per bar',transform=ax.transAxes,ha='right',va='bottom',fontsize=7.5);ax.legend(frameon=False,fontsize=8);title='Local interface agreement'
 else:
  marks={'B46':'s','B50':'^'};styles={12345:'-',34567:'--',54321:':'}
  for model in ('B46','B50'):
   for seed in (12345,34567,54321):
    sub=[r for r in neigh if r['model']==model and int(float(r['seed']))==seed and r['support']=='C11_SUPPORTED']
    if not sub:continue
    sub=sorted(sub,key=lambda r:n(r['alpha']));x=[n(r['alpha']) for r in sub];ax.plot(x,[n(r['delta_c_abs_p95']) for r in sub],color=MODEL_COL[model],ls=styles[seed],marker=marks[model],ms=3,label=f'{model} $\\Delta c$ p95' if seed==12345 else None);ax.plot(x,[n(r['q_fd4_rel_max_p95']) for r in sub],color=MODEL_COL[model],ls=styles[seed],marker='x',ms=3,alpha=.7,label=f'{model} $q$ FD4 rel. p95' if seed==12345 else None)
  ax.axvline(.1,color='black',ls=':',lw=1,label='$\\alpha=0.1$');ax.set(xlabel='alpha near interface',ylabel='local p95 diagnostic',yscale='log');ax.legend(frameon=False,fontsize=7,ncol=2);title='Neighborhood spectral-gap and derivative diagnostics'
 return title

def _s06_draw(ax,i):
 ps=read(F07/'PAIRED_SEED.csv');pr=read(F07/'PAIRED_REGION.csv')
 if i==1:
  cats=sorted({r['outcome'] for r in ps});models=sorted({r['model'] for r in ps});x=np.arange(len(models));bottom=np.zeros(len(models));colors={'BOTH_PASS':'#4daf4a','DATA_ONLY_ONLY':'#984ea3','NEITHER':'#e41a1c','PINN_ONLY':'#ffb000'}
  for cat in cats:
   vals=[sum(int(r['n']) for r in ps if r['model']==m and r['outcome']==cat) for m in models];ax.bar(x,vals,bottom=bottom,color=colors.get(cat,'.6'),label=cat,edgecolor='black');bottom+=np.array(vals)
  ax.set(xticks=x,xticklabels=models,ylabel='paired logical rows');ax.legend(frameon=False,fontsize=7);title='Paired seed outcomes'
 else:
  regions=sorted({r['region'] for r in pr});vals=[];totals=[]
  for reg in regions:
   rows=[r for r in pr if r['region']==reg];tot=sum(int(r['n']) for r in rows);both=sum(int(r['n']) for r in rows if r['outcome']=='BOTH_PASS');vals.append(both/tot if tot else np.nan);totals.append((both,tot))
  x=np.arange(len(regions));bars=ax.bar(x,vals,color=COLORS['pinn_branch_b'],edgecolor='black');ax.set(xticks=x,xticklabels=regions,ylabel='BOTH_PASS / regional n',ylim=(0,1.16));ax.tick_params(axis='x',rotation=45)
  for b,(num,den) in zip(bars,totals):ax.text(b.get_x()+b.get_width()/2,b.get_height()+.035,f'{num}/{den}',ha='center',va='bottom',fontsize=6.5,rotation=0)
  title='Regional paired outcomes (M0/M1/M2 × LOW/HIGH)'
 return title

def _s07_short_label(r):
 model = 'Bc' if r['model']=='B_COMMON' else r['model']
 method = {'PINN_SEEDED':'P','NEAREST':'N','IDW':'I','RANDOM':'R','RANDOM_LOGUNIFORM_V1':'RL'}.get(r['method'],r['method'])
 seed = str(r['seed'])
 seed = seed[-2:] if len(seed)>2 else seed
 return f'{model}\n{method}\n{seed}'

def _s07_draw(ax,i):
 if i==1:
  rows=[r for r in read(F08/'REPLAY_VARIATIONS.csv') if r['sample_id']=='11805'];x=[int(r['repeat_index']) for r in rows]
  series=[('raw root delta','raw_root_delta','o-'),('certified root delta','certified_root_delta','s-'),('raw pressure rel. delta','raw_pressure_relative_delta','^-'),('certified pressure rel. delta','certified_pressure_relative_delta','d-'),('certified derivative rel. delta','certified_derivative_relative_delta','x-')]
  for lab,key,sty in series:ax.plot(x,[n(r[key]) for r in rows],sty,label=lab,ms=4)
  ax.set(yscale='log',xlabel='',ylabel='P3 diagnostic'); ax.yaxis.label.set_size(11); ax.yaxis.labelpad=14;ax.legend(frameon=False,fontsize=7,ncol=2,title='STRICT_REPLAY_FAIL; certified agreement=True',title_fontsize=7,loc='upper center',bbox_to_anchor=(.5,-.18));title='P3 replay variation at sample_id=11805'
 else:
  rows=[r for r in read(DOC/'P3_TIMING_SENSITIVITY.csv') if r['model'] in ('B46','B50','B_COMMON')];x=np.arange(len(rows));
  for irow,r in enumerate(rows):
   c=method_color(r['model'],r['method']);ax.plot([irow,irow],[n(r['median_complete_s']),n(r['median_without_11805_s'])],color=c,lw=1.4);ax.scatter(irow,n(r['median_complete_s']),marker='o',color=c,edgecolor='black',s=28);ax.scatter(irow,n(r['median_without_11805_s']),marker='x',color=c,s=32)
  ax.set(yscale='log',xticks=x,xticklabels=[_s07_short_label(r) for r in rows],ylabel='CPU latency (s)',xlabel='B method / seed'); ax.yaxis.label.set_size(11); ax.yaxis.labelpad=14;ax.tick_params(axis='x',rotation=55,labelsize=5.5);ax.legend(handles=[mlines.Line2D([],[],marker='o',color='black',ls='',label='complete n=32'),mlines.Line2D([],[],marker='x',color='black',ls='',label='without 11805 n=31')],frameon=False,fontsize=7);title='Matched timing sensitivity (all B groups)'
 return title

def _s08_draw(ax,i):
 den=read(DOC/'C54_DENOMINATOR_FREEZE.csv')
 if i==1:
  sub=[r for r in den if r['record_id'] in ('D01','D02','D03')];x=np.arange(len(sub));ax.bar(x-.18,[n(r['unique_coordinates']) for r in sub],.36,label='unique coordinates',color=[MODEL_COL[r['model_or_seed']] for r in sub]);ax.bar(x+.18,[n(r['logical_predictions_or_attempts']) for r in sub],.36,label='logical observations',color='.65',edgecolor='black');ax.set(xticks=x,xticklabels=[r['model_or_seed'] for r in sub],ylabel='historical C52/C54 count');ax.legend(frameon=False,fontsize=8);title='Historical denominator conventions'
 else:
  ax.bar(['P2 branch A','P2 branch B'],[1000,1000],color=[COLORS['pinn_branch_a'],COLORS['pinn_branch_b']],edgecolor='black');ax.set(ylabel='unique P2 coordinates');ax.text(.98,.03,'2,000 total; denominator in T02',transform=ax.transAxes,ha='right',va='bottom',fontsize=7.5);title='Independent P2 coordinate bank'
 return title

def s01_comp(t):
 fig,axs=plt.subplots(1,2,figsize=(12,4.8),constrained_layout=False);[_s01_draw(axs[i],i+1) for i in range(2)];
 for i,ax in enumerate(axs,1):label(ax,i)
 if t:fig.suptitle('Classical branch selection and numerical certification',fontsize=18,y=.99)
 fig.subplots_adjust(top=.88 if t else .94,bottom=.16,wspace=.28);return fig

def s02_comp(t):
 fig,axs=plt.subplots(1,2,figsize=(12,4.8),constrained_layout=False);[_s02_draw(axs[i],i+1) for i in range(2)];
 for i,ax in enumerate(axs,1):label(ax,i)
 if t:fig.suptitle('Anchor-budget studies and model selection',fontsize=18,y=.99)
 fig.subplots_adjust(top=.88 if t else .94,bottom=.18,wspace=.28);return fig

def s03_comp(t):
 fig,axs=plt.subplots(1,2,figsize=(12,4.8),constrained_layout=False);[_s03_draw(axs[i],i+1) for i in range(2)];
 for i,ax in enumerate(axs,1):label(ax,i)
 if t:fig.suptitle('Inter-seed robustness and complementary distributions',fontsize=18,y=.99)
 fig.subplots_adjust(top=.88 if t else .94,bottom=.40,wspace=.28);return fig

def s04_comp(t):
 fig,axs=plt.subplots(1,2,figsize=(12,4.8),constrained_layout=False);[_s04_draw(axs[i],i+1) for i in range(2)];
 for i,ax in enumerate(axs,1):label(ax,i)
 if t:fig.suptitle('Sensitivity to accuracy thresholds and derivative evaluation',fontsize=18,y=.99)
 fig.subplots_adjust(top=.88 if t else .94,bottom=.34,wspace=.28);return fig

def s05_comp(t):
 fig,axs=plt.subplots(1,2,figsize=(12,4.8),constrained_layout=False);[_s05_draw(axs[i],i+1) for i in range(2)];
 for i,ax in enumerate(axs,1):label(ax,i)
 if t:fig.suptitle('Local diagnostics of the expert interface',fontsize=18,y=.99)
 fig.subplots_adjust(top=.88 if t else .94,bottom=.30,wspace=.28);return fig

def s06_comp(t):
 fig,axs=plt.subplots(1,2,figsize=(12,4.8),constrained_layout=False);[_s06_draw(axs[i],i+1) for i in range(2)];
 for i,ax in enumerate(axs,1):label(ax,i)
 if t:fig.suptitle('Detailed matched PINN versus DATA_ONLY ablation',fontsize=18,y=.99)
 fig.subplots_adjust(top=.88 if t else .94,bottom=.25,wspace=.28);return fig

def s07_comp(t):
 fig,axs=plt.subplots(1,2,figsize=(12,4.8),constrained_layout=False);[_s07_draw(axs[i],i+1) for i in range(2)];
 for i,ax in enumerate(axs,1):label(ax,i)
 if t:fig.suptitle('Numerical replay variation and timing sensitivity',fontsize=18,y=.99)
 fig.subplots_adjust(top=.88 if t else .94,bottom=.43,wspace=.28);return fig

def s08_comp(t):
 fig,axs=plt.subplots(1,2,figsize=(12,4.8),constrained_layout=False);[_s08_draw(axs[i],i+1) for i in range(2)];
 for i,ax in enumerate(axs,1):label(ax,i)
 if t:fig.suptitle('Historical C52/C54 and independent P2 evaluations',fontsize=18,y=.99)
 fig.subplots_adjust(top=.88 if t else .94,bottom=.25,wspace=.28);return fig

def s_panel(fid,i,t):
 fig,ax=plt.subplots(figsize=(6.1,4.4));title={'S01':_s01_draw,'S02':_s02_draw,'S03':_s03_draw,'S04':_s04_draw,'S05':_s05_draw,'S06':_s06_draw,'S07':_s07_draw,'S08':_s08_draw}[fid](ax,i);finish(ax);label(ax,i)
 if t:ax.set_title(title,fontsize=12)
 fig.tight_layout();return fig

# tables
def canonical_seed_map():
 with (ROOT/'code/campaigns/PARTIII_P2_DIRECT_PREDICTIONS_V1/CHECKPOINTS.json').open(encoding='utf-8') as f: entries=json.load(f)
 out={}
 for e in entries: out.setdefault(e['model'],set()).add(int(e['seed']))
 return {k:sorted(v) for k,v in out.items()}

def tex_escape(value):
 s=str(value)
 for old,new in [('\\',r'\\textbackslash{}'),('&',r'\\&'),('%',r'\\%'),('$',r'\\$'),('#',r'\\#'),('_',r'\\_'),('{',r'\\{'),('}',r'\\}'),('~',r'\\textasciitilde{}'),('^',r'\\textasciicircum{}')]: s=s.replace(old,new)
 return s

def write_table(name,headers,rows,source):
 d=OUT/'Tables';d.mkdir(parents=True,exist_ok=True);csvp=d/f'{name}.csv';mdp=d/f'{name}.md';texp=d/f'{name}.tex'
 with csvp.open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=headers,lineterminator='\n');w.writeheader();w.writerows(rows)
 with mdp.open('w',encoding='utf-8') as f:
  f.write(f'# {name}\n\nSource: `{source}`\n\n| '+' | '.join(headers)+' |\n|'+ '|'.join(['---']*len(headers))+'|\n');[f.write('| '+' | '.join(str(r.get(h,'')) for h in headers)+' |\n') for r in rows]
 with texp.open('w',encoding='utf-8') as f:
  f.write('\\begin{tabular}{'+'l'*len(headers)+'}\n\\toprule\n'+' & '.join(tex_escape(h) for h in headers)+' \\\\n\\midrule\n')
  for r in rows:
   f.write(' & '.join(tex_escape(r.get(h,'')) for h in headers)+' \\\\n')
  f.write('\\bottomrule\n\\end{tabular}\n')
def tables():
 budgets=read(ROOT/'results/computational_cost/PARTIII_P11_COST_AUDIT_RUN_V1_2_20261222/FINAL/ANCHOR_BUDGETS.csv'); seeds=canonical_seed_map(); write_table('T01_MODEL_REGISTRY',['model','branch','seeds','role','unique_anchors','experts'],[{'model':m,'branch':b,'seeds':';'.join(map(str,seeds[m])),'role':'canonical','unique_anchors':next(r['paired_spectral_modal_unique'] for r in budgets if r['model']==m),'experts':'1' if m=='A27' else '2'} for m,b in [('A27','A'),('B46','B'),('B50','B')]],'CHECKPOINTS.json and ANCHOR_BUDGETS.csv')
 den=read(DOC/'C54_DENOMINATOR_FREEZE.csv');write_table('T02_DENOMINATORS',list(den[0]),den,'C54_DENOMINATOR_FREEZE.csv')
 cost=read(ROOT/'results/computational_cost/PARTIII_P11_COST_AUDIT_RUN_V1_2_20261222/FINAL/CONSTRUCTION_COST_REGISTER.csv');write_table('T03_COST_EVIDENCE',['model','seed','training_chain_complete','anchor_creation_cost_status','full_offline_construction_cost_status'],[{k:r[k] for k in ['model','seed','training_chain_complete','anchor_creation_cost_status','full_offline_construction_cost_status']} for r in cost],'CONSTRUCTION_COST_REGISTER.csv')
 write_table('T04_LIMITATIONS',['item','status','scope'],[{'item':'P3 sample_id=11805 strict replay','status':'failure retained; certified agreement disclosed','scope':'S07'}, {'item':'P7/P8','status':'INSUFFICIENT_EVIDENCE','scope':'no scientific conclusion'}, {'item':'P10 expert seam','status':'local diagnostics only','scope':'no global continuity claim'}],'FINAL_CLAIM_EVIDENCE_MATRIX.csv')
 write_table('T05_SOURCE_REGISTRY',['asset','source','status'],[{'asset':f,'source':s,'status':'READY_SOURCE'} for f,s in [('F06','P2 shooting FINAL files'),('F07','P9 matched ablation FINAL files'),('F08','P3 CPU FINAL files'),('S01','P2 classical FINAL files'),('S07','P3 replay and timing postprocessing')]],'ASSET_MASTER_PLAN.csv')
 write_table('T06_EXAMPLE_RULE',['branch','sample_id','mode_index','rule'],[{'branch':'A','sample_id':'10000','mode_index':'0','rule':'smallest certified P2 sample_id'}, {'branch':'B','sample_id':'11200','mode_index':'0','rule':'smallest certified P2 sample_id'}],'T06 deterministic rule')

def provenance():
 texts={
 'F06':'P2 independent test. Two branch rows and three columns: initial spectral error, shooting success, and final spectral error. Boxplots use the finite values shown with IQR boxes and 1.5×IQR whiskers; final errors are conditional on finite corrected outputs. Random banks A_COMMON/B_COMMON are shared within each branch and are not duplicated across canonical models. Convergence, certification and branch agreement remain distinct diagnostics.',
 'F07':'P9 matched scratch ablation only. Nine model/seed pairs link PINN and DATA_ONLY endpoints. Spectral and joint rates are identical in every frozen P9 row and are shown once. Pressure and derivative errors remain separate, all unfavorable pairs are retained, and scratch models are not canonical historical models.',
 'F08':'P3 frozen CPU wall-clock latency components. Direct prediction, initialization, shooting and certification are displayed as separate contracts; points are medians with [Q1,Q3] intervals, markers identify A27/B46/B50, and method colors retain their semantic definitions. Certification is conditional on positive executed certification rows; zero/unexecuted rows are excluded and are not imputed. Main branch-B shooting aggregates exclude sample_id=11805; the complete control is in S07. Components are not summed, and no end-to-end speed-up or break-even is inferred.',
 'S01':'Frozen certified P2 coordinates and branch counts. The P2 support is an evaluation domain and is not presented as a stability boundary.',
 'S02':'Historical C46 budget checkpoints and P11 canonical anchor budgets. All C46 checkpoints use the common B-branch seed 12345; the seed is stated in the caption rather than repeated in panel labels. These development counts do not replace P2 denominators.',
 'S03':'P2 per-seed direct-error ECDFs and shooting failure proportions with exact failed/n denominators. Nearest and IDW use the same P2 population; random banks are shared per branch. Convergence, certification and target agreement are not conflated.',
 'S04':'Frozen threshold and derivative diagnostics. The P2 bars use seed 12345 for A27, B46 and B50. The derivative panel is the regional p95 aggregate from P6_REFERENCE_FD4_REGIONS.csv and reports FD4 against the stored ODE derivative. FD4, AD and ODE quantities are never mixed in one metric.',
 'S05':'P10 local interface diagnostics for B46/B50 and retained seeds. Solid, dashed and dotted curves denote seeds 12345, 34567 and 54321; squares and triangles denote B46 and B50. Alpha=0.1 is marked explicitly; spectral-gap and FD4-relative-derivative p95 diagnostics use supported local denominators. These observations do not certify global expert continuity.',
 'S06':'P9 paired seed and region outcomes. The regional panel normalizes BOTH_PASS by its actual regional n; M0/M1/M2 and LOW/HIGH definitions are documented in the caption. Both-pass counts alone are not interpreted as improved success.',
 'S07':'P3 replay variation and matched timing sensitivity at sample_id=11805. Seven repeat rows (repeat_index 0–6) are read directly from REPLAY_VARIATIONS.csv without pooling; raw and certified root/pressure/derivative diagnostics are shown per repeat, with STRICT_REPLAY_FAIL and certified output agreement stated explicitly. Timing compares n=32 with n=31 for all 16 B method/model groups, including shared random banks.',
 'S08':'C52/C54 historical denominator conventions versus the independent P2 bank. Unique coordinates, logical observations and physical calculations remain distinct. Retain S08 as an audit file, but use T02 for the supplementary-material denominator presentation.'}
 for k,v in texts.items():
  d=OUT/k;d.mkdir(parents=True,exist_ok=True);(d/'PROVENANCE.md').write_text(v+'\n',encoding='utf-8')
 caption_texts={
  'F06':'# F06 provenance and caption\n\nSources: frozen P2 `POINTWISE.csv`, `SUMMARY.csv`, `PIPELINES.csv`, `PHYSICAL_ATTEMPTS.csv` and `ALIAS_MAP.csv`.\n\nCaption: *Neural-assisted shooting and classical baselines on the independent P2 test. Rows correspond to branches A and B; columns show initial spectral error, success rate, and final spectral error. Boxplots show the interquartile range with 1.5×IQR whiskers; each retained P2 seed row has n=1000 predictions, and the exact per-method/per-seed pass counts and denominators are in F06_METHOD_RATES.csv. Random banks are shared per branch. Final-error distributions are conditional on finite corrected outputs; convergence, certification and target-branch agreement are distinct and are retained in supplementary diagnostics.*',
  'F07':'# F07 provenance and caption\n\nSources: frozen matched P9 `SUMMARY.csv`, `PAIRED_SEED.csv`, `PAIRED_REGION.csv` and `POINTWISE.csv`.\n\nCaption: *Contribution of physics-informed training from nine matched scratch model/seed pairs. PINN and DATA_ONLY endpoints are linked for spectral success, pressure error and derivative error; P9 spectral and joint rates are identical in every row and are shown once. All paired differences, including unfavorable values, are retained. The comparison is limited to the P9 scratch ablation and does not transfer automatically to canonical historical models.*',
  'F08':'# F08 provenance and caption\n\nSources: frozen P3 CPU `DIRECT_SUMMARY.csv`, `INITIALIZATION_SUMMARY.csv`, `SHOOTING_LOGICAL_MEDIANS.csv` and `SHOOTING_PANEL_SUMMARY_WITHOUT_11805.csv`.\n\nCaption: *Component-level CPU wall-clock latency. The four panels identify direct prediction contracts, initialization, shooting and certification. Markers distinguish A27, B46 and B50; points are medians with [Q1,Q3] intervals on logarithmic axes. Certification statistics are conditional on positive executed certification rows; zero or unexecuted rows are excluded. Component medians are not summed. The main branch-B shooting scope excludes sample_id=11805, with the complete versus leave-one-out control shown in S07. No end-to-end speed-up or break-even claim is made.*',
  'S01':'# S01 provenance and caption\n\nSources: frozen P2 `SPECTRUM_CERTIFIED.csv`.\n\nCaption: *Certified P2 branch-selection points and counts restricted to the frozen classical support. The plotted support is an evaluation domain, not a stability boundary; detailed counts remain in T02.*',
  'S02':'# S02 provenance and caption\n\nSources: historical C46 `N042/N046/N050` summaries and P11 `ANCHOR_BUDGETS.csv`.\n\nCaption: *Historical C46 budget checkpoints (B branch, common seed 12345) and P11 canonical budgets used to document model selection. The common seed is stated here rather than repeated in panel labels. These development records are distinct from the independent P2 test denominators.*',
  'S03':'# S03 provenance and caption\n\nSources: P2 direct `POINTWISE.csv` and P2 shooting `SUMMARY.csv`.\n\nCaption: *Retained-seed P2 direct-error ECDFs and complementary shooting failure proportions. Each failure bar reports failed/n with exact frozen denominators, with dedicated lower margin for the annotations; nearest and IDW use the same population, while random banks are shared per branch. Convergence, certification and agreement with the target branch remain separate outcomes.*',
  'S04':'# S04 provenance and caption\n\nSources: P2 direct `SUMMARY.csv`, P4/P5 postprocessing and P6 `P6_REFERENCE_FD4_REGIONS.csv`.\n\nCaption: *Threshold and derivative-method sensitivity from frozen results. Strict, canonical and permissive P2 rates use seed 12345 for each model; the derivative panel is the regional p95 aggregate read from `P6_REFERENCE_FD4_REGIONS.csv` and compares FD4 with the stored ODE derivative. FD4, AD and ODE quantities are not combined into a single metric.*',
  'S05':'# S05 provenance and caption\n\nSources: P10 `INTERFACE_SUMMARY.csv` and `NEIGHBORHOOD_SUMMARY.csv`.\n\nCaption: *Local diagnostics at the B46/B50 expert interface. Solid, dashed and dotted curves denote seeds 12345, 34567 and 54321; squares and triangles denote B46 and B50. Alpha=0.1 is marked explicitly; model/seed curves report supported p95 spectral-gap and FD4-relative-derivative diagnostics. The panel documents local behavior and does not certify global continuity between experts.*',
  'S06':'# S06 provenance and caption\n\nSources: P9 `PAIRED_SEED.csv` and `PAIRED_REGION.csv`.\n\nCaption: *Detailed matched P9 PINN versus DATA_ONLY outcomes. Regional BOTH_PASS bars are normalized by the actual region n and annotated as numerator/denominator; M0/M1/M2 and LOW/HIGH are the frozen region labels. Both-pass counts alone are not interpreted as improved success.*',
  'S07':'# S07 provenance and caption\n\nSources: P3 `REPLAY_VARIATIONS.csv` and `P3_TIMING_SENSITIVITY.csv`.\n\nCaption: *Replay variation at sample_id=11805 and matched timing sensitivity. Seven individual repeats (repeat_index 0–6) are read directly from `REPLAY_VARIATIONS.csv` without pooling; raw and certified root, pressure and derivative diagnostics are shown for each repeat. STRICT_REPLAY_FAIL remains explicit despite certified output agreement. Timing compares n=32 with n=31 for all 16 B46/B50 method/model groups, including shared random banks.*',
  'S08':'# S08 provenance and caption\n\nSources: `C54_DENOMINATOR_FREEZE.csv` and the independent P2 denominator manifest.\n\nCaption: *Historical C52/C54 denominator conventions and the independent P2 coordinate bank. Unique coordinates, logical observations and physical calculations are separated. S08 is retained as an audit file; T02 is recommended for the supplementary-material denominator presentation.*'}
 for k,v in caption_texts.items():
  d=OUT/k;d.mkdir(parents=True,exist_ok=True);(d/'PROVENANCE.md').write_text(v+'\n',encoding='utf-8')

def main():
 # Refresh only the requested figures and their provenance from frozen sources.
 write_f08_timing_summary()
 for fid,comp,panel_count,panel_builder in [('F06',f06_comp,6,f06_panel),('F07',f07_comp,6,f07_panel),('F08',f08_comp,4,f08_panel)]: save_all(fid,comp,panel_count,panel_builder)
 for fid,comp in [('S01',s01_comp),('S02',s02_comp),('S03',s03_comp),('S04',s04_comp),('S05',s05_comp),('S06',s06_comp),('S07',s07_comp),('S08',s08_comp)]:save_all(fid,comp,2,lambda i,t,fid=fid: s_panel(fid,i,t))
 tables();provenance();print('Generated final F06-F08, S01-S08 and T01-T06')
if __name__=='__main__':main()
