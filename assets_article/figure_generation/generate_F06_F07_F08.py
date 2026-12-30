from __future__ import annotations
import csv, json, math, os
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from matplotlib.patches import Patch
from matplotlib.ticker import ScalarFormatter
from jet_sillage_style import COLORS, add_panel_label, apply_publication_style, export_figure

ROOT = Path(os.environ.get('ARTICLE_JET_SILLAGE_ROOT', Path(__file__).resolve().parents[2])).resolve()
OUT = Path(os.environ.get('ARTICLE_JET_SILLAGE_OUTPUT', ROOT / 'assets_article/generated')).resolve()
apply_publication_style()

F06_DIR = ROOT/'results/shooting/PARTIII_P2_SHOOTING_RUN_V1_20261219/FINAL'
F07_DIR = ROOT/'results/ablations/PARTIII_P9_MATCHED_ABLATION_RUN_V1_20261223/FINAL'
F08_DIR = ROOT/'results/benchmarks/PARTIII_P3_CPU_BENCHMARK_RUN_V1_20261220/FINAL'

METHOD_COLOR = {'PINN_SEEDED': COLORS['pinn_branch_a'], 'NEAREST': COLORS['nearest_anchor_shooting'], 'IDW': COLORS['idw_shooting'], 'RANDOM': COLORS['random_shooting'], 'RANDOM_LOGUNIFORM_V1': COLORS['random_shooting']}
METHOD_LABEL = {'PINN_SEEDED':'PINN-seeded', 'NEAREST':'nearest', 'IDW':'IDW', 'RANDOM':'random uniform', 'RANDOM_LOGUNIFORM_V1':'random log-uniform'}
MODEL_BRANCH = {'A27':'A','B46':'B','B50':'B','A_COMMON':'A','B_COMMON':'B'}
SEED_STYLE = {12345:'-',23456:'--',34567:':',54321:'-.'}


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8') as f: return list(csv.DictReader(f))

def num(v, default=np.nan):
    try: return float(v)
    except (TypeError, ValueError): return default

def cast_rows(rows, bools=()):
    for r in rows:
        for k in list(r):
            if k in bools: r[k] = str(r[k]).lower() == 'true'
            elif k not in {'model','method','branch','seed','sample_id','pipeline','cert_status','arm','outcome','region','contract','task','cpu','physical_id','p2_physical_id','expert','inference_status','original_certified'}:
                x = num(r[k], None)
                if x is not None: r[k] = x
        if 'seed' in r:
            try:r['seed']=int(r['seed'])
            except:pass
    return rows

def finish(ax):
    ax.grid(True, alpha=.18, linewidth=.6); ax.set_facecolor('white')

def add_label(ax, i): add_panel_label(ax, f'({chr(ord("a")+i-1)})')

# ---------------- F06 ----------------
def f06_data():
    point = cast_rows(read_csv(F06_DIR/'POINTWISE.csv'), bools=['raw_root_accepted','raw_modal_available','numerically_certified','spectral_pipeline_pass','spectral','joint','strict_joint','native_modal','native_joint'])
    pipe = cast_rows(read_csv(F06_DIR/'PIPELINES.csv'), bools=['raw_root_accepted','raw_modal_available','numerically_certified','spectral_pipeline_pass','spectral','joint','strict_joint','permissive_joint','common241_joint','storedq_joint'])
    summ = cast_rows(read_csv(F06_DIR/'SUMMARY.csv'))
    for r in summ:
        r['seed']=int(r['seed']); r['n']=int(r['n'])
    return point, pipe, summ

def f06_group_key(r):
    return (r['model'], r['method'])

def f06_group_label(model, method):
    if method == 'PINN_SEEDED': return f'PINN {model}'
    if model.endswith('COMMON'):
        return f'{"A" if model.startswith("A") else "B"} common\n{METHOD_LABEL[method]}'
    return f'{model}\n{METHOD_LABEL[method]}'

def f06_groups(summ):
    # Keep random trials once per branch through A_COMMON/B_COMMON; model-specific methods remain distinct.
    order=[('A27','PINN_SEEDED'),('A27','NEAREST'),('A27','IDW'),('A_COMMON','RANDOM'),('A_COMMON','RANDOM_LOGUNIFORM_V1'),
           ('B46','PINN_SEEDED'),('B50','PINN_SEEDED'),('B46','NEAREST'),('B50','NEAREST'),('B46','IDW'),('B50','IDW'),('B_COMMON','RANDOM'),('B_COMMON','RANDOM_LOGUNIFORM_V1')]
    d={(r['model'],r['method']):[r for r in summ if r['model']==r['model'] and r['method']==r['method']] for r in []}
    out=[]
    for model,method in order:
        sub=[r for r in summ if r['model']==model and r['method']==method]
        if sub: out.append((model,method,sub))
    return out

def f06_rate_table(summ):
    out=OUT/'F06'/'F06_METHOD_RATES.csv'; out.parent.mkdir(parents=True,exist_ok=True)
    fields=['model','branch','method','seed','n_predictions','spectral_pass','spectral_rate','joint_pass','joint_rate','strict_joint_pass','strict_joint_rate']
    with out.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for r in sorted(summ,key=lambda z:(z['model'],z['method'],z['seed'])):
            row={k:r.get(k,'') for k in fields}
            row['branch']=MODEL_BRANCH.get(r['model'],'')
            row['n_predictions']=int(r['n'])
            for k in ('spectral_pass','joint_pass','strict_joint_pass'):
                row[k]=int(r[k])
            w.writerow(row)
    return out

def f06_initial_error(point, model, method):
    vals=[]
    for r in point:
        if r['model']==model and r['method']==method:
            a=num(r['seed_cr']); b=num(r['seed_ci']); c=num(r['cr_ref']); d=num(r['ci_ref'])
            if np.isfinite(a+b+c+d): vals.append(math.hypot(a-c,b-d))
    return np.asarray(vals)

def f06_corrected_error(point, model, method):
    vals=[]
    for r in point:
        if r['model']==model and r['method']==method:
            a=num(r['cr_abs']); b=num(r['ci_abs'])
            if np.isfinite(a+b): vals.append(math.hypot(a,b))
    return np.asarray(vals)

def box_stats(ax, groups, getter, ylabel, log=True, show_points=True):
    vals=[]; labels=[]; colors=[]; hatches=[]
    for model,method,sub in groups:
        v=getter(model,method)
        if len(v)==0: continue
        vals.append(np.maximum(v,1e-14) if log else v); labels.append(f06_group_label(model,method)); colors.append(METHOD_COLOR[method]); hatches.append('//' if method=='RANDOM_LOGUNIFORM_V1' else '')
    bp=ax.boxplot(vals, positions=np.arange(1,len(vals)+1), widths=.62, patch_artist=True, showfliers=False, medianprops={'color':'black','lw':1.4}, whiskerprops={'lw':1.0}, capprops={'lw':1.0})
    for patch,c,h in zip(bp['boxes'],colors,hatches): patch.set_facecolor(c); patch.set_alpha(.78); patch.set_hatch(h); patch.set_edgecolor('black')
    if show_points:
        for i,v in enumerate(vals,1):
            rng=np.random.default_rng(i)
            if len(v)>250: sample=rng.choice(v,250,replace=False)
            else: sample=v
            ax.scatter(rng.normal(i,.065,len(sample)),sample,s=3,color='black',alpha=.16,zorder=3)
    ax.set_xticks(np.arange(1,len(labels)+1),labels,rotation=35,ha='right',fontsize=8)
    ax.set_ylabel(ylabel); ax.set_xlim(.4,len(labels)+.6)
    if log: ax.set_yscale('log')
    finish(ax)

def f06_panel(index,titled):
    point,pipe,summ=f06_data(); groups=f06_groups(summ)
    fig,ax=plt.subplots(figsize=(7.1,5.1))
    if index==1:
        box_stats(ax,groups,lambda m,me:f06_initial_error(point,m,me),r'initial spectral error $||\Delta(c_r,c_i)||_2$',log=True)
        title='Initial spectral quality before shooting'
    elif index==2:
        # spectral bars plus joint open markers, grouped by frozen model/method denominators
        x=np.arange(len(groups)); width=.62
        for i,(m,me,sub) in enumerate(groups):
            sr=np.median([r['spectral_rate'] for r in sub]); jr=np.median([r['joint_rate'] for r in sub])
            ax.bar(i,sr,width,color=METHOD_COLOR[me],edgecolor='black',alpha=.82,hatch='//' if me=='RANDOM_LOGUNIFORM_V1' else '')
            ax.plot(i,jr,marker='o',ms=7,mfc='white',mec='black',lw=0)
        ax.set_ylim(0,1.08); ax.set_ylabel('rate (spectral bars; joint circles)'); ax.set_xticks(x,[f06_group_label(m,me) for m,me,_ in groups],rotation=35,ha='right',fontsize=8); finish(ax)
        ax.legend(handles=[Patch(facecolor='0.7',edgecolor='black',label='spectral pass'),mlines.Line2D([],[],marker='o',mfc='white',mec='black',ls='',label='joint pass')],fontsize=8,frameon=False,loc='lower left')
        title='P2 shooting success on the frozen augmented pipeline'
    elif index==3:
        # canonical pipeline comparison, no random duplication
        subpipe=[r for r in pipe if r['model'] in {'A27','B46','B50'}]
        keys=[]
        for m,me,_ in groups:
            if m in {'A27','B46','B50'} and (m,me) not in keys: keys.append((m,me))
        x=np.arange(len(keys)); width=.24
        for j,pl in enumerate(['original','original_certified','augmented']):
            vals=[]
            for m,me in keys:
                rr=[r for r in subpipe if r['model']==m and r['method']==me and r['pipeline']==pl]
                vals.append(np.mean([1 if r['spectral_pipeline_pass'] else 0 for r in rr]) if rr else np.nan)
            ax.bar(x+(j-1)*width,vals,width,label=pl.replace('_',' '),color=['#bdbdbd','#6f6f6f','#222222'][j],edgecolor='black')
        ax.set_xticks(x,[f'{m}\n{METHOD_LABEL[me]}' for m,me in keys],rotation=35,ha='right',fontsize=8); ax.set_ylim(0,1.08); ax.set_ylabel('spectral pipeline pass rate'); ax.legend(fontsize=8,frameon=False,ncol=3,loc='lower left'); finish(ax); title='Original, certified and augmented pipeline distinction'
    elif index==4:
        box_stats(ax,groups,lambda m,me:f06_corrected_error(point,m,me),r'post-shooting spectral error $||\Delta(c_r,c_i)||_2$',log=True)
        title='Post-shooting spectral error distributions'
    elif index==5:
        categories=['certified','historical parity reject','no historical root','other non-certified']; x=np.arange(len(groups)); bottom=np.zeros(len(groups))
        for cat,color in zip(categories,['#4daf4a','#984ea3','#e41a1c','#ffb000']):
            vals=[]
            for m,me,_ in groups:
                rr=[r for r in point if r['model']==m and r['method']==me]
                n=len(rr); c=0
                for r in rr:
                    if cat=='certified': ok=bool(r['numerically_certified'])
                    elif cat=='historical parity reject': ok=(r['cert_status']=='HISTORICAL_PARITY_REJECT')
                    elif cat=='no historical root': ok=(r['cert_status']=='NO_HISTORICAL_ROOT')
                    else: ok=(not bool(r['numerically_certified']) and r['cert_status'] not in {'HISTORICAL_PARITY_REJECT','NO_HISTORICAL_ROOT'})
                    c+=int(ok)
                vals.append(c/n if n else 0)
            ax.bar(x,vals,bottom=bottom,color=color,edgecolor='black',label=cat); bottom+=np.asarray(vals)
        ax.set_ylim(0,1); ax.set_ylabel('fraction of logical P2 rows'); ax.set_xticks(x,[f06_group_label(m,me) for m,me,_ in groups],rotation=35,ha='right',fontsize=8); ax.legend(fontsize=7.5,frameon=False,loc='upper right'); finish(ax); title='Failure and certification categories'
    else:
        ax.axis('off');
        lines=['Frozen P2 denominators', '• 1,000 logical predictions per model/seed row', '• PINN: A27, B46, B50; 3 retained seeds', '• nearest and IDW: one seed per canonical model', '• random uniform/log-uniform: one common bank per branch, 3 seeds', '• random rows are not duplicated across models', '• convergence, certification and branch agreement remain separate endpoints']
        ax.text(.03,.93,';'.join([]),transform=ax.transAxes)
        for i,line in enumerate(lines): ax.text(.04,.90-i*.105,line,transform=ax.transAxes,fontsize=11,va='top')
        title='P2 population and interpretation contract'
    add_label(ax,index)
    if titled: ax.set_title(title,fontsize=14)
    fig.tight_layout(); return fig

def f06_composite(titled):
    point,pipe,summ=f06_data(); groups=f06_groups(summ)
    fig,axs=plt.subplots(2,3,figsize=(17,10.5),constrained_layout=False)
    for i,ax in enumerate(axs.flat,1):
        # draw panels directly into composite by temporarily using shared implementation logic
        tmp=f06_panel(i,False); src=tmp.axes[0]
        # cannot transfer artists robustly; recreate via helper dispatch below
        plt.close(tmp)
        # duplicate dispatch using a small figure then render is not possible, so call plotting helper in-place
        if i==1: box_stats(ax,groups,lambda m,me:f06_initial_error(point,m,me),'initial spectral error $||\\Delta(c_r,c_i)||_2$',True)
        elif i==2:
            x=np.arange(len(groups))
            for k,(m,me,sub) in enumerate(groups):
                ax.bar(k,np.median([r['spectral_rate'] for r in sub]),.62,color=METHOD_COLOR[me],edgecolor='black',alpha=.82,hatch='//' if me=='RANDOM_LOGUNIFORM_V1' else '')
                ax.plot(k,np.median([r['joint_rate'] for r in sub]),marker='o',ms=7,mfc='white',mec='black',ls='')
            ax.set_ylim(0,1.08); ax.set_ylabel('rate (bars spectral; circles joint)'); ax.set_xticks(x,[f06_group_label(m,me) for m,me,_ in groups],rotation=35,ha='right',fontsize=8); ax.legend(handles=[Patch(facecolor='0.7',edgecolor='black',label='spectral'),mlines.Line2D([],[],marker='o',mfc='white',mec='black',ls='',label='joint')],fontsize=8,frameon=False,loc='lower left'); finish(ax)
        elif i==3:
            subpipe=[r for r in pipe if r['model'] in {'A27','B46','B50'}]; keys=[]
            for m,me,_ in groups:
                if m in {'A27','B46','B50'} and (m,me) not in keys: keys.append((m,me))
            x=np.arange(len(keys)); width=.24
            for j,pl in enumerate(['original','original_certified','augmented']):
                vals=[]
                for m,me in keys:
                    rr=[r for r in subpipe if r['model']==m and r['method']==me and r['pipeline']==pl]; vals.append(np.mean([r['spectral_pipeline_pass'] for r in rr]) if rr else np.nan)
                ax.bar(x+(j-1)*width,vals,width,label=pl.replace('_',' '),color=['#bdbdbd','#6f6f6f','#222'][j],edgecolor='black')
            ax.set_xticks(x,[f'{m}\n{METHOD_LABEL[me]}' for m,me in keys],rotation=35,ha='right',fontsize=8); ax.set_ylim(0,1.08); ax.set_ylabel('spectral pipeline pass rate'); ax.legend(fontsize=7,frameon=False,ncol=3); finish(ax)
        elif i==4: box_stats(ax,groups,lambda m,me:f06_corrected_error(point,m,me),'post-shooting spectral error $||\\Delta(c_r,c_i)||_2$',True)
        elif i==5:
            categories=['certified','historical parity reject','no historical root','other non-certified']; x=np.arange(len(groups)); bottom=np.zeros(len(groups))
            for cat,color in zip(categories,['#4daf4a','#984ea3','#e41a1c','#ffb000']):
                vals=[]
                for m,me,_ in groups:
                    rr=[r for r in point if r['model']==m and r['method']==me]; n=len(rr); c=sum((bool(r['numerically_certified']) if cat=='certified' else r['cert_status']=='HISTORICAL_PARITY_REJECT' if cat=='historical parity reject' else r['cert_status']=='NO_HISTORICAL_ROOT' if cat=='no historical root' else (not bool(r['numerically_certified']) and r['cert_status'] not in {'HISTORICAL_PARITY_REJECT','NO_HISTORICAL_ROOT'})) for r in rr); vals.append(c/n if n else 0)
                ax.bar(x,vals,bottom=bottom,color=color,edgecolor='black',label=cat); bottom+=np.asarray(vals)
            ax.set_ylim(0,1); ax.set_ylabel('fraction of logical P2 rows'); ax.set_xticks(x,[f06_group_label(m,me) for m,me,_ in groups],rotation=35,ha='right',fontsize=8); ax.legend(fontsize=7,frameon=False,loc='upper right'); finish(ax)
        else:
            ax.axis('off'); lines=['Frozen P2 denominators','27,000 logical rows; 26,055 physical attempts','1,000 logical predictions per model/seed row','PINN: A27, B46, B50; three retained seeds','nearest/IDW: one seed per canonical model','random banks are shared per branch, not copied per model','convergence, certification and branch agreement are distinct']
            for q,line in enumerate(lines): ax.text(.04,.9-q*.11,line,transform=ax.transAxes,fontsize=11,va='top')
        add_label(ax,i)
    if titled: fig.suptitle('Neural-assisted shooting and classical baselines',fontsize=20,y=.985)
    fig.subplots_adjust(top=.93 if titled else .96,bottom=.18,left=.06,right=.985,hspace=.38,wspace=.25)
    return fig

# ---------------- F07 ----------------
def f07_data():
    summ=cast_rows(read_csv(F07_DIR/'SUMMARY.csv')); paired=cast_rows(read_csv(F07_DIR/'PAIRED_SEED.csv'))
    for r in summ: r['seed']=int(r['seed']); r['n']=int(r['n'])
    return summ,paired

def f07_pairs(summ):
    out=[]
    for model in ['A27','B46','B50']:
        seeds=sorted({r['seed'] for r in summ if r['model']==model})
        for seed in seeds:
            a=next(r for r in summ if r['model']==model and r['seed']==seed and r['arm']=='PINN')
            d=next(r for r in summ if r['model']==model and r['seed']==seed and r['arm']=='DATA_ONLY')
            out.append({'model':model,'branch':'A' if model=='A27' else 'B','seed':seed,'n':int(a['n']),'pinn_spectral':a['spectral_rate'],'data_spectral':d['spectral_rate'],'pinn_joint':a['joint_rate'],'data_joint':d['joint_rate'],'pinn_p':a['native_p_rel_median'],'data_p':d['native_p_rel_median'],'pinn_q':a['native_q_rel_median'],'data_q':d['native_q_rel_median'],'pinn_spectral_count':int(a['spectral_pass']),'data_spectral_count':int(d['spectral_pass']),'pinn_joint_count':int(a['joint_pass']),'data_joint_count':int(d['joint_pass'])})
    return out

def write_f07_pairs(pairs):
    out=OUT/'F07'/'F07_PAIRED_METRICS.csv'; out.parent.mkdir(parents=True,exist_ok=True)
    fields=list(pairs[0])
    with out.open('w',newline='',encoding='utf-8') as f: w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(pairs)
    return out

def f07_panel(index,titled):
    summ,_=f07_data(); pairs=f07_pairs(summ); fig,ax=plt.subplots(figsize=(7.1,5.1)); models=['A27','B46','B50']; colors=[COLORS['pinn_branch_a'],COLORS['pinn_branch_b'],COLORS['pinn_branch_b']]
    if index in (1,2):
        key='spectral' if index==1 else 'joint'; ylabel='spectral success rate' if index==1 else 'conjoint success rate'; x=np.arange(len(pairs));
        for i,p in enumerate(pairs):
            ax.plot([i-.16,i+.16],[p[f'data_{key}'],p[f'pinn_{key}']],color=colors[models.index(p['model'])],lw=1.2)
            ax.scatter(i-.16,p[f'data_{key}'],color='#777777',s=30,zorder=3); ax.scatter(i+.16,p[f'pinn_{key}'],color=colors[models.index(p['model'])],s=30,zorder=3)
        ax.set_ylim(0,1.05); ax.set_ylabel(ylabel); ax.set_xticks(x,[f"{p['model']}\n{p['seed']}" for p in pairs],rotation=45,ha='right',fontsize=7.5); ax.legend(handles=[Patch(color='#777777',label='DATA_ONLY'),Patch(color=COLORS['pinn_branch_a'],label='PINN A'),Patch(color=COLORS['pinn_branch_b'],label='PINN B')],frameon=False,fontsize=8); finish(ax); title='Matched P9 spectral success' if index==1 else 'Matched P9 joint success'
    elif index in (3,4):
        key='p' if index==3 else 'q'; ylabel='median relative error'; x=np.arange(len(pairs))
        for i,p in enumerate(pairs):
            ax.plot([i-.16,i+.16],[p[f'data_{key}'],p[f'pinn_{key}']],color=colors[models.index(p['model'])],lw=1.2)
            ax.scatter(i-.16,p[f'data_{key}'],color='#777777',s=30); ax.scatter(i+.16,p[f'pinn_{key}'],color=colors[models.index(p['model'])],s=30)
        ax.set_yscale('log'); ax.set_ylabel(ylabel); ax.set_xticks(x,[f"{p['model']}\n{p['seed']}" for p in pairs],rotation=45,ha='right',fontsize=7.5); ax.legend(handles=[Patch(color='#777777',label='DATA_ONLY'),Patch(color=COLORS['pinn_branch_a'],label='PINN A'),Patch(color=COLORS['pinn_branch_b'],label='PINN B')],frameon=False,fontsize=8); finish(ax); title='Matched pressure error' if index==3 else 'Matched derivative error'
    else:
        # paired differences: PINN minus DATA_ONLY; zero line makes deteriorations visible
        x=np.arange(len(pairs)); d1=np.array([p['pinn_spectral']-p['data_spectral'] for p in pairs]); d2=np.array([p['pinn_joint']-p['data_joint'] for p in pairs]);
        ax.axhline(0,color='black',lw=1); ax.axhline(0,color='black',lw=1)
        ax.scatter(x-.12,d1,color=[colors[models.index(p['model'])] for p in pairs],marker='o',label='spectral rate Δ'); ax.scatter(x+.12,d2,color=[colors[models.index(p['model'])] for p in pairs],marker='s',label='joint rate Δ'); ax.set_ylabel('PINN − DATA_ONLY rate'); ax.set_ylim(-.35,.35); ax.set_xticks(x,[f"{p['model']}\n{p['seed']}" for p in pairs],rotation=45,ha='right',fontsize=7.5); ax.legend(frameon=False,fontsize=8); finish(ax); title='Paired endpoint differences (negative = deterioration)'
    add_label(ax,index)
    if titled: ax.set_title(title,fontsize=14)
    fig.tight_layout(); return fig

def f07_composite(titled):
    summ,_=f07_data(); pairs=f07_pairs(summ); models=['A27','B46','B50']; colors=[COLORS['pinn_branch_a'],COLORS['pinn_branch_b'],COLORS['pinn_branch_b']]
    fig,axs=plt.subplots(2,3,figsize=(17,10.5),constrained_layout=False)
    for idx,ax in enumerate(axs.flat,1):
        x=np.arange(len(pairs));
        if idx in (1,2):
            key='spectral' if idx==1 else 'joint'
            for i,p in enumerate(pairs):
                ax.plot([i-.16,i+.16],[p[f'data_{key}'],p[f'pinn_{key}']],color=colors[models.index(p['model'])],lw=1.2); ax.scatter(i-.16,p[f'data_{key}'],color='#777',s=28); ax.scatter(i+.16,p[f'pinn_{key}'],color=colors[models.index(p['model'])],s=28)
            ax.set_ylim(0,1.05); ax.set_ylabel('success rate'); ax.set_xticks(x,[f"{p['model']}\n{p['seed']}" for p in pairs],rotation=45,ha='right',fontsize=7); ax.legend(handles=[Patch(color='#777',label='DATA_ONLY'),Patch(color=COLORS['pinn_branch_a'],label='PINN A'),Patch(color=COLORS['pinn_branch_b'],label='PINN B')],frameon=False,fontsize=7)
        elif idx in (3,4):
            key='p' if idx==3 else 'q'
            for i,p in enumerate(pairs):
                ax.plot([i-.16,i+.16],[p[f'data_{key}'],p[f'pinn_{key}']],color=colors[models.index(p['model'])],lw=1.2); ax.scatter(i-.16,p[f'data_{key}'],color='#777',s=28); ax.scatter(i+.16,p[f'pinn_{key}'],color=colors[models.index(p['model'])],s=28)
            ax.set_yscale('log'); ax.set_ylabel('median relative error'); ax.set_xticks(x,[f"{p['model']}\n{p['seed']}" for p in pairs],rotation=45,ha='right',fontsize=7); ax.legend(handles=[Patch(color='#777',label='DATA_ONLY'),Patch(color=COLORS['pinn_branch_a'],label='PINN A'),Patch(color=COLORS['pinn_branch_b'],label='PINN B')],frameon=False,fontsize=7)
        elif idx==5:
            d1=np.array([p['pinn_spectral']-p['data_spectral'] for p in pairs]); d2=np.array([p['pinn_joint']-p['data_joint'] for p in pairs]); ax.axhline(0,color='black',lw=1); ax.scatter(x-.12,d1,color=[colors[models.index(p['model'])] for p in pairs],label='spectral Δ'); ax.scatter(x+.12,d2,color=[colors[models.index(p['model'])] for p in pairs],marker='s',label='joint Δ'); ax.set_ylabel('PINN − DATA_ONLY rate'); ax.set_ylim(-.35,.35); ax.set_xticks(x,[f"{p['model']}\n{p['seed']}" for p in pairs],rotation=45,ha='right',fontsize=7); ax.legend(frameon=False,fontsize=7)
        else:
            ax.axis('off'); lines=['P9 matched pairs: 9 model/seed pairs','A27: 3 seeds · B46: 3 seeds · B50: 3 seeds','gray = DATA_ONLY; pink/violet = PINN','negative differences are retained','modal pressure and derivative endpoints are separate','scratch ablation models are not canonical P2 models']
            for j,line in enumerate(lines): ax.text(.04,.9-j*.12,line,transform=ax.transAxes,fontsize=11,va='top')
        finish(ax); add_label(ax,idx)
    if titled: fig.suptitle('Contribution of physics-informed training',fontsize=20,y=.985)
    fig.subplots_adjust(top=.93 if titled else .96,bottom=.18,left=.06,right=.985,hspace=.38,wspace=.25); return fig

# ---------------- F08 ----------------
def f08_data():
    direct=cast_rows(read_csv(F08_DIR/'DIRECT_SUMMARY.csv')); init=cast_rows(read_csv(F08_DIR/'INITIALIZATION_SUMMARY.csv')); shoot=cast_rows(read_csv(F08_DIR/'SHOOTING_LOGICAL_MEDIANS.csv')); full=cast_rows(read_csv(F08_DIR/'SHOOTING_PANEL_SUMMARY.csv')); wo=cast_rows(read_csv(F08_DIR/'SHOOTING_PANEL_SUMMARY_WITHOUT_11805.csv'))
    return direct,init,shoot,full,wo

def f08_timing_table(data):
    direct,init,shoot,full,wo=data; out=OUT/'F08'/'F08_TIMING_SUMMARY.csv'; out.parent.mkdir(parents=True,exist_ok=True)
    fields=['scope','group','contract_or_component','n_rows','median_s','q25_s','q75_s','p95_s','policy']
    rows=[]
    # Direct per contract, aggregate per-model/seed medians without treating repeats as coordinates.
    for contract in sorted({r['contract'] for r in direct}):
        vals=[r['median_s'] for r in direct if r['contract']==contract]; rows.append({'scope':'direct','group':'all canonical models/seeds','contract_or_component':contract,'n_rows':len(vals),'median_s':np.median(vals),'q25_s':np.percentile(vals,25),'q75_s':np.percentile(vals,75),'p95_s':np.percentile(vals,95),'policy':'P3 frozen DIRECT_SUMMARY'})
    for method in sorted({r['method'] for r in init}):
        vals=[r['median_s'] for r in init if r['method']==method]; rows.append({'scope':'initialization','group':method,'contract_or_component':'initialization','n_rows':len(vals),'median_s':np.median(vals),'q25_s':np.percentile(vals,25),'q75_s':np.percentile(vals,75),'p95_s':np.percentile(vals,95),'policy':'P3 frozen INITIALIZATION_SUMMARY'})
    # Main shooting/certification component aggregation, excluding 11805 only for branch-B rows in panel view.
    for method in sorted({r['method'] for r in shoot}):
        sub=[r for r in shoot if r['method']==method]
        for comp in ['end_to_end_s','initialization_s','raw_kernel_s','root_search_s','raw_modal_s','certification_s']:
            vals=[num(r[comp]) for r in sub if np.isfinite(num(r[comp]))]
            if vals: rows.append({'scope':'shooting','group':method,'contract_or_component':comp,'n_rows':len(vals),'median_s':np.median(vals),'q25_s':np.percentile(vals,25),'q75_s':np.percentile(vals,75),'p95_s':np.percentile(vals,95),'policy':'P3 logical medians; B 11805 exclusion is only for panel aggregate sensitivity'})
    for r in rows:
        for k in ('median_s','q25_s','q75_s','p95_s'): r[k]=f'{r[k]:.12g}'
    with out.open('w',newline='',encoding='utf-8') as f: w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    return out

def agg_contract(direct,contract):
    vals=defaultdict(list)
    for r in direct:
        if r['contract']==contract: vals[r['model']].append(r['median_s'])
    return vals

def f08_plot_direct(ax,direct):
    contracts=['SPECTRAL_ONLY','NATIVE751_FD4','NATIVE751_AD','COMMON241_AD']; labels=['spectral','native FD4','native AD','common-grid AD']; x=np.arange(len(contracts)); width=.2
    for j,(c,lbl) in enumerate(zip(contracts,labels)):
        vals=[]
        for model in ['A27','B46','B50']:
            v=[r['median_s'] for r in direct if r['contract']==c and r['model']==model]; vals.append(np.median(v))
        ax.bar(x[j]+(np.arange(3)-1)*width,vals,width,color=[COLORS['pinn_branch_a'],COLORS['pinn_branch_b'],COLORS['pinn_branch_b']],edgecolor='black',label=lbl if j==0 else None)
        for k,model in enumerate(['A27','B46','B50']):
            v=[r['median_s'] for r in direct if r['contract']==c and r['model']==model]
            if v: ax.errorbar(x[j]+(k-1)*width,np.median(v),yerr=[[np.median(v)-np.percentile(v,25)],[np.percentile(v,75)-np.median(v)]],fmt='none',ecolor='black',capsize=2,lw=.8)
    ax.set_xticks(x,labels,rotation=25,ha='right'); ax.set_ylabel('CPU seconds (median ± IQR)'); ax.set_yscale('log'); ax.legend(handles=[Patch(color=COLORS['pinn_branch_a'],label='A27'),Patch(color=COLORS['pinn_branch_b'],label='B46/B50')],frameon=False,fontsize=8); finish(ax)

def f08_plot_init(ax,init):
    methods=['PINN_SEEDED','NEAREST','IDW','RANDOM','RANDOM_LOGUNIFORM_V1']; x=np.arange(len(methods)); width=.32
    for j,branch in enumerate(['A','B']):
        vals=[]
        for me in methods:
            v=[r['median_s'] for r in init if r['method']==me and MODEL_BRANCH.get(r['model'])==branch]; vals.append(np.median(v) if v else np.nan)
        ax.bar(x+(j-.5)*width,vals,width,color=[COLORS['pinn_branch_a'],COLORS['pinn_branch_b']][j],edgecolor='black',alpha=.85,label=f'branch {branch}',hatch='//' if j else '')
    ax.set_xticks(x,[{'PINN_SEEDED':'PINN','NEAREST':'nearest','IDW':'IDW','RANDOM':'random U','RANDOM_LOGUNIFORM_V1':'random log-U'}[m] for m in methods],rotation=25,ha='right'); ax.set_ylabel('initialization CPU seconds'); ax.set_yscale('log'); ax.legend(frameon=False,fontsize=8); finish(ax)

def f08_plot_components(ax,shoot):
    methods=['PINN_SEEDED','NEAREST','IDW','RANDOM','RANDOM_LOGUNIFORM_V1']; comps=[('end_to_end_s','shooting total'),('raw_kernel_s','root/shooting kernel'),('certification_s','certification')]; x=np.arange(len(methods)); width=.23
    colors=[COLORS['pinn_branch_a'],COLORS['nearest_anchor_shooting'],COLORS['idw_shooting'],COLORS['random_shooting'],COLORS['random_shooting']]
    for j,(comp,label) in enumerate(comps):
        vals=[]
        for me in methods:
            v=[num(r[comp]) for r in shoot if r['method']==me and np.isfinite(num(r[comp]))]; vals.append(np.median(v) if v else np.nan)
        ax.bar(x+(j-1)*width,vals,width,color=colors,edgecolor='black',alpha=.85,hatch='\\\\' if j==2 else '')
    ax.set_xticks(x,['PINN','nearest','IDW','random U','random log-U'],rotation=25,ha='right'); ax.set_ylabel('CPU seconds (logical medians)'); ax.set_yscale('log'); ax.legend(handles=[Patch(color='0.65',label='shooting total'),Patch(color='0.65',hatch='///',label='root/shooting kernel'),Patch(color='0.65',hatch='\\\\',label='certification')],frameon=False,fontsize=8); finish(ax)

def f08_plot_sensitivity(ax,full,wo):
    # show branch-B aggregate medians, complete panel versus declared leave-one-out sensitivity.
    keys=[('B46','PINN_SEEDED'),('B50','PINN_SEEDED'),('B46','NEAREST'),('B50','NEAREST'),('B46','IDW'),('B50','IDW'),('B_COMMON','RANDOM'),('B_COMMON','RANDOM_LOGUNIFORM_V1')]; x=np.arange(len(keys)); width=.34
    for j,(rows,label,color) in enumerate([(full,'full n=32','#777777'),(wo,'without 11805 n=31','#222222')]):
        vals=[]
        for model,method in keys:
            v=[r['median_s'] for r in rows if r['model']==model and r['method']==method]; vals.append(np.median(v) if v else np.nan)
        ax.bar(x+(j-.5)*width,vals,width,color=color,edgecolor='black',label=label)
    ax.set_xticks(x,[f'{m}\n{METHOD_LABEL[me]}' for m,me in keys],rotation=40,ha='right',fontsize=7); ax.set_ylabel('shooting panel median CPU seconds'); ax.set_yscale('log'); ax.legend(frameon=False,fontsize=8); finish(ax)

def f08_panel(index,titled):
    data=f08_data(); direct,init,shoot,full,wo=data; fig,ax=plt.subplots(figsize=(7.1,5.1))
    if index==1: f08_plot_direct(ax,direct); title='Direct spectral and modal prediction cost'
    elif index==2: f08_plot_init(ax,init); title='Initialization cost by method and branch'
    elif index==3: f08_plot_components(ax,shoot); title='Shooting and certification component costs'
    else: f08_plot_sensitivity(ax,full,wo); title='Branch-B timing sensitivity at sample 11805'
    add_label(ax,index)
    if titled: ax.set_title(title,fontsize=14)
    fig.tight_layout(); return fig

def f08_composite(titled):
    data=f08_data(); direct,init,shoot,full,wo=data; fig,axs=plt.subplots(2,2,figsize=(15.5,10),constrained_layout=False)
    f08_plot_direct(axs[0,0],direct); f08_plot_init(axs[0,1],init); f08_plot_components(axs[1,0],shoot); f08_plot_sensitivity(axs[1,1],full,wo)
    for i,ax in enumerate(axs.flat,1): add_label(ax,i)
    if titled: fig.suptitle('Computational performance',fontsize=20,y=.985)
    fig.subplots_adjust(top=.93 if titled else .96,bottom=.17,left=.07,right=.985,hspace=.38,wspace=.25); return fig

def write_provenance(data):
    point,pipe,summ=f06_data(); f06_rate_table(summ)
    p=OUT/'F06'; p.mkdir(parents=True,exist_ok=True); (p/'PROVENANCE.md').write_text('''# F06 provenance and caption\n\nSources: frozen P2 `POINTWISE.csv`, `PIPELINES.csv`, `PHYSICAL_ATTEMPTS.csv`, `SUMMARY.csv` and `ALIAS_MAP.csv` under `results/shooting/PARTIII_P2_SHOOTING_RUN_V1_20261219/FINAL`. Main rates use the augmented pipeline and the exact per-model/method/seed denominators in `F06_METHOD_RATES.csv`; random banks are represented once per branch through A_COMMON/B_COMMON. The original, original_certified and augmented pipeline comparison is retained as a separate panel.\n\nCaption: *Neural-assisted shooting and classical baselines on the independent P2 bank. PINN-seeded, nearest-anchor, IDW and uniform/log-uniform random initializations are compared with method-specific denominators. Spectral success, joint success, post-shooting errors and certification categories remain distinct; convergence to a root is not equated with certification or branch agreement. Random banks are shared within a branch and are not duplicated across canonical models.*\n''',encoding='utf-8')
    summ7,_=f07_data(); pairs=f07_pairs(summ7); write_f07_pairs(pairs); p=OUT/'F07'; p.mkdir(parents=True,exist_ok=True); (p/'PROVENANCE.md').write_text('''# F07 provenance and caption\n\nSource: frozen matched P9 `SUMMARY.csv`, `PAIRED_SEED.csv`, `PAIRED_REGION.csv` and `POINTWISE.csv`. The main figure contains the nine matched model/seed pairs (A27, B46 and B50, three seeds each), with the exact paired counts in `F07_PAIRED_METRICS.csv`. DATA_ONLY is gray; PINN A is pink and PINN B violet.\n\nCaption: *Contribution of physics-informed training in the matched P9 ablation. PINN and DATA_ONLY are compared within each of nine model/seed pairs for spectral success, joint success, pressure error and derivative error. Paired differences retain both improvements and deteriorations; no endpoint is used to infer an automatic improvement in another endpoint, and the scratch ablation models are not identified with the canonical historical models.*\n''',encoding='utf-8')
    f08_timing_table(f08_data()); p=OUT/'F08'; p.mkdir(parents=True,exist_ok=True); (p/'PROVENANCE.md').write_text('''# F08 provenance and caption\n\nSources: frozen P3 `DIRECT_SUMMARY.csv`, `INITIALIZATION_SUMMARY.csv`, `SHOOTING_LOGICAL_MEDIANS.csv`, `SHOOTING_PANEL_SUMMARY.csv` and `SHOOTING_PANEL_SUMMARY_WITHOUT_11805.csv` under `results/benchmarks/PARTIII_P3_CPU_BENCHMARK_RUN_V1_20261220/FINAL`. The main panels report measured CPU components only: spectral inference, native FD4 and AD modal reconstruction, common-grid AD reconstruction, initialization, shooting and certification. Branch-B panel aggregates use the declared leave-one-out sensitivity without `sample_id=11805`; the complete panel is retained as a control.\n\nCaption: *Component-level computational performance on frozen P3 CPU measurements. Medians and interquartile ranges are shown on logarithmic axes where needed. Direct prediction, initialization, shooting and certification are separate measured components; incomplete historical P11 costs and amortization scenarios are excluded, and no end-to-end speed-up or measured break-even is claimed.*\n''',encoding='utf-8')

def main():
    data=f06_data(); write_provenance(data)
    specs=[('F06',f06_composite,6,f06_panel),('F07',f07_composite,6,f07_panel),('F08',f08_composite,4,f08_panel)]
    for fid,comp,n,builder in specs:
        d=OUT/fid; pd=d/'panels'; pd.mkdir(parents=True,exist_ok=True)
        for titled in (True,False):
            suffix='titled' if titled else 'notitle'; export_figure(comp(titled),d/f'{fid}_{suffix}')
            for i in range(1,n+1): export_figure(builder(i,titled),pd/f'{fid}_P{i:02d}_{suffix}')
    print('Generated F06, F07 and F08')
if __name__=='__main__': main()
