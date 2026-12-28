from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path.home() / 'Documents' / 'Part_III_article'
if not (ROOT / 'sources_brutes').is_dir():
    raise SystemExit(f'Dossier sources_brutes introuvable : {ROOT}')
OUT = ROOT / 'article' / '06_assets' / 'figures' / 'bloc_A'
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype':42, 'ps.fonttype':42, 'svg.fonttype':'none'})
FIG_W = 18
fig, ax = plt.subplots(figsize=(FIG_W, 10.2))
fig.patch.set_facecolor('white')
ax.set(xlim=(0, 18), ylim=(0, 10.2))
ax.axis('off')

DARK = '#182333'
MUTED = '#506176'
EDGE = '#d6dee6'
A = '#007f87'
B = '#b75c1b'


def rounded(x,y,w,h,face,edge=EDGE,rad=.18,lw=1.2):
    obj=FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0.03,rounding_size={rad}',facecolor=face,edgecolor=edge,linewidth=lw)
    ax.add_patch(obj)
    return obj


def block(x,y,w,h,title,desc,accent):
    rounded(x,y,w,h,'#ffffff',EDGE)
    ax.plot([x+0.15,x+0.15],[y+0.13,y+h-0.13],linewidth=3.5,color=accent,solid_capstyle='round')
    ax.text(x+w/2+0.06,y+h*0.65,title,ha='center',va='center',fontsize=11.2,fontweight='bold',color=DARK)
    ax.text(x+w/2+0.06,y+h*0.30,desc,ha='center',va='center',fontsize=9.5,color=MUTED,linespacing=1.20)


def arrow(x0,y0,x1,y1,color=MUTED,lw=1.8,ms=12):
    ax.add_patch(FancyArrowPatch((x0,y0),(x1,y1),arrowstyle='-|>',mutation_scale=ms,linewidth=lw,color=color,shrinkA=0,shrinkB=0))

ax.text(0.62,9.70,'F01  |  Schéma du protocole d’entraînement',fontsize=19.5,fontweight='bold',color=DARK,ha='left',va='center')
ax.text(0.62,9.19,'Deux PINNs globaux entraînés séparément pour les branches A et B',fontsize=11.3,color=MUTED,ha='left',va='center')


def lane(y,branch,accent,n,seed,steps):
    rounded(0.55,y,16.9,3.2,'#f7f9fc',EDGE,0.24,0.9)
    ax.text(.85,y+2.83,f'BRANCHE {branch}',fontsize=12.7,fontweight='bold',color=accent,va='center')
    ax.text(3.04,y+2.83,f'{n} ancres classiques  ·  seed {seed}  ·  {steps:,} étapes'.replace(',',' '),fontsize=10,color=MUTED,va='center')
    boxy=y+.88
    boxes=[(.85,2.3,'Paramètres',r'$(M,\alpha)$'+'\ndomaine physique'),
           (3.65,2.8,f'PINN {branch}','réseau global\nbranche spécifique'),
           (7.0,2.8,'Prédictions',r'$\hat c_r,\ \hat c_i$'+'\nmode(s) propre(s)'),
           (10.35,2.65,'Objectif '+r'$\mathcal{L}_{'+branch+'}$','résidus / contraintes\net ancrage classique'),
           (13.6,3.25,'Optimisation',f'mise à jour des poids\ncheckpoint figé')]
    for x,w,title,desc in boxes:
        block(x,boxy,w,1.08,title,desc,accent)
    for x0,x1 in ((3.15,3.65),(6.45,7.),(9.8,10.35),(13.,13.6)):
        arrow(x0,boxy+.54,x1,boxy+.54)
    anchor_x,anchor_w=10.53,2.3
    rounded(anchor_x,y+.11,anchor_w,.48,'#eaf1f5',EDGE,.10,.8)
    ax.text(anchor_x+anchor_w/2,y+.35,f'Classique TRAIN  ·  N = {n}',color=DARK,ha='center',va='center',fontsize=9.2,fontweight='medium')
    arrow(anchor_x+anchor_w/2,y+.59,anchor_x+anchor_w/2,boxy-.03,color=accent,lw=1.2,ms=9)
    # Boucle de retropropagation dans la zone supérieure, sans traverser les blocs.
    ytop=boxy+1.08
    yloop=y+2.45
    ax.plot([15.25,15.25,5.05],[ytop+.03,yloop,yloop],color=accent,linewidth=1.2,alpha=.72)
    arrow(5.05,yloop,5.05,ytop+.03,color=accent,lw=1.2,ms=10)
    ax.text(10.0,yloop+.10,'rétropropagation et mise à jour',color=accent,fontsize=9.0,ha='center',va='bottom')

lane(5.52,'A',A,42,12345,2000)
lane(2.15,'B',B,34,34567,10000)
rounded(0.65,.42,16.7,1.12,'#edf3f7',EDGE,.15,.9)
ax.text(1.00,1.13,'ÉVALUATION INDÉPENDANTE APRÈS ENTRAÎNEMENT',fontsize=10.8,color=DARK,fontweight='bold',va='center')
ax.text(1.0,.73,'TEST V19  ·  2 000 points pour A et 2 000 pour B  ·  erreurs spectrales et modales  ·  TEST exclu des ancres TRAIN',fontsize=10.5,color=MUTED,va='center')

fig.savefig(OUT/'F01_training_pipeline.pdf',bbox_inches='tight',pad_inches=.25)
fig.savefig(OUT/'F01_training_pipeline.svg',bbox_inches='tight',pad_inches=.25)
fig.savefig(OUT/'F01_training_pipeline.png',dpi=300,bbox_inches='tight',pad_inches=.25)
print('F01 créé :', OUT)
