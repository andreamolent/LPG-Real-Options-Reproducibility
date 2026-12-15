"""Regenerate the four manuscript figures from archived observations only.
Requires numpy, scipy, matplotlib, and a LaTeX distribution with Latin Modern,
amsmath, type1cm and type1ec. No model evaluation or recalibration.
Run from any directory: python plot99.py
"""
from pathlib import Path
import csv
import os
import json
import numpy as np
from scipy.interpolate import RegularGridInterpolator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter, FixedLocator

ROOT = Path(__file__).resolve().parent
OUT = Path(os.environ.get('LPG_FIGURE_OUT', str(ROOT / 'figures')))
OUT.mkdir(exist_ok=True)
plt.rcParams.update({
    'text.usetex': True,
    'font.family': 'serif', 'font.serif': ['Computer Modern Roman'],
    'text.latex.preamble': r'\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage{amsmath}',
    'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9.5,
    'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'legend.fontsize': 9,
    'axes.linewidth': .55, 'axes.edgecolor': '#353535',
    'xtick.direction': 'out', 'ytick.direction': 'out',
    'xtick.major.size': 3, 'ytick.major.size': 3,
    'xtick.major.width': .55, 'ytick.major.width': .55,
    'xtick.major.pad': 3, 'ytick.major.pad': 3,
    'axes.labelpad': 4, 'lines.linewidth': 1.05, 'lines.markersize': 3.8,
    'legend.frameon': False, 'legend.handlelength': 2.7,
    'legend.columnspacing': 1.6, 'legend.handletextpad': .6,
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'savefig.facecolor': 'white', 'pdf.fonttype': 42,
})
NAVY = '#254761'
RUST = '#914d36'
TEAL = '#42756e'
BLACK = '#303030'
WAIT = '#edf2f7'
INSTALL = '#b7cfc2'
STYLES = [dict(color=NAVY, ls=(0,(4,2)), marker='o'),
          dict(color=RUST, ls='-', marker='s'),
          dict(color=TEAL, ls=(0,(4,1.8,1,1.8)), marker='^')]


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def line(ax, x, y, i, label):
    return ax.plot(x, y, **STYLES[i], markerfacecolor='white',
                   markeredgewidth=.8, label=label, zorder=3)[0]


def panel(ax, letter, title):
    ax.set_title(r'\textup{(' + letter + r')}\quad ' + title, loc='left', pad=6)


def grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#dedede', linewidth=.35)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def save(fig, name):
    # Fixed physical canvas: at .98 linewidth in the current paper, scale ~1.
    fig.savefig(OUT / (name + '.pdf'))
    fig.savefig(OUT / (name + '.png'), dpi=300)
    plt.close(fig)


def twin(heights=2.65, sharey=False):
    fig, axs = plt.subplots(1,2,figsize=(6.0,heights),sharey=sharey)
    fig.subplots_adjust(left=.115,right=.982,bottom=.28,top=.88,wspace=.32)
    return fig, axs


def legend(fig, handles):
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5,.015),
               ncol=len(handles), borderaxespad=0)

# 1. Mileage and horizon (same five observations per series).
ev = ROOT/'evidence/session96'
rows = read_csv(ev/'summary96_from_log.csv')
b = {r['id']: float(r['value']) for r in rows}
crosses = read_csv(ev/'crossings96_from_log.csv')
C = {(r['id'],r['mode'],float(r['G'])): r for r in crosses}
assert len(C)==120 and len(b)==15
for r in crosses:
    assert int(r['flat_segments'])==0
    assert int(r['roots'])==(0 if r['id']=='t20_no_renew' else 1)
    assert float(r['gap_low'])<0
    assert (float(r['gap_high'])<0)==(r['id']=='t20_no_renew')
def crossing(id,mode,G): return float(C[id,mode,G]['root_prices'])
km=[5000,7500,10000,15000,20000]; m=np.array(km)/1000
fig,axs=twin(2.7)
h=[]
for i,T in enumerate((10,20)):
    h.append(line(axs[0],m,[b[f't{T}_km{k}']/1000 for k in km],i,rf'$T={T}$ years'))
    line(axs[1],m,[crossing(f't{T}_km{k}','entry',.8) for k in km],i,rf'$T={T}$ years')
for ax in axs:
    ax.set_xlabel(r'Mileage ($10^3$ km/year)'); ax.set_xticks(m,['5','7.5','10','15','20']); ax.set_xlim(4.3,20.7); grid(ax)
axs[0].set_ylabel(r'Opportunity value ($10^3$ EUR)'); axs[0].set_ylim(0,23); axs[0].set_yticks([0,5,10,15,20]); panel(axs[0],'a','Reference-state value')
axs[1].set_ylabel('Petrol crossing (EUR/litre)'); axs[1].set_ylim(1.34,2.0); axs[1].set_yticks([1.4,1.5,1.6,1.7,1.8,1.9,2.0]); panel(axs[1],'b',r'Entry at $G=0.80$')
legend(fig,h); save(fig,'mileage97')

# 2. Initial entry and year-ten renewal; common vertical scale.
fig,axs=twin(2.7,sharey=True)
fig.subplots_adjust(wspace=.16)
G=[.6,.7,.8,.9,1.]; h=[]
for i,k in enumerate((5000,7500,15000)):
    lab=rf'${k:,}$ km/year'.replace(',',r'\,')
    for ax,mode in zip(axs,['entry','renewal_year10']):
        handle=line(ax,G,[crossing(f't20_km{k}',mode,g) for g in G],i,lab)
        if mode=='entry': h.append(handle)
for ax in axs:
    ax.set_xlabel(r'LPG price $G$ (EUR/litre)'); ax.set_xticks(G); ax.xaxis.set_major_formatter(FormatStrFormatter('%.1f')); ax.set_xlim(.58,1.02); ax.set_ylim(1.05,2.25); ax.set_yticks([1.2,1.4,1.6,1.8,2.0,2.2]); grid(ax)
axs[0].set_ylabel('Petrol crossing (EUR/litre)'); panel(axs[0],'a','Initial entry'); panel(axs[1],'b',r'Renewal at $t=10$')
legend(fig,h); save(fig,'boundaries97')

# 3. Intermediate/fine comparison (same seven pairs and same zoom).
rows=sorted((r for r in read_csv(ROOT/'evidence/session84_85/installation_comparison85.csv') if float(r['G'])==.8),key=lambda r:float(r['P']))
assert len(rows)==7
x=[float(r['P']) for r in rows]; a=[float(r['gap_intermediate']) for r in rows]; b2=[float(r['gap_fine']) for r in rows]
fig,axs=twin(2.7); h=[]
for ax in axs:
    ax.axhline(0,color='#737373',lw=.65,zorder=1)
    h2=[line(ax,x,a,0,'Intermediate'),line(ax,x,b2,1,'Refined')]
    if not h: h=h2
    ax.set_xlabel(r'Petrol price $P$ (EUR/litre)'); grid(ax)
axs[0].set_ylabel('Entry minus waiting (EUR)'); panel(axs[0],'a','Selected price states'); axs[0].set_xlim(1.40,2.13); axs[0].set_ylim(-770,445); axs[0].set_xticks([1.4,1.6,1.8,2.0]); axs[0].set_yticks([-600,-400,-200,0,200,400]);
panel(axs[1],'b','Near the crossing'); axs[1].set_xlim(1.670,1.700); axs[1].set_ylim(-25,29); axs[1].set_xticks([1.675,1.685,1.695]); axs[1].xaxis.set_major_formatter(FormatStrFormatter('%.3f')); axs[1].set_yticks([-20,-10,0,10,20]);
legend(fig,h); save(fig,'entry_margin95')

# 4. Entry regions. Same bilinear interpolation and evaluation grid as v98.
ev=ROOT/'evidence/session98'
raw=json.loads((ev/'regions98.json').read_text()); meta=raw['meta']; panels=raw['panels']
assert [p['t'] for p in panels]==[0,5,10,19]
assert meta['modelSHA']=='5459a7a003f8a868a405b0a2f2d9733aa5f94dca50a79f6660fc7d43f6fb5bde'
assert meta['resultSHA']=='9ef90efc8100732be1e347951b950f52e5fabf8de681bec4f5b651bf55cc399b'
assert meta['manifestSHA']=='9e1a7e15dd296a4e74ef404250de380940b8ab4ce4dc33ec5cd3173466a0a416'
assert [meta[k] for k in ('phase','T','km','v','z','axis_order')]==[0,20,7500,1,0,'gap[y,x]']
fig,axs=plt.subplots(2,2,figsize=(6.0,4.55),sharex=True,sharey=True)
for i,(ax,p) in enumerate(zip(axs.flat,panels)):
    t=p['t']; x=np.array(p['log_x']); y=np.array(p['log_y']); d=np.array(p['gap']); assert d.shape==(9,25) and np.isfinite(d).all() and np.all(np.diff(x)>0) and np.all(np.diff(y)>0)
    def prices(l,anchor,excise): return meta['VAT']*(anchor*np.exp(l+meta['infl']*t)+excise)
    px=prices(x,meta['p0'],meta['EP']); gy=prices(y,meta['g0'],meta['EG']); assert np.allclose(px[[0,-1]],meta['P_LIMIT']) and np.allclose(gy[[0,-1]],meta['G_LIMIT'])
    f=RegularGridInterpolator((y,x),d,bounds_error=True)
    xx=np.linspace(x[0],x[-1],601); yy=np.linspace(y[0],y[-1],301); X,Y=np.meshgrid(xx,yy); D=f(np.stack([Y,X],axis=-1))
    P=prices(xx,meta['p0'],meta['EP']); G=prices(yy,meta['g0'],meta['EG'])
    ax.contourf(P,G,D,levels=[-1e9,0,1e9],colors=[WAIT,INSTALL],antialiased=False)
    if d.min()<0<d.max(): ax.contour(P,G,D,levels=[0],colors=[BLACK],linewidths=.85)
    remaining=f'{20-t} year' + ('s' if 20-t!=1 else '')
    panel(ax,chr(97+i),rf'$t={t}$ ({remaining} left)')
    ax.set_xlim(meta['P_LIMIT']); ax.set_ylim(meta['G_LIMIT']); ax.set_xticks([1,1.4,1.8,2.2,2.6]); ax.set_yticks([.6,.7,.8,.9,1]);
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.1f')); ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    if t<19:
        ax.text(1.10,.952,r'Wait',color=BLACK,va='center',fontsize=9)
        ax.text(2.50,.635,r'Install',color=BLACK,ha='right',va='center',fontsize=9)
    else:
        assert d.max()<0
        ax.text(1.8,.815,'Do not install',ha='center',va='center',color=BLACK,fontsize=10)
        ax.text(1.8,.760,'No future entry date',ha='center',va='center',color=BLACK,fontsize=8.5)
fig.supxlabel(r'Petrol retail price $P$ (EUR/litre)',y=.092,fontsize=9.5)
fig.supylabel(r'LPG retail price $G$ (EUR/litre)',x=.025,fontsize=9.5)
legend(fig,[Patch(facecolor=INSTALL,edgecolor='#777777',linewidth=.35,label='Install now'),Patch(facecolor=WAIT,edgecolor='#777777',linewidth=.35,label='Wait / do not install'),Line2D([0],[0],color=BLACK,lw=.85,label='Indifference')])
fig.subplots_adjust(left=.118,right=.982,bottom=.177,top=.94,hspace=.33,wspace=.12)
save(fig,'regions98')
print('All four vector figures regenerated from the archived data.')
