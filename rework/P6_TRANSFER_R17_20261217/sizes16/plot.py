import csv,numpy as np,matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
with open('R16.csv') as f:rows=list(csv.DictReader(f))
plt.rcParams.update({'font.size':11,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'text.color':'#153044','axes.labelcolor':'#153044','xtick.color':'#31495B','ytick.color':'#31495B'})
fig,axes=plt.subplots(1,2,sharey=True,figsize=(12,6.1))
fig.subplots_adjust(left=.085,right=.978,bottom=.24,top=.74,wspace=.11)
fig.text(.048,.92,'How often does a small gain in Uno C clear the threshold?',weight='bold',size=18)
fig.text(.048,.85,'Fixed predictions   /   Baseline C = 0.60   /   2,000 evaluation cohorts per size   /   10 × 5 folds',size=12)
for ax,delta in zip(axes,[.01,.02]):
    ax.set_title('Population ΔC = +%.2f'%delta,loc='left',fontsize=13,fontweight='bold',pad=10)
    ax.set_xscale('log',base=2)
    ax.set_xlim(48,3800)
    ax.set_ylim(-.02,1.05)
    ax.axhline(.8,ls='--',color='#7d8990',lw=1.2)
    ax.grid(axis='y',alpha=.18)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    for rho,color,marker in [(.95,'#007567','o'),(.5,'#ad461d','s')]:
        t=[r for r in rows if float(r['base'])==.6 and float(r['delta'])==delta and float(r['residual_rho'])==rho]
        x,y,l,u=np.array([[float(r[k]) for r in t] for k in ['n','above_all','above_mc95_low','above_mc95_high']])
        ax.plot(x,y,color=color,marker=marker,lw=2,label='Residual correlation %.2f'%rho,ms=6)
        ax.vlines(x,l,u,color=color,lw=1.5)
    ax.set_xticks(x,[str(int(v)) for v in x])
    ax.set_xlabel('Patients per cohort')
axes[0].set_ylabel('Cohorts above the positive threshold')
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower left',bbox_to_anchor=(.04,.087),ncol=2,frameon=False)
fig.text(.05,.059,'The dashed line marks 80%. Bars show 95% Monte Carlo intervals. Incomplete cohorts remain in the denominator.',size=10)
fig.text(.05,.022,'Thresholds use a separate null bank. Sizes 1,600 and 3,200 were added after review of the initial grid.',size=10)
fig.savefig('R16_sample_size.svg')
fig.savefig('R16_sample_size.png',dpi=170)
