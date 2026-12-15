"""Render Fig. 3 directly from the paired archive, no subsampling."""
from pathlib import Path
import matplotlib as mpl, numpy as np,pandas as pd
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
mpl.rcParams.update({'pdf.fonttype':42,'font.size':8.5,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'xtick.major.width':.6,'ytick.major.width':.6,'xtick.major.size':2.5,'ytick.major.size':2.5})
d=Path(__file__).resolve().parent
p=d if (d/'contrasts.csv').exists() else d.parents[1]/'results'/'architecture_transfer_20261214'
out=d if p==d else p.parent/d.name/'paper'
z=pd.read_csv(p/'contrasts.csv')
v=z[z.unit=='seed']
assert len(v)==84
w=v[(v.bank=='Hetionet')&(v.block==3)]
assert len(w)==2
j=np.array([w.cp_J.mean(),w.r_J.mean()]);a=np.array([w.cp_truth.mean(),w.r_truth.mean()])
print('example',j,a,j-a)
blue='#1b6287';rust='#b0431f'
fig=plt.figure(figsize=(6.05,2.14))
ax=fig.add_axes([.083,.24,.332,.57])
ax.set_title('(a)  Hetionet, reference 3',fontsize=9,loc='left',pad=24)
ax.barh([1,0],j-a,color='#c6d9e3',height=.54,label='Group')
ax.barh([1,0],a,left=j-a,color=blue,height=.54,label='Alignment')
ax.legend(ncol=2,loc='lower center',bbox_to_anchor=(.49,.98),frameon=False,handlelength=.9,handletextpad=.35,columnspacing=1.3,borderaxespad=0,fontsize=8)
for i,(u,y) in enumerate(zip(j,a)):
    ax.text((u-y)*.5,1-i,format(u-y,'.3f'),ha='center',va='center',color='#102e43',fontsize=8)
    ax.text(u+.01,1-i,format(y,'.3f'),ha='left',va='center',color=blue,fontsize=8)
ax.set(yticks=[0,1],yticklabels=['R','CP'],xlim=(0,.61),ylim=(-.5,1.5),xlabel='Local divergence (bits)')
ax.set_xticks([0,.2,.4,.6])
ax.tick_params(axis='y',length=0)
ax=fig.add_axes([.585,.24,.408,.57])
ax.set_title('(b)  All 84 paired fits',loc='left',pad=24,fontsize=9)
ax.fill_between([-.6,0],0,.188,color='#fff0e5');ax.fill_between([0,.6],0,-.29,color='#fff0e5')
ax.axhline(0,color='#888888',lw=.6);ax.axvline(0,color='#888888',lw=.6)
for yes,c,m,l in [(False,blue,'o','Agree (67)'),(True,rust,'D','Reverse (17)')]:
    y=v[(v.J*v.truth<0)==yes]
    ax.scatter(y.J,y.truth,s=10 if not yes else 13,alpha=.85,edgecolor='white',linewidth=.27,c=c,marker=m,label=l)
ax.legend(ncol=2,loc='lower center',bbox_to_anchor=(.47,.98),frameon=False,handlelength=.85,handletextpad=.25,columnspacing=.85,borderaxespad=0,fontsize=8)
ax.set(xlim=(-.6,.6),ylim=(-.29,.188),xticks=[-.5,0,.5],yticks=[-.2,-.1,0,.1],xlabel=r'CP $-$ R on total $J$ (bits)',ylabel=r'CP $-$ R on $C$ (bits)')
fig.savefig(out/'fig3_reversals.pdf',bbox_inches='tight',pad_inches=0.03,metadata={'Creator':'Matplotlib','CreationDate':None})
