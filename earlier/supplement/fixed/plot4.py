"""Plot the two primary estimators and paired uncertainty. CPU only."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
from design import BLOCKS
OUT=Path(__file__).resolve().parent/'results'
LABEL={'q27':'Qwen3.8-27B','q4':'Qwen3-4B','l8':'Llama-3.1-8B-Instruct'}
COLORS=['#2664ac','#b36a14','#08776d']
def load(m):
    def read(path):
        with (OUT/path).open(encoding='utf-8') as f:
            return list(csv.DictReader(f))
    def ci(row):
        return [float(row[k]) for k in ('mean','lo','hi')]
    a={(int(d['layer']),d['scope']):ci(d) for d in read('cycles_ci_'+m+'.csv')
       if d['family']=='pooled' and d['contrast']=='level' and d['measure']=='D'}
    b={(int(d['layer']),d['scope']):ci(d) for d in read('payload_ci_'+m+'.csv')
       if d['subset']=='pooled' and d['contrast']=='level' and d['measure']=='primary_pp'
       and d['donor']=='cycle' and d['mode']=='token'}
    assert len(a)==len(b)==12
    return a,b

def plot(models):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.5,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
                         'axes.labelcolor':'#23384a','ytick.color':'#40566c','xtick.color':'#40566c',
                         'axes.titlecolor':'#173451','axes.titleweight':'bold','pdf.fonttype':42,'ps.fonttype':42})
    fig,panels=plt.subplots(2,len(models),squeeze=False,figsize=(11.1,6.65))
    fig.subplots_adjust(top=.79,bottom=.155,left=.09,right=.98,hspace=.39,wspace=.22)
    fig.text(.038,.94,'Tracking a fixed donor across recipient edits',fontsize=17,weight='bold',color='#142e48')
    fig.text(.038,.895,'768 new programs  /  3 room alphabets  /  both cycle orientations  /  4,608 trials per point',
              color='#42586c',fontsize=10)
    for j,model in enumerate(models):
        x=np.array(BLOCKS[model])
        for i,data in enumerate(load(model)):
            ax=panels[i,j]
            if i==0:ax.set_title(LABEL[model],fontsize=11.7,pad=11)
            ax.set_axisbelow(True)
            ax.grid(axis='y',c='#e4ebf1',lw=.75)
            ax.axvspan(x[1]-.29,x[1]+.29,color='#eaf1f4',zorder=-1)
            ax.axhline(0,c='#8393a5',lw=.9)
            for k,(scope,marker) in enumerate(zip(('last','rest','all'),('o','^','s'))):
                y,low,high=np.array([data[l,scope] for l in x]).T
                ax.errorbar(x+(k-1)*.085,y,yerr=[y-low,high-y],c=COLORS[k],marker=marker,ms=4.5,
                            lw=1.45,elinewidth=1.1,capsize=2,clip_on=False)
            ax.set_xticks(x,[f'L{n}' for n in x])
            ax.tick_params(length=0,pad=5)
            ax.get_xticklabels()[1].set_fontweight('bold')
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.set_xlim(x[0]-.34,x[-1]+.34)
            ax.margins(y=.15)
            if j==0:ax.set_ylabel(('Cycle contrast D (pp)','Strict tracking (pp)')[i],weight='bold',labelpad=9)
    handles=[Line2D([0],[0],color=c,marker=m,lw=1.45,ms=5) for c,m in zip(COLORS,'o^s')]
    fig.legend(handles,['Final position','Preceding positions','Full suffix'],frameon=False,
               loc='upper center',bbox_to_anchor=(.75,.884),ncol=3,fontsize=9.2)
    fig.text(.038,.065,'Shading marks the block fixed in advance. Vertical bars show paired 95% intervals. Each panel uses its own scale.',
              fontsize=9.3,color='#365268')
    fig.text(.038,.031,'Strict tracking requires the original room prediction, then a switch to the new value. The same-value off-target rate is subtracted.',
              fontsize=9.3,color='#365268')
    fig.savefig(OUT/'transfer.png',dpi=165)
    fig.savefig(OUT/'transfer.pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
if __name__=='__main__':plot(list(BLOCKS))
