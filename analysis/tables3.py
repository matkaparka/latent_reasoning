"""Numerical tables in the main article. Use the CSVs in the phase8 archive."""
from pathlib import Path
import csv,sys
def generate(root):
    def rows(n):return list(csv.DictReader((root/(n+'.csv')).open(encoding='utf8')))
    mods={'q27':'Qwen 27B','q4':'Qwen 4B','l8':'Llama 8B'}
    a={(r['model'],r['cell'],r['receiver']):r for r in rows('primary8')}
    m={(r['model'],r['cell'],r['receiver']):r for r in rows('matrix8') if r['group']=='pooled' and r['edit']=='novel' and r['sample']=='all'}
    w={(r['model'],r['cell'],r['receiver']):r for r in rows('within8') if r['group']=='pooled' and r['edit']=='novel' and r['event']=='all_three'}
    s={(r['model'],r['contrast'],r['measure']):r for r in rows('effects7') if r['family']=='pooled' and r['donor']=='six' and r['edit']=='novel' and r['sample']=='all'}
    def number(r,k):return ('%.2f'%float(r[k])).replace('-','$-$')
    def ci(r,adj=True):
        tail='_bonf' if adj else ''
        return number(r,'mean')+' ['+number(r,'lo'+tail)+', '+number(r,'hi'+tail)+']'
    rot=[r"""\begin{table}[!htbp]\centering\small
\caption{\textbf{Rotation on 144 new programs.} $K$ in percentage points with simultaneous 95\% intervals, adjusted over six estimates per design. The two count columns give the number of renderings in which the queried entry uniquely leads in every row of the matrix. Each denominator is 432.}
\label{tab:rotation}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrlrl@{}}
\toprule
& & \multicolumn{2}{c}{Fixed tables} & \multicolumn{2}{c}{Matched recipient}\\
\cmidrule(lr){3-4}\cmidrule(l){5-6}
Model & Order & All three & $K$ [adjusted CI] & All three & $K$ [adjusted CI]\\
\midrule"""]
    rep=[r"""\begin{table}[!htbp]\centering\footnotesize
\caption{\textbf{Independent replication with the original query.} Matched recipients, percentage points. The components have pointwise 95\% paired intervals. $C$ has simultaneous 95\% intervals for six comparisons. See \tref{rot:replication} and \tref{rot:batches} for the preceding sample and individual batches.}
\label{tab:repeat}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llllll@{}}
\toprule
Model & Order & $D_{xx}$ & $D_{xm}$ & $D_{xz}$ & $C$ [adjusted CI]\\
\midrule"""]
    for b,n in mods.items():
        if b!='q27':
            for t in (rot,rep):t.append(r'\addlinespace[3pt]')
        for c in ('QP','PQ'):
            z=[n if c=='QP' else '', c]
            def add(t,items):t.append(' & '.join(z+items)+r'\\')
            add(rot,[x for v in 'FM' for x in (w[b,c,v]['count'],ci(a[b,c,v]))])
            add(rep,[ci(s[b,c,'D'+k+'_pp'],False) for k in 'xmz']+[ci(s[b,c,'C_pp'])])
            assert abs(float(m[b,c,'M']['Cx_pp'])-float(s[b,c,'C_pp']['mean']))<1e-9
    for t in (rot,rep):t.append(r'\bottomrule\end{tabular*}\end{table}')
    return '\n'.join(rot),'\n'.join(rep)
if __name__=='__main__':
    print('\n\n'.join(generate(Path(sys.argv[1]) if len(sys.argv)>1 else Path('../../phase8/results'))))
