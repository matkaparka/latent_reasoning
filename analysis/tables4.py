"""Generate article Tables 3 to 5 from saved prediction summaries and nn4_stats.csv."""
import csv,sys
from pathlib import Path
from tables3 import generate as previous

def generate(root):
    rot,rep=previous(root)
    rot=rot.replace("The two count columns give the number of renderings in which the queried entry uniquely leads in every row of the matrix. Each denominator is 432.","The columns labeled All three count renderings in which the queried entry leads strictly on all three questions under the winner criterion (out of 432).")
    with (Path(__file__).resolve().parent/'nn4_stats.csv').open(encoding='utf8') as f:
        counts={(r['model'],r['order'],r['metric']):r for r in csv.DictReader(f) if r['receiver']=='F'}
    with (root/'edges8.csv').open(encoding='utf8') as f:
        edges=[r for r in csv.DictReader(f) if (r['receiver'],r['edit'],r['group'],r['sample'])==('F','novel','pooled','all') and r['query']==r['coordinate']]
    rows=[r"""\begin{table}[!htbp]\centering\footnotesize
\caption{\textbf{When the queried entry fails to lead.} Fixed tables. Accuracy is the unpatched recipient's accuracy after editing. Match, Opp.\ and Other give replacement win rates after transplant for edits to the queried room, its alternative and an unrelated room. The last four columns count renderings out of 432. Strict, Tie and Rev.\ partition the winner outcomes. The final column counts strict outcomes using the logit margin.}
\label{tab:ties}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrr@{}}
\toprule
& & Unpatched & \multicolumn{3}{c}{Patched wins (\%)} & \multicolumn{3}{c}{Winner contrast} & Margin\\
\cmidrule(lr){3-3}\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(l){10-10}
Model & Order & Acc.\ (\%) & Match & Opp. & Other & Strict & Tie & Rev. & Strict\\
\midrule"""]
    for model,name in [('q27','Qwen 27B'),('q4','Qwen 4B'),('l8','Llama 8B')]:
        if model!='q27':rows.append(r'\addlinespace[3pt]')
        for order in ['QP','PQ']:
            es=[r for r in edges if (r['model'],r['cell'])==(model,order)]
            assert len(es)==6 and all(int(r['units'])==432 for r in es)
            h=counts[model,order,'pp']
            l=counts[model,order,'logit']
            rates=['%.2f'%(sum(float(r[k]) for r in es)/6) for k in ['base_edited_pct','target_pct','opposite_pct','off_pct']]
            nums=[h['strict'],h['tied_no_reversal'],h['any_reversal'],l['strict']]
            assert sum(int(t) for t in nums[:3])==432
            rows.append(' & '.join([name if order=='QP' else '',order]+rates+nums)+r'\\')
    rows.append(r'\bottomrule\end{tabular*}\end{table}')
    return rot,'\n'.join(rows),rep
if __name__=='__main__':print('\n\n'.join(generate(Path(sys.argv[1]))))
