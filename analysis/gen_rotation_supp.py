"""Build the supplement on query rotation from unrounded saved summaries.

Python 3.10+, standard library. From the source directory run
  python -B gen_rotation_supp.py --check
or, with the two archived result sets in a different directory,
  python -B gen_rotation_supp.py --old phase7-replication.zip --new phase8-replication.zip
Each input also accepts the directory containing results/, or results/ itself.
The two replication archives contain the independent prediction-level checks.
"""
import argparse
import csv
import io
import math
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent

def default(n):
    filename = 'phase%d-replication.zip' % n
    for directory in (HERE, Path.cwd(), HERE.parents[1] / ('phase%d' % n)):
        if (directory/filename).is_file():
            return directory/filename
    return HERE.parents[1] / ('phase%d' % n)

def load(root, name, **select):
    path = name + '.csv'
    if root.is_file():
        with ZipFile(root) as src:
            text = src.read('results/' + path).decode('utf-8-sig')
    else:
        root = root/'results' if (root/'results').is_dir() else root
        text = (root/path).read_text(encoding='utf-8-sig')
    rows = [r for r in csv.DictReader(io.StringIO(text))
            if all(r[col]==value for col,value in select.items())]
    assert rows,(root,name,select)
    return rows

def index(rows, *cols):
    out = {tuple(row[c] for c in cols):row for row in rows}
    assert len(out)==len(rows), cols
    return out

def num(x):
    x = float(x)
    assert math.isfinite(x)
    return ('$-$' if x<=-0.005 else '') + f'{abs(x):.2f}'

def ci(r, adjust=False, fields=None):
    keys = fields or ('mean', 'lo_bonf' if adjust else 'lo', 'hi_bonf' if adjust else 'hi')
    mid,a,b = [float(r[k]) for k in keys]
    assert a<=mid<=b
    return f'{num(mid)} [{num(a)}, {num(b)}]'

def equal(a,b):
    assert abs(float(a)-float(b))<1e-7,(a,b)

def build(old,new):
    raw = [load(p,'effects7',donor='six',edit='novel',family='pooled',sample='all')
           for p in (old,new)]
    comp = [index(r,'model','contrast','measure') for r in raw]
    single = [index(load(p,'six7',edit='novel',sample='all'),'model','cell','family')
              for p in (old,new)]
    replication = index(load(new,'replication'),'model','contrast')
    assert len(replication)==21
    matrices=index(load(new,'matrix8'),'model','cell','receiver','edit','group','sample')
    effects=index(load(new,'effects8',edit='novel',group='pooled',sample='all'),
                  'model','cell','receiver','measure')
    headline=index(load(new,'primary8'),'model','cell','receiver')
    assert len(headline)==12
    def matrix(m,c,p='M',g='pooled',e='novel',s='all'):
        return matrices[m,c,p,e,g,s]
    def eff(m,c,p='M',k='K_pp'):
        return effects[m,c,p,k]
    joint=index(load(new,'within8',edit='novel'),'model','cell','receiver','group','event')
    rates=index(load(new,'overview8',edit='novel',sample='all',group='pooled'),
                'model','cell','receiver','query')
    def rate(m,c,p,key):
        return mean(float(rates[m,c,p,q][key]) for q in 'xmz')
    align=[index(load(a,'position_ci7',donor='tie',edit='novel',family='pooled',cell='sQP'),
                 'model','sample','metric') for a in (old,new)]
    models={'q27':'Qwen 27B','q4':'Qwen 4B','l8':'Llama 8B'}
    order=('QP','PQ')
    rows=[(m,c) for m in models for c in order]
    panels=['F','M']
    full=[(m,c,p) for m,c in rows for p in panels]
    lang=('num','cn','gr')
    batches=('seed0','seed1','seed2')
    for m,c,p in full:
        r=matrix(m,c,p)
        assert (r['programs'],r['units'],r['groups'],r['n_per_coordinate'])==('144','432','18','3456')
        assert r['all_rows_strict']=='1'
        assert all(matrix(m,c,p,k)['all_rows_strict']=='1' for k in lang if c=='QP')
        t=headline[m,c,p]
        assert t['comparisons']=='6' and t['draws']=='10000'
        equal(r['K_pp'],t['mean'])
        equal(r['K_pp'],(float(r['Dmm_pp'])-float(r['Dmz_pp'])+
                         float(r['Dzz_pp'])-float(r['Dzm_pp']))/2)
        equal(r['diag_pp'],rate(m,c,p,'target_pct')-rate(m,c,p,'opposite_pct'))
        for q in 'xmz':
            equal(r['D'+q+q+'_pp'],rates[m,c,p,q]['X_pp'])
        if p=='M':
            equal(r['Cx_pp'],replication[m,c]['new_pp'])
            for j in 'xmz':
                equal(r['Dx'+j+'_pp'],comp[1][m,c,'D'+j+'_pp']['mean'])
        for k in (lang,batches):
            equal(r['K_pp'],mean(float(matrix(m,c,p,g)['K_pp']) for g in k))
        for j in (0,1):
            val=comp[j][m,c,'C_pp']
            assert val['comparisons']=='6'
            equal(val['mean'],replication[m,c][('old_pp','new_pp')[j]])
            equal(val['mean'],mean(float(single[j][m,c,g]['C_pp']) for g in batches))
    out=[]
    def write(t):
        out.append(t.strip())
    def table(label,caption,columns,header,lines,split=0,size='footnotesize'):
        assert lines and all(len(r)==len(columns) for r in lines),label
        write(r'\begin{table}[!htbp]'+'\n'+r'\centering'+'\\'+size+'\n'+r'\caption{'+caption+'}'+
              '\n'+r'\label{rot:'+label+'}\n'+r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}'+columns+
              r'@{}}'+'\n'+r'\toprule'+'\n'+header.strip()+r'\\'+'\n'+r'\midrule')
        for j,line in enumerate(lines):
            if j and split and j%split==0:write(r'\midrule')
            write(' & '.join(line)+r'\\')
        write(r'''\bottomrule
\end{tabular*}
\end{table}''')
    def page(title):
        write(r'\FloatBarrier'+'\n'+r'\clearpage'+'\n'+r'\subsection{'+title+'}')
    def label(m,c,p):
        return [models[m] if c=='QP' and p=='F' else '', c if p=='F' else '',p]
    def pair(m,c):
        return [models[m] if c=='QP' else '',c]
    write(r"""
\section{Query rotation with six fixed donor tables}
\label{app:rotation}
\subsection{What stays fixed when the query changes?}

Each of 144 new programs supplies six donors. In the order $(x,m,z)$, their assignments are $ttw,twt,wtt,tww,wtw,wwt$. All six share the same exit table and eight stipulated answers. In particular, both candidate rooms $t,w$ lead to digit $a$ in the donor. The question asks about one package $i\in\{x,m,z\}$. For a given donor, changing $i$ alters one token in the question. We rerun the donor for each question and reuse its resulting suffix across the recipient edits. Keeping the tables fixed across questions does not keep this suffix fixed.

\lead{Two recipient designs.}
The fixed recipient (F) assigns all three packages to the original room $r$ of $x$. Within an edit condition, the question token is the only change in either prompt across queries. The matched recipient (M) instead swaps the entries of $x$ and $i$ in the original package permutation. This retains a one-to-one map but allows the recipient table to vary. Both designs keep $q(r)=a$. We edit $t,w$ or a third room $o$, never $r$. The ten recipient conditions comprise the unedited prompt and three rows crossed with two unused digits and one existing digit. The inserted digit always differs from $a$.

\lead{Scoring a single change.}
Each edge changes one package $k$ from $t$ to $w$ and leaves the other two assigned to different candidate rooms. The two possible arrangements give two edges per $k$. At each endpoint the matching edit follows the room assigned to $k$, even when $k\ne i$. The opposite edit changes the other candidate to the same digit. $D_{ik}$ is the mean matching minus opposite win rate in percentage points (pp). A win requires the inserted digit to be the full-vocabulary winner. Each rate uses $432\times 2\times 2\times 2=3{,}456$ scored conditions (renderings, edges, endpoints, unused digits). Endpoints recur across edges. The contrast
\[
 K=\tfrac12[(D_{mm}-D_{mz})+(D_{zz}-D_{zm})]
\]
excludes $x$ and cancels additive contributions of the question and changed coordinate. It need not be positive for each rendering even if its mean is positive.
""")
    table('primary',r'\textbf{Query rotation on new programs.} The two panels use separate six-comparison families for $K$. M was the prespecified primary test and F the fixed-table validation. M minus F uses a paired, pointwise 95\% interval. $QP$ presents exits first and $PQ$ presents packages first. All columns are in pp.',
          'llrrr',r'Model & Order & $K$ fixed [adj. 95\% CI] & $K$ matched [adj. 95\% CI] & M minus F [95\% CI]',
          [pair(m,c)+[ci(headline[m,c,p],True) for p in panels]+[ci(eff(m,'M_'+c+'-F_'+c,'M-F'))] for m,c in rows],2)
    write(r"""\FloatBarrier
The panels in \tref{rot:primary} share donors and programs. In $QP$, the paired difference in $K$ is smaller than 0.3~pp for every checkpoint. In $PQ$, fixing the recipient increases $K$ in all three models.""")
    page('Independent replication of the original query')
    write(r"""
Both cohorts used the first 48 test programs per batch. Only the earlier cohort reused programs. The new seeds (38164019, 38164061, 38164103) gave disjoint table pairs before and after exit recoding. We kept blocks 51, 24 and 16 in Qwen 27B, Qwen 4B and Llama 8B, respectively. In M the recipient for $x$ is unchanged, so $C=D_{xx}-(D_{xm}+D_{xz})/2$ replicates the original comparison.

Each of 10,000 bootstrap replicates resampled six groups of eight per seed, keeping all conditions and alphabets together. Resampling was independent across cohorts. We used percentile intervals, with Bonferroni tail areas $0.025/J$ for an adjusted family of size $J$. Extreme quantiles are approximate with 18 groups per cohort. Tables~\ref{rot:replication}--\ref{rot:batches} give $C$, its components and individual batches.
""")
    def rc(m,c):
        r=replication[m,c]
        return pair(m,c)+[ci(comp[j][m,c,'C_pp'],True) for j in (0,1)]+[
            ci(r,fields=('delta_pp','delta_lo_pointwise','delta_hi_pointwise'))]
    table('replication',r'\textbf{Excess effect for the original query.} Each cohort adjusts six $C$ estimates together. Changes have pointwise 95\% intervals. Overlap with zero does not establish equivalence.',
          'llrrr',r'Model & Order & Earlier $C$ [adj. 95\% CI] & New $C$ [adj. 95\% CI] & New minus earlier', [rc(m,c) for m,c in rows],2)
    table('components',r'\textbf{The three components of $C$ (pp).} Pointwise 95\% intervals in earlier (E) and new (N) cohorts. Negative off-diagonal effects raise $C$ above $D_{xx}$ in Llama $QP$ and Qwen 4B $PQ$.',
          'lllrrr',r'Model & Order & Set & $D_{xx}$ [95\% CI] & $D_{xm}$ [95\% CI] & $D_{xz}$ [95\% CI]',
          [[models[m] if c=='QP' and j==0 else '',c if j==0 else '',('E','N')[j]]+
           [ci(comp[j][m,c,'D'+q+'_pp']) for q in 'xmz'] for m,c in rows for j in (0,1)],4)
    table('batches',r'\textbf{Between-batch variation in $C$ (pp).} Batches of 48 are independent across cohorts.',
          'llrrrrrr',r'Model & Order & Earlier 1 & Earlier 2 & Earlier 3 & New 1 & New 2 & New 3',
          [pair(m,c)+[num(single[j][m,c,g]['C_pp']) for j in (0,1) for g in batches] for m,c in rows],2)
    page('Which row is most sensitive on the same input?')
    write(r"""
A fixed preference for one package could make the original $x$ comparison large. With questions rotated, the largest mean effect occurs at the queried coordinate for all three queries in both panels and both orders (\tref{rot:matrix}). This ranking alone conceals substantial variation in how often the same program displays the pattern.
""")
    def matrows():
        lines=[]
        for m,c,p in full:
            r=matrix(m,c,p)
            lines.append(label(m,c,p)+[num(r['D'+q+j+'_pp']) for q in 'xmz' for j in 'xmz']+[num(r['diag_off_pp'])])
        return lines
    table('matrix',r'\textbf{All query-by-coordinate effects on the new cohort.} Columns $x,m,z$ give the changed donor coordinate. The last column subtracts the mean of the six off-diagonal entries from the mean of the three diagonal entries. All entries are in pp.',
          'lll'+'r'*10,r"""& & & \multicolumn{3}{c}{Ask $x$} & \multicolumn{3}{c}{Ask $m$} & \multicolumn{3}{c}{Ask $z$} & \\
\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(lr){10-12}
Model & Order & Panel & $x$ & $m$ & $z$ & $x$ & $m$ & $z$ & $x$ & $m$ & $z$ & Gap""",matrows(),4)
    write(r"""\FloatBarrier
For each program and alphabet, we recomputed the matrix before averaging across renderings. A query passes when its diagonal entry strictly exceeds the other two entries in its row. Ties fail. Passing all three queries requires the winning coordinate to move twice in the same set of prompts. The stricter nine-query check also requires this behavior in the other two alphabets for that program. The checks in \tref{rot:within} assess the consistency of the response to editing. They do not count correct task answers.
""")
    def checks(m,c,p):
        def w(name,group='pooled'):
            r=joint[m,c,p,group,name]
            assert int(r['denominator'])==(144 if group=='logical' else 432)
            equal(100*int(r['count'])/int(r['denominator']),r['pct'])
            return r
        tri=w('all_three')
        return label(m,c,p)+[w('row_'+q)['count'] for q in 'xmz']+[
            tri['count'],ci(tri,fields=('pct','low','high')),w('all_three_every_alphabet','logical')['count']]
    table('within',r'\textbf{Strict within-rendering comparisons.} Single-query and three-query counts use 432 renderings. The percentage for all three has a pointwise 95\% interval from the grouped bootstrap. The last column counts logical programs passing all nine comparisons out of 144.',
          'lllrrrrrr',r'Model & Order & Panel & $x$ & $m$ & $z$ & All three & All three (\%) [95\% CI] & All nine',
          [checks(m,c,p) for m,c,p in full],4)
    write(r"""\FloatBarrier
With packages first, at most one program per checkpoint in the fixed panel passes the nine-query check. All three checkpoints show a large change in the proportion passing when exits appear first. The nine-query criterion tests robustness to symbol choice under a common grammar, table size and output format.""")
    page('Absolute responses and unpatched predictions')
    write(r"""
A positive difference could reflect more hits at the matching row or fewer at the opposite row. We separate the diagonal rates in \tref{rot:rates}, where the changed package is the one being queried. In a diagonal comparison, the matching room follows the queried assignment. It has the same meaning across the two arrangements of the other packages.
""")
    def response(m,c,p):
        return label(m,c,p)+[num(rate(m,c,p,k)) for k in ('target_pct','opposite_pct','off_pct',
          'old_hit_pct','base_new_pct','base_receiver_pct','base_edited_pct')]
    table('rates',r'\textbf{Win rates and recipient baselines (\%).} Match, Opp.\ and Other give the inserted digit winning after editing the matching, opposite or unrelated row, averaged over the three queries (10,368 scored conditions per column). Old gives wins for the original matching exit before editing (5,184 conditions). Without transfer, Clean gives answer accuracy before editing (1,296). New and Edited give inserted-digit wins and accuracy after editing (7,776 each).',
          'lll'+'r'*7,r"""& & & \multicolumn{4}{c}{With transplant} & \multicolumn{3}{c}{Recipient alone}\\
\cmidrule(lr){4-7}\cmidrule(lr){8-10}
Model & Order & Panel & Match & Opp. & Other & Old & New & Clean & Edited""",
          [response(m,c,p) for m,c,p in full],4)
    write(r"""\FloatBarrier
All donors have the same correct answer for the three queries. This constraint allows differences in the model's own intact outputs. For each query, we compare unpatched donors at the two endpoints of each edge (\tref{rot:donor}). We normalize logits over the ten bare digit tokens and compute total variation as half the sum of the ten absolute probability differences. This conditional comparison excludes all other vocabulary items. We also compare the logit of the correct digit relative to the highest-scoring alternative digit.
""")
    def donor(m,c):
        a=[]
        for k in ['accuracy_pct','equal_winner_pct','both_correct_pct','outside_digits_pct',
                  'tv_pct','abs_truth_probability_gap_pp','abs_margin_gap']:
            v=[rate(m,c,p,'donor_'+k) for p in panels]
            equal(*v)
            a.append(num(v[0]))
        return pair(m,c)+a
    table('donor',r'\textbf{Unpatched six-donor predictions.} Accuracy, identical winners, both endpoints correct and non-digit winners are full-vocabulary percentages. TV is conditional total variation times 100. The final columns give the mean absolute difference in conditional probability of $a$ (pp) and in its margin (logit units). Each row averages $432\times3\times6$ edge comparisons across queries. Each donor occurs on two edges. The two panels share the same donors.',
          'llrrrrrrr',r'Model & Order & Accuracy & Same & Both & Non-digit & TV & $|\Delta P(a)|$ & $|\Delta\text{margin}|$',
          [donor(m,c) for m,c in rows],2)
    write(r"""\FloatBarrier
The unpatched donors in Qwen 4B show the largest distributional differences with exits first. The shared rule and stipulated answers constrain the task, while the digit probabilities and margins describe observed predictions. Neither constraint fixes all answer-related information in a hidden state.""")
    page('Robustness to symbols, batches and scoring rules')
    write(r"""
Every model sees every program in all three alphabets (\tref{rot:sensitivity}). Each run uses the same mapping, display order, query identity and replacement digits across alphabets. Batch estimates average over 48 programs and their three renderings. The package label at $x$ balances within each group of eight. The other two roles follow the original random assignment without further selection.
""")
    table('sensitivity',r'\textbf{Rotation effect $K$ by room alphabet and by seed (pp).} Digits, Chinese numerals and Greek letters use 144 programs each. The three rightmost columns follow the new seeds in order. Positive values in a column describe averages within that subset.',
          'lllrrrrrr',r'Model & Order & Panel & Digits & Chinese & Greek & Batch 1 & Batch 2 & Batch 3',
          [label(m,c,p)+[num(matrix(m,c,p,g)['K_pp']) for g in lang+batches] for m,c,p in full],4)
    write(r"""\FloatBarrier
We also evaluate the same contrast using the inserted digit's logit minus the logit of $a$ in place of the binary outcome (\tref{rot:scores}). This detects differences in scores before taking an argmax. A separate control substitutes one digit already present at another exit. Each rate then has 1,728 scored conditions per coordinate, half the number in the unused-digit analysis.

For the unpatched-success subset we retain only renderings on which the six donors, unedited recipient and six unused-digit recipient edits all yield the correct unpatched answer across both orders and all queries. These $13\times 2\times 3=78$ checks select a common subset within each model and panel. The two panels can select different subsets. No such filtering enters the primary estimates.
""")
    def alt(m,c,p):
        clean=matrix(m,c,p,s='core_clean')
        main=matrix(m,c,p)
        diff=eff(m,c,p,'K_logit')
        equal(main['K_logit'],diff['mean'])
        return label(m,c,p)+[num(main['K_pp']),ci(diff),num(matrix(m,c,p,e='duplicate')['K_pp']),
                                clean['units'],num(clean['K_pp'])]
    table('scores',r'\textbf{Alternative measurements.} Full, Repeat and Subset report $K$ in pp for all unused-digit trials, existing-digit trials and the unpatched-success subset of $n$ renderings. The margin contrast is in logit units, with a pointwise 95\% interval. The subset is descriptive.',
         'lllrrrrr',r'Model & Order & Panel & Full & Margin [95\% CI] & Repeat & $n$ & Subset',
         [alt(m,c,p) for m,c,p in full],4)
    write(r"""\FloatBarrier
The exits-first pattern persists in the common-success subset, including Qwen 4B despite its smaller retained sample. Similar winners do not imply similar margins. The score comparison retains every rendering and avoids using agreement to define the sample.""")
    page('Display order and intervention scope for the six donors')
    write(r"""
The display controls in Tables~\ref{rot:orders} and~\ref{rot:orderdiff} use the six donors with the matched recipient (M). They extend the rotation analysis beyond the two layouts available with the fixed recipient. In $sPQ$ and $sQP$, only the recipient's exit sentences are randomly reordered. Each program has one independently drawn permutation, including any chance position matches. Within a layout name, $F$ denotes a neutral passage the same token length as the package span. Both prompts contain this passage. An arrow separates donor and recipient orders when they differ.
""")
    layouts=('QP','sQP','FQP','QPF','PQ','sPQ','PQF','FPQ','PQtoQP','QPtoPQ')
    table('orders',r'\textbf{Rotation across displays.} All entries are $K$ in pp. Mixed orders keep the two prompts the same length. All three queries were run in each layout. Only $m,z$ enter $K$.',
          'l'+'r'*10,r'Model & $QP$ & $sQP$ & $FQP$ & $QPF$ & $PQ$ & $sPQ$ & $PQF$ & $FPQ$ & $PQ\to QP$ & $QP\to PQ$',
          [[models[m]]+[num(matrix(m,c)['K_pp']) for c in layouts] for m in models])
    order_tests=('QP-PQ','sQP-QP','sPQ-PQ','FQP-PQF','QPF-FQP','PQF-FPQ')
    def diff(key):
        a,b=key.split('-')
        return '$'+a+'$ minus $'+b+'$'
    table('orderdiff',r'\textbf{Paired differences in $K$ (pp).} These intervals for six-donor rotation are pointwise. The adjusted order comparisons for the original donor pair use a different outcome (\tref{rot:pair}).',
          'lrrr',r'Difference & Qwen 27B [95\% CI] & Qwen 4B [95\% CI] & Llama 8B [95\% CI]',
          [[diff(k)]+[ci(eff(m,k)) for m in models] for k in order_tests])
    write(r"""\FloatBarrier
$FQP$ and $PQF$ place the exit table and question at identical positions. They change the position of the package table, the preceding context and which table can condition on the other. The comparison addresses distance to the exits alone.

To vary the recipient prefix we combine edited and unedited states at the chosen boundary (\tref{rot:sites}). Retaining only the edited exit span leaves the rest of the prefix unedited. Restoring the exit span does the reverse. In $PQ$ the edit cannot affect the preceding package span. In $QP$ the package states may already reflect the edit. Later blocks can still mix information across spans.
""")
    sitecols=('', '_keepQ','_restoreQ','_last','_rest','_next')
    table('sites',r'\textbf{Exploratory interventions in M.} All values are $K$ in pp. The first three conditions use the full donor suffix. Final and Rest transfer the final position alone or the suffix except that position, with the remainder supplied by the edited recipient. Next transfers the full suffix one block later.',
          'llrrrrrr',r'Model & Order & Full & Only $Q$ edited & $Q$ restored & Final & Rest & Next',
          [pair(m,c)+[num(matrix(m,c+k)['K_pp']) for k in sitecols] for m,c in rows],2)
    write(r"""\FloatBarrier
At the next block both Qwen models show much smaller $QP$ contrasts, whereas Llama retains a large contrast. A value near zero refers to a difference of effects. It does not imply an absence of individual hits. These comparisons assess availability at the specified boundaries. They cannot establish that the intact model normally uses a particular span or that another site would give the same ordering.""")
    page('Replication of the two-donor controls and the position analysis')
    write(r"""
The original shared-rule pair exchanges two assignments and keeps the question at $x$. Its contrast $X$ subtracts the replacement win rate at the opposite candidate from that at the matching candidate. It uses $432\times2\times2=1{,}728$ oriented trials per edit type. The new cohort repeats the original 15-comparison family (\tref{rot:pair}). These tests do not rotate the question.
""")
    def pairdiff(m,k):
        r=replication[m,k]
        assert r['measure']=='X_pp' and r['comparisons']=='15'
        return ci(r,fields=('new_pp','new_lo_bonf','new_hi_bonf'))
    table('pair',r'\textbf{Two-donor display comparisons on the new cohort.} Paired differences in $X$ (pp) with simultaneous 95\% intervals across five contrasts and three checkpoints.',
          'lrrr',r'Difference & Qwen 27B & Qwen 4B & Llama 8B',
          [[diff(k)]+[pairdiff(m,k) for m in models] for k in order_tests[1:]])
    write(r"""\FloatBarrier
For each donor orientation, we record whether the matching room stays in its original position under the recipient shuffle (\tref{rot:positions}). For a moved match, we can test the old position directly only if its new occupant is the opposite candidate or the unrelated editable room. On this subset we compare editing the occupant of the old position with editing the matching room. We use the same replacement digit for both edits. Eligibility depends on row locations alone.
""")
    def slots(m,j):
        def read(group,metric):
            return align[j][m,group,metric]
        same=read('same_slot','X_change_pp')
        moved=read('moved','X_change_pp')
        oldslot=read('slot_tested','slot_minus_logical_edit_pp')
        assert [int(a['n']) for a in (same,moved,oldslot)]==[[192,1536,414],[252,1476,402]][j]
        assert int(oldslot['programs'])==(62,61)[j]
        return [models[m] if not j else '', ('Earlier','New')[j],ci(same),ci(moved),ci(oldslot)]
    table('positions',r'\textbf{Two-donor exits-first position comparisons (pp).} The first two columns of estimates give the change in $X$ after shuffling relative to the original order, within orientations where the matching row stayed or moved. The last column gives the difference in insertion rates between editing the old position and the logical match on eligible moves. Intervals are pointwise 95\%.',
          'llrrr',r'Model & Cohort & Stayed & Moved & Old minus logical',
          [slots(m,j) for m in models for j in (0,1)],2)
    write(r"""\FloatBarrier
The earlier cohort contributes 192 retained-position and 1,536 moved-position trials, with 414 eligible moves from 62 programs. The new cohort contributes 252 and 1,476 trials, with 402 eligible moves from 61 programs. These descriptive subgroups may share programs. The loss is larger for moved matches in both cohorts. The reported intervals concern within-subgroup contrasts and do not test a difference between subgroups.

On eligible moves in the new cohort, Qwen 27B and Llama favor the logical row over the old position by this measure. All three earlier intervals include zero. The analysis compares observed moves after random recipient permutations. We did not apply a common permutation to both prompts or assign targeted moves with a matched number of distractor changes. A change in transfer compatibility remains a possible explanation for part of the loss.
""")
    write(r"""\lead{Checks on the new predictions.}
The archive stores 162 raw shards. In the rotation panel 388,800 identity replays reproduce the original tokens and ten digit scores. For the six-donor span controls, a previously computed output could be reused only after exact equality of the recipient prefix states with the same donor suffix. This accounted for 456,192 scored conditions. The first numeric batch used explicit replay throughout. Independent counts from saved predictions reproduce the rotation matrices and all twelve adjusted $K$ intervals. The matched $x$ observations also enter the replication of $C$ and are counted once within each estimand.
\FloatBarrier""")
    return '\n'.join(out)+'\n'

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--old',type=Path,default=default(7))
    cli.add_argument('--new',type=Path,default=default(8))
    cli.add_argument('--output',type=Path,default=HERE/'rotation-supp.tex')
    cli.add_argument('--check',action='store_true')
    args=cli.parse_args()
    result=build(args.old,args.new)
    if args.check:
        if result!=args.output.read_text(encoding='utf-8'):
            raise ValueError('Tables differ from '+str(args.output))
    else:
        args.output.write_text(result,encoding='utf-8',newline='\n')
    print('Verified',result.count(r'\begin{table}'),'tables in',args.output.name)
if __name__=='__main__':
    main()
