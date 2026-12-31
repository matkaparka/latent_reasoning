"""Additional arithmetic for the manuscript. Only local files are read. No model execution."""
from pathlib import Path
import csv
import numpy as np
from recount import Targets, load_main, digest, verify_archives, ROOT, R, ONE, EXITS

def verify_directions():
    for j in range(8):
        with np.load(ROOT/'data'/f'bq_px_{j}.npz', allow_pickle=False) as d:
            assert digest(ROOT/'contrast.npy') == str(d['directions'][0])
            assert digest(ROOT/'plan_zh.md') == str(d['plan'])
    print('Discovery contrast and original local plan match the recorded hashes.')

def agreement():
    t = Targets()
    grid, single = load_main(t)
    results = []
    for idx in (0,1):
        for arm in ('40_big','48_pos'):
            _,raw,score=grid['C_'+arm]
            other=single['U_'+arm]
            all_rows=raw[idx]
            left=all_rows[:,R,t.u]
            right=other[1][idx]
            scores=score[idx][:,R,t.u]
            scores_u=other[2][idx]
            mode_votes=(all_rows[...,None]==all_rows[...,None,:]).sum(-1).max(-1)
            one=(left==ONE)&(right==ONE)
            def winner(L):
                unique=(L==L.max(-1,keepdims=True)).sum(-1)==1
                return np.where(unique,L.argmax(-1),-1)
            wl,wr=winner(scores),winner(scores_u)
            switch=(wl>=0)&(wr>=0)&(wl!=wr)
            missing=(wl==t.a)&(wr==t.c)
            written=(wl==t.c)&(wr==t.a)
            assert np.all(~(missing|written)|switch)
            record=dict(exit_code=EXITS[idx],arm=arm,n_pairs=int(left.size),
                question_blind_errors=int((8-mode_votes).sum()),
                any_change_over_eight=int((mode_votes<8).sum()),
                different_tokens=int((left!=right).sum()),
                both_one=int(one.sum()),strict_changes_given_ones=int((one&switch).sum()),
                both_missing_given_ones=int((one&missing).sum()),
                both_written_given_ones=int((one&written).sum()))
            results.append(record)
    assert [v['different_tokens'] for v in results]==[693,599,52,233]
    assert results[0]['question_blind_errors']==851 and results[0]['any_change_over_eight']==351
    assert [tuple(list(v.values())[-4:]) for v in results[2:]]==[(716,657,601,0),(527,485,0,484)]
    with (ROOT/'readout_pairs.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print("Exits 2-9. Both 1, strict changes, missing order, written order")
    for record in results[2:]:
        print(record['arm'], *list(record.values())[-4:])

def trained_control():
    with (ROOT/'training.csv').open(encoding='utf-8') as f:
        records=list(csv.DictReader(f))
    assert len(records)==90
    denom=dict(base_whole=1024,copy_answer_old=893,copy_answer_new=893,
               grid_missing=7168,grid_six_missing=43008)
    subsets={}
    for row in records:
        able=min(float(row[k]) for k in ('cal_base','cal_swap'))>=.9
        s=float(row['cal_s'])
        d='D' if able and s>=.8 else 'C' if able and s<=-.8 else 'U'
        assert row['direction']==d
        if d!='U':
            assert row['pass']=='True'
        for lab in [d,'all']:
            subsets.setdefault((row['mode'],lab),[]).append(row)
    assert len({r['seed'] for r in subsets['hit_sham','D']} &
               {r['seed'] for r in subsets['restore','C']})==12
    def total(rows,k):
        counts=np.array([float(y[k])*denom[k] for y in rows])
        np.testing.assert_allclose(counts, np.rint(counts), rtol=0, atol=1e-5)
        return int(np.rint(counts).sum())
    with (ROOT/'training_counts.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['mode','label','n_models','metric','hits','n','percent'])
        for (mode,lab),rows in sorted(subsets.items()):
            for k,n in denom.items():
                hit=total(rows,k)
                writer.writerow([mode,lab,len(rows),k,hit,n*len(rows),round(100*hit/(n*len(rows)),6)])
    assert [total(subsets['restore','C'],k) for k in denom]==[13295,11586,21,92948,549723]
    assert [total(subsets[mode,'all'],'copy_answer_old') for mode in ('hit_sham','hit_mask','restore')]==[1020,6418,15996]
    print('Checked calibration labels and summary counts for all 90 matched runs.')

if __name__=='__main__':
    verify_archives()
    verify_directions()
    agreement()
    trained_control()
