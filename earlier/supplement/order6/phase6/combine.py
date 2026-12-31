"""Validate jobs and combine four mini-batches, no GPU needed."""
import hashlib,json,sys,time
from pathlib import Path
from precheck import digest, KEYS
from design import *
D=Path('patch')
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def write(path,**data):
    temp=path.with_suffix('.part')
    with temp.open('wb') as f:
        if path.suffix=='.npz':np.savez_compressed(f,**data)
        else:f.write(json.dumps(data,indent=1).encode())
    temp.replace(path)
def consolidate():
    import tokenizers
    h=json.loads(Path('inputs.json').read_text())
    for model,layers in BLOCKS.items():
        if not Path('model_'+model+'.ready').exists():continue
        tok=None
        for seed in ip.SEEDS:
            for fam in ip.FAM:
                label=f'{model}_{seed}_{fam}'
                files=[Path(f'work/{label}_{i}.npz') for i in range(0,256,64)]
                out=D/(label+'.npz')
                if out.exists() or not all(f.exists() for f in files):continue
                if tok is None:tok=tokenizers.Tokenizer.from_file('model_'+model+'/tokenizer.json')
                p=ip.Prompt(tok,8,fam,model=model)
                a=ip.data(seed,8,'test')
                ids,tables,aux=all_inputs(p,a,seed)
                assert {k:digest(ids[k]) for k in KEYS}==h[label]
                data={};gpus=[];seconds=[];validated=[]
                for file in files:
                    with np.load(file) as f:
                        gpus.append(int(f['gpu']));seconds.append(float(f['seconds']));validated.append(int(f['validated']))
                        for k in f.files:
                            if k not in ('gpu','seconds','validated'):data.setdefault(k,[]).append(f[k])
                for k,v in data.items():data[k]=np.concatenate(v,axis=-1 if k.endswith('token') else -2)
                assert validated==[int(seed==0 and fam=='num'),0,0,0]
                write(out,**data,**aux,dataset=ip.fingerprint(a),donors=DONORS,recipients=RECS,
                     bare=p.bare,space=p.space,layers=layers,cross_order=CROSS,diag_donors=DDON,diag_recs=DRECS,tail=p.tail,length=p.length,
                     ids_sha256=[digest(ids[k]) for k in KEYS],table_sha256=[digest(tables[k]) for k in KEYS0],
                     gpus=gpus,seconds=seconds,validated=validated)
                print('saved',label,flush=True)
def main():
    D.mkdir(exist_ok=True)
    while True:
        consolidate()
        if len(list(D.glob('*.npz')))==27:
            plan=json.loads(Path('plan.json').read_text())
            assert all(sha(k)==v for k,v in plan['hashes'].items())
            write(Path('complete.json'),shards={str(f):sha(f) for f in sorted(D.glob('*.npz'))},
                  hashes=plan['hashes'],workers=[json.loads(f.read_text()) for f in sorted(Path('meta').glob('*.json'))])
            print('COMPLETE',flush=True)
            return
        if '--once' in sys.argv:return
        time.sleep(9)
if __name__=='__main__':main()
