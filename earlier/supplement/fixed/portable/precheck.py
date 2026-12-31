from pathlib import Path
import sys,json,hashlib
from design import *
KEYS=A_KEYS+C_KEYS+T_KEYS
def digest(t):return hashlib.sha256(np.asarray(t,dtype='<i8').tobytes()).hexdigest()
def tokenizer_path(name):
    return Path('model_'+name,'tokenizer.json')
def build(name):
    import tokenizers
    path=tokenizer_path(name)
    tok=tokenizers.Tokenizer.from_file(str(path))
    hashes={}
    for fam in ip.FAM:
        p=ip.Prompt(tok,8,fam,model=name)
        print(name,fam,p.length,p.tail,p.lengths)
        for seed in ip.SEEDS:
            a=ip.data(seed,8,'test')
            ids,tables,aux=all_inputs(p,a,seed)
            hashes[f"{name}_{seed}_{fam}"]={t:digest(ids[t]) for t in KEYS}
    return hashes
if __name__=='__main__':
    hashes={}
    for name in sys.argv[1:] or BLOCKS:
        hashes.update(build(name))
    dest=Path('inputs.json')
    if dest.exists():
        saved=json.loads(dest.read_text())
        for k,v in hashes.items():assert saved[k]==v,k
    else:
        assert len(hashes)==27
        dest.write_text(json.dumps(hashes,indent=1))
    print('Tokenized input checks passed',len(hashes),sum(map(len,hashes.values()))*256)
