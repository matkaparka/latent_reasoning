from pathlib import Path
import sys,json,hashlib,tokenizers
from design import *
def digest(t):
    return hashlib.sha256(np.asarray(t,dtype='<i8').tobytes()).hexdigest()
def build(path):
    meta=json.loads(Path("weights.json").read_text(encoding="utf8"))
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==next(m['lfs']['sha256'] for m in meta if m['rfilename']=='tokenizer.json')
    tok=tokenizers.Tokenizer.from_file(str(path))
    hashes={}
    for fam in ip.FAM:
        prompt=ip.Prompt(tok,8,fam)
        for seed in ip.SEEDS:
            a=ip.data(seed,8,'test')
            ids,v=inputs(prompt,a,seed)
            hashes[f"{seed}_{fam}"]={t:digest(ids[t]) for t in A_KEYS+C_KEYS}
    return hashes
if __name__=="__main__":
    h=build(sys.argv[1])
    out=Path('inputs.json')
    if out.exists():
        assert h==json.loads(out.read_text())
    else:
        out.write_text(json.dumps(h,indent=2))
    print('Tokenized input checks passed',len(h),sum(map(len,h.values()))*256)
