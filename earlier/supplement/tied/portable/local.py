"""Optional local-snapshot inference. Run each checkpoint in a compatible Linux environment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

PORTABLE=Path(__file__).resolve().parent
ROOT=PORTABLE.parent


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(condition,message):
    if not condition:
        raise ValueError(message)


def stage(folder):
    check(folder!=ROOT and ROOT not in folder.parents and folder not in ROOT.parents,
          'Use a dedicated scratch directory separate from the supplement.')
    folder.mkdir(parents=True,exist_ok=True)
    plan=json.loads((PORTABLE/'plan.json').read_text(encoding='utf8'))
    for name,digest in list(plan['hashes'].items())+[('plan.json',sha(PORTABLE/'plan.json'))]:
        check(Path(name).name==name and name not in ('.','..'),name)
        src=(PORTABLE if name in ('precheck.py','plan.json') else ROOT)/name
        dst=folder/name
        check(sha(src)==digest,'bad source digest for '+name)
        if dst.exists():
            check(sha(dst)==digest,'different file in scratch directory: '+name)
        else:
            shutil.copyfile(src,dst)
    for d in ('work','meta','patch'):
        (folder/d).mkdir(exist_ok=True)


def verify_snapshot(folder,name):
    spec='weights.json' if name=='q27' else name+'_manifest.json'
    files=json.loads((folder/spec).read_text(encoding='utf8'))
    if name!='q27':
        files=files['files']
    for row in files:
        item=row['rfilename']
        check(Path(item).name==item,item)
        path=folder/('model_'+name)/item
        size=int(row['size'])
        check(path.is_file() and path.stat().st_size==size,'missing or wrong size: '+item)
        if row.get('lfs'):
            h=hashlib.sha256()
            ref=row['lfs']['sha256']
        else:
            h=hashlib.sha1(f'blob {size}\0'.encode())
            ref=row['blobId']
        with path.open('rb') as src:
            for chunk in iter(lambda:src.read(8*1024*1024),b''):
                h.update(chunk)
        check(h.hexdigest()==ref,'snapshot digest mismatch: '+item)
    print('Snapshot verified for',name,flush=True)


def main():
    if not __debug__ or os.getenv('PYTHONOPTIMIZE'):
        raise RuntimeError('Keep assertions enabled.')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path,help='Separate scratch directory containing model_NAME/')
    parser.add_argument('model',choices=['q27','q4','l8'])
    parser.add_argument('--preflight',action='store_true',help='Check snapshots and tokenized inputs only')
    args=parser.parse_args()
    folder=args.folder.resolve()
    stage(folder)
    verify_snapshot(folder,args.model)
    env=dict(os.environ,HF_HUB_OFFLINE='1',HF_HUB_DISABLE_IMPLICIT_TOKEN='1',
             HF_HUB_DISABLE_TELEMETRY='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
             PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',TRITON_DEFAULT_FP_FUSION='1',
             OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    def run(*args):
        subprocess.run([sys.executable,'-B','-u',*args],check=True,cwd=folder,env=env)
    run('precheck.py',args.model)
    if args.preflight:
        return
    (folder/f'model_{args.model}.ready').touch()
    run('run5.py',args.model,'0')
    run('combine.py','--once')
    check(len(list((folder/'patch').glob(args.model+'_*.npz')))==9,'incomplete checkpoint')


if __name__=='__main__':
    main()
