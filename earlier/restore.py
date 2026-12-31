"""Restore losslessly encoded prediction files before the unchanged CPU checks."""
import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import zipfile
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parent
FOLDER = 'compact'
STUDIES = {'fixed':'fixed/data','tied':'tied/data','order6':'order6/phase6/results'}
FILES = tuple(f'patch/{m}_{seed}_{alphabet}.npz'
              for m in ('q27','q4','l8') for seed in range(3)
              for alphabet in ('num','cn','gr'))
ORDER = {'Y_score.npy': (5,3,4,0,2,1), 'Y_token.npy': (4,3,0,2,1),
         'base_score.npy': (4,2,3,0,1), 'null_score.npy': (4,2,3,0,1),
         'diag_score.npy': (5,3,4,0,2,1), 'diag_token.npy': (4,3,0,2,1),
         'T_patch_score.npy': (6,4,5,0,1,3,2),'T_patch_token.npy': (5,4,0,1,3,2),
         'A_patch_score.npy': (5,3,4,0,1,2),'C_patch_score.npy': (5,3,4,0,1,2),
         'A_base_score.npy': (3,1,2,0),'C_base_score.npy': (3,1,2,0),'T_base_score.npy': (3,1,2,0),
         'T_null_score.npy': (4,2,3,0,1)}

def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def unpack(raw):
    n = int.from_bytes(raw[:4], 'little')
    check(0 < n < len(raw)-4, 'invalid packet metadata')
    meta = json.loads(raw[4:4+n])
    offset = 4+n
    pieces = []
    for item in meta['entries']:
        end = offset + item['size']
        part = raw[offset:end]
        order = ORDER.get(item['name'])
        if order is not None:
            shape = item['shape']
            head = item['head']
            x = np.frombuffer(part[head:],dtype='u1').reshape(tuple(shape[i] for i in order))
            if item['name'].startswith(('Y_','T_patch','diag_')):
                x = x.copy()
                x[...,1:] += x[...,:1]  # exact inverse in bytes, modulo 256
            orig = x.transpose(tuple(order.index(i) for i in range(len(order))))
            part = part[:head]+orig.tobytes()
        check(len(part)==item['size'] and sha(part)==item['sha'], 'array mismatch '+item['name'])
        pieces.append(part)
        offset = end
    check(offset==len(raw), 'unexpected packet size')
    return meta,pieces


def build(meta,pieces,mode):
    stream=io.BytesIO()
    for item,data in zip(meta['entries'],pieces):
        stream.write(base64.b64decode(item[mode]))
        if mode=='original':
            z=zlib.compressobj(6,zlib.DEFLATED,-15)
            data=z.compress(data)+z.flush()
        stream.write(data)
    stream.write(base64.b64decode(meta[mode]))
    return stream.getvalue()


def verify(payload,meta,pieces):
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        check(z.namelist()==[i['name'] for i in meta['entries']], 'NPZ member order')
        for info,part in zip(z.infolist(),pieces):
            check(z.read(info)==part, 'NPY bytes '+info.filename)



def metadata(root,kind):
    d=root/FOLDER/kind
    records={}
    for study,sub in STUDIES.items():
        for fn in (study+'/manifest.json',sub+'/complete.json'):
            records[fn]=(d/fn).read_bytes()
        index=json.loads(records[study+'/manifest.json'])
        raw=records[sub+'/complete.json']
        check(index[sub.split('/',1)[1]+'/complete.json']==sha(raw),sub+' record')
        hashes=json.loads(raw)['shards']
        check(set(hashes)==set(FILES),sub+' coverage')
        for f,h in hashes.items():
            check(index[sub.split('/',1)[1]+'/'+f]==h,'inconsistent archive hashes')
    return records


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stored', action='store_true', help='Use uncompressed NPZ containers directly.')
    args=p.parse_args()
    base=ROOT/'supplement'
    refs={k:metadata(ROOT,k) for k in ('original','stored')}
    for sub in STUDIES.values():
        path=sub+'/complete.json'
        docs=[json.loads(refs[k][path]) for k in refs]
        for doc in docs:del doc['shards']
        check(docs[0]==docs[1],sub+' altered run record')
    hashes={k:{sub+'/'+f:h for sub in STUDIES.values()
               for f,h in json.loads(v[sub+'/complete.json'])['shards'].items()} for k,v in refs.items()}
    check(base.resolve().is_relative_to(ROOT),'invalid output')
    for f in list(hashes['original'])+list(refs['original']):
        output=base/f
        check(output.resolve().is_relative_to(base.resolve()),'invalid location')
        if output.exists():
            check(any(sha(output.read_bytes())==hashes[k][f] for k in refs) if f in hashes['original']
                  else any(output.read_bytes()==refs[k][f] for k in refs), 'existing file differs '+f)
    mode='stored' if args.stored else 'original'
    with tempfile.TemporaryDirectory(dir=base) as td:
        temp=Path(td)
        while True:
            count=0
            for f in hashes[mode]:
                meta,pieces=unpack((ROOT/FOLDER/'pack'/Path(f).with_suffix('.pack')).read_bytes())
                raw=build(meta,pieces,mode)
                if mode=='original' and sha(raw)!=hashes[mode][f]:
                    mode='stored'
                    print('Local DEFLATE differs. Switching all prediction shards to stored containers.')
                    break
                check(sha(raw)==hashes[mode][f],f)
                verify(raw,meta,pieces)
                (temp/f).parent.mkdir(parents=True,exist_ok=True)
                (temp/f).write_bytes(raw)
                count+=len(pieces)
            else:break
        for f,raw in refs[mode].items():
            (temp/f).parent.mkdir(exist_ok=True,parents=True)
            (temp/f).write_bytes(raw)
        for f in list(hashes[mode])+list(refs[mode]):
            (base/f).parent.mkdir(exist_ok=True,parents=True)
            os.replace(temp/f,base/f)
    print('Restored',len(hashes[mode]),'NPZ files in',mode,'mode. Verified',count,'NPY digests.')
    print('Continue with python -B verify.py.')


if __name__=='__main__':
    main()
