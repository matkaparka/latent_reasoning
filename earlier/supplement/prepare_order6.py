"""Reuse the same 27 archived predictions for the two same-layout cells."""
from pathlib import Path
import hashlib
import json
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE/'order6'
PREVIOUS = HERE/'tied'/'data'
FILES = ['complete.json', *[f'patch/{m}_{i}_{a}.npz' for m in ('q4','q27','l8')
                            for i in range(3) for a in ('cn','num','gr')]]


def main():
    refs=json.loads((ROOT/'manifest.json').read_text(encoding='utf8'))
    for f in FILES:
        key='phase5/results/'+f
        src=PREVIOUS/f
        dst=ROOT/key
        if not dst.resolve().is_relative_to(ROOT) or hashlib.sha256(src.read_bytes()).hexdigest()!=refs[key]:
            raise ValueError('Invalid previous run '+f)
        if dst.exists():
            if hashlib.sha256(dst.read_bytes()).hexdigest()!=refs[key]:
                raise ValueError('Conflicting prediction file. Extract into a fresh directory.')
        else:
            dst.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(src,dst)
    print('Matched both studies to the same 27 archived same-order prediction shards.')


if __name__=='__main__':main()
