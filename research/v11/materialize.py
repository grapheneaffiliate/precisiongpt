"""Restore another 205,805,888-byte evaluation file from the shared GPT-2 suffix.

Run inside the extracted EqualBytes archive. Only use trusted files. Standard
library on Python 3.11+. Never overwrites a file or downloads anything.
"""
from pathlib import Path
import hashlib,json,sys,shutil
root=Path(__file__).resolve().parent
def digest(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    manifest=json.loads((root/'models.json').read_text())
    files=manifest['files']
    target=sys.argv[1:]
    if not target:
        print('Use python materialize.py mixed stock  or name one or more variants')
        for k,d in files.items():print(k,d['label'])
        return
    base=root/'rows.bin'
    if digest(base)!=files['rows']['sha256']:raise ValueError('Check the base rows.bin download.')
    offset=manifest['suffix_offset']
    if offset!=48264256:raise ValueError('Unexpected common suffix')
    available=set(files)-{'rows'}
    if not set(target)<=available:raise ValueError('Choose among '+', '.join(sorted(available)))
    for name in target:
        record=files[name]
        head=root/'parts'/(name+'.part')
        out=root/(name+'.bin')
        if out.exists():
            if digest(out)!=record['sha256']:raise FileExistsError(out)
            print('Already verified',name);continue
        if head.stat().st_size!=offset or digest(head)!=record['part_sha256']:
            raise ValueError('Invalid prefix for '+name)
        with out.open('xb')as f,head.open('rb')as front,base.open('rb')as back:
            shutil.copyfileobj(front,f,1<<20)
            back.seek(offset);shutil.copyfileobj(back,f,1<<20)
        if out.stat().st_size!=205805888 or digest(out)!=record['sha256']:
            raise ValueError('Output digest failed for '+str(out))
        print('Verified',name,out.stat().st_size,record['sha256'])
if __name__=='__main__':main()

