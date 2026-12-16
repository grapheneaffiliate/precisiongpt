"""Optional check of a quick meter panel against the released CPU program.
Pass the executable, token file, runs.csv and a directory of complete named
model files (including projected.bin and runtime_codes.bin). Run from engine.
On Linux pass WINELOADER as an environment variable for the Windows programs.
"""
import json,os,sys,subprocess,hashlib,csv
from pathlib import Path
from tokenizers import Tokenizer
import numpy as np
from panel import openers,tails,sha
def validate(exe,tokens,inputs,folder):
    cli=Path(exe)
    wname=str(cli).lower().endswith('.exe')
    program=([os.environ['WINELOADER']]if wname and os.name!='nt' else[])+[str(cli)]
    tok=Tokenizer.from_file('inputs/tokenizer.json')
    with open(inputs,newline='')as fp:samples=list(csv.DictReader(fp))
    assert len(samples)==4
    for r in samples:
        j=int(r['request'])
        ids=tok.encode(openers[j]+tails[j%4],add_special_tokens=False).ids[:64]
        prompt=tok.decode(ids)
        path=Path(folder)/(r['model']+'.bin')
        assert sha(path)==r['sha256']
        args=program+['--tokens',tokens]
        check=subprocess.check_output(args+['--encode'],input=prompt.encode()+b'\n')
        assert list(map(int,check.split()))==ids
        out=subprocess.check_output(args+['--model',str(path),'--ids','--fixed','--count','32','--threads','4','--prompt',prompt],stderr=subprocess.DEVNULL)
        v=np.array([int(x)for x in out.split()],dtype='<i4')
        assert len(v)==32 and hashlib.sha256(v.tobytes()).hexdigest()==r['output_sha256']
    print('All four generation digests match',cli.name,flush=True)
if __name__=='__main__':validate(*sys.argv[1:])

