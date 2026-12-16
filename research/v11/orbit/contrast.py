"""Two synthetic controls for PGR4 on 4,309 strictly distinct probabilities.

Requires a compiled proposer to generate the small proof files. Replay of
the saved proofs needs NumPy only. The declared reconstruction for this
separate table comparison is the returned binary64 distribution.
"""
from pathlib import Path
from types import SimpleNamespace
import json,sys,math,argparse,tempfile
import numpy as np
import rootgrid
from compare import run as threshold

OUT=Path(__file__).resolve().parent/'data'


def main():
    assert __debug__
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--build',action='store_true')
    args=ap.parse_args()
    z=np.random.default_rng(41771).normal(size=4309)
    rows={}
    for name,x in [('gaussian',z),('clustered',np.round(20*z)/20+z/2000)]:
        p=np.exp(x)/np.exp(x).sum()
        assert len(np.unique(p))==len(x)
        raw=rootgrid.encode(p)
        q=rootgrid.decode(raw)
        dst=OUT/('threshold-'+name+'.npz')
        with tempfile.TemporaryDirectory()as tmp:
            a,b=Path(tmp)/'input.npy',Path(tmp)/'output.npy'
            np.save(a,p);np.save(b,q)
            info=threshold(SimpleNamespace(source=a,reconstruction=b,table=None,
                write=dst if args.build else None,proof=None if args.build else dst))
        rows[name]=dict(**info,bytes=len(raw))
        assert info['proven']
    out=json.dumps(rows,indent=2,allow_nan=False)+'\n'
    if args.build:(OUT/'contrast.json').write_text(out)
    else:
        expected=json.loads((OUT/'contrast.json').read_text())
        for k,v in rows.items():
            for key in ['proven','minimum_levels','n','input_sha256','bytes']:
                assert v[key]==expected[k][key]
    print(out)


if __name__=='__main__':main()

