#!/usr/bin/env python3
"""Pack, inspect or sample a full-support probability vector. NumPy is required.

All three modes can be used without native binaries. --certify requires a local build
of the optional integer verifier in this source directory. Output files
are created exclusively. No downloads, uploads, or model loading.
"""
from pathlib import Path
import argparse,hashlib,json,math,random,sys
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT.parent/'phase'))
sys.path.insert(0,str(ROOT.parent/'orbit'))
import radix,normalized as fixed
import rootgrid
import martingale as draw
from rank import require
import envelope

def encode(p,kind='unbiased',seed=None):
    if kind=='unbiased':
        rng=None if seed is None else random.Random(seed)
        fit=draw.prepare(p)
        return fit.draw(rng)
    if kind=='closest':return radix.encode(p)[0]
    if kind=='adaptive':return rootgrid.encode(p)
    raise ValueError('Use unbiased, adaptive or closest')

def decode(raw):
    if raw[:4]==b'PGR3':return draw.decode(raw)
    if raw[:4]==b'PGR2':return radix.decode(raw)
    if raw[:4]==b'PGR4':return rootgrid.decode(raw)
    raise ValueError('Expected PGR2, PGR3 or PGR4')

def summary(packet,p=None,certify=False):
    q=decode(packet)
    out=dict(format=packet[:4].decode('ascii'),outcomes=len(q),bytes=len(packet),
             sha256=hashlib.sha256(packet).hexdigest(),positive=int((q>0).sum()),
             distinct_binary64=int(np.unique(q).size),top_id=int(q.argmax()))
    if p is not None:
        require(p.shape==q.shape,'Vocabulary mismatch')
        out.update(forward_kl_nats=fixed.loss(p,q),reverse_kl_nats=fixed.loss(q,p),
                   top_preserved=bool(p.argmax()==q.argmax()))
        if certify:
            if not (ROOT/'optimizer.so').is_file():
                raise ValueError('Run bash norm/build.sh first on Linux for --certify')
            import palette,audit
            if packet[:4]==b'PGR3':
                from study import check_draw,lower
                cap,_=check_draw(p,packet)
                order=np.argsort(-p,kind='stable')
                proposal=palette.oracle(palette.target(p)[1])
                bound,probes=lower(p[order],proposal['price56'])
                upper=draw.ceildiv(cap.numerator*audit.L,cap.denominator)
                out['verification']=dict(scope='Every draw at this PGR3 layout for this input',
                    palette_256_lower=bound/audit.L,candidate_upper=upper/audit.L,
                    strict=bool(upper<bound),probes=probes)
            else:
                claim=palette.certify(p,q)
                proof=audit.check(p,q,256,claim['price56'])
                require(proof['margin48']>=claim['lower48']-claim['upper48'])
                out['verification']=dict(scope='This decoded '+out['format']+' binary64 vector for this input',
                    palette_256_lower=claim['lower48']/audit.L,
                    candidate_upper=claim['upper48']/audit.L,
                    strict=bool(claim['proof']),probes=proof['probes'])
    return out

def loadp(path):
    p=np.load(path,allow_pickle=False)
    require(isinstance(p,np.ndarray)and p.ndim==1 and p.dtype.kind=='f',
            'Expected a one-dimensional floating .npy array')
    p=np.asarray(p,np.float64)
    require(2048<=len(p)<=1<<20 and np.all(np.isfinite(p))and p.min()>0 and
            p.max()<=1 and abs(math.fsum(p)-1)<1e-10,'Expected positive normalized input')
    return p

def main(args=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    modes={}
    for name,helptext in [('pack','Write one record from a probability vector'),
        ('unpack','Write binary64 probabilities'),('sample','Draw one outcome from a PGR3 record'),
        ('inspect','Inspect a record and optionally compare it to an input'),
        ('demo','Round-trip a reproducible synthetic distribution in memory')]:
        a=modes[name]=sub.add_parser(name,help=helptext)
        if name=='pack':a.add_argument('source',type=Path)
        if name!='demo':a.add_argument('record',type=Path)
        if name=='unpack':a.add_argument('output',type=Path)
        if name=='inspect':a.add_argument('--source',type=Path)
        if name in ('pack','demo'):
            a.add_argument('--mode',choices=['unbiased','closest','adaptive'],default='unbiased')
        if name in ('pack','demo','sample'):a.add_argument('--seed',type=int)
        if name in ('pack','demo','inspect'):a.add_argument('--certify',action='store_true')
    a=parser.parse_args(args)
    if not __debug__:parser.error('Run with Python assertions enabled')
    if a.action in ('demo','pack'):
        if a.action=='demo':
            rng=np.random.default_rng(1771)
            p=rng.permutation(np.arange(1,16385,dtype=np.float64)**-1.12)
            p/=math.fsum(p)
        else:p=loadp(a.source)
        packet=encode(p,a.mode,a.seed)
        out=summary(packet,p,a.certify)
        if a.action=='pack':
            with a.record.open('xb')as f:f.write(packet)
        else:out['input']='synthetic shuffled power law'
    else:
        require(a.record.stat().st_size<=(1<<20)+16,'Record too large')
        packet=a.record.read_bytes()
        if a.action=='inspect':
            if a.certify and not a.source:parser.error('Supply --source with --certify')
            out=summary(packet,loadp(a.source)if a.source else None,a.certify)
        elif a.action=='unpack':
            q=decode(packet)
            with a.output.open('xb')as f:np.save(f,q,allow_pickle=False)
            out=summary(packet)
        else:
            require(packet[:4]==b'PGR3','Exact categorical sampling needs PGR3')
            rng=None if a.seed is None else random.Random(a.seed)
            out=dict(outcome=draw.categorical(packet,rng))
    print(json.dumps(out,allow_nan=False,indent=2))

if __name__=='__main__':
    try:main()
    except (ValueError,OSError,ArithmeticError)as exc:raise SystemExit(str(exc))

