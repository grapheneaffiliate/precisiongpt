"""Reconstruct complete PrecisionGPT model files from the Models ZIP.

Only --download accesses the network. Existing files are never overwritten.
A local GPT-2 source file, or one of the exact output models other than the
teacher, supplies the common final records. Use Python 3.11 or later.
"""
from pathlib import Path
import argparse, hashlib, json, shutil, struct, tempfile, urllib.request
base=Path(__file__).resolve().parent
source_url='https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/model.safetensors'
source_sha='248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707'
rec=struct.Struct('<40sIIIIQ')
count=148
header=struct.pack('<8sII48x',b'GPT2CPU1',count,1)
boundary=48264256
def digest(path):
    with path.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def get_source(path):
    if path.exists():
        if digest(path)!=source_sha:raise ValueError('Unexpected download file')
        return
    with tempfile.NamedTemporaryFile(dir=base,delete=False)as f:
        temp=Path(f.name)
    try:
        print('Downloading the pinned GPT-2 source, 548,105,171 bytes',flush=True)
        with urllib.request.urlopen(source_url,timeout=180)as r,temp.open('wb')as dest:
            shutil.copyfileobj(r,dest,1<<20)
        if digest(temp)!=source_sha:raise ValueError('Source SHA-256 mismatch')
        with path.open('xb')as dest,temp.open('rb')as f:shutil.copyfileobj(f,dest,1<<20)
    finally:temp.unlink(missing_ok=True)
def q4(x):
    # NumPy translation of the GGML Q4_0 reference. See the included license.
    import numpy as np
    x=x.reshape(-1,32)
    y=x[np.arange(len(x)),np.abs(x).argmax(-1)]
    d=np.where(y==0,np.float32(0),y)/np.float32(-8)
    inv=np.divide(np.float32(1),d,out=np.zeros_like(d),where=d!=0)
    v=np.minimum(np.float32(15),x*inv[:,None]+np.float32(8.5)).astype(np.uint8)
    blob=np.empty((len(x),18),dtype=np.uint8)
    blob[:,:2]=d.astype('<f2').view(np.uint8).reshape(-1,2)
    blob[:,2:]=v[:,:16] | (v[:,16:]<<4)
    return blob.tobytes()
def records(fp,which,out):
    with fp.open('rb')as f:
        n=struct.unpack('<Q',f.read(8))[0]
        t=json.loads(f.read(n))
        keys=sorted(k for k in t if k!='__metadata__'and not k.endswith('.attn.bias'))
        if len(keys)!=count:raise ValueError('Unexpected tensor table')
        if which!='common':out.write(header)
        for k in keys:
            if which=='common' and k.startswith('h.'):continue
            shape=t[k]['shape'];s,e=t[k]['data_offsets']
            if t[k]['dtype']!='F32':raise ValueError(k)
            f.seek(8+n+s);raw=f.read(e-s)
            m=shape[0];width=0 if len(shape)==1 else shape[1];fmt=0
            if k.startswith('h.') and width:
                import numpy as np
                x=np.frombuffer(raw,dtype='<f4').reshape(shape).T.copy()
                m,width=x.shape
                if which=='stock':raw=q4(x);fmt=4
                else:raw=x.tobytes()
            out.write(rec.pack(k.encode(),fmt,m,width,0,len(raw)))
            out.write(raw);out.write(bytes(-len(raw)%64))
def prefix(kind,manifest):
    spec=manifest['models'][kind]
    name=spec.get('base',kind)
    raw=(base/'parts'/(name+'.part')).read_bytes()
    if name!=kind:
        d=(base/'parts'/(kind+'.xor')).read_bytes()
        if len(d)!=len(raw):raise ValueError('Invalid patch')
        raw=(int.from_bytes(raw,'little')^int.from_bytes(d,'little')).to_bytes(len(raw),'little')
    if len(raw)!=boundary or hashlib.sha256(raw).hexdigest()!=spec['prefix']:raise ValueError('Damaged data '+kind)
    return raw
def build(src,kind,manifest,original):
    output=base/(kind+'.bin')
    target=manifest['models'][kind]['sha256']
    if output.exists():
        if digest(output)!=target:raise FileExistsError('Different file already exists '+str(output))
        print('Verified existing',kind);return
    with tempfile.NamedTemporaryFile(dir=base,delete=False)as tmp:p=Path(tmp.name)
    try:
        with p.open('wb')as out:
            if kind in ('stock','teacher'):
                if not original:raise ValueError('Use the original source for stock and teacher')
                records(src,kind,out)
            else:
                out.write(prefix(kind,manifest))
                if original:records(src,'common',out)
                else:
                    with src.open('rb')as f:f.seek(boundary);shutil.copyfileobj(f,out,1<<20)
        if digest(p)!=target:raise ValueError('Output SHA-256 mismatch for '+kind)
        with output.open('xb')as result,p.open('rb')as f:shutil.copyfileobj(f,result,1<<20)
        if digest(output)!=target:raise OSError('Check output storage')
        print('Verified',output.name,output.stat().st_size,'bytes',target,flush=True)
    finally:p.unlink(missing_ok=True)
def main():
    manifest=json.loads((base/'models.json').read_text())
    parser=argparse.ArgumentParser(description=__doc__)
    opt=parser.add_mutually_exclusive_group(required=True)
    opt.add_argument('--source',type=Path,help='Pinned GPT-2 model.safetensors')
    opt.add_argument('--download',action='store_true',help='Fetch and verify GPT-2 from Hugging Face')
    opt.add_argument('--shared',type=Path,help='A verified 205,805,888-byte study file, for compressed variants')
    parser.add_argument('models',nargs='+',choices=tuple(manifest['models']))
    args=parser.parse_args()
    source=args.source or args.shared or base/'model.safetensors'
    if args.download:get_source(source)
    allowed={source_sha}if args.shared is None else {v['sha256']for k,v in manifest['models'].items()if k!='teacher'}
    if digest(source)not in allowed:raise ValueError('Input SHA-256 mismatch')
    for key in args.models:build(source,key,manifest,args.shared is None)
if __name__=='__main__':main()

