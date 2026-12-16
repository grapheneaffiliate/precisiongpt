"""Make the self-contained analyzer. Optionally construct a reversible file for the
older compact model using two local complete files from their CPU releases."""
from pathlib import Path
import hashlib,re,sys,json
base=Path(__file__).resolve().parent
def build():
    digests=dict(re.findall(r'\{"(\w+)","([a-f0-9]{64})"\}',(base/'panel.hpp').read_text()))
    assert len(digests)==7
    script=(base/'analysis.js').read_text().replace('__DIGESTS__',json.dumps(digests))
    assert '</script' not in script
    page=(base/'screen.html').read_text().replace('__ANALYSIS__',script)
    (base/'Results.html').write_text(page)
    if len(sys.argv)==3:
        old,new=[Path(v).read_bytes()for v in sys.argv[1:]]
        assert len(old)==len(new)==92422912
        assert hashlib.sha256(old).hexdigest()==digests['projected']
        assert hashlib.sha256(new).hexdigest()==digests['runtime_codes']
        n=len(old)
        combo=(int.from_bytes(old,'little')^int.from_bytes(new,'little')).to_bytes(n,'little')
        f=base/'previous.xor'
        if f.is_file():assert combo==f.read_bytes()
        else:
            with f.open('xb')as target:target.write(combo)
        print('XOR verified',hashlib.sha256(combo).hexdigest())
    elif len(sys.argv)!=1:raise SystemExit('python assemble.py [V1_0_MODEL V1_1_MODEL]')
if __name__=='__main__':build()

