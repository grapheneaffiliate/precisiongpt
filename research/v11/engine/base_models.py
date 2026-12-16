"""Regenerate the exact archive anchors from the published v1.0.0 choices."""
import json,sys
from pathlib import Path
from choose import Builder
from artifact import sha,save
from export_tokenizer import build
import model as M
def make():
    assert M.THREADS==4
    path=Path('runtime/models')
    path.mkdir(exist_ok=True,parents=True)
    build()
    book=json.loads(Path('results/frozen.json').read_text())['arms']
    b=Builder()
    keys=['teacher','historical']
    if '--compact'in sys.argv:keys+=['projected','matched','coord','compact']
    for k in keys:
        p=path/(k+'.bin');a=book[k]
        if not p.exists():save(b.build(a['choices']),p)
        digest=sha(p)
        print(k,p.stat().st_size,digest,flush=True)
        if digest!=a['sha256']or p.stat().st_size!=a['bytes']:
            raise ValueError('Base hash differs. Record your environment and keep the archive intact.')
if __name__=='__main__':make()

