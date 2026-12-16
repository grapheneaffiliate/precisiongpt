"""Generate an isolated copy of the native desktop engine with ID 38 enabled."""
from pathlib import Path
from shutil import copyfile
folder=Path(__file__).resolve().parent
source=folder.parent/'fast'/'native'
out=folder/'offline'/'native'
out.mkdir(parents=True,exist_ok=True)
for file in source.iterdir():
    if file.suffix in ('.hpp','.cpp','.sh','.txt'):copyfile(file,out/file.name)
assert (source/'levelkern.hpp').read_bytes()==(folder.parent/'levels'/'levelkern.hpp').read_bytes()
copyfile(folder/'patterns.hpp',out/'patterns.hpp')
(out/'packed.hpp').write_text((folder/'packed.hpp').read_text().replace('../levels/levelkern.hpp','levelkern.hpp'))
r=(source/'runtime.hpp').read_text()
def patch(a,b):
    global r
    assert r.count(a)==1
    r=r.replace(a,b)
patch('#include "rowheader.hpp"','#include "rowheader.hpp"\n#include "packed.hpp"')
patch('case 35:case 36:case 37:', 'case 35:case 36:case 37:case 38:')
patch('            if(codec==35)need(','''            if(codec==38){
                need(k%32==0 && stride==size_t(k/32)*18,"Invalid masked stride");
                for(size_t h=0;h<n;h+=18)need(packed[h]!=0,"Invalid masked scale");
            }
            if(codec==35)need(''')
patch('        if(codec==36||codec==37){','''        if(codec==38){
            const auto a=levelq::activate(x.data(),count,k);
            team.run(m,[&](int l,int h){
                for(int j=l;j<h;j++){
                    const auto ptr=packed.data()+size_t(j)*stride;
                    masked::row(ptr,a.data(),count,m,k,bias?bias[j]:0.f,out.data()+j);
                }
            });
            return;
        }
        if(codec==36||codec==37){''')
(out/'runtime.hpp').write_text(r)
print('Desktop sources in field/offline/native')
