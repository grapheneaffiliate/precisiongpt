from tune import *
def assemble(body,head,name):
    a=model(body);tab=model(head)['wte.weight']
    both={**a,'wte.weight':tab}
    path=out/(name+'.bin')
    size=save(both,path)
    return dict(name=name,body=body,head=head,sha256=sha(path),size=size)
def batch():
    entries=[]
    for k in ('codes','joint'):
        for b in ['runtime','centered','cd']:
            entries.append(assemble(b,'head1.0_'+k,b+'_'+k))
    (out/'combined.json').write_text(json.dumps(entries,indent=2)+'\n')
    val([r['name']for r in entries])
if __name__=='__main__':batch()

