"""Independent full enumeration of the exported 12-variable example.
No optimization package, no floating-point cost and no solver imports.
"""
from pathlib import Path
import json,math
def exhaustive(doc):
    groups=doc['groups']
    labels={g['name']:i for i,g in enumerate(groups)}
    assert len(groups)==12 and len(doc['edges'])==66
    terms=[[]for _ in groups]
    for item in doc['edges']:
        i=labels[item['left']];j=labels[item['right']]
        assert i>j
        terms[i].append((j,item['cost']))
    results=dict(count=0,minimum=None,ties=0,winner=None,runner_up=None)
    def visit(path,total,b):
        i=len(path)
        if b>doc['budget']:return
        if i==len(groups):
            results['count']+=1
            best=results['minimum']
            if best is None or total<best:
                results.update(minimum=total,ties=1,winner=list(path),runner_up=best)
            elif total==best:results['ties']+=1
            elif results['runner_up']is None or results['runner_up']>total:results['runner_up']=total
            return
        for j,w in enumerate(groups[i]['options']):
            delta=w['cost']
            for k,H in terms[i]:delta+=H[j][path[k]]
            visit(path+(j,),total+delta,b+w['bytes'])
    visit((),0,doc['fixed'])
    assert results['count']==3**12
    return results
if __name__=='__main__':
    base=Path(__file__).resolve().parent
    doc=json.loads((base/'gpt2-row.json').read_text())
    result=exhaustive(doc)
    cert=json.loads((base/'gpt2-proof.json').read_text())
    assert result['minimum']==cert['cost']and result['winner']==cert['winner']==doc['provenance']['certified']
    (base/'gpt2-exhaustive.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)

