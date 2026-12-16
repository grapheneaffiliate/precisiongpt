"""Public context only. Derived from Aditi Patodiya, arXiv 2611.17605.
The cited two CSVs are distributed by their author under CC BY 4.0.
No measurements of the PrecisionGPT binaries appear in this script.
"""
from pathlib import Path
from decimal import Decimal
import sys,hashlib,csv,io,urllib.request,json
base=Path(__file__).resolve().parent
source='https://huggingface.co/datasets/aditiPatodiya/code-llm-gguf-energy-per-solve/resolve/bf11619fcc8c2db57b15803579fc1fc18e8969eb/'
tasks='per_task_energy.csv'
runs='per_file_summary.csv'
pin={tasks:'cbbfa010e6dcda9a4d872c7650662738ab9fb49a54f07eabd913fc9c8187719c',
     runs:'5c92557ef7391045887c1eaa76952c9b8d465b7ef4160d516457366feedf0632'}
def read(name):
    if len(sys.argv)>1:b=(Path(sys.argv[1])/name).read_bytes()
    else:
        with urllib.request.urlopen(source+name,timeout=45)as f:b=f.read()
    assert hashlib.sha256(b).hexdigest()==pin[name]
    return list(csv.DictReader(io.StringIO(b.decode())))
def totals():
    x=read(tasks);y=read(runs)
    assert len(x)==13008 and len(y)==48
    out={};seen=None
    for tag in ('fp16','q4_K_M'):
        rows=[r for r in x if r['config']=='3b_'+tag]
        ids={(r['dataset'],r['task_id'])for r in rows}
        assert len(ids)==len(rows)==542
        if seen is not None:assert ids==seen
        seen=ids
        group=[r for r in y if r['quant']==tag and float(r['size_b'])==3.]
        assert len(group)==2 and sum(int(v['n_tasks'])for v in group)==542
        assert all(r['complete']=='True'for r in group)
        e=sum(Decimal(a['marginal_rail_j_count_rule'])for a in rows)
        assert abs(e-sum(Decimal(a['energy_j_marginal'])for a in group))<Decimal('.11')
        n=sum(int(a['out_tokens_total'])for a in group)
        out[tag]=dict(tasks=542,solved=sum(int(a['solved_serial'])for a in rows),marginal_joule=str(e),
                      output_tokens=n,j_per_output_token=float(e/n))
    return dict(source=source,inputs=pin,context='Apple M2, Qwen2.5-Coder-Instruct 3B, public request energy above idle. CPU, GPU and memory rails. No phase separation.',
                models=out,reduction=1-out['q4_K_M']['j_per_output_token']/out['fp16']['j_per_output_token'])
if __name__=='__main__':
    x=totals()
    (base/'context.json').write_text(json.dumps(x,indent=2)+'\n')
    print(x['models'],x['reduction'])

