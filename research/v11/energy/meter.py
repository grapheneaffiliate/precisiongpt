"""Optional gross CPU-package measurements on a dedicated Linux host.

From the engine directory of a fully reproduced study. Pin to exactly four
physical cores on the measured package BEFORE Python starts, e.g. taskset -c.
This is the packed PyTorch research path, not a CLI timing wrapper. It never
reads or estimates any other power domain. No privileged operations.
"""
from pathlib import Path
import argparse,os,time,sys,json,csv,hashlib
root=Path(__file__).resolve().parent.parent
def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--energy-uj',type=Path,required=True,help='Readable Linux powercap package energy_uj')
    p.add_argument('--out',type=Path,required=True,help='New local directory')
    p.add_argument('--pair',choices=['compact','paired','row','row-vs-matrix'],default='compact')
    p.add_argument('--max-package-watts',type=float,required=True,help='Conservative bound to check possible counter wraps')
    opt=p.parse_args()
    field=opt.energy_uj.resolve(strict=True)
    if not field.is_relative_to('/sys')or field.name!='energy_uj':
        p.error('Use a real Linux sysfs powercap package counter.')
    if not 0<opt.max_package_watts<100000:p.error('Invalid package power bound')
    cpu=sorted(os.sched_getaffinity(0))
    if len(cpu)!=4:p.error('Set process CPU affinity to four distinct physical cores on one dedicated package.')
    def topology(i,name):return int(Path(f'/sys/devices/system/cpu/cpu{i}/topology/{name}').read_text())
    packages={topology(i,'physical_package_id')for i in cpu}
    if len(packages)!=1 or len({topology(i,'core_id')for i in cpu})!=4:p.error('Need four physical cores of one package')
    sys.path[:0]=[str(root/'fast'),str(root/'levels'),str(Path.cwd())]
    from measure import Package,host
    from timing import model
    from rowcodec import M,t,load_extension,load,sha
    from paircodec import loadpairs
    assert M.THREADS==4 and set(os.sched_getaffinity(0))==set(cpu)
    counter=Package(field)
    if counter.label!='package-'+str(next(iter(packages))):p.error('Counter domain is different from the selected package')
    compact=opt.pair=='compact'
    labels={'compact':['projected','runtime_codes'],'paired':['stock','mixed'],
            'row':['stock','rows'],'row-vs-matrix':['matrix','rows']}[opt.pair]
    locks=['calibrated/results']if compact else ['equaltotal/data','levels/data']
    ids={}
    for folder in locks:ids.update(json.loads((root/folder/'freeze.json').read_text())['arms'])
    def read(k):
        f=model(k)
        assert sha(f)==ids[k]['sha256'] and f.stat().st_size==ids[k]['bytes']
        return (load_extension if k in ('matrix','rows')else loadpairs if k=='mixed'else load)(f)
    models={k:read(k)for k in labels}
    assert ids[labels[0]]['bytes']==ids[labels[1]]['bytes']
    X,_,windows=M.panels('test',24,3350 if compact else 4260)
    warm,_,_=M.panels('validation',3,1560)
    import random
    schedule=[labels,labels[::-1]]*12
    random.Random(75519).shuffle(schedule)
    out=opt.out;out.mkdir(parents=True,exist_ok=False)
    design=dict(domain=counter.label,boundary='Gross CPU package, system activity included. No subtraction. Excludes other rails.',
                runtime='Eager model with packed CPU operators',max_energy_range_uj=counter.limit,
                max_package_watts=opt.max_package_watts,
                models={k:ids[k]for k in labels},host=host(),order=schedule,labels=labels,
                warmups=3,window_ids=windows,inputs=64,outputs=32,cached=31,counter=str(field),
                file_digest=sha(Path(__file__)))
    (out/'design.json').write_text(json.dumps(design,indent=2)+'\n')
    for x in warm:
        for k in labels:
            token,kv=M.prefill(x[None],models[k]);M.decode(token,kv,models[k],31)
    # Retain read times to bound the elapsed time at the measurement boundaries.
    def sample():
        a=time.perf_counter_ns()
        value=counter.read()
        return a,value,time.perf_counter_ns()
    with (out/'meter.csv').open('x',newline='')as fp:
        writer=csv.writer(fp)
        writer.writerow(['request','window','model','start0_ns','e0_uj','end0_ns','start1_ns','e1_uj','end1_ns',
                         'start2_ns','e2_uj','end2_ns','prefill_uj','cached_uj','generated_sha256'])
        for j,order in enumerate(schedule):
            for k in order:
                weights=models[k]
                batch=X[j:j+1]
                a=sample()
                token,kv=M.prefill(batch,weights)
                b=sample()
                y=M.decode(token,kv,weights,31)
                c=sample()
                assert tuple(y.shape)==(1,32)
                observed=[]
                for first,last in [(a,b),(b,c)]:
                    dt=last[2]-first[0]
                    hi=opt.max_package_watts*dt/1000
                    delta=counter.difference(first[1],last[1])
                    if hi>=counter.limit/2 or delta>hi:
                        raise ValueError('Power bound or counter-wrap check failed. Discard this run.')
                    observed.append(delta)
                writer.writerow([j,windows[j],k,*a,*b,*c,*observed,hashlib.sha256(y.numpy().astype('<i4').tobytes()).hexdigest()])
                fp.flush()
                del y,kv,token
    print('Measured',out)
if __name__=='__main__':run()

