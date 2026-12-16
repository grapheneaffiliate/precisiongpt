"""Verify the source and replay the reported tables on a temporary copy.

Run from the v11 directory with Python 3.12 and NumPy. Runtime experiments
and downloading model files are separate. Do not use Python -O.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import os,sys,hashlib,json,subprocess,math,shutil
root=Path(__file__).resolve().parent

def check(x,y,loc):
    if type(x) is float and type(y) is float:
        if math.isclose(x,y,rel_tol=1e-9,abs_tol=5e-12):return
    elif type(x) is dict and type(y) is dict and x.keys()==y.keys():
        for k,v in x.items():check(v,y[k],loc+'/'+k)
        return
    elif type(x) is list and type(y) is list and len(x)==len(y):
        for j,(a,b) in enumerate(zip(x,y)):check(a,b,loc+'/'+str(j))
        return
    elif type(x)is type(y) and x==y:return
    raise AssertionError('mismatch '+loc+' '+str(x)[:80]+' vs '+str(y)[:80])

def main():
    if not __debug__ or os.environ.get('PYTHONOPTIMIZE'):raise SystemExit('Enable assertions before running.')
    files={}
    for line in (root/'SHA256SUMS.txt').read_text().splitlines():
        digest,name=line.split('  ',1)
        p=root/name
        if not p.resolve().is_relative_to(root)or name in files:raise ValueError('Manifest path')
        if hashlib.sha256(p.read_bytes()).hexdigest()!=digest:raise ValueError('File changed '+name)
        files[name]=p
    print('Verified',len(files),'files by SHA-256',flush=True)
    if '--hash-only'in sys.argv:return
    with TemporaryDirectory()as temp:
        work=Path(temp)
        for name,p in files.items():
            (work/name).parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(p,work/name)
        env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
        def run(cmd,*outputs):
            for out in outputs:(work/out).unlink()
            try:
                proc=subprocess.run([sys.executable,*cmd.split()],cwd=work,env=env,check=True,
                         text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            except subprocess.CalledProcessError as e:
                print(e.stdout[-3000:])
                raise
            for out in outputs:
                check(json.loads((work/out).read_text()),json.loads((root/out).read_text()),out)
            print('Passed',cmd,flush=True)
        run('price/price.py check price/gpt2-row.json price/gpt2-proof.json')
        run('price/price.py check price/example.json price/example-proof.json')
        run('price/enumerate_row.py','price/gpt2-exhaustive.json')
        run('price/split_test.py','price/split_test.json')
        run('price/identity.py','price/identity.json')
        run('price/test_price.py 2000','price/tested.json')
        run('curve-audit/verify_envelope.py','curve-audit/endpoint_check.json')
        run('curve-audit/check_radius.py','curve-audit/radius_check.json')
        run('curve-audit/audit.py','curve-audit/audit.json')
        run('curve-audit/fit_summary.py','curve-audit/fit_report.json')
        run('calibrated/summarize.py','calibrated/results/report.json')
        run('calibrated/qwen_summary.py','calibrated/results/qwen/report.json')
        run('equaltotal/primary_check.py','equaltotal/data/primary_check.json')
        run('equaltotal/statistics_paired.py','equaltotal/data/challenge.json')
        run('levels/stats.py','levels/data/scores.json')
        run('replication/analyze.py','replication/data/report.json')
        run('second/analyze.py','second/data/report.json')
        run('confirmation/analyze.py','confirmation/data/report.json')
        run('field/geometry.py')
        run('field/cover.py')
        run('field/upper.py')
        run('field/analyze.py','field/data/report.json')
        run('norm/boundary.py','norm/data/counterexample.json')
        run('norm/stats.py','norm/data/report.json')
        run('inverse/exhaust.py','inverse/data/checks.json')
        run('inverse/summary.py','inverse/data/report.json')
        run('inverse/verify.py')
        run('phase/checks.py','phase/data/checks.json')
        run('phase/verify_channel.py','phase/data/channel.json')
        run('phase/check_packet.py','phase/data/packets.json')
        run('phase/outcomes.py','phase/data/report.json')
        run('cost/check.py','cost/checks.json')
        run('orbit/widen.py check')
        run('orbit/contrast.py')
        run('orbit/selfcheck.py','orbit/data/tests.json')
        run('orbit/amplify.py','orbit/data/amplify.json')
        run('orbit/widen.py results.py','orbit/data/report.json')
        run('secant/geometry.py','secant/data/geometry.json')
        run('secant/frontier.py','secant/data/frontier.json')
        run('secant/matrix_limit.py','secant/data/matrix_limit.json')
        run('secant/matrix_refine.py','secant/data/matrix_refine.json')
        run('secant/matrix_sign.py','secant/data/matrix_sign.json')
        run('secant/matrix_check.py','secant/data/matrix_check.json')
        run('secant/anytime.py','secant/data/anytime.json')
        run('secant/spanstudy.py --analyze','secant/data/span_report.json')
        run('secant/headstats.py','secant/data/head_report.json')
        run('tangent/analyze.py','tangent/data/report.json')
        run('secant/policy.py')
        run('secant/analyze.py','secant/data/calibration_report.json','secant/data/followup/report.json')
        run('fast/native_stats.py','fast/checks/report.json')
        run('fast/timing_stats.py','fast/timings/compact/report.json','fast/timings/full/report.json')
        run('fast/extension_stats.py','fast/timings/extension/report.json')
    print('Archival replay passed. New inference is a separate test.')
if __name__=='__main__':main()

