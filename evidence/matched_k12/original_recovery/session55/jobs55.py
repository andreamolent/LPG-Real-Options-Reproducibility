from pathlib import Path
import concurrent.futures,os,subprocess,sys
O=Path(__file__).parent
jobs=[(T,m) for T in (10,20) for m in ('SV','P','SVJ','PJ')]
def run(job):
    T,m=job; label=f'matched_p1_{m}_t{T}'; env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
    with (O/f'{label}.log').open('w') as f:
        r=subprocess.run([sys.executable,str(O/'matched55.py'),'--T',str(T),'--model',m],stdout=f,stderr=subprocess.STDOUT,env=env)
    (O/f'{label}.exit').write_text(str(r.returncode)+'\n');print(label,r.returncode,flush=True)
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:list(ex.map(run,jobs))
