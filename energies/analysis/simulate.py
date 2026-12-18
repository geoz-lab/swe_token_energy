"""Draw integer attempted work, joint native usage, facility overhead and site intensity."""
import csv
import json
from types import SimpleNamespace
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'data'

def load_grid():
    rows=read(D/'grid/site_factors.csv')
    grid=[SimpleNamespace(ba=r['ba'], **{k:float(v) for k,v in r.items() if k!='ba'}) for r in rows]
    assert len(grid)==23 and np.isclose(sum(x.weight for x in grid),1)
    return grid

def read(path):return list(csv.DictReader(path.open()))
def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)

def main():
    n=100000
    grid=load_grid()
    work=read(D/'work/quarterly_rates.csv')
    raw=[r for r in read(D/'agents/attempts.csv') if r['matched']=='1' and r['status']=='complete' and r['model']=='gpt-6.2-sol']
    blocks=read(D/'gpu/blocks.csv')
    active=[float(r["mean_w"]) for r in blocks if r["family"]=="H100" and
            r["model"]=="Qwen/Qwen3-Coder-30B-A3B-Instruct" and r["stack"]=="vLLM prefix cache"]
    assert len(active)==3
    power=np.median(active)
    idle=np.median([float(r['gpu_j'])/float(r['seconds']) for r in read(D/'gpu/idle.csv')])
    fit=json.loads((D/'gpu/h100_trace_fit.json').read_text())['final_coefficients_j']['phase_separated']
    summaries=[]
    def summarize(case,values):
        for measure,v in values.items():
            a,b,c=np.quantile(v,[.1,.5,.9])
            summaries.append(dict(case=case,measure=measure,p10=a,median=b,p90=c,mean=np.mean(v),draws=n,seed=20261209))
    for role in ('IC','Review-heavy'):
        for q in (.3,.5,.7):
            rng=np.random.default_rng(20261209)
            idx=rng.choice(len(grid),size=n,p=[g.weight for g in grid])
            direct=np.array([g.direct_kg_co2_per_kwh for g in grid])[idx]
            lca=np.array([g.lifecycle_central for g in grid])[idx]
            overhead=rng.triangular(1,1.2,1.4,n)*rng.triangular(1.2,1.4,1.6,n)
            totals=np.zeros((7,n))
            for w in (r for r in work if r['profile']==role and float(r['delegation'])==q):
                cat=w['category']
                if cat=='Debugging':bank=[r for r in raw if r['suite']=='Verified' and not r['task'].startswith('sympy')]
                elif cat=='New features':bank=[r for r in raw if r['task']=='sympy__sympy-13798']
                else:bank=[r for r in raw if r['suite']=='Lancer']
                if not bank:raise ValueError('Missing conditional sample for '+cat)
                counts=rng.poisson(float(w['mean_attempts']),n)
                owner=np.repeat(np.arange(n),counts); ids=rng.integers(len(bank),size=len(owner))
                totals[0]+=counts
                for j,key in enumerate(('input','output','cache','seconds','accepted'),1):
                    b=np.array([float(r[key]) for r in bank]); totals[j]+=np.bincount(owner,weights=b[ids],minlength=n)
            count,inp,out,cache,seconds,accepted,_=totals
            joules=(inp-cache)*fit['fresh_input']+cache*fit['reused_input']+out*fit['generated']
            fac=joules*overhead/3.6e6
            hours=sum(float(r['targeted_hours']) for r in work if r['profile']==role and float(r['delegation'])==q)
            summarize(f'{role} {q:.0%}',dict(targeted_hours=np.full(n,hours),attempts=count,
                      accepted=accepted,input_tokens=inp,output_tokens=out,api_hours=seconds/3600,
                      gpu_j=joules,gpu_equiv_hours=joules/power/3600,facility_kwh=fac,kg_co2=fac*direct,
                      grid_kg_per_kwh=direct,kg_lifecycle_co2e=fac*lca))
    for duty in (0,.5,1):
        rng=np.random.default_rng(20261209)
        idx=rng.choice(len(grid),size=n,p=[g.weight for g in grid])
        elec=8760*(duty*power+(1-duty)*idle)/1000
        fac=elec*rng.triangular(1,1.2,1.4,n)*rng.triangular(1.2,1.4,1.6,n)
        summarize(f'H100 active {duty:.0%}',dict(board_kwh=np.full(n,elec),facility_kwh=fac,
                  kg_co2=fac*np.array([g.direct_kg_co2_per_kwh for g in grid])[idx],
                  idle_w=np.full(n,idle),active_w=np.full(n,power)))
    write(D/'simulation/scenarios.csv',summaries)
if __name__=='__main__':main()
