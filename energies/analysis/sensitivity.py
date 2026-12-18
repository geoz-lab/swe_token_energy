"""Paired endpoint and item-duration sensitivity under the senior 50% profile."""
import csv
from pathlib import Path
import json
import numpy as np
from simulate import D, read, write, load_grid

N=20000
rng=np.random.default_rng(20261209)
work=[r for r in read(D/'work/quarterly_rates.csv') if r['profile']=='Review-heavy' and r['delegation']=='0.5']
agent=[r for r in read(D/'agents/attempts.csv') if r['matched']=='1']
coef=json.loads((D/'gpu/h100_trace_fit.json').read_text())['final_coefficients_j']['phase_separated']
grid=load_grid(); sites=rng.choice(len(grid),size=N,p=[g.weight for g in grid]);direct=np.array([g.direct_kg_co2_per_kwh for g in grid])[sites]
over=rng.triangular(1,1.2,1.4,N)*rng.triangular(1.2,1.4,1.6,N)
def renewal(hours,lo,mode,hi):
    # Observe a stationary renewal process at a random time. Rejection sampling
    # gives the length-biased duration of the item already in progress.
    length=np.zeros(N); missing=np.arange(N)
    while len(missing):
        t=rng.triangular(lo,mode,hi,len(missing))
        accepted=rng.random(len(missing))<t/hi
        length[missing[accepted]]=t[accepted];missing=missing[~accepted]
    event=length*rng.random(N);count=np.zeros(N,dtype=int)
    while np.any(event<=hours):
        idx=np.flatnonzero(event<=hours);count[idx]+=1
        event[idx]+=rng.triangular(lo,mode,hi,len(idx))
    return count
draws={}
for row in work:
    k=row['category'];lo,mode,hi=[float(row['hours_'+v]) for v in ('min','mode','max')]
    draws[k]=[rng.poisson(float(row['mean_attempts']),N),renewal(float(row['targeted_hours']),lo,mode,hi)]
def pool(k):
    if k=='New features':return ['sympy__sympy-13798']
    if k=='Debugging':return sorted({r['task'] for r in agent if r['suite']=='Verified' and not r['task'].startswith('sympy')})
    return sorted({r['task'] for r in agent if r['suite']=='Lancer'})
models=list(dict.fromkeys(r['model'] for r in agent)); rows=[]
for count_mode,method in enumerate(('Poisson','Triangular renewal')):
    common={k:(np.repeat(np.arange(N),v[count_mode]),rng.choice(pool(k),size=int(v[count_mode].sum()))) for k,v in draws.items()}
    for model in models:
        bank={r['task']:r for r in agent if r['model']==model and r['status']=='complete'}
        if any(set(pool(k))-bank.keys() for k in draws):continue
        sampled=np.zeros((4,N))
        for k,(owner,task_ids) in common.items():
            for task in pool(k):
                r=bank[task]; repeats=np.bincount(owner[task_ids==task],minlength=N)
                i,o,c,t=[float(r[col]) for col in ('input','output','cache','seconds')]
                energy=(i-c)*coef['fresh_input']+c*coef['reused_input']+o*coef['generated']
                sampled+=np.array([1,i+o,t,energy])[:,None]*repeats
        cases=dict(attempts=sampled[0],tokens=sampled[1],api_seconds=sampled[2],
                   facility_Wh=sampled[3]*over/3600,direct_g=sampled[3]*over/3600*direct)
        for key,values in cases.items():
            a,b,c=np.quantile(values,[.1,.5,.9]);rows.append(dict(method=method,model=model,metric=key,mean=np.mean(values),p10=a,p50=b,p90=c,n=N,seed=20261209))
write(D/'simulation/endpoint_sensitivity.csv',rows)
