"""Summarize empirical task demand and transferred H100 energy by model and work class."""
import csv
import json
from itertools import groupby
from pathlib import Path
import numpy as np
from simulate import D, read, write

def main():
    work=read(D/'work/workload_assumptions.csv')
    classes=list(dict.fromkeys(r['category'] for r in work))
    attempts=[r for r in read(D/'agents/attempts.csv') if r['matched']=='1']
    coef=json.loads((D/'gpu/h100_trace_fit.json').read_text())['final_coefficients_j']['phase_separated']
    rows=[]
    for model,grp in groupby(sorted(attempts,key=lambda r:r['model']),key=lambda r:r['model']):
        model_rows=list(grp)
        for kind in classes:
            if kind=='New features':bank=[r for r in model_rows if r['task']=='sympy__sympy-13798']
            elif kind=='Debugging':bank=[r for r in model_rows if r['suite']=='Verified' and not r['task'].startswith('sympy')]
            else:bank=[r for r in model_rows if r['suite']=='Lancer']
            inp,out,cache,time,ok=[np.array([float(r[k]) for r in bank]) for k in ('input','output','cache','seconds','accepted')]
            wh=((inp-cache)*coef['fresh_input']+cache*coef['reused_input']+out*coef['generated'])/3600
            accepted=int(ok.sum())
            for name,x in [('input_tokens',inp),('generated_tokens',out),('cache_read_tokens',cache),('api_seconds',time),('reference_board_Wh',wh)]:
                lo,md,hi=np.quantile(x,[.1,.5,.9])
                rows.append(dict(model=model,work_class=kind,suite=bank[0]['suite'],distinct_tasks=len(bank),successes=accepted,
                                metric=name,p10=lo,median=md,p90=hi,mean=np.mean(x),
                                all_attempts_per_success=x.sum()/accepted if accepted else ''))
    write(D/'simulation/task_class_distributions.csv',rows)
if __name__=='__main__':main()
