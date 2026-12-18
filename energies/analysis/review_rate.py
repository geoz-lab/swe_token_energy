"""Replace the assumed number of reviews with a rate anchored in Google's published median."""
import json
import numpy as np
from simulate import D, read, write, load_grid
from pathlib import Path

def main():
    n=100000
    rng=np.random.default_rng(20261209)
    pool=[r for r in read(D/'agents/attempts.csv') if r['matched']=='1' and r['model']=='gpt-6.2-sol']
    work=[r for r in read(D/'work/quarterly_rates.csv') if (r['profile'],r['delegation'])==('Review-heavy','0.5')]
    factors=load_grid()
    sites=rng.choice(len(factors),n,p=[x.weight for x in factors])
    grid=np.asarray([x.direct_kg_co2_per_kwh for x in factors])[sites]
    overhead=rng.triangular(1,1.2,1.4,n)*rng.triangular(1.2,1.4,1.6,n)
    coef=json.loads((D/'gpu/h100_trace_fit.json').read_text())['final_coefficients_j']['phase_separated']
    def sample(bank,rate):
        count=rng.poisson(rate,n);owner=np.repeat(np.arange(n),count);idx=rng.integers(len(bank),size=len(owner))
        inp,out,cache=[np.array([float(r[k]) for r in bank]) for k in ('input','output','cache')]
        j=(inp-cache)*coef['fresh_input']+cache*coef['reused_input']+out*coef['generated']
        return count,np.bincount(owner,weights=j[idx],minlength=n)
    count=np.zeros(n,dtype=int);joules=np.zeros(n)
    for row in work:
        kind=row['category']
        if kind=='Pull request review':continue
        if kind=='Debugging':bank=[r for r in pool if r['suite']=='Verified' and not r['task'].startswith('sympy')]
        elif kind=='New features':bank=[r for r in pool if r['task']=='sympy__sympy-13798']
        else:bank=[r for r in pool if r['suite']=='Lancer']
        c,j=sample(bank,float(row['mean_attempts']));count+=c;joules+=j
    review=next(float(r['mean_attempts']) for r in work if r['category']=='Pull request review')
    bank=[r for r in pool if r['suite']=='Lancer']
    count0,j0=sample(bank,review)
    # The sum of two independent Poisson counts is Poisson at the combined rate.
    extra_count,extra_j=sample(bank,4*12*.5-review)
    output=[]
    for name,rate,c,j in [('duration baseline',review,count+count0,joules+j0),('Google review rate',24,count+count0+extra_count,joules+j0+extra_j)]:
        wh=j*overhead/3600
        for metric,val in [('attempts',c),('facility_Wh',wh),('direct_gCO2',wh*grid)]:
            lo,md,hi=np.quantile(val,[.1,.5,.9])
            output.append(dict(scenario=name,expected_reviews=rate,metric=metric,mean=np.mean(val),p10=lo,median=md,p90=hi,draws=n,seed=20261209))
    write(D/'simulation/review_rate_sensitivity.csv',output)

if __name__=='__main__':main()
