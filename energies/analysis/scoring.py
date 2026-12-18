"""Match both graders on each endpoint's tasks and report the registered test campaigns."""
import csv
from collections import defaultdict
from statistics import NormalDist
from pathlib import Path
DATA=Path(__file__).resolve().parents[1]/'data/agents'

TABLES=Path(__file__).resolve().parents[1]/'data/manuscript_values'

def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def wilson(k,n):
    z=NormalDist().inv_cdf(.975)
    p=k/n
    denominator=1+z*z/n
    center=(p+z*z/(2*n))/denominator
    half=z*(p*(1-p)/n+z*z/(4*n*n))**.5/denominator
    return center-half,center+half

def main():
    claims=rows(DATA/'verified_campaign_dates.csv')
    dates=defaultdict(set)
    for c in claims:
        dates[c["model"]].add(c["campaign_date"])
    scores=rows(DATA/'proposal_scoring_sensitivity.csv')
    registered={r['task'] for r in rows(DATA/'lancer_register.csv')}
    calls=rows(DATA/'calls.csv')
    outputs=[];latex=[]
    for model in dates:
        records=[r for r in scores if r['model']==model]
        if set(r['task'] for r in records)!=registered or len(records)!=len(registered):
            raise ValueError(f'Incomplete registered sample for {model}')
        returned={r['returned'] for r in calls if r['model']==model}
        assert returned=={model}
        n=len(records); cells=[]
        verified_dates=', '.join(sorted(dates[model]))
        for name,col in [('strict','primary_correct'),('explicit','explicit_correct')]:
            k=sum(int(r[col]) for r in records)
            lo,hi=wilson(k,n)
            outputs.append(dict(requested=model,returned=model,verified_campaign_dates=verified_dates,
                               lancer_campaign_date='2026-12-09',rule=name,success=k,total=n,rate=k/n,
                               wilson95_low=lo,wilson95_high=hi))
            cells.append(f'{100*k/n:.1f} [{100*lo:.1f}, {100*hi:.1f}]')
        short_dates=', '.join(d[-2:] for d in sorted(dates[model]))
        latex.append(' & '.join([r'\texttt{'+model+'}',short_dates,*cells])+r' \\')
    with (DATA/'endpoint_scoring.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(outputs[0]),lineterminator='\n');writer.writeheader();writer.writerows(outputs)
    (TABLES/'endpoint_scores.txt').write_text('\n'.join(latex)+'\n')
if __name__=='__main__':
    main()
