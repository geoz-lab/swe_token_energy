"""Convert paid time shares and item durations into long-run quarterly counts."""
import csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
folder=ROOT/"data/work"
rows=[]
for r in csv.DictReader((folder/"workload_assumptions.csv").open()):
    if r['profile'] not in ('IC','Review-heavy'):continue
    lo,mode,hi=(float(r['hours_'+k]) for k in ('min','mode','max'))
    assert 0<lo<=mode<=hi
    share=float(r['time_share']); mean=(lo+mode+hi)/3
    for q in (.3,.5,.7):
        rows.append(dict(profile=r['profile'],category=r['category'],paid_share=share,hours_min=lo,
                         hours_mode=mode,hours_max=hi,mean_hours=mean,delegation=q,
                         targeted_hours=60*8*q*share,mean_attempts=60*8*q*share/mean))
with (folder/"quarterly_rates.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
