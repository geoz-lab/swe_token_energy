"""Paired sensitivity of a 60-day senior quarter to the assumptions identified in review."""
import json
import numpy as np
from simulate import D, read, write, load_grid

DRAWS = 100_000
SEED = 20261209
ENDPOINT = 'gpt-6.2-sol'
TABLES = D.parent / 'data/manuscript_values'
DESIGN, REVIEW = 'Architecture and design', 'Pull request review'


def concurrent_serving():
    directory = D / 'gpu'
    rows = []
    for limit in (1, 64):
        bench = json.loads((directory / f'window_{limit}.json').read_text())
        samples = read(directory / f'power_{limit}.csv')
        ts, power = np.array([(float(r['elapsed_s']), float(r['power_w'])) for r in samples]).T
        start, stop = 0, bench['window_seconds']
        if not (np.all(np.diff(ts) > 0) and np.all(power > 0) and ts[0] <= start < stop and abs(ts[-1]-stop)<1):
            raise ValueError('Power samples must span the benchmark wrapper to within one second')
        mask = (ts>start) & (ts<stop)
        # Linear interpolation at the start; if recording ends first, carry the last power
        # to the wrapper end (under one second). Include startup and drain in both runs.
        t = np.r_[start,ts[mask],stop]
        joules = np.trapezoid(np.interp(t,ts,power), t)
        n = bench['completed']
        if (bench['failed'],bench['total_input_tokens'],bench['total_output_tokens'],bench['num_prompts']) != (0,n*8192,n*1024,n):
            raise ValueError('Changed fixed workload')
        rows.append(dict(client_concurrency=limit, requests=n, input_len=8192, output_len=1024,
                         wrapper_seconds=stop-start,benchmark_seconds=bench['duration'],board_j=joules,
                         j_per_generated=joules/(n*1024),p50_ttft_s=bench['p50_ttft_ms']/1000,
                         end_extrapolation_s=max(0,stop-ts[-1]),samples=len(t)))
    write(D/'gpu/h100_concurrency.csv',rows)
    return rows


def main():
    serving=concurrent_serving()
    energy_ratio=serving[1]['j_per_generated']/serving[0]['j_per_generated']
    fit=json.loads((D/'gpu/h100_trace_fit.json').read_text())
    coef=fit['final_coefficients_j']['phase_separated']
    policy_ratio=fit['source_policy_wh']/fit['source_request_wh']
    data=[r for r in read(D/'agents/attempts.csv') if r['matched']=='1' and r['model']==ENDPOINT]
    banks={'Debugging':[r for r in data if r['suite']=='Verified' and not r['task'].startswith('sympy')],
           'New features':[r for r in data if r['task'].startswith('sympy')],
           'proposals':[r for r in data if r['suite']=='Lancer']}
    work=[r for r in read(D/'work/quarterly_rates.csv') if r['profile']=='Review-heavy' and r['delegation']=='0.5']
    def phases(r):
        return np.array([(float(r['input'])-float(r['cache']))*coef['fresh_input'],
                         float(r['cache'])*coef['reused_input'],float(r['output'])*coef['generated']])
    phases_by_suite=[]
    for suite in ('Verified','Lancer'):
        selected=[r for r in data if r['suite']==suite]
        phase=np.array([phases(r) for r in selected])
        inputs=sum(int(r['input']) for r in selected)
        outputs=sum(int(r['output']) for r in selected)
        passes=sum(int(r['accepted']) for r in selected)
        phases_by_suite.append(dict(suite=suite,n=len(selected),accepted=passes,input_share=inputs/(inputs+outputs),
                                   fresh_j=phase[:,0].sum(),reused_j=phase[:,1].sum(),decode_j=phase[:,2].sum(),
                                   decode_share=phase[:,2].sum()/phase.sum(), board_wh_per_success=phase.sum()/3600/passes))
    write(D/'simulation/phase_by_suite.csv',phases_by_suite)

    rng=np.random.default_rng(SEED)
    extra=np.random.default_rng(SEED+1)
    sites=load_grid()
    weights=np.array([s.weight for s in sites])
    intensities=np.array([s.direct_kg_co2_per_kwh for s in sites])
    direct=intensities[rng.choice(len(sites),DRAWS,p=weights)]
    host=rng.triangular(1,1.2,1.4,DRAWS)
    pue=rng.triangular(1.2,1.4,1.6,DRAWS)
    ref=np.zeros(DRAWS)
    phase_wh=np.zeros((DRAWS,3))
    variants={k:np.zeros(DRAWS) for k in ('Duration scaled','Design proxy','Review proxy','Both proxies','One further attempt')}
    calls={k:np.zeros(DRAWS) for k in ('Reference',*variants)}
    accepted=np.zeros(DRAWS); retry_accepted=np.zeros(DRAWS)
    def draw(bank,owner,random,record_phases=False):
        ids=random.integers(len(bank),size=len(owner))
        energy=np.array([phases(r) for r in bank])
        cost=(energy.sum(axis=1)/3600)[ids]
        # Keep the three components for the exact same baseline attempt draws.
        if record_phases:
            for j in range(3):
                phase_wh[:,j]+=total(owner,energy[ids,j]/3600)
        ok=np.array([int(r['accepted']) for r in bank])[ids]
        return cost,ok
    def total(owner,values):
        return np.bincount(owner,weights=values,minlength=DRAWS)
    anchor=next(float(r['mean_hours']) for r in work if r['category']==REVIEW)
    for w in work:
        kind=w['category']
        bank=banks.get(kind,banks['proposals'])
        counts=rng.poisson(float(w['mean_attempts']),DRAWS)
        owner=np.repeat(np.arange(DRAWS),counts)
        cost,ok=draw(bank,owner,rng,record_phases=True)
        base=total(owner,cost);ref+=base;accepted+=total(owner,ok);calls['Reference']+=counts
        factor=float(w['mean_hours'])/anchor
        # Stochastic rounding keeps E[records per item] = E[hours per item]/anchor.
        if factor < 1:raise ValueError('Scaling design requires at least one observation per item')
        repeats=int(np.floor(factor))-1+(extra.random(len(owner)) < factor%1).astype(int)
        additional=np.repeat(owner,repeats)
        increments,_=draw(bank,additional,extra)
        variants['Duration scaled']+=base+total(additional,increments)
        calls['Duration scaled']+=counts+total(additional,np.ones(len(additional)))
        replacement=total(owner,draw(banks['Debugging'],owner,extra)[0]) if kind in (DESIGN,REVIEW) else base
        for label,change in [('Design proxy',(DESIGN,)),('Review proxy',(REVIEW,)),('Both proxies',(DESIGN,REVIEW))]:
            variants[label]+=replacement if kind in change else base
            calls[label]+=counts
        failed=owner[ok==0]
        retry,ok2=draw(bank,failed,extra)
        variants['One further attempt']+=base+total(failed,retry)
        retry_accepted+=total(owner,ok)+total(failed,ok2)
        calls['One further attempt']+=counts+total(failed,np.ones(len(failed)))
    scenarios={'Reference':ref,**variants,'Fixed PUE 1.09':ref,'Concurrency transfer':ref*energy_ratio,
               'Policy window transfer':ref*policy_ratio}
    out=[]
    for label,board in scenarios.items():
        facility=board*host*(1.09 if label=='Fixed PUE 1.09' else pue)
        for metric,value in [('facility_Wh',facility),('direct_g',facility*direct),('sampled_records',calls.get(label,calls['Reference']))]:
            p10,md,p90=np.quantile(value,[.1,.5,.9])
            out.append(dict(scenario=label,metric=metric,p10=p10,median=md,p90=p90,mean=value.mean(),draws=DRAWS,seed=SEED))
        if label in ('Reference','One further attempt'):
            success=accepted if label=='Reference' else retry_accepted
            out.append(dict(scenario=label,metric='successful_items',p10=np.quantile(success,.1),median=np.median(success),p90=np.quantile(success,.9),mean=success.mean(),draws=DRAWS,seed=SEED))
    write(D/'simulation/referee_scenarios.csv',out)
    def result(case,metric='facility_Wh'):
        return next(r['median'] for r in out if r['scenario']==case and r['metric']==metric)
    scenario_data=read(D/'simulation/scenarios.csv')
    def base(case,measure,stat='median'):
        return float(next(r[stat] for r in scenario_data if (r['case'],r['measure'])==(case,measure)))
    assert np.isclose(result('Reference'),1000*base('Review-heavy 50%','facility_kwh'))
    # Each phase receives the same overheads and grid intensity within its quarter.
    # Use ratios of means, retaining quarters with zero activity.
    np.testing.assert_allclose(phase_wh.sum(axis=1),ref,rtol=1e-12,atol=1e-12)
    phase_g=phase_wh*(host*pue*direct)[:,None]  # Wh times kg/kWh gives g
    np.testing.assert_allclose(phase_g.sum(axis=1),ref*host*pue*direct,rtol=1e-12,atol=1e-12)
    mean_g=phase_g.mean(axis=0)
    phase_share=mean_g/mean_g.sum()
    write(D/'simulation/quarter_phases.csv',[
        dict(profile='Review-heavy',delegation=0.5,endpoint=ENDPOINT,phase=name,
             mean_board_Wh=phase_wh[:,j].mean(),mean_direct_g=mean_g[j],
             share_of_mean_direct_co2=phase_share[j],draws=DRAWS,seed=SEED)
        for j,name in enumerate(('fresh_input','reused_input','generation'))])
    # Conditional on the BA, keep workload, IT factor and PUE draws fixed.
    wh=ref*host*pue
    conditional=[]
    for site in sites:
        lo,md,hi=np.quantile(wh*site.direct_kg_co2_per_kwh,[.1,.5,.9])
        conditional.append(dict(ba=site.ba,weight=site.weight,intensity_kg_kwh=site.direct_kg_co2_per_kwh,
                                p10_g=lo,median_g=md,p90_g=hi))
    write(D/'simulation/conditional_ba.csv',conditional)
    # Independent-factor first-order Sobol shares for the product: CV_i² / (product(1+CV²)-1).
    cvs={'workload':ref.var()/ref.mean()**2,'board_to_it':(0.4**2/24)/1.2**2,
         'pue':(0.4**2/24)/1.4**2,'region':np.average((intensities-weights@intensities)**2,weights=weights)/(weights@intensities)**2}
    variance=np.prod([1+v for v in cvs.values()])-1
    shares={k:v/variance for k,v in cvs.items()};shares['interactions']=1-sum(shares.values())
    # A fixed positive regional intensity cancels out of the variance fractions.
    local_variance=np.prod([1+v for k,v in cvs.items() if k!='region'])-1
    local={k:v/local_variance for k,v in cvs.items() if k!='region'}
    local['interactions']=1-sum(local.values())
    write(D/'simulation/emissions_variance.csv',[
        dict(factor=k,share=v,fixed_intensity_share=local.get(k,'')) for k,v in shares.items()])
    table=[]
    for label in scenarios:
        g=result(label,'direct_g');wh50=result(label);attempts=result(label,'sampled_records')
        table.append(f'{label} & {attempts:.0f} & {wh50:.2f} & {g:.2f} '+r'\\')
    (TABLES/'review_cases.txt').write_text('\n'.join(table)+'\n')
    endpoint=[float(r['p50']) for r in read(D/'simulation/endpoint_sensitivity.csv') if r['method']=='Poisson' and r['metric']=='facility_Wh']
    equiv=base('Review-heavy 50%','gpu_equiv_hours')
    global_fac=base('IC 50%','facility_kwh','mean')*4*22e6
    c=phases_by_suite[0]
    values={'EndpointLow':f'{min(endpoint):.2f}','EndpointHigh':f'{max(endpoint):.2f}',
            'SizeWh':f"{result('Duration scaled'):.2f}",'RetryWh':f"{result('One further attempt'):.2f}",
            'BothProxyWh':f"{result('Both proxies'):.2f}",
            'BatchOneJ':f"{serving[0]['j_per_generated']:.2f}",'BatchManyJ':f"{serving[1]['j_per_generated']:.2f}",
            'OneTTFT':f"{serving[0]['p50_ttft_s']:.2f}",'ManyTTFT':f"{serving[1]['p50_ttft_s']:.1f}",
            'BatchRatio':f'{energy_ratio:.3f}','WindowRatio':f'{policy_ratio:.2f}',
            'InputShare':f"{100*c['input_share']:.1f}",'DecodeShare':f"{100*c['decode_share']:.1f}",
            'PatchCost':f"{c['board_wh_per_success']:.2f}",'ProposalCost':f"{phases_by_suite[1]['board_wh_per_success']:.3f}",
            'EquivSec':f'{equiv*3600:.1f}','QuarterEq':f'{8760/equiv:,.0f}','GlobalEq':f"{global_fac/base('H100 active 100%','facility_kwh'):.0f}"}
    values['QuarterGenShare']=f'{100*phase_share[2]:.1f}'
    values['FixedGridWorkVar']=f"{100*local['workload']:.1f}"
    usage=[r for r in read(D/'agents/calls.csv') if r['model']==ENDPOINT]
    for suite,macro in [('Verified','VerifiedCallWh'),('Lancer','ProposalCallWh')]:
        wh=[((int(r['input'])-int(r['cache'] or 0))*coef['fresh_input']+
             int(r['cache'] or 0)*coef['reused_input']+int(r['generated'])*coef['generated'])*1.2*1.4/3600
            for r in usage if r['suite']==suite]
        values[macro]=f'{np.median(wh):.3f}'
    for name,key in [('Work','workload'),('Site','region'),('Host','board_to_it'),('Pue','pue'),('Inter','interactions')]:
        values[name+'Var']=f'{100*shares[key]:.1f}'
    (TABLES/'review_numbers.txt').write_text(''.join('\\newcommand{\\'+k+'}{'+v+'}\n' for k,v in values.items()))


if __name__=='__main__':
    main()
