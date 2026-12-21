"""Secondary synthesis. Random-effects intercept-only REML, plus sensitivity checks."""
import math, csv, json
from pathlib import Path
from collections import defaultdict
from statistics import mean
from scipy.optimize import minimize_scalar
from scipy.stats import t, norm
ROOT=Path(__file__).resolve().parent
with (ROOT/'effects.csv').open(encoding='utf-8-sig') as f:raw=list(csv.DictReader(f))
assert len(raw)==16 and len({r['study'] for r in raw})==14
def aggregate(rows,rho):
    by=defaultdict(list)
    for r in rows:by[r['study']].append(r)
    ans=[]
    for group in by.values():
        assert len(group) in (1,2)
        v=[float(x['var']) for x in group]
        var=v[0] if len(v)==1 else (sum(v)+2*rho*math.sqrt(v[0]*v[1]))/4
        ans.append((mean(float(r['g']) for r in group), var))
    return ans
def fit(rows,rho=.5):
    pairs=aggregate(rows,rho) if rho is not None else [(float(r['g']),float(r['var'])) for r in rows]
    y,v=zip(*pairs); n=len(v)
    def stats(tau2):
        w=[1/(a+tau2) for a in v]; sw=sum(w)
        mu=sum(i*j for i,j in zip(w,y))/sw
        q=sum(i*(j-mu)**2 for i,j in zip(w,y))
        return sum(math.log(a+tau2) for a in v)+math.log(sw)+q,mu,q,sw
    fit=minimize_scalar(lambda x:stats(x)[0],bounds=(0,10),method='bounded',options={'xatol':1e-12})
    assert fit.success
    tau=min([0,fit.x],key=lambda x:stats(x)[0])
    _,mu,q,sw=stats(tau)
    ordinary=norm.ppf(.975)/math.sqrt(sw)
    conservative=t.ppf(.975,n-1)*math.sqrt(max(1,q/(n-1))/sw)
    return dict(k=n,g=mu,tau2=tau,normal=[mu-ordinary,mu+ordinary],modified_KH=[mu-conservative,mu+conservative])
def lab(x):return x['setting']=='Laboratory'
def field(x):return not lab(x)
groups={'all':raw,'lab':list(filter(lab,raw)),'outside':list(filter(field,raw)),
'experienced':[x for x in raw if x['sample']=='Experienced'],
'time':[x for x in raw if x['metric']=='time'],
'throughput':[x for x in raw if x['metric']!='time'],
'lower_risk':[x for x in raw if x['risk'] in ('Moderate','Some concerns','Low')],
'outside_except_METR':[x for x in raw if field(x) and x['study']!='P008'],
'outside_except_google':[x for x in raw if field(x) and x['study']!='P003'],
'lab_plus_google':[x for x in raw if lab(x) or x['study']=='P003']}
groups['outside_no_google_no_METR']=[x for x in groups['outside_except_google'] if x['study']!='P008']
if __name__=='__main__':
    replicate=fit(raw,None)
    assert abs(replicate['g']-.3315)<.00006 and abs(replicate['tau2']-.2240)<.00006
    print('replication',replicate)
    res={'replicate':replicate}
    for k,sub in groups.items():
        res[k]={str(rho):fit(sub,rho) for rho in [0,.5,1]}
        r=res[k]['0.5']
        print(k,r['k'],[round(x,3)for x in [r['g'],*r['modified_KH']]])
    res['omit_one']={s:fit([r for r in groups['outside'] if r['study']!=s]) for s in sorted({r['study']for r in groups['outside']})}
    (ROOT/'summary.json').write_text(json.dumps(res,indent=2)+'\n')
