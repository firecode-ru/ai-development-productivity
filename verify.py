"""Numerical cross-check via the REML score equation and consistency checks."""
from recalculate import ROOT,groups,raw
import math, json, re
from collections import Counter
import numpy as np
from scipy.optimize import brentq
from scipy.stats import t
a=json.loads((ROOT/'summary.json').read_text())
def cross(rows,ref,rho):
    keys=list(dict.fromkeys(r['study'] for r in rows))
    x=np.array([float(i['g']) for i in rows])
    sd=np.sqrt([float(i['var']) for i in rows])
    if rho is not None:
        z=np.array([[float(r['study']==k)for r in rows]for k in keys])
        b=z/z.sum(axis=1,keepdims=True)
        cov=(1-rho)*np.diag(sd**2)+rho*np.outer(sd,sd)
        x=b@x;var=np.diag(b@cov@b.T)
    else:var=sd**2
    def score(u):
        w=1/(u+var)
        p=np.diag(w)-np.outer(w,w)/w.sum()
        return x@p@p@x-np.trace(p)
    tau=brentq(score,0.,10.) if score(0)>0 else 0
    w=1/(tau+var);m=np.average(x,weights=w)
    radius=t.ppf(.975,len(x)-1)*np.sqrt(max(1.,np.sum(w*(x-m)**2)/(len(x)-1))/w.sum())
    assert len(x)==ref['k']
    np.testing.assert_allclose([m,tau,m-radius,m+radius],[ref['g'],ref['tau2'],*ref['modified_KH']],atol=2e-6)
cross(raw,a['replicate'],None)
for name,rows in groups.items():
    for rho in [0,.5,1]:cross(rows,a[name][str(rho)],rho)
for k,v in a['omit_one'].items():
    cross([r for r in groups['outside'] if r['study']!=k],v,.5)
    assert v['modified_KH'][0]<0<v['modified_KH'][1]
for name in ['lab','outside']:
    d={r['study']:r for r in groups[name]}
    assert len(d)==7
    if name=='lab':assert all(r['risk']=='High'and r['metric']=='time' for r in d.values())
    else:assert Counter(v['metric']for v in d.values())=={'time':2,'commits':4,'lines':1}
assert [round(100*(math.exp(i)-1),1) for i in (-.24,-.51,.03)]==[-21.3,-40.,3.]
for f in ROOT.glob('*.md'):
    for path in re.findall(r'\]\(([^)#]+)',f.read_text()):assert path.startswith('https://') or (ROOT/path).exists()
assert '/*DATA*/' not in (ROOT/'docs/index.html').read_text()
print('Verified 41 fits, metric counts and reported time conversion.')
