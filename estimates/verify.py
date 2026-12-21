"""Cross-check raw rows and model coefficients independently of the pandas transforms."""
from collections import Counter
import argparse,csv,io,hashlib,json,math,statistics,urllib.request
from pathlib import Path
import numpy as np
from scipy.stats import norm
root=Path(__file__).resolve().parent
ap=argparse.ArgumentParser()
ap.add_argument('--source',type=Path)
args=ap.parse_args()
data=json.loads((root/'results.json').read_text())
def close(a,b):
    assert abs(a-b)<0.000002,(a,b)
def fetch(key):
    repo,rev,file,digest=data['sources'][key]
    if args.source:raw=(args.source/key.title()/file).read_bytes()
    else:
        with urllib.request.urlopen(f'https://raw.githubusercontent.com/METR/{repo}/{rev}/{file}',timeout=40) as f:raw=f.read()
    assert hashlib.sha256(raw).hexdigest()==digest
    return list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
def decode(key):
    rows=fetch(key)
    if key=='early':
        missing={v:statistics.mean(float(z['post_review_implementation_time']) for z in rows if z['ai_treatment']==v and z['post_review_implementation_time']) for v in set(y['ai_treatment'] for y in rows)}
    for row in rows:
        if key=='early':
            v=row['ai_treatment'];y=float(row['initial_implementation_time'])+float(row['post_review_implementation_time'] or missing[v])
            yield int(float(v)),float(row['predicted_time_no_ai']),float(row['predicted_time_ai_allowed']),y,None
        elif row['status']=='complete':
            y=float(row['initialImplementationTime'])+float(row['postReviewImplementationTime'] or 0)
            if y>0:yield int(row['treatmentAssignment']=='AI-allowed'),float(row['estimatedTimeWithoutAI']),float(row['estimatedTimeWithAI']),y,row['isPanelDeveloper']=='True'
early=list(decode('early'));late=list(decode('late'))
for name,rows in [('early',early),('late',late),('late_new',[z for z in late if not z[-1]]),('late_returning',[z for z in late if z[-1]])]:
    z=data['results'][name]; f=z['forecast']
    assert len(rows)==z['primary_HC3']['n']
    x=np.array([[1,t,math.log(b)] for t,b,a,y,p in rows])
    yl=np.log([r[3] for r in rows])
    u=np.linalg.inv(x.T@x)@x.T
    beta=u@yl
    hc3=(yl-x@beta)/(1-np.einsum('ij,ji->i',x,u))
    se=np.linalg.norm(u[1]*hc3)
    for k,i in [('pct',0),('lo',-1),('hi',1)]:
        close(100*math.expm1(beta[1]+norm.ppf(.975)*i*se),z['primary_HC3'][k])
    for result,arm,idx in [(f['ai'],1,2),(f['base'],1,1),(z['control'],0,1)]:
        sel=[r for r in rows if r[0]==arm]
        plan=sum(r[idx] for r in sel); actual=sum(r[3] for r in sel)
        e=[r[3]-r[idx] for r in sel]
        close(result['late'],sum(t>0 for t in e))
        close(result['actual_h'],actual/60);close(result['plan_h'],plan/60)
        close(result['net_pct'],100*(actual-plan)/plan)
        close(result['MAE_min'],statistics.mean(map(abs,e)))
        close(result['net_h'],result['excess_h']-result['buffer_h'])
    assert all(lo<hi for lo,hi in f['bootstrap'].values())
    assert sum(v for k,v in f['fewer_hours'].items() if k!='n')==f['fewer_hours']['n']
    assert f['first_ai']['late']+f['over_after_only']==f['ai']['late']
    assert sum(f[k] for k in ('paired_win','paired_tie','paired_loss'))==f['ai']['n']
    print(name,len(rows),'OK')
p=data['results']['late']['forecast']
assert (p['ai']['n'],p['ai']['late'],p['base']['late'],p['ai']['net_h'])==(460,299,207,467)
assert p['fewer_hours']==dict(n=338,within_ai=107,between=96,above_both=135)
assert round(60*p['post_h'])==10291
assert round(60*p['first_ai']['net_h'])==17729
assert len(list(csv.DictReader((root/'totals.csv').open(encoding='utf-8-sig'))))==12
print('Totals, forecasts, samples and four log models with HC3 verified.')

pairs=Counter((b,a) for z,b,a,y,k in late if z)
assert pairs.most_common(1)==[((60,30),18)] and pairs.most_common(2)[1][1]==17
obs=sorted(y for z,b,a,y,k in late if z and b==60 and a==30)
pair=data['results']['late']['common_pair']
assert obs==pair['actual_min'] and sum(obs)==pair['sum_min']==827
assert statistics.median(obs)==pair['median_min']==40
assert sum(y<=30 for y in obs)==pair['within_ai']==4
assert sum(y<=60 for y in obs)==pair['within_base']==15
assert sum(z and a<y<=b for z,b,a,y,k in late)==pair['shift_to_over']==96
assert sum(z and b<y<=a for z,b,a,y,k in late)==pair['shift_to_within']==4
assert pair['shift_to_over']-pair['shift_to_within']==p['ai']['late']-p['base']['late']
dev={row['developerId'] for row in fetch('late') if row['status']=='complete' and row['treatmentAssignment']=='AI-allowed' and float(row['estimatedTimeWithAI'])==30 and float(row['estimatedTimeWithoutAI'])==60 and float(row['initialImplementationTime'])+float(row['postReviewImplementationTime'])>0}
assert len(dev)==pair['developers']==9
print('Most frequent forecast pair, 18 times and both directions of reclassification verified.')
