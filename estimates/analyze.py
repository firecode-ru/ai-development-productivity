"""Reproduce the Firecode analysis from two public METR snapshots. No individual data in outputs."""
import argparse, csv, hashlib, io, json, pathlib, urllib.request
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

BASE=pathlib.Path(__file__).resolve().parent
SOURCES={
 'early':('Measuring-Early-2025-AI-on-Exp-OSS-Devs','7ff2d7670235f531dff77eff58355bd77392f396','data_complete.csv','1493fc46dc379b15d2c39273fa7a7ee98767ff0d90dea113f300d7338f165746'),
 'late':('Measuring-Late-2025-AI-on-OSS-Devs','55f007216a26493f0a9b7650ab3191cad7fb9e7f','data.csv','fa238b373596d5c7538f4203dd1cb316f66c1b460b11485eded6bc74430b3ceb')
}
def load(name,source):
    repo,rev,file,digest=SOURCES[name]
    if source:
        buf=(source/name.title()/file).read_bytes()
    else:
        path=f'https://raw.githubusercontent.com/METR/{repo}/{rev}/{file}'
        with urllib.request.urlopen(path,timeout=40) as res: buf=res.read()
    if hashlib.sha256(buf).hexdigest()!=digest:raise ValueError('Snapshot mismatch: '+name)
    t=pd.read_csv(io.BytesIO(buf))
    if name=='early':
        t=t.rename(columns=dict(dev_id='dev',issue_id='issue',predicted_time_no_ai='base',predicted_time_ai_allowed='ai',ai_treatment='z',initial_implementation_time='first',post_review_implementation_time='fix'))
        t['status']='complete'
    else:
        t=t.rename(columns=dict(id='issue',developerId='dev',estimatedTimeWithoutAI='base',estimatedTimeWithAI='ai',initialImplementationTime='first',postReviewImplementationTime='fix'))
        t['z']=t.treatmentAssignment.map({'AI-allowed':1,'AI-disallowed':0})
    assert t.issue.is_unique and t.z.isin([0,1]).all()
    flags=t.groupby(['z','status']).size().unstack(fill_value=0).to_dict('index')
    t=t.loc[t.status=='complete'].copy()
    t['known']=t.fix.notna()
    if name=='early':
        t['fix']=t.fix.fillna(t.groupby('z').fix.transform('mean'))
    else:
        t['fix']=t.fix.fillna(0)
    t['total']=t['first']+t.fix
    t=t.loc[(t.total>0)&(t.base>0)].copy()
    assert t[['base','ai','first','fix','total','dev']].notna().all().all() and (t.ai>0).all()
    assert (t[['first','fix']]>=0).all().all()
    t['high']=(3*t.ai<=2*t.base).astype(int)
    return t,flags

def waves(source):
    a,aa=load('early',source);b,bb=load('late',source)
    return {'early':a,'late':b,'late_returning':b[b.isPanelDeveloper],'late_new':b[~b.isPanelDeveloper]},[aa,bb]

def descriptive(g,plan='ai',actual='total'):
    f=g[plan]; y=g[actual]; gap=y-f; sums=gap.groupby(g.dev).sum()
    return dict(n=len(g),developers=g.dev.nunique(),plan_h=f.sum()/60,actual_h=y.sum()/60,
        net_h=gap.sum()/60,net_pct=100*gap.sum()/f.sum(),excess_h=gap.clip(lower=0).sum()/60,
        buffer_h=(-gap).clip(lower=0).sum()/60,late=int((gap>0).sum()),late_pct=100*(gap>0).mean(),
        within=int((gap<=0).sum()),over_2x=int((y>2*f).sum()),MAE_min=gap.abs().mean(),
        median_AE_min=gap.abs().median(),devs_over=int((sums>0).sum()),
        equal_dev_over_pct=100*(gap>0).groupby(g.dev).mean().mean(),
        equal_dev_gap_ratio_pct=100*(sums/f.groupby(g.dev).sum()).mean())
def risk(g):
    # Same tasks, two forecasts. No simulation of time the alternate treatment would have taken.
    y=g.total; a=g.ai; b=g.base
    err=(y-a).abs()-(y-b).abs()
    small=g[a<b]
    rows=np.column_stack([np.ones(len(g)),a,b,y,err,y>a,y>b,(y-a).clip(lower=0),(y-b).clip(lower=0)])
    agg=pd.DataFrame(rows).groupby(g.dev.to_numpy()).sum().to_numpy()
    k=len(agg)
    def scores(mat):
        n,pa,pb,yt,es,oa,ob,ua,ub=mat.T
        return dict(ai_budget_error_pct=(yt/pa-1)*100,base_budget_error_pct=(yt/pb-1)*100,
           ai_over_pct=100*oa/n,base_over_pct=100*ob/n,delta_over_pp=100*(oa-ob)/n,
           MAE_diff_min=es/n,delta_shortfall_min=(ua-ub)/n,weighted_diff_2x_min=(es+ua-ub)/n)
    rng=np.random.default_rng(20261221)
    boot=scores(rng.multinomial(k,[1/k]*k,size=20000)@agg)
    assert boot['ai_budget_error_pct'].shape==(20000,) and np.std(boot['ai_budget_error_pct'])>0
    loo=scores(agg.sum(axis=0)-agg)
    d=dict(ai=descriptive(g),base=descriptive(g,'base'),first_ai=descriptive(g,'ai','first'),
        first_base=descriptive(g,'base','first'),post_h=g.fix.sum()/60,
        over_after_only=int(((g['first']<=a)&(g.total>a)).sum()),
        imputed=int((~g.known).sum()),paired_win=int((err<0).sum()),paired_tie=int((err==0).sum()),
        paired_loss=int((err>0).sum()),same_prediction=int((a==b).sum()),
        fewer_hours=dict(n=len(small),within_ai=int((small.total<=small.ai).sum()),
        between=int(((small.total>small.ai)&(small.total<=small.base)).sum()),above_both=int((small.total>small.base).sum())),
        expected_more=int((a>b).sum()),mean_dev_MAE_diff=err.groupby(g.dev).mean().mean(),
        bootstrap={m:np.percentile(v,[2.5,97.5]).tolist() for m,v in boot.items()},
        leave_one_dev={m:[v.min(),v.max()] for m,v in loo.items()},
        actual_without_imputations=descriptive(g[g.known]),
        excl_top_5pct_duration=descriptive(g[y<=y.quantile(.95)]),
        nonzero_first=descriptive(g[g['first']>0]))
    c1,c0=d['ai'],d['base']
    d['cost_ratio_break_even']=(c0['buffer_h']-c1['buffer_h'])/(c1['excess_h']-c0['excess_h'])
    d['weighted_diff_2x_min']=scores(agg.sum(axis=0))['weighted_diff_2x_min']
    return d

def effect(t,formula='np.log(total) ~ z + np.log(base)',term='z',cluster=False):
    m=smf.ols(formula,t)
    if cluster:
        r=m.fit(cov_type='cluster',cov_kwds=dict(groups=t.dev,use_correction=True),use_t=True)
    else:r=m.fit(cov_type='HC3',use_t=False)
    vals=np.expm1([r.params[term],*r.conf_int().loc[term]])*100
    return dict(n=len(t),allowed=int(t.z.sum()),developers=t.dev.nunique(),pct=vals[0],lo=vals[1],hi=vals[2],p=r.pvalues[term])
def summary(t):
    g=t[t.z==1]; control=t[t.z==0]
    result={'primary_HC3':effect(t),'cluster':effect(t,cluster=True),
        'forecast':risk(g),'control':descriptive(control,'base'),'control_first':descriptive(control,'base','first'),
        'missing_post':int((~t.known).sum())}
    return result
def subgroup(t):
    # Same cutoff in both samples. METR Figure 18 inspired the 1/3 threshold.
    r={'smaller':effect(t[t.high==0],cluster=True),'at_least_third':effect(t[t.high==1],cluster=True)}
    for k,suffix in [('interaction',''),('interaction_fe',' + C(dev)')]:
        r[k]=effect(t,'np.log(total) ~ z*high + np.log(base)'+suffix,'z:high',True)
    return r
def plan_pairs(t):
    # Choose the leading pair by forecast frequency only. Times do not determine the selection.
    g=t[t.z==1]
    counts=g.groupby(['base','ai']).size().sort_values(ascending=False)
    assert counts.iloc[0]>counts.iloc[1]
    b,a=counts.index[0]
    h=g[(g.base==b)&(g.ai==a)]
    return dict(base_min=b,ai_min=a,n=len(h),developers=h.dev.nunique(),
        second_highest_n=counts.iloc[1],actual_min=sorted(h.total.tolist()),
        sum_min=h.total.sum(),median_min=h.total.median(),
        within_ai=int((h.total<=a).sum()),within_base=int((h.total<=b).sum()),
        shift_to_over=int(((g.total>g.ai)&(g.total<=g.base)).sum()),
        shift_to_within=int(((g.total<=g.ai)&(g.total>g.base)).sum()))

def clean(a):
    if isinstance(a,dict):return {str(k):clean(v) for k,v in a.items()}
    if isinstance(a,(list,tuple)):return [clean(v) for v in a]
    if isinstance(a,(np.integer,int)):return int(a)
    if isinstance(a,(np.floating,float)):return round(float(a),6)
    return a
def export(path,results):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=None
        for key,z in results.items():
            for kind,h in [('allowed_ai_plan',z['forecast']['ai']),('allowed_baseline_plan',z['forecast']['base']),('disallowed_baseline_plan',z['control'])]:
                obj=dict(wave=key,group=kind,**h)
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=obj.keys());writer.writeheader()
                writer.writerow(obj)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',type=pathlib.Path,help='Optional local directory with Early and Late subdirectories')
    ap.add_argument('--out',type=pathlib.Path,default=BASE)
    args=ap.parse_args(); args.out.mkdir(exist_ok=True,parents=True)
    tables,flow=waves(args.source)
    result={name:summary(t) for name,t in tables.items()}
    for key in ['early','late']:result[key]['subgroup']=subgroup(tables[key])
    assert [len(t) for t in tables.values()]==[246,827,137,690]
    assert [round(r['primary_HC3']['pct'],1) for r in result.values()]==[18.8,-5.8,-18.1,-3.6]
    result['late']['common_pair']=plan_pairs(tables['late'])
    data=clean(dict(flow=flow,results=result,sources=SOURCES))
    (args.out/'results.json').write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    export(args.out/'totals.csv',data['results'])
    for name,r in data['results'].items():
        print(name,r['primary_HC3'],r['forecast']['ai']['net_pct'])
