"""Recreate effects.csv from the authors' snapshot. No code from the snapshot is executed."""
from pathlib import Path
import csv,sys,hashlib,openpyxl
from collections import Counter
root=Path(__file__).resolve().parent
src=Path(sys.argv[1])
a=src/'Plots/all_computed_effect_sizes.xlsx'
b=src/'Data/data_productivity.xlsx'
c=src/'Data/bias_results.csv'
def read(p):
    rows=list(openpyxl.load_workbook(p,data_only=True).active.values)
    return {(r[0],r[1]):dict(zip(rows[0],r)) for r in rows[1:] if r[0]}
with c.open(encoding='utf-8-sig')as f:
    bias={(x['study_id'],x['report_id']):x for x in csv.DictReader(f,delimiter=';')}
meta=read(b)
data=[]
for domain,s,n,method,is_g,yi,vi,g,v in list(openpyxl.load_workbook(a,data_only=True).active.values)[1:]:
    if domain!='Productivity':continue
    m=meta[s,n]; risk=bias[s,n]
    outcome=m['outcome_variable'].lower()
    metric='time' if 'time' in outcome else 'commits' if 'commits' in outcome else 'lines'
    assert 'time' in outcome or 'commits' in outcome or outcome=='code output'
    data.append([s,n,risk['author'],risk['year'],m['setting'],m['participant_level'],metric,m['study_method'],risk['overall_risk'],g,v,m['doi']])
assert len(data)==16
with (root/'effects.csv').open('w',encoding='utf-8-sig',newline='')as f:
    w=csv.writer(f);w.writerow('study report author year setting sample metric design risk g var url'.split());w.writerows(data)
for p in (a,b,c):print(hashlib.sha256(p.read_bytes()).hexdigest(),p.relative_to(src))
