"""Build the portable reading copy and the local research archive."""
from pathlib import Path
import json,re,zipfile,html
from markdown_it import MarkdownIt
root=Path(__file__).resolve().parent
data=json.loads((root/'results.json').read_text())['results']
md=MarkdownIt().enable('table')
def read(k):return (root/k).read_text()
def num(v):
    return f'{v:,.1f}'.replace(',',' ').replace('.',',').removesuffix(',0')
def card(w):
    f=data[w]['forecast']
    return {'a':f['ai'],'b':f['base'],'cut':f['cost_ratio_break_even']}
late=card('late')
tpl=read('layout.html')
def chart():
    rows=[('Оценка с ИИ',late['a']['plan_h'],'a'),('Оценка без ИИ',late['b']['plan_h'],'b'),('Записано автором',late['a']['actual_h'],'c')]
    return '<figure><h3>Два прогноза на одни и те же 460 задач</h3>'+''.join(f'<div class="row"><span>{k}</span><b>{num(round(v))} ч</b></div><div class="bar"><i class="{css}" style="width:{v/rows[2][1]*100:.3f}%"></i></div>' for k,v,css in rows)+'<figcaption>Поздняя волна METR. Во всех трёх строках одни и те же задачи с разрешённым ИИ. Суммы округлены до часа.</figcaption></figure>'
def bins():
    raw= data['late']['forecast']['fewer_hours']
    arr=[(raw['within_ai'],'Уложились в обе оценки','c'),(raw['between'],'Хватило бы только базового плана','b'),(raw['above_both'],'Превысили оба прогноза','a')]
    return '<figure><h3>Когда разработчик ожидал сэкономить время</h3><div class="bar split">'+''.join(f'<i class="{c}" style="width:{n/raw["n"]*100:.3f}%">{n}</i>' for n,l,c in arr)+'</div>'+''.join(f'<div class="key"><i class="{c}"></i><span>{l}</span><b>{num(100*n/raw["n"])}%</b></div>' for n,l,c in arr)+'<figcaption>338 задач, для которых предварительный прогноз с ИИ был меньше базового.</figcaption></figure>'
def render(k):
    s=read(k)
    if k=='README.md':
        s=s.split('[Обзор дополнительных исследований]')[0]
        s=s.replace('## Почему мы сравнили','%FCCHART%\n\n## Почему мы сравнили').replace('## Где появились','%FCMODEL%\n\n## Где появились').replace('### Можно ли хотя','%FCBINS%\n\n### Можно ли хотя')
    if k=='methods.md':
        s=s.replace('Из этой папки в отдельном окружении','В папке с исходниками в отдельном окружении')
    txt=md.render(s).replace('<table>','<div class="tbl"><table>').replace('</table>','</table></div>')
    return txt
main=render('README.md').replace('<p>%FCCHART%</p>',chart()).replace('<p>%FCBINS%</p>',bins()).replace('<p>%FCMODEL%</p>',read('model.html'))
out=tpl.replace('__MAIN__',main).replace('__READING__',render('evidence.md')).replace('__METHODS__',render('methods.md')).replace('__VALUES__',json.dumps({k:card(k) for k in ['early','late','late_new','late_returning']}))
out=out.replace('<a href=', '<a target="_blank" rel="nofollow noopener noreferrer" href=')
assert not re.search(r'%FC[A-Z]+%|__[A-Z]+__',out)
(root/'report.html').write_text(out)
files=['README.md','evidence.md','methods.md','analyze.py','verify.py','render.py','model.html','layout.html','report.html','requirements.txt','results.json','totals.csv']
with zipfile.ZipFile(root/'firecode-estimates.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in files:z.write(root/f,'firecode-estimates/'+f)
print('Report built;',len(files),'files archived.')
