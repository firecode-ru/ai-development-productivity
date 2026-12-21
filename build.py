from pathlib import Path
import json,csv
root=Path(__file__).resolve().parent
result=json.loads((root/'summary.json').read_text())
with (root/'effects.csv').open(encoding='utf-8-sig')as f:rows=list(csv.DictReader(f))
data={'stats':{k:v['0.5'] for k,v in result.items() if '0.5' in v},'rows':rows}
(root/'docs/index.html').write_text((root/'reader.in').read_text().replace('/*DATA*/',json.dumps(data,ensure_ascii=False).replace('<','\\u003c')))
