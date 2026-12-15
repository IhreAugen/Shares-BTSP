"""Write a one-time prospective check. All old, primary and diagnostic signals remain separate."""
from common import np,P,save
from moments import HS
from datetime import datetime,timezone
import csv,json,hashlib
def digest(file):return hashlib.sha256((P/file).read_bytes()).hexdigest()
def material():
    files=['study_plan.json','additional_plan.json','cleaning.json','manifest.jsonl','sources_new.jsonl','sources_units.jsonl',
     'assemble.py','moments.py','restricted.py','fund_shares.py','fourth.py','rank_flow.py','supplement_scores.py']
    pred=[]
    for tag in ['strict','units']:
        for h in HS:
            file=f'fund_{tag}_{h}_predictions.csv'
            files.append(file)
            with (P/file).open() as f:row=list(csv.DictReader(f))[-1]
            assert row['day']=='20261211' and row['flow_end']=='20261210' and not row['end'] and not row['actual']
            pred.append(dict(variant=tag,h=h,**row))
    for name in ['stock','external']:
        files.append(f'{name}_strict_5.npz')
    return dict(info='Only for subsequent scoring. Unknown future price changes at creation. Cumulative total returns in percentage points.',
        as_of='20261211',primary='strict:mix4, 5d. units:linear and rv are exploratory. Do not choose retrospectively.',
        forecasts=pred,sha256={s:digest(s) for s in files})
def run():
    path=P/'prospective_20261211.json'
    m=material()
    if path.exists():
        raw=json.loads(path.read_text())
        date=raw.pop('created_utc')
        assert raw==m
        print('verified locked predictions',date)
    else:
        save(path.name,dict(created_utc=datetime.now(timezone.utc).isoformat(),**m))
        print('saved prospective forecasts',digest(path.name))
if __name__=='__main__':run()
