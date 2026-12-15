"""Validate SZSE ETF units. Keep reported precision. No use of same-day preliminary figures."""
import json,hashlib,gzip
from decimal import Decimal
from common import np,P,save,write,daily
from fetch_units import PERIODS,check,address
from assemble import read_panel,OLD
from moments import features,predict,HS

# Independent checks from Harvest's mid-year and Q3 reports. Not a forecasting input.
REPORTED={'20260630':1185013233,'20260930':1075013233}
def units(d):
    path=P/'sources_units.jsonl'
    pages=list(map(json.loads,path.read_text().splitlines()))
    manifest={a['tag']:a for a in pages}
    assert len(manifest)==len(pages)
    records={}
    used=0
    for lo,hi in PERIODS:
        j=1
        total=1
        collected=[]
        while j<=total:
            tag=f'{lo}_{hi}_{j}'
            ref=manifest[tag]
            buf=gzip.decompress((P/'raw_units'/(tag+'.json.gz')).read_bytes())
            assert ref['url']==address(lo,hi,j) and ref['sha256']==hashlib.sha256(buf).hexdigest()
            item=check(buf,j)
            assert len(item['data'])==ref['count']
            meta=item['metadata']
            total=meta['pagecount']
            for row in item['data']:
                t=row['size_date']
                assert lo<=t<=hi
                day=t.replace('-','')
                assert day not in records
                reported=Decimal(row['current_size'].replace(',',''))
                records[day]=int(reported*10000)
                collected.append(day)
            used+=1
            j+=1
        assert collected==sorted(collected,reverse=True) and len(collected)==meta['recordcount']
    assert len(manifest)==used and list(d[d>=min(records)])==sorted(records)
    v=np.array([records.get(day,np.nan) for day in d],float)
    assert np.nanmin(v)>0
    return v,meta['footer']

def export():
    d,p=read_panel()
    size,foot=units(d)
    pct=daily(size)
    delta=np.r_[np.nan,np.diff(size)]
    check_points={day:int(size[np.searchsorted(d,day)]-raw) for day,raw in REPORTED.items()}
    # The exchange reports 0.01 x 10^4 units, i.e. 100 units of precision.
    assert all(abs(v)<=50 for v in check_points.values())
    assert np.all(delta[np.isfinite(delta)]%1000000==0)
    f=p['f_159221']
    ix=np.isfinite(f*pct)
    rows=[]
    for t in np.flatnonzero(np.isfinite(size)):
        rows.append(dict(date=d[t],units_rounded=int(size[t]),change_units=int(delta[t]) if np.isfinite(delta[t]) else '',
            change_pct=pct[t] if np.isfinite(pct[t]) else '',pressure_fraction=f[t] if np.isfinite(f[t]) else '',
            first_used=d[t+1] if t+1<len(d) else ''))
    write('szse_units.csv',rows)
    report=dict(first=rows[0]['date'],last=rows[-1]['date'],dates=len(rows),changes=int(np.isfinite(pct).sum()),
          no_change=int((delta==0).sum()),range_change_pct=[float(np.nanmin(pct)),float(np.nanmax(pct))],
          shares_vs_report_difference=check_points,footer=foot,overlap=int(ix.sum()),
          corr_change_pressure=float(np.corrcoef(f[ix],pct[ix])[0,1]),
          manifest_sha=hashlib.sha256((P/'sources_units.jsonl').read_bytes()).hexdigest())
    save('szse_audit.json',report)
    print('validated shares',report,flush=True)
    q={**p,'f_159221':pct}
    feat=features(d,q,'fund','units')
    for h in HS:
        predict(d,q,'fund','units',h,feat)
        with np.load(P/f'fund_units_{h}.npz') as a, np.load(P/f'fund_reference_{h}.npz') as b:
            for k in ['fit','first','last','prior','qlib','buckets','lag']:
                assert np.array_equal(a[k],b[k],equal_nan=True),k

if __name__=='__main__':export()
