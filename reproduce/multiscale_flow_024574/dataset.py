"""Validate all price snapshots and build the input arrays, never fill missing prices."""
import json, gzip, hashlib
from common import P, np, STOCKS, SECTORS, MARKET, read, save, daily
from prepare import stock_table

PLAN=json.loads((P/'protocol.json').read_text())
LAGS=PLAN['lags']
HORIZONS=PLAN['horizons']
GROUPS={'A':STOCKS,'B':sum(json.loads((P/'replication_design.json').read_text())['pairs'],[]),
        'C':PLAN['new_group_C']}
EQUITIES=sum(GROUPS.values(),[])
FUND=['024574','159221',*SECTORS]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def universe():
    dates,prices=read()
    assert len(set(EQUITIES))==30 and dates[-1]==PLAN['as_of']
    sig=json.loads((P/'signal_snapshot.json').read_text())['sha256']
    for name in ['panel.csv','raw/daily.csv','forecast.py','common.py','prepare.py','design.json','fund_forecasts.csv']:
        assert sha(P/('previous_fund.csv' if name=='fund_forecasts.csv' else name))==sig[name],name
    records=[json.loads(r) for r in (P/'manifest.jsonl').read_text().splitlines()]
    manifest={r['tag']:r for r in records}
    assert len(records)==len(manifest)==72
    def snapshot(tag):
        data=gzip.decompress((P/'raw'/(tag+'.json.gz')).read_bytes())
        assert hashlib.sha256(data).hexdigest()==manifest[tag]['sha256']
        return json.loads(data)['data']
    audit={}
    for code in EQUITIES:
        close,audit[code]=stock_table(snapshot(code),code,list(dates))
        x=np.array([close.get(d,np.nan) for d in dates])
        if code in prices:assert np.array_equal(x,prices[code],equal_nan=True)
        prices[code]=x
        raw=snapshot('unadjusted_'+code)
        assert raw['code']==code
        alpha,intra={},{}
        for line in raw['klines']:
            parts=line.split(',')
            day=parts[0].replace('-','')
            op,cl,hi,lo,volume=map(float,parts[1:6])
            assert 0<lo<=min(op,cl)<=max(op,cl)<=hi and volume>0 and day not in alpha
            alpha[day]=(cl-op)/(hi-lo+.001)
            intra[day]=100*(cl/op-1)
        assert list(alpha)==list(close)
        prices['alpha_'+code]=np.array([alpha.get(d,np.nan) for d in dates])
        prices['intra_'+code]=np.array([intra.get(d,np.nan) for d in dates])
    return dates,prices,audit

def matrix(prices,codes):
    return np.column_stack([prices[c] for c in codes])

if __name__=='__main__':
    d,p,q=universe()
    print('calendar',len(d),d[0],d[-1])
    print('stock gaps',[(k,len(v['missing'])) for k,v in q.items()])
    save('all_sources.json',dict(stocks=q,protocol_sha=sha(P/'protocol.json'),
         old_panel_sha=sha(P/'panel.csv'),manifest_sha=sha(P/'manifest.jsonl')))
