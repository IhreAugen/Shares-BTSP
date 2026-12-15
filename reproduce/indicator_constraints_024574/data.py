"""Rebuild aligned investor returns from frozen Harvest NAVs and check the vendor series."""
import csv
import datetime as dt
import gzip
import hashlib
import json
import re
import sys
from fractions import Fraction as F
from pathlib import Path

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P.parent/'joint_tail_024574'))
from prepare_data import CLOSURES, nav_table


def rows_for(code, dates):
    official = gzip.decompress((P/f'official_{code}.html.gz').read_bytes())
    mirror = gzip.decompress((P/f'east_{code}.js.gz').read_bytes())
    nav = nav_table(official.decode())
    assert sorted(d for d in nav if dates[0]<=d<=dates[-1])==dates
    text=mirror.decode('utf-8-sig')
    assert re.search(r'fS_code\s*=\s*"'+code+'"',text)
    tz=dt.timezone(dt.timedelta(hours=8))
    def date(stamp):
        return dt.datetime.fromtimestamp(stamp/1000,tz).date().isoformat()
    def series(name):
        return json.loads(re.search(r'var '+name+r'\s*=\s*(\[.*?\]);',text)[1])
    unit={date(r['x']):r for r in series('Data_netWorthTrend')}
    cumulative={date(t):F(str(v)) for t,v in series('Data_ACWorthTrend')}
    data={}
    offsets={}
    daily_rounding_max=F(0)
    for i,d in enumerate(dates):
        u,s=map(F,nav[d])
        assert u>0 and u==F(str(unit[d]['y'])) and s==cumulative[d]
        if i:
            u0,s0=map(F,nav[dates[i-1]])
            cash=(s-u)-(s0-u0)
            if cash:
                assert cash>0 and '分红' in unit[d]['unitMoney']
                offsets[d]=str(cash)
            r=(u+cash)/u0-1
            assert r==(s-s0)/u0
            discrepancy=abs(100*r-F(str(unit[d]['equityReturn'])))
            daily_rounding_max=max(discrepancy,daily_rounding_max)
            data[d]=(str(r),nav[d][0],nav[d][1],str(cash))
    assert daily_rounding_max <= F(5,1000)
    info=dict(official=f'https://www.jsfund.cn/Services/cn/jsp/product/NavHistory.jsp?FundCode={code}&SiteID=1',
              vendor=f'https://fund.eastmoney.com/pingzhongdata/{code}.js?v=20261211',
              official_sha256=hashlib.sha256(official).hexdigest(),vendor_sha256=hashlib.sha256(mirror).hexdigest(),
              matching_unit_and_cumulative_NAVs=len(dates),cash_per_unit=offsets,
              max_vendor_return_difference_in_pp=float(daily_rounding_max))
    return data,info


def run():
    first,last=dt.date(2025,8,5),dt.date(2026,12,10)
    calendar=[first+dt.timedelta(days=i) for i in range((last-first).days+1)]
    dates=[d.isoformat() for d in calendar if d.weekday()<5 and not any(a<=d.isoformat()<=b for a,b in CLOSURES)]
    fund,fc=rows_for('024574',dates)
    etf,ec=rows_for('159221',dates)
    assert list(fund)==list(etf)
    with (P/'daily.csv').open('w',newline='') as dest:
        w=csv.writer(dest)
        w.writerow(['day','fund_return','fund_nav','fund_cumulative','fund_cash','etf_return','etf_nav','etf_cumulative','etf_cash'])
        w.writerows([d,*fund[d],*etf[d]] for d in fund)
    with (P.parent/'fcf_bootstrap_v0_2'/'returns_h1.csv').open() as src:
        original=list(csv.DictReader(src))
    assert len(original)==49 and all(100*F(fund[r['end_date']][0])==F(r['return_pct_exact']) for r in original)
    (P/'data_checks.json').write_text(json.dumps(dict(first=dates[0],last=dates[-1],returns=len(fund),
        fund=fc,etf=ec,original_49_match=True),indent=2))
    print(len(dates),'matched NAV dates each;',len(fund),'paired total returns',fc['max_vendor_return_difference_in_pp'],ec['max_vendor_return_difference_in_pp'])


if __name__=='__main__':
    run()
