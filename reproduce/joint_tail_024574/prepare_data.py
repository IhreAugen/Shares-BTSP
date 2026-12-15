"""Reparse the frozen source snapshots and compare the historical NAV versions."""
import csv
import datetime as dt
import gzip
import hashlib
import json
import re
from fractions import Fraction as F
from pathlib import Path

P = Path(__file__).resolve().parent
BASE = P.parent / 'fcf_bootstrap_v0_2'
START = '2025-08-05'  # start of uninterrupted exchange-day NAVs
END = '2026-11-24'
TRAIN_END = '2026-11-23'
DIV = {'2025-11-14': F('0.0033'), '2026-02-13': F('0.0054')}
SOURCES = {
    'official_20261125.html.gz': 'https://www.jsfund.cn/Services/cn/jsp/product/NavHistory.jsp?FundCode=024574&SiteID=1',
    'cfi_20261125.html.gz': 'https://quote.cfi.cn/jjjz/177734/024574.html',
    'eastmoney_20261125.js.gz': 'https://fund.eastmoney.com/pingzhongdata/024574.js?v=20261125',
}
CLOSURES = [('2025-10-01','2025-10-08'),('2026-01-01','2026-01-03'),
            ('2026-02-15','2026-02-23'),('2026-04-04','2026-04-06'),('2026-05-01','2026-05-05'),
            ('2026-06-19','2026-06-21'),('2026-09-25','2026-09-27'),('2026-10-01','2026-10-07')]


def nav_table(text):
    pat = (r'<td[^>]*>\s*(\d{4}-\d{2}-\d{2})\s*</td>\s*'
           r'<td[^>]*>\s*(\d+\.\d+)\s*</td>\s*<td[^>]*>\s*(\d+\.\d+)\s*</td>')
    rows = re.findall(pat,text,re.I)
    assert rows and len({d for d,_,_ in rows}) == len(rows)
    return dict(sorted((d,(v,a)) for d,v,a in rows))


def run():
    raw = {f:gzip.decompress((P/f).read_bytes()) for f in SOURCES}
    nav = nav_table(raw['official_20261125.html.gz'].decode('utf8'))
    cfi = nav_table(raw['cfi_20261125.html.gz'].decode('gb18030',errors='replace'))
    east = raw['eastmoney_20261125.js.gz'].decode('utf-8-sig')
    assert re.search(r'fS_code\s*=\s*"024574"',east)
    js = re.search(r'var Data_netWorthTrend\s*=\s*(\[.*?\]);',east)
    cn = dt.timezone(dt.timedelta(hours=8))
    daily = {dt.datetime.fromtimestamp(r['x']/1000,cn).date().isoformat(): F(str(r['y']))
             for r in json.loads(js[1])}
    with (BASE/'nav_official_full_to_20261123.csv').open() as f:
        historical = {r['date']:(r['nav'],r['cumulative_nav']) for r in csv.DictReader(f)}
    assert historical == {d:r for d,r in nav.items() if d<=TRAIN_END}
    assert all(F(nav[d][0]) == daily[d] for d in nav.keys() & daily.keys())
    assert all(tuple(map(F,nav[d]))==tuple(map(F,cfi[d])) for d in nav.keys() & cfi.keys())
    assert END in nav.keys() & daily.keys() & cfi.keys()
    dates = [d for d in nav if START<=d<=END]
    first,last = map(dt.date.fromisoformat,[START,END])
    span = [first+dt.timedelta(days=i) for i in range((last-first).days+1)]
    expected = [d.isoformat() for d in span if d.weekday()<5 and
                not any(lo<=d.isoformat()<=hi for lo,hi in CLOSURES)]
    assert dates==expected and all(F(nav[d][0])>0 for d in dates)
    for d0,d1 in zip(dates,dates[1:]):
        delta = (F(nav[d1][1])-F(nav[d1][0]))-(F(nav[d0][1])-F(nav[d0][0]))
        assert delta == DIV.get(d1,0)
    with (P/'nav.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['date','nav','cumulative_nav','cash_per_unit'])
        w.writerows((d,*nav[d],format(float(DIV.get(d,0)),'.4f')) for d in dates)
    info = dict(sources={name:{'url':url,'sha256_raw':hashlib.sha256(raw[name]).hexdigest()}
                         for name,url in SOURCES.items()},
                archival_official_matches=len(historical),newest_official=max(nav),
                overlap_cfi=len(nav.keys() & cfi.keys()),overlap_eastmoney=len(nav.keys() & daily.keys()),
                first_contiguous=START,through=END,contiguous_navs=len(dates),gaps=0,
                pre_daily_records=[d for d in nav if d<START],
                new_rows={d:nav[d] for d in dates if d>TRAIN_END},cash_per_unit={d:str(v) for d,v in DIV.items()},
                cash_notices=['https://pdf.dfcfw.com/pdf/H2_AN202511121779734624_1.pdf',
                              'https://pdf.dfcfw.com/pdf/H2_AN202602111819867060_1.pdf'],
                other_retrievals=['Eastmoney legacy F10DataApi timed out. Successful independent Eastmoney and CFI snapshots included.'])
    (P/'data_checks.json').write_text(json.dumps(info,indent=2))
    print({key:info[key] for key in ['archival_official_matches','overlap_cfi','overlap_eastmoney','new_rows','contiguous_navs']})


if __name__=='__main__':
    run()
