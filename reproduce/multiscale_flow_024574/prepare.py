"""Prepare a time-aligned panel without backfilling suspended days or market holidays."""
import csv
import datetime as dt
import gzip
import hashlib
import json
import math
import re
from fractions import Fraction as F
from pathlib import Path

P=Path(__file__).resolve().parent
RAW=P/'raw'
C=json.loads((P/'design.json').read_text())
STOCKS=[code for pair in C['stock_pairs'] for code in pair]
SECTORS=C['sector_total_return']
MARKET=C['benchmark_total_return']


def save(name,value):
    (P/name).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def official_fund(dates):
    with (RAW/'daily.csv').open() as file: rows=list(csv.DictReader(file))
    checks=json.loads((RAW/'data_checks.json').read_text())
    calendar=[d for d in dates if d>='20250805']
    assert [r['day'].replace('-','') for r in rows]==calendar[1:]
    levels={}
    for code,key in [('024574','fund'),('159221','etf')]:
        data=gzip.decompress((RAW/f'official_{code}.html.gz').read_bytes())
        assert hashlib.sha256(data).hexdigest()==checks[key]['official_sha256']
        cells=re.findall(r'<td[^>]*>\s*([0-9-]+)\s*</td>\s*<td[^>]*>\s*([\d.]+)\s*</td>\s*<td[^>]*>\s*([\d.]+)\s*</td>',data.decode(),re.I)
        nav={d.replace('-',''):(F(a),F(b)) for d,a,b in cells if len(d)==10}
        assert sorted(d for d in nav if calendar[0]<=d<=calendar[-1])==calendar
        levels[code]={calendar[0]:1.}
        for row,prev,day in zip(rows,calendar,calendar[1:]):
            r=(nav[day][1]-nav[prev][1])/nav[prev][0]
            assert r==F(row[key+'_return']) and nav[day][0]==F(row[key+'_nav'])
            levels[code][day]=levels[code][prev]*float(1+r)
    return levels


def csi_table(rows,code,dates=None):
    assert len({r['tradeDate'] for r in rows})==len(rows)
    assert all(r['indexCode']==code and math.isfinite(r['close']) and r['close']>0 for r in rows)
    data={r['tradeDate']:r for r in rows if C['start']<r['tradeDate']<=C['end']}
    if dates is None:dates=sorted(data)
    extras=sorted(set(data)-set(dates))
    assert all(d=='20180618' and data[d]['tradingVol']==data[d]['tradingValue']==0 for d in extras)
    assert not set(dates)-set(data),(code,sorted(set(dates)-set(data)))
    errors=[abs(100*(data[d]['close']/data[prev]['close']-1)-data[d]['changePct']) for prev,d in zip(dates,dates[1:])]
    assert max(errors)<.02,(code,max(errors))
    return {d:data[d]['close'] for d in dates},dict(name=data[dates[-1]]['indexNameCnAll'],days=len(dates),
            extra_closed_dates=extras,max_daily_discrepancy_pp=max(errors))


def stock_table(raw,code,dates):
    assert raw['code']==code
    prices={}
    errors=[]
    previous=raw['preKPrice']
    for line in raw['klines']:
        parts=line.split(',')
        day=parts[0].replace('-','')
        o,c,h,l,vol=map(float,parts[1:6])
        assert day not in prices and 0<l<=min(o,c)<=max(o,c)<=h and vol>0,(code,day,line)
        if previous:
            errors.append((abs(100*(c/previous-1)-float(parts[8])),day))
        prices[day]=c
        previous=c
    assert list(prices)==sorted(prices) and not set(prices)-set(dates)
    assert min(prices)==dates[0] and max(prices)==dates[-1],(code,min(prices),max(prices))
    assert max(errors)[0]<.02,(code,max(errors))
    return prices,dict(name=raw['name'],days=len(prices),missing=sorted(set(dates)-set(prices)),
                       max_daily_discrepancy_pp=max(errors)[0])


def run():
    manifest={rec['tag']:rec for rec in map(json.loads,(P/'manifest.jsonl').read_text().splitlines())}
    def read(code):
        body=gzip.decompress((RAW/f'{code}.json.gz').read_bytes())
        assert hashlib.sha256(body).hexdigest()==manifest[code]['sha256']
        return json.loads(body)['data']
    cal,cal_info=csi_table(read('000300'),'000300')
    dates=sorted(cal)
    assert dates[-1]==C['end'] and all(dt.datetime.strptime(d,'%Y%m%d').weekday()<5 for d in dates)
    prior=json.loads((RAW/'calendar_reference.json').read_text())['dates']
    assert prior==[d for d in dates if d<=prior[-1]]
    # The paired official NAVs independently check the recent trading calendar.
    prices=official_fund(dates)
    audit={'reference_calendar':cal_info,'fund_dates':len(prices['024574']),'sources':{}}
    for code in [MARKET,*SECTORS]:
        prices[code],audit['sources'][code]=csi_table(read(code),code,dates)
    for code in STOCKS:
        prices[code],audit['sources'][code]=stock_table(read(code),code,dates)
        unadjusted=read('unadjusted_'+code)
        assert unadjusted['code']==code
        intraday={}
        for line in unadjusted['klines']:
            fields=line.split(',')
            d=fields[0].replace('-','')
            o,c,h,l,vol=map(float,fields[1:6])
            assert d not in intraday and 0<l<=min(c,o)<=max(c,o)<=h and vol>0
            intraday[d]=100*(c/o-1)
        assert list(intraday)==list(prices[code])
        prices['intraday_'+code]=intraday
    with (P/'panel.csv').open('w',newline='') as fp:
        writer=csv.writer(fp)
        writer.writerow(['date',*prices])
        for day in dates:writer.writerow([day,*[series.get(day,'') for series in prices.values()]])
    save('quality.json',audit)
    print(len(dates),dates[0],dates[-1],'fund NAVs',audit['fund_dates'])
    print([(code,v['name'],v['days']) for code,v in audit['sources'].items()])


if __name__=='__main__':run()
