"""One post-close lookup, or an offline replay of the official source snapshot."""
import argparse
import datetime as dt
import gzip
import hashlib
import json
import re
import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

P=Path(__file__).resolve().parent
PRIOR=P.parent/'joint_tail_024574'
sys.path.insert(0,str(PRIOR))
from prepare_data import nav_table

TZ=dt.timezone(dt.timedelta(hours=8))
OFFICIAL='https://www.jsfund.cn/Services/cn/jsp/product/NavHistory.jsp?FundCode=024574&SiteID=1'
CFI='https://quote.cfi.cn/jjjz/177734/024574.html'


def get(url):
    return subprocess.run(['curl','-fLsS','--connect-timeout','7','--max-time','25',
                          '-A','Mozilla/5.0',url],capture_output=True,check=True).stdout


def append_check(item):
    with (P/'close_checks.jsonl').open('a') as log:
        log.write(json.dumps(item,ensure_ascii=False)+'\n')


def verify_eastmoney(score, lock):
    path=P/'close_eastmoney.js.gz'
    raw=gzip.decompress(path.read_bytes())
    text=raw.decode('utf-8-sig')
    assert re.search(r'fS_code\s*=\s*"024574"',text)
    def series(name):
        match=re.search('var '+name+r'\s*=\s*(\[.*?\]);',text)
        return json.loads(match[1])
    def day(ms):
        return dt.datetime.fromtimestamp(ms/1000,TZ).date().isoformat()
    unit={day(v['x']):F(str(v['y'])) for v in series('Data_netWorthTrend')}
    cumulative={day(t):F(str(val)) for t,val in series('Data_ACWorthTrend')}
    for date,u,cum in [(score['date'],score['nav'],score['cumulative']),
                       (lock['cutoff'],lock['prior_nav'],lock['prior_cumulative'])]:
        assert (unit[date],cumulative[date])==(F(u),F(cum))
    assert (unit[score['date']]/unit[lock['cutoff']]-1)==F(score['return_exact'])
    evidence=dict(source='https://fund.eastmoney.com/pingzhongdata/024574.js?v=202611252135',
                  sha256=hashlib.sha256(raw).hexdigest(),dates=[lock['cutoff'],score['date']],
                  unit_and_cumulative_nav_match=True,return_matches=True)
    (P/'close_crosscheck.json').write_text(json.dumps(evidence,indent=2))


def result(table, lock, seen):
    day,prior=lock['day'],lock['cutoff']
    old_nav,old_total=map(F,table[prior])
    nav,total=map(F,table[day])
    assert old_nav==F(lock['prior_nav']) and old_total==F(lock['prior_cumulative'])
    offset_change=(total-nav)-(old_total-old_nav)
    if offset_change!=0:
        raise ValueError(f'Change in cumulative-minus-unit NAV: {offset_change}. Verify the corporate action before scoring.')
    ret=(nav-old_nav)/old_nav
    hit=ret<=F(-2,100)
    assert hit==(nav<=F(lock['threshold_wealth_exact']))
    return dict(date=day,prior=prior,source=OFFICIAL,first_observed_at=seen,
                earlier_nav=table[prior][0],nav=table[day][0],cumulative=table[day][1],
                cash_offset_change=str(offset_change),return_exact=str(ret),return_percent=float(100*ret),
                fell_at_least_two_percent=hit,preclose_upper_percent=100*float(F(lock['today_robust_exact'])))


def process(offline=False):
    lock=json.loads((P/'preclose_lock.json').read_text())
    assert hashlib.sha256((P/'ranges.json').read_bytes()).hexdigest()==lock['ranges_sha256']
    assert hashlib.sha256((PRIOR/'nav.csv').read_bytes()).hexdigest()==lock['input_sha256']
    now=dt.datetime.now(TZ)
    day=lock['day']
    rawfile=P/'close_official.html.gz'
    outfile=P/'close_result.json'
    if offline or outfile.exists():
        saved=json.loads(outfile.read_text())
        raw=gzip.decompress(rawfile.read_bytes())
        table=nav_table(raw.decode('utf-8'))
        assert all(saved[k]==v for k,v in result(table,lock,saved['first_observed_at']).items())
        assert saved['official_sha256']==hashlib.sha256(raw).hexdigest()
        if saved.get('secondary_status')=='matched':
            other=gzip.decompress((P/'close_cfi.html.gz').read_bytes())
            assert hashlib.sha256(other).hexdigest()==saved['secondary_sha256']
            assert nav_table(other.decode('gb18030',errors='replace'))[day]==table[day]
        if (P/'close_eastmoney.js.gz').exists():
            verify_eastmoney(saved,lock)
        print(json.dumps(saved,ensure_ascii=False))
        return
    if now<dt.datetime.fromisoformat(f'{day}T15:00:00+08:00'):
        raise SystemExit('Before the close; no HTTP request was made.')
    checked=now.isoformat(timespec='seconds')
    try:
        raw=get(OFFICIAL)
        table=nav_table(raw.decode('utf-8'))
    except Exception as exc:
        append_check(dict(time=checked,status='source_error',error=repr(exc)))
        raise
    if day not in table:
        append_check(dict(time=checked,status='not_yet_listed',latest=max(table)))
        print('Official NAV not listed for',day,'; latest date',max(table))
        raise SystemExit(3)
    score=result(table,lock,checked)
    rawfile.write_bytes(gzip.compress(raw,mtime=0))
    score['official_sha256']=hashlib.sha256(raw).hexdigest()
    try:
        other=get(CFI)
        secondary=nav_table(other.decode('gb18030',errors='replace'))
        if day in secondary and secondary[day]!=table[day]:
            raise ValueError('Conflicting secondary values: '+str(secondary[day]))
        if day in secondary:
            score.update(secondary_status='matched',secondary_source=CFI,secondary_sha256=hashlib.sha256(other).hexdigest())
            (P/'close_cfi.html.gz').write_bytes(gzip.compress(other,mtime=0))
        else:
            score['secondary_status']='still lists '+max(secondary)
    except (OSError,subprocess.SubprocessError,AssertionError) as exc:
        score['secondary_status']=repr(exc)
    outfile.write_text(json.dumps(score,ensure_ascii=False,indent=2))
    append_check(dict(time=checked,status='published',day=day))
    print(json.dumps(score,ensure_ascii=False))


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--offline',action='store_true')
    process(args.parse_args().offline)
