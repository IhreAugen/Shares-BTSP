"""Fetch only missing raw responses. Replay does not need a network connection."""
import gzip
import hashlib
import json
import subprocess
from datetime import datetime,timezone
from pathlib import Path
from urllib.parse import urlencode

P=Path(__file__).resolve().parent
CONFIG=json.loads((P/'design.json').read_text())
RAW=P/'raw'
CSI='https://www.csindex.com.cn/csindex-home/perf/index-perf'
DAILY='https://push2his.eastmoney.com/api/qt/stock/kline/get'


def endpoint(code,start,end,adjusted=2):
    if code.startswith('H') or code=='000300':
        return CSI+'?'+urlencode(dict(indexCode=code,startDate=start,endDate=end))
    market='1.' if code.startswith('6') else '0.'
    return DAILY+'?'+urlencode(dict(secid=market+code,fields1='f1,f2,f3,f4,f5,f6',
             fields2='f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61',klt=101,
             fqt=adjusted,beg=start,end=end),safe=',')


def acquire(code,start,end,tag=None,adjusted=2):
    RAW.mkdir(exist_ok=True)
    name=tag or code
    path=RAW/(name+'.json.gz')
    if path.exists():return
    url=endpoint(code,start,end,adjusted)
    cmd=['curl','-fsSL','--max-time','32','--compressed','-A','Mozilla/5.0',
         '-e','https://www.csindex.com.cn/' if url.startswith(CSI) else 'https://quote.eastmoney.com/',url]
    task=subprocess.run(cmd,capture_output=True)
    try:
        task.check_returncode()
        response=json.loads(task.stdout)
        raw=response['data']
        if url.startswith(CSI):
            assert response['code']=='200' and raw and all(z['indexCode']==code for z in raw)
            series=raw
            title=raw[0]['indexNameCn']
            first,last=raw[0]['tradeDate'],raw[-1]['tradeDate']
        else:
            assert response['rc']==0 and raw['code']==code
            series=raw['klines']
            title=raw['name']
            first,last=series[0][:10],series[-1][:10]
    except Exception as exc:
        error=dict(code=code,url=url,error=str(exc),stderr=task.stderr.decode()[:350],size=len(task.stdout))
        with (P/'fetch_errors.jsonl').open('a') as file:file.write(json.dumps(error)+'\n')
        print('fetch failed',code,error['stderr'],error['error'][:160],flush=True)
        if '429' in error['stderr']:raise
        return
    rec=dict(code=code,name=title,rows=len(series),first=first,last=last,url=url,
             downloaded_utc=datetime.now(timezone.utc).isoformat(),sha256=hashlib.sha256(task.stdout).hexdigest())
    path.write_bytes(gzip.compress(task.stdout,mtime=0))
    with (P/'manifest.jsonl').open('a') as file:
        file.write(json.dumps(dict(tag=name,**rec),ensure_ascii=False)+'\n')
    print(name,title,len(series),first,last,flush=True)


if __name__=='__main__':
    codes=['000300',CONFIG['benchmark_total_return'],*CONFIG['sector_total_return']]
    codes.extend(code for pair in CONFIG['stock_pairs'] for code in pair)
    for code in codes:acquire(code,CONFIG['start'],CONFIG['end'])
    for pair in CONFIG['stock_pairs']:
        for code in pair:
            acquire(code,CONFIG['start'],CONFIG['end'],tag='unadjusted_'+code,adjusted=0)
    for pair in json.loads((P/'replication_design.json').read_text())['pairs']:
        for code in pair:acquire(code,CONFIG['start'],CONFIG['end'])
