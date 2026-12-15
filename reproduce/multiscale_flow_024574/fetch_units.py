"""Serial SZSE fund-share snapshots. Exact data frozen for offline re-analysis."""
from pathlib import Path
from datetime import datetime,timezone
import gzip,hashlib,subprocess,json,sys
P=Path(__file__).resolve().parent
OUT=P/'raw_units'
PERIODS=[('2025-05-01','2025-09-30'),('2025-10-01','2026-03-31'),
         ('2026-04-01','2026-09-30'),('2026-10-01','2026-12-11')]
REF='https://www.szse.cn/market/fund/volume/etf/index.html'

def address(lo,hi,j):
    return ('https://www.szse.cn/api/report/ShowReport/data?SHOWTYPE=JSON&CATALOGID=scsj_fund_jjgm'
           f'&jjlb=ETF&txtDm=159221&txtStart={lo}&txtEnd={hi}&PAGENO={j}')

def check(buf,j):
    item=json.loads(buf)[0]
    meta=item['metadata']
    assert meta['pageno']==j and meta['catalogid']=='scsj_fund_jjgm'
    assert '万份' in meta['cols']['current_size']
    assert item['data'] and all(x['fund_code'].strip()=='159221' for x in item['data'])
    return item

def fetch():
    OUT.mkdir(exist_ok=True)
    manifest=P/'sources_units.jsonl'
    have={rec['tag']:rec for rec in map(json.loads,manifest.read_text().splitlines())} if manifest.exists() else {}
    for lo,hi in PERIODS:
        j=1
        pages=1
        while j<=pages:
            tag=f'{lo}_{hi}_{j}'
            raw=OUT/(tag+'.json.gz')
            url=address(lo,hi,j)
            if tag in have:
                buf=gzip.decompress(raw.read_bytes())
                assert have[tag]['sha256']==hashlib.sha256(buf).hexdigest()
                a=check(buf,j)
            else:
                tmp=P/'raw_new/probe_szse'
                if lo=='2026-10-01' and j==1 and tmp.exists():
                    buf=tmp.read_bytes()
                    time=datetime.fromtimestamp(tmp.stat().st_mtime,timezone.utc).isoformat()
                else:
                    buf=subprocess.check_output(['curl','-fsSL','--compressed','--max-time','25','-A','Mozilla/5.0','-e',REF,url])
                    time=datetime.now(timezone.utc).isoformat()
                a=check(buf,j)
                rec=dict(tag=tag,url=url,sha256=hashlib.sha256(buf).hexdigest(),download_utc=time,count=len(a['data']))
                raw.write_bytes(gzip.compress(buf,mtime=0))
                with manifest.open('a') as out:out.write(json.dumps(rec)+'\n')
            pages=a['metadata']['pagecount']
            print(tag,len(a['data']),a['data'][0]['size_date'],a['data'][-1]['size_date'],flush=True)
            j+=1
if __name__=='__main__':fetch()
