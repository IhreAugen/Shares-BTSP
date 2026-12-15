"""Acquire missing public snapshots once and keep exact response hashes. No parallel polling."""
import subprocess,hashlib,json,gzip,re,sys,time
from pathlib import Path
from datetime import datetime,timezone
from urllib.parse import urlencode
from dataset import EQUITIES, SECTORS, MARKET
from fetch import endpoint

P=Path(__file__).resolve().parent
NEW=P/'raw_new'
CFG=json.loads((P/'study_plan.json').read_text())
D=CFG['new_names']
def get(tag,url,referer,kind,reuse=None):
    target=NEW/(tag+'.gz')
    if target.exists():return
    if reuse and (NEW/reuse).exists():
        src=NEW/reuse
        data=src.read_bytes()
        if src.suffix=='.gz':data=gzip.decompress(data)
        dt=datetime.fromtimestamp(src.stat().st_mtime,timezone.utc).isoformat()
    else:
        t=subprocess.run(['curl','-fsSL','--compressed','--max-time','30','-A','Mozilla/5.0','-e',referer,url],capture_output=True)
        data=t.stdout
        if t.returncode:raise RuntimeError(t.stderr.decode()[:300])
        dt=datetime.now(timezone.utc).isoformat()
    if kind=='flow':
        rows=json.loads(data.decode('gb18030'))
        assert isinstance(rows,list) and rows and all('ratioamount' in x for x in rows)
        size=len(rows);rng=[rows[-1]['opendate'],rows[0]['opendate']]
    elif kind=='stock':
        doc=json.loads(data)
        assert doc['rc']==0 and doc['data']['code']==tag[-6:]
        rows=doc['data']['klines']
        size=len(rows);rng=[rows[0][:10],rows[-1][:10]]
    elif kind=='index':
        rows=json.loads(data)['data']
        assert rows and all(x['indexCode']==tag[-6:] for x in rows)
        size=len(rows);rng=[rows[0]['tradeDate'],rows[-1]['tradeDate']]
    elif kind=='nav':
        assert b'2026-12-11' in data
        matches=re.findall(rb'<td[^>]*>\s*(\d{4}-\d\d-\d\d)\s*</td>',data)
        size=len(matches);rng=[min(matches).decode(),max(matches).decode()]
    else:
        assert b'Data_netWorthTrend' in data
        size=1;rng=[]
    target.write_bytes(gzip.compress(data,compresslevel=4,mtime=0))
    rec=dict(tag=tag,kind=kind,requested_url=url,sha256=hashlib.sha256(data).hexdigest(),rows=size,dates=rng,download_utc=dt)
    with (P/'sources_new.jsonl').open('a') as f:f.write(json.dumps(rec,ensure_ascii=False)+'\n')
    print(tag,size,rng,flush=True)

def jobs():
    for k in ['024574','159221']:
        yield 'nav_'+k,'https://www.jsfund.cn/Services/cn/jsp/product/NavHistory.jsp?FundCode='+k+'&SiteID=1','https://www.jsfund.cn/','nav','probe_js_new' if k=='024574' else None
        yield 'vendor_'+k,'https://fund.eastmoney.com/pingzhongdata/'+k+'.js?v=20261212','https://fund.eastmoney.com/','vendor','probe_fund_vendor' if k=='024574' else None
    for c in ['159221',*EQUITIES,*D]:
        sym=('sh' if c.startswith('6') else 'sz')+c
        n=600 if c=='159221' else 2600
        url=f'https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/MoneyFlow.ssl_qsfx_zjlrqs?page=1&num={n}&sort=opendate&asc=0&daima={sym}'
        yield 'flow_'+c,url,'https://finance.sina.com.cn/','flow','probe_flow_'+sym+'.json.gz'
    for code in D:
        for label,adj in [('price_',2),('cash_',0)]:
            yield label+code,endpoint(code,'20170101','20261211',adj),'https://quote.eastmoney.com/','stock',None
    for code in [MARKET,*SECTORS]:
        yield 'index_'+code,endpoint(code,'20261201','20261211'),'https://www.csindex.com.cn/','index',None
    for code in EQUITIES:
        yield 'tail_'+code,endpoint(code,'20261201','20261211',2),'https://quote.eastmoney.com/','stock',None
    yield 'etf_159221',endpoint('159221','20250501','20261211',0),'https://quote.eastmoney.com/','stock',None

if __name__=='__main__':
    NEW.mkdir(exist_ok=True)
    for tag,url,ref,kind,reuse in jobs():
        if len(sys.argv)>1 and not any(tag.startswith(x) for x in sys.argv[1:]):continue
        try:get(tag,url,ref,kind,reuse)
        except Exception as exc:
            info=dict(tag=tag,url=url,utc=datetime.now(timezone.utc).isoformat(),error=repr(exc))
            print(info,flush=True)
            with (P/'errors.jsonl').open('a') as fp:fp.write(json.dumps(info)+'\n')
            if '429' in str(exc):break
