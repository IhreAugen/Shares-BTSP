"""Check the fixed snapshot, match the old forecast, and build a dated, auditable flow panel."""
import csv, json, gzip, hashlib, re, datetime as dt
from collections import Counter
from fractions import Fraction as F
from common import P,np,daily,save,write
from dataset import universe,matrix,EQUITIES,SECTORS,FUND,MARKET,GROUPS
from prepare import stock_table
CFG=json.loads((P/'study_plan.json').read_text())
D=CFG['new_names']
NAMES=EQUITIES+D
OLD=CFG['reference_end']
LAST=CFG['new_observation']
NEW=P/'raw_new'
MAN={r['tag']:r for r in map(json.loads,(P/'sources_new.jsonl').read_text().splitlines())}

def source(tag):
    buf=gzip.decompress((NEW/(tag+'.gz')).read_bytes())
    assert hashlib.sha256(buf).hexdigest()==MAN[tag]['sha256'],tag
    if tag.startswith(('nav_','vendor_')):return buf.decode()
    return json.loads(buf.decode('gb18030' if tag.startswith('flow_') else 'utf-8'))

def as_day(stamp):
    return dt.datetime.fromtimestamp(stamp/1000,dt.timezone(dt.timedelta(hours=8))).strftime('%Y%m%d')

def nav(code,dates):
    html=source('nav_'+code)
    pattern=r'<td[^>]*>\s*(\d{4}-\d\d-\d\d)\s*</td>\s*<td[^>]*>\s*([\d.]+)\s*</td>\s*<td[^>]*>\s*([\d.]+)\s*</td>'
    rows=re.findall(pattern,html)
    pairs={d.replace('-',''):(F(a),F(b)) for d,a,b in rows}
    assert len(pairs)==len(rows)
    v=source('vendor_'+code)
    def get(field):return json.loads(re.search(field+r'\s*=\s*(\[.*?\]);',v)[1],parse_float=F)
    unit={as_day(x['x']):x['y'] for x in get('Data_netWorthTrend')}
    acc={as_day(x[0]):x[1] for x in get('Data_ACWorthTrend')}
    for t in dates:assert pairs[t]==(unit[t],acc[t]),(code,t,pairs[t],unit[t],acc[t])
    r=[(pairs[t][1]-pairs[s][1])/pairs[s][0] for s,t in zip(dates,dates[1:])]
    return pairs,r

def load_prices():
    prev=json.loads((P/'delay_snapshot.json').read_text())
    for file,digest in prev['sha256'].items():assert hashlib.sha256((P/file).read_bytes()).hexdigest()==digest,file
    old,px,_=universe()
    dates=np.r_[old,np.array([LAST])]
    assert old[-1]==OLD and len(set(NAMES))==40 and len(MAN)==107
    info={}
    for code in FUND[:2]:
        recent=list(dates[dates>='20250805'])
        pairs,r=nav(code,recent)
        val=np.cumprod([1.]+[float(1+a) for a in r])
        assert abs(px[code][-len(recent)+1:]-val[:-1]).max()<1e-12
        px[code]=np.r_[px[code],val[-1]]
        info[code]=dict(matched_official_vendor=len(recent),last_nav=float(pairs[LAST][0]),
             prior_nav=float(pairs[OLD][0]),daily_return_pp=float(100*r[-1]),exact_pp=str(100*r[-1]))
    for code in SECTORS+[MARKET]:
        table=source('index_'+code)['data']
        assert all(r['indexCode']==code for r in table)
        assert [r['tradeDate'] for r in table]==list(dates[-len(table):])
        assert np.array_equal([r['close'] for r in table[:-1]],px[code][1-len(table):])
        final=table[-1]
        assert abs(100*(final['close']/px[code][-1]-1)-final['changePct'])<.02
        px[code]=np.r_[px[code],final['close']]
    meta={}
    for code in EQUITIES:
        doc=source('tail_'+code)['data']
        assert doc['code']==code
        tail=doc['klines']
        assert [a[:10].replace('-','') for a in tail]==list(dates[-len(tail):])
        assert np.array_equal([float(a.split(',')[2]) for a in tail[:-1]],px[code][1-len(tail):])
        fields=tail[-1].split(',')
        assert abs(100*(float(fields[2])/px[code][-1]-1)-float(fields[8]))<.02
        px[code]=np.r_[px[code],float(fields[2])]
        for k in ['alpha_','intra_']:px[k+code]=np.r_[px[k+code],np.nan]
    for code in D:
        series,meta[code]=stock_table(source('price_'+code)['data'],code,list(dates))
        px[code]=np.array([series.get(t,np.nan) for t in dates])
    y=info['024574']['daily_return_pp']
    locked=prev['forecasts_in_pp'][0]
    assert locked['day']==OLD and locked['h']=='1' and not locked['actual']
    info['locked_test']=dict(created_utc=prev['created_utc'],observed_day=LAST,truth_pp=y,
        evaluation={k:dict(prediction_pp=float(locked[k]),absolute_error_pp=abs(float(locked[k])-y),
          hit=float(locked[k])*y>0) for k in ['lag','prior','qlib','both']},later_horizons='pending, excluded')
    info['old_sha_verified']=len(prev['sha256'])
    info['D']=meta
    return dates,px,info

def cash_data(code):
    if code in EQUITIES:
        doc=json.load(gzip.open(P/'raw'/('unadjusted_'+code+'.json.gz')))['data']
    else:doc=source(('etf_' if code=='159221' else 'cash_')+code)['data']
    assert doc['code']==code
    out={}
    for row in doc['klines']:
        t=row[:10].replace('-','')
        op,cl,hi,lo,vol,amt=map(float,row.split(',')[1:7])
        assert t not in out and 0<lo<=min(op,cl)<=max(op,cl)<=hi and vol>0 and amt>0
        out[t]=(cl,amt,(cl-op)/(hi-lo+.001),100*(cl/op-1))
    return out

def flow_table(dates,px):
    issues=[]
    summary={}
    for code in ['159221']+NAMES:
        cash=cash_data(code)
        if code in D:
            assert list(cash)==list(dates[np.isfinite(px[code])])
            for key,j in [('alpha_',2),('intra_',3)]:
                px[key+code]=np.array([cash[t][j] if t in cash else np.nan for t in dates])
        flow=source('flow_'+code)
        byday={r['opendate'].replace('-',''):r for r in flow}
        assert len(byday)==len(flow) and list(byday)==sorted(byday,reverse=True)
        ratio=np.full(len(dates),np.nan)
        amount=ratio.copy()
        turnover=ratio.copy()
        errors=[]
        counts=Counter()
        for i,t in enumerate(dates):
            if t not in cash:continue
            v=byday.get(t,{})
            price,amt,_,_=cash[t]
            trade=float(v.get('trade') or 0)
            a=float(v.get('netamount') or 0)
            f=float(v.get('ratioamount') or 0)
            turnover[i]=amt
            why=''
            if not v or not v.get('trade') or trade<=0 or v.get('ratioamount') is None or v.get('netamount') is None:why='missing'
            elif not np.isfinite([a,f,trade]).all() or abs(f)>1:why='invalid_ratio'
            elif f*a<0:why='sign'
            elif abs(trade/price-1)>.02:why='price_conflict'
            elif abs(f-a/amt)>.05:why='turnover_conflict'
            if why:
                counts[why]+=1
                issues.append(dict(code=code,day=t,reason=why,ratio=v.get('ratioamount',''),
                      net_yuan=v.get('netamount',''),turnover_yuan=amt,sina_price=trade,em_price=price))
                continue
            errors.append([abs(trade/price-1),abs(f-a/amt)])
            ratio[i]=f
            amount[i]=a
        px['f_'+code]=ratio
        px['amount_'+code]=amount
        px['turn_'+code]=turnover
        summary[code]=dict(cash_rows=len(cash),valid=int(np.isfinite(ratio).sum()),rejected=dict(counts),
             first=dates[np.isfinite(ratio)][0],last=dates[np.isfinite(ratio)][-1],
             med_abs_price_and_ratio_delta=np.median(errors,axis=0).tolist())
    write('flow_exclusions.csv',issues)
    return summary,dict(Counter(x['reason'] for x in issues))

def shock_flags(x):
    r=daily(x)
    scale=np.full_like(r,np.nan)
    w=np.lib.stride_tricks.sliding_window_view(r,60,axis=0)[:-1]
    valid=np.isfinite(w)
    # Stock-level shocks require at least 48 previous valid daily prices changes.
    count=valid.sum(-1)
    den=np.sqrt(np.nansum(w*w,axis=-1)/np.maximum(count,1))
    scale[60:]=np.where((count>=48)&(den>0),den,np.nan)
    scale[:61]=np.nan
    return np.where(np.isfinite(r*scale),(abs(r)>=1.5*scale).astype(float),np.nan)

def read_panel():
    with np.load(P/'aligned.npz',allow_pickle=False) as f:
        return f['date'],{k:f[k] for k in f.files if k!='date'}

def build():
    d,p,audit=load_prices()
    save('locked_result.json',{k:v for k,v in audit.items() if k!='D'})
    print('frozen readout',audit['locked_test'],flush=True)
    audit['flow'],audit['rejections']=flow_table(d,p)
    codes=[MARKET]+SECTORS+NAMES+['024574','159221']
    flags=shock_flags(matrix(p,codes))
    for j,code in enumerate(codes):p['shock_'+code]=flags[:,j]
    keys=codes+[(x+c) for x in ['alpha_','intra_'] for c in NAMES]+[x+c for x in
        ['f_','amount_','turn_'] for c in ['159221']+NAMES]+['shock_'+c for c in codes]
    assert all(len(p[k])==len(d) for k in keys)
    np.savez_compressed(P/'aligned.npz',date=d,**{k:p[k] for k in keys})
    audit['dates']=[d[0],d[-1],len(d)]
    audit['sources_new']=len(MAN)
    audit['new_sources_sha']=hashlib.sha256((P/'sources_new.jsonl').read_bytes()).hexdigest()
    audit['market_shocks']={str(a):int(np.nansum(flags[(d>=a)&(d<b),0])) for a,b in
        [('20170101','20210101'),('20210101','20240101'),('20240101',LAST)]}
    save('data_audit.json',audit)
    print('flow',audit['flow']['159221'],'all exclusions',audit['rejections'],'shocks',audit['market_shocks'])

if __name__=='__main__':build()
