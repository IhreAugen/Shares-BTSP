"""Two distinct five-session metrics. Drawn only from saved OOS tables."""
import os,tempfile,json
from pathlib import Path
from common import P,np
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'fcf_signal_mpl'))
os.environ.setdefault('XDG_CACHE_HOME',os.environ['MPLCONFIGDIR'])
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager

def font():
    for name in ['Hiragino Sans GB','Noto Sans CJK SC','Microsoft YaHei','PingFang SC','SimHei']:
        try:return font_manager.FontProperties(fname=font_manager.findfont(name,fallback_to_default=False))
        except ValueError:pass
    raise RuntimeError('Chinese font unavailable. Use reproduce.py --no-plot.')

def render():
    cjk=font()
    f=json.loads((P/'fund_scores.json').read_text())['5']
    s=json.loads((P/'stock_scores.json').read_text())['5']['actual']['all']
    fund={k:v['metrics']['corr'] for k,v in f['models'].items()}
    stocks={k:v['ic'] for k,v in s['intervals'].items()}
    fig=plt.figure(figsize=(14.6,7.35),facecolor='#ffffff')
    navy='#132e45'
    muted='#526b7c'
    teal='#04736c'
    red='#b64d2e'
    names=dict(lag='六档单日收益',prior='上轮特征',prior_plus='上轮特征加时滞',qlib='Qlib 六个特征',
               both='Qlib 加时滞',buckets='分段平均收益',now='只看当天',roc5='5 日反转',
               mom12_1='中期动量',rev20='20 日反转',alpha101='Alpha101 第101号')
    def text(x,y,s,size=12,color=navy,**kw):
        fig.text(x,y,s,fontproperties=cjk,fontsize=size,color=color,**kw)
    text(.044,.914,'未来 5 个交易日，时滞信号有多少预测力？',22)
    text(.044,.85,'圆点是样本外表现，线段是按 20 个交易日分块重抽的 95% 区间。竖线表示零相关。',12,muted)
    fig.add_artist(plt.Line2D([.5,.5],[.19,.78],transform=fig.transFigure,color='#d9e2e7',lw=1))
    for i,(values,order,title,subtitle,limits,ticks) in enumerate([
        (fund,['lag','prior','prior_plus','qlib','both','buckets','now'],
         '024574 的走势','173 次预报  ·  预报和实际收益的相关系数',(-.34,.54),[-.3,-.15,0,.15,.3,.45]),
        (stocks,['lag','prior','prior_plus','qlib','both','mom12_1','rev20','alpha101'],
         '30 只股票的强弱','1,251 个信号日  ·  预报和实际排名的平均相关系数',(-.05,.07),[-.04,-.02,0,.02,.04,.06])]):
        x=.044+.494*i
        text(x,.759,title,16)
        text(x,.701,subtitle,11.5,muted)
        chart=fig.add_axes([x+.116,.208,.254,.445])
        chart.set_xlim(*limits)
        chart.set_ylim(7.6,-.55)
        chart.set_yticks([])
        chart.set_xticks(ticks)
        chart.set_xticklabels([('0' if a==0 else ('%.2f'%a).replace('-','−')) for a in ticks])
        chart.tick_params(length=0,colors=muted,labelsize=10,pad=7)
        for edge in chart.spines.values():edge.set_visible(False)
        chart.grid(axis='x',color='#e8eff1',lw=.9)
        chart.axvline(0,color='#849aa8',lw=1.2)
        for y,k in enumerate(order):
            mid,lo,hi=values[k]
            col=red if k=='lag' else (teal if k in ['prior','qlib'] else '#668296')
            if k=='lag':chart.axhspan(-.48,.48,color='#fff3ec',zorder=-1)
            chart.plot([lo,hi],[y,y],lw=2.6,solid_capstyle='round',color=col,alpha=.76)
            chart.scatter(mid,y,s=66,color=col,edgecolors='white',linewidths=.95,zorder=4)
            chart.text(-.451,y,names[k],transform=chart.get_yaxis_transform(),va='center',
                 fontsize=11.3,color=red if k=='lag' else navy,fontproperties=cjk)
            val=(f'{mid:.4f}' if i else f'{mid:.3f}').replace('-','−')
            chart.text(1.035,y,val,transform=chart.get_yaxis_transform(),va='center',ha='left',
                 fontsize=11.4,color=col,weight='bold' if k=='lag' else 'normal')
    text(.044,.093,'截至 2026 年 12 月 10 日。基金从 2026 年 3 月开始检验，股票从 2021 年开始检验。两图横轴刻度不同。',11,muted)
    text(.044,.043,'区间逐项计算，比较模型差距另用配对检验。相邻的 5 日收益共享 4 天，股票样本为事先选定的三组各 10 只。',11,muted)
    fig.savefig(P/'024574_五日走势与选股对照_20261211.png',dpi=137)
    plt.close(fig)

if __name__=='__main__':render()
