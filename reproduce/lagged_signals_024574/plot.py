"""Matched-date heat maps of simultaneous and one-day-ahead correlations."""
import csv
import os
import tempfile
from pathlib import Path
from common import P, STOCKS, np

os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'fcf_signal_mpl'))
os.environ.setdefault('XDG_CACHE_HOME',os.environ['MPLCONFIGDIR'])
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, font_manager
from matplotlib.colors import LinearSegmentedColormap


def font():
    for name in ['Hiragino Sans GB','Noto Sans CJK SC','Microsoft YaHei','PingFang SC','SimHei']:
        try:
            return font_manager.FontProperties(fname=font_manager.findfont(name,fallback_to_default=False))
        except ValueError:
            pass
    raise RuntimeError('Install a Chinese font such as Noto Sans CJK SC, or skip plot.py.')


def render():
    cjk=font()
    labels=['茅台','五粮液','招行','工行','神华','陕煤','长电','国投','美的','格力']
    idx={k:i for i,k in enumerate(STOCKS)}
    a=np.full((10,10),np.nan)
    b=a.copy()
    with (P/'same_day.csv').open() as fp:
        for r in csv.DictReader(fp):
            if r['group']=='stocks':
                i,j=idx[r['left']],idx[r['right']]
                a[i,j]=a[j,i]=float(r['same_day'])
    with (P/'lead_lag.csv').open() as fp:
        for r in csv.DictReader(fp):
            if r['group']=='stocks':b[idx[r['source']],idx[r['target']]]=float(r['test'])
    assert np.isfinite(a).sum()==np.isfinite(b).sum()==90
    blue='#142f4b'
    color=LinearSegmentedColormap.from_list('same_scale',['#ae462a','#f4d3bd','#fbfaf7','#9ccdcf','#006273'],N=501)
    color.set_bad('#dfe5eb')
    fig=plt.figure(figsize=(14.4,8.5),facecolor='white')
    def words(x,y,s,size,shade=blue,**kw):
        fig.text(x,y,s,fontproperties=cjk,fontsize=size,color=shade,**kw)
    words(.045,.942,'同行股常常一起涨跌，能提前一天看出来吗？',22)
    words(.045,.892,'2021 年至 2026 年 12 月 10 日   /   首组 10 只股票   /   1,411 个共同观测日   /   两图使用同一色标',12,'#526675')
    for x,data,title in [(.083,a,'同日相关性'),(.572,b,'隔日偏相关性')]:
        ax=fig.add_axes([x,.216,.385,.652])
        im=ax.imshow(data,interpolation='nearest',vmin=-1,vmax=1,cmap=color)
        ax.set_xticks(np.arange(10),labels,fontproperties=cjk,fontsize=10.2)
        ax.set_yticks(np.arange(10),labels,fontproperties=cjk,fontsize=10.2)
        ax.tick_params(length=0,pad=6,colors=blue)
        for spine in ax.spines.values():spine.set_visible(False)
        for k in np.arange(.5,9):
            ink='#b2c4cb' if int(k)%2 else '#ffffff'
            ax.axhline(k,c=ink,lw=.85)
            ax.axvline(k,c=ink,lw=.85)
        for (i,j),v in np.ndenumerate(data):
            if not np.isfinite(v):continue
            ax.text(j,i,f'{(v if abs(v)>=.005 else 0):.2f}',ha='center',va='center',
                    fontsize=10.3,color='white' if abs(v)>.67 else blue,
                    weight='bold' if i^1==j else 'normal')
        words(x+.1925,.163,title,15,ha='center')
    bar=fig.colorbar(im,cax=fig.add_axes([.329,.104,.38,.016]),orientation='horizontal',ticks=[-1,-.5,0,.5,1])
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=9,length=0,colors=blue,pad=3)
    words(.045,.028,'从左往右读。右图第一行第二格表示今天的茅台与明天的五粮液的相关性，已扣除沪深 300 和五粮液今天涨跌的影响。粗体标出同行配对。',11,'#405569')
    fig.savefig(P/'correlation.png',dpi=144)
    plt.close(fig)


if __name__=='__main__':render()
