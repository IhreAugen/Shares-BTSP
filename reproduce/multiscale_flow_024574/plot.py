"""Comparison for identical eligible dates and training histories. No web dependencies."""
import os,csv,tempfile
from pathlib import Path
from common import P,np
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'fcf_signal_mpl'))
os.environ.setdefault('XDG_CACHE_HOME',os.environ['MPLCONFIGDIR'])
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager
from matplotlib.patches import FancyBboxPatch
FILE='024574_多尺度与资金流五日对照_20261212.png'

def font():
    for name in ['Hiragino Sans GB','Noto Sans CJK SC','Microsoft YaHei','PingFang SC','SimHei']:
        try:return font_manager.FontProperties(fname=font_manager.findfont(name,fallback_to_default=False))
        except ValueError:pass
    raise RuntimeError('Chinese font unavailable. Use the archived image or run with --no-plot.')

def render():
    cjk=font()
    dark='#163041';plain='#3F5C6F';muted='#587181';gray='#537595'
    teal='#007C75';red='#BB512E'
    with (P/'supplement_metrics.csv').open() as f:
        data={(r['sample'],r['model']):[float(r[k]) for k in ['estimate','low','high']]
           for r in csv.DictReader(f) if r['variant']=='strict' and r['subset']=='all' and r['h']=='5'
            and r['block']=='20' and r['metric'] in ['corr','ic']}
    methods=[('lag','上轮六档时滞'),('prior','原五特征'),('qlib','Qlib 六个价格因子'),('rv','多尺度强弱和波动率'),
        ('linear','再加买卖压力'),('mix3','再加三阶混合矩'),('mix4','再加四阶混合矩'),('fourth','另算严格四阶矩阵')]
    colors=[gray,gray,gray,teal,teal,red,red,'#7B6091']
    fig=plt.figure(figsize=(14.0,7.75),facecolor='white')
    def text(x,y,s,fs=12,color=dark,**kwargs):
        fig.text(x,y,s,ha='left',va='center',fontproperties=cjk,fontsize=fs,color=color,**kwargs)
    text(.041,.939,'五日预报  |  加入高阶混合矩后，基金预报变弱，选股排名相关接近零',21)
    text(.042,.879,'同一列用相同训练窗口和预报日。点是历史样本外结果，横线是按交易日分块重抽的单项 95% 区间。',12.3,plain)
    fig.add_artist(plt.Line2D([.041,.963],[.833,.833],transform=fig.transFigure,color='#CFDCE2',lw=1.1))
    text(.042,.779,'信号组合',13,muted)
    text(.245,.779,'024574  收益相关',15.4)
    text(.442,.778,'153 次预报',11.7,muted)
    text(.646,.779,'30 只股票  排名相关',15.4)
    text(.856,.778,'1,073 个交易日',11.7,muted)
    pos=[.247,.645]
    width=.247
    bottom=.196;height=.538
    for j,(sample,lim,ticks) in enumerate([('fund',(-.36,.60),[-.3,-.15,0,.15,.3,.45,.6]),
                                            ('stock',(-.048,.055),[-.04,-.02,0,.02,.04])]):
        ax=fig.add_axes((pos[j],bottom,width,height),facecolor='none')
        ax.set_xlim(*lim);ax.set_ylim(-.5,len(methods)-.5)
        for side in ax.spines.values():side.set_visible(False)
        ax.set_xticks(ticks)
        ax.set_xticklabels(['0' if not t else f'{t:.2f}' for t in ticks],color=muted,fontsize=10.4)
        ax.tick_params(axis='x',length=0,pad=5)
        ax.set_yticks([])
        for t in ticks:ax.axvline(t,color='#839BA9' if not t else '#E2EAEF',lw=1.3 if not t else .9,zorder=0)
        for i,((key,label),color) in enumerate(zip(methods,colors)):
            row=len(methods)-1-i
            yy=bottom+height*(row+.5)/len(methods)
            if not j:
                if i in [3,6]:
                    fig.add_artist(FancyBboxPatch((.035,yy-.028),.93,.056,boxstyle='round,pad=0.002,rounding_size=.005',
                        transform=fig.transFigure,linewidth=0,facecolor='#EAF7F4' if i==3 else '#FCF0EA',zorder=-1))
                text(.042,yy,label,13.0,color if i>=3 else dark)
            val,lo,hi=data[sample,key]
            assert lim[0]<lo<=val<=hi<lim[1]
            ax.plot([lo,hi],[row,row],lw=2.7,color=color,alpha=.8,solid_capstyle='round')
            ax.scatter([val],[row],s=91,c=[color],edgecolors='white',lw=1.5,zorder=3)
            fig.text(pos[j]+width+.016,yy,format(val,'+.3f' if not j else '+.4f'),ha='left',va='center',
                       color=color,fontsize=12.9,fontweight='semibold')
    text(.042,.103,'买卖压力取自前一交易日及更早的成交数据，基金用 159221。严格四阶版本单独建模，限制矩阵中每项的总次数。',11.5,plain)
    text(.042,.055,'样本截至 2026-12-10，评分含重叠的五日收益。区间来自 4,000 次重抽，每块 20 个交易日。模型差异另用配对检验。',11.0,muted)
    fig.savefig(P/FILE,dpi=158,facecolor='white',metadata={'Software':'Matplotlib'})
    plt.close(fig)
if __name__=='__main__':render()
