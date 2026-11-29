"""以研报叙事重写P3：截图读数重绘、真实TeX公式、历史与样本外证据。"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

os.environ.setdefault('MPLCONFIGDIR', '/tmp/quantlab-mpl')
os.environ.setdefault('XDG_CACHE_HOME', '/tmp/quantlab-cache')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

from quantlab.config import ROOT
from quantlab.research.conditional_returns import mean_interval
from plot_return_states import setup_font

OUT = ROOT/'reports/project3_high_price_reversal_research'
PROJECT = ROOT/'projects/project3_high_price_reversal'
E = PROJECT/'evidence'
SOURCE = ROOT/'reports/project3_high_price_reversal_pdf'
NAVY, TEAL, RED, BLUE = '#233e56', '#228584', '#c46667', '#316ba4'
INPUTS = {}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(path, **kwargs):
    INPUTS[str(path.relative_to(ROOT))] = sha(path)
    return pd.read_csv(path, **kwargs)


def escape(s):
    return ''.join({'&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_',
                    '{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}',
                    '\\':r'\textbackslash{}'}.get(c,c) for c in str(s))


def table(headers, rows, widths=None, size=r'\small'):
    spec = widths or 'l'+'r'*(len(headers)-1)
    return '\n'.join([r'\begin{center}',size,r'\renewcommand{\arraystretch}{1.3}',
                      r'\begin{tabular}{'+spec+'}',r'\toprule',
                      ' & '.join(r'\textbf{'+escape(x)+'}' for x in headers)+r' \\',r'\midrule',
                      *[' & '.join(escape(x) for x in row)+r' \\' for row in rows],
                      r'\bottomrule',r'\end{tabular}',r'\end{center}'])


def figure(name, caption, width=r'\linewidth'):
    return r'\begin{figure}[H]\centering\includegraphics[width='+width+']{'+name+r'}\caption{'+caption+r'}\end{figure}'


def save(fig, name):
    fig.savefig(OUT/name,dpi=200,bbox_inches='tight',facecolor=fig.get_facecolor())
    plt.close(fig)


def screenshot_style(groups, diagnostics, factor, filename):
    """忠实重绘可核实的统计；不为缺失NAV虚构时间路径。"""
    colors=['#2468b8','#468fdd','#9dacc0','#ef8b38','#e32a31']
    fig=plt.figure(figsize=(11.2,6.3),facecolor='#f3f6fa')
    base=fig.add_axes([0,0,1,1]);base.set_axis_off()
    for x,y,w,h in ((.018,.69,.465,.285),(.507,.69,.475,.285),(.018,.09,.60,.49),(.635,.09,.347,.49)):
        base.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.007,rounding_size=0.012',fc='white',ec='#dbe5ef',lw=1))
    for left,horizon in ((.03,5),(.52,20)):
        d=diagnostics[diagnostics.factor.eq(factor)&diagnostics.horizon.eq(horizon)].iloc[0]
        base.text(left,.935,f'持有期 h = {horizon} 交易日',fontsize=12,color='#657c93')
        base.text(left,.875,'IC 均值（Pearson）',fontsize=11,color='#657c93')
        base.text(left+.25,.875,'RankIC 均值',fontsize=11,color='#657c93')
        base.text(left,.815,f'{d.ic:+.4f}',fontsize=18,color='#13834d',weight='bold')
        base.text(left+.25,.815,f'{d.rank_ic:+.4f}',fontsize=18,color='#13834d',weight='bold')
        base.text(left,.758,f'ICIR {d.icir:.3f}    覆盖 {d.coverage:.0%}    有效资产 {int(d.effective_assets)}',fontsize=10.5,color='#667b91')
        base.text(left,.715,f'分层价差 {d.layer_spread:+.5f}   单调性 {d.monotonicity:.2f}   期末高/低层比 {d.top_bottom_terminal_nav_ratio:.4f}',fontsize=9.2,color='#667b91')
    base.text(.02,.625,f'{factor} · 分组回测统计（据用户截图重绘）',fontsize=15,weight='bold',color='#203347')
    g=groups[groups.factor.eq(factor)].sort_values('group')
    ax=fig.add_axes([.07,.18,.51,.31],facecolor='white')
    bars=ax.bar(range(1,6),g.annual_return_pct,color=colors,width=.56)
    ax.bar_label(bars,labels=[f'{v:.2f}%' for v in g.annual_return_pct],padding=4,fontsize=12)
    ax.axhline(0,color='#7b8c9e',lw=.8)
    ax.set_xticks(range(1,6),['第1层\n最低','第2层','第3层','第4层','第5层\n最高'])
    ax.set_ylabel('年化收益（%）',fontsize=11)
    ax.set_ylim(-9.4,6.5);ax.grid(axis='y',alpha=.14);ax.set_axisbelow(True)
    base.text(.045,.535,'5日调仓 · 分层年化收益',fontsize=12,color='#344e68')
    t=fig.add_axes([.642,.16,.335,.38]);t.set_axis_off()
    rows=[[str(r.group),f'{r.annual_return_pct:.2f}%',f'{r.annual_volatility_pct:.2f}%',f'{r.sharpe:.3f}',f'{r.max_drawdown_pct:.2f}%'] for r in g.itertuples()]
    tab=t.table(cellText=rows,colLabels=['层','年化','波动','Sharpe','最大回撤'],loc='center',cellLoc='center',colWidths=[.09,.20,.22,.20,.25])
    tab.auto_set_font_size(False);tab.set_fontsize(10.5);tab.scale(1,2.1)
    for (r,c),cell in tab.get_celld().items():
        cell.set_edgecolor('#e0e8f0')
        cell.set_facecolor('#edf2f7' if r==0 else ('#f9fbfd' if r%2==0 else 'white'))
        cell.set_text_props(color='#294258',weight='bold' if r==0 else 'normal')
        if r>0 and c==0:cell.set_text_props(color=colors[r-1],weight='bold')
    base.text(.025,.035,'来源：用户提供的QuantLab页面截图。保留可核对统计值；柱形替代缺少逐日数据的净值曲线，不是原图或逐日净值重建。',fontsize=9,color='#6f8191')
    save(fig,filename)


def build_charts():
    setup_font();plt.rcParams.update({'font.size':10})
    groups=read(SOURCE/'user_screenshot_groups.csv')
    diagnostics=read(SOURCE/'user_screenshot_diagnostics.csv')
    for name,factor in [('ordinary_group_result.png','A普通反转'),('high_price_group_result.png','B高价态反转')]:
        screenshot_style(groups,diagnostics,factor,name)
    groups.to_csv(OUT/'user_screenshot_groups.csv',index=False)
    diagnostics.to_csv(OUT/'user_screenshot_diagnostics.csv',index=False)
    raw=read(E/'price_split_summary.csv')
    raw=raw[raw.cohort.eq('strict20')]
    methods=[('M20','普通反转A',BLUE),('high_mean','高价格反转H',RED),('low_mean','低价格反转L','#8f9b9e'),('high_minus_low','高减低反转D',TEAL)]
    fig,axes=plt.subplots(1,2,figsize=(10.6,3.2),sharey=True)
    for ax,h in zip(axes,(5,20)):
        for i,(factor,label,color) in enumerate(methods):
            r=raw[raw.factor.eq(factor)&raw.horizon.eq(h)&raw.metric.eq('rank_ic')].iloc[0]
            value,lo,hi=-r['mean'],-r.ci_high,-r.ci_low
            ax.bar(i,value,color=color,width=.57)
            ax.errorbar(i,value,yerr=[[value-lo],[hi-value]],fmt='none',color=NAVY,capsize=4,lw=1.2)
            ax.annotate(f'{value:.4f}',(i,value),xytext=(0,8 if value>=0 else -13),textcoords='offset points',ha='center',fontsize=9)
        ax.set_xticks(range(4),[x[1] for x in methods],rotation=12,fontsize=9)
        ax.set_title(f'未来{h}日 RankIC',loc='left',fontsize=12)
        ax.axhline(0,color='#6f7e88',lw=.8);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.tight_layout(w_pad=2)
    save(fig,'high_low_comparison.png')
    daily=read(ROOT/'reports/runs/price_split_momentum_2022_2025/daily.csv',parse_dates=['date'])
    daily=daily[daily.cohort.eq('strict20')]
    paired=[]
    for h in (5,20):
        wide=daily[daily.horizon.eq(h)].pivot(index='date',columns='factor',values='rank_ic')
        for name,delta in [('H_minus_L',wide.low_mean-wide.high_mean),('H_minus_A',wide.M20-wide.high_mean)]:
            paired.append({'comparison':name,'horizon':h,**mean_interval(delta,samples=1000,block_days=41,seed=7)})
    pd.DataFrame(paired).to_csv(OUT/'high_low_paired_contrasts.csv',index=False)

    corr=read(ROOT/'reports/runs/reversal_factor_correlations_2022_2025/daily.csv',parse_dates=['date'])
    corr=corr[corr.factor_a.eq('ordinary')&corr.factor_b.eq('price_high')].set_index('date')
    fig,ax=plt.subplots(figsize=(10.3,3.1))
    for field,label,color in [('pearson','Pearson评分相关',BLUE),('spearman','Spearman排序相关',TEAL),('top_overlap_fraction','最高10%股票重合比例',RED)]:
        ax.plot(corr.index,corr[field].rolling(60,min_periods=60).mean(),label=label,color=color,lw=1.5)
    ax.set_ylim(0,1);ax.set_title('普通反转与高价格反转：60日滚动相关性',loc='left',fontsize=12)
    ax.legend(frameon=False,ncol=3,fontsize=9);ax.grid(alpha=.15)
    fig.tight_layout();save(fig,'correlation_rolling.png')

    hist=read(E/'residual_summary.csv');oos=read(E/'confirmation_summary.csv')
    fig,axes=plt.subplots(1,2,figsize=(10.2,3.0),sharey=True)
    for ax,h in zip(axes,(5,20)):
        for shift,data,names,label,color in [(-.17,hist,['high_price','residual_R','residual_R_vol'],'2022—2025探索',BLUE),(.17,oos,['B25','residual_R','residual_R_vol'],'2026检验',RED)]:
            p=data[data.horizon.eq(h)&data.metric.eq('rank_ic')].set_index('factor').loc[names]
            ax.bar(np.arange(3)+shift,p['mean'],width=.31,label=label,color=color)
        ax.set_xticks(range(3),['原始高价反转','剔除普通反转','再剔除波动率'],fontsize=9)
        ax.set_title(f'未来{h}日 RankIC',loc='left',fontsize=12);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
        ax.axhline(0,color='#6f7e88',lw=.8)
    axes[0].legend(frameon=False,fontsize=8);fig.tight_layout();save(fig,'residual_increment.png')

    fractions=read(E/'fraction_sensitivity.csv');annual=read(E/'price_split_annual.csv')
    year=annual[annual.cohort.eq('strict20')&annual.factor.isin(['M20','high_mean','low_mean'])].copy()
    year['rank_ic']=-year.rank_ic
    fig,axes=plt.subplots(1,2,figsize=(10.4,3.3),sharey=True)
    for ax,h in zip(axes,(5,20)):
        p=year[year.horizon.eq(h)].pivot(index='year',columns='factor',values='rank_ic')
        for factor,label,color in [('M20','普通反转',BLUE),('high_mean','高价格反转',RED),('low_mean','低价格反转','#8e9c9c')]:
            ax.plot(p.index,p[factor],'o-',label=label,color=color,lw=1.7)
        ax.set_xticks([2022,2023,2024,2025]);ax.set_title(f'未来{h}日 RankIC',loc='left',fontsize=12)
        ax.axhline(0,color='#6f7e88',lw=.8);ax.grid(alpha=.15)
    axes[0].legend(frameon=False,fontsize=8);fig.tight_layout();save(fig,'annual_stability.png')
    for name in ('fraction_sensitivity.png','confirmation_rank_ic.png'):
        INPUTS[str((E/name).relative_to(ROOT))]=sha(E/name)
        shutil.copy2(E/name,OUT/name)
    return groups,diagnostics,raw,hist,oos,fractions,annual,pd.DataFrame(paired)


PREAMBLE=r'''\documentclass[10pt,a4paper]{article}
\usepackage{fontspec,amsmath,amssymb,geometry,graphicx,booktabs,tabularx,array,float,xcolor,fancyhdr,caption,hyperref,enumitem}
\geometry{left=18mm,right=18mm,top=20mm,bottom=19mm,headheight=14pt,headsep=6mm}
\setmainfont{Noto Serif CJK SC}
\setsansfont{Noto Sans CJK SC}
\setmonofont{DejaVu Sans Mono}
\XeTeXlinebreaklocale "zh"
\XeTeXlinebreakskip=0pt plus 1pt
\definecolor{navy}{HTML}{233E56}\definecolor{teal}{HTML}{228584}\definecolor{grey}{HTML}{667888}
\hypersetup{colorlinks=true,linkcolor=navy,urlcolor=teal,pdftitle={价格位置与短期反转：高价格反转因子研究},pdfauthor={QuantLab}}
\pagestyle{fancy}\fancyhf{}\fancyhead[L]{\sffamily\small\color{navy}QuantLab\quad 因子研究}
\fancyhead[R]{\sffamily\small\color{grey}2026年11月28日}\fancyfoot[C]{\sffamily\small\thepage}
\renewcommand{\headrulewidth}{0.5pt}\renewcommand{\footrulewidth}{0pt}
\captionsetup{font=small,labelfont=bf,justification=raggedright,singlelinecheck=false,skip=5pt}
\renewcommand{\figurename}{图}\renewcommand{\tablename}{表}
\setlength{\parindent}{2em}\setlength{\parskip}{5pt}\linespread{1.33}
\setlength{\tabcolsep}{6pt}\setlength{\textfloatsep}{10pt}\setlength{\intextsep}{9pt}
\setlist{nosep,leftmargin=2em}
\newcommand{\source}[1]{\par{\footnotesize\color{grey}#1}\par}
\newcommand{\finding}[1]{\par\noindent\colorbox{teal!7}{\parbox{\dimexpr\linewidth-2\fboxsep\relax}{\small\textbf{研究判断：}#1}}\par}
\begin{document}
\begin{center}{\sffamily\LARGE\bfseries\color{navy}价格位置与短期反转}\\[5pt]
{\sffamily\large 高价格反转因子的构造、增量检验与稳健性分析}\end{center}
\noindent\source{研究范围：A股日频；历史探索2022—2025，固定定义样本外评价2026年1—9月。}
'''


def make_tex(groups, diagnostics, raw, hist, oos, fractions, annual, paired):
    parts=[PREAMBLE]
    parts.append(r'''\section{普通20日反转：暂时性价格偏离会修正吗？}
短期反转的核心假设是，股票近期涨跌不仅反映基本面信息，也可能包含暂时性的交易压力、流动性冲击或投资者过度反应。当这一暂时性偏离逐步修正，前期上涨较多的股票可能相对落后，前期下跌较多的股票则可能反弹。因此，可以将过去收益取负，构造普通反转因子。
设$C_{i,T}$为股票$i$在形成日$T$的一致复权收盘价，普通20日反转定义为
\begin{equation} A_{i,T}=-M_{i,T}=-\left(\frac{C_{i,T}}{C_{i,T-20}}-1\right).\label{eq:ordinary}\end{equation}
评分越高，表示过去20日跌幅越大，按照反转假设，未来预期收益越高。这个定义把20日价格路径压缩为起止点之间的累计涨跌幅：只要累计收益相同，无论是持续上涨、先涨后跌还是反复震荡，都会获得相同评分。
图\ref{fig:ordinary}给出普通反转的分组回测统计。页面显示，5日、20日RankIC分别为0.0368、0.0424；5日调仓时，最高得分组年化收益为4.79\%，最低组为$-4.78$\%。结果与反转方向一致，但最高组Sharpe仅0.130、最大回撤为$-39.49$\%，说明排序关系并不自动转化为强的多头风险收益表现。
''')
    parts.append(figure('ordinary_group_result.png',r'普通20日反转的分组回测统计（据用户截图重绘）。\label{fig:ordinary}'))
    parts.append(r'''\source{数据来源：用户提供的QuantLab页面截图，2022—2025年、用户全市场口径，页面显示949个交易日。重绘图保留诊断值和风险收益表；柱形为截图显示的分层年化收益，未重建缺少原始序列的逐日净值。页面收益的费用与持仓退出处理尚未独立核验。}
由此产生本研究的问题：\textbf{在累计涨跌幅之外，收益发生在股票自身窗口内的相对高价阶段还是低价阶段，是否也与后续反转有关？}
''')

    parts.append(r'''\newpage\section{从累计收益到价格位置：改进因子的假设与公式}
普通反转关心“过去涨跌了多少”，价格切割进一步关心“收益发生在什么位置”。借鉴《振幅因子的隐藏结构》的切割思想，本研究不再对整个窗口的日收益一视同仁，而是按窗口内收盘价排序后，分别考察高价日与低价日。
\subsection{研究假设：高价格阶段的上涨可能更容易修正}
一种可能机制是，相对高价阶段更容易出现追涨需求、注意力集中或暂时性买入压力，相关上涨随后回撤；低价阶段则可能对应信息冲击、卖压释放或下跌趋势，其收益与后续表现的关系未必相同。因此，先将高价、低价两段分别定义为反转信号，保持方向一致，比较哪一段更有预测力，而不根据结果事后翻转低价段符号。
这里的“高价格”是\textbf{同一股票自身20日窗口中的相对高价}，不表示100元股票相对10元股票。将同一股票全部价格乘同一正数，因子不变；相对位置也可以由完整收益路径重建，新增的是信息组织结构，而不是新的原始数据源。
\subsection{高价格与低价格反转的定义}
设$W_T=\{T-19,\ldots,T\}$，日收益、选取天数分别为
\begin{equation}r_{i,s}=\frac{C_{i,s}}{C_{i,s-1}}-1,\qquad k=\max\{1,\lfloor20q\rfloor\}.\end{equation}
令$H_{i,T}(k)$和$L_{i,T}(k)$分别为$W_T$内收盘价最高、最低的$k$个交易日，则
\begin{align}
H_{i,T}^{\mathrm{rev}}(q)&=-\frac{1}{k}\sum_{s\in H_{i,T}(k)}r_{i,s},\label{eq:high}\\
L_{i,T}^{\mathrm{rev}}(q)&=-\frac{1}{k}\sum_{s\in L_{i,T}(k)}r_{i,s},\label{eq:low}\\
D_{i,T}(q)&=H_{i,T}^{\mathrm{rev}}(q)-L_{i,T}^{\mathrm{rev}}(q).\label{eq:diff}
\end{align}
主版本固定$q=25\%$、$k=5$。高、低两段及差值均按“分数越高，预期未来收益越高”解释。$D$是一个直接因子分数，其RankIC不等于两段RankIC之差；减去低价段既可能去除共性，也可能加入噪声。
\subsection{实验口径与实现}
高低价格对照使用2022-02-08至2025-12-02的928个共同评价日。股票池为沪深300、中证500、中证1000的逐日历史成分并集，两个期限和所有候选使用相同日期、股票及有效标签；与用户页面的全市场及收盘标签口径分别报告。
形成日$T$收盘计算信号，脚本标签为$T+1$开盘至$T+h+1$开盘（$h=5,20$）。窗口要求20个完整有效日收益及21日收盘历史，正价正量、无停牌、剔除高低价相等日，缺失不填零。并列价格按时间稳定排序，不使用未来收益确定形成样本。
''')

    rows=[]
    for name,label in [('M20','普通20日反转A'),('high_mean','高价格反转H'),('low_mean','低价格反转L'),('high_minus_low','高减低反转D')]:
        x=raw[raw.factor.eq(name)].set_index(['horizon','metric'])
        rows.append([label,*[f'{-x.at[(h,m),"mean"]:.4f}' for h,m in ((5,'ic'),(5,'rank_ic'),(20,'ic'),(20,'rank_ic'))]])
    parts.append(r'''\newpage\section{高价格反转与低价格反转：哪一段更有效？}
在相同样本上，四种评分的预测结果如下。原实验保存的是正向收益分数，本报告对其IC与RankIC统一取负，转为上述反转定义，避免符号混用。
''')
    parts.append(table(['因子','5日IC','5日RankIC','20日IC','20日RankIC'],rows))
    parts.append(figure('high_low_comparison.png',r'高低价格切割的预测结果。误差线为各方法均值的95\%移动区块bootstrap区间。'))
    r5=paired[paired.comparison.eq('H_minus_L')&paired.horizon.eq(5)].iloc[0]
    r20=paired[paired.comparison.eq('H_minus_L')&paired.horizon.eq(20)].iloc[0]
    parts.append(r'''\textbf{高价格阶段明显优于低价格阶段的同向反转。}高价格反转5日、20日RankIC为0.0564、0.0711，均高于普通反转；低价格反转则为$-0.0141$、$-0.0126$，没有呈现同样的正向反转预测关系。低价格段区间包含0，不能将其负均值直接写成已经确认的动量效应。
''')
    parts.append('配对比较也支持同一样本中的高、低价格阶段差异，而不只是两根柱子的高低不同。\n')
    parts.append(table(['高价格反转减低价格反转','RankIC差异','95%区间'],[
        [f'{h}日',f'{row["mean"]:.4f}',f'[{row.ci_low:.4f}, {row.ci_high:.4f}]'] for h,row in ((5,r5),(20,r20))
    ],size=r'\footnotesize'))
    parts.append(r'''差值因子$D$的5日、20日RankIC分别为0.0521、0.0605，均未超过单独高价格反转。低价格段未显示同样的反转信号，直接相减可能改变跨股票排序并加入噪声；状态差异成立，也不保证线性做差就是更优的组合方式。
\finding{在本次已查看的历史共同样本中，高价格反转是比低价格反转和高低差值更好的候选，因此后续重点研究$B=H^{\mathrm{rev}}(25\%)$。这一选择本身属于探索，不作为独立样本外确认。}
\source{区间方法：41交易日循环移动区块bootstrap，1000次，seed=7；未来标签重叠，故不采用简单独立日假设。所有区间均未做多重比较校正。}
''')

    parts.append(r'''\newpage\section{高价格反转的分组回测：区分度提高来自哪里？}
高价格反转的页面分组结果如图\ref{fig:high}。5日、20日RankIC分别为0.0503、0.0593，均高于普通反转页面的0.0368、0.0424；平台单调性指标由0.70提高至1.00。5日调仓下，从最低组到最高组的年化收益依次为$-7.33\%$、0.81\%、2.21\%、3.59\%和4.92\%。
''')
    parts.append(figure('high_price_group_result.png',r'高价格反转的分组回测统计（据用户截图重绘）。\label{fig:high}'))
    parts.append(table(['5日调仓指标','普通反转A','高价格反转B','变化'],[
        ['最高组年化收益','4.79%','4.92%','+0.13个百分点'],
        ['最低组年化收益','−4.78%','−7.33%','−2.55个百分点'],
        ['最高组年化波动','25.25%','23.60%','−1.65个百分点'],
        ['最高组最大回撤','−39.49%','−36.34%','回撤收窄3.15个百分点'],
        ['最高组Sharpe','0.130','0.145','+0.015'],
        ['最高组单边换手','42.5%','59.7%','+17.2个百分点'],
    ],size=r'\footnotesize'))
    parts.append(r'''分层区分度的改善主要体现为\textbf{最低组更弱，而不是最高组收益大幅提高}。高减低两组年化收益率之差扩大约2.68个百分点，其中最高组仅提高0.13个百分点；这一年化收益率之差并不是实际多空组合的年化收益。对多头策略而言，更值得关注的是最高组净超额收益，以及较低波动和较浅回撤能否在相同执行口径下保持。
页面中普通版和改进版5日有效资产分别为2659和2614，覆盖率95\%和93\%。因此页面差异同时可能包含信号和样本变化，不能全部归因于价格切割。费用、退市和停牌退出处理尚未独立复算，页面回测应视为研究证据，而不是可交易净收益的最终证明。
\source{59.7\%换手率来自用户前文补充，原改进版截图未显示该值；普通版截图注明最高层等权单边、含首次建仓，共189次5日调仓。重绘图使用年化分层柱形，不估造原逐日净值路径。}
''')

    corr=read(E/'factor_correlations_summary.csv')
    corr=corr[corr.factor_a.eq('ordinary')&corr.factor_b.eq('price_high')].set_index('metric')
    parts.append(r'''\newpage\section{相关性检验：新排序是否只是普通反转的重复？}
高价格反转只使用一部分日收益，普通反转聚合整个窗口，因此两者可能共享反转信息，又保留不同的路径暴露。首先在每个形成日、共同有效股票上计算评分的Pearson与Spearman相关，再对日度相关系数取时间均值。相关性检验不使用未来收益，故可覆盖2022-02-08至2025-12-31的949个形成日。
''')
    parts.append(table(['相关性指标','日度均值','95%区间'],[
        [label,f'{corr.at[key,"mean"]:.4f}',f'[{corr.at[key,"ci_low"]:.4f}, {corr.at[key,"ci_high"]:.4f}]']
        for key,label in [('pearson','Pearson评分相关'),('spearman','Spearman排序相关'),('top_overlap_fraction','最高10%股票重合比例')]
    ]))
    parts.append(figure('correlation_rolling.png',r'普通反转与高价格反转的60日滚动平均相关及最高10\%重合比例。图中相关性不是未来收益IC。'))
    parts.append(r'''Pearson相关约0.5772、Spearman约0.5274，表明高价格反转既与普通反转共享明显信息，又没有完全复制其排序。最高10\%股票平均重合比例为43.01\%，也说明两种方法在高分候选中存在实质差异；重合比例的分母是每个因子的最高10\%股票数，不是两组股票并集。
但\textbf{“排序不同”与“包含新增预测信息”是两件事}。低相关可以由噪声、尺度非线性、波动率或样本变化造成；即使分数完全不同，也可能都不能预测未来收益。要检验增量，必须把新评分中能够由基准解释的部分剔除，再看剩余部分是否仍与未来收益有关。
本研究因此继续做逐日截面回归。回归只使用形成日已知评分，不使用未来标签拟合；随后将残差放到与基准相同的股票、日期和收益标签上评价。因子相关性可以使用949日，预测比较只能使用有完整前瞻标签的928日，这两个样本长度不能混为一谈。
''')

    residual_rows=[]
    for sample,data,names in [('历史',hist,['high_price','residual_R','residual_R_vol']),('2026',oos,['B25','residual_R','residual_R_vol'])]:
        for name,label in zip(names,['原始高价格反转B','剔除普通反转后的残差','再剔除波动率后的残差']):
            x=data[data.factor.eq(name)&data.metric.eq('rank_ic')].set_index('horizon')
            residual_rows.append([sample,label,f'{x.at[5,"mean"]:.4f}',f'{x.at[20,"mean"]:.4f}'])
    parts.append(r'''\newpage\subsection{回归取残差：检验普通反转之外的信息}
对每个形成日$T$做含截距的横截面回归，将高价格反转$B$分解为普通反转能够线性解释的部分和残差：
\begin{equation}B_{i,T}=\alpha_T+\beta_T A_{i,T}+\varepsilon_{i,T}.\label{eq:resid}\end{equation}
进一步加入20日日收益波动率$\sigma_{i,T}^{(20)}$，检验独立于普通反转与低波动暴露的剩余信号：
\begin{equation}B_{i,T}=\alpha_T+\beta_T A_{i,T}+\gamma_T\sigma_{i,T}^{(20)}+u_{i,T}.\label{eq:residvol}\end{equation}
''')
    parts.append(table(['样本','评价分数','5日RankIC','20日RankIC'],residual_rows,size=r'\footnotesize'))
    parts.append(figure('residual_increment.png','普通反转控制与波动率控制前后的RankIC。柱形为均值，不表示评分方差的收益归因。'))
    parts.append(r'''\noindent\textbf{普通反转之外仍有预测差异，低波动解释不可忽视。}\par
历史残差$\varepsilon$的5日、20日RankIC分别为0.0388、0.0471，2026年为0.0401、0.0814。进一步控制波动率后，历史降至约0.0106、0.0105，2026年降至$-0.0021$、0.0085，且2026两个期限的区间均包含0。
历史回归的平均评分$R^2$由34.47\%升至51.95\%；2026由36.43\%升至54.58\%。这些数值说明评分方差被线性解释的程度，不能理解为alpha归因百分比，也不能把未解释方差视作剩余有效信息。残差与A的线性正交是OLS性质，而不是增量预测本身。
因此，目前的证据可以支持“高价格反转不等于普通反转的简单线性缩放”，但不足以确认它独立于波动率提供稳定的新alpha。市值、行业、流动性及近期收益仍可能构成竞争解释。
''')

    frows=[]
    for q in sorted(fractions.fraction.unique()):
        x=fractions[fractions.fraction.eq(q)].set_index('horizon')
        frows.append([f'{q:.0%}',int(x.iloc[0].selected_days),f'{x.at[5,"rank_ic"]:.4f}',f'{x.at[20,"rank_ic"]:.4f}'])
    parts.append(r'''\newpage\section{稳健性检验：参数邻域与不同时间}
\subsection{改变切割比例：是否依赖恰好取5天？}
固定20日窗口、反转方向、评价日期与股票样本，只改变高价日比例$q$。这一实验排查原25\%是否只是一个精细调参得到的孤立点；所有8档参数均记录，不能只披露历史最优参数。
''')
    parts.append(table(['高价日比例','选取天数','5日RankIC','20日RankIC'],frows,size=r'\footnotesize'))
    parts.append(figure('fraction_sensitivity.png',r'历史切割比例敏感性。阴影为均值的95\%区间；竖虚线为固定主版本25\%。'))
    parts.append(r'''20\%—50\%构成较宽的平台，5日RankIC约0.0564—0.0578、20日约0.0693—0.0738。40\%的历史点估计最高，但相对25\%的5日增量仅0.00136，95\%区间$[-0.00261,0.00530]$；20日增量0.00272，区间$[-0.00209,0.00782]$。50\%的配对增量区间也包含0，没有充分证据支持改动原25\%参数。
10\%只用2日，较依赖少数观察；75\%至100\%纳入更多状态，结果逐渐接近普通反转。100\%对应全窗口日收益的负均值，与累计收益取负并不完全相同。以上支持一定的\textbf{参数邻域稳健性}，但历史敏感性不能替代未见样本确认。
''')

    arows=[]
    for year in (2022,2023,2024,2025):
        x=annual[annual.cohort.eq('strict20')&annual.year.eq(year)].set_index(['horizon','factor'])
        arows.append([year,*[f'{-x.at[(h,name),"rank_ic"]:.4f}' for h,name in ((5,'M20'),(5,'high_mean'),(20,'M20'),(20,'high_mean'))]])
    parts.append(r'''\newpage\subsection{不同年份：优势是否随时间保持？}
参数平台只说明结果不依赖某一精细比例，不能说明不同市场环境都有效。进一步按年份比较普通反转与高价格反转，保持因子定义和共同样本口径不变。
''')
    parts.append(table(['年份','A 5日','B 5日','A 20日','B 20日'],arows))
    parts.append(figure('annual_stability.png','分年RankIC比较，方向统一为反转。2022年从2月8日起，2025年预测形成日截止12月2日，不是完整年度。'))
    parts.append(r'''高价格反转在2022—2024年的两个期限均高于普通反转，但2025年落后：5日为0.0589对0.0660，20日为0.0616对0.0776。它的预测方向在四年平均值中均为正，\textbf{相对基准的优势却不具备逐年一致性}。
这一区分很重要。“因子在每年平均都为正”不等于“每年都优于基准”，更不等于“扣费净收益每年都更高”。前者描述自身方向，后者才涉及新增设计的实际价值。市场趋势、波动环境或资金结构变化都可能影响两种排序的相对表现。
同时，历史年份和比例都已经查看，不能重新挑选表现较好的年份当作未见验证。原25\%版本是否有延续性，应由预先固定定义的新数据评价，下一节单独报告2026年的结果。
\finding{当前结果呈现“参数上有宽平台，时间上有阶段差异”。稳健性应据实表述为有条件成立，不能为了得到统一结论而隐去2025年。}
''')

    orows=[]
    for name,label in [('A','普通反转A'),('B25','高价格反转B'),('C_equal','标准化等权组合C')]:
        x=oos[oos.factor.eq(name)].set_index(['horizon','metric'])
        orows.append([label,*[f'{x.at[(h,m),"mean"]:.4f}' for h,m in ((5,'ic'),(5,'rank_ic'),(20,'ic'),(20,'rank_ic'))]])
    ocontrast=read(E/'confirmation_contrasts.csv')
    prows=[]
    for name,label in [('B25','B − A'),('C_equal','C − A')]:
        for h in (5,20):
            r=ocontrast[ocontrast.candidate.eq(name)&ocontrast.baseline.eq('A')&ocontrast.horizon.eq(h)&ocontrast.metric.eq('rank_ic')].iloc[0]
            prows.append([label,h,f'{r["mean"]:+.4f}',f'[{r.ci_low:+.4f}, {r.ci_high:+.4f}]'])
    parts.append(r'''\newpage\subsection{2026年固定定义评价：均值改善与统计不确定性}
本轮在查看2026因子结果前固定20日窗口、25\%切割和完整有效日要求，不将历史最优比例回填主版本。评价为2026-01-05至9月30日的181个形成日，沿用三指数PIT并集；先在同一形成截面标准化，再构造$C=\tfrac12z_T(A)+\tfrac12z_T(B)$，不搜索权重。
''')
    parts.append(table(['方案','5日IC','5日RankIC','20日IC','20日RankIC'],orows,size=r'\footnotesize'))
    parts.append(figure('confirmation_rank_ic.png','2026年固定定义RankIC比较。误差线为均值区间，方法间增量使用下表配对区间。'))
    parts.append(table(['比较','期限','RankIC增量','95%区间'],prows,size=r'\footnotesize'))
    parts.append(r'''B和C的平均RankIC高于A，但\textbf{预定5日主期限的配对增量区间均包含0}。C的20日增量区间为正，只能作为次要证据，不能事后改为主指标。2026年第二季度A/B的5日RankIC约$-0.0344/-0.0331$，第三季度则约0.1663/0.1805，也显示较强市场状态依赖。
\source{成分与参考日历仅验收到9月30日，故不是截至11月底的全年回测。1913只形成期并集成分均取得行情，各日1800只应有成分无下载代码缺失；最后5/20日标签到10月15日/11月5日。该区间现已查看，不能再次作为P5未见保留期。}
''')

    costs=read(E/'user_turnover_cost_estimates.csv')
    crows=[[f'{r.one_way_fee*10000:.0f}bp',f'{r.ordinary_cost_per_5d_rebalance*10000:.2f}bp',f'{r.improved_cost_per_5d_rebalance*10000:.2f}bp',f'{r.extra_cost_per_5d_rebalance*10000:.2f}bp'] for r in costs.itertuples()]
    parts.append(r'''\newpage\section{经济意义：价格位置、交易压力与低波动暴露}
\subsection{为什么高价格阶段可能更有反转信息？}
一种解释是\textbf{暂时性买入压力与注意力效应}。同样的20日累计上涨，如果更集中在相对高价阶段，可能更容易伴随追涨和短期情绪交易，随后出现修正。高、低价格段的预测差异与这一故事相容，但本研究没有订单流、新闻或资金流数据，不能据此确认因果机制。
另一种解释是\textbf{收益路径与近期收益的重新加权}。窗口高点在趋势行情中可能更靠近形成日，因此高价切割同时改变了收益观察的时间位置，而不只是价格状态。高价与低价两段的差异，也可能包含“近期收益比远期收益更容易反转”的效应，需要加入近5日收益、最高价发生时点等对照进一步检验。
第三种解释是\textbf{波动率暴露}。回归取残差后再控制20日波动率，预测关系在历史和2026年均明显衰减。高价段少数日收益的反向评分，可能在截面上倾向低波动股票。现有证据对这一竞争解释的支持，比对独立注意力机制的支持更直接；但波动控制同样不是完整的因果归因。
\subsection{从排序优势到投资价值：换手是约束}
用户提供的历史最高组单边换手为A的42.5\%与B的59.7\%，后者提高17.2个百分点。若换手以净资产为分母、买卖规模近似相等、买卖各单边费率为$c$，则每次调仓费用近似为
\begin{equation}\mathrm{Cost}\approx2c\tau,\qquad\Delta\mathrm{Cost}\approx2c(0.597-0.425).\end{equation}
''')
    parts.append(table(['各单边费率','A费用/次','B费用/次','额外费用/次'],crows,size=r'\footnotesize'))
    parts.append(r'''在教学买卖各0.15\%费用下，额外成本约5.16bp/次，按243/5次线性累加约2.51个百分点/年。这是条件估算，未计滑点，不是实测净收益扣减；也不能与截图最高组0.13个百分点的年化差直接相减，因为页面费用口径及逐期成交仍未核验。
\subsection{研究结论}
高价格反转在历史高低段对照中更好，且原25\%附近存在较宽的参数平台。页面结果显示更强分层区分度和略有改善的最高组风险指标；但时间优势并非逐年一致，今年主期限增量尚不显著，波动控制后剩余预测关系较弱。\textbf{它更适合作为收益路径结构的研究候选，而非已确认独立、稳定且扣费有效的新alpha。}
下一步应优先完成同样本、同执行、同费用的A/B/C和“普通反转＋低波动”竞争组合比较，再检验市值、行业、流动性及近期收益控制。停牌、退市退出和不可交易资金占用也须处理，避免冻结旧持仓造成缺乏经济意义的账面结果。
''')

    parts.append(r'''\newpage\appendix\section{数据口径、核验与复现说明}
\subsection{三类结果分别解读}
用户页面截图来自2022—2025年全市场口径，显示949个交易日；A/B覆盖率和有效股票不同。页面原生IC采用收盘标签，本报告重绘保留其原始统计，不与次日开盘标签强行对齐。原图未以文件保存到当前工作区，按用户授权重绘诊断卡、年化分层柱形和风险表，未模拟或插值逐日净值。
历史脚本使用三指数PIT共同样本，预测评价为928日。历史行情含2431只曾入池股票，部分历史成分缺行情，不能称为完整无遗漏全A样本。形成观测共1,653,437条，5日/20日共同有效标签1,650,909条。因子相关性和回归无需未来标签，形成样本可延伸至949日。
2026采用独立下载与清洗目录，不覆盖旧快照。评价181日；形成样本平均约1775只，两期限共同有效标签平均约1773只。脚本分组为形成日先分组，未来缺价只影响评价覆盖，不重新按标签有效性选股。分组标签收益有重叠，不能视作可执行净组合曲线。
\subsection{推断、搜索与实现核验}
历史高低价因子是已查看数据上的选择，假设卡形成晚于最初探索，未冒充历史预注册。历史8档比例全部保留，不用最优比例改变2026主版本；2026定义与C等权规则在查看本轮结果前单独固定。已经查看的形成与标签区间不再用作P5未见最终保留期。
均值和配对差异区间采用41日循环移动区块bootstrap、1000次、seed=7，未做多重比较校正。区间包含0表示当前样本不足以确认相应改善，不表示效应被证明严格为零。残差只剔除所设线性暴露，不等于完全经济解释。
历史比例1504条、2026固定比例40条独立标量复算最大误差均为0，25\%实验与正式因子一致；相关实现测试17项通过。输入、代码及产物哈希随原运行manifest保存，本报告附加保存截图转录、配对比较、插图与TeX源文件。
\subsection{复现入口与参考材料}
\begin{itemize}
\item 本版报告生成：\texttt{scripts/build\_project3\_research\_report.py}；正文与数学公式均由XeLaTeX排版。
\item 高低价格对照：\texttt{scripts/research\_price\_split\_momentum.py}。
\item 残差检验：\texttt{scripts/research\_high\_price\_residual.py}。
\item 比例及2026评价：\texttt{scripts/research\_project3\_validation.py}。各实验使用空输出目录，避免覆盖冻结产物。
\item 定义冻结与候选日志位于\texttt{projects/project3\_high\_price\_reversal/}；本版图、表、TeX和PDF位于\texttt{reports/project3\_high\_price\_reversal\_research/}。
\end{itemize}
\noindent [1] 开源证券，2020年5月16日，《市场微观结构研究系列（7）：振幅因子的隐藏结构》。本研究借鉴切割思想，将对象由振幅改为日收益，不声称复现该报告全部策略。
\par\noindent [2] CF2026 Project 3课程说明：从复现已有方法到检验新想法。
\par\noindent [3] QuantLab研究运行CSV、manifest与用户提供的页面截图及换手数据。
\source{AI用于候选讨论、编程、核验及报告整理；数值由确定性公式与已保存行情生成，经济故事仍为待检验假说。当前缺少A/B/C实际净组合比较，本文不冒充已补齐全部要求的最终课程提交。}
\end{document}
''')
    return '\n'.join(parts)


def main():
    from pypdf import PdfReader
    OUT.mkdir(parents=True,exist_ok=True)
    evidence_manifest=json.loads((PROJECT/'build_manifest.json').read_text())
    for name,digest in evidence_manifest['files'].items():
        if sha(PROJECT/name)!=digest:
            raise ValueError(f'来源材料已变化：{name}')
    data=build_charts()
    tex=OUT/'high_price_reversal_research_report.tex'
    tex.write_text(make_tex(*data),encoding='utf-8')
    logs=[]
    for _ in range(2):
        result=subprocess.run(['xelatex','-no-shell-escape','-interaction=nonstopmode','-halt-on-error',tex.name],cwd=OUT,capture_output=True,text=True,timeout=90)
        logs.append(result.stdout+result.stderr)
        if result.returncode:
            (OUT/'build.log').write_text('\n'.join(logs),encoding='utf-8')
            raise RuntimeError('TeX编译失败，见输出目录build.log')
    (OUT/'build.log').write_text('\n'.join(logs),encoding='utf-8')
    pdf=tex.with_suffix('.pdf')
    reader=PdfReader(pdf)
    full=''.join(page.extract_text() for page in reader.pages)
    for token in ('0.0564','0.0711','0.0368','0.0503','42.5','59.7','2025'):
        assert token in full,token
    assert all(len(page.extract_text())>100 for page in reader.pages)
    if 'Missing character:' in logs[-1]:
        raise RuntimeError('TeX存在缺字，需要检查字体')
    manifest={'date':'2026-11-28','pages':len(reader.pages),'typesetting':'XeLaTeX, amsmath, Noto CJK',
              'image_policy':'用户授权按截图重绘。诊断与风险数值为截图转录；无原始逐日NAV，不补造历史曲线。',
              'script_sha256':sha(Path(__file__)), 'input_sha256':INPUTS,
              'project_materials_manifest_sha256':sha(PROJECT/'build_manifest.json'),
              'outputs':{p.name:sha(p) for p in OUT.iterdir() if p.suffix in ('.pdf','.tex','.png','.csv')},
              'net_portfolio_verified':False}
    (OUT/'report_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'pdf':str(pdf),'pages':len(reader.pages),'bytes':pdf.stat().st_size,'figures':len(list(OUT.glob('*.png')))},ensure_ascii=False))


if __name__=='__main__':
    main()
