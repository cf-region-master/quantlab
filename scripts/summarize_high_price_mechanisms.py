"""汇总三组机制检验、中文图表和TeX补充；不修改原实验或重选参数。"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

os.environ.setdefault('MPLCONFIGDIR','/tmp/quantlab-mpl')
os.environ.setdefault('XDG_CACHE_HOME','/tmp/quantlab-cache')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

from quantlab.config import ROOT
from quantlab.research.conditional_returns import mean_interval
from plot_return_states import setup_font
from build_project3_research_report import table, figure

PROJECT=ROOT/'projects/project3_high_price_reversal'
BASE=ROOT/'reports/project3_high_price_reversal_research'
OUT=ROOT/'reports/high_price_mechanism_experiments'
RUNS={'历史2022—2025':ROOT/'reports/runs/high_price_mechanisms_2022_2025',
      '2026复查':ROOT/'reports/runs/high_price_mechanisms_2026'}
COLORS=['#788c9d','#316ba4','#a590bb','#bf636a']


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_runs():
    results={}
    for sample,folder in RUNS.items():
        meta=json.loads((folder/'manifest.json').read_text())
        for p,digest in meta['input_sha256'].items():
            assert sha(p)==digest,p
        for p,digest in meta['code_sha256'].items():
            assert sha(p)==digest,p
        for p,digest in meta['outputs'].items():
            assert sha(folder/p)==digest,p
        results[sample]={name:pd.read_csv(folder/f'{name}.csv') for name in
                         ('summary','contrasts','age_daily','fit_summary','group_summary','groups','independent_audit')}
    return results


def metric(results,sample,factor,h=5):
    data=results[sample]['summary']
    return data[data.factor.eq(factor)&data.horizon.eq(h)&data.metric.eq('rank_ic')].iloc[0]


def contrast(results,sample,candidate,baseline,h=5):
    data=results[sample]['contrasts']
    return data[data.candidate.eq(candidate)&data.baseline.eq(baseline)&data.horizon.eq(h)&data.metric.eq('rank_ic')].iloc[0]


def save(fig,name):
    fig.savefig(OUT/name,dpi=200,bbox_inches='tight',facecolor='white');plt.close(fig)


def charts(results):
    setup_font()
    fig,axes=plt.subplots(1,2,figsize=(10.5,3.2),sharey=True)
    names=['E_A','E_A_R5','E_A_VOL','E_FULL']
    labels=['仅控制A','A+近5日','A+波动率','A+近5日+波动率']
    for ax,sample in zip(axes,RUNS):
        for i,name in enumerate(names):
            r=metric(results,sample,name)
            ax.bar(i,r['mean'],color=COLORS[i],width=.56)
            ax.errorbar(i,r['mean'],yerr=[[r['mean']-r.ci_low],[r.ci_high-r['mean']]],fmt='none',color='#243e55',capsize=4,lw=1)
        ax.set_xticks(range(4),labels,rotation=12,fontsize=8)
        ax.set_title(sample+' · 5日RankIC',loc='left',fontsize=11)
        ax.axhline(0,color='#617485',lw=.8);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.tight_layout();save(fig,'mechanism_01_controls.png')

    fig,axes=plt.subplots(1,2,figsize=(10.5,3.0),sharey=True)
    names=['H_old_contrib','H_recent_contrib','L_old_contrib','L_recent_contrib']
    labels=['高价·前10日','高价·后10日','低价·前10日','低价·后10日']
    for ax,sample in zip(axes,RUNS):
        for i,name in enumerate(names):
            r=metric(results,sample,name)
            ax.bar(i,r['mean'],color=['#316ba4','#bf636a','#9bafbe','#ceaaa7'][i],width=.55)
            ax.annotate(f'{r["mean"]:.4f}',(i,r['mean']),xytext=(0,5 if r['mean']>=0 else -12),textcoords='offset points',ha='center',fontsize=8)
        ax.set_xticks(range(4),labels,rotation=10,fontsize=8)
        ax.set_title(sample+' · 5日RankIC',loc='left',fontsize=11)
        ax.axhline(0,color='#617485',lw=.8);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.tight_layout();save(fig,'mechanism_02_contributions.png')

    fig,axes=plt.subplots(1,2,figsize=(10,2.8))
    for ax,sample in zip(axes,RUNS):
        a=np.array([[metric(results,sample,f'{p}_{h}_balanced')['mean'] for h in ('old','recent')] for p in ('H','L')])
        im=ax.imshow(a,cmap='RdBu_r',norm=TwoSlopeNorm(vmin=-.06,vcenter=0,vmax=.06),aspect='auto')
        ax.set_xticks([0,1],['前10日内取5天','后10日内取5天']);ax.set_yticks([0,1],['高价段','低价段'])
        ax.set_title(sample+' · 5日RankIC',loc='left',fontsize=11)
        for i in range(2):
            for j in range(2):
                ax.text(j,i,f'{a[i,j]:.4f}',ha='center',va='center',fontsize=14,color='white' if abs(a[i,j])>.04 else '#233e56')
    fig.tight_layout();save(fig,'mechanism_03_balanced.png')

    fig,axes=plt.subplots(1,2,figsize=(10.7,3.2),sharey=True)
    names=['A','B','R5','V','C_AB','C_AV','C_AR5'];labels=['普通A','高价B','近5日','低波动','A+B','A+低波动','A+近5日']
    for ax,sample in zip(axes,RUNS):
        y=[metric(results,sample,n)['mean'] for n in names]
        bars=ax.bar(range(7),y,color=['#8a9baa','#bf636a','#b8c1ca','#52a0a0','#a38cb5','#228584','#c3a16e'],width=.65)
        ax.bar_label(bars,labels=[f'{v:.3f}' for v in y],padding=3,fontsize=8)
        ax.set_xticks(range(7),labels,rotation=18,fontsize=8)
        ax.set_title(sample+' · 5日RankIC',loc='left',fontsize=11)
        ax.axhline(0,color='#617485',lw=.8);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
        ax.set_ylim(-.012,.094)
    fig.tight_layout();save(fig,'mechanism_04_competitors.png')

    fig,axes=plt.subplots(1,2,figsize=(10.3,3.1),sharey=True)
    for ax,sample in zip(axes,RUNS):
        g=results[sample]['group_summary']
        for factor,label,color in [('C_AB','A+B','#bf636a'),('C_AV','A+低波动','#228584')]:
            p=g[g.factor.eq(factor)&g.horizon.eq(5)].sort_values('group')
            ax.plot(p.group,p.excess_return*10000,'o-',color=color,label=label,lw=1.7)
        ax.set_title(sample+' · 5日标签收益',loc='left',fontsize=11)
        ax.set_xticks(range(1,6));ax.set_xlabel('评分分层：1低 → 5高')
        ax.axhline(0,color='#617485',lw=.8);ax.grid(alpha=.15)
    axes[0].set_ylabel('相对共同股票等权均值（bp）');axes[0].legend(frameon=False,fontsize=9)
    fig.tight_layout();save(fig,'mechanism_05_groups.png')


def rows_by_factor(results,names):
    return [[label,*[f'{metric(results,sample,name,h)["mean"]:.4f}' for sample in RUNS for h in (5,20)]] for name,label in names]


def markdown(results):
    lines=['# 高价格反转的经济解释：三组追加实验','',
           '固定原20日/25%定义，不搜索权重。复用历史928日和2026年1—9月181日共同样本；A/B评分、IC、形成及标签人数均逐日对齐旧实验。2026已经查看，本轮是追加机制探索和跨期复查，不是新的独立样本外确认。','',
           '## 1. 近期收益与波动率控制','',
           'R5为过去5日累计收益取负，vol20为20日日收益样本标准差；逐日含截距回归B，拟合在读取未来标签前进行。','',
           '| 残差模型 | 历史5日 | 历史20日 | 2026年5日 | 2026年20日 |','|---|---:|---:|---:|---:|']
    models=[('E_A','仅控制A'),('E_A_R5','A+R5'),('E_A_VOL','A+vol20'),('E_FULL','A+R5+vol20')]
    for row in rows_by_factor(results,models):lines.append('| '+' | '.join(row)+' |')
    lines+=['','![控制检验](../../reports/high_price_mechanism_experiments/mechanism_01_controls.png)','',
            '控制A+R5后的残差在两个时期、两个期限仍为正，均值区间均不包含0，近期收益不是充分解释。加入波动率后信号明显变弱。完整控制模型的四个均值区间都包含0：','']
    for sample in RUNS:
        for h in (5,20):
            r=metric(results,sample,'E_FULL',h)
            lines.append(f'- {sample}，{h}日：{r["mean"]:.5f}，95%区间[{r.ci_low:.5f}, {r.ci_high:.5f}]。')
    lines+=['','不能由此证明三个控制变量在数学或经济上完全解释B；它表示未确认所设线性控制之外的稳定预测增量。','',
            '## 2. 价格×时间位置','',
            '先把原高价5日的收益按前/后10日拆分，两个贡献均除以固定5，因此严格相加等于B。某半窗没有入选日时贡献为0，不是将缺失收益填0；原窗口缺行情时整个评分仍缺失。','',
            '| 原分数贡献 | 历史5日 | 历史20日 | 2026年5日 | 2026年20日 |','|---|---:|---:|---:|---:|']
    for row in rows_by_factor(results,[(n,l) for n,l in [('H_old_contrib','高价前10日'),('H_recent_contrib','高价后10日'),('L_old_contrib','低价前10日'),('L_recent_contrib','低价后10日')]]):lines.append('| '+' | '.join(row)+' |')
    lines+=['','![贡献分解](../../reports/high_price_mechanism_experiments/mechanism_02_contributions.png)','',
            '原高价信号的近期部分更强，但不能把两项RankIC比例当作贡献百分比，RankIC不可加。高价入选日并非平均更靠近形成日：','',
            '| 样本 | 高价5日平均距今天数 | 低价5日平均距今天数 | 高价日位于后10日比例 |','|---|---:|---:|---:|']
    for sample in RUNS:
        a=results[sample]['age_daily'].mean(numeric_only=True)
        lines.append(f'| {sample} | {a.H_age:.2f} | {a.L_age:.2f} | {a.H_recent_share:.2%} |')
    lines+=['','为了不让“某半窗选不到高价日”影响对照，再在每个10日半窗口内分别取最高5日、最低5日，形成固定取样数的2×2实验。它用的是半窗内50%切割，是诊断对照，不是原20日25%主因子的直接复现。','',
            '| 平衡对照 | 历史5日 | 历史20日 | 2026年5日 | 2026年20日 |','|---|---:|---:|---:|---:|']
    cells=[('H_old_balanced','前10日高价'),('L_old_balanced','前10日低价'),('H_recent_balanced','后10日高价'),('L_recent_balanced','后10日低价')]
    for row in rows_by_factor(results,cells):lines.append('| '+' | '.join(row)+' |')
    lines+=['','![平衡切割](../../reports/high_price_mechanism_experiments/mechanism_03_balanced.png)','',
            '历史中，前、后半窗的高减低RankIC差异在两个期限区间均为正；2026均值同向，但差异区间都包含0。不能说近期高价段稳定优于早期高价段：两时期的高价“近减远”5日配对区间均包含0。','',
            '该对照只控制前/后10日的粗时间位置，仍可能存在半窗内部选中日龄、波动和收益路径差异，不是价格位置的因果识别。','',
            '## 3. 简单低波动竞争组合','',
            'V=-vol20；C_AB=0.5z(A)+0.5z(B)，C_AV=0.5z(A)+0.5z(V)，C_AR5=0.5z(A)+0.5z(R5)。标准化在共同形成截面、未来标签过滤之前进行，无权重搜索。','',
            '| 因子/组合 | 历史5日 | 历史20日 | 2026年5日 | 2026年20日 |','|---|---:|---:|---:|---:|']
    competitors=[('A','普通A'),('B','高价B'),('R5','5日反转'),('V','低波动'),('C_AB','A+B'),('C_AV','A+低波动'),('C_AR5','A+5日反转')]
    for row in rows_by_factor(results,competitors):lines.append('| '+' | '.join(row)+' |')
    lines+=['','![竞争组合](../../reports/high_price_mechanism_experiments/mechanism_04_competitors.png)','',
            'A+低波动的点估计在两个时期和两个期限均高于A+B、高价B。A+B减A+低波动的区间均包含0，故不能宣布简单组合显著、稳定胜出，但没有证据表明复杂切割优于该简单竞争基准。','',
            '| 配对差异 A+B 减 A+低波动 | 期限 | RankIC差异 | 95%区间 |','|---|---:|---:|---|']
    for sample in RUNS:
        for h in (5,20):
            r=contrast(results,sample,'C_AB','C_AV',h)
            lines.append(f'| {sample} | {h}日 | {r["mean"]:.5f} | [{r.ci_low:.5f}, {r.ci_high:.5f}] |')
    lines+=['','### 最高组收益并非一致更高','',
            'RankIC衡量整体截面排序，不保证最高20%股票的收益更高。相同形成分组的5日未扣费标签均值如下（非净组合收益）：','',
            '| 样本 | 评分 | 最高组标签均值bp | 相对共同股票等权均值bp |','|---|---|---:|---:|']
    for sample in RUNS:
        g=results[sample]['group_summary']
        for name,label in [('A','普通A'),('B','高价B'),('C_AB','A+B'),('C_AV','A+低波动')]:
            r=g[g.factor.eq(name)&g.horizon.eq(5)&g.group.eq(5)].iloc[0]
            lines.append(f'| {sample} | {label} | {r.mean_return*10000:.2f} | {r.excess_return*10000:.2f} |')
    lines+=['','![分组对照](../../reports/high_price_mechanism_experiments/mechanism_05_groups.png)','',
            '历史最高组A+B的5日平均标签收益为21.35bp，A+低波动为18.08bp；2026两者为2.45bp和3.08bp。差异的配对区间均含0。不能把A+低波动更高的RankIC解释成更高的最高组多头收益，更不能直接推断扣费优势。','',
            '## 4. 评价边界与核验','',
            '本轮是因子评分合成和未扣费前瞻标签分组对照，不是新增的可交易净组合回测。没有用用户历史全市场换手率扣本轮PIT样本收益，也不声称A+低波动换手更低。真正的同调仓同成本净组合比较仍需成交、停牌和退市退出处理。','',
            '所有参数在本轮结果前记录；2026已查看，不作为新的holdout。区间用41日循环移动区块bootstrap、1000次、seed=7，未多重校正；机制解释不是因果结论。','']
    for sample in RUNS:
        audits=results[sample]['independent_audit']
        lines.append(f'- {sample}：独立核验{len(audits)}条，最大误差{audits.max_error.max():.3g}。')
    lines+=['','回归R²摘要仅对共同评价的928/181日汇总，旧报告部分回归摘要使用949个形成日，口径略有不同。','',
            '经济解释更新：目前更支持“价格路径切割叠加低波动暴露”，而非“只是在使用最近收益”。前后半窗对照仍有高低价差异，但未证明注意力、追涨或订单压力的因果机制，也未确认控制后的独立新alpha。','']
    return '\n'.join(lines)


def tex_blocks(results):
    header=['模型/分数','历史5日','历史20日','2026年5日','2026年20日']
    blocks=[]
    blocks.append(r'''\newpage\section{经济机制追加检验}
本轮固定原20日25\%主版本，复用历史928日与2026年1—9月181日共同样本。A/B评分、IC及形成与标签人数均逐日对齐旧实验。2026结果此前已查看，因此以下属于追加机制探索与跨期复查，不是新的独立样本外确认。
\subsection{近期收益控制：高价反转只是近5日反转吗？}
定义$R^5_{i,T}=-(C_{i,T}/C_{i,T-5}-1)$，以逐日截面回归控制普通20日反转、近5日反转及20日收益波动率：
\begin{equation}B_{i,T}=\alpha_T+\beta_T A_{i,T}+\delta_T R^5_{i,T}+\gamma_T\sigma^{20}_{i,T}+u_{i,T}.\end{equation}
按是否加入$R^5$和$\sigma^{20}$做四组对照。所有模型在同一形成样本上拟合，未来收益不参与回归。下表为各模型残差的RankIC。
''')
    blocks.append(table(header,rows_by_factor(results,[('E_A','仅控制A'),('E_A_R5','A+近5日反转'),('E_A_VOL','A+波动率'),('E_FULL','A+近5日反转+波动率')]),size=r'\footnotesize'))
    blocks.append(figure('mechanism_01_controls.png',r'逐步控制后的5日RankIC，误差线为95\%区块bootstrap区间。20日结果见表。'))
    blocks.append(r'''\textbf{近5日收益不是充分解释，波动率是更强的竞争解释。}只控制A和近5日收益后，残差在两个时期、两个期限均为正，均值区间均不含0。加入波动率后则明显变弱：完整控制的历史5/20日RankIC为0.0058/0.0073，2026为$-0.0058$/0.0060，四个区间均包含0。
这削弱了“高价格反转仅仅是近5日反转”的判断，也削弱了“独立价格位置alpha已被确认”的判断。控制后的不显著不等于效应被证明为零，更不等于控制变量在经济上完全解释B。
\source{四组模型均含截距，vol20为20日简单收益样本标准差（ddof=1）。回归摘要只对共同评价日汇总，历史旧报告的部分R²摘要基于949个形成日，不能直接混比。}
''')

    blocks.append(r'''\newpage\subsection{价格与时间切割之一：原高价信号的可加分解}
先保持原20日最高5天的选择不变，将这些日子的收益按前10日和后10日拆开。每部分仍除以固定5，因而严格满足
\begin{align}
B^{\mathrm{old}}_{i,T}&=-\frac15\sum_{s\in H_{i,T}(5)\cap W_T^{\mathrm{old}}}r_{i,s},\quad
B^{\mathrm{recent}}_{i,T}=-\frac15\sum_{s\in H_{i,T}(5)\cap W_T^{\mathrm{recent}}}r_{i,s},\\
B_{i,T}&=B^{\mathrm{old}}_{i,T}+B^{\mathrm{recent}}_{i,T}.
\end{align}
某半窗没有入选高价日时，该贡献为0；这不是将缺失日收益填0。原窗口质量不合格时整个评分保持缺失。低价5天按相同方式分解。
''')
    blocks.append(table(header,rows_by_factor(results,[('H_old_contrib','高价前10日贡献'),('H_recent_contrib','高价后10日贡献'),('L_old_contrib','低价前10日贡献'),('L_recent_contrib','低价后10日贡献')]),size=r'\footnotesize'))
    blocks.append(figure('mechanism_02_contributions.png','原高低价5日信号按时间拆分后的5日RankIC。分数贡献可加，RankIC不可加。'))
    age_rows=[]
    for sample in RUNS:
        a=results[sample]['age_daily'].mean(numeric_only=True)
        age_rows.append([sample,f'{a.H_age:.2f}',f'{a.L_age:.2f}',f'{a.H_recent_share:.2%}'])
    blocks.append(table(['样本','高价日平均距今天数','低价日平均距今天数','高价日位于后10日比例'],age_rows,size=r'\footnotesize'))
    blocks.append(r'''原高价信号的近期贡献项预测更强，但高价日并不是平均更靠近今天：两个时期高价日平均日龄均略大于低价日，约47\%的高价入选日落在后10日。因而不能用“高价日总是更近”来解释全部现象。
贡献项的差别仍混合了入选天数、价格位置和收益幅度；尤其某半窗可能一个入选日也没有。因此还需要固定每个半窗的取样数，下一页给出平衡对照。
''')

    blocks.append(r'''\newpage\subsection{价格与时间切割之二：每个半窗固定取5天}
分别在前10日、后10日内取最高5日与最低5日，形成“价格高低$\times$时间远近”的四格对照。每格固定5天，避免原高价日集中在某一半窗导致另一格没有观察。这里按半窗内50\%切割，是机制诊断，不是原20日25\%版本的直接复现。
''')
    cells=[('H_old_balanced','前10日高价'),('L_old_balanced','前10日低价'),('H_recent_balanced','后10日高价'),('L_recent_balanced','后10日低价')]
    blocks.append(table(header,rows_by_factor(results,cells),size=r'\footnotesize'))
    blocks.append(figure('mechanism_03_balanced.png','每个10日半窗内各取5天的平衡对照。色块与数字为5日RankIC，两个样本采用同一色阶。'))
    prows=[]
    for sample in RUNS:
        for half,label in [('old','前10日高减低'),('recent','后10日高减低')]:
            r=contrast(results,sample,f'H_{half}_balanced',f'L_{half}_balanced')
            prows.append([sample,label,f'{r["mean"]:.4f}',f'[{r.ci_low:.4f}, {r.ci_high:.4f}]'])
    blocks.append(table(['样本','5日配对差异','RankIC增量','95%区间'],prows,size=r'\footnotesize'))
    blocks.append(r'''历史中，前、后10日内部的高价段均优于低价段，两个期限的差异区间均为正。2026的均值方向相同，但配对区间均包含0。因此，历史的价格状态差异并不只出现在窗口最近一半；不过2026尚未独立确认该差异。
另一方面，近端高价段不一定稳定优于远端高价段：高价“近减远”的5日配对区间在两个时期均包含0，2026点估计还反向。该实验只控制了粗时间位置，半窗内部日龄仍可能不同，也未控制全部波动和路径非线性，不能据此作因果判断。
''')

    blocks.append(r'''\newpage\subsection{简单竞争基准：普通反转加低波动是否已足够？}
令$V=-\sigma^{20}$，分别在共同形成截面标准化后固定等权合成：
\begin{equation}C_{AB}=\tfrac12z_T(A)+\tfrac12z_T(B),\qquad C_{AV}=\tfrac12z_T(A)+\tfrac12z_T(V).\end{equation}
另保留近5日反转及$C_{AR5}$对照，不搜索权重。下表统一报告RankIC。
''')
    competitors=[('A','普通反转A'),('B','高价格反转B'),('R5','近5日反转'),('V','低波动V'),('C_AB','A+B'),('C_AV','A+低波动'),('C_AR5','A+近5日反转')]
    blocks.append(table(header,rows_by_factor(results,competitors),size=r'\footnotesize'))
    blocks.append(figure('mechanism_04_competitors.png','简单竞争组合的5日RankIC均值。是否优于A/B组合应看配对区间，而非只比较柱高。'))
    prows=[]
    for sample in RUNS:
        for h in (5,20):
            r=contrast(results,sample,'C_AB','C_AV',h)
            prows.append([sample,h,f'{r["mean"]:.4f}',f'[{r.ci_low:.4f}, {r.ci_high:.4f}]'])
    blocks.append(table(['A+B 减 A+低波动','期限','RankIC差异','95%区间'],prows,size=r'\footnotesize'))
    blocks.append(r'''简单的A+低波动在两个时期、两个期限的均值都高于A+B，但四个配对区间都包含0。不能宣称它显著稳定胜出；同样，没有证据支持高价切割优于这一简单竞争基准。结合完整控制后的弱残差，经济解释应更重视低波动暴露。
\source{本轮“组合”指因子评分合成，分组收益为未扣费、重叠前瞻标签统计；没有新增实际可交易净组合回测，也没有假定低波动组合换手或成本一定更低。各区间未作多重校正。}
''')
    blocks.append(r'''\newpage\subsection{分组复核：RankIC更高是否等于最高组更好？}
RankIC比较的是整个截面的排序，而多头选股通常只持有高分尾部。一个评分可以通过识别更多低分弱股提高RankIC，同时不提高最高组收益。因此，还需在相同形成股票、同一未来标签下检查最高20\%股票的表现。
下表为5日标签收益均值，括号内为相对同日共同股票等权均值的差值。分组先于未来标签过滤，覆盖不够时收益缺失，不填零；它们是预测诊断，不是实际扣费组合曲线。
''')
    grows=[]
    for name,label in [('A','普通反转A'),('B','高价格反转B'),('C_AB','A+B'),('C_AV','A+低波动')]:
        row=[label]
        for sample in RUNS:
            g=results[sample]['group_summary'];r=g[g.factor.eq(name)&g.horizon.eq(5)&g.group.eq(5)].iloc[0]
            row.append(f'{r.mean_return*10000:.2f} ({r.excess_return*10000:.2f})')
        grows.append(row)
    blocks.append(table(['评分','历史最高组标签均值bp (相对值)','2026最高组标签均值bp (相对值)'],grows,size=r'\footnotesize'))
    blocks.append(figure('mechanism_05_groups.png','A/B组合与低波动竞争组合的五层收益差。未来5日标签重叠，未扣费，不是策略年化收益。'))
    gc=pd.read_csv(OUT/'group_label_contrasts.csv')
    prows=[]
    for sample in RUNS:
        r=gc[gc['sample'].eq(sample)&gc.horizon.eq(5)&gc.candidate.eq('C_AB')&gc.baseline.eq('C_AV')].iloc[0]
        prows.append([sample,f'{r["mean"]*10000:.2f}',f'[{r.ci_low*10000:.2f}, {r.ci_high*10000:.2f}]'])
    blocks.append(table(['最高组A+B减A+低波动','5日标签差bp','95%区间bp'],prows,size=r'\footnotesize'))
    blocks.append(r'''历史中A+B最高组的5日平均标签收益略高于A+低波动，2026则略低；两个差异区间均包含0。这再次说明，简单低波动组合的整体RankIC较高，不能自动解释为更好的最高组多头收益。
三项实验更适合支持如下有限判断：近期收益不是全部解释，低波动是重要竞争因素；价格时间对照仍有历史状态差异，但独立增量和实际投资价值尚未确证。下一步需要真实持仓、同调仓与费用、停牌和退市退出处理，不能将不同股票池的用户换手率直接扣在本轮标签收益上。
''')
    return '\n'.join(blocks)


def render_reports(results,block):
    from pypdf import PdfReader
    source=(BASE/'high_price_reversal_research_report.tex').read_text()
    boundary=r'\newpage\section{经济意义：价格位置、交易压力与低波动暴露}'
    assert source.count(boundary)==1
    prefix,economic_and_appendix=source.split(boundary,1)
    economic,appendix=economic_and_appendix.split(r'\newpage\appendix',1)
    cost_marker=r'\subsection{从排序优势到投资价值：换手是约束}'
    hypotheses,cost_and_conclusion=economic.split(cost_marker,1)
    mechanism_evidence=block.replace(r'\newpage\section{经济机制追加检验}','',1)
    synthesis=r'''
为使经济解释能够被检验，本节把三种机制分别转化为可否定的预测，再将控制实验和简单竞争组合置于同一论证中。以下判断依据共同样本上的结果，不将评分相关或模型残差直接解释为因果机制。
'''+table(['可能解释','若该解释足够，应观察到','本次证据'],[
        ['只是近期收益','控制近5日反转后信号消失','残差信号仍在，不能充分解释'],
        ['低波动是重要竞争因素','加波动控制后衰减，简单组合有竞争力','与结果相容，但不等于完整因果归因'],
        ['价格位置有独立效应','跨时间格和控制后仍稳定提供增量','历史格间差异存在，独立增量尚未确证'],
    ],widths=r'p{3.3cm}p{5.8cm}p{5.8cm}',size=r'\footnotesize')
    updated=(prefix+r'\newpage\section{经济解释：机制假说与竞争实验}'+hypotheses+synthesis+
             r'\newpage'+mechanism_evidence+r'\newpage'+cost_marker+cost_and_conclusion+
             r'\newpage\appendix'+appendix)
    old='高价与低价两段的差异，也可能包含“近期收益比远期收益更容易反转”的效应，需要加入近5日收益、最高价发生时点等对照进一步检验。'
    new='追加检验中，控制近5日收益后仍有正向残差信号；前后半窗内部也保留历史高低价差异，近期收益并非充分解释。但半窗内部时点与收益路径仍可能混杂，不能认为时间位置已完全被控制。'
    assert old in updated
    updated=updated.replace(old,new)
    old='下一步应优先完成同样本、同执行、同费用的A/B/C和“普通反转＋低波动”竞争组合比较，再检验市值、行业、流动性及近期收益控制。'
    new='本轮已完成评分层面的近5日控制及低波动竞争组合比较。简单组合的均值更高，但未确认稳定胜出；完整控制后也未确认独立预测增量。下一步仍需同执行、同费用的实际净组合比较，并补充市值、行业和流动性控制。'
    assert old in updated
    updated=updated.replace(old,new).replace('相关实现测试17项通过','相关实现测试20项通过')
    updated=updated.replace('当前缺少A/B/C实际净组合比较，本文不冒充已补齐全部要求的最终课程提交。',
                            'A/B/C实际净组合比较与完整交易可行性验证尚未完成，本文结论限于已报告的预测与分组证据。')
    for p in BASE.glob('*.png'):
        shutil.copy2(p,OUT/p.name)
    main_tex=OUT/'high_price_reversal_research_updated.tex'
    main_tex.write_text(updated,encoding='utf-8')
    preamble=source.split(r'\begin{document}')[0]
    standalone=preamble+r'\begin{document}'+'\n'+block.replace(r'\newpage\section{经济机制追加检验}',r'\begin{center}{\sffamily\Large\bfseries 高价格反转：三组经济机制实验}\end{center}\section{追加检验设计}',1)+r'\end{document}'
    supplement=OUT/'mechanism_experiments.tex';supplement.write_text(standalone,encoding='utf-8')
    logs={};info={}
    for path in (main_tex,supplement):
        for _ in range(2):
            run=subprocess.run(['xelatex','-no-shell-escape','-interaction=nonstopmode','-halt-on-error',path.name],cwd=OUT,capture_output=True,text=True,timeout=90)
            logs[path.name]=run.stdout+run.stderr
            if run.returncode:
                raise RuntimeError(f'TeX编译失败：{path.with_suffix(".log")}')
        log=path.with_suffix('.log').read_text()
        if any(w in log for w in ('Overfull','Missing character:','undefined references')):
            raise RuntimeError(f'排版需修正：{path.with_suffix(".log")}')
        reader=PdfReader(path.with_suffix('.pdf'))
        assert all(len(p.extract_text())>100 for p in reader.pages)
        info[path.stem]={'pages':len(reader.pages),'bytes':path.with_suffix('.pdf').stat().st_size}
    return info


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    results=read_runs();charts(results)
    report=PROJECT/'mechanism_experiments.md'
    report.write_text(markdown(results),encoding='utf-8')
    # 分组同样本、同标签的配对对照；这是标签收益，不输出假净组合收益。
    grouped=[]
    for sample,r in results.items():
        g=r['groups'];g['date']=pd.to_datetime(g.date)
        for h in (5,20):
            wide=g[g.horizon.eq(h)&g.group.eq(5)].pivot(index='date',columns='factor',values='mean_return')
            for c,b in [('C_AB','C_AV'),('C_AV','A'),('C_AB','A')]:
                grouped.append({'sample':sample,'horizon':h,'candidate':c,'baseline':b,'metric':'top_group_gross_forward_label',
                                **mean_interval(wide[c]-wide[b],samples=1000,block_days=41,seed=7)})
    pd.DataFrame(grouped).to_csv(OUT/'group_label_contrasts.csv',index=False)
    info=render_reports(results,tex_blocks(results))
    meta={'date':'2026-11-28','script_sha256':sha(Path(__file__)),'reports':info,'unseen_confirmation':False,
          'run_manifest_sha256':{str(p.relative_to(ROOT)):sha(p/'manifest.json') for p in RUNS.values()},
          'protocol_sha256':sha(PROJECT/'mechanism_protocol_2026_11_28.yaml'),
          'project_report_sha256':sha(report),'base_tex_sha256':sha(BASE/'high_price_reversal_research_report.tex'),
          'outputs':{p.name:sha(p) for p in OUT.iterdir() if p.suffix in ('.pdf','.tex','.png','.csv')}}
    (OUT/'report_manifest.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(info,ensure_ascii=False))


if __name__=='__main__':
    main()
