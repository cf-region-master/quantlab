"""将已有P3证据与用户截图读数整理为中文PDF；不重新回测或补造净值。"""
from __future__ import annotations

import hashlib
import html
import json
import os
from pathlib import Path
import shutil
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/quantlab-mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/quantlab-cache")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from quantlab.config import ROOT
from plot_return_states import setup_font

PROJECT = ROOT / "projects/project3_high_price_reversal"
EVIDENCE = PROJECT / "evidence"
OUT = ROOT / "reports/project3_high_price_reversal_pdf"
BLUE, RED, TEAL = "#32628e", "#bf625e", "#228584"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def table(headers, rows, cls=""):
    def cell(x):
        return html.escape(str(x))
    return '<table class="' + cls + '"><thead><tr>' + ''.join(f'<th>{cell(x)}</th>' for x in headers) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join(f'<td>{cell(x)}</td>' for x in row) + '</tr>' for row in rows) + '</tbody></table>'


def fig(name, caption, height=None):
    style = f' style="max-height:{height}mm"' if height else ''
    return f'<figure><img src="{name}"{style}><figcaption>{caption}</figcaption></figure>'


def section(number, title, subtitle, body):
    return f'<section class="page"><div class="kicker">QUANTLAB · CF2026 PROJECT 3</div><h1><span>{number}</span>{title}</h1><p class="subtitle">{subtitle}</p>{body}</section>'


def read(name):
    return pd.read_csv(EVIDENCE / name)


def plot_save(fig_, name):
    fig_.savefig(OUT / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig_)


def source_tables():
    # 用户本轮两张截图人工读取；首张B、次张A由次张42.5%换手和前文定义识别。
    rows = []
    groups = {
        'A普通反转': [(-4.78,23.93,-.263,-51.08,533),(1.49,21.53,-.000,-36.35,533),(3.49,21.92,.091,-34.79,532),(3.51,23.13,.087,-38.35,532),(4.79,25.25,.130,-39.49,532)],
        'B高价态反转': [(-7.33,25.74,-.343,-57.17,524),(.81,22.46,-.031,-38.14,524),(2.21,21.49,.033,-36.97,523),(3.59,21.81,.096,-34.48,523),(4.92,23.60,.145,-36.34,523)],
    }
    for factor, values in groups.items():
        for group, (annual, vol, sharpe, drawdown, holdings) in enumerate(values, 1):
            rows.append(dict(factor=factor, group=group, annual_return_pct=annual, annual_volatility_pct=vol,
                             sharpe=sharpe, max_drawdown_pct=drawdown, displayed_holdings=holdings,
                             horizon=5, source='用户2026-11-28聊天截图人工转录', independently_recomputed=False))
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT/'user_screenshot_groups.csv', index=False)
    diagnostics = pd.DataFrame([
        ('A普通反转',5,.0182,.0368,.360,11.07,.95,2659,.00238,.70,1.4509),
        ('B高价态反转',5,.0245,.0503,.750,23.03,.93,2614,.00294,1.,1.6195),
        ('A普通反转',20,.0261,.0424,.449,13.67,.95,2656,.00721,.70,1.0735),
        ('B高价态反转',20,.0330,.0593,.911,27.76,.93,2612,.00813,1.,1.4445),
    ], columns=['factor','horizon','ic','rank_ic','icir','displayed_t','coverage','effective_assets','layer_spread','monotonicity','top_bottom_terminal_nav_ratio'])
    diagnostics['source'] = '用户本轮截图人工转录；页面自身口径'
    diagnostics['independently_recomputed'] = False
    diagnostics.to_csv(OUT/'user_screenshot_diagnostics.csv', index=False)
    return frame, diagnostics


def charts(groups):
    setup_font()
    plt.rcParams.update({'font.size':10, 'axes.titleweight':'bold'})
    g = groups.pivot(index='group', columns='factor', values='annual_return_pct')
    fig_, ax = plt.subplots(figsize=(9.3,3.15))
    x = np.arange(5)
    for shift, name, color in ((-.18,'A普通反转',BLUE),(.18,'B高价态反转',RED)):
        bars = ax.bar(x+shift,g[name],width=.34,color=color,label=name)
        ax.bar_label(bars, labels=[f'{v:.2f}%' for v in g[name]], padding=3,fontsize=9)
    ax.set_xticks(x, ['1 最低','2','3','4','5 最高'])
    ax.axhline(0,color='#77838f',lw=.8)
    ax.set_ylim(-9.2,6.4)
    ax.set_ylabel('页面年化收益（%）')
    ax.legend(ncol=2,frameon=False,loc='lower right')
    ax.grid(axis='y',alpha=.16); ax.set_axisbelow(True)
    fig_.tight_layout()
    plot_save(fig_,'01_user_group_annual.png')

    fig_, axes = plt.subplots(1,3,figsize=(9.4,2.7))
    for ax, field, title, suffix in zip(axes, ('annual_return_pct','annual_volatility_pct','max_drawdown_pct'), ('最高组年化收益','最高组年化波动率','最高组最大回撤'), ('%','%','%')):
        values = groups[groups.group.eq(5)].set_index('factor').loc[['A普通反转','B高价态反转'],field]
        bars = ax.bar(['普通A','改进B'],values,color=[BLUE,RED],width=.52)
        ax.bar_label(bars,labels=[f'{v:.2f}{suffix}' for v in values],padding=4,fontsize=10)
        ax.set_title(title,fontsize=11)
        ax.set_ylim((min(0,values.min()*1.2)),max(0,values.max()*1.28))
        ax.grid(axis='y',alpha=.15); ax.set_axisbelow(True)
    fig_.tight_layout(w_pad=2)
    plot_save(fig_,'02_user_top_risk.png')

    history, oos = read('residual_summary.csv'), read('confirmation_summary.csv')
    fig_, axes = plt.subplots(1,2,figsize=(9.4,3.05),sharey=True)
    for ax,h in zip(axes,(5,20)):
        for shift, data, names, label,color in ((-.17,history,['high_price','residual_R','residual_R_vol'],'2022—2025探索',BLUE),(.17,oos,['B25','residual_R','residual_R_vol'],'2026固定定义',RED)):
            part = data[data.horizon.eq(h) & data.metric.eq('rank_ic')].set_index('factor').loc[names]
            ax.bar(np.arange(3)+shift,part['mean'],width=.32,color=color,label=label)
        ax.set_xticks(range(3),['原始B','剔除A后','剔除A与波动后'])
        ax.set_title(f'未来{h}日 RankIC',loc='left',fontsize=11)
        ax.axhline(0,color='#6e7985',lw=.8)
        ax.grid(axis='y',alpha=.15); ax.set_axisbelow(True)
    axes[0].legend(frameon=False,fontsize=8)
    fig_.tight_layout()
    plot_save(fig_,'03_residual_comparison.png')

    costs = read('user_turnover_cost_estimates.csv')
    fig_, ax = plt.subplots(figsize=(9.2,2.7))
    for name, field, color in [('普通A','ordinary_cost_per_5d_rebalance',BLUE),('改进B','improved_cost_per_5d_rebalance',RED)]:
        ax.plot(costs.one_way_fee*10000,costs[field]*10000,'o-',label=name,color=color,lw=2)
    ax.set_xlabel('买入/卖出各单边费率（bp）'); ax.set_ylabel('每次调仓费用估算（bp）')
    ax.legend(frameon=False); ax.grid(alpha=.15)
    ax.set_xticks([5,10,15,30])
    fig_.tight_layout()
    plot_save(fig_,'04_cost_sensitivity.png')


CSS = '''
@font-face{font-family:ReportCN;src:url('file:///usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')}
@font-face{font-family:ReportCN;src:url('file:///usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc');font-weight:700}
@page{size:A4;margin:15mm 17mm 17mm;@bottom-left{content:'QuantLab  |  价格位置与短期反转';font:8pt ReportCN;color:#73808b}@bottom-right{content:counter(page) ' / ' counter(pages);font:8pt ReportCN;color:#73808b}}
*{box-sizing:border-box}body{font-family:ReportCN,sans-serif;font-size:9.6pt;line-height:1.65;color:#253448;margin:0}
.page{break-after:page}.page:last-child{break-after:auto}.kicker{font-size:8pt;letter-spacing:1.5pt;color:#55788a;border-top:3px solid #228584;padding-top:9px;margin-bottom:13px}
h1{font-size:23pt;line-height:1.35;margin:6px 0 7px;letter-spacing:-.5pt}h1 span{font-size:12pt;color:#228584;display:block;margin-bottom:5px}h2{font-size:12pt;margin:15px 0 6px;color:#22596b}h3{font-size:10pt;margin:10px 0 3px}
p{margin:6px 0 9px}.subtitle{color:#71808e;font-size:9pt;margin:0 0 13px}.lead{font-size:11.4pt;line-height:1.85}.small{font-size:8pt;color:#627181;line-height:1.6}.muted{color:#627181}.tag{font-size:8pt;color:#228584}
table{width:100%;border-collapse:collapse;font-size:8.3pt;line-height:1.5;margin:9px 0 11px;table-layout:auto}thead th{background:#edf3f6;color:#31485d;font-weight:700;padding:7px 6px;border-bottom:1px solid #c3d1da;text-align:right}td{padding:6px;border-bottom:1px solid #e1e7eb;text-align:right}th:first-child,td:first-child{text-align:left}tbody tr:nth-child(even){background:#f8fafb}tr{break-inside:avoid}.compact td,.compact th{padding:5px 5px;font-size:7.9pt}.left td,.left th{text-align:left}
figure{margin:12px 0 9px;break-inside:avoid}figure img{display:block;width:100%;object-fit:contain}figcaption{font-size:7.8pt;color:#687888;line-height:1.55;margin-top:5px}
.callout{background:#eff7f6;border-left:3px solid #228584;padding:9px 12px;margin:12px 0;font-size:9.3pt;line-height:1.7}.caution{background:#faf4ee;border-left-color:#c79155}.formula{font-family:ReportCN;font-size:13pt;text-align:center;background:#f5f7fa;border:1px solid #dde5eb;padding:13px 10px;margin:12px 0;line-height:1.9}
.cards{display:flex;gap:10px;margin:15px 0}.card{width:33.33%;background:#f1f5f7;padding:11px 12px;border-top:2px solid #228584}.card b{display:block;font-size:22pt;line-height:1.5;color:#215b6b}.card span{font-size:8pt;color:#667887}.twocol{display:flex;gap:15px}.twocol>div{width:50%}ul,ol{padding-left:20px;margin:5px 0 10px}li{padding-left:2px;margin:4px 0}a{color:#225c78;text-decoration:none}code{font-size:8pt;word-break:break-all;background:#f0f4f6}.cover-title{font-size:32pt;line-height:1.35;margin:24px 0 14px}.cover-sub{font-size:13pt;color:#526878}.rule{height:1px;background:#dce5ea;margin:15px 0}.toc{font-size:8.5pt;color:#687888;line-height:1.8}.ref{font-size:8pt;line-height:1.65}.pill{font-size:8pt;color:#46727b}
'''


def build_html(groups, diagnostics):
    summary, contrasts = read('confirmation_summary.csv'), read('confirmation_contrasts.csv')
    hist = read('residual_summary.csv')
    sensitivity = read('fraction_sensitivity.csv')
    pages = []
    pages.append('''<section class="page"><div class="kicker">QUANTLAB FACTOR RESEARCH · 2026.11.28</div>
    <div class="pill">CF2026 PROJECT 3 · 研究报告</div><h1 class="cover-title">价格位置能否改善<br>20日反转？</h1>
    <p class="cover-sub">高价态反转因子的构造、分组表现与样本外检验</p>
    <p class="lead">相同的20日累计涨跌幅，可能来自不同的价格路径。本研究检验：将反转信号聚焦于股票自身窗口内的相对高价阶段，是否比普通反转更有预测价值。</p>
    <div class="cards"><div class="card"><span>截图 · 改进版5日RankIC</span><b>0.0503</b><span>普通反转：0.0368</span></div><div class="card"><span>截图 · 最高组年化收益</span><b>4.92%</b><span>普通反转：4.79%</span></div><div class="card"><span>2026 · 改进版5日RankIC</span><b>0.0673</b><span>普通反转：0.0494</span></div></div>
    <h2>主要发现</h2><p><b>分层区分度有所改善，最高组收益提升较小。</b>截图中，改进版最低组年化收益下降2.55个百分点，最高组仅提高0.13个百分点。更大的高低组差距，主要与低分组更弱有关。</p>
    <p><b>今年均值改善，稳定增量仍待确认。</b>固定原25%定义后，2026年1—9月的平均RankIC高于基准，但预定5日主期限的配对增量区间包含0；控制波动率后残差信号接近0。</p>
    <p><b>比例不必追求单点最优。</b>历史20%—50%形成较宽平台，40%的历史点估计略高，但没有充分证据证明优于原25%版本。</p>
    <div class="callout caution"><b>结论边界：</b>本报告评估预测信息与用户分组页面结果。截图收益的费用和退出处理未独立核验；尚无相同执行口径下的A/B/C实际净组合比较，不能将结果写成已验证可交易的新alpha。</div>
    <div class="rule"></div><p class="toc">阅读顺序：02 因子与样本 → 03—04 截图分组回测 → 05 历史共同样本 → 06 今年样本外 → 07 分割比例 → 08 竞争解释 → 09 换手成本 → 10 结论与复现</p>
    <p class="small">报告依据：用户本轮两张QuantLab截图、已有研究CSV及manifest。截图数值为人工转录；脚本结果来自已保存的数据快照。报告编制日期：2026年11月28日。</p></section>''')

    method_table = table(['证据层','区间 / 股票池','用途与限制'],[
        ['用户页面截图','2022—2025；用户称全市场；949交易日','5层分组；各因子有效股票不同；非严格共同样本'],
        ['历史脚本实验','2022-02-08—2025-12-02；928日','三指数PIT并集；同日、同股票、同标签比较'],
        ['2026固定定义','2026-01-05—09-30；181日','同一PIT池；约1773只共同有效标签/日；不重调参数'],
    ], 'left compact')
    pages.append(section('02','研究假设与因子定义','“高价”是同一股票自身20日窗口内的位置，不是跨股票的名义股价高低。',f'''
    <h2>从累计收益到价格路径</h2><p>普通20日反转只用窗口起止价格构造评分。改进版先按20个交易日的收盘价排序，选取最高25%（5天），再对这些交易日的日收益求均值并取负。两者均按“分数越高，预期未来收益越高”解释。</p>
    <div class="formula">r<sub>i,s</sub> = C<sub>i,s</sub> / C<sub>i,s−1</sub> − 1<br>A<sub>i,T</sub> = −(C<sub>i,T</sub> / C<sub>i,T−20</sub> − 1)<br>B<sub>i,T</sub> = − (1 / k) ∑<sub>s ∈ H<sub>i,T</sub>(k)</sub> r<sub>i,s</sub>，k = 5</div>
    <p class="small">H(k)为形成日T回看20日中收盘价最高的k个交易日；并列按时间顺序稳定排序。C为一致复权口径价格，形成信号只使用截至T收盘的数据。</p>
    <h2>可检验的假说</h2><p>相对高价阶段的上涨可能包含暂时性需求或过度交易，后续修正更强；也可能仅代表波动率、近期收益或趋势状态。若控制这些暴露后信号消失、未见区间不再改善，或额外换手抵消收益，应削弱“独立价格位置效应”的判断。</p>
    <p>将整段价格乘同一正数，B不变。价格位置可以由完整收益路径重建，因此本研究新增的是<b>收益信息的组织结构</b>，而不是独立的新原始数据源。</p>
    <h2>三层证据分别报告</h2>{method_table}
    <p>脚本要求完整20个有效日收益及21日收盘历史；正价、正量、无停牌，剔除高低价相等的日线，缺失保留NaN。A/B/C共同形成样本不依据未来收益选股；标签有效性只用于评价。</p>
    <p class="small">脚本标签为T+1开盘至T+h+1开盘（h=5/20），页面原生IC为收盘标签，不能直接混比。C=0.5z(A)+0.5z(B)，z为同一形成截面标准化。2026定义在查看本轮结果前固定；2022—2025属于已查看历史探索，不是预注册实验。</p>'''))

    drows=[]
    for h in (5,20):
        for name in ('A普通反转','B高价态反转'):
            r=diagnostics[diagnostics.factor.eq(name)&diagnostics.horizon.eq(h)].iloc[0]
            drows.append([f'{name} / {h}日',f'{r.ic:.4f}',f'{r.rank_ic:.4f}',f'{r.icir:.3f}',f'{r.coverage:.0%}',int(r.effective_assets),f'{r.monotonicity:.2f}',f'{r.top_bottom_terminal_nav_ratio:.4f}'])
    pages.append(section('03','用户分组回测：排序区分度','来源：用户本轮截图。第一张为改进版B，第二张为普通反转A；以第二张42.5%换手率及前文定义识别。',f'''
    {table(['因子 / 期限','IC','RankIC','ICIR','覆盖率','有效资产','单调性','末期高/低组比'],drows,'compact')}
    <p class="small">ICIR、单调性及末期高/低组净值比按页面原值转录。ICIR未重算或年化；单调性为平台指标，截图未给出完整计算式。末期比值不是可实现的多空收益。</p>
    {fig('01_user_group_annual.png','图1｜5日调仓分组的页面年化收益。由截图统计值重绘，未重建逐日净值；横轴为因子得分从低到高的五层。',78)}
    <h2>改进集中在哪里？</h2><p>页面5日RankIC由0.0368升至0.0503，20日由0.0424升至0.0593。改进版年化分组收益从低到高递增，平台单调性由0.70升至1.00。</p>
    <p>但最高组年化仅从4.79%升至4.92%，增加<b>0.13个百分点</b>；最低组由−4.78%降至−7.33%，下降<b>2.55个百分点</b>。最高减最低组的年化收益率差扩大约2.68个百分点，主要来自低分组更弱；它不是实际多空组合的年化收益。</p>
    <div class="callout">这组结果更支持“高价态切割改善了分层和识别弱股”，尚不足以支持“持有高分组可以获得明显更高的净收益”。中间组也不是全面改善：第二、第三组年化收益低于普通反转。</div>
    <p class="small">A/B的5日平均有效资产分别为2659/2614，覆盖率95%/93%，因此截图比较同时包含信号与样本变化。页面t值未作为显著性依据：未来收益标签重叠且序列相关，不能仅凭页面t值证明稳定增量。</p>'''))

    risk_rows=[]
    for r in groups.itertuples():
        risk_rows.append([r.factor.replace('普通反转','普通').replace('高价态反转','改进'),r.group,f'{r.annual_return_pct:.2f}%',f'{r.annual_volatility_pct:.2f}%',f'{r.sharpe:.3f}',f'{r.max_drawdown_pct:.2f}%',r.displayed_holdings])
    pages.append(section('04','用户分组回测：收益与风险','5日调仓、五层等权。以下为截图页面指标，未独立核验费用、持仓退出及精确年化公式。',f'''
    {table(['因子','组','年化收益','年化波动','Sharpe','最大回撤','页面持仓'],risk_rows,'compact')}
    {fig('02_user_top_risk.png','图2｜最高分组风险收益比较。数据来自截图，柱高为显示指标，不代表预测置信区间。',66)}
    <h2>最高组的风险调整表现略有改善</h2><p>改进版最高组波动率由25.25%降至23.60%，最大回撤由−39.49%收窄至−36.34%，Sharpe由0.130升至0.145。年化收益差很小，风险指标的改善相对更清楚，但仍缺同样本净组合的独立复算。</p>
    <p>最低组最大回撤由−51.08%扩大至−57.17%，说明更好的分层区分度并不意味着所有组合都更安全。若研究目标是多头选股，应优先评价最高组相对市场的净超额收益，而非仅追求高低层差距。</p>
    <div class="callout caution">页面“持仓”列仅按显示值保留，不能擅自解释为全期平均或固定持仓数。截图未提供逐日净值与成交明细，因此报告没有从图片估造净值曲线，也不把页面收益标为已核验扣费净收益。</div>'''))

    annual=read('price_split_annual.csv')
    arows=[]
    for year in (2022,2023,2024,2025):
        part=annual[annual.cohort.eq('strict20')&annual.year.eq(year)].set_index(['horizon','factor'])
        arows.append([year,*[f'{-part.at[(h,f),"rank_ic"]:.4f}' for h,f in ((5,'M20'),(5,'high_mean'),(20,'M20'),(20,'high_mean'))]])
    hist_rows=[]
    for name,label in [('ordinary','A普通反转'),('high_price','B高价态反转'),('residual_R','B对A的残差'),('residual_R_vol','B对A及波动率的残差')]:
        x=hist[hist.factor.eq(name)].set_index(['horizon','metric'])
        hist_rows.append([label,*[f'{x.at[(h,m),"mean"]:.4f}' for h,m in ((5,'ic'),(5,'rank_ic'),(20,'ic'),(20,'rank_ic'))]])
    pages.append(section('05','历史共同样本与增量信息','2022-02-08至2025-12-02，928个共同评价日；本节为脚本结果，与截图口径分别报告。',f'''
    {table(['评分','5日IC','5日RankIC','20日IC','20日RankIC'],hist_rows)}
    <p>同样本中，B−A的5日RankIC增量为0.02089，95%区间[0.00393，0.03838]；20日增量为0.02050，区间[−0.00395，0.04548]。历史5日改善较清楚，但这些年份已经参与探索，不能作为独立确认。</p>
    <h2>因子相关性低于1，仍需证明预测增量</h2><p>949个形成日上，A/B平均Pearson相关为0.5772、Spearman为0.5274，最高10%股票的平均重合比例为43.01%。这证明两种排序有差异，<b>相关性本身不是IC，也不证明新增alpha</b>。</p>
    <p>逐日截面回归B=α+βA+ε后，残差5/20日RankIC为0.0388/0.0471。残差与A线性正交是OLS性质；剩余预测关系才是增量诊断的依据，并且仍依赖所设控制变量。</p>
    <h2>分年表现：不能忽略2025年失败结果</h2>
    {table(['年份','A 5日RankIC','B 5日RankIC','A 20日RankIC','B 20日RankIC'],arows)}
    <div class="callout caution">2025年B在两个期限均弱于A；不同年份最优切割比例也不同。历史均值不能概括为“每年都更好”，更不能据已查看结果重新划出一个所谓未见年份。</div>
    <p class="small">共同样本共有1,653,437条形成观测、1,650,909条两个期限共同有效标签。历史行情含2431只曾进入三指数池的股票，部分历史成分缺行情，不能称为完整无遗漏全A样本。置信区间使用41日循环移动区块bootstrap、1000次、seed=7；未做多重比较校正。首尾年份并非完整年度。</p>'''))

    oos_rows=[]
    for name,label in [('A','A普通反转'),('B25','B高价态反转'),('C_equal','C标准化等权组合')]:
        x=summary[summary.factor.eq(name)].set_index(['horizon','metric'])
        oos_rows.append([label,*[f'{x.at[(h,m),"mean"]:.4f}' for h,m in ((5,'ic'),(5,'rank_ic'),(20,'ic'),(20,'rank_ic'))]])
    paired=[]
    for name,label in [('B25','B − A'),('C_equal','C − A')]:
        for h in (5,20):
            r=contrasts[contrasts.candidate.eq(name)&contrasts.baseline.eq('A')&contrasts.horizon.eq(h)&contrasts.metric.eq('rank_ic')].iloc[0]
            paired.append([label,h,f'{r["mean"]:+.4f}',f'[{r.ci_low:+.4f}, {r.ci_high:+.4f}]','是' if r.ci_low<=0<=r.ci_high else '否'])
    pages.append(section('06','2026年固定定义样本外检验','2026-01-05至09-30，共181个形成日；主期限5日，补充期限20日；保留原25%比例，不搜索组合权重。',f'''
    {table(['方案','5日IC','5日RankIC','20日IC','20日RankIC'],oos_rows)}
    {fig('confirmation_rank_ic.png','图3｜2026固定定义的RankIC。误差线为各方法均值的95%区块bootstrap区间；方法间增量应看下表的配对区间。',83)}
    {table(['配对比较','期限','RankIC增量','95%区间','包含0'],paired,'compact')}
    <p><b>主检验尚未确认稳定改善。</b>B、C均值高于A，但5日增量区间均包含0。C的20日增量区间为正，只能作为补充证据，不能事后改为主指标。181个形成日及重叠标签意味着独立信息有限。</p>
    <p class="small">PIT成分与参考日历仅验收到9月30日，故未扩展至11月底。独立下载1913只形成期并集成分；各日1800只应有成分均无下载代码缺失。最后形成日的5/20日标签到2026-10-15/11-05。该期间已查看，不能再用作P5未见保留期。</p>'''))

    srows=[]
    for f in sorted(sensitivity.fraction.unique()):
        x=sensitivity[sensitivity.fraction.eq(f)].set_index('horizon')
        srows.append([f'{f:.0%}',int(x.iloc[0].selected_days),f'{x.at[5,"rank_ic"]:.4f}',f'{x.at[20,"rank_ic"]:.4f}'])
    pages.append(section('07','分割比例敏感性：宽平台','2022—2025同一928日共同样本；固定反转方向，只改变高价日数量；全部八档比例均记录在搜索日志中。',f'''
    {table(['高价日比例','取样天数','5日RankIC','20日RankIC'],srows,'compact')}
    {fig('fraction_sensitivity.png','图4｜比例敏感性。阴影为各比例均值的95%区间，虚线为普通反转；是否优于25%须看配对差异，而不是判断阴影重叠。',83)}
    <p><b>20%—50%表现接近，25%不是孤立有效点。</b>40%历史均值最高，但相对25%的5日增量仅0.00136，95%区间[−0.00261，0.00530]；20日增量0.00272，区间[−0.00209，0.00782]。50%的对应增量区间也均包含0。</p>
    <p>10%只取2日，估计更依赖少数观察；75%—100%混入更多价格状态，表现逐渐接近普通反转。这与噪声和信息稀释的解释相容，尚不能单独识别机制。</p>
    <p class="small">100%是全20日日收益的负均值，而普通反转是累计收益取负，两者不是完全相同的公式。本轮保留25%主版本；历史最优值不作为新的样本外成绩。</p>'''))

    residual_rows=[]
    for label,data,names in [('历史探索',hist,['high_price','residual_R','residual_R_vol']),('2026检验',summary,['B25','residual_R','residual_R_vol'])]:
        for name,desc in zip(names,['原始B','剔除A','剔除A与波动率']):
            x=data[data.factor.eq(name)&data.metric.eq('rank_ic')].set_index('horizon')
            residual_rows.append([label,desc,f'{x.at[5,"mean"]:.4f}',f'{x.at[20,"mean"]:.4f}'])
    pages.append(section('08','竞争解释：低波动与市场状态','残差化检验剔除所设线性暴露；它既不能证明因果，也不能证明其他因子已“完全解释”高价态反转。',f'''
    {table(['样本','信号','5日RankIC','20日RankIC'],residual_rows,'compact')}
    {fig('03_residual_comparison.png','图5｜控制前后预测关系。历史与2026分别使用各自共同样本，柱高为均值；本图不显示区间，正式区间见保存的CSV。',78)}
    <h2>控制波动率后，独立预测证据明显减弱</h2><p>2026年只控制A时，残差RankIC为0.0401/0.0814；再控制20日收益波动率后，降至−0.0021/0.0085，两个期限区间均包含0。历史数据也有类似衰减，低波动是必须保留的竞争解释。</p>
    <p>回归B的平均评分R²在历史由34.47%升至51.95%，2026由36.43%升至54.58%。它们衡量评分方差的线性解释程度，<b>不是alpha或收益的归因百分比</b>；剩余评分方差也不等于剩余有效信息。</p>
    <h2>表现依赖市场阶段</h2><p>2026年第二季度A/B的5日RankIC约−0.0344/−0.0331，第三季度则升至0.1663/0.1805。总体均值掩盖了阶段差异，不能假定反转关系在所有市场状态相同。</p>
    <div class="callout">下一步的识别重点：在相同样本、调仓与成本下，比较“普通反转＋低波动”等简单竞争组合，并控制近期收益、市值、行业与流动性。先检验更简单的解释，再讨论独立价格路径机制。</div>'''))

    costs=read('user_turnover_cost_estimates.csv')
    costrows=[[f'{r.one_way_fee*10000:.0f}bp',f'{r.ordinary_cost_per_5d_rebalance*10000:.2f}bp',f'{r.improved_cost_per_5d_rebalance*10000:.2f}bp',f'{r.extra_cost_per_5d_rebalance*10000:.2f}bp'] for r in costs.itertuples()]
    pages.append(section('09','换手、成本与可交易性','用户提供：2022—2025、全市场、最高分层组，5日调仓；普通版42.5%，改进版59.7%。',f'''
    <p>改进版单边换手增加17.2个百分点，约比普通版高40.5%。普通版截图还注明：最高层等权单边、含首次建仓，5日共189次。改进版59.7%来自用户前文提供，本轮第一张截图未显示该值。</p>
    <div class="formula">每次调仓费用 ≈ 2 × 单边费率 c × 单边换手率 τ</div>
    <p class="small">条件：换手以账户净资产为分母，买入与卖出规模近似平衡，买卖费率相同。若平台口径不同，应以实际买卖成交额分别计算。首次建仓的买卖不平衡也会使近似产生误差。</p>
    {table(['买/卖各单边费率','普通A费用/次','改进B费用/次','额外费用/次'],costrows)}
    {fig('04_cost_sensitivity.png','图6｜基于用户换手数据的条件费用估算，非实际净收益曲线；未额外计滑点。1bp=0.01%。',66)}
    <p>按买卖各0.15%费用，B每次需额外覆盖5.16bp，按243/5次线性累计约<b>2.51个百分点/年</b>。这不是实测净年化扣减，也不能直接与截图最高组0.13个百分点的年化收益差相减：截图费用口径和逐期实际成交尚未核验。</p>
    <h2>可交易性是组合评价的必要条件</h2><p>需要处理短期/长期停牌、退市清算或核销，并记录不可交易持仓权重、行情停滞天数及资金占用。长期冻结旧持仓可能使账面净值缺乏经济意义，会计校验通过不能替代交易验证。</p>
    <p class="small">截图普通版20日换手81.2%仅作原始记录，不拿来代替5日参数。全市场历史换手不能直接扣到三指数2026的标签收益上生成所谓实测净收益。</p>'''))

    pages.append(section('10','研究结论、局限与复现','保留失败、不显著与竞争解释，使结果能够被复查和继续检验。','''
    <h2>当前可以支持的判断</h2><p>高价态切割改变了经典反转对收益路径的组织方式。用户分组页面和历史共同样本均显示更强的排序区分度；2026固定定义的平均RankIC也高于基准。原25%附近存在宽参数平台，表现并非仅靠某个精细比例。</p>
    <p>但最高组年化收益改善很小，换手更高；2025年落后于普通反转，2026主期限增量区间包含0，控制波动率后残差信号接近0。现有证据不足以确认独立、稳定且扣费后有效的新反转机制。</p>
    <h2>尚需补齐的实证</h2><ol><li>统一全市场或PIT池，固定同一股票、标签、调仓日、权重与费用，完成A/B/C及简单低波动竞争组合的净收益、风险、换手比较。</li><li>补齐停牌和退市退出处理，以真实成交与费用进行基础/压力成本测试；评估最高组净超额收益，而非仅看分层价差。</li><li>市值、行业、流动性及近期收益的竞争控制，以及另设未查看的最终保留期。已查看的2026形成及标签区间不再用于P5未见测试。</li></ol>
    <h2>数据与实现核验</h2><p>历史比例1504条、2026固定比例40条独立标量复算最大误差均为0；正式因子与25%实验结果一致。相关实现测试17项通过。旧数据快照未覆盖，2026采用独立目录，输入、代码及结果哈希随manifest保存。</p>
    <p class="small">截图未附逐日净值和成交明细。本报告保存人工转录CSV，以统计图重绘页面收益与风险，未从图片插值或估造历史净值。A/B截图原始覆盖率不同，不能将页面差值全部解释为信号改善。</p>
    <h2>主要复现入口与附件</h2><p class="ref">PDF生成：<code>scripts/build_project3_pdf.py</code><br>材料核验：<code>scripts/build_project3_high_price_materials.py --check</code><br>实验执行：<code>scripts/research_project3_validation.py --mode historical|oos --output 空目录</code><br>冻结定义：<code>projects/project3_high_price_reversal/confirmation_2026_freeze.yaml</code><br>本报告附件：<code>reports/project3_high_price_reversal_pdf/</code>，含HTML、图表、截图转录CSV及PDF构建manifest。市场快照需与原运行manifest核对后使用。</p>
    <h2>参考与研究纪律</h2><p class="ref">[1] 开源证券，2020-05-16，《市场微观结构研究系列（7）：振幅因子的隐藏结构》；借鉴价格位置切割思想，本文将被切割对象改为日收益，不声称复现该报告的全部策略。<br>[2] CF2026 Project 3课程说明；重点检验相对经典基准的增量信息。<br>[3] QuantLab本地研究运行与用户本轮页面截图；数据来源与口径在各节分别注明。</p>
    <p class="small">AI参与公式讨论、编程、执行核验和报告整理；数值信号由确定性公式计算，机制解释属于待检验假说。历史假设卡形成晚于探索，未冒充事前预注册；本报告不是已补齐所有净组合要求的最终课程提交。</p>'''))
    return '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>价格位置能否改善20日反转？</title><style>' + CSS + '</style></head><body>' + ''.join(pages) + '</body></html>'


def main():
    from weasyprint import HTML
    OUT.mkdir(parents=True,exist_ok=True)
    previous = json.loads((PROJECT/'build_manifest.json').read_text())
    for name, digest in previous['files'].items():
        if sha(PROJECT/name) != digest:
            raise ValueError(f'项目来源文件已变化：{name}')
    groups,diagnostics=source_tables()
    charts(groups)
    for name in ('confirmation_rank_ic.png','fraction_sensitivity.png'):
        shutil.copy2(EVIDENCE/name,OUT/name)
    html_path=OUT/'high_price_reversal_report.html'
    html_path.write_text(build_html(groups,diagnostics),encoding='utf-8')
    document=HTML(filename=str(html_path)).render()
    if len(document.pages)!=10:
        raise ValueError(f'报告应为10页，实际{len(document.pages)}页；需检查分页溢出')
    pdf=OUT/'high_price_reversal_report.pdf'
    document.write_pdf(pdf)
    # 逐页文本和PDF基本结构验证，防止只生成可打开的空白页。
    from pypdf import PdfReader
    reader=PdfReader(pdf)
    expected=['价格位置能否改善','研究假设与因子定义','用户分组回测：排序区分度','用户分组回测：收益与风险','历史共同样本与增量信息','2026年固定定义样本外检验','分割比例敏感性：宽平台','竞争解释：低波动与市场状态','换手、成本与可交易性','研究结论、局限与复现']
    for page,title in zip(reader.pages,expected):
        text=page.extract_text()
        if title.replace(' ','') not in text.replace(' ','').replace('\n',''):
            raise ValueError(f'PDF分页标题不匹配：{title}')
        if len(text)<250:
            raise ValueError('PDF存在疑似空白页')
    manifest={'date':'2026-11-28','pages':len(reader.pages),'type':'research_pdf_not_verified_net_portfolio',
              'script_sha256':sha(Path(__file__)), 'upstream_project_manifest_sha256':sha(PROJECT/'build_manifest.json'),
              'user_screenshot_provenance':'用户本轮聊天第一张B、第二张A；人工读取表格，没有原始NAV或成交明细',
              'upstream_inputs':{name:sha(EVIDENCE/name) for name in ('confirmation_summary.csv','confirmation_contrasts.csv','price_split_annual.csv','residual_summary.csv','fraction_sensitivity.csv','user_turnover_cost_estimates.csv')},
              'outputs':{p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name!='pdf_manifest.json'}}
    (OUT/'pdf_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'pdf':str(pdf),'pages':len(reader.pages),'bytes':pdf.stat().st_size},ensure_ascii=False))


if __name__=='__main__':
    main()
