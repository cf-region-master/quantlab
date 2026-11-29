# Project 3：价格位置能否为短期反转提供增量信息？

以“20日高价态反转因子”为主要研究对象，经典20日反转为基准。相对价格位置的切割方法借鉴《振幅因子的隐藏结构》，并将被切割的对象改为日收益。
本项目研究的是相对经典基准的结构扩展，不声称首次发现学术界未知异常。

**当前状态：选题、因子实现、历史比例敏感性及2026年1—9月固定定义预测评价已完成；A/B/C净组合比较仍缺。主期限增量区间包含0，不能宣称已确认稳定优势。**

## 阅读顺序

1. [假设卡](hypothesis_card.md)：研究问题、机制假说、可否定条件和竞争解释。
2. [因子卡](factor_card.md)：普通反转、高价态反转和预定合成的完整定义。
3. [研究报告草稿](report_draft.md)：已有结果、失败证据与当前结论。
4. [后续验证协议](protocol.yaml)：基于已观察结果拟定的冻结候选协议，不是历史实验前的预注册。
5. [候选清单](candidate_log.csv)：已尝试、仅实现及尚未运行分开记录；不能隐去低价态、差值等失败尝试。
6. [含经济机制追加实验的最新研报](../../reports/high_price_mechanism_experiments/high_price_reversal_research_updated.pdf)：新增近期收益控制、价格×时间对照、低波动竞争组合和最高组收益复核；仍未完成实际净组合比较。
7. [经济机制实验说明](mechanism_experiments.md)及[独立PDF](../../reports/high_price_mechanism_experiments/mechanism_experiments.pdf)：2026已经查看，本轮追加复查不作为新的未见确认。
8. [原11页研报](../../reports/project3_high_price_reversal_research/high_price_reversal_research_report.pdf)及[早期统计汇总版](../../reports/project3_high_price_reversal_pdf/high_price_reversal_report.pdf)保留供追溯。

`evidence/`保存经哈希核对的结果摘录、图表、原运行manifest、真实行情/因子核验小样本和测试输出。
完整探索运行仍在`reports/runs/`；原始行情在`data/clean/`，输入指纹随证据保存。
2026新行情与清洗快照独立保存在`data/research_2026/`，未覆盖旧快照。

## 与课程要求的对应

| P3要求 | 当前证据与缺口 |
|---|---|
| 假设卡、因子卡、相对基准的新增贡献 | 已整理；明确研究相对价格位置，不是名义股价 |
| 接入P1、参数/数据/实现核验 | 已接入QuantLab，因子ID 2；代码、小样本和测试可复查 |
| A基准、B新因子、C组合公平比较 | 2026年A/B/C共同样本预测诊断已完成；三者净组合结果尚缺 |
| 因子相关性＋至少一种增量诊断 | 已有逐日相关性、对普通反转残差、进一步控制波动率 |
| 未参与筛选区间的评价 | 固定原25%定义，在2026-01-05至9月30日完成181日评价；不据结果改参，主期限增量区间仍包含0 |
| 至少两个稳健性维度 | 已有分年、有效日定义及8档切割比例；用户历史换手数据已记录，成本仅条件估算，正式净组合压力测试仍待执行 |
| 记录搜索、失败、不显著结果 | 已列主题候选；上游E等探索在证据目录另列，非穷尽人工历史审计 |
| 自主扩展 | 波动率竞争解释及控制前后对照；不将控制后的弱信号写成机制确证 |

课程第5页还要求净收益、风险、换手和成本；现有IC、分组标签收益不能替代这些结果。
已有停牌/退市与冻结持仓局限必须在组合层先处理或明确验证边界，不能仅凭会计恒等式通过就宣称经济有效。

## 重建材料

```bash
cd /workspace/quantlab
OPENBLAS_NUM_THREADS=2 /workspace/.venvs/quantlab/bin/python \
  scripts/build_project3_high_price_materials.py --check
```

该入口核对已有研究结果和输入快照，汇总证据并运行相关实现测试，不拉取新数据、不调参、不发布、不自动创建策略。
2026新结果见[本轮验证补充报告](validation_2026_and_fraction.md)。P5保留区间仍未分配，净回测结果不会被虚构。

PDF入口为`scripts/build_project3_pdf.py`，使用可选排版依赖`weasyprint==70.0`和`pypdf==7.2.0`以及Noto CJK字体；本环境已安装。先核对项目材料，再执行该入口。编辑源HTML、截图转录CSV、插图和PDF构建manifest均保存在上述PDF目录。

研报版入口为`scripts/build_project3_research_report.py`，使用XeLaTeX、AMS数学环境、Noto CJK字体和pypdf；本环境已具备。源TeX、重绘图片、转录表和新增高低价格配对比较保存在`reports/project3_high_price_reversal_research/`，原实验快照不变。

机制实验入口为`scripts/research_high_price_mechanisms.py --mode historical|2026 --output 空目录`，先核对`mechanism_protocol_2026_11_28.yaml`。汇总图、说明、追加实验PDF及更新研报由`scripts/summarize_high_price_mechanisms.py`生成，结果位于`reports/high_price_mechanism_experiments/`。
