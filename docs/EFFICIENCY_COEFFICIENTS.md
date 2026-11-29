# (-a+bE)M的系数研究

在反转底座a>0的约定下，IC对共同正倍数不敏感：固定a=1，只识别k=b/a，评分为(-1+kE)M。
本实验以平均有符号RankIC为选参目标，不能从IC估计绝对预测收益系数。

```bash
cd /workspace/quantlab
OPENBLAS_NUM_THREADS=2 /workspace/.venvs/quantlab/bin/python \
  scripts/research_efficiency_coefficients.py \
  --source-run reports/runs/return_states_tushare_2022_2025 \
  --output reports/runs/efficiency_coefficients_2022_2025
```

使用已有路径实验的输入校验值、PIT股票池、20日回看、5日开盘标签及共同样本。输出目录须为空。
未改变已有因子库、信号或回测记录；不调用任何外部数据接口。

## 预设搜索与时间隔离

- 网格固定为[-2,-1,-0.5,0,0.25,0.5,0.75,1,1.5,2,3,4,6,8]，包含基线和少量负k方向对照。
- 全历史网格曲线仅供描述，不能用事后最高点宣称策略有效。
- 每月首个可用形成日，用之前252个完整有效形成日选择平均训练RankIC最高的k；同分优先|k|小者。
- 在形成日i，训练形成日j必须满足j+h+1<i；最后一个训练标签结束于形成日前一交易日。
- 缺数据不回填未来。入场与出场标签来自未来，只用于已成熟训练标签或后续评价。
- 首个训练窗口选择的k另作固定系数对照，与滚动选参、k=0、k=1使用相同后续日期。
- k>0时仅E>1/k才切换动量；0<=k<=1始终维持反转或零评分，k<0加强高E反转权重。

## 输出

`grid_daily.csv`和`grid_summary.csv`记录全部候选的逐日与全历史IC；`choices.csv`记录每次选参的
训练起止、最后标签日期、系数和边界状态。`daily.csv`、`summary.csv`、`contrasts.csv`为相同后续区间
的实际系数路径、均值与配对区间。`coefficient_frequency.csv`显示系数稳定性；`annual.csv`显示年度变化。
`report.md`、PNG/SVG和`manifest.json`保留解释、图表及来源/代码/输出校验值。

区块bootstrap沿用26日、1000次、seed=7。网格区间是点态区间，未作参数搜索校正；
后续路径区间未在每次重采样中重新训练系数。历史样本已看过，因此这是时间顺序回放，
不等于最终全新样本验证。所有IC均未涉及费用或完整交易约束。

## 验证

```bash
/workspace/.venvs/quantlab/bin/python -m pytest tests/test_coefficient_search.py -q
```

测试覆盖标签成熟时间、未来数据改变不能改写过去选参、月内系数稳定、同分回到基线、
缺失训练样本不填补及参数网格的已知IC方向与正尺度不变性。
