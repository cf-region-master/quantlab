# 高价态反转对普通反转回归的残差

主回归每天在同一形成股票池做截面等权OLS，含截距：

`A(i,t) = alpha(t) + beta(t) R(i,t) + epsilon(i,t)`

- A为此前正式因子的高价态反转−H：过去20日内收盘价最高5日的日收益取负均值。
- R为普通20日反转−(C(t)/C(t−20)−1)。
- epsilon为主分析残差，不取绝对值、不根据后续表现翻转方向。
- 当天只使用当时已知因子值，既不使用未来收益拟合，也不把所有历史日期混在一起回归。

截面OLS残差均值为0、与R的Pearson近0是机械性质；Spearman和非线性依赖不保证消失。
R²是高价态反转评分方差被R线性解释的比例，不是未来收益的解释比例。残差方差占比为1−R²。
原始R是20日累计收益、A是5个日收益的平均值，两者量纲虽均为收益比例，尺度不同，不能要求回归系数为1。

## 样本与附加诊断

三指数逐日PIT并集，完整20个有效收益日，至少200只形成股票；股票池只限制当日成员，不抹去入池前历史。
回归在所有可计算形成日完成，包括末端没有未来标签的日期。
补充回归固定加入20日日收益波动率（simple return标准差、ddof=1），检查残差是否包含波动率信息，不搜索参数或替代主回归。
不做行业、市值和流动性中性化。

未来5/20日收益从次日开盘进入，两个期限、四个评分共用同一评价股票及日期，标签覆盖率至少80%。
拟合先于标签可用性筛选；形成样本正交性不保证在少量未来缺价剔除后的评价子样本上仍精确成立。
原普通反转和高价态反转逐日预测指标及形成/标签样本数量，必须与上一轮价格切割动量研究一致。

残差分析分别报告：

1. 回归系数、截距、R²、残差标准差保留比例、正交性及独立lstsq复核。
2. 与原始评分、普通反转及波动率之间的Pearson和Spearman（这些是因子之间的相关性）。
3. 残差作为预测评分与未来收益之间的IC/RankIC；与前一项含义不同。
4. 同样本年度表现、五分组收益相对当日共同股票等权均值、高减低组价差。

分组按形成分数固定，不因未来缺失重新分组；每组标签覆盖率不足80%时收益记NaN。
标签存在重叠，组间价差未扣费，不等于可执行组合收益或年化结果。

## 复现

```bash
cd /workspace/quantlab
OPENBLAS_NUM_THREADS=2 /workspace/.venvs/quantlab/bin/python \
  scripts/research_high_price_residual.py \
  --source-run reports/runs/return_states_tushare_2022_2025 \
  --reference-run reports/runs/price_split_momentum_2022_2025 \
  --output reports/runs/high_price_reversal_residual_2022_2025
```

核对冻结输入和前一轮研究输出哈希，输出目录必须为空。41日循环移动区块bootstrap、1000次、seed=7，保留日历缺口。
区间未做多重比较校正；历史已用于此前研究，不称为未见样本外验证。
输出包括fits、形成相关性、预测指标、分组及年度CSV、主残差/波动控制残差Parquet、图表、report.md和manifest.json。
不自动创建残差因子库记录或策略。

```bash
OPENBLAS_NUM_THREADS=2 /workspace/.venvs/quantlab/bin/python -m pytest tests/test_cross_section_residual.py -q
```

测试用独立含截距设计矩阵lstsq核对残差和系数，检查残差正交、方差恒等式、未来不改过去、缺失和不足样本。
