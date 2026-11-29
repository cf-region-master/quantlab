# 20日收益 × 趋势效率、收益集中度

先比较两个只需要日线的状态变量，不预先规定它们对应动量还是反转，不修改因子库或回测记录。

令 `l(t)=log(C(t)/C(t-1))`，使用最近20个日收益：

- 过去收益 `M=C(t)/C(t-20)-1`，保持原始符号；过去涨得多，M更大。
- 趋势效率 `E=abs(sum(l))/sum(abs(l))`，越大路径越一致。
- 收益集中度 `H=sum(l²)/sum(abs(l))²`，越大收益越集中在少数几天；固定20日窗口下范围为1/20到1。

全部为零的路径不定义E/H。任意历史窗口内停牌、缺价或缺成交量会令该日特征失效，不填补价格。

每天在基础股票池的共同有效样本中，分别按E、H升序分成低/中/高三组；每个状态组内再按M升序分5组。
同值以股票代码排序；状态不同值少于3个、M不同值少于5个时不强行分组。组归属不参考未来收益。

主标签为 `Open(t+6)/Open(t+1)-1`（未来5个交易日），对应次日开盘进入。入口/出口无法交易或缺价时标签为空。
这会产生标签缺失选择风险，脚本输出形成样本数与标签覆盖率，并不将剩余样本宣称为无偏的可执行组合。

## 运行

使用现有QuantLab清洗数据目录（含原始OHLC、复权因子、量额、停牌面板、基准与质量报告）。
不需要历史市值或PE，也不需要新凭证。默认股票池为三指数PIT成分并集，只用本地覆盖到的股票。

```bash
cd /workspace/quantlab
/workspace/.venvs/quantlab/bin/python scripts/research_return_states.py \
  --clean-dir /workspace/quantlab/data/clean \
  --start 2022-07-01 --end 2025-12-31 \
  --output reports/runs/return_states_v1
```

替换为真实的行情目录与日期。若在自己的机器运行，使用安装过requirements.txt的Python替换上面的解释器路径。
`--start/--end`限定形成日，历史预热和标签可使用区间之外的输入行情；输入最后6个交易日不作为成熟样本。
只研究本地全部资产可用`--pool all`，这与PIT指数池是不同研究范围；不要将幸存股票样本概括为整个A股。

默认每个状态组至少25只（每个收益层通常5只以上），每层至少3个有效标签且覆盖率至少80%。
样本过小应增加股票覆盖、延长区间，不要只为得到结果不断降低门槛。缺少数据会非零退出，不生成虚假结果。
输出目录非空时拒绝覆盖，请使用新的运行目录。

## 输出与解读

- `report.md`：两项实验、全样本基线和高状态减低状态的配对比较。
- `summary.csv`：状态组平均RankIC、带截距回归斜率β、动量/反转收益差及区块bootstrap区间。
- `daily.csv`：逐日状态组指标和标签覆盖率。
- `legs.csv`：状态组内5层的形成数、有效标签数和平均未来收益。
- `coverage.csv`：股票池、历史窗口筛选及标签缺失情况（包括预热不足日期）。
- `contrasts.csv`：同一天高状态减低状态的差异及区间，避免比较不同日期样本。
- `manifest.json`：参数、输入文件和代码SHA256及输出校验值。

正RankIC、正β或正“赢家减输家”表示动量，负值表示反转；反转收益差为输家减赢家。
关注三个状态是否方向不同，还是仅力度不同。报告平均h日收益，不将重叠标签连乘或年化。

循环移动区块bootstrap默认区块26日、重采样1000次、固定seed=7；区块长度至少为horizon+1，
可用`--block-days`检查敏感性。有效天数不足两倍区块长度或10天时，不报告置信区间。
这些是探索性比较，尚未控制行业/市值、未扣费、未处理融券与完整退市退出，也未验证独立留出期。
不能把报告当成已验证的状态切换交易策略，亦不能将β差异直接解释为因果关系。

## 验证

```bash
/workspace/.venvs/quantlab/bin/python -m pytest tests/test_return_states.py -q
```

测试用可控合成数据验证公式、未来时点、缺失值、因子方向和命令行端到端产物；合成验证不提供市场结论。

## 补充图表

```bash
/workspace/.venvs/quantlab/bin/python scripts/plot_return_states.py \
  --run-dir reports/runs/return_states_v1
```

在运行目录的`analysis/`中输出PNG/SVG状态对比、收益分层热力图、年度价差和120日滚动RankIC图，
以及年度统计和配对β差异区间。输出目录非空时拒绝覆盖，可用`--output`指定新目录。
加`--feature-audit`可读取原始行情，补充各状态组过去收益的离散程度及赢家/输家过去收益差，
用于判断RankIC或组合价差的变化是否可能来自不同的M分布；会先核对原实验输入校验值。

## M×E与衰减反转的IC

```bash
/workspace/.venvs/quantlab/bin/python scripts/research_me_ic.py \
  --source-run reports/runs/return_states_tushare_2022_2025 \
  --experiment attenuation \
  --output reports/runs/attenuation_ic_2022_2025
```

`--experiment attenuation`固定测试`-M(1-E)=-M+ME`，并与`-M`、`-ME`作同样本比较。
默认`--experiment me`测试原始`ME`及符号对照。输出逐日、年度IC、配对差异区间与PNG/SVG图；
保持原股票池和标签，不搜索权重或自动选择符号。输出目录须为空。
