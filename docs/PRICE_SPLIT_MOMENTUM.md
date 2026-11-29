# 按20日内价格高低切割动量

这是理想振幅/换手率框架的新实验，不是原研报已经验证过的动量结论。
不搜索比例、符号或权重，固定窗口20日、两端各25%，股票池沿用三指数逐日PIT成分并集。

## 信号定义

- M20=C(t)/C(t−20)−1，普通20日累计收益基线。
- r(t)=C(t)/C(t−1)−1，使用同口径复权收盘价。
- 高价日均收益：窗口内按收盘价排序，取最高25%日的r平均值。
- 低价日均收益：同窗口取最低25%日的r平均值。
- 高价减低价D：两个均值相减。不是根据r大小排序，也不是看未来的价格位置。
- 全窗口均收益和中价日均收益用于解释定义：主样本有mean(r)=0.25×高价均值+0.5×中价均值+0.25×低价均值。
- D控制M后的残差：在形成日池内成员上做截面D~1+M20，取残差；不使用未来标签。
  这是简单线性控制，不等于控制收益排名、波动率、规模或行业，不作因果解释。

高低价各段的均值可视为对应日收益的平均贡献，不是可执行的“只在高价日持有”策略收益。
普通M20是累乘，切割项是日收益平均；另列全窗口日收益均值，避免把累乘/平均差异误判为切割改善。

## 同样本协议

主样本strict20要求20个有效收益日，因此固定高5日、低5日、中间10日；还需要前一天有效价格用于首个日收益。
补充paper10要求至少10个有效日，各端人数floor(n×25%)。有效日数不同会影响切割天数。
有效日要求：当前和上一日收盘正价正量、无停牌；当前high>low且close在[low,high]内。
所有一字价格日均保守剔除。股票池只限制当日成员，入池前真实行情仍用于预热。

未来收益是次日开盘进入、第h+1日开盘退出，h=5或20。先固定形成日因子，再用两期限共同有效标签评价。
两个期限及全部候选共用同一股票/日期，截面至少200只、共同标签覆盖率至少80%。不根据未来缺价重新分组或计算残差。
各cohort独立固定其共同样本，两个cohort之间样本不同，不能直接将均值差归因于有效日门槛。

所有表格和主图保留原始方向：正IC对应正向关系、负IC对应反转关系。
contrasts.csv同时列出原始方向和固定反转方向的配对增量；没有用全样本选择方向。
历史已经用于此前研究，因此不是新的独立样本外检验。置信区间未做多重比较校正。

## 运行

```bash
cd /workspace/quantlab
OPENBLAS_NUM_THREADS=2 /workspace/.venvs/quantlab/bin/python \
  scripts/research_price_split_momentum.py \
  --source-run reports/runs/return_states_tushare_2022_2025 \
  --output reports/runs/price_split_momentum_2022_2025
```

脚本核对冻结输入SHA256，输出目录必须为空。使用41日循环移动区块bootstrap、1000次、seed=7，保留交易日历缺口。
输出包括逐日IC及RankIC、年度表、配对增量、因子间相关性、样本覆盖率、独立标量审计、两张PNG/SVG图、report.md和manifest.json。
审计不调用矢量化切割函数，直接从原行情逐股票计算同一天所选价格日和日收益，核对六个原始评分。

形成日波动率暴露检查和主产物哈希校验可单独复现，保持主实验输出不变：

```bash
OPENBLAS_NUM_THREADS=2 /workspace/.venvs/quantlab/bin/python \
  scripts/analyze_price_split_momentum.py --run reports/runs/price_split_momentum_2022_2025
```

结果为volatility_exposure.csv及followup_manifest.json；报告中的收益方向和IC不因暴露检查重新选择。

```bash
OPENBLAS_NUM_THREADS=2 /workspace/.venvs/quantlab/bin/python -m pytest tests/test_price_split_momentum.py -q
```

合成测试覆盖标量排序与累计收益、各段重构、有效日门槛、历史缺价、列顺序、无未来依赖，以及截面残差。
IC不是策略收益证据。本实验没有补齐ST/上市年限筛选、交易费率、完整退市退出或不可交易持仓约束。
