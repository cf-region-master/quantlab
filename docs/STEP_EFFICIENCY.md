# 相对E的分段门控和分段加分

复用上一轮条件实验的股票、方向×收益幅度分箱、成熟标签和535个共同评价日。
以有限的双向网格比较两种用法，不限制高E组更好、低E组更好或必须反转。

```bash
cd /workspace/quantlab
OPENBLAS_NUM_THREADS=2 /workspace/.venvs/quantlab/bin/python \
  scripts/research_step_efficiency.py \
  --controlled-run reports/runs/controlled_efficiency_2022_2025 \
  --reference-run reports/runs/relative_efficiency_increment_2022_2025 \
  --output reports/runs/step_efficiency_search_2022_2025
```

输出目录须为空。脚本核对原始输入及来源输出的SHA256，再逐日复现上一轮形成样本、普通反转和连续相对E的整体IC。日期或样本不一致时停止。

## 公式与参数网格

- M为过去20日收益；E为20日趋势效率。
- p=(箱内E平均秩−0.5)/n，每天在相同收益方向×相近绝对收益幅度箱内计算。使用形成日全部成员，不使用未来标签。
- 门控：S=−M[w低+(w高−w低)I(p>τ)]。权重为正表示反转、负表示动量、零表示该状态下不使用M。
- 加分：S=c(−M/0.1)+d g，g=I(p>τ)−箱内均值I(p>τ)。这是相对E的额外评分，不是反转强度的乘数。正d偏好箱内高E，无论过去上涨还是下跌。
- τ取0.2、0.35、0.5、0.65、0.8。原始权重对均从−2、−1、−0.5、0、0.5、1、2中取值；排除全零，除以最大绝对值，去除共同正比例重复。
- 每个家族包含112个候选，两个无E方向（普通反转/普通动量）共享，共222个候选。未做网格以外的连续优化。
- 加分中的M按10个百分点缩放，固定相对尺度；不可将c直接视为未经缩放M的系数。

## 时间顺序选择

使用过去252个交易形成日、至少180个所有候选均有效的训练日，按月选择平均有符号RankIC最高者。
5日收益标签从次日开盘到第6日开盘，因此最后训练标签必须在当前形成日前一天成熟。
日历保留不合格日期的间隔，不把742个合格日期压缩为交易日。新月训练不足时保留旧参数并记录carry。
三条选择路径分别在门控、加分和两个家族联合候选中选参；并列优先普通反转，再按复杂度和候选名称确定。

## 共同评价与输出

- 所有方法共用股票、未来标签掩码和评价日期。普通反转−M、连续相对E q=p−0.5作为固定基线。
- 整体IC与RankIC衡量共同股票池排序；箱内IC与RankIC先在所有方法共同有变动的箱内计算，再等权平均。
- 分段中出现零权重时可能有箱内常数分数，此类箱对全部方法共同剔除，n_common_cells记录实际数量。
- candidates.csv和grid_daily.parquet保存网格及逐日IC；full_scan.csv为全部742个合格历史日的描述性扫描，不能视为验证结果。
- choices.csv保存每次拟合/延用、训练边界、训练目标和参数；selected.csv保存评价日实际使用的候选。
- daily.csv、conditional_daily.csv、summary.csv、contrasts.csv、annual.csv记录共同样本表现、配对增量和分年结果。
- report.md、两张PNG/SVG图和manifest.json用于审阅与复现。

26日循环移动区块、1000次bootstrap、固定seed=7，保留日历缺口。区间对已实现的选参路径作条件推断，没有重采样重训或多重比较校正。
历史已用于此前研究，因此属于时间顺序回放；还需要未见新数据检验。IC实验不包含费用及完整交易可行性验证。

```bash
OPENBLAS_NUM_THREADS=2 /workspace/.venvs/quantlab/bin/python -m pytest tests/test_step_efficiency.py -q
```

测试覆盖正负及零权重、形成日中心化、并列分数的批量IC与标量IC一致性，以及未来数据不能改变过去选择。
