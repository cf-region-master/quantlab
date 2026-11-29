# 20日箱内相对趋势效率E：导入因子库

正式因子算子为`relative_efficiency`，源代码位于`quantlab/factors/relative_efficiency.py`。
方向为分数越高、预期收益越高，不乘过去收益M，也不翻转符号。

每天计算M=C/C.shift(20)−1及E=|Σ20 log(C/C.shift(1))|/Σ20|log(C/C.shift(1))|。
先选当日PIT股票池内、完整21日有效价格和正成交量且没有停牌的股票，再按|M|稳定等人数分10箱。
每箱区分过去上涨和下跌，两方向各至少30只且E各至少3个不同值；至少5个幅度箱有共同支持，否则整日NaN。
合格方向×幅度箱中，F=(E的平均秩−0.5)/箱内人数−0.5。M=0、零路径、池外及不合格箱记NaN。

入池之前的真实行情仍用于预热；形成日成员只由当日池决定。未来标签不参与分箱、排名或缺失过滤。

```bash
cd /workspace/quantlab
OPENBLAS_NUM_THREADS=2 /workspace/.venvs/quantlab/bin/python \
  scripts/import_relative_efficiency_factor.py \
  --verify-run reports/runs/relative_efficiency_increment_2022_2025
```

默认按定义寻找沪深300+中证500+中证1000的动态并集。`--pool-id ID`可选其他现有池，`--pool-id 0`为全部本地资产。
小池可能全无有效值；脚本会报错，不会自动降低门槛。换池后通常不再与原实验一致，此时不要使用原实验的`--verify-run`。

脚本在现有因子库中登记元数据、原始值、IC及分层诊断，按定义和取值哈希去重；相同输入重复运行不会创建新因子。
源码同时保存在因子记录的code字段。脚本输出因子ID及`/factors/{id}`页面路径，可在因子库查看或选入策略。
重算通过相同算子执行，并在分箱之前读取该因子的股票池；已确认的换池也在重新求值之前生效。

导入时不填补、不去极值、不标准化、不做中性化，保留研究中的原始q分数，复权hfq、诊断持有期5/20日、五层分组、最低截面200只。
页面随后修改预处理或股票池会改变研究口径。

平台现有诊断标签为C(t+h)/C(t)−1；原研究为O(t+h+1)/O(t+1)−1，且只比较535个共同评价日。
导入值包含所有本地行情日上可计算的评分，包括尚无未来标签的末端日期。因此平台诊断不应直接与历史RankIC=0.06135混比。
分层净值仍沿用平台既有统计口径，不替代完整可交易性检验。

```bash
OPENBLAS_NUM_THREADS=2 /workspace/.venvs/quantlab/bin/python -m pytest \
  tests/test_relative_efficiency_factor.py tests/test_relative_efficiency.py tests/test_factors.py -q
```

验证涵盖研究公式逐日一致性、入池前预热、缺失/停牌/零路径拒绝、列顺序稳定、无未来依赖、
手写因子沙箱兼容、重算股票池上下文及换池前后顺序；实际导入另逐股核对原实验的535日833,221条形成评分。
