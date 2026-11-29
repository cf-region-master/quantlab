# 理想换手率：按价格状态切割20日换手率

依据《市场微观结构研究系列（7）：振幅因子的隐藏结构》第9页4.4节，沿用理想振幅框架，将日振幅换为日换手率。
在每只股票自己的20交易日窗口内按复权收盘价排序，各取价格最高/最低的25%有效日。
原始因子T=高价态平均换手率−低价态平均换手率，文献为负向选股；示例返回−T，保持QuantLab分高更优约定。
没有额外对两组分别做截面zscore，也不是先按换手率排序。

将`examples/factors/ideal_turnover.py`粘贴到因子库“新建因子”即可。当前仅提供代码及字段接线，不会在无真实换手率时生成因子值。

## 数据

当前服务层在注册和重算手写因子时，从本地`data/raw/daily_basic.parquet`注入：

- `fields["turnover_rate"]`：常规流通股口径换手率。
- `fields["turnover"]`：上述字段的别名。
- `fields["turnover_rate_f"]`：若源表具备此列，提供自由流通股口径；不作为常规口径的缺失替代。

源表Tushare字段为百分数，数据层统一除100后提供比例，0.03表示3%。因子代码无需再除100。
成交量本身不是换手率，代码不会用volume替代，也不会用当天流通股本回填所有历史。
没有daily_basic文件时可用现有抓取脚本准备：

```bash
cd /workspace/quantlab
/workspace/.venvs/quantlab/bin/python scripts/fetch_daily_basic.py --start 20220101 --end 20251231
```

该脚本需要有效Tushare Token及接口权限。它只用于准备实际数据，本文并未声称已完成下载或IC测试。
若服务已加载过旧daily_basic文件，更新文件后需清理`fundamentals.clear_cache()`或重启应用。

## 计算规则

使用正价格、正成交量、正且有限的换手率；排除缺价、停牌、high==low的全部一字价格日。
这延续理想振幅示例的保守过滤，不能声称只精准剔除了触及涨跌停价的一字板。
窗口内少于10个有效日记NaN；每端人数floor(有效日数×25%)，同价按日期稳定排序。
换手率缺失会影响有效日数，先确定当时可知的有效集合，再排序分组，不填零或使用未来值。
小于完整20行窗口不输出；股票池、ST及上市年限等外部规则仍在池层处理。

价格高点附近换手率若比低点更高，原始T偏正，正向评分−T偏低。
研报结果不保证当前样本有效；正负号是文献方向编码，尚需当前样本外IC和交易检验。

```bash
OPENBLAS_NUM_THREADS=2 /workspace/.venvs/quantlab/bin/python -m pytest tests/test_ideal_turnover.py -q
```

合成数据验证时间内价格排序、与独立标量公式一致、符号、缺失和有效日门槛、无未来依赖，
以及daily_basic百分数到比例的接线、缺普通换手率时不误用自由流通口径。
