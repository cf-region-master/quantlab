# 20日高价态反转：正式因子与导入

对应价格切割动量研究的strict20评分−H，不做高低价段差分。
每个形成日，按同一股票过去20个交易日的复权收盘价排序，取最高5个收盘价日的单日收益r=C/C.shift(1)−1，返回负均值。
价格并列按日期稳定排序；高价指自身时间窗口内的价格状态，不是跨股票选高股价。

## 代码与注册

- 正式算子：`high_price_reversal`，代码`quantlab/factors/high_price_reversal.py`。
- 参数：window=20、fraction=0.25、min_valid=20；股票池在计算后过滤，不抹去入池前历史。
- 函数`factor(fields, ...)`只依赖numpy/pandas，完整函数也可粘贴到手写因子编辑器运行。
- 注册与重算读取同口径价格及停牌标记；重算沿用当前因子股票池，池外原始值保持NaN。

```bash
cd /workspace/quantlab
OPENBLAS_NUM_THREADS=2 /workspace/.venvs/quantlab/bin/python \
  scripts/import_high_price_reversal_factor.py \
  --verify-run reports/runs/price_split_momentum_2022_2025
```

默认在三指数逐日PIT并集登记“20日高价态反转”。可用`--pool-id ID`选择其他已有池、0表示全部资产；
换池后不应再与原三指数研究的IC强行比较。
相同定义、参数和取值按哈希去重，不会因重复运行新增同一个因子。
导入日志和核验摘要保存在`data/store/factor_imports/high_price_reversal.json`。

## 缺失及计算口径

需要完整20个有效收益日，因首日收益使用前收盘，实际需21个交易日的收盘历史。
当前及上一日须正价、正成交量且无停牌；当前high、low须有限、low>0、high>low，且close落在价格区间内。
保守剔除全部一字价格日，而非声称精准识别一字涨跌停。任一收益日无效，默认整个窗口记NaN，不填零、不补齐。
若调整min_valid或fraction，因子定义会发生变化；本次导入固定使用主实验参数。

原始评分不去极值、不标准化、不做行业或市值中性化；hfq复权，5/20日原生诊断、五层分组、截面最低200只。
平台原生诊断使用收盘到收盘收益；研究使用次日开盘起收益，两者数值不应直接混比。
研究同样本中−H的5/20日RankIC约0.05645/0.07111，不代表平台页面必定显示这两个数值。

## 导入前核验

`--verify-run`核对原行情SHA256、主研究产物哈希，逐股比较正式评分和研究−H。
随后重算共同5/20日开盘收益标签，逐日核对IC/RankIC符号翻转及形成/有效样本数量。
真实评分覆盖行情中所有可计算日期，包含末端尚无成熟未来标签的日期；评分本身不依赖未来行情。

```bash
OPENBLAS_NUM_THREADS=2 /workspace/.venvs/quantlab/bin/python -m pytest \
  tests/test_high_price_reversal.py tests/test_price_split_momentum.py tests/test_factors.py -q
```

测试涵盖研究等价、手写沙箱、无未来依赖、缺价/停牌/一字价格窗口失效及恢复、股票池在历史预热后过滤。
仍需未见数据验证及费用/退市退出等完整交易检查。历史2025年中该因子弱于普通反转，并具有波动率暴露。
