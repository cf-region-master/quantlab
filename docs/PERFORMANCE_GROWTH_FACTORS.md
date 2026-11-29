# 业绩增速、增速变化和利润改善因子

这些是基本面状态候选，不是已验证收益方向的策略。增长更快、亏损收窄和扭亏不能当作同一种经济状态。
代码不会预设高增速应当动量还是反转，也不会自动拟合交互系数。

## 七个可用字段与手写因子

财报数据准备后，QuantLab的因子注册和重算会为`factor(fields)`注入以下date×code面板。
每个示例都可直接粘贴到“因子库 → 新建因子”；无需在手写代码沙箱内读文件或联网。

| fields键 / 示例文件 | 定义（q是财政季度） |
|---|---|
| `np_yoy` / `examples/factors/np_yoy.py` | (单季归母净利润q−单季归母净利润q−4)/abs(单季归母净利润q−4) |
| `deducted_np_yoy` / `examples/factors/deducted_np_yoy.py` | 上式改用扣非归母净利润 |
| `revenue_yoy` / `examples/factors/revenue_yoy.py` | (单季营收q−单季营收q−4)/单季营收q−4 |
| `np_yoy_accel` / `examples/factors/np_yoy_accel.py` | np_yoy(q)−np_yoy(q−1) |
| `deducted_np_yoy_accel` / `examples/factors/deducted_np_yoy_accel.py` | deducted_np_yoy(q)−deducted_np_yoy(q−1) |
| `revenue_yoy_accel` / `examples/factors/revenue_yoy_accel.py` | revenue_yoy(q)−revenue_yoy(q−1) |
| `profit_improvement_assets` / `examples/factors/profit_improvement_assets.py` | (单季归母净利润q−单季归母净利润q−4)/总资产q−4 |

例如，扣非增速和加速度分别为两个独立因子：

```python
def factor(fields):
    return fields["deducted_np_yoy"].copy()
```

```python
def factor(fields):
    return fields["deducted_np_yoy_accel"].copy()
```

结果为比例：0.30表示增长30%，加速度0.20表示提高20个百分点。不是环比利润增速。
样例都保留原始符号，不乘M。可在页面额外选择去极值、中性化等处理，但会改变研究口径。

## 输入财报版本表

当前行情和daily_basic不包含这些财报数据；PE、市值不能替代净利润或营收。需提供CSV或Parquet长表：

| 列 | 要求 |
|---|---|
| `code` | 六位代码，或000001.SZ、SZ000001 |
| `period_end` | 自然季度末，如2023-06-30，不能拿它当可用日期 |
| `ann_date` | 该版本首次实际披露日期，必填 |
| `f_ann_date` | 可选的实际公告日期；提供时与ann_date取较晚者 |
| `net_profit` | 合并口径的年初至今累计**归母**净利润 |
| `deducted_net_profit` | 年初至今累计**扣非归母**净利润 |
| `revenue` | 年初至今累计营业收入，跨期保持同一会计定义 |
| `total_assets` | 期末总资产存量，不做累计差分 |

金额列至少有一项，缺少的列或未披露字段保留NaN。可在不同公告日分别增加利润、扣非利润和资产字段，
每个状态使用各自已披露的最新季度。只给单季数据会被重复差分，故不得直接填入此累计接口。
同一公告日、股票、报告期的互补字段合并，冲突数值拒绝导入。

若从Tushare导出，可对照income.n_income_attr_p、income.revenue、fina_indicator.profit_dedt、balancesheet.total_assets，
但必须核对字段单位、归母/合并口径及累计报表类型，不能混入单季报表、母公司单体报表或业绩预告。
接口今日返回的最新修订值若沿用原公告日期，会产生前视。必须保留最初披露版本，修订另加实际披露日期；
数据层无法从只有最新快照的文件自动还原真实历史。本文不声称任一供应商接口自动具备完整版本历史。

计算同比需q和q−4，计算增速变化还需q−1、q−5的单季度值，以及非一季度对应的前季累计值。
首次研究日之前应准备约两年的完整财报历史；缺少相邻季度不会用“最近一条”替代。

## 准备数据和批量导入

将真实财报导出并映射为上述列，再运行（路径替换为实际文件）：

```bash
cd /workspace/quantlab
/workspace/.venvs/quantlab/bin/python scripts/prepare_financial_reports.py \
  --input /path/to/report_versions.csv --unit yuan
```

金额单位必须显式选`yuan`、`wan_yuan`或`qian_yuan`。输出统一为元，保存到`data/raw/financial_reports.parquet`。
脚本与已有版本合并，不删除旧版本；相同键的矛盾值报错，需要回到数据来源核实。

默认导入全部七个原始因子：

```bash
OPENBLAS_NUM_THREADS=2 /workspace/.venvs/quantlab/bin/python \
  scripts/import_performance_growth_factors.py
```

也可只导入扣非增速及其变化：

```bash
OPENBLAS_NUM_THREADS=2 /workspace/.venvs/quantlab/bin/python \
  scripts/import_performance_growth_factors.py \
  --metrics deducted_np_yoy deducted_np_yoy_accel
```

默认全部本地资产；可加`--pool-id 5`选择现有股票池。相同定义和取值按哈希去重。
数据缺失、请求的因子全为NaN时先报错，不会写入替代值或虚构收益结果。
导入后仍通过同一数据层重算，参数随因子保存；本次只接入因子库，不自动创建策略。

## 时间、缺失和基数规则

- Q1单季=Q1累计；Q2=半年累计−Q1累计；Q3=前三季累计−半年累计；Q4=全年累计−前三季累计。
- 每个信号日只使用严格早于当天的公告。从公告的下一个交易日起生效，周末公告在下个交易日生效；
  这是没有日内公告时间时的保守约定。
- 修订只有在修订公告之后生效，并以当时已知版本重算相邻差分和同比。旧季补发或修订不会让最新季度倒退。
- 因子在两个公告之间保持当前已知状态。这是低频基本面状态的日频映射，不是将缺失季度或未来数据填入历史。
  新季度已披露但缺少计算所需的基期/相邻季度时，新结果为NaN，不延用上季度的有效增速。
- 默认去年单季利润绝对值至少100万元、营收至少100万元且>0。本期最新公告超过180自然日则失效。
  零分母、小基数、缺失季度均记NaN；不填零、不后向填充。
- 可用`--min-profit-base`、`--min-revenue-base`、`--max-age-days`调整，上述参数进入因子元数据并用于重算。
  门槛为0时仍拒绝零分母。100万元是明确的工程初值，尚未优化其经济效果。
- 资产缩放项不受利润基数门槛限制，要求去年同季总资产>0；仍需完整的当期与去年单季利润及公告时间。

亏损收窄与盈利增长可能有相同百分比，应额外按前后利润正负分组。行业间也不可只比原始增速大小。
资产缩放项衡量相对资产的盈利改善，不是传统利润增长率。

## 与20日收益交互的研究代码

只在确认原始状态数据正确后，才研究系数。以下为指定系数的函数形式，不是已验证的最优参数：

```python
def factor(fields):
    c = fields["close"]
    m = c / c.shift(20) - 1
    # 截面排名让z落在约[-0.5,0.5]，避免原始增速极值主导交互。
    z = fields["deducted_np_yoy"].rank(axis=1, pct=True) - 0.5
    gamma = 0.0
    b0, b1 = -1.0, 1.0  # 演示值，须训练期选参，不能作为实证结论。
    return gamma*z + (b0+b1*z)*m
```

若要与原反转研究严格一致，还应检查M窗口的正价格、正量、停牌及形成日股票池。
单独z主效应与z*M交互应分别检验，不能将高增速主效应误解释为动量/反转方向切换。

## 验证

```bash
OPENBLAS_NUM_THREADS=2 /workspace/.venvs/quantlab/bin/python -m pytest \
  tests/test_performance_growth.py tests/test_relative_efficiency_factor.py tests/test_factors.py -q
```

合成财报测试覆盖单季差分、年度Q4、同比加速度、亏损/小基数、公告次日生效、实际修订日期、
旧季度晚到、缺失不复活旧评分、过期状态，以及文件到正式算子和手写因子的完整调用路径。
这些是计算正确性验证，不是真实财报上的IC或交易收益证据。
