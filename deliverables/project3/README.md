# Project 3 下载与阅读入口

研究主题：价格位置能否改善20日反转？经济解释章节已纳入近期收益控制、价格×时间切割及低波动竞争组合实验。

在GitHub中打开下列文件后，使用文件页的 **Download raw file** 按钮下载。

| 文件 | 内容 |
|---|---|
| [01_Final_Report.pdf](01_Final_Report.pdf) | 完整研报，17页，TeX公式与实验图表 |
| [02_Hypothesis_and_Factor_Cards.pdf](02_Hypothesis_and_Factor_Cards.pdf) | 假设卡、因子卡，4页 |
| [03_Experiments_and_AI_Record.pdf](03_Experiments_and_AI_Record.pdf) | 候选、实验与AI核验记录，5页 |
| [04_Reproduction_and_Data.pdf](04_Reproduction_and_Data.pdf) | 复现、数据说明和课程要求对照，3页 |
| [Project3_Code.zip](Project3_Code.zip) | 约2.3MB，源码、配置、测试及TeX/图表 |
| [project3-materials.zip](project3-materials.zip) | 约6.3MB，轻量提交材料，不含完整行情 |
| [high_price_reversal.py](high_price_reversal.py) | 核心因子代码，可直接阅读 |
| [candidate_log.csv](candidate_log.csv) | 候选及实验清单 |
| [quote_sample.csv](quote_sample.csv) | 3只股票、60日真实核验小样本 |
| [factor_sample.csv](factor_sample.csv) | 普通反转及高价反转的小样本评分 |

[SHA256校验值](SHA256SUMS.txt)用于核对下载文件。更多研究卡、协议和证据见[项目目录](../../projects/project3_high_price_reversal/README.md)；主代码位于仓库的`quantlab/`、`scripts/`和`tests/`。

## 数据与验证范围

这个Git分支不包含182MB完整离线包、完整行情快照、SQLite数据库或API凭据。完整快照和逐次运行输出仍保存在原云工作区；小包不支持独立完成全样本复算。研究所需PIT参考表按仓库原规则保留，小样本和结果摘要随本分支提供。

已有20项本主题测试、独立目录中的2026离线复算、P1新数据库导入及报告编译记录。原始记录见项目证据与材料说明。本次推送前全仓库116项测试通过，详见[验证记录](VALIDATION.md)。

实际同执行口径A/B/C扣费净组合比较及停退市退出验证尚未完成，研究报告保留该缺口，不将标签收益等同于可交易净收益。2026追加机制实验已看过该期数据，不作为新的独立未见确认。
