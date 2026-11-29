"""生成可离线复查的P3提交包，并从独立副本执行测试、2026复算和P1因子导入。"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'reports/high_price_mechanism_experiments'
NAME='CF2026_Project3_HighPriceReversal_20261128'
EXCLUDED={'__pycache__','.pytest_cache','.git','.venv','.env','node_modules'}
SOURCE_SUFFIXES={'.py','.html','.css','.js','.svg','.md','.yaml','.yml','.json','.txt'}
RESULT_SUFFIXES={'.csv','.parquet','.json','.png','.svg','.md','.txt','.yaml','.yml'}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def copy_tree(source,destination,suffixes):
    for path in sorted(source.rglob('*')):
        rel=path.relative_to(source)
        if (not path.is_file() or path.is_symlink() or any(x in EXCLUDED or x.startswith('.') for x in rel.parts)
                or path.suffix not in suffixes):continue
        target=destination/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)


def write(path,text):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text,encoding='utf-8')


README='''# CF2026 Project 3｜价格位置与短期反转

本包包含当前研究的报告、TeX与图表、假设卡与因子卡、候选日志、全部现存探索运行、P1/QuantLab代码、真实清洗行情快照及复现检查。经济解释已将近期收益控制、价格×时间切割、低波动竞争组合与分组复核放入同一论证中。

## 建议阅读顺序

1. `01_Report/Final_Report.pdf`：正式阅读入口，经济解释章节含三项机制实验。
2. `02_Research_Design/hypothesis_card.md`、`factor_card.md`：研究问题、定义、方向和否定条件。
3. `02_Research_Design/SUBMISSION_STATUS.md`：课程要求对照及当前结论边界。
4. `02_Research_Design/candidate_log.csv`、`ai_and_validation_notes.md`：尝试、失败、AI辅助及核验。
5. `03_Reproducibility/REPRODUCE.md`：离线校验、测试、复算、P1接入和报告重编译。

`01_Report/Final_Report.tex`和同目录PNG为报告编辑源；`Mechanism_Experiments.pdf`是机制部分的独立阅读版本。可直接用XeLaTeX编译，数学公式不是图片。

## 研究结果与尚未完成事项

高价格反转在历史高低价格对照中更好，原25%附近存在参数平台；但2025年弱于普通反转。今年固定定义的5日增量区间仍包含0。近期收益不是全部解释，加入波动率后剩余预测信号较弱，简单低波动组合具有竞争力。分组净值原图未落到工作区，按用户授权用可核对截图数值重绘统计图，没有估造逐日净值。

包内已完成A/B/C的预测和标签分组对照，未完成相同执行口径的实际扣费净组合比较及停牌/退市退出验证。用户截图和换手数据不是本地PIT样本的同口径实测净收益。该缺口在报告和课程对照表中保留，不把标签收益写成可交易净收益。

## 快速复查

推荐Python 3.12。先安装本主题依赖，数值复算不需要Tushare token或网络行情接口：

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\\Scripts\\activate
python -m pip install -r requirements-research.txt
python submission.py verify
python submission.py test
python submission.py replay --task mechanism-2026
```

`verify`仅使用标准库；`test`及`replay`会在包外创建独立工作副本，将旧运行记录中的`/workspace/quantlab`映射为实际路径，并保留映射收据。原包、原始清单、行情快照和已存结果均不改写。命令最后输出工作目录与日志位置。

研究复算直接读取已清洗快照；不调用重新抓取和raw→clean流程。数据、标签、成分与结果说明见`03_Reproducibility/DATA_SNAPSHOT.md`。

## 包内目录

- `01_Report/`：最终报告、独立机制报告、TeX、13张插图、报告构建清单。
- `02_Research_Design/`：假设卡、因子卡、协议、冻结定义、搜索日志、AI核验和课程要求对应。
- `03_Reproducibility/`：复现说明、数据说明、可分享小样本、实际打包检查输出。
- `quantlab/`、`scripts/`、`tests/`、`configs/`：P1平台和研究代码、测试与配置。
- `data/clean/`、`data/research_2026/clean/`：历史及2026清洗快照；`data/reference/`为PIT成分与日历。
- `reports/runs/`：全部现存研究运行，包括本主题核心结果和更早关联探索，避免只保留赢家。
- `projects/project3_high_price_reversal/`：原项目材料和结果证据摘录。
- `bundle_manifest.json`、`SHA256SUMS.txt`：提交文件校验清单。

课程原说明与参考研报的书目信息见报告。提交人如需署名、学号，可编辑TeX封面后重新编译。包内不附API凭据、数据库会话、虚拟环境、抓取接口缓存或Git记录。
'''

STATUS='''# 提交材料与课程要求对照

| 课程要求 | 位置 | 当前状态 |
|---|---|---|
| 假设卡、机制、可否定条件 | hypothesis_card.md | 已整理；形成晚于历史探索，未冒充事前预注册 |
| 因子卡、公式、方向、参数、相对P2新增工作 | factor_card.md；报告第1—3节 | 已提供；价格指自身窗口内相对位置 |
| 接入P1、运行入口与实现检查 | scripts/import_high_price_reversal_factor.py；03_Reproducibility | 已接入；新数据库ID由平台分配，不固定为旧环境的2 |
| 依赖、配置、快照或小样本、实际检查输出 | requirements-research.txt；data/；03_Reproducibility | 全部清洗快照和小样本均在包内，支持离线研究复算 |
| 候选与实验记录、冻结与时间划分、AI核验 | candidate_log.csv；各protocol；ai_and_validation_notes.md | 保留失败、不显著和仅实现候选；全部现存上游运行随附 |
| A/B/C共同样本比较 | reports/runs/project3_confirmation_2026及high_price_mechanisms_* | 预测和标签分组已完成；实际净组合比较缺失 |
| 相关性与增量诊断 | 报告相关性/残差章节；经济解释章节 | 已完成残差、近期收益和波动控制、简单竞争组合 |
| 至少两个稳健性维度 | 报告参数与时间章节 | 时间子区间与切割比例；成本只有条件估算，非实测压力净回测 |
| 未参与筛选区间评价 | confirmation_2026_freeze.yaml；2026首轮结果 | 固定定义首轮评价已做；追加机制实验已看过2026，不再称新未见确认 |
| 组合净收益、风险、换手与成本 | 报告截图、成本章节 | 有用户页面风险收益/换手及条件成本估算；同执行A/B/C净比较和停退市处理尚缺 |
| 自主扩展 | 经济解释章节 | 三组机制实验、控制前后对比及简单替代方案 |

这些材料足以复查当前研究判断，但未满足的实际净组合要求仍保留为明确缺口，不能据包名推断所有实证均已完成。P5最终未见保留区间尚未分配，不复用已查看2026区间。
'''

REPRO='''# 离线复现说明

以下命令从提交包根目录执行。推荐Python 3.12，先安装`requirements-research.txt`。`environment-lock.txt`记录实际研究环境版本，供精确环境参考；完整原平台依赖仍在`requirements.txt`，算法实验室的torch等大依赖不是本主题复算必需。

## 1. 校验与测试

```bash
python submission.py verify
python submission.py test
```

验证每个已打包文件的SHA256；主题测试共20项，涵盖正式因子、缺失和未来不变性、价格切割、相关性、OLS和时间分解。

## 2. 重算已存结果

```bash
python submission.py replay --task mechanism-2026
python submission.py replay --task mechanism-history
python submission.py replay --task confirmation
python submission.py replay --task sensitivity
python submission.py replay --task price
python submission.py replay --task residual
python submission.py replay --task correlations
# 全部七个核心实验依次复算：
python submission.py replay --task all
```

每次默认新建包外临时副本；可用`--workdir /可写路径/新目录`指定。若重复使用同一工作副本，不能覆盖其中已生成的同名复算目录，请选新工作目录。脚本将复算daily.csv的样本索引、所有数值列逐项与冻结结果比较，容差1e-10，输出`_replay_outputs/replay_verification.json`。历史机制实验相对较慢，时间取决于机器。

原运行manifest的绝对路径与指纹保持原样；映射只在工作副本中进行，`relocation_receipt.json`记录映射。行情Parquet、质量报告、代码和结果CSV不改写，原包的`bundle_manifest.json`可随时再次校验。运行元数据的路径改变会改变其字节哈希，工作副本更新相应派生引用，不能把该副本当成原始冻结证据。

## 3. 报告重编译

只重排最终TeX，不需要重跑研究：

```bash
cd 01_Report
xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error Final_Report.tex
xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error Final_Report.tex
```

需要XeLaTeX、fontspec/amsmath/booktabs等常见TeX包，以及Noto Serif CJK SC、Noto Sans CJK SC、DejaVu Sans Mono字体。Linux可通过发行版的TeX Live和Noto CJK字体包安装。源TeX与PNG相对引用，不依赖云环境路径。

若要从CSV重新绘图并生成报告：

```bash
python submission.py report
```

该命令在独立副本重绘并编译，打印报告路径，不覆盖提交PDF。

## 4. P1 / QuantLab因子库接入

先创建可写工作副本（命令会输出实际目录），再进入该目录：

```bash
python submission.py prepare --workdir /可写路径/quantlab-p3
cd /可写路径/quantlab-p3
python scripts/import_high_price_reversal_factor.py --verify-run reports/runs/price_split_momentum_2022_2025
```

在新库幂等注册高价格反转、保存评分，并核验与研究定义和共同样本IC一致；因子ID随新数据库分配，不保证等于原环境的2。提交包不携带用户原SQLite数据库。

如需运行页面，另装`fastapi uvicorn jinja2 python-multipart httpx`后执行：

```bash
python -m uvicorn quantlab.api.main:app --port 8000
```

页面原生IC使用收盘标签，本研究脚本使用次日开盘标签，不应直接混比。默认P1配置也不等于本研究三指数PIT协议；本研究复算以各protocol与冻结manifest为准。该入口不代表已修复停退市及僵尸持仓的实际净回测缺口。
'''

DATA='''# 数据快照与来源

本包直接包含研究所用清洗快照，不需要API token或重新抓取行情：

- `data/clean/`：2022—2025历史行情。含原始未复权OHLC宽表、成交量/额、复权因子、停牌标记、基准、质量报告和清洗manifest。
- `data/research_2026/clean/`：独立2026快照，含2025年末预热和至2026年11月27日的补标签行情；不覆盖历史快照。
- `data/reference/`：逐日PIT成分区间、交易日历、股票信息等参考表。
- `data/research_2026/raw/manifest.json`：2026数据获取来源与快照记录；逐请求接口缓存及逐股raw CSV未打包，不支持脱离数据源重做原始抓取，但支持从clean快照复算因子与统计。
- `03_Reproducibility/quote_sample.csv`、`factor_sample.csv`：三只股票、60日真实核验小样本和已算评分，附sample_check.json。

价格按MarketData从raw价和adj_factor派生hfq；缺失不填0。完整20日因子要求21日收盘历史、正价正量、无停牌、高低价不相等。数据单位与清洗记录保留原文件，不按当前发布日期更新。

历史本地行情含2431只曾入三指数池股票，部分历史成分缺行情，不能称为完整无遗漏全A市场。历史预测共同样本928日（2022-02-08至2025-12-02），相关性形成样本949日。2026预测181日（1月5日至9月30日）；各形成日1800只应有PIT成分无下载代码缺失，窗口过滤后平均约1775只。

2026参考成分和日历仅验收到9月30日，故不是截至11月底的完整今年回测。最后形成日的5/20日标签分别到10月15日/11月5日。2026首轮固定定义结果与后续已查看数据上的追加机制检验分别解释。

用户截图为其2022—2025全市场分层页面，覆盖率与本地PIT样本不同。截图原图未落到工作区，按用户授权重绘卡片、年化柱形和风险表，转录CSV随附；没有估造日净值路径。42.5%/59.7%换手属于用户最高分层组口径，未拼接成不同样本的净收益。

原始数据和运行指纹保存在各manifest；请先运行submission.py verify。包内所有数字复算以已存clean快照为起点，避免市场接口后续更新导致历史结果变化。
'''


def inventory(stage):
    return {p.relative_to(stage).as_posix():{'sha256':sha(p),'bytes':p.stat().st_size}
            for p in sorted(stage.rglob('*')) if p.is_file() and not p.is_symlink()
            and not any(x in EXCLUDED for x in p.relative_to(stage).parts)
            and p.name not in {'bundle_manifest.json','SHA256SUMS.txt'}}


def write_manifest(stage):
    records=inventory(stage)
    obj={'project':'CF2026 Project3','title':'价格位置与短期反转','built_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
         'includes_clean_data':True,'requires_network_for_research_replay':False,'verified_net_ABC_complete':False,
         'files':records,'n_files':len(records),'uncompressed_bytes':sum(x['bytes'] for x in records.values())}
    write(stage/'bundle_manifest.json',json.dumps(obj,ensure_ascii=False,indent=2))
    checks={**{k:v['sha256'] for k,v in records.items()},'bundle_manifest.json':sha(stage/'bundle_manifest.json')}
    write(stage/'SHA256SUMS.txt',''.join(f'{digest}  {name}\n' for name,digest in sorted(checks.items())))
    return obj


def run_logged(args,cwd,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8') as f:
        f.write('Command: '+json.dumps(args,ensure_ascii=False)+'\n');f.flush()
        result=subprocess.run(args,cwd=cwd,env={**os.environ,'OPENBLAS_NUM_THREADS':'2'},stdout=f,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError(f'打包复现检查失败，见{path}')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=ROOT/'reports/submissions'/NAME)
    args=ap.parse_args();stage=args.output.resolve()
    if stage.exists():
        if not (stage/'bundle_manifest.json').exists():raise ValueError('目标非空且没有提交包标记，请使用新目录')
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    print('Collecting report, design, full clean snapshots and existing research outputs...',flush=True)
    for folder in ('quantlab','scripts','tests','configs','docs','examples'):
        copy_tree(ROOT/folder,stage/folder,SOURCE_SUFFIXES)
    copy_tree(ROOT/'projects',stage/'projects',SOURCE_SUFFIXES|{'.csv','.png','.svg'})
    copy_tree(ROOT/'reports/runs',stage/'reports/runs',RESULT_SUFFIXES)
    for folder in ('project3_high_price_reversal_pdf','project3_high_price_reversal_research','high_price_mechanism_experiments'):
        copy_tree(ROOT/'reports'/folder,stage/'reports'/folder,RESULT_SUFFIXES|{'.pdf','.tex','.html'})
    for folder in ('clean','reference','research_2026/clean'):
        copy_tree(ROOT/'data'/folder,stage/'data'/folder,RESULT_SUFFIXES)
    for name in ('manifest.json',):
        path=ROOT/'data/research_2026/raw'/name
        destination=stage/'data/research_2026/raw'/name;destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,destination)
    for name in ('requirements.txt','README.md'):
        shutil.copy2(ROOT/name,stage/('README_QuantLab.md' if name=='README.md' else name))
    report=stage/'01_Report';report.mkdir()
    shutil.copy2(REPORT/'high_price_reversal_research_updated.pdf',report/'Final_Report.pdf')
    shutil.copy2(REPORT/'high_price_reversal_research_updated.tex',report/'Final_Report.tex')
    shutil.copy2(REPORT/'mechanism_experiments.pdf',report/'Mechanism_Experiments.pdf')
    shutil.copy2(REPORT/'mechanism_experiments.tex',report/'Mechanism_Experiments.tex')
    shutil.copy2(REPORT/'report_manifest.json',report/'source_report_manifest.json')
    for path in REPORT.glob('*.png'):shutil.copy2(path,report/path.name)
    design=stage/'02_Research_Design';design.mkdir()
    for name in ('hypothesis_card.md','factor_card.md','protocol.yaml','confirmation_2026_freeze.yaml',
                 'mechanism_protocol_2026_11_28.yaml','candidate_log.csv','ai_and_validation_notes.md',
                 'mechanism_experiments.md','validation_2026_and_fraction.md'):
        shutil.copy2(ROOT/'projects/project3_high_price_reversal'/name,design/name)
    write(design/'SUBMISSION_STATUS.md',STATUS)
    for name in ('quote_sample.csv','factor_sample.csv','sample_check.json','implementation_tests.txt'):
        p=stage/'03_Reproducibility'/name;p.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/'projects/project3_high_price_reversal/evidence'/name,p)
    write(stage/'README.md',README)
    write(stage/'03_Reproducibility/REPRODUCE.md',REPRO)
    write(stage/'03_Reproducibility/DATA_SNAPSHOT.md',DATA)
    write(stage/'submission.py','from scripts.project3_submission_cli import main\n\nif __name__ == "__main__":\n    main()\n')
    packages=['numpy','pandas','scipy','pyyaml','pyarrow','matplotlib','sqlalchemy','pytest','pypdf']
    write(stage/'environment-lock.txt',''.join(f'{p}=={version(p)}\n' for p in packages))
    write(stage/'requirements-research.txt','pandas>=2.2\nnumpy>=1.26\nscipy>=1.11\npyyaml>=6\npyarrow>=20\nmatplotlib>=3.8\nsqlalchemy>=2.0\npytest>=8\npypdf>=6\n')
    write(stage/'03_Reproducibility/environment.json',json.dumps({'python':sys.version,'packages':{p:version(p) for p in packages},
            'report_engine':'XeLaTeX + amsmath','fonts':['Noto Serif CJK SC','Noto Sans CJK SC','DejaVu Sans Mono']},ensure_ascii=False,indent=2))
    # 检查实际凭据赋值，报告仅含命中的文件名，不打印可能的凭据内容。
    credential=re.compile(r'''(?i)(?:tushare[_-]?token|api[_-]?key|access[_-]?token)\s*[:=]\s*["']([a-z0-9_-]{24,})["']''')
    for path in stage.rglob('*'):
        if path.is_file() and path.suffix in {'.py','.json','.yaml','.yml','.txt','.md','.html','.js'}:
            if credential.search(path.read_text(encoding='utf-8',errors='ignore')):
                raise ValueError(f'发现疑似凭据常量，停止打包：{path.relative_to(stage)}')
    write_manifest(stage)
    print('Testing package in a different directory...',flush=True)
    runtime=Path(tempfile.mkdtemp(prefix='p3-submission-audit-'))/'quantlab'
    check=stage/'03_Reproducibility/packaging_checks'
    run_logged([sys.executable,'submission.py','verify'],stage,check/'01_original_integrity.log')
    run_logged([sys.executable,'submission.py','test','--workdir',str(runtime)],stage,check/'02_portable_tests.log')
    print('Replaying full 2026 mechanism experiment offline and comparing every daily value...',flush=True)
    run_logged([sys.executable,'submission.py','replay','--task','mechanism-2026','--workdir',str(runtime)],stage,check/'03_offline_replay_2026.log')
    shutil.copy2(runtime/'_replay_outputs/replay_verification.json',check/'replay_verification.json')
    print('Checking P1 factor import in a fresh isolated database...',flush=True)
    run_logged([sys.executable,'scripts/import_high_price_reversal_factor.py','--verify-run','reports/runs/price_split_momentum_2022_2025'],runtime,check/'04_fresh_P1_import.log')
    # 报告也从实际提交副本编译，检查编辑源和相对图片引用的可移植性。
    for _ in range(2):
        run_logged(['xelatex','-no-shell-escape','-interaction=nonstopmode','-halt-on-error','Final_Report.tex'],stage/'01_Report',check/'05_portable_TeX.log')
    from pypdf import PdfReader
    pages=len(PdfReader(stage/'01_Report/Final_Report.pdf').pages)
    texlog=(stage/'01_Report/Final_Report.log').read_text()
    if any(x in texlog for x in ('Overfull','Missing character:','undefined references')):
        raise RuntimeError('提交版TeX仍有排版警告')
    for ext in ('.aux','.out','.log'):
        (stage/'01_Report/Final_Report').with_suffix(ext).unlink(missing_ok=True)
    write(check/'CHECK_RESULTS.json',json.dumps({'theme_tests_passed':20,'offline_2026_replay':'all daily numeric columns match frozen CSV',
            'fresh_P1_factor_import':'passed with research score and IC verification','portable_TeX_compile':'passed',
            'report_pages':pages,'source_package_kept_unchanged_during_replay':True,
            'no_API_token_or_network_needed':True,'net_ABC_portfolio_verified':False},ensure_ascii=False,indent=2))
    metadata=write_manifest(stage)
    run_logged([sys.executable,'submission.py','verify'],stage,Path(tempfile.gettempdir())/'p3-final-package-verification.log')
    archive=stage.with_suffix('.zip')
    print('Writing archive...',flush=True)
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
        for path in sorted(stage.rglob('*')):
            if not path.is_file() or any(x in EXCLUDED for x in path.relative_to(stage).parts):continue
            z.write(path,arcname=stage.name+'/'+path.relative_to(stage).as_posix())
    with zipfile.ZipFile(archive) as z:
        bad=z.testzip()
        if bad:raise ValueError(f'ZIP校验失败：{bad}')
    write(archive.with_suffix('.zip.sha256'),sha(archive)+'  '+archive.name+'\n')
    print(json.dumps({'archive':str(archive),'size_mb':round(archive.stat().st_size/1024**2,2),
                      'files':metadata['n_files'],'report_pages':pages,'data_snapshot_included':True},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
