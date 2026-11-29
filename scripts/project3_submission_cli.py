"""提交包入口：校验原包、在独立副本映射旧路径、离线复算与检查。"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
OLD_ROOT='/workspace/quantlab'
TESTS=['tests/test_high_price_reversal.py','tests/test_price_split_momentum.py',
       'tests/test_cross_section_residual.py','tests/test_reversal_correlations.py',
       'tests/test_high_price_sensitivity.py','tests/test_high_price_mechanisms.py']
TASKS=['price','residual','correlations','sensitivity','confirmation','mechanism-history','mechanism-2026']


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def verify(root=ROOT):
    manifest=json.loads((root/'bundle_manifest.json').read_text())
    for name,record in manifest['files'].items():
        path=root/name
        if not path.is_file() or path.is_symlink() or sha(path)!=record['sha256']:
            raise ValueError(f'提交文件缺失或变化：{name}')
    print(f'Verified {len(manifest["files"])} packaged files.',flush=True)
    return manifest


def remap(value,destination):
    if isinstance(value,str):return value.replace(OLD_ROOT,str(destination))
    if isinstance(value,list):return [remap(x,destination) for x in value]
    if isinstance(value,dict):return {remap(k,destination):remap(v,destination) for k,v in value.items()}
    return value


def prepare(destination=None):
    verify()
    destination=Path(destination).resolve() if destination else Path(tempfile.mkdtemp(prefix='quantlab-p3-'))/'quantlab'
    if destination==ROOT or ROOT in destination.parents:
        raise ValueError('工作副本须位于提交包之外，避免覆盖冻结材料')
    receipt=destination/'relocation_receipt.json'
    if receipt.exists():
        saved=json.loads(receipt.read_text())
        if saved['bundle_manifest_sha256']!=sha(ROOT/'bundle_manifest.json'):
            raise ValueError('工作副本来自不同提交包；请使用新目录')
        return destination
    if destination.exists():
        raise ValueError('工作副本目录须不存在')
    shutil.copytree(ROOT,destination,ignore=shutil.ignore_patterns('__pycache__','.pytest_cache','*.zip'))
    changes=[]
    for folder in (destination/'reports/runs',destination/'projects/project3_high_price_reversal/evidence'):
        for path in folder.rglob('*.json'):
            original=json.loads(path.read_text())
            mapped=remap(original,destination)
            if mapped!=original:
                before=sha(path)
                path.write_text(json.dumps(mapped,ensure_ascii=False,indent=2),encoding='utf-8')
                changes.append({'file':str(path.relative_to(destination)),'original_sha256':before,'mapped_sha256':sha(path)})
    # followup记录的是主manifest的字节指纹；路径映射后只在工作副本更新该派生引用。
    for path in (destination/'reports/runs').rglob('followup_manifest.json'):
        value=json.loads(path.read_text())
        if 'main_manifest_sha256' in value:
            value['main_manifest_sha256']=sha(path.parent/'manifest.json')
            path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    project=destination/'projects/project3_high_price_reversal'
    build=project/'build_manifest.json'
    metadata=json.loads(build.read_text())
    metadata['original_submission_manifest_sha256']=sha(ROOT/'projects/project3_high_price_reversal/build_manifest.json')
    metadata['files']={str(p.relative_to(project)):sha(p) for p in project.rglob('*') if p.is_file() and p.name!='build_manifest.json'}
    build.write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    receipt.write_text(json.dumps({'original_root':OLD_ROOT,'runtime_root':str(destination),
                                  'bundle_manifest_sha256':sha(ROOT/'bundle_manifest.json'),
                                  'scope':'仅映射工作副本的运行元数据；原包、行情快照、代码与结果CSV不改写',
                                  'mapped_files':changes},ensure_ascii=False,indent=2),encoding='utf-8')
    print('Prepared isolated offline workspace:',destination,flush=True)
    return destination


def run_python(root,args,log):
    env={**os.environ,'OPENBLAS_NUM_THREADS':'2','MPLCONFIGDIR':str(root/'_replay_outputs/mpl-cache'),
         'XDG_CACHE_HOME':str(root/'_replay_outputs/cache')}
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('w',encoding='utf-8') as f:
        f.write('Command: '+json.dumps([sys.executable,*args],ensure_ascii=False)+'\n');f.flush()
        result=subprocess.run([sys.executable,*args],cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'执行失败，详见：{log}')
    return log


def command_for(task,out):
    runs=Path('reports/runs');source=runs/'return_states_tushare_2022_2025'
    if task=='price':return ['scripts/research_price_split_momentum.py','--source-run',str(source),'--output',str(out)],'price_split_momentum_2022_2025'
    if task=='residual':return ['scripts/research_high_price_residual.py','--source-run',str(source),'--reference-run',str(runs/'price_split_momentum_2022_2025'),'--output',str(out)],'high_price_reversal_residual_2022_2025'
    if task=='correlations':return ['scripts/analyze_reversal_correlations.py','--source-run',str(source),'--output',str(out)],'reversal_factor_correlations_2022_2025'
    if task in ('sensitivity','confirmation'):
        mode='historical' if task=='sensitivity' else 'oos'
        reference='project3_fraction_sensitivity_2022_2025' if task=='sensitivity' else 'project3_confirmation_2026'
        return ['scripts/research_project3_validation.py','--mode',mode,'--output',str(out)],reference
    mode='historical' if task=='mechanism-history' else '2026'
    reference='high_price_mechanisms_2022_2025' if mode=='historical' else 'high_price_mechanisms_2026'
    return ['scripts/research_high_price_mechanisms.py','--mode',mode,'--output',str(out)],reference


def compare_daily(actual,reference):
    import numpy as np
    import pandas as pd
    a,b=pd.read_csv(actual),pd.read_csv(reference)
    keys=[k for k in ('cohort','date','horizon','factor','factor_a','factor_b') if k in a.columns]
    a,b=a.set_index(keys).sort_index(),b.set_index(keys).sort_index()
    if not a.index.equals(b.index) or set(a.columns)!=set(b.columns):raise ValueError('复算样本或结果列与冻结结果不同')
    errors={}
    for col in a.select_dtypes(include='number').columns:
        x,y=a[col].to_numpy(),b[col].to_numpy()
        if not np.allclose(x,y,atol=1e-10,rtol=1e-10,equal_nan=True):raise ValueError(f'复算结果不一致：{col}')
        valid=np.isfinite(x)&np.isfinite(y)
        errors[col]=float(np.max(np.abs(x[valid]-y[valid]))) if valid.any() else 0.
    return {'rows':len(a),'keys':keys,'maximum_numeric_errors':errors}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest='action',required=True)
    sub.add_parser('verify',help='只校验原始提交包，标准库即可')
    p=sub.add_parser('prepare',help='建立可移植的独立工作副本');p.add_argument('--workdir',type=Path)
    p=sub.add_parser('test',help='在独立副本执行20项主题测试');p.add_argument('--workdir',type=Path)
    p=sub.add_parser('replay',help='离线重算并逐日比较冻结CSV');p.add_argument('--workdir',type=Path)
    p.add_argument('--task',choices=TASKS+['all'],default='mechanism-2026')
    p=sub.add_parser('report',help='使用现有证据重绘图并编译整合报告，需XeLaTeX');p.add_argument('--workdir',type=Path)
    args=ap.parse_args()
    if args.action=='verify':verify();return
    runtime=prepare(args.workdir)
    outputs=runtime/'_replay_outputs';outputs.mkdir(exist_ok=True)
    if args.action=='prepare':return
    if args.action=='test':
        log=run_python(runtime,['-m','pytest',*TESTS,'-q'],outputs/'tests.log')
        print(log.read_text(),flush=True);return
    if args.action=='report':
        run_python(runtime,['scripts/summarize_high_price_mechanisms.py'],outputs/'report.log')
        print('Report:',runtime/'reports/high_price_mechanism_experiments/high_price_reversal_research_updated.pdf',flush=True);return
    results={}
    for task in TASKS if args.task=='all' else [args.task]:
        out=outputs/task
        if out.exists():raise ValueError(f'已有复算产物，请使用新工作目录：{out}')
        command,reference=command_for(task,out)
        print('Offline replay:',task,flush=True)
        run_python(runtime,command,outputs/(task+'.log'))
        results[task]=compare_daily(out/'daily.csv',runtime/'reports/runs'/reference/'daily.csv')
        print(json.dumps({task:results[task]},ensure_ascii=False),flush=True)
    (outputs/'replay_verification.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Verified offline replay; source package remains unchanged.',flush=True)


if __name__=='__main__':main()
