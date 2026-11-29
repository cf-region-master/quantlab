"""固定定义的三组机制诊断；复用已保存快照，不将已查看2026称作新未见评价。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import yaml

from quantlab.config import ROOT
from quantlab.data.clean import MarketData
from quantlab.data.universe import resolve_pool
from quantlab.research.conditional_returns import mean_interval, open_forward_return
from quantlab.research.cross_section_residual import regress_daily
from quantlab.research.high_price_mechanisms import price_time_scores
from quantlab.research.high_price_sensitivity import zscore_on_formation
from quantlab.research.step_efficiency import batch_ic

PROTOCOL=ROOT/'projects/project3_high_price_reversal/mechanism_protocol_2026_11_28.yaml'
PAIRS=[('B','A'),('R5','A'),('B','R5'),('C_AB','A'),('C_AV','A'),('C_AR5','A'),
       ('C_AB','C_AV'),('B','C_AV'),('C_AB','C_AR5'),('E_A_R5','E_A'),
       ('E_FULL','E_A_VOL'),('E_FULL','E_A_R5'),
       ('H_old_balanced','L_old_balanced'),('H_recent_balanced','L_recent_balanced'),
       ('H_recent_balanced','H_old_balanced'),('H_old_contrib','H_recent_contrib')]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode',choices=['historical','2026'],required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        ap.error('须使用空输出目录')
    historical=args.mode=='historical'
    previous=ROOT/'reports/runs'/('project3_fraction_sensitivity_2022_2025' if historical else 'project3_confirmation_2026')
    ref_meta=json.loads((previous/'manifest.json').read_text())
    for path,digest in ref_meta['input_sha256'].items():
        if sha(path)!=digest:
            raise ValueError(f'冻结输入已变化：{path}')
    if sha(previous/'daily.csv')!=ref_meta['outputs']['daily.csv']:
        raise ValueError('原对照结果已变化')
    config=yaml.safe_load(PROTOCOL.read_text())
    market=MarketData(ROOT/('data/clean' if historical else 'data/research_2026/clean'))
    fields={**market.fields_for('hfq'),'suspended':market.suspended}
    c=fields['close'];r=c/c.shift(1)-1
    decomp,ages=price_time_scores(fields)
    A=-(c/c.shift(20)-1);R5=-(c/c.shift(5)-1);vol=r.rolling(20,min_periods=20).std(ddof=1)
    signals={'A':A,'B':decomp.pop('B'),'R5':R5,'V':-vol,**decomp,
             'Old10':-r.shift(10).rolling(10,min_periods=10).mean(),
             'Recent10':-r.rolling(10,min_periods=10).mean()}
    pool,pool_note=resolve_pool(market,{'kind':'index','indices':['csi300','csi500','csi1000']})
    formed=pool.reindex(index=market.dates,columns=market.codes).fillna(False)&np.isfinite(signals['B'])
    begin,end=config['periods']['historical' if historical else 'recheck_2026']
    allowed=(market.dates>=begin)&(market.dates<=end)
    formed.loc[~allowed]=False
    for name,frame in signals.items():
        if not np.isfinite(frame.where(formed).to_numpy()[formed.to_numpy()]).all():
            raise ValueError(f'新诊断改变形成样本：{name}')
    z={name:zscore_on_formation(signals[name],formed) for name in ('A','B','R5','V')}
    for name,second in [('C_AB','B'),('C_AV','V'),('C_AR5','R5')]:
        signals[name]=.5*z['A']+.5*z[second]
    predictors={'ordinary20':A,'reversal5':R5,'vol20':vol}
    fit_tables=[]
    for name,columns in config['regressions'].items():
        signals[name],fit=regress_daily(signals['B'],{k:predictors[k] for k in columns},formed)
        fit_tables.append(fit.assign(model=name))
    fits=pd.concat(fit_tables,ignore_index=True)
    corr=fits.filter(regex='^corr_residual_').abs().max().max()
    if corr>1e-10:
        raise ValueError('真实样本残差未与解释变量线性正交')
    for name,frame in signals.items():
        if not np.isfinite(frame.to_numpy()[formed.to_numpy()]).all():
            raise ValueError(f'形成样本模型不支持：{name}')
    print(f'[{args.mode}] factors and four residual models ready',flush=True)
    targets={h:open_forward_return(market.price('open','hfq'),market.volume,market.suspended,h) for h in (5,20)}
    labels=np.isfinite(targets[5])&np.isfinite(targets[20])
    positions=np.arange(len(market.dates))
    dates=market.dates[allowed&(positions>=20)&(positions+21<len(market.dates))]
    names=list(signals);ia,ib=names.index('A'),names.index('B')
    rows=[];groups=[];coverage=[];age_rows=[];audits=[]
    for i,date in enumerate(dates):
        member=formed.loc[date].to_numpy();n=int(member.sum())
        scores=np.array([signals[name].loc[date].to_numpy()[member] for name in names])
        usable=True;prepared=[]
        for h in (5,20):
            y=targets[h].loc[date].where(labels.loc[date]).to_numpy()[member]
            ic,ric=batch_ic(scores,y,min_samples=200,min_coverage=.8)
            usable&=bool(np.isfinite(ic[[ia,ib]]).all() and np.isfinite(ric[[ia,ib]]).all())
            prepared.append((h,y,ic,ric))
        nv=int((member&labels.loc[date].to_numpy()).sum())
        coverage.append({'date':date,'n_formed':n,'n_valid':nv,'evaluated':usable})
        if not usable:
            continue
        age_rows.append({'date':date,'n_formed':n,**{name:float(panel.loc[date].to_numpy()[member].mean()) for name,panel in ages.items()}})
        for h,y,ic,ric in prepared:
            for j,name in enumerate(names):
                rows.append({'date':date,'horizon':h,'factor':name,'ic':ic[j],'rank_ic':ric[j],
                             'n_formed':n,'n_valid':nv,'score_unique':int(np.unique(scores[j]).size)})
                if np.unique(scores[j]).size<5:
                    continue
                order=np.argsort(scores[j],kind='stable')
                for group,selection in enumerate(np.array_split(order,5),1):
                    valid=int(np.isfinite(y[selection]).sum())
                    value=float(np.nanmean(y[selection])) if valid/len(selection)>=.8 else np.nan
                    groups.append({'date':date,'horizon':h,'factor':name,'group':group,'n_formed':len(selection),
                                   'n_valid':valid,'mean_return':value,'excess_return':value-float(np.nanmean(y))})
        if i%50==0:
            # 独立标量重算价格/时间选择及完整设计矩阵OLS，不复用主计算排序。
            t=market.dates.get_loc(date)
            codes=formed.columns[member][::max(1,n//4)][:4]
            for code in codes:
                cw=c[code].iloc[t-19:t+1];rw=r[code].loc[cw.index]
                selected=cw.sort_values(kind='stable').index[-5:]
                for half,sl in [('old',slice(0,10)),('recent',slice(10,20))]:
                    expected=-rw.loc[selected.intersection(cw.iloc[sl].index)].sum()/5
                    error=abs(expected-signals[f'H_{half}_contrib'].at[date,code])
                    audits.append({'date':date,'kind':'scalar_contribution','asset':code,'model':half,'max_error':error})
                    for p,high in [('H',True),('L',False)]:
                        order=cw.iloc[sl].sort_values(kind='stable').index
                        chosen=order[-5:] if high else order[:5]
                        error=abs(-rw.loc[chosen].mean()-signals[f'{p}_{half}_balanced'].at[date,code])
                        audits.append({'date':date,'kind':'scalar_balanced','asset':code,'model':f'{p}_{half}','max_error':error})
            for model,columns in config['regressions'].items():
                design=np.column_stack([np.ones(n),*[predictors[col].loc[date].to_numpy()[member] for col in columns]])
                dependent=signals['B'].loc[date].to_numpy()[member]
                expected=dependent-design@np.linalg.lstsq(design,dependent,rcond=None)[0]
                error=float(np.max(np.abs(expected-signals[model].loc[date].to_numpy()[member])))
                audits.append({'date':date,'kind':'independent_lstsq','asset':'all','model':model,'max_error':error})
        if i%200==0:
            print(f'[{args.mode}] evaluated {i+1}/{len(dates)} dates',flush=True)
    daily=pd.DataFrame(rows);groups=pd.DataFrame(groups);coverage=pd.DataFrame(coverage)
    if max(row['max_error'] for row in audits)>1e-10:
        raise ValueError('独立核验失败')
    ref=pd.read_csv(previous/'daily.csv',parse_dates=['date'])
    for name,old in [('A','A'),('B','B25')]:
        a=daily[daily.factor.eq(name)].set_index(['date','horizon']).sort_index()
        b=ref[ref.factor.eq(old)].set_index(['date','horizon']).sort_index()
        if not a.index.equals(b.index) or not np.allclose(a[['ic','rank_ic']],b[['ic','rank_ic']],atol=1e-12):
            raise ValueError('基准评分或共同预测日期与旧研究不一致')
        if not np.array_equal(a[['n_formed','n_valid']],b[['n_formed','n_valid']]):
            raise ValueError('形成/标签样本与旧研究不一致')
    kwargs={'samples':1000,'block_days':41,'seed':7}
    summary=[];contrasts=[]
    for (h,name),part in daily.groupby(['horizon','factor']):
        for metric in ('ic','rank_ic'):
            summary.append({'horizon':h,'factor':name,'metric':metric,**mean_interval(part.set_index('date')[metric].reindex(dates),**kwargs)})
        g=groups[groups.horizon.eq(h)&groups.factor.eq(name)].pivot(index='date',columns='group',values='mean_return')
        spread=g[5]-g[1]
        summary.append({'horizon':h,'factor':name,'metric':'top_minus_bottom',**mean_interval(spread.reindex(dates),**kwargs)})
    for h in (5,20):
        for metric in ('ic','rank_ic'):
            wide=daily[daily.horizon.eq(h)].pivot(index='date',columns='factor',values=metric).reindex(dates)
            for candidate,baseline in PAIRS:
                contrasts.append({'horizon':h,'metric':metric,'candidate':candidate,'baseline':baseline,
                                  **mean_interval(wide[candidate]-wide[baseline],**kwargs)})
    annual=daily.assign(year=daily.date.dt.year).groupby(['year','horizon','factor'])[['ic','rank_ic']].mean().reset_index()
    quarters=daily.assign(quarter=daily.date.dt.to_period('Q').astype(str)).groupby(['quarter','horizon','factor'])[['ic','rank_ic']].mean().reset_index()
    evaluated=daily.date.unique();fits=fits[fits.date.isin(evaluated)]
    fit_summary=fits.groupby('model')[['r_squared','std_retention']].mean().reset_index()
    args.output.mkdir(parents=True,exist_ok=True)
    for name,frame in [('daily',daily),('groups',groups),('coverage',coverage),('summary',pd.DataFrame(summary)),
                       ('contrasts',pd.DataFrame(contrasts)),('age_daily',pd.DataFrame(age_rows)),('fits',fits),
                       ('fit_summary',fit_summary),('independent_audit',pd.DataFrame(audits)),('annual',annual),('quarters',quarters),
                       ('group_summary',groups.groupby(['horizon','factor','group'])[['mean_return','excess_return']].mean().reset_index())]:
        frame.to_csv(args.output/f'{name}.csv',index=False)
    manifest={'mode':args.mode,'protocol':config,'protocol_sha256':sha(PROTOCOL),'data_directory':str(market.root) if hasattr(market,'root') else str(ref_meta['data_directory']),
              'input_sha256':ref_meta['input_sha256'],'reference_manifest_sha256':sha(previous/'manifest.json'),
              'formation_start':str(daily.date.min().date()),'formation_end':str(daily.date.max().date()),
              'n_dates':int(daily.date.nunique()),'baseline_and_sample_match_previous':True,
              'unseen_confirmation':False,'verified_net_portfolio':False,'pool_note':pool_note,
              'max_independent_error':max(x['max_error'] for x in audits),'max_residual_predictor_correlation':float(corr),
              'code_sha256':{str(p):sha(p) for p in (Path(__file__),ROOT/'quantlab/research/high_price_mechanisms.py',ROOT/'quantlab/research/cross_section_residual.py')},
              'outputs':{p.name:sha(p) for p in args.output.iterdir() if p.is_file()}}
    (args.output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'mode':args.mode,'dates':manifest['n_dates'],'audit_max_error':manifest['max_independent_error'],'output':str(args.output)},ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
