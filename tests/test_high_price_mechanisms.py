import numpy as np
import pandas as pd

from quantlab.research.high_price_mechanisms import price_time_scores


def fixture():
    rng = np.random.default_rng(713)
    c = pd.DataFrame(100*np.exp(rng.normal(0, .025, (45, 12)).cumsum(axis=0)),
                     index=pd.bdate_range('2024-01-01', periods=45))
    return {'close': c, 'high': c*1.01, 'low': c*.99, 'volume': c*0+1e6}


def test_scalar_price_time_and_age_reconstruction():
    f = fixture();scores, ages = price_time_scores(f)
    for t in (20, 30, 44):
        for code in (0, 3):
            c=f['close'][code].iloc[t-19:t+1]
            r=(f['close'][code]/f['close'][code].shift(1)-1).loc[c.index]
            for p, high in (('H', True), ('L', False)):
                selected=c.sort_values(kind='stable').index[-5:] if high else c.sort_values(kind='stable').index[:5]
                for half, sl in (('old',slice(0,10)),('recent',slice(10,20))):
                    intersection=selected.intersection(c.iloc[sl].index)
                    assert np.isclose(scores[f'{p}_{half}_contrib'].iloc[t,code], -r.loc[intersection].sum()/5)
                    local=c.iloc[sl].sort_values(kind='stable').index
                    local=local[-5:] if high else local[:5]
                    assert np.isclose(scores[f'{p}_{half}_balanced'].iloc[t,code],-r.loc[local].mean())
                expected_age=np.mean([19-c.index.get_loc(day) for day in selected])
                assert np.isclose(ages[f'{p}_age'].iloc[t,code],expected_age)
    pd.testing.assert_frame_equal(scores['H_old_contrib']+scores['H_recent_contrib'],scores['B'])
    np.testing.assert_allclose(scores['L_old_contrib']+scores['L_recent_contrib'],scores['L'],atol=1e-13,equal_nan=True)


def test_empty_cell_is_contribution_zero_but_invalid_window_remains_missing():
    c=pd.DataFrame({'rising':100*1.01**np.arange(35),'falling':100*.99**np.arange(35)},index=pd.bdate_range('2024-01-01',periods=35))
    f={'close':c,'high':c*1.01,'low':c*.99,'volume':c*0+1e6}
    s,a=price_time_scores(f)
    assert s['H_old_contrib'].iloc[20:]['rising'].eq(0).all()
    assert s['H_recent_contrib'].iloc[20:]['falling'].eq(0).all()
    assert a['H_recent_share'].iloc[20:]['rising'].eq(1).all()
    f['volume'].iloc[25,0]=0
    bad,_=price_time_scores(f)
    for panel in bad.values():
        assert panel.iloc[25:,0].isna().all()


def test_future_invariance_and_uniform_missing_masks():
    f=fixture();s,a=price_time_scores(f)
    f['close'].iloc[-1]*=1.5
    updated,updated_age=price_time_scores(f)
    for key,panel in {**s,**a}.items():
        changed=(updated if key in updated else updated_age)[key]
        pd.testing.assert_frame_equal(panel.iloc[:-1],changed.iloc[:-1])
        pd.testing.assert_frame_equal(panel.notna(),s['B'].notna())
