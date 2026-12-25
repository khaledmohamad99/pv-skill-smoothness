"""Recomputes the main numbers of the paper from data/test_forecasts.csv.xz, data/filter_forecasts.csv.xz, data/update_forecasts.csv.xz and data/national_hourly.csv.

No weather download and no training is needed. Runs in a few seconds:
    python reproduce_from_dataset.py
Needs numpy, pandas and scipy. Results are printed and saved in reproduced/ as CSV files.
"""
import os, numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'reproduced'); os.makedirs(OUT, exist_ok=True)
F = pd.read_csv(os.path.join(HERE, 'data', 'test_forecasts.csv.xz'), parse_dates=['date'])
G = pd.read_csv(os.path.join(HERE, 'data', 'filter_forecasts.csv.xz'), parse_dates=['date'])
assert (F.duid == G.duid).all() and (F.date == G.date).all() and (F.hour == G.hour).all()
F = pd.concat([F, G.drop(columns=['duid', 'date', 'hour'])], axis=1)
y = F.actual.values
day = (F.date - F.date.min()).dt.days.values
week = day // 7
nW = week.max() + 1
count = np.bincount(week, minlength=nW).astype(float)
DRAWS = np.random.default_rng(0).integers(0, nW, (2000, nW))      # 2,000 resamples of whole weeks


def weekly(name, mask=None):
    """Sum of squared errors of each week."""
    e = (F[name].values - y) ** 2
    return np.bincount(week, e if mask is None else np.where(mask, e, 0), nW)


def nrmse(name, mask=None):
    """nRMSE in % of capacity with its 95% interval."""
    s = weekly(name, mask); c = count if mask is None else np.bincount(week, mask.astype(float), nW)
    b = 100 * np.sqrt(s[DRAWS].sum(1) / c[DRAWS].sum(1))
    return 100 * np.sqrt(s.sum() / c.sum()), *np.percentile(b, [2.5, 97.5])


def reduction(a, b, mask=None):
    """Error reduction of forecast a against forecast b in %, Eq. (16), with its 95% interval."""
    s, r = weekly(a, mask), weekly(b, mask)
    g = 100 * (1 - np.sqrt(s[DRAWS].sum(1) / r[DRAWS].sum(1)))
    return 100 * (1 - np.sqrt(s.sum() / r.sum())), *np.percentile(g, [2.5, 97.5])


def smooth_share(ifs, blurred, aifs, mask=None):
    """Share of the AI advantage that smoothness explains in %, Eq. (10), with its 95% interval."""
    s = [weekly(k, mask) for k in (ifs, blurred, aifs)]
    f = lambda r: 100 * (np.sqrt(r[0]) - np.sqrt(r[1])) / (np.sqrt(r[0]) - np.sqrt(r[2]))
    return f([x.sum() for x in s]), *np.percentile(f([x[DRAWS].sum(1) for x in s]), [2.5, 97.5])


def diebold_mariano(a, b, lag=7):
    """Two-sided p-value on daily mean loss, Newey-West variance."""
    c = np.bincount(day); d = np.bincount(day, (F[a].values - y) ** 2 - (F[b].values - y) ** 2)
    d = (d / np.maximum(c, 1))[c > 0]; n = len(d); u = d - d.mean()
    v = u @ u / n + 2 * sum((1 - l / (lag + 1)) * (u[l:] @ u[:-l]) / n for l in range(1, lag + 1))
    return 2 * stats.t.sf(abs(d.mean() / np.sqrt(v / n)), n - 1)


def farms_won(a, b):
    e = pd.DataFrame(dict(f=F.duid, a=(F[a] - y) ** 2, b=(F[b] - y) ** 2)).groupby('f')[['a', 'b']].mean()
    return f'{int((e.a < e.b).sum())}/{len(e)}'


txt = lambda v, d=1: f'{v[0]:.{d}f} [{v[1]:.{d}f}, {v[2]:.{d}f}]'
print(f'{len(F):,} hours, {F.duid.nunique()} farms, {F.date.min():%d %b %Y} to {F.date.max():%d %b %Y}\n')

# ---- Table 5: weather inputs with the same calibration model
NAMES = {'gfs': 'GFS', 'ifs': 'IFS, one run', 'aifs': 'AIFS, one run (AI)', 'ifs51': 'IFS, mean of 51 runs'}
rows = []
for h, lab in (('d1', '1 day'), ('d2', '2 days')):
    for k, n in NAMES.items():
        c, ai = f'{h}_{k}', f'{h}_aifs'; r = {'horizon': lab, 'weather input': n, 'nRMSE [95% CI]': txt(nrmse(c), 2)}
        if k != 'aifs':
            r.update({'error reduction by AIFS (%)': txt(reduction(ai, c)), 'p, before Holm correction': round(diebold_mariano(ai, c), 4), 'farms where AIFS wins': farms_won(ai, c)})
        rows.append(r)
T5 = pd.DataFrame(rows).fillna('-'); print('Table 5\n', T5.to_string(index=False), '\n'); T5.to_csv(os.path.join(OUT, 'table5.csv'), index=False)

# ---- Table 6: smoothness and residual advantage; Table 7: by season
pre = (F.date < '2026-05-13').values; REF = {'ifs_7x7': '7 x 7 mean', 'ifs_filter': 'learned filter', 'ifs51': 'mean of 51 runs'}; rows = []
for h, lab in (('d1', '1 day'), ('d2', '2 days')):
    for case, p, m in (('whole year, quarterly (original)', 'sun', None), ('1 Dec - 12 May, quarterly', 'sun', pre), ('whole year, adapted (post hoc)', 'adapted', None)):
        a, b = f'{p}_{h}_aifs', f'{p}_{h}_ifs'
        for r, n in REF.items():
            c = f'{p}_{h}_{r}'
            rows.append({'horizon': lab, 'period and calibration': case, 'reference': n, 'IFS control run': round(nrmse(b, m)[0], 2), 'nRMSE of the reference': round(nrmse(c, m)[0], 2), 'AIFS': round(nrmse(a, m)[0], 2),
                         'AIFS against control run (%)': txt(reduction(a, b, m)), 'share recovered (%)': txt(smooth_share(b, c, a, m), 0), 'residual advantage (%)': txt(reduction(a, c, m)), 'p': round(diebold_mariano(a, c), 4) if m is None else '-'})
T6 = pd.DataFrame(rows); print('Table 6\n', T6.to_string(index=False), '\n'); T6.to_csv(os.path.join(OUT, 'table6.csv'), index=False)
month = F.date.dt.month; rows = []
for h, lab in (('d1', '1 day'), ('d2', '2 days')):
    for n, q in (('Dec-Feb', [12, 1, 2]), ('Mar-May', [3, 4, 5]), ('Jun-Aug', [6, 7, 8]), ('Sep-Nov', [9, 10, 11])):
        m = month.isin(q).values; rows.append({'horizon': lab, 'season': n, **{f'against {k}': txt(reduction(f'adapted_{h}_aifs', f'adapted_{h}_{k}', m)) for k in ('ifs', 'ifs_7x7', 'ifs_filter', 'ifs51')}})
T7s = pd.DataFrame(rows); print('Table 7\n', T7s.to_string(index=False), '\n'); T7s.to_csv(os.path.join(OUT, 'table7.csv'), index=False)

# ---- Table 8: forecasting models
F['usual_mean3'] = F[['usual_cnnlstm', 'usual_tide', 'usual_transformer']].mean(axis=1)
MODELS = {'persistence': 'Persistence', 'reference': 'Climatology + persistence', 'physical_linear': 'Physical PV model + linear fit, mean of 51 IFS runs',
          'usual_cnnlstm': 'CNN-LSTM, one IFS run', 'usual_tide': 'TiDE, one IFS run', 'usual_transformer': 'Transformer, one IFS run', 'usual_mean3': 'Average of the three networks, one IFS run', 'usual_crossunet': 'Cross-Unet, one IFS run (Appendix B.8)',
          'ridge': 'Ridge, all sources', 'lightgbm': 'LightGBM, all sources', 'tide': 'TiDE, all sources', 'transformer': 'Transformer, all sources', 'cnnlstm': 'CNN-LSTM, all sources',
          'crossunet': 'Cross-Unet, all sources (Appendix B.8)', 'trustgate': 'Trust-gate network, all sources', 'combined': 'Combined forecast'}
ref = nrmse('reference')[0]; rows = []
for c, n in MODELS.items():
    e = nrmse(c); rows.append({'model': n, 'nRMSE [95% CI]': txt(e, 2), 'nMAE': round(100 * np.abs(F[c] - y).mean(), 2), 'skill (%)': round(100 * (1 - e[0] / ref), 1),
                               'error reduction by the combined forecast (%)': txt(reduction('combined', c)) if c != 'combined' else '-'})
T7 = pd.DataFrame(rows); print('Table 8\n', T7.to_string(index=False), '\n'); T7.to_csv(os.path.join(OUT, 'table8.csv'), index=False)
five = F[['lightgbm', 'tide', 'transformer', 'cnnlstm', 'trustgate']].mean(axis=1)
print('largest difference between the combined forecast and the mean of the five models:', round(float((five - F.combined).abs().max()), 4), '\n')

# ---- Table 9: remedies for the weather-model update; Table B13: negative controls of the version flag (June to November 2026)
U = pd.read_csv(os.path.join(HERE, 'data', 'update_forecasts.csv.xz'), parse_dates=['date']); uw = ((U.date - U.date.min()).dt.days // 7).values; un = uw.max() + 1
draws = np.random.default_rng(0).integers(0, un, (2000, un)); us = {c: np.bincount(uw, (U[c] - U.actual) ** 2, un) for c in U.columns[4:]}; e_ = lambda c: round(100 * np.sqrt(us[c].sum() / len(U)), 2)
def red(a, b): g = 100 * (1 - np.sqrt(us[a][draws].sum(1) / us[b][draws].sum(1))); return 100 * (1 - np.sqrt(us[a].sum() / us[b].sum())), *np.percentile(g, [2.5, 97.5])
rows = [{'weather input': c.split('_')[1], 'retraining': c.split('_', 2)[2], 'nRMSE': e_(c), 'error reduction against quarterly (%)': txt(red(c, 'remedy_' + c.split('_')[1] + '_quarterly')) if not c.endswith('quarterly') else '-'} for c in us if c.startswith('remedy')]
T9r = pd.DataFrame(rows); print('Table 9\n', T9r.to_string(index=False), '\n'); T9r.to_csv(os.path.join(OUT, 'table9.csv'), index=False)
rows = [{'weather model': c.split('_')[1], 'flag': c.split('_', 2)[2], 'nRMSE': e_(c), 'error reduction (%)': txt(red(c, 'control_' + c.split('_')[1] + '_none')) if not c.endswith('none') else '-'} for c in us if c.startswith('control')]
TB13 = pd.DataFrame(rows); print('Negative controls\n', TB13.to_string(index=False), '\n'); TB13.to_csv(os.path.join(OUT, 'tableB13.csv'), index=False)

# ---- Table B16: subsets
S = {'all hours': np.ones(len(F), bool), 'uncurtailed hours': (F.curtailed == 0).values, 'before the update': pre, 'after the update': (F.date >= '2026-05-14').values, **{f'{k} days (by forecast)': (F.sky == k).values for k in ('overcast', 'mixed', 'clear')},
     **{n: month.isin(q).values for n, q in (('Dec-Feb', [12, 1, 2]), ('Mar-May', [3, 4, 5]), ('Jun-Aug', [6, 7, 8]), ('Sep-Nov', [9, 10, 11]))}, **{k: (F.region == k).values for k in ('NSW1', 'QLD1', 'SA1', 'VIC1')}}
TB16 = pd.DataFrame([{'subset': n, 'hours': int(m.sum()), **{c: round(nrmse(c, m)[0], 2) for c in ('sun_d1_ifs', 'sun_d1_ifs_7x7', 'sun_d1_ifs51', 'sun_d1_aifs', 'combined')}, 'AIFS against control run': txt(reduction('sun_d1_aifs', 'sun_d1_ifs', m)),
                      'AIFS against 7 x 7': txt(reduction('sun_d1_aifs', 'sun_d1_ifs_7x7', m)), 'combined against 51 runs': txt(reduction('combined', 'sun_d1_ifs51', m))} for n, m in S.items()])
print('Table B16\n', TB16.to_string(index=False), '\n'); TB16.to_csv(os.path.join(OUT, 'tableB16.csv'), index=False)

# ---- Table 10: national output against the forecast of the grid operator
H = pd.read_csv(os.path.join(HERE, 'data', 'national_hourly.csv'), parse_dates=['hour_start'])
w = ((H.hour_start.dt.normalize() - H.hour_start.dt.normalize().min()).dt.days // 7).values; n = w.max() + 1; I = np.random.default_rng(0).integers(0, n, (2000, n))
sq = {c: np.bincount(w, (H[c] - H.actual_mw) ** 2, n) for c in ('operator_mw', 'operator_corrected_mw', 'this_work_corrected_mw', 'average_mw')}
def national(a, b):
    g = 100 * (1 - np.sqrt(sq[a][I].sum(1) / sq[b][I].sum(1))); return 100 * (1 - np.sqrt(sq[a].sum() / sq[b].sum())), *np.percentile(g, [2.5, 97.5])
rows = []
for c, lab in (('operator_mw', 'Operator, official'), ('operator_corrected_mw', 'Operator, level corrected'), ('this_work_corrected_mw', 'This work, level corrected'), ('average_mw', 'Average of this work and the level-corrected operator forecast')):
    e = H[c] - H.actual_mw
    rows.append({'forecast': lab, 'RMSE (MW)': round(np.sqrt((e ** 2).mean()), 1), 'MAE (MW)': round(e.abs().mean(), 1), 'bias (MW)': round(e.mean(), 1),
                 'reduction against official (%)': txt(national(c, 'operator_mw')) if c != 'operator_mw' else '-', 'reduction against corrected (%)': txt(national(c, 'operator_corrected_mw')) if c in ('this_work_corrected_mw', 'average_mw') else '-'})
T9 = pd.DataFrame(rows); print('Table 10\n', T9.to_string(index=False)); T9.to_csv(os.path.join(OUT, 'table10.csv'), index=False)
