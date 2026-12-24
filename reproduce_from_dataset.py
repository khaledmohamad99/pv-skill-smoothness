"""Recomputes the main numbers of the paper from data/test_forecasts.csv.xz and data/national_hourly.csv.

No weather download and no training is needed. Runs in a few seconds:
    python reproduce_from_dataset.py
Needs numpy, pandas and scipy. Results are printed and saved in reproduced/ as CSV files.
"""
import os, numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'reproduced'); os.makedirs(OUT, exist_ok=True)
F = pd.read_csv(os.path.join(HERE, 'data', 'test_forecasts.csv.xz'), parse_dates=['date'])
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

# ---- Table 6: smoothness share of the AI advantage
late = (F.date >= '2026-06-01').values; rows = []
for h, lab in (('d1', '1 day'), ('d2', '2 days')):
    for case, pre, m in (('Whole year, quarterly', 'sun', None), ('Whole year, adapted', 'adapted', None), ('Dec - May, quarterly', 'sun', ~late), ('Jun - Nov, quarterly', 'sun', late), ('Jun - Nov, adapted', 'adapted', late)):
        k = {n: f'{pre}_{h}_{n}' for n in ('ifs', 'ifs_7x7', 'ifs51', 'aifs')}
        rows.append({'horizon': lab, 'period and calibration': case, **{n: round(nrmse(c, m)[0], 2) for n, c in k.items()},
                     'AIFS against one run (%)': txt(reduction(k['aifs'], k['ifs'], m)), 'AIFS against blurred run (%)': txt(reduction(k['aifs'], k['ifs_7x7'], m)),
                     'smoothness share (%)': txt(smooth_share(k['ifs'], k['ifs_7x7'], k['aifs'], m), 0) if case != 'Jun - Nov, quarterly' else '-'})
T6 = pd.DataFrame(rows); print('Table 6\n', T6.to_string(index=False), '\n'); T6.to_csv(os.path.join(OUT, 'table6.csv'), index=False)

# ---- Table 7: forecasting models
MODELS = {'persistence': 'Persistence', 'reference': 'Climatology + persistence', 'physical_linear': 'Physical PV model + linear fit',
          'usual_cnnlstm': 'CNN-LSTM, one IFS run', 'usual_tide': 'TiDE, one IFS run', 'usual_transformer': 'Transformer, one IFS run', 'usual_crossunet': 'Cross-Unet, one IFS run',
          'ridge': 'Ridge, all sources', 'lightgbm': 'LightGBM, all sources', 'tide': 'TiDE, all sources', 'transformer': 'Transformer, all sources', 'cnnlstm': 'CNN-LSTM, all sources',
          'crossunet': 'Cross-Unet, all sources', 'trustgate': 'Trust-gate network, all sources', 'combined': 'Combined forecast'}
ref = nrmse('reference')[0]; rows = []
for c, n in MODELS.items():
    e = nrmse(c); rows.append({'model': n, 'nRMSE [95% CI]': txt(e, 2), 'nMAE': round(100 * np.abs(F[c] - y).mean(), 2), 'skill (%)': round(100 * (1 - e[0] / ref), 1),
                               'error reduction by the combined forecast (%)': txt(reduction('combined', c)) if c != 'combined' else '-'})
T7 = pd.DataFrame(rows); print('Table 7\n', T7.to_string(index=False), '\n'); T7.to_csv(os.path.join(OUT, 'table7.csv'), index=False)
five = F[['lightgbm', 'tide', 'transformer', 'cnnlstm', 'trustgate']].mean(axis=1)
print('largest difference between the combined forecast and the mean of the five models:', round(float((five - F.combined).abs().max()), 4), '\n')

# ---- Table 9: national output against the forecast of the grid operator
H = pd.read_csv(os.path.join(HERE, 'data', 'national_hourly.csv'), parse_dates=['hour_start'])
w = ((H.hour_start.dt.normalize() - H.hour_start.dt.normalize().min()).dt.days // 7).values; n = w.max() + 1; I = np.random.default_rng(0).integers(0, n, (2000, n))
sq = {c: np.bincount(w, (H[c] - H.actual_mw) ** 2, n) for c in ('operator_mw', 'operator_corrected_mw', 'this_work_corrected_mw', 'average_mw')}
def national(a, b):
    g = 100 * (1 - np.sqrt(sq[a][I].sum(1) / sq[b][I].sum(1))); return 100 * (1 - np.sqrt(sq[a].sum() / sq[b].sum())), *np.percentile(g, [2.5, 97.5])
rows = []
for c, lab in (('operator_mw', 'Operator, official'), ('operator_corrected_mw', 'Operator, level corrected'), ('this_work_corrected_mw', 'This work'), ('average_mw', 'This work + operator, averaged')):
    e = H[c] - H.actual_mw
    rows.append({'forecast': lab, 'RMSE (MW)': round(np.sqrt((e ** 2).mean()), 1), 'MAE (MW)': round(e.abs().mean(), 1), 'bias (MW)': round(e.mean(), 1),
                 'reduction against official (%)': txt(national(c, 'operator_mw')) if c != 'operator_mw' else '-', 'reduction against corrected (%)': txt(national(c, 'operator_corrected_mw')) if c in ('this_work_corrected_mw', 'average_mw') else '-'})
T9 = pd.DataFrame(rows); print('Table 9\n', T9.to_string(index=False)); T9.to_csv(os.path.join(OUT, 'table9.csv'), index=False)
