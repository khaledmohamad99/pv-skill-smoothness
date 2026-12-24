"""Refits the calibration model (LightGBM) on the public dataset and repeats the weather comparison of Table 5, one day ahead.

    python train_from_dataset.py path/to/solar_fleet_dataset_v2.csv.gz
Takes about 8 minutes on two cores. The dataset is rounded and holds no farm coordinates and no fixed-frame power,
so errors can differ from Table 5 in the second decimal. The order of the weather models should not change.
Needs numpy, pandas and lightgbm.
"""
import sys, numpy as np, pandas as pd, lightgbm as lgb

X = pd.read_csv(sys.argv[1], parse_dates=['date'])
X['farm'] = X.duid.astype('category').cat.codes; y = X.target.values
LOCAL = ['clearsky_tracker', 'clearsky_fixed', 'hour', 'clearsky_irradiance', 'zenith', 'farm', 'last_day_ratio', 'last_7_days_ratio', 'max_30_days', 'sd_7_days', 'same_hour_1_day_before', 'same_hour_2_days_before']
PAR = dict(n_estimators=300, learning_rate=.04, num_leaves=63, min_child_samples=500, reg_lambda=10, subsample=.7, subsample_freq=1, colsample_bytree=.6, verbose=-1)
FOLDS = [('2025-12-01', '2026-03-01'), ('2026-03-01', '2026-06-01'), ('2026-06-01', '2026-09-01'), ('2026-09-01', '2026-12-01')]
test = (X.date >= '2025-12-01').values
for s, name in {'gfs': 'GFS', 'ifs_single': 'IFS, one run', 'ifs_mean51': 'IFS, mean of 51 runs', 'aifs_single': 'AIFS, one run (AI)'}.items():
    X['day_ratio'] = X.groupby(['farm', 'date'])[f'{s}_clearsky_ratio'].transform('mean')
    cols = LOCAL + ['day_ratio'] + [f'{s}_{v}' for v in ('clearsky_ratio', 'longwave', 'temp_c', 'pv_tracker')]
    p = np.zeros(len(X))
    for a, b in FOLDS:                                   # refit every three months on all earlier days
        tr = (X.date < pd.Timestamp(a) - pd.Timedelta(days=1)).values; k = ((X.date >= a) & (X.date < b)).values
        for seed in range(3):
            p[k] += np.clip(lgb.LGBMRegressor(**PAR, random_state=seed).fit(X.loc[tr, cols], y[tr], categorical_feature=['farm']).predict(X.loc[k, cols]), 0, 1.1) / 3
    print(f'{name:24s} nRMSE {100 * np.sqrt(np.mean((p - y)[test] ** 2)):.2f}% of capacity', flush=True)
