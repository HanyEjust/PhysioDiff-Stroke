"""Net benefit (decision-curve analysis) of every method at low threshold probabilities,
computed from the pooled out-of-fold predictions. Writes net_benefit_all_methods.csv.
Run from the results/ folder:  python ../code/net_benefit.py"""
import pandas as pd, numpy as np
FILES = {'DF-1': ['oof_predictions_df1.csv', 'be_df1.csv'], 'NHANES': ['oof_nhanes.csv', 'be_nh.csv'], 'DF-2': ['oof_df2.csv', 'be_df2.csv']}
TH = [0.01, 0.02, 0.03, 0.05]
rows = []
for ds, (oof, be) in FILES.items():
    d = pd.read_csv(oof); b = pd.read_csv(be); b['method'] = 'Tuned ensemble'
    d = pd.concat([d, b[d.columns.intersection(b.columns)]], ignore_index=True)
    prev = d[d.method == 'XGBoost'].y_true.mean()
    rows.append(dict(dataset=ds, method='Treat all', **{f'NB_{t}': 100 * (prev - (1 - prev) * t / (1 - t)) for t in TH}))
    for m, g in d.groupby('method', sort=False):
        y = g.y_true.values; p = g.p.values; n = len(y); r = {}
        for t in TH:
            k = p >= t; r[f'NB_{t}'] = 100 * ((k & (y == 1)).sum() / n - (k & (y == 0)).sum() / n * t / (1 - t))
        rows.append(dict(dataset=ds, method=m, **r))
pd.DataFrame(rows).round(4).to_csv('net_benefit_all_methods.csv', index=False)
print('written net_benefit_all_methods.csv')
