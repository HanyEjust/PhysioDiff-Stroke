import numpy as np, json
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import wilcoxon
out = {}
for ds, pre in [('NHANES', 'lr_nh'), ('DF-1', 'lr_df1')]:
    try: R = np.load(pre + '_lr.npy', allow_pickle=True).item()
    except Exception: continue
    ks = sorted(R); d = {}
    base = np.array([roc_auc_score(R[k]['yte'], R[k]['plain']) for k in ks])
    for c in ['plain', 'pos_only', 'lr_only', 'pos_only_fused', 'lr_fused']:
        a = np.array([roc_auc_score(R[k]['yte'], R[k][c]) for k in ks]); pr = np.array([average_precision_score(R[k]['yte'], R[k][c]) for k in ks])
        diff = a - base; p = wilcoxon(a, base).pvalue if np.any(diff != 0) else 1.0
        d[c] = dict(auc=[a.mean() * 100, a.std(ddof=1) * 100], prauc=[pr.mean() * 100, pr.std(ddof=1) * 100], diff=diff.mean() * 100, wins=int((diff > 0).sum()), p=float(p))
    d['n'] = len(ks); out[ds] = d
    print(ds, len(ks), 'folds')
    for c, v in d.items():
        if c != 'n': print(f"  {c:15s} AUC {v['auc'][0]:5.1f}±{v['auc'][1]:.1f} PR {v['prauc'][0]:5.1f} dAUC {v['diff']:+.2f} wins {v['wins']} p {v['p']:.3f}")
json.dump(out, open('lr_results.json', 'w'), indent=1)
