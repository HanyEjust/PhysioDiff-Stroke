import numpy as np, json, sys
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
out = {}
for ds, pre in [('NHANES', 'rt_nh'), ('DF-1', 'rt_df1')]:
    try: R = np.load(pre + '_ratio.npy', allow_pickle=True).item()
    except Exception: continue
    ks = sorted(R); cfgs = [c for c in R[ks[0]] if c not in ('yte', 'pool_hard_share')]
    d = {}
    base = np.array([roc_auc_score(R[k]['yte'], R[k]['plain']) for k in ks])
    yy = np.concatenate([R[k]['yte'] for k in ks])
    for c in cfgs:
        a = np.array([roc_auc_score(R[k]['yte'], R[k][c]) for k in ks])
        pr = np.array([average_precision_score(R[k]['yte'], R[k][c]) for k in ks])
        p = np.concatenate([R[k][c] for k in ks])
        lg = np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
        sl = LogisticRegression(C=1e6, max_iter=2000).fit(lg[:, None], yy).coef_[0, 0]
        # specificity at 80% sensitivity (threshold from the other folds' pooled predictions)
        sp = []
        for k in ks:
            oth = np.concatenate([R[j][c][R[j]['yte'] == 1] for j in ks if j != k])
            th = np.quantile(oth, 0.2); y = R[k]['yte']; sp.append(((R[k][c] < th) & (y == 0)).sum() / (y == 0).sum())
        diff = a - base
        pw = wilcoxon(a, base).pvalue if c != 'plain' and np.any(diff != 0) else 1.0
        d[c] = dict(auc=[a.mean() * 100, a.std(ddof=1) * 100], prauc=[pr.mean() * 100, pr.std(ddof=1) * 100], brier=float(brier_score_loss(yy, p)),
                    slope=float(sl), spec80=float(np.mean(sp) * 100), diff=float(diff.mean() * 100), wins=int((diff > 0).sum()), p=float(pw))
    d['hard_share'] = float(np.mean([R[k]['pool_hard_share'] for k in ks])) * 100
    out[ds] = d
    print(ds, 'n folds', len(ks), 'share of synthetic pool missed by baseline: %.1f%%' % d['hard_share'])
    for c in cfgs:
        v = d[c]; print(f"  {c:12s} AUC {v['auc'][0]:5.1f}±{v['auc'][1]:.1f} PR {v['prauc'][0]:5.1f} spec80 {v['spec80']:5.1f} brier {v['brier']:.4f} slope {v['slope']:.2f} dAUC {v['diff']:+.2f} wins {v['wins']} p {v['p']:.3f}")
json.dump(out, open('ratio_results.json', 'w'), indent=1)
