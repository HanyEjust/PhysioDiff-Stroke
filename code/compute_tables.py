"""Compute every result reported in the manuscript from saved out-of-fold predictions.
Writes results.json (all numbers) used by the table/figure/text builders."""
import json, itertools, numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score, recall_score,
                             precision_score, brier_score_loss, balanced_accuracy_score)
from sklearn.linear_model import LogisticRegression

FILES = {'DF-1': ['oof_predictions_df1.csv', 'be_df1.csv'],
         'NHANES': ['oof_nhanes.csv', 'be_nh.csv'],
         'DF-2': ['oof_df2.csv', 'be_df2.csv']}
ORDER = ['Logistic regression', 'Random Forest', 'XGBoost', 'XGBoost (cost-sensitive)', 'LightGBM', 'MLP',
         'SMOTE + XGBoost', 'Borderline-SMOTE + XGBoost', 'ADASYN + XGBoost', 'SMOTEENN + XGBoost',
         'Unconstrained diffusion + XGBoost', 'Hard-constrained diffusion + XGBoost',
         'PhysioDiff augmentation + XGBoost', 'PhysioDiff-Stroke', 'Tuned ensemble (best effort)']
SENS_TARGET = 0.80


def calib(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6); lp = np.log(p / (1 - p))
    slope = LogisticRegression(C=1e6, max_iter=1000).fit(lp[:, None], y).coef_[0][0]
    b = 0.0
    for _ in range(60):
        mu = 1 / (1 + np.exp(-(b + lp))); b += (y - mu).sum() / max((mu * (1 - mu)).sum(), 1e-9)
    return float(slope), float(b)


def screening(d, m):
    """threshold giving 80% sensitivity, estimated from the other nine folds (cross-fitted)"""
    g = d[d.method == m]; out = []
    for k, gf in g.groupby('fold'):
        o = g[g.fold != k]; thr = np.quantile(o.p[o.y_true == 1].values, 1 - SENS_TARGET)
        y = gf.y_true.values; yh = (gf.p.values >= thr).astype(int)
        tp = ((yh == 1) & (y == 1)).sum(); fp = ((yh == 1) & (y == 0)).sum()
        fn = ((yh == 0) & (y == 1)).sum(); tn = ((yh == 0) & (y == 0)).sum()
        out.append(dict(fold=k, sens=tp / (tp + fn), spec=tn / (tn + fp), bacc=(tp / (tp + fn) + tn / (tn + fp)) / 2,
                        ppv=tp / max(tp + fp, 1), npv=tn / max(tn + fn, 1), TP=int(tp), FP=int(fp), FN=int(fn), TN=int(tn)))
    return pd.DataFrame(out)


def fold_metrics(g):
    rows = []
    for k, gf in g.groupby('fold'):
        y, p = gf.y_true.values, gf.p.values; yh = (p >= gf.threshold.values[0]).astype(int)
        rows.append(dict(fold=k, auc=roc_auc_score(y, p), prauc=average_precision_score(y, p),
                         f1=f1_score(y, yh), rec=recall_score(y, yh), prec=precision_score(y, yh, zero_division=0),
                         bacc_f1=balanced_accuracy_score(y, yh), brier=brier_score_loss(y, p)))
    return pd.DataFrame(rows)


def ms(x):
    return [float(np.mean(x)), float(np.std(x, ddof=1))]


R = {}
for ds, files in FILES.items():
    d = pd.concat([pd.read_csv(f) for f in files])
    R[ds] = {'n': int(d[d.method == 'XGBoost'].shape[0]), 'pos': int(d[d.method == 'XGBoost'].y_true.sum()), 'methods': {}}
    per = {}
    for m in ORDER:
        g = d[d.method == m]
        if g.empty: continue
        fm = fold_metrics(g); sc = screening(d, m); per[m] = (fm, sc)
        s, b = calib(g.y_true.values, g.p.values)
        R[ds]['methods'][m] = dict(
            auc=ms(fm.auc * 100), prauc=ms(fm.prauc * 100), f1=ms(fm.f1 * 100), rec=ms(fm.rec * 100), prec=ms(fm.prec * 100),
            brier=float(brier_score_loss(g.y_true, g.p)), cal_slope=s, cal_int=b,
            sens=ms(sc.sens * 100), spec=ms(sc.spec * 100), bacc=ms(sc.bacc * 100), ppv=ms(sc.ppv * 100), npv=ms(sc.npv * 100),
            conf=dict(TP=int(sc.TP.sum()), FP=int(sc.FP.sum()), FN=int(sc.FN.sum()), TN=int(sc.TN.sum())))
    prev = R[ds]['pos'] / R[ds]['n']; R[ds]['prev'] = prev; R[ds]['brier_null'] = prev * (1 - prev)
    # paired tests on fold AUC: PhysioDiff-Stroke and tuned ensemble vs comparators
    tests = []
    for ref, comps in [('PhysioDiff-Stroke', ['XGBoost', 'SMOTEENN + XGBoost', 'Unconstrained diffusion + XGBoost']),
                       ('Tuned ensemble (best effort)', ['Logistic regression', 'XGBoost', 'SMOTEENN + XGBoost'])]:
        for c in comps:
            a = per[ref][0].set_index('fold').auc; b = per[c][0].set_index('fold').auc
            diff = ((a - b) * 100).values; n = len(diff)
            t = diff.mean() / (diff.std(ddof=1) / np.sqrt(n)); pt = 2 * stats.t.sf(abs(t), n - 1)
            pw = stats.wilcoxon(diff, method='exact').pvalue
            hw = stats.t.ppf(.975, n - 1) * diff.std(ddof=1) / np.sqrt(n)
            tests.append(dict(ref=ref, comp=c, diff=float(diff.mean()), lo=float(diff.mean() - hw), hi=float(diff.mean() + hw),
                              dz=float(diff.mean() / diff.std(ddof=1)), p_t=float(pt), p_w=float(pw), wins=int((diff > 0).sum())))
    pts = sorted(range(len(tests)), key=lambda i: tests[i]['p_w']); run = 0; m_ = len(tests)
    for r, i in enumerate(pts):
        run = max(run, min(1, (m_ - r) * tests[i]['p_w'])); tests[i]['p_w_holm'] = run
    R[ds]['tests'] = tests
    # decision curve
    pts_grid = [0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20]
    dca = {'treat_all': [prev - (1 - prev) * p / (1 - p) for p in pts_grid], 'pt': pts_grid}
    for m in ['Logistic regression', 'XGBoost', 'SMOTEENN + XGBoost', 'PhysioDiff-Stroke', 'Tuned ensemble (best effort)']:
        g = d[d.method == m]; y = g.y_true.values; p = g.p.values; nb = []
        for pt in pts_grid:
            yh = p >= pt; nb.append(float(((yh & (y == 1)).sum() - (yh & (y == 0)).sum() * pt / (1 - pt)) / len(y)))
        dca[m] = nb
    R[ds]['dca'] = dca
json.dump(R, open('results.json', 'w'), indent=1)
for ds in R:
    print('==', ds, R[ds]['n'], R[ds]['pos'], f"{100*R[ds]['prev']:.2f}%")
    for m, v in R[ds]['methods'].items():
        print(f"  {m:38s} AUC {v['auc'][0]:.1f} PR {v['prauc'][0]:.1f} sens {v['sens'][0]:.1f} spec {v['spec'][0]:.1f} bacc {v['bacc'][0]:.1f} ppv {v['ppv'][0]:.1f} npv {v['npv'][0]:.1f} F1 {v['f1'][0]:.1f} Brier {v['brier']:.4f} slope {v['cal_slope']:.2f}")
    for t in R[ds]['tests']:
        print(f"  {t['ref'][:12]} vs {t['comp']:34s} dAUC {t['diff']:+.2f} [{t['lo']:+.2f},{t['hi']:+.2f}] wins {t['wins']}/10 pW {t['p_w']:.4f} holm {t['p_w_holm']:.4f}")
