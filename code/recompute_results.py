"""
recompute_results.py
Recompute every number in the PhysioDiff-Stroke results tables from
out-of-fold predictions, so that all tables come from one source.

Input: one CSV (or several, concatenated) with one row per test
observation per method per outer fold:

    dataset,method,fold,y_true,p
    DF-1,XGBoost,1,0,0.031
    DF-1,PhysioDiff-Stroke,1,1,0.912
    ...

Optional columns:
    threshold   decision threshold chosen on validation data for that
                fold (default 0.5 if absent)
    u           fusion-head disagreement (PhysioDiff-Stroke only)

The outer test folds must be the ORIGINAL, un-resampled data
(same prevalence as the full dataset). The script checks this.

Usage:
    python recompute_results.py oof_predictions.csv  [--ref PhysioDiff-Stroke]
Writes results_summary.txt next to the input.
"""
import sys, itertools, math
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (f1_score, recall_score, precision_score,
                             average_precision_score, roc_auc_score,
                             accuracy_score, brier_score_loss)
from sklearn.linear_model import LogisticRegression

REF = 'PhysioDiff-Stroke'
COMPARATORS = ['XGBoost', 'SMOTEENN + XGBoost', 'TabDDPM + XGBoost']
EXPECTED_PREV = {'DF-1': 783 / 43400, 'DF-2': 248 / 4981, 'NHANES': 280 / 6053}


def fold_metrics(g):
    y, p = g.y_true.values, g.p.values
    thr = g.threshold.values[0] if 'threshold' in g else 0.5
    yhat = (p >= thr).astype(int)
    tn = int(((yhat == 0) & (y == 0)).sum()); fp = int(((yhat == 1) & (y == 0)).sum())
    fn = int(((yhat == 0) & (y == 1)).sum()); tp = int(((yhat == 1) & (y == 1)).sum())
    return pd.Series(dict(
        n=len(y), prev=y.mean(), TP=tp, FP=fp, FN=fn, TN=tn,
        recall=100 * recall_score(y, yhat, zero_division=0),
        precision=100 * precision_score(y, yhat, zero_division=0),
        f1=100 * f1_score(y, yhat, zero_division=0),
        specificity=100 * tn / max(tn + fp, 1),
        accuracy=100 * accuracy_score(y, yhat),
        pr_auc=100 * average_precision_score(y, p),
        roc_auc=100 * roc_auc_score(y, p),
        brier=brier_score_loss(y, p)))


def calibration(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p)).reshape(-1, 1)
    slope = LogisticRegression(C=1e6).fit(lp, y).coef_[0][0]
    # intercept with slope fixed at 1 (calibration-in-the-large)
    off = lp.ravel()
    b = 0.0
    for _ in range(50):
        mu = 1 / (1 + np.exp(-(b + off)))
        b += (y - mu).sum() / max((mu * (1 - mu)).sum(), 1e-9)
    return slope, b


def net_benefit(y, p, pt):
    n = len(y); yhat = p >= pt
    tp = (yhat & (y == 1)).sum(); fp = (yhat & (y == 0)).sum()
    return tp / n - fp / n * pt / (1 - pt)


def main(path):
    df = pd.read_csv(path)
    out = []
    w = out.append

    # 1. test folds must keep the original prevalence
    w('== 1. Prevalence of outer-test folds (must match the full dataset)')
    for d, g in df[df.method == REF].groupby('dataset'):
        prev = g.y_true.mean()
        exp = EXPECTED_PREV.get(d)
        flag = '' if exp is None or abs(prev - exp) < 0.005 else '  <-- TEST SET IS RESAMPLED: results invalid'
        w(f'{d}: n={len(g)}  prevalence={100*prev:.2f}%  expected={100*exp:.2f}%{flag}')

    # 2. per-fold metrics, mean +- SD (Tables main_performance, confusion, accuracy)
    per = df.groupby(['dataset', 'method', 'fold']).apply(fold_metrics).reset_index()
    w('\n== 2. Mean +- SD over outer folds')
    cols = ['recall', 'precision', 'f1', 'pr_auc', 'roc_auc', 'specificity', 'accuracy', 'brier']
    for (d, m), g in per.groupby(['dataset', 'method']):
        w(f'{d:7} {m:28} ' + '  '.join(f'{c}={g[c].mean():.2f}+-{g[c].std(ddof=1):.2f}' for c in cols))

    # 3. pooled confusion matrix (Table confusion_metrics)
    w('\n== 3. Pooled out-of-fold confusion matrix')
    for (d, m), g in per.groupby(['dataset', 'method']):
        TP, FP, FN, TN = g.TP.sum(), g.FP.sum(), g.FN.sum(), g.TN.sum()
        w(f'{d:7} {m:28} TP={TP} FP={FP} FN={FN} TN={TN}  sens={100*TP/(TP+FN):.2f} '
          f'spec={100*TN/(TN+FP):.2f} FNR={100*FN/(TP+FN):.2f} FPR={100*FP/(TN+FP):.2f} '
          f'PPV={100*TP/max(TP+FP,1):.2f}')

    # 4. calibration (Table calibration_results) - per dataset
    w('\n== 4. Calibration (pooled out-of-fold), null-model Brier = prev*(1-prev)')
    for (d, m), g in df.groupby(['dataset', 'method']):
        y, p = g.y_true.values, g.p.values
        s, b = calibration(y, p)
        w(f'{d:7} {m:28} Brier={brier_score_loss(y,p):.4f} (null {y.mean()*(1-y.mean()):.4f})  slope={s:.2f}  intercept={b:.2f}')

    # 5. paired tests (Table statistical_validation)
    w('\n== 5. Paired comparisons of fold-level F1 (n folds), Bonferroni m = number of comparisons')
    rows = []
    for d, g in per.groupby('dataset'):
        ref = g[g.method == REF].set_index('fold').f1
        for c in COMPARATORS:
            other = g[g.method == c].set_index('fold').f1
            if other.empty:
                continue
            diff = (ref - other).dropna().values
            n = len(diff)
            mean, sd = diff.mean(), diff.std(ddof=1)
            t = mean / (sd / math.sqrt(n))
            p_t = 2 * stats.t.sf(abs(t), n - 1)
            p_w = stats.wilcoxon(diff, alternative='two-sided', method='exact').pvalue
            hw = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
            rows.append([d, c, mean, sd, mean / sd, mean - hw, mean + hw, p_t, p_w])
    m = len(rows)
    order = np.argsort([r[7] for r in rows])
    holm = [None] * m
    run = 0
    for k, i in enumerate(order):
        run = max(run, min(1, (m - k) * rows[i][7])); holm[i] = run
    for i, r in enumerate(rows):
        d, c, mean, sd, dz, lo, hi, p_t, p_w = r
        w(f'{d:7} {c:22} dF1=+{mean:.2f} sd_diff={sd:.2f} dz={dz:.2f} 95%CI=[{lo:.2f},{hi:.2f}] '
          f'p_t={p_t:.5f} p_t_Bonf={min(1,m*p_t):.4f} p_t_Holm={holm[i]:.4f} p_W_exact={p_w:.4f} p_W_Bonf={min(1,m*p_w):.4f}')

    # 6. selective prediction (Table coverage_results)
    if 'u' in df.columns:
        w('\n== 6. F1 at 90% coverage (deferring the most uncertain 10% per fold)')
        for d, g in df[df.method == REF].groupby('dataset'):
            f_full, f_90 = [], []
            for _, gf in g.groupby('fold'):
                thr = gf.threshold.values[0] if 'threshold' in gf else 0.5
                f_full.append(f1_score(gf.y_true, gf.p >= thr) * 100)
                keep = gf.u <= gf.u.quantile(0.90)
                f_90.append(f1_score(gf.y_true[keep], gf.p[keep] >= thr) * 100)
            w(f'{d}: F1 100%={np.mean(f_full):.2f}  F1 90%={np.mean(f_90):.2f}  delta={np.mean(f_90)-np.mean(f_full):+.2f}')
        w('   (paper: the tau_u threshold should come from validation data; this uses the test quantile only as a check)')

    # 7. decision curve values (Figure decision_curve, Table dca_intervals)
    w('\n== 7. Net benefit at selected thresholds (pooled out-of-fold)')
    pts = [0.05, 0.10, 0.20, 0.30, 0.40]
    for d, g in df.groupby('dataset'):
        y = g[g.method == REF].y_true.values
        prev = y.mean()
        w(f'{d}: treat-all ' + ' '.join(f'{pt:.2f}:{prev-(1-prev)*pt/(1-pt):+.4f}' for pt in pts))
        for mth, gm in g.groupby('method'):
            w(f'   {mth:28} ' + ' '.join(f'{pt:.2f}:{net_benefit(gm.y_true.values, gm.p.values, pt):+.4f}' for pt in pts))

    txt = '\n'.join(out)
    dest = path.rsplit('.', 1)[0] + '_results_summary.txt'
    open(dest, 'w').write(txt)
    print(txt)
    print('\nwritten to', dest)


if __name__ == '__main__':
    if '--ref' in sys.argv:
        REF = sys.argv[sys.argv.index('--ref') + 1]
    main(sys.argv[1])
