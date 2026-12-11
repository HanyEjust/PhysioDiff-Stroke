"""Best-effort, leakage-free modelling: row-wise feature engineering (no label used),
inner 5-fold CV tuning, soft-voting ensemble, threshold from inner out-of-fold predictions.
Outer test folds keep the original prevalence. Usage: python best_effort.py DATA.csv DSNAME OUT.csv"""
import sys, warnings, itertools, numpy as np, pandas as pd, xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_recall_curve, recall_score, precision_score
warnings.filterwarnings('ignore')
DATA, DS, OUT = sys.argv[1:4]
d = pd.read_csv(DATA).drop(columns=['id', 'SEQN', 'bmi_category', 'sleep_bedtime'], errors='ignore')
y = d.pop('stroke').values
if DS == 'NHANES':
    comorb = ['diabetes', 'hypertension', 'high_cholesterol', 'congestive_heart_failure', 'coronary_heart_disease',
              'angina', 'heart_attack', 'cancer', 'thyroid_problem', 'liver_condition', 'kidney_disease']
    d['n_comorbid'] = d[comorb].fillna(0).sum(1)
    d['n_cardiac'] = d[['congestive_heart_failure', 'coronary_heart_disease', 'angina', 'heart_attack']].fillna(0).sum(1)
    d['age_x_htn'] = d.age * d.hypertension.fillna(0)
    d['age_x_cardiac'] = d.age * d.n_cardiac
    CONT = ['age', 'bmi', 'weight_kg', 'height_cm', 'sleep_duration_hours', 'n_comorbid', 'n_cardiac', 'age_x_htn', 'age_x_cardiac']
else:
    d['age_x_htn'] = d.age * d.hypertension; d['age_x_hd'] = d.age * d.heart_disease
    d['log_glucose'] = np.log(d.avg_glucose_level); d['high_glucose'] = (d.avg_glucose_level > 140).astype(float)
    d['n_risk'] = d.hypertension + d.heart_disease + d.high_glucose + (d.age > 60)
    CONT = ['age', 'avg_glucose_level', 'bmi', 'age_x_htn', 'age_x_hd', 'log_glucose', 'n_risk']
cat = [c for c in d.columns if d[c].dtype == object or str(d[c].dtype) in ('string', 'str')]
d[cat] = d[cat].fillna('missing')
X = pd.get_dummies(d, columns=cat).astype(float)
CONTI = [X.columns.get_loc(c) for c in CONT]


def prep(A, B):
    med = np.nanmedian(A, 0); A = np.where(np.isnan(A), med, A); B = np.where(np.isnan(B), med, B)
    return A, B


def lr_feats(A, B):
    sp = SplineTransformer(n_knots=5, degree=3).fit(A[:, CONTI])
    A2 = np.hstack([A, sp.transform(A[:, CONTI])]); B2 = np.hstack([B, sp.transform(B[:, CONTI])])
    sc = StandardScaler().fit(A2); return sc.transform(A2), sc.transform(B2)


GRID = [dict(max_depth=md, n_estimators=ne, learning_rate=0.03, min_child_weight=mcw, subsample=0.8, colsample_bytree=0.8)
        for md, ne, mcw in itertools.product([2, 3, 4], [300, 700], [1, 10])]


def fit_predict(A, yA, B, params):
    spw = (yA == 0).sum() / (yA == 1).sum()
    m1 = xgb.XGBClassifier(**params, scale_pos_weight=np.sqrt(spw), eval_metric='logloss', n_jobs=2, verbosity=0).fit(A, yA)
    La, Lb = lr_feats(A, B)
    m2 = LogisticRegression(C=0.1, max_iter=3000, class_weight='balanced').fit(La, yA)
    m3 = RandomForestClassifier(400, min_samples_leaf=20, class_weight='balanced_subsample', n_jobs=2, random_state=0).fit(A, yA)
    from scipy.stats import rankdata
    ps = [m1.predict_proba(B)[:, 1], m2.predict_proba(Lb)[:, 1], m3.predict_proba(B)[:, 1]]
    return ps


rows, res = [], []
Xv = X.values
for k, (tr, te) in enumerate(StratifiedKFold(10, shuffle=True, random_state=42).split(Xv, y), 1):
    Xtr, Xte = prep(Xv[tr], Xv[te]); ytr = y[tr]
    inner = list(StratifiedKFold(5, shuffle=True, random_state=k).split(Xtr, ytr))
    best, bscore = None, -1
    for g in GRID:  # tune XGB on inner PR-AUC
        oof = np.zeros(len(ytr))
        for a, b in inner:
            spw = (ytr[a] == 0).sum() / (ytr[a] == 1).sum()
            m = xgb.XGBClassifier(**g, scale_pos_weight=np.sqrt(spw), eval_metric='logloss', n_jobs=2, verbosity=0).fit(Xtr[a], ytr[a])
            oof[b] = m.predict_proba(Xtr[b])[:, 1]
        s = average_precision_score(ytr, oof)
        if s > bscore: best, bscore = g, s
    oofs = np.zeros((3, len(ytr)))
    for a, b in inner:
        oofs[:, b] = fit_predict(Xtr[a], ytr[a], Xtr[b], best)
    # ensemble weights: rank-normalised average; pick member subset with best inner PR-AUC
    combos = [c for r in (1, 2, 3) for c in itertools.combinations(range(3), r)]
    cs = {c: average_precision_score(ytr, oofs[list(c)].mean(0)) for c in combos}
    cbest = max(cs, key=cs.get)
    pin = oofs[list(cbest)].mean(0)
    pr, rc, th = precision_recall_curve(ytr, pin); thr = th[np.argmax((2 * pr * rc / (pr + rc + 1e-12))[:-1])]
    pt = np.array(fit_predict(Xtr, ytr, Xte, best))[list(cbest)].mean(0)
    yh = (pt >= thr).astype(int)
    res.append([roc_auc_score(y[te], pt), average_precision_score(y[te], pt), f1_score(y[te], yh), recall_score(y[te], yh), precision_score(y[te], yh, zero_division=0)])
    for yi, pi in zip(y[te], pt): rows.append((DS, 'Tuned ensemble (best effort)', k, int(yi), float(pi), float(thr), np.nan))
    print(f'fold {k}: members {cbest} xgb {best["max_depth"]},{best["n_estimators"]},{best["min_child_weight"]} '
          f'AUC {100*res[-1][0]:.1f} PR-AUC {100*res[-1][1]:.1f} F1 {100*res[-1][2]:.1f}', flush=True)
r = np.array(res) * 100
print(DS, 'BEST EFFORT  ' + '  '.join(f'{n} {c.mean():.1f}±{c.std(ddof=1):.1f}' for n, c in zip(['AUC', 'PR-AUC', 'F1', 'Recall', 'Precision'], r.T)))
pd.DataFrame(rows, columns=['dataset', 'method', 'fold', 'y_true', 'p', 'threshold', 'u']).to_csv(OUT, index=False)
