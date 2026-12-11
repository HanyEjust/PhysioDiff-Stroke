"""
Full experiment on DF-1 (43,400 records) with the paper's comparators and an
implementation of PhysioDiff-Stroke as described in the manuscript.

Protocol (identical for every method):
  * stratified 10-fold outer CV (seed 42); outer test folds are never resampled
  * inside each outer-training set an 80/20 stratified inner split is used to
    choose the decision threshold (max F1) and, for PhysioDiff-Stroke, to fit
    the fusion heads on real out-of-sample predictions
  * resampling / synthetic generation is applied to training data only
  * imputation (BMI median, smoking 'unknown') and scaling are fitted on
    training data only
Writes oof_predictions_df1.csv (dataset,method,fold,y_true,p,threshold,u).
"""
import sys, time, json, warnings
import numpy as np, pandas as pd, torch, torch.nn as nn
import xgboost as xgb, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_curve
from imblearn.over_sampling import SMOTE, BorderlineSMOTE, ADASYN
from imblearn.combine import SMOTEENN
warnings.filterwarnings('ignore')
torch.set_num_threads(2)

DATA = sys.argv[1]; OUT = sys.argv[2]
FOLDS = [int(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else list(range(1, 11))
EPOCHS = int(sys.argv[4]) if len(sys.argv) > 4 else 1500
T = 200; T_R = 40; M_HEADS = 5

DSNAME = sys.argv[5] if len(sys.argv) > 5 else 'DF-1'
raw = pd.read_csv(DATA)
raw = raw.drop(columns=[c for c in ['id', 'SEQN'] if c in raw.columns])
y_all = raw.pop('stroke').values
if DSNAME == 'NHANES':
    raw = raw.drop(columns=['bmi_category', 'sleep_bedtime'])
    CONT = ['age', 'bmi', 'weight_kg', 'height_cm', 'sleep_duration_hours']
    BIN = ['hypertension', 'diabetes', 'high_cholesterol', 'congestive_heart_failure', 'coronary_heart_disease',
           'angina', 'heart_attack', 'cancer', 'thyroid_problem', 'liver_condition', 'kidney_disease']
    CAT = ['gender', 'race', 'education', 'marital_status', 'employment_status', 'smoking_status', 'alcohol_frequency']
    RANGES = {'age': (18, 120), 'bmi': (10, 70), 'weight_kg': (25, 300), 'height_cm': (120, 220), 'sleep_duration_hours': (2, 16)}
    PAIRS = [('bmi', 'weight_kg'), ('hypertension', 'coronary_heart_disease'), ('age', 'bmi')]
else:
    CONT = ['age', 'avg_glucose_level', 'bmi']
    BIN = ['hypertension', 'heart_disease']
    CAT = ['gender', 'ever_married', 'work_type', 'Residence_type', 'smoking_status']
    RANGES = {'age': (0, 120), 'bmi': (10, 70), 'avg_glucose_level': (50, 500)}
    PAIRS = [('bmi', 'avg_glucose_level'), ('hypertension', 'heart_disease'), ('age', 'bmi')]
for c in CAT:
    raw[c] = raw[c].fillna('missing').astype(str)
CAT_LEVELS = {c: sorted(raw[c].unique()) for c in CAT}


def encode(df, med):
    d = df.copy()
    for c in CONT:
        d[c] = d[c].fillna(med[c])
    for c in BIN:
        d[c] = d[c].fillna(0)
    cols = [d[CONT].values.astype(float), d[BIN].values.astype(float)]
    for c in CAT:
        cols.append(np.stack([(d[c] == l).values for l in CAT_LEVELS[c]], 1).astype(float))
    return np.hstack(cols)


GROUPS = []  # one-hot slices
pos = len(CONT) + len(BIN)
for c in CAT:
    GROUPS.append((pos, pos + len(CAT_LEVELS[c]))); pos += len(CAT_LEVELS[c])
D = pos


def xgb_model(spw=1.0):
    return xgb.XGBClassifier(n_estimators=500, max_depth=5, learning_rate=0.05, subsample=0.9,
                             scale_pos_weight=spw, eval_metric='logloss', n_jobs=2, verbosity=0)


def best_thr(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f = 2 * pr * rc / (pr + rc + 1e-12)
    return float(th[np.argmax(f[:-1])])


# ------------------------------------------------------------------ diffusion
def cosine_ab(T):
    s = 0.008; x = np.linspace(0, T, T + 1)
    f = np.cos(((x / T) + s) / (1 + s) * np.pi / 2) ** 2
    ab = f / f[0]
    return torch.tensor(np.clip(ab[1:], 1e-5, 1), dtype=torch.float32)


AB = cosine_ab(T)


class Eps(nn.Module):
    def __init__(self, d, h=256):
        super().__init__()
        self.temb = nn.Sequential(nn.Linear(16, 64), nn.GELU())
        self.inp = nn.Linear(d + 64, h)
        self.blocks = nn.ModuleList([nn.Sequential(nn.BatchNorm1d(h), nn.GELU(), nn.Linear(h, h)) for _ in range(4)])
        self.out = nn.Linear(h, d)

    def forward(self, x, t):
        f = torch.exp(torch.arange(8) * -np.log(1000) / 8)
        a = t.float()[:, None] * f[None]
        h = self.inp(torch.cat([x, self.temb(torch.cat([a.sin(), a.cos()], 1))], 1))
        for b in self.blocks:
            h = h + b(h)
        return self.out(h)


class Diffusion:
    """Gaussian DDPM on standardised encoded minority records.
    mode: 'none' (unconstrained), 'hard' (range loss + filter), 'physio' (hard + soft prior)."""
    def __init__(self, mode, seed):
        self.mode = mode; self.seed = seed

    def fit(self, Xpos):
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        self.sc = StandardScaler().fit(Xpos)
        X = torch.tensor(self.sc.transform(Xpos), dtype=torch.float32)
        self.mu = torch.tensor(self.sc.mean_, dtype=torch.float32)
        self.sd = torch.tensor(self.sc.scale_, dtype=torch.float32)
        # soft prior pairs available in DF-1: BMI-glucose, hypertension-heart disease, age-BMI
        idx = {n: i for i, n in enumerate(CONT + BIN)}
        self.pairs = [(idx[a], idx[b]) for a, b in PAIRS]
        Xr = Xpos
        self.rho = [float(pd.Series(Xr[:, a]).corr(pd.Series(Xr[:, b]), method='spearman')) for a, b in self.pairs]
        self.net = Eps(D); opt = torch.optim.AdamW(self.net.parameters(), 1e-3, weight_decay=1e-4)
        n = len(X)
        for ep in range(EPOCHS):
            perm = torch.randperm(n)
            for i in range(0, n, 256):
                x0 = X[perm[i:i + 256]]
                if len(x0) < 8: continue
                t = torch.randint(0, T, (len(x0),))
                ab = AB[t][:, None]; e = torch.randn_like(x0)
                xt = ab.sqrt() * x0 + (1 - ab).sqrt() * e
                eh = self.net(xt, t)
                loss = ((eh - e) ** 2).mean()
                if self.mode in ('hard', 'physio'):
                    x0h = (xt - (1 - ab).sqrt() * eh) / ab.sqrt()
                    xr = x0h * self.sd + self.mu
                    rl = 0
                    for j, c in enumerate(CONT):
                        lo, hi = RANGES[c]
                        rl = rl + (torch.relu(lo - xr[:, j]) ** 2 + torch.relu(xr[:, j] - hi) ** 2).mean() / (self.sc.scale_[j] ** 2)
                    loss = loss + 1.0 * rl / len(CONT)
                if self.mode == 'physio':
                    x0h = (xt - (1 - ab).sqrt() * eh) / ab.sqrt()
                    sl = 0
                    for (a, b), r in zip(self.pairs, self.rho):
                        u, v = x0h[:, a] - x0h[:, a].mean(), x0h[:, b] - x0h[:, b].mean()
                        pr = (u * v).mean() / (u.std() * v.std() + 1e-6)
                        sl = sl + (pr - r) ** 2
                    loss = loss + 0.5 * sl / len(self.pairs)
                opt.zero_grad(); loss.backward(); opt.step()
        self.net.eval()
        return self

    @torch.no_grad()
    def _sample(self, n):
        x = torch.randn(n, D)
        for t in range(T - 1, -1, -1):
            tt = torch.full((n,), t, dtype=torch.long)
            eh = self.net(x, tt); ab = AB[t]
            abp = AB[t - 1] if t > 0 else torch.tensor(1.0)
            x0 = ((x - (1 - ab).sqrt() * eh) / ab.sqrt()).clamp(-6, 6)
            if t > 0:
                beta = 1 - ab / abp
                mean = (abp.sqrt() * beta / (1 - ab)) * x0 + ((1 - beta).sqrt() * (1 - abp) / (1 - ab)) * x
                var = beta * (1 - abp) / (1 - ab)
                x = mean + var.sqrt() * torch.randn_like(x)
            else:
                x = x0
        xr = self.sc.inverse_transform(x.numpy())
        nb = len(CONT)
        xr[:, nb:nb + len(BIN)] = (xr[:, nb:nb + len(BIN)] > 0.5).astype(float)
        for a, b in GROUPS:
            k = xr[:, a:b].argmax(1); xr[:, a:b] = 0; xr[np.arange(len(xr)), a + k] = 1
        return xr

    def sample(self, n):
        out, tries, viol = [], 0, []
        need = n
        while need > 0 and tries < 6:
            s = self._sample(int(need * 1.3) + 16); tries += 1
            ok = np.ones(len(s), bool)
            for j, c in enumerate(CONT):
                lo, hi = RANGES[c]; ok &= (s[:, j] >= lo) & (s[:, j] <= hi)
            viol.append(1 - ok.mean())
            if self.mode in ('hard', 'physio'):
                s = s[ok]
            out.append(s); need -= len(s)
        self.violation = float(np.mean(viol))
        return np.vstack(out)[:n]

    @torch.no_grad()
    def support(self, X, tau=None, reps=3):
        Z = torch.tensor(self.sc.transform(X), dtype=torch.float32)
        g = torch.Generator().manual_seed(0)
        d = torch.zeros(len(Z))
        tt = torch.full((len(Z),), T_R, dtype=torch.long); ab = AB[T_R]
        for _ in range(reps):
            e = torch.randn(Z.shape, generator=g)
            xt = ab.sqrt() * Z + (1 - ab).sqrt() * e
            x0 = (xt - (1 - ab).sqrt() * self.net(xt, tt)) / ab.sqrt()
            d += ((Z - x0) ** 2).mean(1)
        d = (d / reps).numpy()
        return d


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4); return np.log(p / (1 - p))


# ------------------------------------------------------------------ main loop
rows, info = [], []
skf = StratifiedKFold(10, shuffle=True, random_state=42)
for k, (tr, te) in enumerate(skf.split(raw, y_all), start=1):
    if k not in FOLDS: continue
    t0 = time.time()
    rtr, rte, ytr, yte = raw.iloc[tr], raw.iloc[te], y_all[tr], y_all[te]
    med = {c: rtr[c].median() for c in CONT}
    Xtr, Xte = encode(rtr, med), encode(rte, med)
    ia, ib = train_test_split(np.arange(len(ytr)), test_size=0.2, stratify=ytr, random_state=k)
    Xa, ya, Xb, yb = Xtr[ia], ytr[ia], Xtr[ib], ytr[ib]
    spw = (ytr == 0).sum() / (ytr == 1).sum(); spwa = (ya == 0).sum() / (ya == 1).sum()
    sc_a = StandardScaler().fit(Xa); sc = StandardScaler().fit(Xtr)

    def add(name, p, thr, u=None):
        for yi, pi, ui in zip(yte, p, u if u is not None else [np.nan] * len(p)):
            rows.append((DSNAME, name, k, int(yi), float(pi), thr, ui))

    def run_clf(name, make, scaled=False, resampler=None, weight=False):
        A, ya_, B = (sc_a.transform(Xa), ya, sc_a.transform(Xb)) if scaled else (Xa, ya, Xb)
        if resampler: A, ya_ = resampler().fit_resample(A, ya_)
        m = make(spwa if weight else 1.0).fit(A, ya_)
        thr = best_thr(yb, m.predict_proba(B)[:, 1])
        A, yy = (sc.transform(Xtr), ytr) if scaled else (Xtr, ytr)
        if resampler: A, yy = resampler().fit_resample(A, yy)
        m = make(spw if weight else 1.0).fit(A, yy)
        add(name, m.predict_proba(sc.transform(Xte) if scaled else Xte)[:, 1], thr)

    run_clf('XGBoost', xgb_model)
    run_clf('XGBoost (cost-sensitive)', xgb_model, weight=True)
    run_clf('Logistic regression', lambda w: LogisticRegression(max_iter=2000, class_weight='balanced'), scaled=True)
    run_clf('Random Forest', lambda w: RandomForestClassifier(500, min_samples_leaf=2, n_jobs=2, random_state=0, class_weight='balanced_subsample'))
    run_clf('LightGBM', lambda w: lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=31, is_unbalance=True, verbose=-1, n_jobs=2))
    run_clf('MLP', lambda w: MLPClassifier((64, 32), max_iter=300, early_stopping=True, random_state=0), scaled=True)
    for nm, R in [('SMOTE', lambda: SMOTE(random_state=0)), ('Borderline-SMOTE', lambda: BorderlineSMOTE(random_state=0)),
                  ('ADASYN', lambda: ADASYN(random_state=0)), ('SMOTEENN', lambda: SMOTEENN(random_state=0))]:
        run_clf(nm + ' + XGBoost', xgb_model, resampler=R)
    print(f'fold {k}: baselines done {time.time()-t0:.0f}s', flush=True)

    # diffusion-based augmentation (balance the training set 1:1)
    for mode, name in [('none', 'Unconstrained diffusion + XGBoost'), ('hard', 'Hard-constrained diffusion + XGBoost'),
                       ('physio', 'PhysioDiff augmentation + XGBoost')]:
        dfa = Diffusion(mode, k).fit(Xa[ya == 1])
        A = np.vstack([Xa, dfa.sample((ya == 0).sum() - (ya == 1).sum())]); yA = np.r_[ya, np.ones(len(A) - len(ya))]
        ma = xgb_model().fit(A, yA); pb = ma.predict_proba(Xb)[:, 1]
        thr = best_thr(yb, pb)
        dff = Diffusion(mode, 100 + k).fit(Xtr[ytr == 1])
        F = np.vstack([Xtr, dff.sample((ytr == 0).sum() - (ytr == 1).sum())]); yF = np.r_[ytr, np.ones(len(F) - len(ytr))]
        mf = xgb_model().fit(F, yF); pt = mf.predict_proba(Xte)[:, 1]
        add(name, pt, thr)
        info.append(dict(fold=k, mode=mode, violation_pre_filter=dfa.violation))
        if mode == 'physio':
            # generative-reconstructive view + bootstrap fusion heads (fitted on inner validation)
            da = dfa.support(Xa[ya == 1]); tau = float(np.median(da))
            sb = np.exp(-dfa.support(Xb) / tau)
            dtr = dff.support(Xtr[ytr == 1]); tau_f = float(np.median(dtr))
            st = np.exp(-dff.support(Xte) / tau_f)
            Zb = np.c_[logit(pb), logit(sb)]; Zt = np.c_[logit(pt), logit(st)]
            rng = np.random.default_rng(k); heads = []
            for m in range(M_HEADS):
                bi = rng.integers(0, len(yb), len(yb))
                heads.append(LogisticRegression(C=10.0, max_iter=1000).fit(Zb[bi], yb[bi]))
            Pb = np.stack([h.predict_proba(Zb)[:, 1] for h in heads]); Pt = np.stack([h.predict_proba(Zt)[:, 1] for h in heads])
            thr_f = best_thr(yb, Pb.mean(0))
            add('PhysioDiff-Stroke', Pt.mean(0), thr_f, Pt.std(0))
            # ablations
            hg = LogisticRegression(max_iter=1000).fit(logit(sb)[:, None], yb)
            add('Generative view only', hg.predict_proba(logit(st)[:, None])[:, 1], best_thr(yb, hg.predict_proba(logit(sb)[:, None])[:, 1]))
            pfix_b = 1 / (1 + np.exp(-(0.5 * Zb[:, 0] + 0.5 * Zb[:, 1])))
            pfix_t = 1 / (1 + np.exp(-(0.5 * Zt[:, 0] + 0.5 * Zt[:, 1])))
            add('Fixed-weight fusion', pfix_t, best_thr(yb, pfix_b))
    print(f'fold {k}: all done {time.time()-t0:.0f}s', flush=True)
    pd.DataFrame(rows, columns=['dataset', 'method', 'fold', 'y_true', 'p', 'threshold', 'u']).to_csv(OUT, index=False)
    json.dump(info, open(OUT.replace('.csv', '_info.json'), 'w'))
print('finished')
