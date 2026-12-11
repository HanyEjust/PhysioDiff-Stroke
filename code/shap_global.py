import json, numpy as np, pandas as pd, xgboost as xgb, shap
from sklearn.model_selection import StratifiedKFold
import os
DATA = os.environ.get('PHYSIO_DATA', '../data')   # folder holding DF1.csv, DF2.csv, NHANES.csv
CFG = {'DF-1': os.path.join(DATA, 'DF1.csv'), 'NHANES': os.path.join(DATA, 'NHANES.csv'), 'DF-2': os.path.join(DATA, 'DF2.csv')}
NICE = {'age': 'Age', 'avg_glucose_level': 'Avg. glucose', 'bmi': 'BMI', 'hypertension': 'Hypertension', 'heart_disease': 'Heart disease',
        'gender': 'Gender', 'ever_married': 'Ever married', 'work_type': 'Work type', 'Residence_type': 'Residence type',
        'smoking_status': 'Smoking status', 'weight_kg': 'Weight', 'height_cm': 'Height', 'race': 'Race/ethnicity',
        'education': 'Education', 'marital_status': 'Marital status', 'employment_status': 'Employment', 'diabetes': 'Diabetes',
        'high_cholesterol': 'High cholesterol (self-rep.)', 'congestive_heart_failure': 'Congestive heart failure',
        'coronary_heart_disease': 'Coronary heart disease', 'angina': 'Angina', 'heart_attack': 'Heart attack', 'cancer': 'Cancer',
        'thyroid_problem': 'Thyroid problem', 'liver_condition': 'Liver condition', 'kidney_disease': 'Kidney disease',
        'sleep_duration_hours': 'Sleep duration', 'alcohol_frequency': 'Alcohol frequency'}
out = {}
for ds, f in CFG.items():
    d = pd.read_csv(f).drop(columns=['id', 'SEQN', 'bmi_category', 'sleep_bedtime'], errors='ignore')
    y = d.pop('stroke').values
    cat = [c for c in d.columns if not pd.api.types.is_numeric_dtype(d[c])]
    d[cat] = d[cat].fillna('missing')
    X = pd.get_dummies(d, columns=cat, prefix_sep='=').astype(float)
    owner = [c.split('=')[0] for c in X.columns]
    tot = np.zeros(X.shape[1]); n = 0
    for tr, te in StratifiedKFold(10, shuffle=True, random_state=42).split(X, y):
        Xtr = X.iloc[tr].fillna(X.iloc[tr].median()); Xte = X.iloc[te].fillna(X.iloc[tr].median())
        m = xgb.XGBClassifier(n_estimators=500, max_depth=5, learning_rate=0.05, subsample=0.9, eval_metric='logloss', n_jobs=2, verbosity=0).fit(Xtr, y[tr])
        rng_s=np.random.default_rng(0); ii=rng_s.choice(len(Xte),min(1500,len(Xte)),replace=False); Xte=Xte.iloc[ii]; sv = shap.TreeExplainer(m).shap_values(Xte)
        tot += np.abs(sv).sum(0); n += len(te)
    imp = pd.Series(tot / n, index=X.columns)
    grouped = imp.groupby(owner).sum().sort_values(ascending=False)
    out[ds] = {'grouped': {NICE.get(k, k): float(v) for k, v in grouped.items()},
               'indicator': {k: float(v) for k, v in imp.sort_values(ascending=False).head(12).items()}}
    print(ds, [(NICE.get(k, k), round(v, 3)) for k, v in grouped.head(8).items()])
json.dump(out, open('shap.json', 'w'), indent=1)
