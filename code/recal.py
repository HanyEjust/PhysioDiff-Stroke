import pandas as pd, numpy as np, json
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
def calib(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6); lp = np.log(p / (1 - p))
    slope = LogisticRegression(C=1e6, max_iter=1000).fit(lp[:, None], y).coef_[0][0]
    b = 0.0
    for _ in range(60):
        mu = 1 / (1 + np.exp(-(b + lp))); b += (y - mu).sum() / max((mu * (1 - mu)).sum(), 1e-9)
    return float(slope), float(b)
lg=lambda p: np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6))).reshape(-1,1)
FILES={'DF-1':['oof_predictions_df1.csv','be_df1.csv'],'NHANES':['oof_nhanes.csv','be_nh.csv']}
out={}
for ds,fs in FILES.items():
    d=pd.concat([pd.read_csv(f) for f in fs]); out[ds]={}
    for meth in ['XGBoost','Logistic regression','PhysioDiff-Stroke','Tuned ensemble (best effort)','PhysioDiff augmentation + XGBoost','SMOTEENN + XGBoost']:
        s=d[d.method==meth].reset_index(drop=True)
        if len(s)==0: continue
        res={}
        for mode in ['raw','platt','isotonic']:
            pc=np.zeros(len(s))
            for k in s.fold.unique():
                tr=s[s.fold!=k]; te=(s.fold==k).values
                if mode=='raw': pc[te]=s.p[te].values
                elif mode=='platt':
                    m=LogisticRegression(C=1e6,max_iter=1000).fit(lg(tr.p.values),tr.y_true.values)
                    pc[te]=m.predict_proba(lg(s.p[te].values))[:,1]
                else:
                    m=IsotonicRegression(out_of_bounds='clip',y_min=1e-4,y_max=1-1e-4).fit(tr.p.values,tr.y_true.values)
                    pc[te]=m.predict(s.p[te].values)
            sl,it=calib(s.y_true.values,pc)
            res[mode]=dict(brier=float(brier_score_loss(s.y_true,pc)),slope=sl,intercept=it,auc=float(roc_auc_score(s.y_true,pc)))
        out[ds][meth]=res
        print(ds,meth,{k:{a:round(b,4) for a,b in v.items()} for k,v in res.items()})
json.dump(out,open('recal_results.json','w'),indent=1)
