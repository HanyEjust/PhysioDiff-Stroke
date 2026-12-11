"""Uncertainty, selective prediction, head-number sensitivity, ablation, generalisation gap,
synthetic quality and fusion shift, from the arrays saved by run_physio_save.py."""
import json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_recall_curve
P = {'DF-1': 'sv_df1', 'NHANES': 'sv_nh', 'DF-2': 'sv_df2'}


def lg(p):
    p = np.clip(p, 1e-4, 1 - 1e-4); return np.log(p / (1 - p))


def thr_f1(y, p):
    pr, rc, th = precision_recall_curve(y, p); f = 2 * pr * rc / (pr + rc + 1e-12); return th[np.argmax(f[:-1])]


def heads(Zb, yb, Zt, M, seed):
    rng = np.random.default_rng(seed); Pb, Pt = [], []
    for _ in range(M):
        bi = rng.integers(0, len(yb), len(yb)); h = LogisticRegression(C=10.0, max_iter=1000).fit(Zb[bi], yb[bi])
        Pb.append(h.predict_proba(Zb)[:, 1]); Pt.append(h.predict_proba(Zt)[:, 1])
    return np.array(Pb), np.array(Pt)


def ms(x): return [float(np.mean(x)), float(np.std(x, ddof=1))]


OUT = {}
for ds, pre in P.items():
    try:
        S = np.load(pre + '_saved.npy', allow_pickle=True).item()
    except FileNotFoundError:
        continue
    res = {'unc': {k: [] for k in ['u', 'entropy', 'margin']}, 'cov': {c: {'f1': [], 'sens': [], 'auc': [], 'errrate': []} for c in [1.0, 0.9, 0.8]},
           'heads': {M: {'auc_err': [], 'auc': []} for M in [2, 3, 5, 10, 20]}, 'abl': {}, 'gap': [], 'shift': {'pos': [], 'neg': []}}
    abl = {k: {'auc': [], 'prauc': [], 'f1': []} for k in ['XGBoost (no augmentation)', '+ PhysioDiff augmentation',
                                                         '+ generative view, fixed-weight fusion', '+ learnable fusion (full model)',
                                                         'Generative view only', 'Without augmentation (plain XGB + generative view)']}
    for k, s in S.items():
        yb, yt = s['yb'], s['yte']
        sb, st = np.exp(-s['db'] / s['tau']), np.exp(-s['dt'] / s['tau_f'])
        Zb, Zt = np.c_[lg(s['pb']), lg(sb)], np.c_[lg(s['pt']), lg(st)]
        Pb, Pt = heads(Zb, yb, Zt, 5, k)
        pbar, u = Pt.mean(0), Pt.std(0); thr = thr_f1(yb, Pb.mean(0))
        yh = (pbar >= thr).astype(int); err = (yh != yt).astype(int)
        res['unc']['u'].append(roc_auc_score(err, u))
        ent = -(pbar * np.log(pbar + 1e-12) + (1 - pbar) * np.log(1 - pbar + 1e-12))
        res['unc']['entropy'].append(roc_auc_score(err, ent))
        res['unc']['margin'].append(roc_auc_score(err, -np.abs(pbar - thr)))
        ub = Pb.std(0)
        for c in [1.0, 0.9, 0.8]:
            tu = np.quantile(ub, c) if c < 1 else np.inf; keep = u <= tu
            res['cov'][c]['f1'].append(f1_score(yt[keep], yh[keep]))
            res['cov'][c]['sens'].append(yh[keep & (yt == 1)].mean() if (keep & (yt == 1)).any() else np.nan)
            res['cov'][c]['auc'].append(roc_auc_score(yt[keep], pbar[keep]))
            res['cov'][c]['errrate'].append(err[keep].mean())
            res['cov'][c].setdefault('coverage', []).append(keep.mean())
            res['cov'][c].setdefault('pos_deferred', []).append(1 - keep[yt == 1].mean())
            res['cov'][c].setdefault('neg_deferred', []).append(1 - keep[yt == 0].mean())
        for M in [2, 3, 5, 10, 20]:
            b, t = heads(Zb, yb, Zt, M, 1000 + k); pm = t.mean(0); th = thr_f1(yb, b.mean(0))
            e = ((pm >= th).astype(int) != yt).astype(int)
            res['heads'][M]['auc_err'].append(roc_auc_score(e, t.std(0))); res['heads'][M]['auc'].append(roc_auc_score(yt, pm))
        # ablation
        def put(name, pb_, pt_):
            th = thr_f1(yb, pb_)
            abl[name]['auc'].append(roc_auc_score(yt, pt_)); abl[name]['prauc'].append(average_precision_score(yt, pt_))
            abl[name]['f1'].append(f1_score(yt, (pt_ >= th).astype(int)))
        put('XGBoost (no augmentation)', s['pb_plain'], s['pt_plain'])
        put('+ PhysioDiff augmentation', s['pb'], s['pt'])
        sig = lambda z: 1 / (1 + np.exp(-z))
        put('+ generative view, fixed-weight fusion', sig(Zb.mean(1)), sig(Zt.mean(1)))
        put('+ learnable fusion (full model)', Pb.mean(0), pbar)
        hg = LogisticRegression(max_iter=1000).fit(lg(sb)[:, None], yb)
        put('Generative view only', hg.predict_proba(lg(sb)[:, None])[:, 1], hg.predict_proba(lg(st)[:, None])[:, 1])
        Zb2, Zt2 = np.c_[lg(s['pb_plain']), lg(sb)], np.c_[lg(s['pt_plain']), lg(st)]
        b2, t2 = heads(Zb2, yb, Zt2, 5, k)
        put('Without augmentation (plain XGB + generative view)', b2.mean(0), t2.mean(0))
        res['gap'].append([roc_auc_score(yb, Pb.mean(0)), roc_auc_score(yt, pbar)])
        shift = pbar - s['pt']
        res['shift']['pos'] += list(shift[yt == 1]); res['shift']['neg'] += list(shift[yt == 0])
    o = {'unc': {k: ms(np.array(v) * 100) for k, v in res['unc'].items()},
         'cov': {str(c): {m: ms(np.array(v) * 100) for m, v in d.items()} for c, d in res['cov'].items()},
         'heads': {str(M): {m: ms(np.array(v) * 100) for m, v in d.items()} for M, d in res['heads'].items()},
         'abl': {k: {m: ms(np.array(v) * 100) for m, v in d.items()} for k, d in abl.items()},
         'gap': {'inner_val_auc': ms(np.array(res['gap'])[:, 0] * 100), 'test_auc': ms(np.array(res['gap'])[:, 1] * 100)},
         'shift': {'pos_mean': float(np.mean(res['shift']['pos'])), 'neg_mean': float(np.mean(res['shift']['neg'])),
                   'pos_sd': float(np.std(res['shift']['pos'])), 'neg_sd': float(np.std(res['shift']['neg']))}}
    np.save(pre + '_shift.npy', {'pos': np.array(res['shift']['pos']), 'neg': np.array(res['shift']['neg'])})
    q = pd.read_csv(pre + '_quality.csv')
    o['quality'] = {m: {c: ms(g[c].values * (100 if c in ('near_dup', 'coverage', 'violation') else 1)) for c in ['violation', 'mmd', 'corr_div', 'near_dup', 'coverage']}
                    for m, g in q.groupby('mode')}
    o['quality_folds'] = int(q.fold.nunique())
    try:
        o['losslog'] = json.load(open(pre + '_losslog.json'))['inner']
    except Exception:
        o['losslog'] = []
    OUT[ds] = o
    print('==', ds); print(json.dumps({k: v for k, v in o.items() if k not in ('losslog',)}, indent=0)[:3000])
json.dump(OUT, open('results2.json', 'w'), indent=1)
