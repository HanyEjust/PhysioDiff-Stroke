"""All result figures, drawn only from saved out-of-fold predictions / computed results."""
import json, sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, auc as _auc
from sklearn.calibration import calibration_curve
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.linewidth': .8, 'axes.titlesize': 9, 'axes.titleweight': 'bold'})
OUT = sys.argv[1]; SETS = sys.argv[2].split(',')  # e.g. DF-1,NHANES  or DF-2
TAG = sys.argv[3] if len(sys.argv) > 3 else ''
FILES = {'DF-1': ['oof_predictions_df1.csv', 'be_df1.csv'], 'NHANES': ['oof_nhanes.csv', 'be_nh.csv'], 'DF-2': ['oof_df2.csv', 'be_df2.csv']}
R = json.load(open('results.json'))
SH = json.load(open('shap.json'))
M = {'Logistic regression': ('#7f7f7f', '-'), 'XGBoost': ('#1f77b4', '-'), 'SMOTEENN + XGBoost': ('#d62728', '-'),
     'Unconstrained diffusion + XGBoost': ('#9467bd', '--'), 'PhysioDiff-Stroke': ('#2ca02c', '-'),
     'Tuned ensemble (best effort)': ('#ff7f0e', '-')}
LAB = {'Tuned ensemble (best effort)': 'Tuned ensemble'}
D = {ds: pd.concat([pd.read_csv(f) for f in FILES[ds]]) for ds in SETS}
letters = 'abcdefgh'
n = len(SETS)


def legend_below(fig, handles, ncol=6):
    fig.legend(handles=handles, loc='lower center', ncol=ncol, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.02))


def box(ax):
    ax.grid(color='#e6e6e6', lw=.5); ax.set_axisbelow(True)


# ---- ROC / PR
fig, axs = plt.subplots(2, n, figsize=(3.3 * n, 6.0), squeeze=False)
for j, ds in enumerate(SETS):
    d = D[ds]
    for m, (c, ls) in M.items():
        g = d[d.method == m]
        fpr, tpr, _ = roc_curve(g.y_true, g.p); pr, rc, _ = precision_recall_curve(g.y_true, g.p)
        lw = 2 if m == 'PhysioDiff-Stroke' else 1.3
        axs[0, j].plot(fpr, tpr, c=c, ls=ls, lw=lw, label=f"{R[ds]['methods'][m]['auc'][0]:.1f}")
        axs[1, j].plot(rc, pr, c=c, ls=ls, lw=lw, label=f"{R[ds]['methods'][m]['prauc'][0]:.1f}")
    axs[0, j].plot([0, 1], [0, 1], c='k', lw=.6, ls=':')
    axs[1, j].axhline(R[ds]['prev'], c='k', lw=.6, ls=':')
    axs[0, j].set(xlabel='False positive rate', ylabel='True positive rate', title=f'({letters[j]}) {ds} — ROC')
    axs[1, j].set(xlabel='Recall', ylabel='Precision', title=f'({letters[n + j]}) {ds} — precision–recall', ylim=(0, max(0.5, 3 * R[ds]['prev'] * 4)))
    axs[0, j].legend(title='mean AUC (%)', fontsize=6.5, title_fontsize=6.5, loc='lower right')
    axs[1, j].legend(title='mean PR-AUC (%)', fontsize=6.5, title_fontsize=6.5, loc='upper right')
    for a in axs[:, j]: box(a)
legend_below(fig, [plt.Line2D([], [], c=c, ls=ls, lw=2, label=LAB.get(m, m)) for m, (c, ls) in M.items()], 3)
fig.tight_layout(rect=[0, .07, 1, 1]); fig.savefig(f'{OUT}/roc_pr_curves{TAG}.png', dpi=300, bbox_inches='tight'); plt.close()

# ---- calibration
fig, axs = plt.subplots(1, n, figsize=(3.3 * n, 3.2), squeeze=False)
for j, ds in enumerate(SETS):
    d = D[ds]; ax = axs[0, j]
    for m in ['XGBoost', 'SMOTEENN + XGBoost', 'PhysioDiff augmentation + XGBoost', 'PhysioDiff-Stroke', 'Logistic regression']:
        g = d[d.method == m]
        fp, mp = calibration_curve(g.y_true, g.p, n_bins=10, strategy='quantile')
        c, ls = M.get(m, ('#8c564b', ':'))
        ax.plot(mp, fp, marker='o', ms=3, c=c, ls=ls, lw=1.3, label=f"{LAB.get(m, m)} (slope {R[ds]['methods'][m]['cal_slope']:.2f})")
    lim = 0.5; ax.plot([0, lim], [0, lim], 'k:', lw=.7); ax.set(xlim=(0, lim), ylim=(0, lim), xlabel='Mean predicted probability',
                                                            ylabel='Observed stroke frequency', title=f'({letters[j]}) {ds}')
    ax.legend(fontsize=6, loc='upper left'); box(ax)
fig.tight_layout(); fig.savefig(f'{OUT}/calibration_curves{TAG}.png', dpi=300, bbox_inches='tight'); plt.close()

# ---- decision curves
fig, axs = plt.subplots(1, n, figsize=(3.3 * n, 3.2), squeeze=False)
for j, ds in enumerate(SETS):
    dc = R[ds]['dca']; ax = axs[0, j]; pt = dc['pt']
    for m in ['Logistic regression', 'XGBoost', 'SMOTEENN + XGBoost', 'PhysioDiff-Stroke', 'Tuned ensemble (best effort)']:
        c, ls = M[m]; ax.plot(pt, dc[m], c=c, ls=ls, lw=2 if m == 'PhysioDiff-Stroke' else 1.3, marker='o', ms=2.5)
    ax.plot(pt, dc['treat_all'], 'k--', lw=1); ax.axhline(0, c='k', lw=.7, ls=':')
    ax.set(xlabel='Threshold probability $p_t$', ylabel='Net benefit', title=f'({letters[j]}) {ds}',
           ylim=(-0.2 * R[ds]['prev'], 1.15 * R[ds]['prev']))
    box(ax)
legend_below(fig, [plt.Line2D([], [], c=M[m][0], ls=M[m][1], lw=2, label=LAB.get(m, m)) for m in
                   ['Logistic regression', 'XGBoost', 'SMOTEENN + XGBoost', 'PhysioDiff-Stroke', 'Tuned ensemble (best effort)']] +
             [plt.Line2D([], [], c='k', ls='--', label='Treat all'), plt.Line2D([], [], c='k', ls=':', label='Treat none')], 4)
fig.tight_layout(rect=[0, .12, 1, 1]); fig.savefig(f'{OUT}/decision_curve{TAG}.png', dpi=300, bbox_inches='tight'); plt.close()

# ---- paired AUC differences
fig, axs = plt.subplots(1, n, figsize=(3.6 * n, 2.8), squeeze=False)
for j, ds in enumerate(SETS):
    ax = axs[0, j]; T = R[ds]['tests']
    ys = np.arange(len(T))[::-1]
    for y, t in zip(ys, T):
        c = '#2ca02c' if t['ref'] == 'PhysioDiff-Stroke' else '#ff7f0e'
        ax.plot([t['lo'], t['hi']], [y, y], c=c, lw=1.6); ax.plot(t['diff'], y, 'o', c=c, ms=6)
        ax.text(max(t['hi'], 0) + 0.3, y, f"{t['wins']}/10" + ('*' if t['p_w_holm'] < 0.05 else ''), va='center', fontsize=6.5)
    ax.axvline(0, c='k', lw=.8, ls='--')
    ax.set_yticks(ys); ax.set_yticklabels([('PDS' if t['ref'] == 'PhysioDiff-Stroke' else 'Ens.') + ' vs ' + t['comp'].replace(' + XGBoost', '+XGB').replace('Unconstrained diffusion', 'Uncon. diff.') for t in T], fontsize=6.5)
    ax.set(xlabel='Paired difference in ROC-AUC (pp), 95% CI', title=f'({letters[j]}) {ds}'); box(ax)
    ax.set_xlim(min(t['lo'] for t in T) - 1, max(t['hi'] for t in T) + 2.5)
fig.tight_layout(); fig.savefig(f'{OUT}/statistical_effects{TAG}.png', dpi=300, bbox_inches='tight'); plt.close()

# ---- SHAP
fig, axs = plt.subplots(1, n, figsize=(3.4 * n, 3.3), squeeze=False)
for j, ds in enumerate(SETS):
    g = list(SH[ds]['grouped'].items())[:10][::-1]; ax = axs[0, j]
    cols = ['#c8c8c8'] * (len(g) - 5) + ['#a8d1f5', '#74b3e8', '#4a90d9', '#2e6da4', '#1f4e79']
    ax.barh([k for k, _ in g], [v for _, v in g], color=cols[-len(g):], height=.6)
    for i, (k, v) in enumerate(g): ax.text(v, i, f' {v:.3f}', va='center', fontsize=6.5)
    ax.set(xlabel='Mean |SHAP value| (log-odds)', title=f'({letters[j]}) {ds}'); ax.spines[['top', 'right']].set_visible(False)
    ax.set_xlim(0, max(v for _, v in g) * 1.25)
fig.tight_layout(); fig.savefig(f'{OUT}/shap_global{TAG}.png', dpi=300, bbox_inches='tight'); plt.close()

# ---- class distribution
fig, ax = plt.subplots(figsize=(3.3 * n, 2.6))
x = np.arange(n); pos = [R[d]['pos'] for d in SETS]; neg = [R[d]['n'] - R[d]['pos'] for d in SETS]
ax.bar(x - .18, neg, .36, color='#9ecae1', label='No stroke'); ax.bar(x + .18, pos, .36, color='#de2d26', label='Stroke')
for i in range(n): ax.text(x[i] + .18, pos[i], f"{pos[i]:,}\n({100 * R[SETS[i]]['prev']:.2f}%)", ha='center', va='bottom', fontsize=7)
for i in range(n): ax.text(x[i] - .18, neg[i], f"{neg[i]:,}", ha='center', va='bottom', fontsize=7)
ax.set_yscale('log'); ax.set_xticks(x); ax.set_xticklabels(SETS); ax.set_ylabel('Records (log scale)'); ax.legend(frameon=False)
ax.spines[['top', 'right']].set_visible(False); ax.set_ylim(top=max(neg) * 4)
fig.tight_layout(); fig.savefig(f'{OUT}/class_distribution{TAG}.png', dpi=300, bbox_inches='tight'); plt.close()
print('figures written')
