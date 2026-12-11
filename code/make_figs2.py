import json, sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 9, 'axes.titleweight': 'bold'})
OUT, SETS, TAG = sys.argv[1], sys.argv[2].split(','), (sys.argv[3] if len(sys.argv) > 3 else '')
P = {'DF-1': 'sv_df1', 'NHANES': 'sv_nh', 'DF-2': 'sv_df2'}
Q = json.load(open('results2.json'))
lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))


def fused(s, k):
    sb, st = np.exp(-s['db'] / s['tau']), np.exp(-s['dt'] / s['tau_f'])
    Zb, Zt = np.c_[lg(s['pb']), lg(sb)], np.c_[lg(s['pt']), lg(st)]
    rng = np.random.default_rng(k); Pb, Pt = [], []
    for _ in range(5):
        bi = rng.integers(0, len(s['yb']), len(s['yb'])); h = LogisticRegression(C=10.0, max_iter=1000).fit(Zb[bi], s['yb'][bi])
        Pb.append(h.predict_proba(Zb)[:, 1]); Pt.append(h.predict_proba(Zt)[:, 1])
    Pb, Pt = np.array(Pb), np.array(Pt)
    pr, rc, th = precision_recall_curve(s['yb'], Pb.mean(0)); thr = th[np.argmax((2 * pr * rc / (pr + rc + 1e-12))[:-1])]
    return Pt.mean(0), Pt.std(0), thr


n = len(SETS)
fig, axs = plt.subplots(1, n + 1, figsize=(3.2 * (n + 1), 2.9))
cols = {'DF-1': '#1f77b4', 'NHANES': '#2ca02c', 'DF-2': '#9467bd'}
for j, ds in enumerate(SETS):
    S = np.load(P[ds] + '_saved.npy', allow_pickle=True).item(); uc, ui, curves = [], [], []
    for k, s in S.items():
        p, u, thr = fused(s, k); err = ((p >= thr).astype(int) != s['yte'])
        uc += list(u[~err]); ui += list(u[err])
        o = np.argsort(u); e = err[o].astype(float); N = len(e)
        cov = np.linspace(0.5, 1, 26); curves.append([e[:int(c * N)].mean() for c in cov])
    bins = np.linspace(0, np.quantile(uc + ui, 0.99), 40)
    axs[j].hist(uc, bins, density=True, alpha=.6, color='#4a90d9', label='Correct')
    axs[j].hist(ui, bins, density=True, alpha=.6, color='#d62728', label='Incorrect')
    axs[j].set(xlabel='Fusion-head disagreement $u$', ylabel='Density', title=f'({"abcd"[j]}) {ds}  (AUC {Q[ds]["unc"]["u"][0]:.1f}%)')
    axs[j].legend(frameon=False, fontsize=7)
    c = np.array(curves); axs[n].plot(cov * 100, c.mean(0) * 100, c=cols[ds], lw=2, label=ds)
    axs[n].fill_between(cov * 100, (c.mean(0) - c.std(0)) * 100, (c.mean(0) + c.std(0)) * 100, color=cols[ds], alpha=.15)
axs[n].set(xlabel='Coverage (%)', ylabel='Error rate of retained records (%)', title=f'({"abcd"[n]}) Selective prediction')
axs[n].legend(frameon=False); axs[n].grid(color='#e6e6e6', lw=.5)
fig.tight_layout(); fig.savefig(f'{OUT}/uncertainty{TAG}.png', dpi=300, bbox_inches='tight'); plt.close()

# loss curves (fold 1, inner training) and fusion shift
fig, axs = plt.subplots(1, n, figsize=(3.3 * n, 2.8), squeeze=False)
for j, ds in enumerate(SETS):
    L = np.array(Q[ds]['losslog']); ax = axs[0, j]
    if len(L):
        ax.plot(L[:, 0], L[:, 1], c='#1f4e79', lw=1.2, label='Training loss $\\mathcal{L}_{\\mathrm{diff}}$')
        ax.plot(L[:, 0], L[:, 2], c='#d62728', lw=1.2, label='Validation denoising loss')
        ax.set_yscale('log')
    ax.set(xlabel='Epoch', ylabel='Loss', title=f'({"abc"[j]}) {ds}, fold 1'); ax.legend(frameon=False, fontsize=7); ax.grid(color='#e6e6e6', lw=.5)
fig.tight_layout(); fig.savefig(f'{OUT}/training_curves{TAG}.png', dpi=300, bbox_inches='tight'); plt.close()

fig, axs = plt.subplots(1, n, figsize=(3.3 * n, 2.8), squeeze=False)
for j, ds in enumerate(SETS):
    sh = np.load(P[ds] + '_shift.npy', allow_pickle=True).item(); ax = axs[0, j]
    bins = np.linspace(-0.6, 0.3, 60)
    ax.hist(sh['neg'], bins, density=True, alpha=.55, color='#4a90d9', label='No stroke')
    ax.hist(sh['pos'], bins, density=True, alpha=.55, color='#d62728', label='Stroke')
    ax.axvline(0, c='k', ls='--', lw=.8)
    ax.set(xlabel='$\\bar p-p_{\\mathrm{disc}}$', ylabel='Density', title=f'({"abc"[j]}) {ds}'); ax.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(f'{OUT}/fusion_shift{TAG}.png', dpi=300, bbox_inches='tight'); plt.close()
print('ok')
