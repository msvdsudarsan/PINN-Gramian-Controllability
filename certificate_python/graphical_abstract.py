"""Graphical abstract built from the paper's own result files."""
import json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family': 'serif', 'font.size': 11})
J = lambda f: json.load(open(f))
s0 = J('results/sat_psd_0.json'); ip = J('results/igrf_param2.json')
col = {'controllable': '#2ca02c', 'weak': '#ff7f0e', 'undecided': '#7f7f7f'}
fig = plt.figure(figsize=(13.5, 5.0))
ax0 = fig.add_axes([0.01, 0.05, 0.36, 0.9]); ax0.axis('off'); ax0.set_xlim(0, 1); ax0.set_ylim(0, 1)
boxes = [(0.86, 'Trained network\n$\\hat{W}_\\theta(t,p)=c\\,(t/T)\\,L_\\theta L_\\theta^\\top$', '#dbe9f6'),
         (0.62, 'Residual of the Lyapunov equation\n$R=\\dot{\\hat{W}}-A\\hat{W}-\\hat{W}A^\\top-BB^\\top$', '#e8f4e0'),
         (0.38, 'Certificate (no true Gramian needed)\n$\\|W(T)-\\hat{W}(T)\\|\\leq\\beta^\\sharp=\\int_0^T\\|\\Phi R\\Phi^\\top\\|\\,ds\\leq\\int_0^T\\varphi^2\\|R\\|\\,ds$', '#fdf0d5'),
         (0.13, 'Decision with a guarantee\n$\\hat\\lambda_1>\\beta$: controllable,  $\\hat\\lambda_1+\\beta<\\tau$: weak,  else undecided', '#f6dede')]
for y, t, c in boxes:
    ax0.add_patch(FancyBboxPatch((0.02, y - 0.09), 0.96, 0.18, boxstyle='round,pad=0.01', fc=c, ec='0.3'))
    ax0.text(0.5, y, t, ha='center', va='center', fontsize=10.5)
for y in [0.86, 0.62, 0.38]:
    ax0.annotate('', xy=(0.5, y - 0.105), xytext=(0.5, y - 0.135), arrowprops=dict(arrowstyle='<-', lw=1.5))
def panel(ax, res, title, xmax):
    rows = [r for r in res['rows'] if r['p'] <= xmax + 1e-9]
    p = np.array([r['p'] for r in rows]); lr = np.array([r['lam_ref'] for r in rows]); lh = np.array([r['lam_hat'] for r in rows]); b = np.array([r['beta_sharp'] for r in rows])
    ax.fill_between(p, np.maximum(lh - b, 1), lh + b, color='C0', alpha=0.2, label='certified interval')
    ax.plot(p, np.maximum(lr, 1), 'k-', lw=1.6, label='reference $\\lambda_1(W)$')
    for r in rows: ax.plot(r['p'], max(r['lam_hat'], 1), 'o', ms=5, color=col[r['dec_sharp']])
    ax.set_yscale('log'); ax.set_xlabel('orbit inclination $i$ (deg)'); ax.set_title(title, fontsize=11.5); ax.grid(alpha=0.3)
ax1 = fig.add_axes([0.43, 0.14, 0.26, 0.74]); panel(ax1, s0, 'Dipole field: pitch authority $\\propto\\sin^2 i$', 30)
ax1.set_ylabel('smallest Gramian eigenvalue')
ax2 = fig.add_axes([0.73, 0.14, 0.26, 0.74]); panel(ax2, ip, 'IGRF-14 field', 30)
from matplotlib.lines import Line2D
h = [Line2D([], [], marker='o', ls='', color=col[k]) for k in col]
ax2.legend(h, ['certified controllable', 'certified weak', 'undecided'], fontsize=9, loc='lower right')
for ext in ['png', 'tif', 'pdf']:
    fig.savefig(f'results/graphical_abstract.{ext}', dpi=300)
print('ok')
