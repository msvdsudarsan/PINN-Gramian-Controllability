"""Figures, tables and LaTeX number macros from results/*.json (nothing typed by hand)."""
import json, numpy as np, glob, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'serif', 'font.size': 10, 'pdf.fonttype': 42, 'axes.grid': True, 'grid.alpha': 0.3})
import satellite as S
TEX = os.environ.get('TEX_DIR', '../tex' if os.path.isdir('../tex') else 'results/tex')   # LaTeX tables and number macros
os.makedirs(TEX, exist_ok=True)
J = lambda f: json.load(open(f))
col = {'controllable': '#2ca02c', 'weak': '#ff7f0e', 'undecided': '#7f7f7f'}
def mapfig(res, fn, xlabel, extra=None, logy=True):
    rows = res['rows']; p = np.array([r['p'] for r in rows])
    lr = np.array([r['lam_ref'] for r in rows]); lh = np.array([r['lam_hat'] for r in rows]); b = np.array([r['beta'] for r in rows])
    e = np.array([r['err2'] for r in rows])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    a = ax[0]
    a.fill_between(p, np.maximum(lh - b, 1e-12), lh + b, color='C0', alpha=0.18, label=(r'$\hat\lambda_1\pm\beta^\sharp$' if 'beta_plain' in rows[0] else r'$\hat\lambda_1\pm\beta$'))
    a.plot(p, np.maximum(lr, 1e-12), 'k-', lw=1.6, label=r'reference $\lambda_1(W)$')
    a.plot(p, lh, 'C0--', lw=1.4, label=r'network $\hat\lambda_1$')
    if extra: extra(a)
    for r in rows:
        a.plot(r['p'], max(r['lam_hat'], 1e-12), 'o', ms=4.5, color=col[r['dec']], zorder=5)
    a.axhline(res['tau'], color='C3', lw=0.8, ls=':', label=r'threshold $\tau$')
    if logy: a.set_yscale('log')
    lo = max(min(lr[lr > 0].min() if (lr > 0).any() else 1e-6, (lh - b)[lh - b > 0].min() if (lh - b > 0).any() else 1), 1e-12)
    a.set_ylim(lo / 3, None)
    a.set_xlabel(xlabel); a.set_ylabel(r'smallest eigenvalue')
    from matplotlib.lines import Line2D
    h, l = a.get_legend_handles_labels()
    h += [Line2D([], [], marker='o', ls='', color=col[k]) for k in col]; l += ['certified controllable', r'certified $\tau$-weak', 'undecided']
    a.legend(h, l, fontsize=7.2, loc='lower right', ncol=1)
    a = ax[1]
    if 'beta_plain' in rows[0]:
        a.semilogy(p, [r['beta_plain'] for r in rows], 'C2-^', ms=3, label=r'certificate $\beta$, Eq. (7)')
        a.semilogy(p, b, 'C0-o', ms=3, label=r'sharper certificate $\beta^\sharp$, Eq. (8)')
    else:
        a.semilogy(p, b, 'C0-o', ms=3, label=r'certificate $\beta$')
    a.semilogy(p, e, 'k-s', ms=3, label=r'true error $\|W-\widehat W\|$')
    a.set_xlabel(xlabel); a.set_ylabel('spectral norm'); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f'{TEX}/{fn}', bbox_inches='tight'); fig.savefig(f'results/{fn.replace(".pdf",".png")}', dpi=300, bbox_inches='tight'); plt.close(fig)

M = {}
def fmt(x, d=3):
    if x == 0: return '0'
    e = int(np.floor(np.log10(abs(x))))
    if -2 <= e <= 4: return f'{x:.{max(d-1-e,0)}f}' if e < d else f'{x:.0f}'
    m = x / 10**e; return f'{m:.{d-1}f}\\times10^{{{e}}}'
def sci(x, d=2):
    e = int(np.floor(np.log10(abs(x)))); m = x / 10**e
    return f'{m:.{d-1}f}\\times10^{{{e}}}'
def use_sharp(res):
    for r in res['rows']:
        r['beta_plain'] = r['beta']; r['dec_plain'] = r['dec']; r['beta_half_plain'] = r['beta_half']
        r['beta'] = r['beta_sharp']; r['dec'] = r['dec_sharp']; r['beta_half'] = r['beta_sharp_half']
    return res
P, A, k = S.build()
M['SatWzero'] = f"${sci(P['w0'],4)}$"; M['SatPeriod'] = f"{2*np.pi/P['w0']/60:.1f}"
pb = J('pitch_bound.json'); M['SatCp'] = f"{pb['cp_min']:.0f}"
M['SatBlockErr'] = f"${sci(max(r[3] for r in pb['rows']),2)}$"
M['SatSmallIratio'] = f"{pb['rows'][0][1]/np.sin(np.radians(pb['rows'][0][0]))**2:.0f}"
# satellite dipole
s0 = use_sharp(J('results/sat_psd_0.json')); rows = s0['rows']
def extra(a):
    pp = np.linspace(0.5, 90, 200); a.plot(pp, pb['cp_min'] * np.sin(np.radians(pp))**2, 'C1:', lw=1.2, label=r'$c_{p}\,\sin^2 i$ (Prop. 4)')
mapfig(s0, 'fig_sat.pdf', 'inclination $i$ (deg)', extra)
cert = [r['p'] for r in rows if r['dec'] == 'controllable']; weak = [r['p'] for r in rows if r['dec'] == 'weak']
und = [r for r in rows if r['dec'] == 'undecided']
cp_ = [r['p'] for r in rows if r['dec_plain'] == 'controllable']; M['SatIcertPlain'] = f"{min(cp_):g}"
assert all(r['dec_plain'] == 'controllable' for r in rows if r['p'] >= min(cp_))
M['SatSharpGain'] = f"{min(r['beta_plain']/r['beta'] for r in rows):.1f}"; M['SatSharpGainMax'] = f"{max(r['beta_plain']/r['beta'] for r in rows):.1f}"
M['SatNgrid'] = str(len(rows)); M['SatIcert'] = f"{min(cert):g}"; M['SatIweak'] = f"{max(weak):g}" if weak else 'none'
M['SatNund'] = {0:'no',1:'one',2:'two',3:'three',4:'four',5:'five',6:'six',7:'seven',8:'eight',9:'nine'}.get(len(und), str(len(und)))
M['SatNundNum'] = str(len(und))
def deglist(v): 
    v=[f"{x:g}" for x in v]; return ("$"+v[0]+"^\\circ$") if len(v)==1 else ", ".join("$"+x+"^\\circ$" for x in v[:-1])+" and $"+v[-1]+"^\\circ$"
allp=[r['p'] for r in rows]
if not weak: M['SatWeakText'] = r"no inclination is certified $\tau$-weak"
elif weak == [x for x in allp if x <= max(weak)]: M['SatWeakText'] = f"every inclination up to ${max(weak):g}^\\circ$ is certified $\\tau$-weak"
else: M['SatWeakText'] = ("the inclination " if len(weak)==1 else "the inclinations ") + deglist(weak) + (" is" if len(weak)==1 else " are") + r" certified $\tau$-weak"
up=[r['p'] for r in und]
M['SatUndText'] = "no inclination is undecided" if not up else (deglist(up) + (" is" if len(up)==1 else " are") + " undecided" if len(up)<=6 else f"the remaining {len(up)} inclinations are undecided")
# check monotone structure
assert all(r['dec'] == 'controllable' for r in rows if r['p'] >= min(cert)), 'non-monotone certified set'
rat = [r['beta'] / r['err2'] for r in rows if r['err2'] > 0]
M['SatRatioMin'] = f"{min(rat):.1f}"; M['SatRatioMax'] = f"{max(rat):.1f}"
assert min(rat) >= 1.0
M['SatQuadChange'] = f"${sci(max(abs(r['beta']-r['beta_half'])/r['beta'] for r in rows),2)}$"
M['SatSolverDiff'] = f"${sci(max(r['solver_diff'] for r in rows),2)}$"
tm = J('sat_psd_0.json')['tm']; M['SatTrain'] = f"{tm['t_adam']+tm['t_lbfgs']:.0f}"
M['SatTq'] = f"{s0['t_query_med']*1e3:.1f}"; M['SatTref'] = f"{s0['t_ref_med']*1e3:.0f}"
M['SatBreakEven'] = f"{round((tm['t_adam']+tm['t_lbfgs'])/(s0['t_ref_med']-s0['t_query_med']), -2):.0f}"
print(M)

# ---------------- IGRF ----------------
ip = use_sharp(J('results/igrf_param2.json')); ip1 = use_sharp(J('results/igrf_param.json')); i0 = use_sharp(J('results/igrf_0.json')); i5 = use_sharp(J('results/igrf_5.json'))
r0 = i0['rows'][0]; r5 = i5['rows'][0]
def igrf_extra(a):
    pp = np.array([r['p'] for r in s0['rows'] if r['p'] <= 30.01]); ll = np.array([r['lam_ref'] for r in s0['rows'] if r['p'] <= 30.01])
    a.plot(pp, np.maximum(ll, 1e-12), '-', color='0.6', lw=1.2, label=r'reference, dipole field')
    for rr, lab in [(r0, None), (r5, None)]:
        a.errorbar(rr['p'], rr['lam_hat'], yerr=rr['beta'], fmt='*', ms=11, color='C4', capsize=3, zorder=6)
    a.plot([], [], '*', ms=9, color='C4', label=r'single-orbit networks, $\hat\lambda_1\pm\beta$')
mapfig(ip, 'fig_igrf.pdf', 'inclination $i$ (deg)', igrf_extra)
M['IgrfRefZero'] = f"{[r['lam_ref'] for r in ip['rows'] if abs(r['p'])<1e-9][0]:.0f}"
lrs = [(r['lam_ref'], r['p']) for r in ip['rows']]
mn = min(lrs); M['IgrfRefMin'] = f"{mn[0]:.0f}"; M['IgrfRefArgmin'] = f"{mn[1]:g}"
rm=[r for r in ip['rows'] if r['p']==mn[1]][0]; M['IgrfMinRatio'] = f"${sci(rm['lam_ref']/rm['lmax_ref'],2)}$"
dn = {'controllable': 'certified controllable', 'weak': r'certified $\tau$-weak', 'undecided': 'undecided'}
M['IgrfZeroLamhat'] = f"{r0['lam_hat']:.1f}"; M['IgrfZeroBeta'] = f"{r0['beta']:.1f}"; M['IgrfZeroDec'] = dn[r0['dec']]
M['IgrfFiveLamhat'] = f"{r5['lam_hat']:.1f}"; M['IgrfFiveBeta'] = f"{r5['beta']:.1f}"; M['IgrfFiveDec'] = dn[r5['dec']]
M['IgrfZeroRel'] = f"${sci(r0['relF'],2)}$"
def rangetext(v, grid):
    v=sorted(v); g=[x for x in grid if v[0]-1e-9 <= x <= v[-1]+1e-9]
    if len(v)==1: return f"$i={v[0]:g}^\\circ$"
    if v==g: return f"every inclination from ${v[0]:g}^\\circ$ to ${v[-1]:g}^\\circ$"
    return deglist(v)
M['IgrfParamN'] = str(len(ip['rows'])); M['IgrfParamNcert'] = str(sum(r['dec'] == 'controllable' for r in ip['rows']))
ic = [r['p'] for r in ip['rows'] if r['dec'] == 'controllable']
M['IgrfParamIcert'] = f"{min(ic):g}"
gp=[r['p'] for r in ip['rows']]
iw=[r['p'] for r in ip['rows'] if r['dec']=='weak']; iu=[r['p'] for r in ip['rows'] if r['dec']=='undecided']
_wt = rangetext(iw, gp) if iw else ''
M['IgrfParamWeakText'] = (_wt + (" is" if (len(iw) == 1 or _wt.startswith('every')) else " are") + r" certified $\tau$-weak") if iw else r"no inclination is certified $\tau$-weak"
M['IgrfParamUndText'] = (rangetext(iu, gp) + (" is" if len(iu)==1 else " are") + " undecided") if iu else "no inclination is undecided"
tau_i = ip['tau']
both = all(rr['lam_hat'] + rr['beta'] < tau_i for rr in [r0, r5])
M['IgrfAlsoWeak'] = (r"Since in both cases $\hat\lambda_1+\beta^\sharp<\tau$ as well, both orbits are also certified $\tau$-weak: they are controllable, but the hardest direction needs a control energy above $1/\tau$." if both else "")
def runs_text(v, grid):
    v = sorted(v); gi = {round(x, 6): j for j, x in enumerate(grid)}; groups = [[v[0]]]
    for x in v[1:]:
        if gi[round(x, 6)] == gi[round(groups[-1][-1], 6)] + 1: groups[-1].append(x)
        else: groups.append([x])
    parts = [(f"from ${g[0]:g}^\\circ$ to ${g[-1]:g}^\\circ$" if len(g) > 1 else f"at ${g[0]:g}^\\circ$") for g in groups]
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
M['IgrfParamCertText'] = runs_text(ic, [r['p'] for r in ip['rows']])
icp = [r['p'] for r in ip['rows'] if r['dec_plain'] == 'controllable']
M['IgrfParamIcertPlain'] = f"{min(icp):g}"
assert all(r['dec_plain'] == 'controllable' for r in ip['rows'] if r['p'] >= min(icp))
M['IgrfParamRatioMin'] = f"{min(r['beta']/r['err2'] for r in ip['rows']):.1f}"
M['IgrfParamRelMax'] = f"${sci(max(r['relF'] for r in ip['rows']),2)}$"
M['IgrfSmallNcert'] = str(sum(r['dec'] == 'controllable' for r in ip1['rows']))
g1=[r['p'] for r in ip1['rows']]; c1=[r['p'] for r in ip1['rows'] if r['dec']=='controllable']; w1=[r['p'] for r in ip1['rows'] if r['dec']=='weak']
M['IgrfSmallText'] = ((f"it certified controllability for {len(c1)} of the {len(g1)} grid inclinations" if c1 else "it certified controllability for none of the grid inclinations")
    + ((", certified " + rangetext(w1, g1).replace('every inclination','the inclinations') + r" as $\tau$-weak") if w1 else "") + ", and left the others undecided")
M['IgrfSmallRelMax'] = f"${sci(max(r['relF'] for r in ip1['rows']),2)}$"
M['IgrfSmallLoss'] = f"${sci(np.load('igrf_param_0_hist.npy')[-1,1],2)}$"; M['IgrfBigLoss'] = f"${sci(np.load('igrf_param2_0_hist.npy')[-1,1],2)}$"
tmb = J('igrf_param2_0.json')['tm']; M['IgrfBigTrain'] = f"{(tmb['t_adam']+tmb['t_lbfgs'])/60:.0f}"
assert r0['dec'] == 'controllable' and r5['dec'] == 'controllable'
M['IgrfAbstract'] = (r"networks trained for single low-inclination orbits certify controllability even of the equatorial orbit, which the dipole model declares uncontrollable")
for rr in [r0, r5] + ip['rows'] + ip1['rows']: assert rr['beta'] >= rr['err2']
# ---------------- circuit ----------------
ci = J('results/circ.json'); mapfig(ci, 'fig_circ.pdf', 'chopped conductance $p$')
cr = ci['rows']; cc = [r['p'] for r in cr if r['dec'] == 'controllable']; cw = [r['p'] for r in cr if r['dec'] == 'weak']
M['CircPcert'] = f"{min(cc):g}"
assert all(r['dec'] == 'controllable' for r in cr if r['p'] >= min(cc))
M['CircWeakText'] = (f"$p={', '.join(f'{x:g}' for x in cw)}$ " + ("is" if len(cw)==1 else "are") + r" certified $\tau$-weak") if cw else r"no value is certified $\tau$-weak"
M['CircRatioMin'] = f"{min(r['beta']/r['err2'] for r in cr):.1f}"; M['CircRatioMax'] = f"{max(r['beta']/r['err2'] for r in cr):.1f}"
assert min(r['beta']/r['err2'] for r in cr) >= 1
# mu max for circuit
import circuit as Ci, jax.numpy as jnp
sysd = Ci.build(); mus = []
for p in np.linspace(0, 1, 11):
    s = np.sqrt(np.array(sysd['caps'](p)))
    for t in np.linspace(0, 2*np.pi, 201):
        A_ = np.array(sysd['slow'](t, p)[0]); Mx = (s[:, None]*A_)/s[None, :]; mus.append(np.linalg.eigvalsh(0.5*(Mx+Mx.T)).max())
M['CircMuMax'] = f"{max(mus):.3f}"
# ---------------- worked example ----------------
w = J('results/worked.json')
M['WEinc'] = f"{w['inc']:g}"; M['WElamhat'] = f"{w['lam_hat']:.0f}"; M['WEbeta'] = f"{w['beta']:.0f}"; M['WEbetaSharp'] = f"{w['beta_sharp']:.0f}"
u5 = lambda x: f"{x*1e5:.2f}"
M['WEmlo'] = u5(w['pitch']['m_lo']); M['WEmhi'] = u5(w['pitch']['m_hi']); M['WEmref'] = u5(w['pitch']['m_ref'])
M['WErollLo'] = u5(w['roll']['m_lo']); M['WErollHi'] = u5(w['roll']['m_hi']); M['WErollRef'] = u5(w['roll']['m_ref'])
for kk in ['pitch', 'roll']: assert w[kk]['m_lo'] <= w[kk]['m_ref'] <= w[kk]['m_hi']
# ---------------- ablation and seeds ----------------
ten = [0, 5, 10, 15, 20, 30, 45, 60, 75, 90]
def sub(res): return [r for r in res['rows'] if any(abs(r['p']-x) < 1e-6 for x in ten)]
rowsT = []
names = {'psd': r'proposed, $c\,(t/T)LL^\top$', 'chol': r'Cholesky, $W(0)$ penalised', 'sym': r'symmetric, $c\,(t/T)S$'}
abl = {}
for m in ['psd', 'chol', 'sym']:
    R_ = sub(J(f'results/sat_{m}_0.json')); h = np.load(f'sat_{m}_0_hist.npy')
    r0_ = [r for r in R_ if r['p'] == 0][0]
    abl[m] = dict(loss=h[-1, 1], relF=max(r['relF'] for r in R_), ratio=float(np.median([r['beta']/r['err2'] for r in R_])),
                  ncert=sum(r['dec'] == 'controllable' for r in R_), rank0=r0_['rank_test'], lam0=r0_['lam_hat'], mincert=min(r['p'] for r in R_ if r['dec']=='controllable'))
    rowsT.append(f"{names[m]} & ${sci(abl[m]['loss'])}$ & ${sci(abl[m]['relF'])}$ & {abl[m]['ratio']:.1f} & {abl[m]['ncert']} of 10 & {str(abl[m]['rank0'])+' of 6'} \\\\")
open(f'{TEX}/tab_abl.tex', 'w').write("{\\setlength{\\tabcolsep}{4pt}\\begin{tabular}{lccccc}\\toprule\nOutput & final loss & max rel.\\ error & median $\\beta/\\|\\Delta\\|$ & certified & rank at $0^\\circ$\\\\\\midrule\n" + "\n".join(rowsT) + "\n\\bottomrule\\end{tabular}}\n")
json.dump(abl, open('results/ablation.json', 'w'), indent=1)
a = abl
M['AblText'] = (f"The proposed output certifies controllability from ${a['psd']['mincert']:g}^\\circ$ and the unconstrained output from ${a['sym']['mincert']:g}^\\circ$, "
    f"while the Cholesky output, whose nonzero $\\widehat W(0)$ adds the first term of \\eqref{{eq:beta}} and whose final loss is larger, certifies only from ${a['chol']['mincert']:g}^\\circ$. "
    f"At the uncontrollable equatorial orbit the Cholesky output has $\\hat\\lambda_1={a['chol']['lam0']:.1f}$, and by Proposition~\\ref{{prop:chol}} no amount of training can bring it to zero. "
    f"The proposed output can represent rank loss but, trained to finite accuracy, returns $\\hat\\lambda_1={a['psd']['lam0']:.1f}$, so a rank test with a fixed relative threshold also reports full rank; "
    f"the unconstrained output returns $\\hat\\lambda_1={a['sym']['lam0']:.1f}<0$, a Gramian that is not positive semidefinite. "
    f"No fixed rank threshold is therefore a reliable decision rule for a learned Gramian. The certificate makes no such error: it leaves $i=0^\\circ$ undecided for all three outputs, and Theorem~\\ref{{thm:bound}} remains valid for the unconstrained output because it holds for any approximation.")
seeds = []
for sd in [0, 1, 2]:
    R_ = sub(J(f'results/sat_psd_{sd}.json'))
    seeds.append(dict(seed=sd, mincert=min(r['p'] for r in R_ if r['dec']=='controllable'), relF=max(r['relF'] for r in R_),
                      ratio_min=min(r['beta']/r['err2'] for r in R_), valid=all(r['beta'] >= r['err2'] for r in R_)))
json.dump(seeds, open('results/seeds.json', 'w'), indent=1)
assert all(s['valid'] for s in seeds)
mc = sorted(set(s['mincert'] for s in seeds))
M['SeedText'] = (f"largest relative Frobenius errors between ${sci(min(s['relF'] for s in seeds))}$ and ${sci(max(s['relF'] for s in seeds))}$ on the ten inclinations, "
    f"the smallest certified inclination is " + (f"${mc[0]:g}^\\circ$ for all three" if len(mc)==1 else "$" + "^\\circ$, $".join(f"{x:g}" for x in [s['mincert'] for s in seeds]) + "^\\circ$ respectively") +
    f", and $\\beta$ exceeds the true error for every inclination and every run (smallest ratio {min(s['ratio_min'] for s in seeds):.1f}).")
# ---------------- scaling ----------------
import os.path as _op
def thou(k):
    k = int(k)
    return f"${k//1000}\\,{k%1000:03d}$" if k >= 10000 else str(k)


def _latest(n):
    tag = '30000'
    while _op.exists(f'scale_dist_{n}_{tag}c.json'): tag += 'c'
    return J(f'scale_dist_{n}_{tag}.json')
sc = [_latest(n) for n in [4, 8, 16, 32]]
M['ScaleContNote'] = ', '.join(f"$n={d['n']}$" for d in sc if str(d['iters']).endswith('c'))
rr = []
g2 = lambda x: f'{x:.2f}' if x < 1 else f'{x:.1f}'
for d in sc:
    cert = d['lam_min_hat'] > d['beta_sharp']; certp = d['lam_min_hat'] > d['beta']
    rr.append(f"{d['n']} & ${sci(d['lam_min_ref']/d['lam_max_ref'])}$ & ${sci(d['relerr_F'])}$ & {g2(d['beta']/d['lam_min_ref'])} & {g2(d['beta_sharp']/d['lam_min_ref'])} & {d['beta_sharp']/d['err2']:.0f} & {'yes' if cert else 'no'} & {d['t_adam']+d['t_lbfgs']:.0f} & {d['t_query']*1e3:.1f} & {d['t_ref']*1e3:.0f} \\\\")
    assert d['beta_sharp'] >= d['err2'] and d['beta'] >= d['beta_sharp']
    assert abs(d['beta_sharp'] - d['beta_sharp_half']) / d['beta_sharp'] < 1e-3
open(f'{TEX}/tab_scale.tex', 'w').write("{\\setlength{\\tabcolsep}{3.6pt}\\begin{tabular}{rccccccrrr}\\toprule\n$n$ & $\\lambda_1/\\lambda_n$ & rel.\\ error & $\\beta/\\lambda_1$ & $\\beta^\\sharp/\\lambda_1$ & $\\beta^\\sharp/\\|\\Delta\\|$ & certified & $t_{\\mathrm{train}}$ (s) & $t_{\\mathrm{cert}}$ (ms) & $t_{\\mathrm{ref}}$ (ms)\\\\\\midrule\n" + "\n".join(rr) + "\n\\bottomrule\\end{tabular}}\n")
certn = [d['n'] for d in sc if d['lam_min_hat'] > d['beta_sharp']]; certp = [d['n'] for d in sc if d['lam_min_hat'] > d['beta']]
nl = lambda v: ", ".join(f"$n={x}$" for x in v[:-1]) + (" and " if len(v) > 1 else "") + f"$n={v[-1]}$" if v else "no size"
tt = [d['t_adam'] + d['t_lbfgs'] for d in sc]
M['ScaleCertText'] = nl(certn); M['ScaleCertPlainText'] = nl(certp)
M['ScaleNotCert'] = nl([d['n'] for d in sc if d['n'] not in certn])
M['ScaleAllCert'] = 'yes' if len(certn) == len(sc) else 'no'
M['ScaleRelMin'] = f"${sci(min(d['relerr_F'] for d in sc))}$"; M['ScaleRelMax'] = f"${sci(max(d['relerr_F'] for d in sc))}$"
M['ScaleTrainMin'] = f"{tt[0]:.0f}"; M['ScaleTrainMax'] = f"{tt[-1]:.0f}"
M['ScaleSharpGainMin'] = f"{min(d['beta']/d['beta_sharp'] for d in sc):.0f}"; M['ScaleSharpGainMax'] = f"{max(d['beta']/d['beta_sharp'] for d in sc):.0f}"
M['ScaleTqMin'] = f"{min(d['t_query'] for d in sc)*1e3:.0f}"; M['ScaleTqMax'] = f"{max(d['t_query'] for d in sc)*1e3:.0f}"
M['ScaleTrMin'] = f"{min(d['t_ref'] for d in sc)*1e3:.0f}"; M['ScaleTrMax'] = f"{max(d['t_ref'] for d in sc)*1e3:.0f}"
notc = [d for d in sc if d['lam_min_hat'] <= d['beta_sharp']]
body = (f"controllability is certified for {M['ScaleCertText']} with $\\beta^\\sharp$" + (f", and for {M['ScaleCertPlainText']} with $\\beta$" if certp else ", and for no size with $\\beta$") + ". "
    f"The relative error lies between {M['ScaleRelMin']} and {M['ScaleRelMax']}, $\\beta^\\sharp$ is between {M['ScaleSharpGainMin']} and {M['ScaleSharpGainMax']} times smaller than $\\beta$, "
    f"and it exceeds the true error by a factor between {min(d['beta_sharp']/d['err2'] for d in sc):.0f} and {max(d['beta_sharp']/d['err2'] for d in sc):.0f}. ")
for d in notc:
    body += (f"At $n={d['n']}$ the network error (${sci(d['err2'])}$) is well below $\\lambda_1={sci(d['lam_min_ref'])}$, but $\\beta^\\sharp={sci(d['beta_sharp'])}$ still exceeds $\\hat\\lambda_1={sci(d['lam_min_hat'])}$, so the decision is left open; here the gap between the bound and the error, not the accuracy of the network, limits the decision. ")
for d in [x for x in sc if str(x['iters']).endswith('c')]:
    stages = []; tag = '30000'
    while _op.exists(f"scale_dist_{d['n']}_{tag}.json"):
        e = J(f"scale_dist_{d['n']}_{tag}.json"); stages.append(e); tag += 'c'
    txt = ", ".join(f"${sci(e['beta_sharp'])}$ after {thou(e['lbfgs'])}" for e in stages[:-1]) + f" and ${sci(stages[-1]['beta_sharp'])}$ after {thou(stages[-1]['lbfgs'])} L-BFGS iterations"
    body += (f"At $n={d['n']}$ the first run left the decision open, and continuing the L-BFGS stage shows how the undecided band {'closes' if d['lam_min_hat'] > d['beta_sharp'] else 'narrows'} with training: $\\beta^\\sharp$ was {txt}, against $\\hat\\lambda_1={sci(d['lam_min_hat'])}$. ")
body += (f"Training takes from {M['ScaleTrainMin']} s at $n=4$ to {M['ScaleTrainMax']} s at $n=32$" + (f" (including the additional L-BFGS iterations for {M['ScaleContNote']})" if M['ScaleContNote'] else "") +
    f", and a certified query costs between {M['ScaleTqMin']} and {M['ScaleTqMax']} ms, against {M['ScaleTrMin']} to {M['ScaleTrMax']} ms for one reference solve.")
M['ScaleBody'] = body
_cont = [d for d in sc if str(d['iters']).endswith('c')]
M['ScaleCapNote'] = ''.join(f"; for $n={d['n']}$ the L-BFGS stage was continued, {thou(d['lbfgs'])} iterations in all" for d in _cont)
# end-driven line
e4 = J('scale_ends_4_30000.json'); e8 = J('scale_ends_8_10000.json'); e16 = J('scale_ends_16_10000.json'); e32 = J('scale_ends_32_10000.json')
M['EndsRatioFour'] = f"${sci(e4['lam_min_ref']/e4['lam_max_ref'])}$"; M['EndsRatioEight'] = f"${sci(e8['lam_min_ref']/e8['lam_max_ref'])}$"
M['EndsRatioSixteen'] = f"${sci(e16['lam_min_ref']/e16['lam_max_ref'])}$"; M['EndsLamThirtyTwo'] = f"${sci(e32['lam_min_ref'])}$"
M['EndsFourErr'] = f"${sci(e4['err2'])}$"; M['EndsFourBeta'] = f"${sci(e4['beta'])}$"; M['EndsFourBetaSharp'] = f"${sci(e4['beta_sharp'])}$"
M['EndsFourLam'] = f"${sci(e4['lam_min_ref'])}$"; M['EndsFourLamHat'] = f"${sci(e4['lam_min_hat'])}$"
M['EndsFourDec'] = 'certified controllable' if e4['lam_min_hat'] > e4['beta_sharp'] else 'not certified'
M['EndsEightErr'] = f"${sci(e8['err2'])}$"; M['EndsEightLam'] = f"${sci(e8['lam_min_ref'])}$"
assert e8['err2'] > e8['lam_min_ref']
with open(f'{TEX}/numbers.tex', 'w') as f:
    for k_, v in M.items():
        if v.startswith('$') and v.endswith('$') and v.count('$') == 2: v = '\\ensuremath{' + v[1:-1] + '}'
        f.write(f"\\newcommand{{\\{k_}}}{{{v}}}\n")
print(json.dumps(M, indent=1))
json.dump(M, open('results/macros.json','w'), indent=1)
# ---------------- supplementary tables ----------------
def stab(res, title, pl, fmtp, bsym="$\\beta$"):
    out = [f"\\section*{{{title}}}", "\\begin{center}\\footnotesize", "\\begin{tabular}{rrrrrl}\\toprule",
           f"{pl} & $\\lambda_1(W)$ & $\\hat\\lambda_1$ & $\\|W-\\widehat W\\|$ & {bsym} & decision\\\\\\midrule"]
    dn = {'controllable': 'controllable', 'weak': '$\\tau$-weak', 'undecided': 'undecided'}
    for r in res['rows']:
        lr = r['lam_ref'] if abs(r['lam_ref']) > 1e-9 * r['lmax_ref'] else 0.0
        out.append(f"{fmtp(r['p'])} & {('$'+sci(lr,4)+'$') if lr else '0'} & ${sci(r['lam_hat'],4)}$ & ${sci(r['err2'],3)}$ & ${sci(r['beta'],3)}$ & {dn[r['dec']]}\\\\")
    out += ["\\bottomrule\\end{tabular}", "\\end{center}"]
    return "\n".join(out)
supp = [stab(s0, "S5. Dipole field: full results of the parametric network ($\\tau=500$)", "$i$ (deg)", lambda x: f"{x:g}", "$\\beta^\\sharp$"),
        stab(ip, "S6. IGRF-14 field: full results of the wider parametric network ($\\tau=500$)", "$i$ (deg)", lambda x: f"{x:g}", "$\\beta^\\sharp$"),
        stab(ci, "S7. Index-one RC network: full results ($\\tau=5\\times10^{-3}$)", "$p$", lambda x: f"{x:.2f}")]
open(f'{TEX}/supp_tables.tex', 'w').write("\n\n".join(supp) + "\n")
json.dump(M, open('results/macros.json', 'w'), indent=1)
