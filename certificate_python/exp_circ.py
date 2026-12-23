import numpy as np, jax, jax.numpy as jnp, sys, json, pickle, time
import circuit as Ci, core as C
from t_circ import ref
iters=int(sys.argv[1]); lbi=int(sys.argv[2]); mode=sys.argv[3]; seed=int(sys.argv[4])
sysd = Ci.build(); n = sysd['nd']; T = sysd['T']
Afun = jax.jit(lambda t, p: sysd['slow'](t, p)[0])
Bfun = lambda t, p: sysd['slow'](t, p)[1]
net = C.GramianNet(n, T, c=1.0, p_range=(0.0, 1.0), mode=mode)
res = C.make_residual(net, Afun, Bfun)
ps, hist, tm = C.train(net, res, jax.random.PRNGKey(seed), iters=iters, lbfgs_iters=lbi,
                       w0_weight=(10.0 if mode == 'chol' else 0.0))
print(tm, flush=True)
def phi2_factory(p):
    # weighted logarithmic norm with S = C^{1/2}: S A S^{-1} = -C^{-1/2} Gs C^{-1/2} (symmetric)
    c = np.array(sysd['caps'](p)); s = np.sqrt(c); kap = s.max() / s.min()
    def mu(t):
        A = np.array(Afun(t, p)); M = (s[:, None] * A) / s[None, :]
        return np.linalg.eigvalsh(0.5 * (M + M.T)).max()
    tg = np.linspace(0, T, 4001); mg = np.array([mu(t) for t in tg])
    cum = np.concatenate([[0], np.cumsum(0.5 * (mg[1:] + mg[:-1]) * np.diff(tg))])
    def phi2(ts):
        I = np.interp(ts, tg, cum[-1] - cum)       # int_s^T mu
        return kap**2 * np.exp(2 * I)
    return phi2, mg.max()
rows = []
for d in [0.0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0]:
    Wr, _, _ = ref(sysd, d)
    phi2, mumax = phi2_factory(d)
    beta, WT, beta_h = C.certificate(net, ps, res, phi2, d)
    err = np.linalg.norm(WT - Wr, 2); lr = np.linalg.eigvalsh(Wr)[0]; lh = np.linalg.eigvalsh(WT)[0]
    dec, _ = C.decide(WT, beta, tau=5e-3)
    rows.append([d, lr, lh, err, beta, beta_h, mumax, dec])
    print(f"{d:5.2f} lam_ref {lr:10.3e} lam_hat {lh:10.3e} err {err:9.2e} beta {beta:9.2e} (half {beta_h:9.2e}) mu_max {mumax:.3f} {dec}", flush=True)
np.save(f"circ_{mode}_{seed}_hist.npy", hist)
json.dump(dict(rows=rows, tm=tm), open(f"circ_{mode}_{seed}.json", "w"), default=float)
pickle.dump(jax.tree_util.tree_map(np.array, ps), open(f"circ_{mode}_{seed}_params.pkl", "wb"))
