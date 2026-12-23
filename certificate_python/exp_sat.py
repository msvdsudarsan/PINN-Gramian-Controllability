import numpy as np, jax, jax.numpy as jnp, time, sys, json
from scipy.linalg import expm
import satellite as S, reference as R, core as C
P, A_np, k_np = S.build(); T = 2*np.pi; n = 6
A = jnp.array(A_np); k = jnp.array(k_np)
def Afun(t, p): return A
def Bfun(t, p):
    b = jnp.array([jnp.cos(t)*jnp.sin(p), -jnp.cos(p), 2*jnp.sin(t)*jnp.sin(p)])
    Sb = jnp.array([[0, -b[2], b[1]], [b[2], 0, -b[0]], [-b[1], b[0], 0]])
    return jnp.zeros((6, 3)).at[3:, :].set(jnp.diag(k) @ (-Sb))
def phi2(ts):
    return np.array([np.linalg.norm(expm(A_np*(T-s)), 2)**2 for s in ts])
iters = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
lbi = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
mode = sys.argv[3] if len(sys.argv) > 3 else 'psd'
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
net = C.GramianNet(n, T, c=1e4, p_range=(0.0, np.pi/2), mode=mode)
res = C.make_residual(net, Afun, Bfun)
ps, hist, tm = C.train(net, res, jax.random.PRNGKey(seed), iters=iters, lbfgs_iters=lbi,
                       w0_weight=(10.0 if mode == 'chol' else 0.0))
print(tm)
rows = []
for incd in [0, 1, 2, 5, 10, 15, 20, 30, 45, 60, 75, 90]:
    p = np.radians(incd)
    Wr, _ = R.gramian_ref(lambda t: A_np, lambda t: S.B_of(t, p, k_np), T, n)
    beta, WT, beta_h = C.certificate(net, ps, res, phi2, p)
    err = np.linalg.norm(WT - Wr, 2)
    lr = np.linalg.eigvalsh(Wr)[0]; lh = np.linalg.eigvalsh(WT)[0]
    dec, _ = C.decide(WT, beta, tau=1.0)
    rows.append([incd, lr, lh, err, beta, beta_h, dec])
    print(f"{incd:4.0f} lam_ref {lr:10.3e} lam_hat {lh:10.3e} err {err:9.2e} beta {beta:9.2e} (half {beta_h:9.2e}) relerr {err/np.linalg.norm(Wr,2):.1e} {dec}")
np.save(f"sat_{mode}_{seed}_hist.npy", hist)
json.dump(dict(rows=rows, tm=tm), open(f"sat_{mode}_{seed}.json", "w"), default=float)
import pickle; pickle.dump(jax.tree_util.tree_map(np.array, ps), open(f"sat_{mode}_{seed}_params.pkl", "wb"))
