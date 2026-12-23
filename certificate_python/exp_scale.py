"""Scaling study: n-node RC line with periodically modulated conductances, driven either by
current sources at both ends (design 'ends') or at every other node (design 'dist').
Non-parametric (one system per network).  Records training time, accuracy, certificate,
reference-solver time, and certified-query time."""
import numpy as np, jax, jax.numpy as jnp, sys, json, time
from scipy.integrate import solve_ivp
import core as C
jax.config.update("jax_enable_x64", True)
n = int(sys.argv[1]); iters = int(sys.argv[2]); lbi = int(sys.argv[3])
design = sys.argv[4] if len(sys.argv) > 4 else 'ends'
cont = sys.argv[5] if len(sys.argv) > 5 else None   # continue L-BFGS from a saved run (its tag)
T = 2 * np.pi
Lap = np.zeros((n, n))
for i in range(n - 1):
    Lap[i, i] += 1; Lap[i + 1, i + 1] += 1; Lap[i, i + 1] -= 1; Lap[i + 1, i] -= 1
Lap = jnp.array(Lap); I = jnp.eye(n)
if design == 'ends':
    idx = [0, n - 1]
else:
    idx = list(range(0, n, 2))
Bm = jnp.zeros((n, len(idx)))
for j, i in enumerate(idx): Bm = Bm.at[i, j].set(1.0)
def Afun(t, p): return -(1 + 0.5 * jnp.sin(t)) * Lap - 0.1 * I
def Bfun(t, p): return Bm
@jax.jit
def rhs(t, y):
    A = Afun(t, 0.0); W = y.reshape(n, n); return (A @ W + W @ A.T + Bm @ Bm.T).ravel()
rhs(0.0, jnp.zeros(n * n))
def ref():
    t0 = time.time()
    s = solve_ivp(lambda t, y: np.asarray(rhs(t, y)), [0, T], np.zeros(n * n), method='DOP853', rtol=1e-11, atol=1e-13)
    W = s.y[:, -1].reshape(n, n); return 0.5 * (W + W.T), time.time() - t0, s.nfev
Wr, t_ref, nfev = ref(); Wr, t_ref, nfev = ref()
net = C.GramianNet(n, T, c=1.0, p_range=(0.0, 0.0), width=128, mode='psd')
res = C.make_residual(net, Afun, Bfun)
if cont is None:
    ps, hist, tm = C.train(net, res, jax.random.PRNGKey(0), iters=iters, lbfgs_iters=lbi, verbose=True)
else:
    import pickle as _pk
    ps0 = jax.tree_util.tree_map(jnp.array, _pk.load(open(f"scale_{design}_{n}_{cont}_params.pkl", "rb")))
    prev = json.load(open(f"scale_{design}_{n}_{cont}.json"))
    ps, hist, tm = C.train(net, res, jax.random.PRNGKey(1), iters=0, lbfgs_iters=lbi, verbose=True, ps0=ps0)
    tm = dict(t_adam=prev['t_adam'], t_lbfgs=prev['t_lbfgs'] + tm['t_lbfgs'])
    iters = f"{cont}c"; lbi = prev['lbfgs'] + lbi
phi2 = lambda ts: np.exp(-2 * 0.1 * (T - ts))      # mu_2(A(t)) = -0.1 (symmetric, Laplacian PSD)
beta, WT, bh = C.certificate(net, ps, res, phi2, 0.0)
# timing of one certified query (forward + residual on the quadrature grid), compiled
ts, ws = C.gl_nodes(T, 256, 8)
q = jax.jit(lambda ps: (net.W(ps, T, 0.0), jax.vmap(lambda t: jnp.linalg.norm(res(ps, t, 0.0), 2))(jnp.array(ts))))
q(ps)[1].block_until_ready()
t0 = time.time()
for _ in range(10): q(ps)[1].block_until_ready()
t_q = (time.time() - t0) / 10
# sharper bound (Corollary 1): A(t) = -f(t) L - 0.1 I with constant L, so Phi(T,s) is known in closed form
lv, V = np.linalg.eigh(np.array(Lap)); Fint = lambda t: t + 0.5 * (1 - np.cos(t))
Rq = np.array(jax.vmap(lambda t: res(ps, t, 0.0))(jnp.array(ts)))
def beta_sharp(tsq, wsq, Rs):
    tot = 0.0
    for tq, wq, Rk in zip(tsq, wsq, Rs):
        Ph = (V * np.exp(-(Fint(T) - Fint(tq)) * lv - 0.1 * (T - tq))) @ V.T
        tot += wq * np.linalg.norm(Ph @ Rk @ Ph.T, 2)
    return float(tot)
bsharp = beta_sharp(ts, ws, Rq)
ts2, ws2 = C.gl_nodes(T, 128, 8)
bsharp_h = beta_sharp(ts2, ws2, np.array(jax.vmap(lambda t: res(ps, t, 0.0))(jnp.array(ts2))))
import pickle; pickle.dump(jax.tree_util.tree_map(np.array, ps), open(f"scale_{design}_{n}_{iters}_params.pkl", "wb"))
err = np.linalg.norm(WT - Wr, 2); ev = np.linalg.eigvalsh(Wr)
out = dict(n=n, relerr_F=float(np.linalg.norm(WT - Wr) / np.linalg.norm(Wr)), err2=float(err), beta=float(beta),
           beta_half=float(bh), lam_min_ref=float(ev[0]), lam_max_ref=float(ev[-1]), lam_min_hat=float(np.linalg.eigvalsh(WT)[0]),
           t_ref=t_ref, nfev=int(nfev), t_query=t_q, **tm)
print(out, flush=True)
out.update(design=design, iters=iters, lbfgs=lbi, loss=float(hist[-1, 1]), beta_sharp=bsharp, beta_sharp_half=bsharp_h)
json.dump(out, open(f"scale_{design}_{n}_{iters}.json", "w"))
