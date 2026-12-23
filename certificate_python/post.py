"""Post-processing: evaluate every trained network on a fine parameter grid, compute
certificates, reference Gramians, decisions and timings; write results/*.json."""
import numpy as np, jax, jax.numpy as jnp, pickle, json, time, sys, os
from scipy.linalg import expm
from scipy.integrate import solve_ivp
import core as C
jax.config.update("jax_enable_x64", True)
os.makedirs("results", exist_ok=True)
T = 2 * np.pi

def load(fn): return jax.tree_util.tree_map(jnp.array, pickle.load(open(fn, "rb")))

def ref_solve(Afun, Bfun, p, n):
    @jax.jit
    def f(t, y):
        A = Afun(t, p); B = Bfun(t, p); W = y.reshape(n, n); return (A @ W + W @ A.T + B @ B.T).ravel()
    f(0.0, jnp.zeros(n * n))
    t0 = time.time()
    s = solve_ivp(lambda t, y: np.asarray(f(t, y)), [0, T], np.zeros(n * n), method='DOP853', rtol=1e-11, atol=1e-13)
    tt = time.time() - t0
    W = s.y[:, -1].reshape(n, n)
    s2 = solve_ivp(lambda t, y: np.asarray(f(t, y)), [0, T], np.zeros(n * n), method='Radau', rtol=1e-10, atol=1e-12)
    W2 = s2.y[:, -1].reshape(n, n)
    return 0.5 * (W + W.T), tt, float(np.linalg.norm(W - W2, 2) / np.linalg.norm(W, 2))

def evaluate(name, net, ps, Afun, Bfun, phi2_of_p, plist, tau, n, scale_p=1.0):
    res = C.make_residual(net, Afun, Bfun)
    ts, ws = C.gl_nodes(T, 256, 8)
    qfun = jax.jit(lambda p: (net.W(ps, T, p), jax.vmap(lambda t: jnp.linalg.norm(res(ps, t, p), 2))(jnp.array(ts))))
    qfun(plist[0])[1].block_until_ready()
    rows = []; tq = []; tr = []
    for p in plist:
        t0 = time.time(); WT, Rn = qfun(p); Rn = np.array(Rn.block_until_ready()); tq.append(time.time() - t0)
        WT = np.array(WT); WT = 0.5 * (WT + WT.T)
        phi2 = phi2_of_p(p)
        beta = float(np.sum(ws * phi2(ts) * Rn))
        ts2, ws2 = C.gl_nodes(T, 128, 8)
        Rn2 = np.array(jax.vmap(lambda t: jnp.linalg.norm(res(ps, t, p), 2))(jnp.array(ts2)))
        beta_h = float(np.sum(ws2 * phi2(ts2) * Rn2))
        Wr, t_ref, dsolv = ref_solve(Afun, Bfun, p, n); tr.append(t_ref)
        lh = np.linalg.eigvalsh(WT); lr = np.linalg.eigvalsh(Wr)
        dec, _ = C.decide(WT, beta, tau)
        rows.append(dict(p=float(p) * scale_p, lam_ref=float(lr[0]), lam_hat=float(lh[0]), lmax_ref=float(lr[-1]),
                         lmax_hat=float(lh[-1]), err2=float(np.linalg.norm(WT - Wr, 2)), relF=float(np.linalg.norm(WT - Wr) / np.linalg.norm(Wr)),
                         beta=beta, beta_half=beta_h, dec=dec, solver_diff=dsolv,
                         rank_test=int(np.sum(lh > 1e-8 * lh[-1]))))
    out = dict(name=name, rows=rows, t_query_med=float(np.median(tq)), t_ref_med=float(np.median(tr)), tau=tau)
    json.dump(out, open(f"results/{name}.json", "w"), indent=1)
    print(name, "t_query", out['t_query_med'], "t_ref", out['t_ref_med'], flush=True)
    for r in rows:
        print(f"  {r['p']:8.3f} lr {r['lam_ref']:.3e} lh {r['lam_hat']:.3e} err {r['err2']:.2e} beta {r['beta']:.2e} {r['dec']} rank {r['rank_test']}", flush=True)
    return out

which = sys.argv[1]
if which.startswith('sat'):
    import satellite as S
    mode, seed = which.split('_')[1], which.split('_')[2]
    P, A_np, k_np = S.build(); A = jnp.array(A_np); k = jnp.array(k_np)
    Afun = lambda t, p: A
    def Bfun(t, p):
        b = jnp.array([jnp.cos(t) * jnp.sin(p), -jnp.cos(p), 2 * jnp.sin(t) * jnp.sin(p)])
        Sb = jnp.array([[0, -b[2], b[1]], [b[2], 0, -b[0]], [-b[1], b[0], 0]])
        return jnp.zeros((6, 3)).at[3:, :].set(jnp.diag(k) @ (-Sb))
    net = C.GramianNet(6, T, c=1e4, p_range=(0.0, np.pi / 2), mode=mode)
    ps = load(f"sat_{mode}_{seed}_params.pkl")
    ex = {}
    def phi2_of_p(p):
        def f(ts):
            return np.array([np.linalg.norm(expm(A_np * (T - s)), 2) ** 2 for s in ts])
        if 'v' not in ex: ex['v'] = f
        return ex['v']
    cache = {}
    def phi2_cached(p):
        def f(ts):
            key = len(ts)
            if key not in cache: cache[key] = np.array([np.linalg.norm(expm(A_np * (T - s)), 2) ** 2 for s in ts])
            return cache[key]
        return f
    plist = np.radians(np.arange(0, 91, 2.5)) if mode == 'psd' and seed == '0' else np.radians([0, 5, 10, 15, 20, 30, 45, 60, 75, 90])
    evaluate(f"sat_{mode}_{seed}", net, ps, Afun, Bfun, phi2_cached, plist, tau=500.0, n=6, scale_p=180 / np.pi)
elif which.startswith('igrf'):
    import igrf_sys as G
    tag = which.split('_')[1]
    A_np = np.array(G.A)
    kw = {}
    if tag in ('param', 'param2'):
        pr = (0.0, np.radians(30.0)); plist = np.radians(np.arange(0, 30.01, 1.0))
        if tag == 'param2': kw = dict(width=128, nfreq=6)
    else:
        pr = (np.radians(float(tag)),) * 2; plist = [np.radians(float(tag))]
    net = C.GramianNet(6, T, c=1e4, p_range=pr, mode='psd', **kw)
    ps = load(f"igrf_{tag}_0_params.pkl")
    cache = {}
    def phi2_cached(p):
        def f(ts):
            key = len(ts)
            if key not in cache: cache[key] = np.array([np.linalg.norm(expm(A_np * (T - s)), 2) ** 2 for s in ts])
            return cache[key]
        return f
    evaluate(f"igrf_{tag}", net, ps, G.Afun, G.Bfun, phi2_cached, plist, tau=500.0, n=6, scale_p=180 / np.pi)
elif which.startswith('circ'):
    import circuit as Ci
    sysd = Ci.build(); n = 3
    Afun = jax.jit(lambda t, p: sysd['slow'](t, p)[0]); Bfun = lambda t, p: sysd['slow'](t, p)[1]
    net = C.GramianNet(n, T, c=1.0, p_range=(0.0, 1.0), mode='psd')
    ps = load("circ_psd_0_params.pkl")
    def phi2_of_p(p):
        c = np.array(sysd['caps'](p)); s = np.sqrt(c); kap = s.max() / s.min()
        tg = np.linspace(0, T, 2001)
        mg = np.array([np.linalg.eigvalsh(0.5 * ((s[:, None] * np.array(Afun(t, p))) / s[None, :] + ((s[:, None] * np.array(Afun(t, p))) / s[None, :]).T)).max() for t in tg])
        cum = np.concatenate([[0], np.cumsum(0.5 * (mg[1:] + mg[:-1]) * np.diff(tg))])
        return lambda ts: kap ** 2 * np.exp(2 * np.interp(ts, tg, cum[-1] - cum))
    plist = np.round(np.arange(0, 1.0001, 0.05), 3)
    evaluate("circ", net, ps, Afun, Bfun, phi2_of_p, plist, tau=5e-3, n=n)
