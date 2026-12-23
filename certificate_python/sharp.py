"""Sharper bound of Corollary 1 for the satellite networks (A constant, so Phi(T,s) = expm(A (T-s)))."""
import numpy as np, jax, jax.numpy as jnp, pickle, json, sys
from scipy.linalg import expm
import core as C
jax.config.update("jax_enable_x64", True)
T = 2 * np.pi
def load(fn): return jax.tree_util.tree_map(jnp.array, pickle.load(open(fn, "rb")))
def run(name, net, ps, Afun, Bfun, A_np):
    res = C.make_residual(net, Afun, Bfun)
    out = json.load(open(f"results/{name}.json"))
    grids = {}
    for pan in (256, 128):
        ts, ws = C.gl_nodes(T, pan, 8)
        grids[pan] = (ts, ws, [expm(A_np * (T - s)) for s in ts])
    Rf = jax.jit(lambda p, tt: jax.vmap(lambda t: res(ps, t, p))(tt))
    for r in out['rows']:
        p = np.radians(r['p']) if name.startswith(('sat', 'igrf')) else r['p']
        vals = {}
        for pan, (ts, ws, Ph) in grids.items():
            Rs = np.array(Rf(p, jnp.array(ts)))
            vals[pan] = float(sum(w * np.linalg.norm(P @ R @ P.T, 2) for w, P, R in zip(ws, Ph, Rs)))
        r['beta_sharp'] = vals[256]; r['beta_sharp_half'] = vals[128]
        lh = r['lam_hat']
        r['dec_sharp'] = 'controllable' if lh > vals[256] else ('weak' if lh + vals[256] < out['tau'] else 'undecided')
        assert vals[256] >= r['err2'], (name, r['p'])
    json.dump(out, open(f"results/{name}.json", "w"), indent=1)
    print(name, [(round(r['p'], 2), r['dec'], r['dec_sharp'], round(r['beta'] / r['beta_sharp'], 2)) for r in out['rows']], flush=True)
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
    run(which, net, load(f"sat_{mode}_{seed}_params.pkl"), Afun, Bfun, np.array(A_np))
else:
    import igrf_sys as G
    tag = which.split('_')[1]; kw = {}
    if tag in ('param', 'param2'):
        pr = (0.0, np.radians(30.0))
        if tag == 'param2': kw = dict(width=128, nfreq=6)
    else:
        pr = (np.radians(float(tag)),) * 2
    net = C.GramianNet(6, T, c=1e4, p_range=pr, mode='psd', **kw)
    run(which, net, load(f"igrf_{tag}_0_params.pkl"), G.Afun, G.Bfun, np.array(G.A))
