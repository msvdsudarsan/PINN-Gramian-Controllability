"""Worked example (dipole field, i = 30 deg): certified bounds on the RMS dipole moment
needed for 1-degree pitch and roll reorientations within one orbit."""
import numpy as np, jax, jax.numpy as jnp, pickle, json
from scipy.linalg import expm
import core as C, satellite as S, reference as R
jax.config.update("jax_enable_x64", True)
P, A_np, k_np = S.build(); T = 2*np.pi; A = jnp.array(A_np); k = jnp.array(k_np)
def Bfun(t, p):
    b = jnp.array([jnp.cos(t)*jnp.sin(p), -jnp.cos(p), 2*jnp.sin(t)*jnp.sin(p)])
    Sb = jnp.array([[0, -b[2], b[1]], [b[2], 0, -b[0]], [-b[1], b[0], 0]])
    return jnp.zeros((6, 3)).at[3:, :].set(jnp.diag(k) @ (-Sb))
net = C.GramianNet(6, T, c=1e4, p_range=(0.0, np.pi/2), mode='psd')
ps = jax.tree_util.tree_map(jnp.array, pickle.load(open("sat_psd_0_params.pkl", "rb")))
res = C.make_residual(net, lambda t, p: A, Bfun)
phi2 = lambda ts: np.array([np.linalg.norm(expm(A_np*(T-s)), 2)**2 for s in ts])
inc = np.radians(30.0)
beta, WT, _ = C.certificate(net, ps, res, phi2, inc)
ts, ws = C.gl_nodes(T, 256, 8)
Rs = np.array(jax.vmap(lambda t: res(ps, t, inc))(jnp.array(ts)))
beta_s = float(sum(w * np.linalg.norm(expm(A_np*(T-s)) @ Rk @ expm(A_np*(T-s)).T, 2) for w, s, Rk in zip(ws, ts, Rs)))
Wr, _ = R.gramian_ref(lambda t: A_np, lambda t: S.B_of(t, inc, k_np), T, 6)
out = dict(inc=30.0, beta=beta, beta_sharp=beta_s, lam_hat=float(np.linalg.eigvalsh(WT)[0]), lam_ref=float(np.linalg.eigvalsh(Wr)[0]))
scale = P['m_max']**2 / P['w0']; Torb = T / P['w0']
for name, idx in [('pitch', 1), ('roll', 0)]:
    xi = np.zeros(6); xi[idx] = np.radians(1.0)
    bb = beta_s
    lo = xi @ np.linalg.solve(WT + bb*np.eye(6), xi); hi = xi @ np.linalg.solve(WT - bb*np.eye(6), xi)
    ref = xi @ np.linalg.solve(Wr, xi)
    rms = lambda E: np.sqrt(scale * E / Torb)
    out[name] = dict(E_lo=lo, E_hi=hi, E_ref=ref, m_lo=rms(lo), m_hi=rms(hi), m_ref=rms(ref))
    assert lo <= ref <= hi
print(json.dumps(out, indent=1)); json.dump(out, open("results/worked.json", "w"), indent=1)
