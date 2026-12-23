import numpy as np, jax, jax.numpy as jnp
import satellite as S, igrf_fit as F
jax.config.update("jax_enable_x64", True)
P, A_np, _ = S.build()
coef = jnp.array(np.load("igrf_coef.npy"))
kT = P['m_max'] / (P['J'] * P['w0']**2)          # per tesla
def cheb(x, deg):
    T0 = jnp.ones_like(x); T1 = x; out = [T0, T1]
    for _ in range(deg - 1):
        T0, T1 = T1, 2 * x * T1 - T0; out.append(T1)
    return jnp.stack(out)
def b_of(tau, inc):
    vt = cheb(jnp.asarray(F.xs(tau)), F.DT); vi = cheb(jnp.asarray(F.xi(inc)), F.DI)
    return jnp.einsum('cij,i,j->c', coef, vi, vt)
A = jnp.array(A_np)
def Afun(t, p): return A
def Bfun(t, p):
    b = b_of(t, p)
    Sb = jnp.array([[0, -b[2], b[1]], [b[2], 0, -b[0]], [-b[1], b[0], 0]])
    return jnp.zeros((6, 3)).at[3:, :].set(jnp.diag(jnp.array(kT)) @ (-Sb))
