"""Index-1 RC network in modified nodal analysis (MNA) form.
Nodes: 0 and 1 are capacitive and driven by current sources u1, u2; node 2 is
capacitive and is reached only through a capacitor-free (algebraic) node a, which is
joined to node 1 by a periodically chopped conductance p*g(t), g(t)=g0(1+mod*sin(2 pi t/T)),
and to node 2 by a fixed conductance.  Node 0 and node 1 are joined by a fixed
conductance; every capacitive node leaks to ground.  E = diag(C0, C1, C2, 0) is singular.
p = 0 disconnects node 2: the network is then not controllable."""
import numpy as np
import jax.numpy as jnp

def build(T=2*np.pi, C=(1.0, 1.5, 2.0), g01=1.0, ga2=1.0, g0=1.0, mod=0.5, leak=0.3):
    nd, na = 3, 1; N = 4
    Cv = np.array(C)
    def G(t, p):
        gp = p * g0 * (1 + mod * jnp.sin(2 * jnp.pi * t / T))
        Gm = jnp.zeros((N, N))
        def add(Gm, i, j, g):
            return Gm.at[i, i].add(g).at[j, j].add(g).at[i, j].add(-g).at[j, i].add(-g)
        Gm = add(Gm, 0, 1, g01); Gm = add(Gm, 1, 3, gp); Gm = add(Gm, 3, 2, ga2)
        Gm = Gm.at[0, 0].add(leak).at[1, 1].add(leak).at[2, 2].add(leak)
        return Gm
    Bfull = np.zeros((N, 2)); Bfull[0, 0] = 1.0; Bfull[1, 1] = 1.0
    def slow(t, p):
        Gt = G(t, p)
        G11 = Gt[:nd, :nd]; G12 = Gt[:nd, nd:]; G21 = Gt[nd:, :nd]; G22 = Gt[nd:, nd:]
        Gs = G11 - G12 @ jnp.linalg.solve(G22, G21)
        A = -Gs / Cv[:, None]
        B = jnp.array(Bfull[:nd]) / Cv[:, None]
        return A, B, Cv, Gs
    def full(t, p):
        E = jnp.diag(jnp.concatenate([jnp.array(Cv), jnp.zeros(na)]))
        return E, -G(t, p), jnp.array(Bfull)
    return dict(N=N, nd=nd, na=na, slow=slow, full=full, T=T, caps=lambda p: jnp.array(Cv))
