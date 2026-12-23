"""Parametric physics-informed network for finite-horizon Gramians and the
a posteriori certificate.  W_hat(t,p) = c (t/T) L(t,p) L(t,p)^T  (PSD, exact W_hat(0)=0)."""
import jax, jax.numpy as jnp, numpy as np, optax, time
jax.config.update("jax_enable_x64", True)

def init_mlp(key, sizes):
    ps = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        key, k1 = jax.random.split(key)
        ps.append((jax.random.normal(k1, (a, b)) * np.sqrt(1.0 / a), jnp.zeros(b)))
    return ps

def mlp(ps, x):
    for w, b in ps[:-1]:
        x = jnp.tanh(x @ w + b)
    w, b = ps[-1]
    return x @ w + b

class GramianNet:
    """mode: 'psd' (t L L^T, proposed), 'chol' (positive-diagonal Cholesky, as in the
    earlier design), 'sym' (unconstrained symmetric output, t S)."""
    def __init__(self, n, T, c, p_range, width=96, depth=4, nfreq=3, mode='psd'):
        self.n, self.T, self.c, self.mode = n, T, c, mode
        self.p0, self.p1 = p_range
        self.nfreq = nfreq
        nin = 2 + 2 * nfreq
        nout = n * n if mode in ('psd', 'sym') else n * (n + 1) // 2
        self.sizes = [nin] + [width] * depth + [nout]
    def init(self, key):
        return init_mlp(key, self.sizes)
    def feats(self, t, p):
        s = t / self.T
        q = (2 * (p - self.p0) / (self.p1 - self.p0) - 1) if self.p1 > self.p0 else 0.0 * p
        k = jnp.arange(1, self.nfreq + 1)
        return jnp.concatenate([jnp.array([s, q]), jnp.sin(2 * jnp.pi * k * s), jnp.cos(2 * jnp.pi * k * s)])
    def W(self, ps, t, p):
        n = self.n
        y = mlp(ps, self.feats(t, p))
        if self.mode == 'psd':
            L = y.reshape(n, n); M = L @ L.T
        elif self.mode == 'sym':
            S = y.reshape(n, n); M = 0.5 * (S + S.T)
        else:  # positive-diagonal Cholesky with W(0) penalised, not imposed
            L = jnp.zeros((n, n)).at[jnp.tril_indices(n)].set(y)
            d = jax.nn.softplus(jnp.diag(L)) + 1e-4
            L = L.at[jnp.diag_indices(n)].set(d)
            return self.c * (L @ L.T)
        return self.c * (t / self.T) * M

def make_residual(net, Afun, Bfun):
    def res(ps, t, p):
        Wt, dW = jax.jvp(lambda tt: net.W(ps, tt, p), (t,), (1.0,))
        A = Afun(t, p); B = Bfun(t, p)
        return dW - A @ Wt - Wt @ A.T - B @ B.T
    return res

def train(net, res, key, iters=20000, batch=1024, lr=2e-3, lbfgs_iters=3000, nfix=4096, verbose=True, w0_weight=0.0, ps0=None):
    ps = net.init(key) if ps0 is None else ps0
    scale = net.c / net.T
    def loss_on(ps, ts, pp):
        R = jax.vmap(lambda a, b: res(ps, a, b))(ts, pp)
        l = jnp.mean(jnp.sum(R**2, axis=(1, 2))) / scale**2
        if w0_weight > 0:
            W0 = jax.vmap(lambda b: net.W(ps, 0.0, b))(pp[:64])
            l = l + w0_weight * jnp.mean(jnp.sum(W0**2, axis=(1, 2))) / net.c**2
        return l
    sched = optax.cosine_decay_schedule(lr, max(iters, 1), alpha=1e-2)
    opt = optax.adam(sched)
    st = opt.init(ps)
    @jax.jit
    def step(ps, st, k):
        k1, k2 = jax.random.split(k)
        ts = jax.random.uniform(k1, (batch,)) * net.T
        pp = net.p0 + jax.random.uniform(k2, (batch,)) * (net.p1 - net.p0)
        l, g = jax.value_and_grad(loss_on)(ps, ts, pp)
        u, st = opt.update(g, st, ps)
        return optax.apply_updates(ps, u), st, l
    hist = []; t0 = time.time()
    for it in range(iters):
        key, k = jax.random.split(key)
        ps, st, l = step(ps, st, k)
        if it % 100 == 0:
            hist.append((it, float(l)))
        if verbose and (it % 5000 == 0 or it == iters - 1):
            print(f"adam {it} loss {float(l):.3e} {time.time()-t0:.0f}s", flush=True)
    t_adam = time.time() - t0
    t_lb = 0.0
    if lbfgs_iters > 0:
        key, k1, k2 = jax.random.split(key, 3)
        ts = jax.random.uniform(k1, (nfix,)) * net.T
        pp = net.p0 + jax.random.uniform(k2, (nfix,)) * (net.p1 - net.p0)
        f = lambda q: loss_on(q, ts, pp)
        lb = optax.lbfgs()
        lst = lb.init(ps)
        vg = optax.value_and_grad_from_state(f)
        @jax.jit
        def lstep(ps, lst):
            v, g = vg(ps, state=lst)
            u, lst = lb.update(g, lst, ps, value=v, grad=g, value_fn=f)
            return optax.apply_updates(ps, u), lst, v
        t1 = time.time()
        for it in range(lbfgs_iters):
            ps, lst, v = lstep(ps, lst)
            if it % 100 == 0:
                hist.append((iters + it, float(v)))
            if verbose and (it % 1000 == 0 or it == lbfgs_iters - 1):
                print(f"lbfgs {it} loss {float(v):.3e} {time.time()-t1:.0f}s", flush=True)
        t_lb = time.time() - t1
    return ps, np.array(hist), dict(t_adam=t_adam, t_lbfgs=t_lb)

def gl_nodes(T, panels, order=8):
    x, w = np.polynomial.legendre.leggauss(order)
    edges = np.linspace(0, T, panels + 1)
    a, b = edges[:-1, None], edges[1:, None]
    ts = (0.5 * (b - a) * x + 0.5 * (a + b)).ravel()
    ws = (0.5 * (b - a) * w).ravel()
    return ts, ws

def certificate(net, ps, res, phi2, p, panels=256, order=8):
    """beta(p) = int_0^T phi(s)^2 ||R(s,p)||_2 ds  with phi(s) >= ||Phi(T,s)||_2.
    Returns beta, W_hat(T,p), and beta at half the panels (quadrature check)."""
    out = []
    for P in (panels // 2, panels):
        ts, ws = gl_nodes(net.T, P, order)
        Rn = jax.vmap(lambda t: jnp.linalg.norm(res(ps, t, p), 2))(jnp.array(ts))
        out.append(float(np.sum(ws * phi2(ts) * np.array(Rn))))
    WT = np.array(net.W(ps, net.T, p))
    return out[1], 0.5 * (WT + WT.T), out[0]

def decide(WT, beta, tau):
    lam = np.linalg.eigvalsh(WT)[0]
    if lam - beta > 0:
        return 'controllable', lam
    if lam + beta < tau:
        return 'weak', lam
    return 'undecided', lam
