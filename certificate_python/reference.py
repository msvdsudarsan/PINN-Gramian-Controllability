import numpy as np
from scipy.integrate import solve_ivp
def gramian_ref(Afun, Bfun, T, n, rtol=1e-11, atol=1e-13, method='DOP853'):
    def f(t, y):
        W = y.reshape(n, n); A = Afun(t); B = Bfun(t)
        return (A @ W + W @ A.T + B @ B.T).ravel()
    sol = solve_ivp(f, [0, T], np.zeros(n * n), method=method, rtol=rtol, atol=atol)
    W = sol.y[:, -1].reshape(n, n)
    return 0.5 * (W + W.T), sol.nfev
