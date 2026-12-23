"""Smooth tensor-Chebyshev surrogate of the IGRF-14 orbit-frame field b(tau, inc),
used identically by the network residual and by the reference solver."""
import numpy as np, json
from numpy.polynomial import chebyshev as Ch
from igrf_field import field_orbit
T = 2 * np.pi; I0, I1 = 0.0, np.radians(30.0)
DT, DI = 48, 10
def xs(tau): return 2 * tau / T - 1
def xi(inc): return 2 * (inc - I0) / (I1 - I0) - 1
def build(nt=481, ni=41):
    tau = np.linspace(0, T, nt); inc = np.linspace(I0, I1, ni)
    data = np.zeros((3, ni, nt))
    for j, i in enumerate(inc):
        data[:, j, :] = field_orbit(tau, i)
    V = np.einsum('ia,jb->ijab', Ch.chebvander(xi(inc), DI), Ch.chebvander(xs(tau), DT)).reshape(ni * nt, -1)
    coef = []
    for c in range(3):
        sol, *_ = np.linalg.lstsq(V, data[c].ravel(), rcond=None)
        coef.append(sol.reshape(DI + 1, DT + 1))
    coef = np.array(coef)
    # check on an off-grid set
    tau2 = np.linspace(0, T, 997)[1::2]; inc2 = np.linspace(I0, I1, 23)[1::2]
    err = 0; mx = 0
    for i in inc2:
        bt = field_orbit(tau2, i); bf = evaluate(coef, tau2, i)
        err = max(err, np.abs(bt - bf).max()); mx = max(mx, np.abs(bt).max())
    return coef, err, mx
def evaluate(coef, tau, inc, xp=np):
    vi = Ch.chebvander(np.atleast_1d(xi(inc)), DI)[0] if xp is np else None
    return np.array([Ch.chebval(xs(tau), coef[c].T @ vi) for c in range(3)])
if __name__ == "__main__":
    coef, err, mx = build()
    print("max fit error (T)", err, "max |b|", mx, "rel", err / mx)
    np.save("igrf_coef.npy", coef)
