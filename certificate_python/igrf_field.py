"""Geomagnetic field along a circular orbit from IGRF-14 (ppigrf), expressed in the
orbit (LVLH) frame used in satellite.py: x along track, y = -orbit normal, z = nadir.
Ascending node on the Greenwich meridian at the epoch; Earth rotation included."""
import numpy as np, datetime as dt, ppigrf
from satellite import params, R_E
W_E = 7.2921150e-5   # rad/s
EPOCH = dt.datetime(2026, 1, 1)

def field_orbit(tau, inc, alt_km=500.0, epoch=EPOCH):
    P = params(alt_km)
    a = P['a']; w0 = P['w0']
    t = tau / w0
    u = tau
    rI = np.array([np.cos(u), np.sin(u) * np.cos(inc), np.sin(u) * np.sin(inc)])
    eT = np.array([-np.sin(u), np.cos(u) * np.cos(inc), np.cos(u) * np.sin(inc)])
    eH = np.array([0 * u, -np.sin(inc) + 0 * u, np.cos(inc) + 0 * u])
    th = W_E * t
    # ECI -> ECEF: rotate by -th about z
    xE = np.cos(th) * rI[0] + np.sin(th) * rI[1]
    yE = -np.sin(th) * rI[0] + np.cos(th) * rI[1]
    zE = rI[2]
    colat = np.degrees(np.arccos(np.clip(zE, -1, 1)))
    lon = np.degrees(np.arctan2(yE, xE))
    Br, Bt, Bp = ppigrf.igrf_gc(a / 1e3 * np.ones_like(tau), colat, lon, epoch)
    Br, Bt, Bp = [np.squeeze(np.asarray(x)) for x in (Br, Bt, Bp)]
    thr = np.radians(colat); ph = np.radians(lon)
    # local spherical -> ECEF
    BxE = Br * np.sin(thr) * np.cos(ph) + Bt * np.cos(thr) * np.cos(ph) - Bp * np.sin(ph)
    ByE = Br * np.sin(thr) * np.sin(ph) + Bt * np.cos(thr) * np.sin(ph) + Bp * np.cos(ph)
    BzE = Br * np.cos(thr) - Bt * np.sin(thr)
    # ECEF -> ECI: rotate by +th
    BxI = np.cos(th) * BxE - np.sin(th) * ByE
    ByI = np.sin(th) * BxE + np.cos(th) * ByE
    BI = np.array([BxI, ByI, BzE]) * 1e-9   # tesla
    bx = np.sum(BI * eT, axis=0); by = -np.sum(BI * eH, axis=0); bz = -np.sum(BI * rI, axis=0)
    return np.array([bx, by, bz])

if __name__ == "__main__":
    from satellite import field_lvlh
    P = params()
    tau = np.linspace(0, 2 * np.pi, 13)
    for incd in [0, 51.6]:
        inc = np.radians(incd)
        bI = field_orbit(tau, inc); bD = P['B0'] * field_lvlh(tau, inc)
        np.set_printoptions(precision=2, suppress=True)
        print(incd, "IGRF (uT)\n", bI * 1e6, "\ndipole (uT)\n", bD * 1e6)
