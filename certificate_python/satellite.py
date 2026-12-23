"""Magnetorquer-actuated small satellite on a circular orbit: linearised attitude
dynamics about the local-vertical/local-horizontal (LVLH) frame, time in units of the
orbital period/(2*pi).  The linearisation is computed numerically from the full rigid-body
model, so no textbook formula is assumed."""
import numpy as np

MU_E = 3.986004418e14      # m^3 s^-2
MU_F = 7.943e15            # Earth dipole strength, Wb m (tilt neglected)
R_E = 6.3781e6             # m

def params(alt_km=500.0, J=(0.08, 0.10, 0.04), m_max=0.2):
    a = R_E + alt_km * 1e3
    w0 = np.sqrt(MU_E / a**3)
    B0 = MU_F / a**3
    return dict(a=a, w0=w0, B0=B0, J=np.array(J), m_max=m_max)

def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])

def rot321(phi, th, psi):
    """Body-from-orbit rotation for roll phi, pitch th, yaw psi (3-2-1)."""
    c, s = np.cos, np.sin
    Rx = np.array([[1, 0, 0], [0, c(phi), s(phi)], [0, -s(phi), c(phi)]])
    Ry = np.array([[c(th), 0, -s(th)], [0, 1, 0], [s(th), 0, c(th)]])
    Rz = np.array([[c(psi), s(psi), 0], [-s(psi), c(psi), 0], [0, 0, 1]])
    return Rx @ Ry @ Rz

def nonlinear_rhs(x, Jn):
    """x = [phi, th, psi, wr1, wr2, wr3] with wr = body rate relative to the orbit frame,
    time in units 1/w0 and inertia Jn (any scale).  Orbit frame: x along track,
    y = -orbit normal, z = nadir, so the orbit frame rotates at -1 about y."""
    phi, th, psi = x[:3]
    wr = x[3:]
    R = rot321(phi, th, psi)
    wO = R @ np.array([0.0, -1.0, 0.0])
    w = wr + wO
    # 3-2-1 kinematics: body rate relative to orbit frame -> Euler-angle rates
    c, s, t = np.cos, np.sin, np.tan
    Mk = np.array([[1, s(phi) * t(th), c(phi) * t(th)],
                   [0, c(phi), -s(phi)],
                   [0, s(phi) / c(th), c(phi) / c(th)]])
    eul_dot = Mk @ wr
    J = np.diag(Jn)
    cvec = R @ np.array([0.0, 0.0, 1.0])            # nadir in body axes
    tau_gg = 3.0 * np.cross(cvec, J @ cvec)
    wdot = np.linalg.solve(J, -np.cross(w, J @ w) + tau_gg)
    # d/dt (R wO_orbit) = -skew(wr) R wO  (orbit-frame rate is constant)
    wr_dot = wdot + skew(wr) @ wO
    return np.concatenate([eul_dot, wr_dot])

def linear_A(Jn, h=1e-6):
    n = 6
    A = np.zeros((n, n))
    for k in range(n):
        e = np.zeros(n); e[k] = h
        A[:, k] = (nonlinear_rhs(e, Jn) - nonlinear_rhs(-e, Jn)) / (2 * h)
    return A

def field_lvlh(tau, inc):
    """Unit-amplitude dipole field in the orbit frame (x track, y -normal, z nadir),
    argument of latitude = tau."""
    return np.array([np.cos(tau) * np.sin(inc), -np.cos(inc) * np.ones_like(tau),
                     2.0 * np.sin(tau) * np.sin(inc)])

def build(alt_km=500.0, J=(0.08, 0.10, 0.04), m_max=0.2):
    P = params(alt_km, J, m_max)
    A = linear_A(P['J'])
    # torque m x b, scaled by J_i w0^2: u = m/m_max
    k = P['m_max'] * P['B0'] / (P['J'] * P['w0']**2)
    return P, A, k

def B_of(tau, inc, k):
    b = field_lvlh(tau, inc)
    Bt = np.zeros((6, 3))
    Bt[3:, :] = np.diag(k) @ (-skew(b))   # m x b = -skew(b) m
    return Bt

if __name__ == "__main__":
    P, A, k = build()
    np.set_printoptions(precision=4, suppress=True)
    print("w0", P['w0'], "period min", 2*np.pi/P['w0']/60, "B0", P['B0'], "k", k)
    print(A)
    print("eig", np.linalg.eigvals(A))
