"""Three ways to answer the same question: how full is the pack?

The coulomb counter integrates the current and trusts the capacity it was told. The open-circuit
inversion waits for a rest and reads the voltage backwards through the OCV curve. The extended Kalman
filter does both at once, with a covariance that says how much it believes each - and that covariance
is the thing this repository is really about, because a filter can be smooth and wrong.
"""
import numpy as np

from . import model as M


def coulomb_counter(current, z0=0.90, capacity_ah=M.CAPACITY_AH, dt=M.DT_S):
    """State of charge by integrating the current. The error is the capacity error, exactly."""
    z = np.empty(len(current))
    zz = float(z0)
    for k in range(len(current)):
        z[k] = zz
        zz = zz - current[k] * dt / (3600.0 * capacity_ah)
    return z


def ocv_inversion(vterm, current, r0=M.R0_OHM, v_rc=0.0):
    """State of charge from the terminal voltage, by inverting the OCV curve.

    Without the RC pair's voltage this is only right at rest, which is the point of quoting it: a
    lookup table in a BMS is a rest estimator, and under load it reads low by the drop.
    """
    target = vterm + r0 * current + v_rc
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if M.ocv(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def ekf(vterm, current, z0=0.90, v0=0.0, capacity_ah=M.CAPACITY_AH, r0=M.R0_OHM,
        r1=M.R1_OHM, tau=M.TAU_S, dt=M.DT_S, q_z=2e-6, q_v=1e-6, r_ohm=1e-4,
        p0_z=1e-6, p0_v=1e-8, linear_ocv=False, curvature=False, sigma_i_a=None):
    """The extended Kalman filter on the two states, with its covariance.

    ``linear_ocv`` replaces the OCV slope by a constant, which makes the filter a linear Kalman filter
    on a wrong model - the control that says whether the linearisation is what is being tested or the
    covariance bookkeeping is.

    ``curvature`` adds the second-order term the linearisation drops to the innovation variance: with
    ``dz ~ N(0, pzz)`` the OCV error is ``0.5 h2 dz^2``, whose variance is ``0.5 (h2 pzz)^2``, so the
    filter's ``S`` is too small by that much if the term matters. ``sigma_i_a`` puts the current
    sensor's own noise into the process covariance, as ``sigma_i^2 B B'`` - the other candidate the
    Limits name, since the current enters the state as an exact input.

    Returns the estimate, its covariance, the innovations and their variances.
    """
    n = len(vterm)
    z = np.empty(n)
    v = np.empty(n)
    pzz = np.empty(n)
    pvv = np.empty(n)
    pzv = np.empty(n)
    innov = np.empty(n)
    innov_var = np.empty(n)
    x = np.array([float(z0), float(v0)])
    P = np.array([[p0_z, 0.0], [0.0, p0_v]])
    decay = np.exp(-dt / tau)
    F = np.array([[1.0, 0.0], [0.0, decay]])
    B = np.array([-dt / (3600.0 * capacity_ah), r1 * (1.0 - decay)])
    Qd = np.array([[q_z, 0.0], [0.0, q_v]])
    if sigma_i_a is not None:
        #: the current is not an exact input: its noise enters the state through B, and a filter that
        #: leaves it out of Q is claiming the input is perfect
        Qd = Qd + (sigma_i_a ** 2) * np.outer(B, B)
    slope = float(M.docv_dz(float(z0))) if linear_ocv else None
    for k in range(n):
        x = F @ x + B * current[k]
        P = F @ P @ F.T + Qd
        h = M.docv_dz(x[0]) if not linear_ocv else slope
        H = np.array([h, -1.0])
        predicted = M.ocv(x[0]) - x[1] - r0 * current[k]
        y = vterm[k] - predicted
        S = float(H @ P @ H) + r_ohm
        if curvature:
            #: the term the linearisation drops: the OCV's curvature turns a state variance into an
            #: innovation variance, and it is not in H P H'
            h2 = 2.0 * M.OCV_COEFFS[2] + 6.0 * M.OCV_COEFFS[3] * x[0]
            S = S + 0.5 * (h2 * P[0, 0]) ** 2
        K = (P @ H) / S
        x = x + K * y
        P = P - np.outer(K, H @ P)
        P = 0.5 * (P + P.T)
        z[k], v[k] = x
        pzz[k], pvv[k], pzv[k] = P[0, 0], P[1, 1], P[0, 1]
        innov[k] = y
        innov_var[k] = S
    return {"z": z, "v": v, "pzz": pzz, "pvv": pvv, "pzv": pzv,
            "innovation": innov, "innovation_var": innov_var}


def sensor_stream(truth, seed=0, sigma_v=0.010, sigma_i=0.005):
    """The two things a BMS actually measures, with the noise a shunt and an ADC have."""
    rng = np.random.default_rng(seed)
    return {"vterm": truth["vterm"] + rng.normal(0.0, sigma_v, len(truth["vterm"])),
            "current": truth["current"] + rng.normal(0.0, sigma_i, len(truth["current"])),
            "sigma_v": sigma_v, "sigma_i": sigma_i}
