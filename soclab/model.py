"""A battery the estimators have to see through: an equivalent circuit and a drive cycle.

The cell is the standard two-branch equivalent circuit a battery management system uses when it has to
run on a microcontroller: an open-circuit voltage that depends on state of charge, a series resistance,
and one RC pair for the charge-transfer lag. Nothing here is electrochemistry - it is the model a BMS
already assumes, written down so the estimators can be checked against a truth they cannot fake.
"""
import numpy as np

#: the pack: 5 Ah, 20 mOhm series, one RC pair with a 20 s time constant
CAPACITY_AH = 5.0
R0_OHM = 0.020
R1_OHM = 0.010
TAU_S = 20.0
DT_S = 1.0

#: OCV(z) = 3.2 + 1.0 z - 0.35 z^2 + 0.35 z^3, monotone on [0, 1] and 3.2 to 4.2 V end to end.
#: A cubic is not a measured curve; it is a curve with the two things a real one has - a flat middle
#: and a steep end - and the estimators are checked against it, not against a datasheet.
OCV_COEFFS = (3.2, 1.0, -0.35, 0.35)


def ocv(z):
    """Open-circuit voltage at a state of charge, V."""
    a0, a1, a2, a3 = OCV_COEFFS
    return a0 + a1 * z + a2 * z ** 2 + a3 * z ** 3


def docv_dz(z):
    """dOCV/dz, 1/V of state of charge - the slope the extended filter linearises through."""
    _, a1, a2, a3 = OCV_COEFFS
    return a1 + 2.0 * a2 * z + 3.0 * a3 * z ** 2


def drive_cycle(n_steps=3600, seed=0):
    """A current profile with discharge, regen and a rest, A (positive discharges the pack).

    The rest matters: it is where an open-circuit-voltage estimator works and where a coulomb counter
    has nothing to correct it, and the sections below are about the difference.
    """
    t = np.arange(n_steps) * DT_S
    base = 2.0 * np.sin(2.0 * np.pi * t / 600.0) + 1.2 * np.sin(2.0 * np.pi * t / 97.0)
    current = 3.0 + base
    # a rest from 1800 s to 2400 s: no current, so the terminal voltage is the open-circuit one
    current[(t >= 1800.0) & (t < 2400.0)] = 0.0
    # and a regen burst that pushes the pack back up for a minute
    current[(t >= 3000.0) & (t < 3060.0)] = -2.0
    return current


def simulate(current, z0=0.90, capacity_ah=CAPACITY_AH, r0=R0_OHM, r1=R1_OHM, tau=TAU_S,
             dt=DT_S, v0=0.0):
    """The true state of charge and the true terminal voltage for a current profile.

    The truth is integrated at the same 1 s step the estimators run at, with the RC pair's exact
    exponential rather than a Euler step, so a filter that uses the same model is not being handed a
    discretisation error it cannot see.
    """
    n = len(current)
    z = np.empty(n)
    v = np.empty(n)
    vterm = np.empty(n)
    zz, vv = float(z0), float(v0)
    decay = np.exp(-dt / tau)
    for k in range(n):
        z[k] = zz
        v[k] = vv
        vterm[k] = ocv(zz) - vv - r0 * current[k]
        zz = zz - current[k] * dt / (3600.0 * capacity_ah)
        vv = decay * vv + r1 * (1.0 - decay) * current[k]
    return {"z": z, "v": v, "vterm": vterm, "current": current}
