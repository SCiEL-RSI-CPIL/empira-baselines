"""Initial program for the suite task; SCiEL evolves the EVOLVE-BLOCK."""
# EVOLVE-BLOCK-START
import numpy as np


def _rk4(f, t0, t1, y0, steps):
    h = (t1 - t0) / steps
    t, y = t0, np.array(y0, dtype=float)
    for _ in range(steps):
        k1 = f(t, y)
        k2 = f(t + h / 2, y + h / 2 * k1)
        k3 = f(t + h / 2, y + h / 2 * k2)
        k4 = f(t + h, y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += h
        if not np.all(np.isfinite(y)) or np.max(np.abs(y)) > 1e12:
            return None
    return y


def _backward_euler(f, t0, t1, y0, steps):
    # Implicit Euler with a finite-difference Jacobian and a few Newton iterations (handles stiff problems).
    h = (t1 - t0) / steps
    t, y = t0, np.array(y0, dtype=float)
    n = len(y)
    for _ in range(steps):
        z = y.copy()
        for _newton in range(4):
            fz = f(t + h, z)
            J = np.empty((n, n))
            for j in range(n):
                e = np.zeros(n)
                e[j] = 1e-7 * max(1.0, abs(z[j]))
                J[:, j] = (f(t + h, z + e) - fz) / e[j]
            step = np.linalg.solve(np.eye(n) - h * J, -(z - y - h * fz))
            z = z + step
            if np.linalg.norm(step) <= 1e-10 * (1 + np.linalg.norm(z)):
                break
        y, t = z, t + h
    return y


def _dopri5(f, t0, t1, y0, rtol=1e-13, atol=1e-15):
    # Adaptive Dormand-Prince 5(4) embedded pair with a PI step-size controller.
    c2, c3, c4, c5 = 1 / 5, 3 / 10, 4 / 5, 8 / 9
    a21 = 1 / 5
    a31, a32 = 3 / 40, 9 / 40
    a41, a42, a43 = 44 / 45, -56 / 15, 32 / 9
    a51, a52, a53, a54 = 19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729
    a61, a62, a63, a64, a65 = 9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656
    b1, b3, b4, b5, b6 = 35 / 384, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84
    e1, e3, e4, e5, e6, e7 = (71 / 57600, -71 / 16695, 71 / 1920,
                             -17253 / 339200, 22 / 525, -1 / 40)

    t = t0
    y = np.array(y0, dtype=float)
    h = min((t1 - t0) * 1e-2, 0.05)
    fy = f(t, y)
    nfev = 1
    err_old = 1e-4
    while t < t1:
        if t + h > t1:
            h = t1 - t
        k1 = fy
        k2 = f(t + c2 * h, y + h * a21 * k1)
        k3 = f(t + c3 * h, y + h * (a31 * k1 + a32 * k2))
        k4 = f(t + c4 * h, y + h * (a41 * k1 + a42 * k2 + a43 * k3))
        k5 = f(t + c5 * h, y + h * (a51 * k1 + a52 * k2 + a53 * k3 + a54 * k4))
        k6 = f(t + h, y + h * (a61 * k1 + a62 * k2 + a63 * k3 + a64 * k4 + a65 * k5))
        ynew = y + h * (b1 * k1 + b3 * k3 + b4 * k4 + b5 * k5 + b6 * k6)
        fnew = f(t + h, ynew)
        nfev += 6
        err_vec = h * (e1 * k1 + e3 * k3 + e4 * k4 + e5 * k5 + e6 * k6 + e7 * fnew)
        scale = atol + rtol * np.maximum(np.abs(y), np.abs(ynew))
        err = np.sqrt(np.mean((err_vec / scale) ** 2))
        if not np.isfinite(err):
            h *= 0.2
            if h < 1e-14 * max(1.0, abs(t)):
                return None, nfev
            continue
        if err <= 1.0:
            t = t + h
            y = ynew
            fy = fnew
            # PI controller
            if err == 0:
                fac = 5.0
            else:
                fac = 0.9 * err ** (-0.14) * err_old ** 0.08
            err_old = max(err, 1e-4)
            h *= min(5.0, max(0.2, fac))
            if not np.all(np.isfinite(y)) or np.max(np.abs(y)) > 1e12:
                return None, nfev
        else:
            h *= max(0.1, min(0.9, 0.9 * err ** (-0.2)))
            if h < 1e-14 * max(1.0, abs(t)):
                return None, nfev
    return y, nfev


def integrate(f, t_span, y0):
    # Adaptive embedded Runge-Kutta (DOPRI5) first; fall back to implicit Euler on stiffness/blow-up.
    t0, t1 = t_span
    y, _ = _dopri5(f, t0, t1, y0)
    if y is None:
        y = _backward_euler(f, t0, t1, y0, 2000)
    return y
# EVOLVE-BLOCK-END
