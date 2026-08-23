import numpy as np
from scipy.optimize import basinhopping

from model import mean_nuclei, simulate, total_osteoclasts

N_COMPARTMENTS = 50
N_FIT_COMPARTMENTS = 10
FLOOR = 1e-8

BOUNDS = [(-10, 0)] + [(-8, 4)] * N_FIT_COMPARTMENTS


def unpack(theta):
    params = 10.0 ** np.asarray(theta)
    gamma = params[0]
    O0 = np.full(N_COMPARTMENTS, FLOOR)
    O0[:N_FIT_COMPARTMENTS] = params[1:]
    return gamma, O0


def ssr(theta, t, y_total, y_nuclei, y_total_scale, y_nuclei_scale):
    gamma, O0 = unpack(theta)

    try:
        sol = simulate(gamma, O0, t)
        O = sol.y.T
    except Exception:
        return 1e10

    if not sol.success or np.any(np.isnan(O)) or np.any(np.isinf(O)):
        return 1e10

    total = total_osteoclasts(O)
    nuclei = mean_nuclei(O)

    resid_total = (y_total - total) / y_total_scale
    resid_nuclei = (y_nuclei - nuclei) / y_nuclei_scale

    return np.sum(resid_total ** 2) + np.sum(resid_nuclei ** 2)


def fit(t, y_total, y_nuclei, n_starts=20, rng=None):
    rng = np.random.default_rng() if rng is None else rng

    y_total_scale = y_total.max()
    y_nuclei_scale = y_nuclei.max()

    lo = np.array([b[0] for b in BOUNDS])
    hi = np.array([b[1] for b in BOUNDS])

    minimizer_kwargs = {
        "method": "L-BFGS-B",
        "bounds": BOUNDS,
        "args": (t, y_total, y_nuclei, y_total_scale, y_nuclei_scale),
    }

    best = None
    for _ in range(max(1, n_starts // 10)):
        theta0 = rng.uniform(lo, hi)
        result = basinhopping(
            ssr,
            theta0,
            minimizer_kwargs=minimizer_kwargs,
            niter=10,
            seed=rng.integers(0, 2 ** 31 - 1),
        )
        if best is None or result.fun < best.fun:
            best = result

    gamma, O0 = unpack(best.x)
    return gamma, O0, best
