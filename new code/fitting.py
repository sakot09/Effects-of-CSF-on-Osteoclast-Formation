import numpy as np
from scipy.optimize import dual_annealing, minimize

from model import mean_nuclei, simulate, total_osteoclasts

N_COMPARTMENTS = 50
N_FIT_COMPARTMENTS = 10
FLOOR = 1e-8
GAMMA_INIT = 1e-2

BOUNDS = [(-6, 0)] + [(-8, 4)] * N_FIT_COMPARTMENTS


def unpack(theta):
    params = 10.0 ** np.asarray(theta)
    gamma = params[0]
    O0 = np.full(N_COMPARTMENTS, FLOOR)
    O0[:N_FIT_COMPARTMENTS] = params[1:]
    return gamma, O0


def bin_distribution(O_t):
    return np.array([
        O_t[1], O_t[2], O_t[3], O_t[4], O_t[5],
        O_t[6:8].sum(), O_t[8:10].sum(), O_t[10:14].sum(),
        O_t[14:18].sum(), O_t[18:24].sum(), O_t[24:29].sum(),
        O_t[29:39].sum(), O_t[39:49].sum(), O_t[49],
    ])


def ssr(theta, t, y_total, y_nuclei, y_total_scale, y_nuclei_scale, y_f6, y_f6_scale, t16_idx):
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
    f6 = bin_distribution(O[t16_idx])

    resid_total = (y_total - total) / y_total_scale
    resid_nuclei = (y_nuclei - nuclei) / y_nuclei_scale
    resid_f6 = (y_f6 - f6) / y_f6_scale

    return np.sum(resid_total ** 2) + np.sum(resid_nuclei ** 2) + np.sum(resid_f6 ** 2)


def _build_args(t, y_total, y_nuclei, y_f6):
    y_total_scale = y_total.max()
    y_nuclei_scale = y_nuclei.max()
    y_f6_scale = y_f6.max()
    t16_idx = int(np.nonzero(np.asarray(t) == 16)[0][0])
    return (t, y_total, y_nuclei, y_total_scale, y_nuclei_scale, y_f6, y_f6_scale, t16_idx)


def fit_global(t, y_total, y_nuclei, y_f6, maxfun=20000, seed=None):
    
    args = _build_args(t, y_total, y_nuclei, y_f6)

    da_result = dual_annealing(ssr, BOUNDS, args=args, maxfun=maxfun, seed=seed)
    result = minimize(
        ssr, da_result.x, args=args, method="Nelder-Mead", bounds=BOUNDS,
        options={"maxiter": 1000}, tol=1e-3,
    )

    gamma, O0 = unpack(result.x)
    return gamma, O0, result


def fit(t, y_total, y_nuclei, y_f6, n_starts=20, rng=None):
    rng = np.random.default_rng() if rng is None else rng

    lo = np.array([b[0] for b in BOUNDS])
    hi = np.array([b[1] for b in BOUNDS])

    args = _build_args(t, y_total, y_nuclei, y_f6)
    options = {"maxiter": 1000}

    best = None
    for i in range(max(1, n_starts)):
        if i == 0:
            theta0 = np.full(len(BOUNDS), np.log10(FLOOR))
            theta0[0] = np.log10(GAMMA_INIT)
        else:
            theta0 = rng.uniform(lo, hi)

        result = minimize(
            ssr,
            theta0,
            args=args,
            method="Nelder-Mead",
            bounds=BOUNDS,
            options=options,
            tol=1e-3,
        )
        if best is None or result.fun < best.fun:
            best = result

    gamma, O0 = unpack(best.x)
    return gamma, O0, best
