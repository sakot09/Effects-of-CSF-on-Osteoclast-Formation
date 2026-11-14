import numpy as np
from scipy.optimize import dual_annealing, minimize

from figure6 import bin_distribution
from model import mean_nuclei, simulate, simulate_sensitivities, total_osteoclasts

N_COMPARTMENTS = 50
N_FIT_COMPARTMENTS = N_COMPARTMENTS
FLOOR = 1e-8
GAMMA_INIT = 1e-4
DELTA_INIT = 1e-2
BOUNDS = [(-8, 0), (-8, 0)] + [(-8, 4)] * N_COMPARTMENTS
PENALTY = 1e100
BIN_MATRIX = np.column_stack([bin_distribution(row) for row in np.eye(N_COMPARTMENTS)])


def unpack(theta):
    theta = np.asarray(theta, dtype=float)
    if theta.shape != (N_COMPARTMENTS + 2,):
        raise ValueError("Expected two rates and 50 initial compartment counts")
    params = 10.0 ** theta
    return params[0], params[1], params[2:]


def _build_args(t, y_total, y_nuclei, y_f6):
    t, y_total, y_nuclei, y_f6 = [np.asarray(a, dtype=float) for a in (t, y_total, y_nuclei, y_f6)]
    if t.ndim != 1 or t.size < 2 or np.any(np.diff(t) <= 0):
        raise ValueError("Times must be strictly increasing")
    if y_total.shape != t.shape or y_nuclei.shape != t.shape or y_f6.shape != (14,):
        raise ValueError("Expected total and mean data at each time, and 14 Figure 6 bins")
    if not all(np.all(np.isfinite(a)) for a in (t, y_total, y_nuclei, y_f6)):
        raise ValueError("Observations and times must be finite")
    if not t[0] <= 16 <= t[-1]:
        raise ValueError("Observation times must span the Figure 6 measurement at 16 hours")
    times = np.unique(np.append(t, 16.0))
    return times, y_total, y_nuclei, y_f6, np.searchsorted(times, t), np.searchsorted(times, 16.0)


def ssr(theta, times, y_total, y_nuclei, y_f6, time_indices, t16_idx):
    try:
        gamma, delta, O0 = unpack(theta)
        sol = simulate(gamma, delta, O0, times)
        if not sol.success or sol.y.shape != (N_COMPARTMENTS, len(times)):
            return PENALTY
        O = sol.y.T
        total = total_osteoclasts(O[time_indices])
        nuclei = mean_nuclei(O[time_indices])
        f6 = bin_distribution(O[t16_idx])
        residuals = np.concatenate((y_total - total, y_nuclei - nuclei, y_f6 - f6))
        value = np.dot(residuals, residuals)
        return float(value) if np.isfinite(value) else PENALTY
    except (ValueError, RuntimeError, FloatingPointError, OverflowError):
        return PENALTY


def ssr_gradient(theta, times, y_total, y_nuclei, y_f6, time_indices, t16_idx):
    """Raw SSR and exact forward-sensitivity gradient in log10 space."""
    try:
        gamma, delta, O0 = unpack(theta)
        O, S = simulate_sensitivities(gamma, delta, O0, times)
        observed_O, observed_S = O[time_indices], S[time_indices]
        total = total_osteoclasts(observed_O)
        nuclei = mean_nuclei(observed_O)
        dtotal = observed_S.sum(axis=1)
        weights = np.arange(1, N_COMPARTMENTS + 1)
        dnuclei = ((observed_S * weights[None, :, None]).sum(axis=1)
                   - nuclei[:, None] * dtotal) / total[:, None]
        predicted = np.r_[total, nuclei, bin_distribution(O[t16_idx])]
        derivative = np.vstack((dtotal, dnuclei, np.einsum("ij,jk->ik", BIN_MATRIX, S[t16_idx])))
        residual = predicted - np.r_[y_total, y_nuclei, y_f6]
        value, gradient = np.dot(residual, residual), 2 * np.einsum("ij,i->j", derivative, residual)
        if not np.isfinite(value) or not np.all(np.isfinite(gradient)):
            return PENALTY, np.zeros_like(theta)
        return float(value), gradient
    except (ValueError, RuntimeError, FloatingPointError, OverflowError):
        return PENALTY, np.zeros_like(theta)


def _initial_theta(y_total, y_nuclei):
    mean = np.clip(y_nuclei[0], 1.01, N_COMPARTMENTS)
    counts = (1 - 1 / mean) ** np.arange(N_COMPARTMENTS)
    counts *= max(y_total[0], FLOOR) / counts.sum()
    return np.log10(np.r_[GAMMA_INIT, DELTA_INIT, np.clip(counts, FLOOR, 1e4)])


def fit(t, y_total, y_nuclei, y_f6, n_starts=3, rng=None, initial_theta=None, maxiter=1000):
    if n_starts < 1 or maxiter < 1:
        raise ValueError("n_starts and maxiter must be positive")
    rng = np.random.default_rng(rng)
    args = _build_args(t, y_total, y_nuclei, y_f6)
    lo, hi = np.array(BOUNDS).T
    theta0 = _initial_theta(args[1], args[2]) if initial_theta is None else np.asarray(initial_theta, dtype=float)
    unpack(theta0)
    theta0 = np.clip(theta0, lo, hi)
    objective_scale = max(1.0, sum(np.dot(y, y) for y in args[1:4]))
    # Optimize delta on a scaled linear axis. A log(delta) gradient vanishes
    # near its lower bound, trapping bootstrap fits at the point estimate.
    # The public parameter vector remains log10 for backwards compatibility.
    delta_scale = DELTA_INIT
    opt_bounds = list(BOUNDS)
    opt_bounds[1] = (10. ** lo[1] / delta_scale, 10. ** hi[1] / delta_scale)

    def to_theta(coordinates):
        theta = np.array(coordinates, copy=True)
        theta[1] = np.log10(coordinates[1] * delta_scale)
        return theta

    def objective(coordinates):
        theta = to_theta(coordinates)
        value, gradient = ssr_gradient(theta, *args)
        gradient[1] /= np.log(10.) * coordinates[1]
        return value / objective_scale, gradient / objective_scale

    best = None
    for i in range(n_starts):
        start = theta0.copy() if i == 0 else np.clip(theta0 + rng.normal(0, 0.75, theta0.size), lo, hi)
        start[1] = 10. ** start[1] / delta_scale
        result = minimize(objective, start, method="L-BFGS-B", jac=True, bounds=opt_bounds,
                          options={"maxiter": maxiter, "maxfun": max(15000, maxiter * (len(BOUNDS) + 1)),
                                   "ftol": 1e-11, "gtol": 1e-7, "maxls": 30, "maxcor": 20})
        if not np.isfinite(result.fun) or result.fun * objective_scale >= PENALTY:
            continue
        result.x = to_theta(result.x)
        result.fun = ssr(result.x, *args)
        # Report derivatives in the same public log10 parameter coordinates.
        _, result.jac = ssr_gradient(result.x, *args)
        if np.isfinite(result.fun) and result.fun < PENALTY and (best is None or result.fun < best.fun):
            best = result
    if best is None:
        raise RuntimeError("No fit produced a finite model trajectory")
    gamma, delta, O0 = unpack(best.x)
    return gamma, delta, O0, best


def fit_global(t, y_total, y_nuclei, y_f6, maxfun=20000, seed=None, maxiter=1000):
    args = _build_args(t, y_total, y_nuclei, y_f6)
    result = dual_annealing(ssr, BOUNDS, args=args, maxfun=maxfun, seed=seed,
                            x0=_initial_theta(args[1], args[2]), no_local_search=True)
    refined = fit(t, y_total, y_nuclei, y_f6, n_starts=1, rng=seed,
                  initial_theta=result.x, maxiter=maxiter)
    if result.fun < refined[-1].fun:
        return (*unpack(result.x), result)
    return refined
