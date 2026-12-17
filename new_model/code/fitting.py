import numpy as np
from scipy.optimize import OptimizeResult, dual_annealing, minimize

from figure6 import bin_distribution
from model import mean_nuclei, simulate, simulate_sensitivities, total_osteoclasts

N_COMPARTMENTS = 50
N_FIT_COMPARTMENTS = N_COMPARTMENTS
FLOOR = 1e-8
GAMMA_INIT = 1e-4
DELTA_INIT = 1e-2
BOUNDS = [(-8, 0), (-8, 0)] + [(-8, 4)] * N_COMPARTMENTS
PENALTY = 1e100
LOG_10 = np.log(10.0)
BIN_MATRIX = np.column_stack([bin_distribution(row) for row in np.eye(N_COMPARTMENTS)])


def unpack(theta):
    theta = np.asarray(theta, dtype=float)
    if theta.shape != (N_COMPARTMENTS + 2,):
        raise ValueError("Expected two rates and 50 initial compartment counts")
    params = 10.0 ** theta
    return params[0], params[1], params[2:]


def log_counts(counts):
    return np.log1p(counts) / LOG_10


def objective_values(total, nuclei, f6):
    return log_counts(total), nuclei, log_counts(f6)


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
    if np.any(y_total <= -1) or np.any(y_f6 <= -1):
        raise ValueError("Figure 4 and Figure 6 observations must exceed -1 for log10(count + 1)")
    observations = objective_values(y_total, y_nuclei, y_f6)
    ranges = np.array([np.ptp(y) for y in observations])
    if np.any(ranges <= 0) or not np.all(np.isfinite(ranges)):
        raise ValueError("Weighted SSR requires a finite, nonzero observed range for each dataset")
    scales = ranges * np.sqrt([y.size for y in observations])
    times = np.unique(np.append(t, 16.0))
    return times, observations, np.searchsorted(times, t), np.searchsorted(times, 16.0), scales


def weighted_ssr(theta, times, observations, time_indices, t16_idx, scales):
    try:
        gamma, delta, O0 = unpack(theta)
        sol = simulate(gamma, delta, O0, times)
        if not sol.success or sol.y.shape != (N_COMPARTMENTS, len(times)):
            return PENALTY
        O = sol.y.T
        predicted = objective_values(total_osteoclasts(O[time_indices]), mean_nuclei(O[time_indices]),
                                     bin_distribution(O[t16_idx]))
        value = sum(np.sum(((p - y) / scale) ** 2)
                    for p, y, scale in zip(predicted, observations, scales))
        return float(value) if np.isfinite(value) else PENALTY
    except (ValueError, RuntimeError, FloatingPointError, OverflowError):
        return PENALTY


def weighted_ssr_gradient(theta, times, observations, time_indices, t16_idx, scales):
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
        f6 = bin_distribution(O[t16_idx])
        df6 = np.einsum("ij,jk->ik", BIN_MATRIX, S[t16_idx])
        predicted = objective_values(total, nuclei, f6)
        derivatives = (dtotal / (LOG_10 * (1 + total[:, None])), dnuclei,
                       df6 / (LOG_10 * (1 + f6[:, None])))
        value = 0.0
        gradient = np.zeros_like(theta)
        for p, y, derivative, scale in zip(predicted, observations, derivatives, scales):
            residual = (p - y) / scale
            value += np.dot(residual, residual)
            gradient += 2 * np.einsum("ij,i->j", derivative, residual) / scale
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
    theta0 = _initial_theta(y_total, y_nuclei) if initial_theta is None else np.asarray(initial_theta, dtype=float)
    unpack(theta0)
    theta0 = np.clip(theta0, lo, hi)
    initial_error = weighted_ssr(theta0, *args)
    if initial_error <= 1e-24:
        result = OptimizeResult(x=theta0, fun=initial_error, jac=np.zeros_like(theta0),
                                success=True, status=0, message="Initial weighted SSR is within numerical tolerance",
                                nit=0, nfev=1, njev=0)
        return (*unpack(theta0), result)
    delta_scale = DELTA_INIT
    opt_bounds = list(BOUNDS)
    opt_bounds[1] = (10. ** lo[1] / delta_scale, 10. ** hi[1] / delta_scale)

    def to_theta(coordinates):
        theta = np.array(coordinates, copy=True)
        theta[1] = np.log10(coordinates[1] * delta_scale)
        return theta

    def objective(coordinates):
        theta = to_theta(coordinates)
        value, gradient = weighted_ssr_gradient(theta, *args)
        gradient[1] /= LOG_10 * coordinates[1]
        return value, gradient

    best = None
    for i in range(n_starts):
        start = theta0.copy() if i == 0 else np.clip(theta0 + rng.normal(0, 0.75, theta0.size), lo, hi)
        start[1] = 10. ** start[1] / delta_scale
        result = minimize(objective, start, method="L-BFGS-B", jac=True, bounds=opt_bounds,
                          options={"maxiter": maxiter, "maxfun": max(15000, maxiter * (len(BOUNDS) + 1)),
                                   "ftol": 1e-11, "gtol": 1e-7, "maxls": 30, "maxcor": 20})
        if not np.isfinite(result.fun) or result.fun >= PENALTY:
            continue
        result.x = to_theta(result.x)
        result.fun = weighted_ssr(result.x, *args)
        _, result.jac = weighted_ssr_gradient(result.x, *args)
        if np.isfinite(result.fun) and result.fun < PENALTY and (best is None or result.fun < best.fun):
            best = result
    if best is None:
        raise RuntimeError("No fit produced a finite model trajectory")
    gamma, delta, O0 = unpack(best.x)
    return gamma, delta, O0, best


def fit_global(t, y_total, y_nuclei, y_f6, maxfun=20000, seed=None, maxiter=1000):
    args = _build_args(t, y_total, y_nuclei, y_f6)
    result = dual_annealing(weighted_ssr, BOUNDS, args=args, maxfun=maxfun, seed=seed,
                            x0=_initial_theta(y_total, y_nuclei), no_local_search=True)
    refined = fit(t, y_total, y_nuclei, y_f6, n_starts=1, rng=seed,
                  initial_theta=result.x, maxiter=maxiter)
    if result.fun < refined[-1].fun:
        return (*unpack(result.x), result)
    return refined
