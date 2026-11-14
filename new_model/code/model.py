"""Compartment model from the updated project description."""
import numpy as np
from scipy.integrate import solve_ivp


def rhs(t, O, gamma, delta):
    n = O.size
    production = np.zeros(n)
    production[1:] = np.convolve(O, O)[:n - 1]
    # Equation (2), as printed: sum_{j=1}^{n-1} O_j O_{n-1}.
    production[-1] = O[-2] * O[:-1].sum()
    derivative = gamma * production - gamma * O * O.sum() - delta * O
    derivative[0] = -gamma * O[0] ** 2 - delta * O[0]
    derivative[-1] = gamma * production[-1] - delta * O[-1]
    return derivative


def simulate(gamma, delta, O0, t_eval):
    O0 = np.asarray(O0, dtype=float)
    t_eval = np.asarray(t_eval, dtype=float)
    if O0.ndim != 1 or O0.size < 2 or not np.all(np.isfinite(O0)) or np.any(O0 < 0):
        raise ValueError("O0 must contain at least two finite, nonnegative compartments")
    if not np.isfinite(gamma) or not np.isfinite(delta) or gamma < 0 or delta < 0:
        raise ValueError("Fusion and death rates must be finite and nonnegative")
    if t_eval.ndim != 1 or t_eval.size < 2 or not np.all(np.isfinite(t_eval)) or np.any(np.diff(t_eval) <= 0):
        raise ValueError("Times must be finite and strictly increasing")
    return solve_ivp(rhs, (t_eval[0], t_eval[-1]), O0,
                     args=(gamma, delta), t_eval=t_eval, method="Radau",
                     rtol=1e-6, atol=1e-8)


def total_osteoclasts(O):
    return np.sum(O, axis=-1)


def mean_nuclei(O):
    O = np.asarray(O)
    weights = np.arange(1, O.shape[-1] + 1)
    total = total_osteoclasts(O)
    return np.divide(np.sum(weights * O, axis=-1), total,
                     out=np.full_like(total, np.nan, dtype=float), where=total > 0)


def state_jacobian(O, gamma, delta):
    """Exact derivative of the printed equations with respect to compartments."""
    n = O.size
    i, j = np.indices((n, n))
    production = 2 * O[np.clip(i - j - 1, 0, n - 1)] * (j < i)
    jac = gamma * (production - O[:, None])
    jac[np.diag_indices(n)] -= gamma * O.sum() + delta
    jac[0] = 0
    jac[0, 0] = -2 * gamma * O[0] - delta
    jac[-1] = 0
    jac[-1, :-1] = gamma * O[-2]
    jac[-1, -2] += gamma * O[:-1].sum()
    jac[-1, -1] = -delta
    return jac


def simulate_sensitivities(gamma, delta, O0, t_eval):
    """Integrate state and derivatives with respect to all log10 parameters.

    One augmented solve replaces 53 separate solves for a numerical gradient.
    DOP853 uses explicit stages, avoiding a dense 2650-state implicit solve.
    """
    O0 = np.asarray(O0, dtype=float)
    n = O0.size
    log_factor = np.log(10.)
    initial = np.zeros((n, n + 2))
    initial[:, 2:] = np.diag(log_factor * O0)
    evaluations = 0

    def augmented_rhs(t, state):
        nonlocal evaluations
        evaluations += 1
        if evaluations > 5000 or not np.all(np.isfinite(state)) or np.max(np.abs(state[:n])) > 1e10:
            raise RuntimeError("Trial trajectory exceeded the integration work limit")
        O = state[:n]
        S = state[n:].reshape(n, n + 2)
        derivative = rhs(t, O, gamma, delta)
        sensitivity = np.einsum("ij,jk->ik", state_jacobian(O, gamma, delta), S)
        sensitivity[:, 0] += log_factor * gamma * rhs(t, O, 1., 0.)
        sensitivity[:, 1] -= log_factor * delta * O
        return np.r_[derivative, sensitivity.ravel()]

    sol = solve_ivp(augmented_rhs, (t_eval[0], t_eval[-1]),
                    np.r_[O0, initial.ravel()], t_eval=t_eval,
                    method="DOP853", rtol=1e-7, atol=1e-9)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y[:n].T, sol.y[n:].T.reshape(-1, n, n + 2)
