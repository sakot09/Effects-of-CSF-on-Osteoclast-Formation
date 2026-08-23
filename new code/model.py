import numpy as np
from scipy.integrate import solve_ivp


def rhs(t, O, gamma):
    n = O.shape[0]
    total = O.sum()

    conv = np.convolve(O, O)

    production = np.zeros(n)
    production[1:] = conv[: n - 1]

    destruction = gamma * O * total
    destruction[0] = gamma * O[0] ** 2
    destruction[-1] = 0.0

    return gamma * production - destruction


def simulate(gamma, O0, t_eval):
    O0 = np.asarray(O0, dtype=float)
    sol = solve_ivp(rhs, (t_eval[0], t_eval[-1]), O0, args=(gamma,), t_eval=t_eval, method="Radau")
    return sol


def total_osteoclasts(O):
    return np.sum(O, axis=-1)


def mean_nuclei(O):
    n = O.shape[-1]
    weights = np.arange(1, n + 1)
    return np.sum(weights * O, axis=-1) / np.sum(O, axis=-1)
