import numpy as np

from fitting import fit
from model import mean_nuclei, simulate, total_osteoclasts


def bootstrap_gamma(t, y_total, y_nuclei, gamma0, O0, n_boot=200, n_starts=5, seed=None, checkpoint_path=None):
    rng = np.random.default_rng(seed)
    n_points = len(t)

    sol = simulate(gamma0, O0, t)
    O = sol.y.T
    pred_total = total_osteoclasts(O)
    pred_nuclei = mean_nuclei(O)
    resid_total = y_total - pred_total
    resid_nuclei = y_nuclei - pred_nuclei

    gammas = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n_points, size=n_points)
        y_total_b = pred_total + resid_total[idx]
        y_nuclei_b = pred_nuclei + resid_nuclei[idx]

        gamma, _, _ = fit(t, y_total_b, y_nuclei_b, n_starts=n_starts, rng=rng)
        gammas[b] = gamma

        if checkpoint_path is not None:
            np.savetxt(checkpoint_path, gammas[: b + 1])
            print(f"  bootstrap {b + 1}/{n_boot}: gamma = {gamma:.6g}", flush=True)

    return gammas
