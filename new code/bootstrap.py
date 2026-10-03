import numpy as np

from fitting import bin_distribution, fit
from model import mean_nuclei, simulate, total_osteoclasts


def bootstrap_gamma(t, y_total, y_nuclei, y_f6, gamma0, O0, n_boot=200, n_starts=5, seed=None, checkpoint_path=None):
    rng = np.random.default_rng(seed)
    n_points = len(t)
    n_bins = len(y_f6)
    t16_idx = int(np.nonzero(np.asarray(t) == 16)[0][0])

    sol = simulate(gamma0, O0, t)
    O = sol.y.T
    pred_total = total_osteoclasts(O)
    pred_nuclei = mean_nuclei(O)
    pred_f6 = bin_distribution(O[t16_idx])
    resid_total = y_total - pred_total
    resid_nuclei = y_nuclei - pred_nuclei
    resid_f6 = y_f6 - pred_f6

    gammas = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n_points, size=n_points)
        idx_f6 = rng.integers(0, n_bins, size=n_bins)
        y_total_b = pred_total + resid_total[idx]
        y_nuclei_b = pred_nuclei + resid_nuclei[idx]
        y_f6_b = pred_f6 + resid_f6[idx_f6]

        gamma, _, _ = fit(t, y_total_b, y_nuclei_b, y_f6_b, n_starts=n_starts, rng=rng)
        gammas[b] = gamma

        if checkpoint_path is not None:
            np.savetxt(checkpoint_path, gammas[: b + 1])
            print(f"  bootstrap {b + 1}/{n_boot}: gamma = {gamma:.6g}", flush=True)

    return gammas
