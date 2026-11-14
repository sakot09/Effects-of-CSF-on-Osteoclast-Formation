import numpy as np
from scipy.stats import mannwhitneyu


def compare_gamma(gammas_with_csf, gammas_without_csf):
    samples = [np.asarray(x, dtype=float) for x in (gammas_with_csf, gammas_without_csf)]
    if any(x.ndim != 1 or x.size == 0 or not np.all(np.isfinite(x)) for x in samples):
        raise ValueError("Comparison requires nonempty, finite one-dimensional samples")
    stat, p_value = mannwhitneyu(*samples, alternative="two-sided")
    return stat, p_value


def compare_parameters(rates_with_csf, rates_without_csf):
    samples = [np.asarray(x, dtype=float) for x in (rates_with_csf, rates_without_csf)]
    if any(x.ndim != 2 or x.shape[1] != 2 for x in samples):
        raise ValueError("Expected paired gamma/delta columns")
    return {name: compare_gamma(samples[0][:, i], samples[1][:, i])
            for i, name in enumerate(("gamma", "delta"))}
