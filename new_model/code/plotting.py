import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from figure6 import BIN_LABELS, bin_distribution
from fitting import log_counts
from model import mean_nuclei, simulate, total_osteoclasts


def plot_fit(t, y_total, y_nuclei, y_f6, gamma, delta, O0, label, color, out_path):
    times = np.unique(np.r_[np.linspace(t[0], t[-1], 200), 16.0])
    sol = simulate(gamma, delta, O0, times)
    if not sol.success:
        raise RuntimeError("Cannot plot an unsuccessful simulation")
    O = sol.y.T
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, observed, predicted, ylabel, title in (
        (axes[0], log_counts(y_total), log_counts(total_osteoclasts(O)),
         "log₁₀(total osteoclasts + 1)", "Figure 4"),
        (axes[1], y_nuclei, mean_nuclei(O), "Mean nuclei per osteoclast", "Figure 5"),
    ):
        ax.plot(t, observed, "o", color=color, label=f"{label} data")
        ax.plot(times, predicted, color=color, label=f"{label} model")
        ax.set(xlabel="Time (hours)", ylabel=ylabel, title=title)
        ax.legend()
    ax = axes[2]
    ax.plot(BIN_LABELS, log_counts(y_f6), "o", color=color, label=f"{label} data")
    ax.plot(BIN_LABELS, log_counts(bin_distribution(O[np.searchsorted(times, 16.0)])),
            color=color, label=f"{label} model")
    ax.set(xlabel="Nuclei per osteoclast", ylabel="log₁₀(number of osteoclasts + 1)",
           title="Figure 6 (16 hours)")
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
