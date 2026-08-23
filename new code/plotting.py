import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import mean_nuclei, simulate, total_osteoclasts


def plot_fit(t, y_total, y_nuclei, gamma, O0, label, color, out_path):
    sol = simulate(gamma, O0, t)
    O = sol.y.T
    total = total_osteoclasts(O)
    nuclei = mean_nuclei(O)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))

    ax1.plot(t, y_total, "o", color=color, label=f"{label} data")
    ax1.plot(t, total, color=color, label=f"{label} model")
    ax1.set_xlabel("Time (hours)")
    ax1.set_ylabel("Total Osteoclasts")
    ax1.set_title("Figure 4")
    ax1.legend()

    ax2.plot(t, y_nuclei, "o", color=color, label=f"{label} data")
    ax2.plot(t, nuclei, color=color, label=f"{label} model")
    ax2.set_xlabel("Time (hours)")
    ax2.set_ylabel("Mean Nuclei per Osteoclast")
    ax2.set_title("Figure 5")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)
