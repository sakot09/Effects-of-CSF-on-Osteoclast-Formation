import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "new code"))

from bootstrap import bootstrap_gamma
from compare import compare_gamma
from fitting import fit_global
from data_io import load_figure4_5, load_figure6
from plotting import plot_fit

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def run_condition(with_csf, n_starts, n_boot, seed):
    label = "with CSF" if with_csf else "without CSF"
    t, y_total, y_nuclei = load_figure4_5(with_csf)
    y_f6 = load_figure6(with_csf)

    gamma, O0, opt_result = fit_global(t, y_total, y_nuclei, y_f6, maxfun=max(1000, n_starts * 1000))
    print(f"{label}: gamma = {gamma:.6g} (converged: {opt_result.success})", flush=True)

    suffix = "with_csf" if with_csf else "without_csf"
    with open(os.path.join(RESULTS_DIR, f"point_estimate_{suffix}.txt"), "w") as f:
        f.write(f"{'WITH' if with_csf else 'WITHOUT'} CSF: gamma = {gamma}\n")
        f.write(f"converged: {opt_result.success}\n")

    checkpoint_path = os.path.join(RESULTS_DIR, f"bootstrap_{suffix}.txt")
    gammas_boot = bootstrap_gamma(t, y_total, y_nuclei, y_f6, gamma, O0, n_boot=n_boot, n_starts=max(3, n_starts // 4),
                                   seed=seed, checkpoint_path=checkpoint_path)

    plot_fit(t, y_total, y_nuclei, gamma, O0, label=label,
              color="blue" if with_csf else "red",
              out_path=os.path.join(RESULTS_DIR, f"fit_{suffix}.png"))

    return gamma, gammas_boot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-starts", type=int, default=20)
    parser.add_argument("--n-boot", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    gamma_with, boot_with = run_condition(True, args.n_starts, args.n_boot, args.seed)
    gamma_without, boot_without = run_condition(False, args.n_starts, args.n_boot, args.seed + 1)

    stat, p_value = compare_gamma(boot_with, boot_without)

    with open(os.path.join(RESULTS_DIR, "results.txt"), "w") as f:
        f.write(f"WITH CSF: gamma = {gamma_with}\n")
        f.write(f"WITHOUT CSF: gamma = {gamma_without}\n")

    with open(os.path.join(RESULTS_DIR, "mannwhitney.txt"), "w") as f:
        f.write(f"Mann-Whitney U stat: {stat}\n")
        f.write(f"p-value: {p_value}\n")

    print(f"Mann-Whitney U: stat={stat:.4g}, p={p_value:.4g}")


if __name__ == "__main__":
    main()
