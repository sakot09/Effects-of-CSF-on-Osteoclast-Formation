import argparse
import os
import sys
import warnings
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "new_model", "code"))

from bootstrap import bootstrap_parameters
from compare import compare_parameters
from fitting import fit, fit_global
from data_io import load_figure4_5, load_figure6

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "new_model", "results")


def run_condition(with_csf, n_starts, n_boot, seed, maxiter=1000, global_search=False, results_dir=RESULTS_DIR, workers=1, resume=True, bootstrap_starts=1):
    os.makedirs(results_dir, exist_ok=True)
    label = "with CSF" if with_csf else "without CSF"
    t, y_total, y_nuclei = load_figure4_5(with_csf)
    y_f6 = load_figure6(with_csf)
    started = time.perf_counter()
    print(f"Fitting {label}: {n_starts} start(s), up to {maxiter} iterations each...", flush=True)
    if global_search:
        gamma, delta, O0, result = fit_global(t, y_total, y_nuclei, y_f6,
                                             maxfun=max(1000, n_starts * 1000), seed=seed, maxiter=maxiter)
    else:
        gamma, delta, O0, result = fit(t, y_total, y_nuclei, y_f6,
                                      n_starts=n_starts, rng=seed, maxiter=maxiter)
    print(f"{label}: gamma={gamma:.6g}, delta={delta:.6g}, SSR={result.fun:.6g} (converged: {result.success}, {time.perf_counter() - started:.1f}s)", flush=True)
    suffix = "with_csf" if with_csf else "without_csf"
    with open(os.path.join(results_dir, f"point_estimate_{suffix}.txt"), "w") as f:
        f.write(f"gamma = {gamma}\ndelta = {delta}\nSSR = {result.fun}\n")
        f.write(f"converged: {result.success}\nmessage: {result.message}\n")
    np.savetxt(os.path.join(results_dir, f"initial_compartments_{suffix}.csv"),
               np.column_stack((np.arange(1, O0.size + 1), O0)),
               delimiter=",", header="nuclei,initial_count", comments="")
    # Keep Matplotlib/font initialization out of bootstrap workers and --help.
    from plotting import plot_fit
    plot_fit(t, y_total, y_nuclei, y_f6, gamma, delta, O0, label=label,
             color="blue" if with_csf else "red",
             out_path=os.path.join(results_dir, f"fit_{suffix}.png"))
    if n_boot and not result.success:
        raise RuntimeError("Point estimate did not converge; inspect the saved fit and increase --maxiter before bootstrapping")
    if not result.success:
        warnings.warn(f"{label} point estimate did not converge: {result.message}", RuntimeWarning)
    rates_boot = bootstrap_parameters(
        t, y_total, y_nuclei, y_f6, gamma, delta, O0, n_boot=n_boot,
        n_starts=bootstrap_starts, seed=seed, maxiter=maxiter, workers=workers, resume=resume,
        checkpoint_path=os.path.join(results_dir, f"bootstrap_rates_{suffix}.txt")) if n_boot else np.empty((0, 2))
    if n_boot:
        with open(os.path.join(results_dir, f"bootstrap_summary_{suffix}.txt"), "w") as f:
            for i, name in enumerate(("gamma", "delta")):
                lower, median, upper = np.percentile(rates_boot[:, i], [2.5, 50, 97.5])
                at_bound = np.mean((rates_boot[:, i] <= 1.001e-8) | (rates_boot[:, i] >= .999))
                line = f"{name}: bootstrap median={median:.6g}, 95% percentile interval=[{lower:.6g}, {upper:.6g}], at rate bounds={at_bound:.1%}"
                print(line, flush=True)
                f.write(line + "\n")
    return (gamma, delta), rates_boot


def main():
    parser = argparse.ArgumentParser(description="Fit fusion/death rates and 50 initial compartments for each CSF condition")
    parser.add_argument("--n-starts", type=int, default=None,
                        help="Optimization starts per condition (default: 3; preview: 1)")
    parser.add_argument("--n-boot", type=int, default=None,
                        help="Bootstrap refits per condition (default: 200; preview: 0)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--maxiter", type=int, default=None,
                        help="Iterations per fit (default: 1500; preview: 3)")
    parser.add_argument("--preview", action="store_true", help="Quick approximate plots; skip bootstrap and U tests")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1),
                        help="Parallel bootstrap workers (default: up to 4)")
    parser.add_argument("--bootstrap-starts", type=int, default=1,
                        help="Starts per bootstrap refit (default: 1, warm-started at the point fit)")
    parser.add_argument("--fresh", action="store_true", help="Restart bootstrap instead of resuming matching checkpoints")
    parser.add_argument("--global-search", action="store_true")
    parser.add_argument("--results-dir", default=RESULTS_DIR)
    args = parser.parse_args()
    if args.n_starts is None:
        args.n_starts = 1 if args.preview else 3
    if args.n_boot is None:
        args.n_boot = 0 if args.preview else 200
    if args.maxiter is None:
        args.maxiter = 3 if args.preview else 1500
    if args.preview and (args.n_boot or args.global_search):
        parser.error("Preview mode requires --n-boot 0 and no --global-search")
    if args.results_dir == RESULTS_DIR and args.preview:
        args.results_dir = os.path.join(RESULTS_DIR, "preview")
    if args.workers < 1 or args.bootstrap_starts < 1:
        parser.error("workers and bootstrap-starts must be positive")
    if args.n_starts < 1 or args.n_boot < 0 or args.maxiter < 1 or args.seed < 0:
        parser.error("n-starts/maxiter must be positive; n-boot/seed must be nonnegative")
    os.makedirs(args.results_dir, exist_ok=True)
    rates_with, boot_with = run_condition(True, args.n_starts, args.n_boot, args.seed,
                                         args.maxiter, args.global_search, args.results_dir, args.workers, not args.fresh, args.bootstrap_starts)
    rates_without, boot_without = run_condition(False, args.n_starts, args.n_boot, args.seed + 1,
                                               args.maxiter, args.global_search, args.results_dir, args.workers, not args.fresh, args.bootstrap_starts)
    with open(os.path.join(args.results_dir, "results.txt"), "w") as f:
        for label, (gamma, delta) in (("WITH CSF", rates_with), ("WITHOUT CSF", rates_without)):
            f.write(f"{label}: gamma = {gamma}, delta = {delta}\n")
    comparison_path = os.path.join(args.results_dir, "mannwhitney.txt")
    with open(comparison_path, "w") as f:
        if args.n_boot:
            f.write("U tests compare fitted bootstrap distributions, not independent biological replicates.\n")
            for name, (stat, p_value) in compare_parameters(boot_with, boot_without).items():
                line = f"{name}: Mann-Whitney U stat={stat}, two-sided p-value={p_value}"
                f.write(line + "\n")
                print(line)
        else:
            f.write("Not performed: bootstrapping disabled (--n-boot 0).\n")


if __name__ == "__main__":
    main()
