"""Deterministic, parallel residual bootstrap with resumable checkpoints."""
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from fitting import fit
from figure6 import bin_distribution
from model import mean_nuclei, simulate, total_osteoclasts


def _bootstrap_one(index, seed, t, predictions, residuals, theta0, n_starts, maxiter):
    # Independent seeds make results invariant to worker count and resume order.
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    idx = rng.integers(0, len(t), size=len(t))
    idx_f6 = rng.integers(0, len(predictions[2]), size=len(predictions[2]))
    observations = [predictions[0] + residuals[0][idx],
                    predictions[1] + residuals[1][idx],
                    predictions[2] + residuals[2][idx_f6]]
    estimate = fit(t, *observations, n_starts=n_starts, rng=rng,
                   initial_theta=theta0, maxiter=maxiter)
    if not estimate[-1].success:
        # Retry this same dataset instead of discarding a difficult replicate.
        estimate = fit(t, *observations, n_starts=n_starts, rng=rng,
                       initial_theta=estimate[-1].x, maxiter=maxiter * 3)
    if not estimate[-1].success:
        raise RuntimeError(f"Bootstrap {index + 1} did not converge: {estimate[-1].message}. "
                           "Completed samples are saved; increase --maxiter and rerun.")
    return index, [float(estimate[0]), float(estimate[1])]


def bootstrap_parameters(t, y_total, y_nuclei, y_f6, gamma0, delta0, O0,
                         n_boot=200, n_starts=1, seed=None, checkpoint_path=None,
                         maxiter=1000, workers=1, resume=True):
    """Centered residual bootstrap; return paired [gamma, delta] columns.

    Total/mean residual pairs are sampled together, Figure 6 separately.
    Additive synthetic observations are not clipped. All 52 parameters are
    refitted. Failed replicates are retried, never silently dropped.
    """
    if n_boot < 0 or workers < 1:
        raise ValueError("n_boot must be nonnegative and workers positive")
    seed = int(np.random.SeedSequence().entropy) if seed is None else int(seed)
    if n_boot == 0:
        return np.empty((0, 2))
    t = np.asarray(t)
    times = np.unique(np.append(t, 16.0))
    sol = simulate(gamma0, delta0, O0, times)
    if not sol.success or not np.all(np.isfinite(sol.y)):
        raise RuntimeError("Cannot bootstrap an unsuccessful baseline simulation")
    O = sol.y.T
    indices = np.searchsorted(times, t)
    predictions = [total_osteoclasts(O[indices]), mean_nuclei(O[indices]),
                   bin_distribution(O[np.searchsorted(times, 16.0)])]
    residuals = [np.asarray(y) - p for y, p in zip((y_total, y_nuclei, y_f6), predictions)]
    residuals = [r - r.mean() for r in residuals]
    theta0 = np.log10(np.r_[gamma0, delta0, O0])
    hasher = hashlib.sha256()
    for array in (t, y_total, y_nuclei, y_f6, theta0):
        hasher.update(np.asarray(array, dtype='<f8').tobytes())
    for name in ('model.py', 'fitting.py', 'figure6.py', 'bootstrap.py'):
        hasher.update(Path(__file__).with_name(name).read_bytes())
    signature = {'input_hash': hasher.hexdigest(), 'seed': seed, 'n_starts': n_starts}
    state_path = Path(str(checkpoint_path) + '.json') if checkpoint_path else None
    samples = {}
    if resume and state_path and state_path.exists():
        state = json.loads(state_path.read_text())
        if state['signature'] != signature:
            raise ValueError("Bootstrap checkpoint belongs to different inputs/settings. Use --fresh or a new --results-dir.")
        samples = {int(i): rate for i, rate in state['samples'].items()}
        if any(len(rate) != 2 or not np.all(np.isfinite(rate)) or np.any(np.asarray(rate) <= 0)
               for rate in samples.values()):
            raise ValueError("Invalid bootstrap checkpoint")
    pending = [i for i in range(n_boot) if i not in samples]
    start = time.perf_counter()
    completed_this_run = 0
    print(f"  bootstrap: {n_boot - len(pending)}/{n_boot} cached, {workers} worker(s)", flush=True)

    def save(index, rates):
        nonlocal completed_this_run
        samples[index] = rates
        completed_this_run += 1
        selected = [samples[i] for i in sorted(samples) if i < n_boot]
        if state_path:
            state_path.parent.mkdir(parents=True, exist_ok=True)
            temp = state_path.with_suffix('.json.tmp')
            temp.write_text(json.dumps({'signature': signature, 'samples': samples}))
            os.replace(temp, state_path)
            np.savetxt(checkpoint_path, selected, header="gamma delta")
        seconds_per_sample = (time.perf_counter() - start) / completed_this_run
        remaining = n_boot - len(selected)
        print(f"  bootstrap {len(selected)}/{n_boot}: gamma={rates[0]:.6g}, delta={rates[1]:.6g}; "
              f"estimated remaining {remaining * seconds_per_sample:.0f}s", flush=True)

    arguments = (seed, t, predictions, residuals, theta0, n_starts, maxiter)
    if workers == 1:
        for i in pending:
            save(*_bootstrap_one(i, *arguments))
    elif pending:
        with ProcessPoolExecutor(max_workers=min(workers, len(pending))) as executor:
            futures = [executor.submit(_bootstrap_one, i, *arguments) for i in pending]
            try:
                for future in as_completed(futures):
                    save(*future.result())
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
    rates = np.asarray([samples[i] for i in range(n_boot)])
    if checkpoint_path:
        np.savetxt(checkpoint_path, rates, header="gamma delta")
    return rates
