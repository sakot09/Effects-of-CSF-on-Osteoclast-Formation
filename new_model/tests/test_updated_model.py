import sys
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from model import rhs, state_jacobian, simulate, total_osteoclasts, mean_nuclei, simulate_sensitivities
from fitting import BOUNDS, _build_args, weighted_ssr, weighted_ssr_gradient, unpack, fit
from figure6 import bin_distribution
from bootstrap import bootstrap_parameters
from compare import compare_parameters


class UpdatedModelTests(unittest.TestCase):
    def test_printed_equations(self):
        O = np.array([2., 3., 5., 7.])
        gamma, delta = 0.1, 0.2
        expected = np.array([
            -gamma * 2**2 - delta * 2,
            gamma * 2**2 - gamma * 3 * 17 - delta * 3,
            gamma * (2*3 + 3*2) - gamma * 5 * 17 - delta * 5,
            gamma * (2+3+5) * 5 - delta * 7,
        ])
        np.testing.assert_allclose(rhs(0, O, gamma, delta), expected)

    def test_pure_death_analytic_solution(self):
        O0 = np.arange(1., 51.)
        times = np.array([0., 4., 16., 72.])
        sol = simulate(0, 0.03, O0, times)
        self.assertTrue(sol.success)
        np.testing.assert_allclose(sol.y, O0[:, None] * np.exp(-0.03 * times), rtol=2e-6)
        np.testing.assert_allclose(mean_nuclei(sol.y.T), mean_nuclei(O0), rtol=1e-6)

    def test_weighted_ssr_and_off_grid_16_hours(self):
        t = np.array([0., 8., 24.])
        O0 = np.linspace(1., 2., 50)
        theta = np.log10(np.r_[1e-4, 0.01, O0])
        times = np.array([0., 8., 16., 24.])
        O = simulate(1e-4, 0.01, O0, times).y.T
        total = total_osteoclasts(O[[0, 1, 3]])
        nuclei = mean_nuclei(O[[0, 1, 3]])
        f6 = bin_distribution(O[2])
        self.assertAlmostEqual(weighted_ssr(theta, *_build_args(t, total, nuclei, f6)), 0., places=15)
        original_total = total[0]
        original_bin = f6[2]
        total[0] += 3
        nuclei[1] += 4
        f6[2] = 0
        expected = (
            (np.log10((total[0] + 1) / (original_total + 1)) / np.ptp(np.log10(total + 1))) ** 2 / total.size
            + (4 / np.ptp(nuclei)) ** 2 / nuclei.size
            + (np.log10(original_bin + 1) / np.ptp(np.log10(f6 + 1))) ** 2 / f6.size
        )
        self.assertAlmostEqual(weighted_ssr(theta, *_build_args(t, total, nuclei, f6)), expected, places=9)

    def test_all_initial_compartments_are_fitted(self):
        self.assertEqual(len(BOUNDS), 52)
        gamma, delta, O0 = unpack(np.log10(np.r_[0.001, 0.02, np.arange(1., 51.)]))
        self.assertAlmostEqual(gamma, 0.001)
        self.assertAlmostEqual(delta, 0.02)
        np.testing.assert_allclose(O0, np.arange(1., 51.))

    def test_bins_cover_every_multinucleated_compartment_once(self):
        O = np.arange(1., 51.)
        self.assertEqual(bin_distribution(O).sum(), O[1:].sum())
        self.assertEqual(bin_distribution(O)[-1], O[-1])

    def test_bootstrap_returns_both_rates_and_warm_starts(self):
        O0 = np.ones(50)
        t = np.array([0., 16., 24.])
        O = simulate(0.001, 0.01, O0, t).y.T
        with patch('bootstrap.fit', return_value=(0.002, 0.03, O0, SimpleNamespace(success=True))) as mock:
            rates = bootstrap_parameters(t, total_osteoclasts(O), mean_nuclei(O),
                                         bin_distribution(O[1]), 0.001, 0.01, O0, n_boot=3, seed=2)
            np.testing.assert_allclose(rates, [[0.002, 0.03]] * 3)
            self.assertEqual(mock.call_args.kwargs['initial_theta'].size, 52)
        result = compare_parameters(rates, rates)
        self.assertEqual(set(result), {'gamma', 'delta'})
        self.assertEqual(result['delta'][1], 1.)

    def test_real_fit_and_bootstrap_on_exact_synthetic_data(self):
        O0 = np.linspace(1., 2., 50)
        gamma, delta = 1e-4, 0.01
        t = np.array([0., 4., 8., 16., 24., 48., 72.])
        O = simulate(gamma, delta, O0, t).y.T
        total, nuclei, f6 = total_osteoclasts(O), mean_nuclei(O), bin_distribution(O[3])
        estimate = fit(t, total, nuclei, f6, n_starts=1, rng=7,
                       initial_theta=np.log10(np.r_[gamma, delta, O0]), maxiter=20)
        self.assertTrue(estimate[-1].success)
        self.assertLess(estimate[-1].fun, 1e-10)
        samples = bootstrap_parameters(t, total, nuclei, f6, *estimate[:3],
                                       n_boot=1, n_starts=1, seed=7, maxiter=20)
        np.testing.assert_allclose(samples[0], [gamma, delta], rtol=1e-6)

    def test_state_jacobian_against_finite_difference(self):
        O = np.linspace(1., 3., 50)
        step = 1e-5
        numerical = np.column_stack([(rhs(0, O + row * step, .001, .02)
                                      - rhs(0, O - row * step, .001, .02)) / (2 * step)
                                     for row in np.eye(50)])
        np.testing.assert_allclose(state_jacobian(O, .001, .02), numerical, atol=1e-9)

    def test_sensitivity_gradient_matches_independent_radau_solves(self):
        t = np.array([0., 8., 16., 24.])
        theta = np.log10(np.r_[.0001, .01, np.linspace(1., 2., 50)])
        args = _build_args(t, np.linspace(80., 110., 4), np.linspace(5., 8., 4), np.arange(1., 15.))
        value, gradient = weighted_ssr_gradient(theta, *args)
        self.assertAlmostEqual(value / weighted_ssr(theta, *args), 1., places=6)
        for column in (0, 1, 2, 12, 50, 51):
            direction = np.eye(52)[column] * 1e-4
            numerical = (weighted_ssr(theta + direction, *args) - weighted_ssr(theta - direction, *args)) / 2e-4
            np.testing.assert_allclose(gradient[column], numerical, rtol=3e-4, atol=1e-3)

    def test_bootstrap_parallel_resume_and_input_validation(self):
        O0 = np.linspace(1., 2., 50)
        t = np.array([0., 16., 24.])
        O = simulate(.0001, .01, O0, t).y.T
        args = (t, total_osteoclasts(O), mean_nuclei(O), bin_distribution(O[1]), .0001, .01, O0)
        serial = bootstrap_parameters(*args, n_boot=2, seed=3, n_starts=1, workers=1)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = str(Path(directory) / 'samples.txt')
            parallel = bootstrap_parameters(*args, n_boot=2, seed=3, n_starts=1,
                                             workers=2, checkpoint_path=checkpoint)
            np.testing.assert_allclose(serial, parallel, rtol=1e-12)
            with patch('bootstrap._bootstrap_one', side_effect=AssertionError('Cached sample was refitted')):
                resumed = bootstrap_parameters(*args, n_boot=2, seed=3, n_starts=1,
                                               workers=1, checkpoint_path=checkpoint)
            np.testing.assert_array_equal(parallel, resumed)
            with self.assertRaisesRegex(ValueError, 'different inputs/settings'):
                bootstrap_parameters(*args, n_boot=2, seed=4, checkpoint_path=checkpoint)

    def test_death_rate_can_escape_near_zero_warm_start(self):
        O0 = np.linspace(1., 2., 50)
        t = np.array([0., 4., 8., 16., 24., 48., 72.])
        O = simulate(.0001, .02, O0, t).y.T
        estimate = fit(t, total_osteoclasts(O), mean_nuclei(O), bin_distribution(O[3]),
                       n_starts=1, initial_theta=np.log10(np.r_[.0001, 1e-8, O0]), maxiter=500)
        self.assertTrue(estimate[-1].success)
        self.assertGreater(estimate[1], .01)
        self.assertLess(estimate[-1].fun, 1e-3)

    def test_invalid_observations_fail_before_optimization(self):
        with self.assertRaises(ValueError):
            _build_args([0., 8.], [1., 2.], [1., 2.], np.ones(14))
        with self.assertRaises(ValueError):
            _build_args([0., 16.], [np.nan, 2.], [1., 2.], np.ones(14))
        with self.assertRaisesRegex(ValueError, "nonzero observed range"):
            _build_args([0., 16.], [1., 2.], [1., 2.], np.ones(14))


if __name__ == '__main__':
    unittest.main()
