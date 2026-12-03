import unittest

import numpy as np

from fpt_workbench import (
    build_distribution_catalog,
    build_target,
    calc_exact_moments_no_stay,
    calc_fpt_pdf_m1,
    effective_potential,
    generate_parity_target,
    mean_cdf_l1_and_ks,
    optimize_weights,
)


class FirstPassageCoreTests(unittest.TestCase):
    def test_single_site_propagator_matches_exact_moments(self):
        probability = 0.4
        weights = [probability]
        mean, variance = calc_exact_moments_no_stay(weights)
        pdf = calc_fpt_pdf_m1(weights, 401)
        times = np.arange(1, pdf.size + 1)

        self.assertAlmostEqual(float(pdf.sum()), 1.0, places=12)
        self.assertTrue(np.all(pdf[1::2] == 0.0))
        self.assertAlmostEqual(float(np.dot(times, pdf)), mean, places=10)
        self.assertAlmostEqual(float(np.dot((times - mean) ** 2, pdf)), variance, places=9)

    def test_multi_site_propagator_matches_exact_moments(self):
        weights = [0.35, 0.55, 0.75]
        mean, variance = calc_exact_moments_no_stay(weights)
        pdf = calc_fpt_pdf_m1(weights, 3001)
        times = np.arange(1, pdf.size + 1)

        self.assertAlmostEqual(float(pdf.sum()), 1.0, places=12)
        self.assertAlmostEqual(float(np.dot(times, pdf)), mean, places=10)
        self.assertAlmostEqual(float(np.dot((times - mean) ** 2, pdf)), variance, places=9)

    def test_target_is_normalized_and_uses_only_allowed_parity(self):
        target = generate_parity_target(
            lambda time: -((time - 20.0) / 5.0) ** 2,
            n=4,
            absolute_cap=100,
        )
        self.assertAlmostEqual(float(target.pmf.sum()), 1.0)
        self.assertTrue(np.all(target.pmf[::2] == 0.0))
        self.assertEqual(target.mean, float(np.dot(
            np.arange(1, target.pmf.size + 1), target.pmf
        )))
        self.assertFalse(target.hit_cap)

    def test_distribution_catalog_retains_all_nine_families(self):
        catalog = build_distribution_catalog()
        self.assertEqual(len(catalog), 9)
        self.assertEqual(catalog[0].parameters[0].default, 4.0)
        self.assertEqual(catalog[-1].parameters[2].default, 8000.0)
        for spec in catalog:
            target = build_target(
                spec.name,
                tuple(parameter.default for parameter in spec.parameters),
                n=4,
                absolute_cap=100,
            )
            self.assertAlmostEqual(float(target.pmf.sum()), 1.0)

    def test_metrics_and_effective_potential(self):
        target_cdf = np.array([0.0, 0.5, 0.5, 1.0])
        l1, ks, mass = mean_cdf_l1_and_ks(
            [0.0, 0.5, 0.0, 0.5], target_cdf, n=2
        )
        self.assertEqual((l1, ks, mass), (0.0, 0.0, 1.0))
        potential = effective_potential([0.25, 0.75])
        self.assertEqual(potential.shape, (3,))
        self.assertAlmostEqual(potential[2], 0.0)

    def test_optimizer_custom_loss_receives_documented_context(self):
        weights = [0.35, 0.55, 0.75]
        target = generate_parity_target(
            lambda time: -((time - 18.0) / 8.0) ** 2,
            n=len(weights),
            absolute_cap=100,
        )
        received = []

        def custom_loss(context):
            received.append(context)
            self.assertEqual(context.stage, "full_distribution")
            self.assertEqual(context.user_data["offset"], 0.2)
            self.assertEqual(context.target_pmf.shape, context.fpt_pmf.shape)
            self.assertEqual(context.target_mean, target.mean)
            self.assertEqual(context.target_cv, target.cv)
            self.assertFalse(context.weights.flags.writeable)
            return context.cdf_l1 + context.user_data["offset"] * context.cv

        options = dict(
            stage1_iterations=3,
            stage2_iterations=4,
            draw_stride=1,
            seed=8,
            loss_function=custom_loss,
            loss_data={"offset": 0.2},
        )
        first = optimize_weights(weights, target, **options)
        second = optimize_weights(weights, target, **options)

        self.assertGreaterEqual(len(received), 5)
        np.testing.assert_array_equal(first.weights, second.weights)
        self.assertAlmostEqual(first.loss, second.loss)
        np.testing.assert_allclose(np.sort(first.weights), np.sort(weights))

    def test_optimizer_rejects_nonfinite_custom_loss(self):
        target = generate_parity_target(
            lambda time: -((time - 18.0) / 8.0) ** 2,
            n=3,
            absolute_cap=100,
        )
        with self.assertRaisesRegex(ValueError, "finite scalar"):
            optimize_weights(
                [0.35, 0.55, 0.75],
                target,
                stage1_iterations=0,
                stage2_iterations=1,
                loss_function=lambda _context: float("nan"),
            )


if __name__ == "__main__":
    unittest.main()
