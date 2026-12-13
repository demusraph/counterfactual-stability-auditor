import unittest
import numpy as np
from src.counterfactual_stability_auditor.core import StabilityEngine
from src.counterfactual_stability_auditor.models import AuditRequest

class TestStabilityEngine(unittest.TestCase):
    """Exhaustive test suite for the StabilityEngine core logic."""

    def setUp(self):
        self.engine = StabilityEngine()
        self.sample_dim = 3
        self.center = np.array([0.5, 0.5, 0.5])
        self.ref_data = np.random.rand(100, 3)

    def test_perturbation_generation_shape(self):
        """Verify that perturbation generation produces the correct output dimensions."""
        count = 50
        perturbations = self.engine.generate_perturbations(self.center, 0.1, count)
        self.assertEqual(perturbations.shape, (count, self.sample_dim))

    def test_perturbation_variance(self):
        """Verify that generated perturbations respect the provided radius (std dev)."""
        radius = 0.2
        count = 1000
        perturbations = self.engine.generate_perturbations(self.center, radius, count)
        std_dev = np.std(perturbations - self.center)
        self.assertAlmostEqual(std_dev, radius, delta=0.05)

    def test_manifold_distances_non_negative(self):
        """Verify that Mahalanobis distances are always non-negative."""
        samples = np.random.rand(10, 3)
        distances = self.engine.compute_manifold_distances(samples, self.ref_data)
        self.assertTrue(np.all(distances >= 0))

    def test_manifold_distances_identity(self):
        """Verify distance is zero when sample is exactly the mean of reference data."""
        mean_vec = np.mean(self.ref_data, axis=0)
        distances = self.engine.compute_manifold_distances(np.array([mean_vec]), self.ref_data)
        self.assertAlmostEqual(distances[0], 0.0, places=5)

    def test_calculate_metrics_perfect_stability(self):
        """Verify metrics when all samples are valid and within manifold threshold."""
        mask = np.ones(100)
        distances = np.zeros(100)
        metrics = self.engine.calculate_metrics(mask, distances)
        self.assertEqual(metrics["arrr"], 1.0)
        self.assertEqual(metrics["stability_score"], 1.0)

    def test_calculate_metrics_total_failure(self):
        """Verify metrics when all samples are invalid."""
        mask = np.zeros(100)
        distances = np.zeros(100)
        metrics = self.engine.calculate_metrics(mask, distances)
        self.assertEqual(metrics["arrr"], 0.0)
        self.assertEqual(metrics["stability_score"], 0.0)

    def test_manifold_violation_ratio_calculation(self):
        """Verify MVR correctly identifies samples exceeding the threshold."""
        distances = np.array([1.0, 2.0, 4.0, 5.0])
        threshold = 3.0
        metrics = self.engine.calculate_metrics(np.ones(4), distances, threshold=threshold)
        self.assertEqual(metrics["manifold_violation_ratio"], 0.5)

    def test_audit_request_validation_finite(self):
        """Verify Pydantic model rejects non-finite input data."""
        with self.assertRaises(ValueError):
            AuditRequest(
                reference_data=[[float('inf'), 0.0]],
                counterfactual_vector=[0.0, 0.0],
                target_class=1
            )

    def test_audit_request_bounds(self):
        """Verify Pydantic model enforces perturbation radius constraints."""
        with self.assertRaises(ValueError):
            AuditRequest(
                reference_data=[[0.0, 0.0]],
                counterfactual_vector=[0.0, 0.0],
                target_class=1,
                perturbation_radius=5.0  # Exceeds max 2.0
            )

    def test_stability_score_penalty_logic(self):
        """Verify that high manifold distances penalize the stability score."""
        mask = np.ones(10)
        # High distances should result in a stability score < 1.0
        distances = np.array([10.0] * 10)
        metrics = self.engine.calculate_metrics(mask, distances, threshold=1.0)
        self.assertLess(metrics["stability_score"], 1.0)
        self.assertGreater(metrics["stability_score"], 0.0)

if __name__ == "__main__":
    unittest.main()