import unittest
import numpy as np
from src.counterfactual_stability_auditor.core import StabilityEngine
from src.counterfactual_stability_auditor.models import AuditRequest

class TestBoundaries(unittest.TestCase):
    """Exhaustive boundary testing for stability engine and validation logic."""

    def setUp(self):
        self.engine = StabilityEngine()
        self.ref_data = np.array([[1.0, 2.0], [1.1, 2.1], [0.9, 1.9]])

    def test_perturbation_zero_radius(self):
        """Test that zero radius results in identical points."""
        center = np.array([0.5, 0.5])
        samples = self.engine.generate_perturbations(center, 0.0, 10)
        np.testing.assert_array_almost_equal(samples, np.tile(center, (10, 1)))

    def test_manifold_distance_identical_samples(self):
        """Test distance calculation when samples are identical to mean."""
        mean_vec = np.mean(self.ref_data, axis=0)
        samples = np.array([mean_vec, mean_vec])
        distances = self.engine.compute_manifold_distances(samples, self.ref_data)
        np.testing.assert_array_almost_equal(distances, np.array([0.0, 0.0]))

    def test_audit_request_negative_target_class(self):
        """Test Pydantic validation for negative target class."""
        with self.assertRaises(ValueError):
            AuditRequest(
                reference_data=[[1.0]],
                counterfactual_vector=[1.0],
                target_class=-1
            )

    def test_audit_request_invalid_radius(self):
        """Test Pydantic validation for radius boundaries (gt 0, le 2.0)."""
        with self.assertRaises(ValueError):
            AuditRequest(
                reference_data=[[1.0]],
                counterfactual_vector=[1.0],
                target_class=0,
                perturbation_radius=2.1
            )

    def test_audit_request_non_finite_input(self):
        """Test validation for NaN/Inf inputs."""
        with self.assertRaises(ValueError):
            AuditRequest(
                reference_data=[[float('inf')]],
                counterfactual_vector=[1.0],
                target_class=0
            )

    def test_calculate_metrics_zero_validity(self):
        """Test metrics aggregation with zero validity mask."""
        mask = np.array([0, 0, 0])
        dist = np.array([1.0, 1.0, 1.0])
        metrics = self.engine.calculate_metrics(mask, dist, threshold=3.0)
        self.assertEqual(metrics["arrr"], 0.0)
        self.assertEqual(metrics["stability_score"], 0.0)

    def test_calculate_metrics_high_violation(self):
        """Test penalty application when distances exceed threshold."""
        mask = np.array([1, 1])
        dist = np.array([10.0, 10.0])
        metrics = self.engine.calculate_metrics(mask, dist, threshold=3.0)
        # Penalty = exp(-0.5 * (10 - 3)) = exp(-3.5)
        expected_penalty = np.exp(-3.5)
        self.assertAlmostEqual(metrics["stability_score"], expected_penalty)

    def test_single_element_reference_data(self):
        """Test manifold distance with minimal reference data (singular covariance)."""
        ref = np.array([[1.0, 1.0]])
        samples = np.array([[1.0, 1.0]])
        # Should not raise error due to pinv usage
        distances = self.engine.compute_manifold_distances(samples, ref)
        self.assertEqual(len(distances), 1)

    def test_large_sample_count_boundary(self):
        """Test upper boundary of sample count."""
        req = AuditRequest(
            reference_data=[[1.0]],
            counterfactual_vector=[1.0],
            target_class=0,
            sample_count=5000
        )
        self.assertEqual(req.sample_count, 5000)

    def test_uniform_reference_data(self):
        """Test stability engine behavior with zero-variance data."""
        ref = np.array([[1.0, 1.0], [1.0, 1.0]])
        samples = np.array([[1.0, 1.0]])
        # pinv should handle zero variance gracefully
        distances = self.engine.compute_manifold_distances(samples, ref)
        self.assertTrue(np.all(np.isfinite(distances)))

if __name__ == "__main__":
    unittest.main()