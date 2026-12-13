import unittest
import numpy as np
from pydantic import ValidationError
from counterfactual_stability_auditor.models import AuditRequest
from counterfactual_stability_auditor.core import StabilityEngine

class TestValidation(unittest.TestCase):
    """Exhaustive test suite for schema enforcement and numerical stability."""

    def setUp(self):
        self.valid_data = {
            "reference_data": [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
            "counterfactual_vector": [0.2, 0.3],
            "target_class": 1,
            "perturbation_radius": 0.1,
            "sample_count": 100
        }

    def test_valid_schema_instantiation(self):
        """Ensure valid input passes Pydantic validation."""
        request = AuditRequest(**self.valid_data)
        self.assertEqual(request.target_class, 1)
        self.assertEqual(request.sample_count, 100)

    def test_invalid_target_class_negative(self):
        """Ensure target_class must be non-negative."""
        data = self.valid_data.copy()
        data["target_class"] = -1
        with self.assertRaises(ValidationError):
            AuditRequest(**data)

    def test_perturbation_radius_out_of_bounds(self):
        """Ensure perturbation_radius is strictly within (0, 2.0]."""
        data = self.valid_data.copy()
        data["perturbation_radius"] = 2.1
        with self.assertRaises(ValidationError):
            AuditRequest(**data)
        data["perturbation_radius"] = 0.0
        with self.assertRaises(ValidationError):
            AuditRequest(**data)

    def test_sample_count_out_of_bounds(self):
        """Ensure sample_count is strictly within (10, 5000]."""
        data = self.valid_data.copy()
        data["sample_count"] = 5
        with self.assertRaises(ValidationError):
            AuditRequest(**data)
        data["sample_count"] = 5001
        with self.assertRaises(ValidationError):
            AuditRequest(**data)

    def test_non_finite_input_detection(self):
        """Ensure non-finite values in vectors trigger validation error."""
        data = self.valid_data.copy()
        data["counterfactual_vector"] = [0.1, float('nan')]
        with self.assertRaises(ValidationError):
            AuditRequest(**data)

    def test_stability_engine_perturbation_shape(self):
        """Verify perturbation generation produces correct output dimensions."""
        center = np.array([0.5, 0.5])
        radius = 0.1
        count = 50
        samples = StabilityEngine.generate_perturbations(center, radius, count)
        self.assertEqual(samples.shape, (50, 2))

    def test_manifold_distance_calculation(self):
        """Verify Mahalanobis distance logic handles basic inputs."""
        ref = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
        samples = np.array([[0.5, 0.5]])
        distances = StabilityEngine.compute_manifold_distances(samples, ref)
        self.assertEqual(len(distances), 1)
        self.assertTrue(np.isfinite(distances[0]))

    def test_metric_aggregation_logic(self):
        """Verify metric calculation logic for stability scores."""
        mask = np.array([1, 1, 0, 0])
        dists = np.array([1.0, 1.0, 5.0, 5.0])
        metrics = StabilityEngine.calculate_metrics(mask, dists, threshold=3.0)
        self.assertEqual(metrics["arrr"], 0.5)
        self.assertEqual(metrics["manifold_violation_ratio"], 0.5)
        self.assertLessEqual(metrics["stability_score"], 0.5)

    def test_empty_reference_data_handling(self):
        """Ensure empty reference data is rejected by Pydantic."""
        data = self.valid_data.copy()
        data["reference_data"] = []
        # Pydantic will fail because it expects List[List[float]]
        with self.assertRaises(ValidationError):
            AuditRequest(**data)

    def test_type_mismatch_validation(self):
        """Ensure type errors are caught for non-numeric inputs."""
        data = self.valid_data.copy()
        data["target_class"] = "not_an_int"
        with self.assertRaises(ValidationError):
            AuditRequest(**data)

if __name__ == "__main__":
    unittest.main()