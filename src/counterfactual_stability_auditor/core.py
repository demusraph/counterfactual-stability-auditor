import numpy as np
from scipy.linalg import pinv
from typing import Dict
from dataclasses import dataclass

@dataclass
class StabilityEngine:
    """Core numerical engine for manifold and stability calculus."""
    
    @staticmethod
    def generate_perturbations(center: np.ndarray, radius: float, count: int) -> np.ndarray:
        dim = center.shape[0]
        noise = np.random.normal(0, radius, size=(count, dim))
        return center + noise

    @staticmethod
    def compute_manifold_distances(samples: np.ndarray, reference_data: np.ndarray) -> np.ndarray:
        mean_vec = np.mean(reference_data, axis=0)
        # Handle singular/minimal data cases
        if reference_data.shape[0] < 2:
            cov_mat = np.eye(reference_data.shape[1]) * 1e-6
        else:
            cov_mat = np.cov(reference_data, rowvar=False)
            cov_mat += np.eye(cov_mat.shape[0]) * 1e-6
            
        inv_cov = pinv(cov_mat)
        delta = samples - mean_vec
        distances = np.sqrt(np.sum(np.dot(delta, inv_cov) * delta, axis=1))
        return distances

    @staticmethod
    def calculate_metrics(validity_mask: np.ndarray, distances: np.ndarray, threshold: float = 3.0) -> Dict[str, float]:
        arrr = float(np.mean(validity_mask))
        mvr = float(np.mean(distances > threshold))
        penalty = np.exp(-0.5 * np.maximum(0, np.mean(distances) - threshold))
        css = arrr * penalty
        return {
            "arrr": arrr,
            "manifold_violation_ratio": mvr,
            "stability_score": css
        }