from typing import List, Optional
from pydantic import BaseModel, Field, field_validator
import numpy as np

class AuditRequest(BaseModel):
    reference_data: List[List[float]] = Field(..., min_length=1, description="Baseline training feature matrix.")
    counterfactual_vector: List[float] = Field(..., description="Target counterfactual instance.")
    target_class: int = Field(..., ge=0)
    perturbation_radius: float = Field(default=0.05, gt=0.0, le=2.0)
    sample_count: int = Field(default=500, gt=10, le=5000)

    @field_validator("reference_data", "counterfactual_vector")
    @classmethod
    def validate_finite(cls, v: List) -> List:
        if not v: return v
        arr = np.array(v, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("Input contains non-finite values.")
        return v