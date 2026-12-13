# Counterfactual Stability Auditor: Architecture Specification

## 1. High-Level System Topology

The Counterfactual Stability Auditor is designed as a high-throughput, decoupled, modular monolith optimized for local input perturbation sampling, manifold distance verification, and adversarial model-shift simulation. It evaluates whether algorithmic recourse recommendations remain valid under empirical noise and model parameter drift.

### 1.1 Architectural Overview

```
                                +-------------------------------------------------------+
                                |                Client Application / UI                |
                                |       Tailwind CSS + EventSource (SSE Stream)         |
                                +---------------------------+---------------------------+
                                                            | HTTP / REST API & SSE
                                                            v
+-------------------------------------------------------------------------------------------------------------------+
| FastAPI Ingress & Routing Subsystem                                                                                |
|  +-------------------------------------+  +----------------------------------+  +-------------------------------+ |
|  | Audit Execution Controller          |  | Manifold Configuration API       |  | Model Shift Endpoint          | |
|  +-------------------------------------+  +----------------------------------+  +-------------------------------+ |
+-----------------------------------------------------------+-------------------------------------------------------+
                                                            | Validated Audit Job Schema (Pydantic v2)
                                                            v
+-------------------------------------------------------------------------------------------------------------------+
| Engine Orchestrator Subsystem                                                                                     |
|                                                                                                                   |
|  +-------------------------------------------------------------------------------------------------------------+  |
|  | 1. Perturbation Engine                                                                                      |  |
|  |    - Vectorized Gaussian / Uniform Noise Injection                                                          |  |
|  |    - Boundary-Aware Hypersphere Surface Sampling (NumPy)                                                    |  |
|  +---------------------------------------------------+---------------------------------------------------------+  |
|                                                      | Perturbed Sample Batches (NumPy ndarray)                  |
|                                                      v                                                            |
|  +-------------------------------------------------------------------------------------------------------------+  |
|  | 2. Manifold & Distance Calculus Subsystem                                                                   |  |
|  |    - Empirical Covariance Estimation ($\Sigma$) & Regularization                                            |  |
|  |    - Singular-Resilient Pseudo-Inverse ($\Sigma^{-1}$) via SciPy `scipy.linalg.pinv`                          |  |
|  |    - Mahalanobis Vectorized Distance Computation (`scipy.spatial.distance.cdist`)                          |  |
|  +---------------------------------------------------+---------------------------------------------------------+  |
|                                                      | Manifold Validated Recourse Candidates                    |
|                                                      v                                                            |
|  +-------------------------------------------------------------------------------------------------------------+  |
|  | 3. Adversarial Model-Shift Simulator                                                                        |  |
|  |    - Covariate Shift Injection & Weight Perturbation ($\theta' = \theta + \delta$)                           |  |
|  |    - Multi-Model Decision Boundary Traversal                                                                |  |
|  +---------------------------------------------------+---------------------------------------------------------+  |
|                                                      | Shifted Prediction Arrays                                 |
|                                                      v                                                            |
|  +-------------------------------------------------------------------------------------------------------------+  |
|  | 4. Metrics & Scoring Engine                                                                                 |  |
|  |    - Algorithmic Recourse Retention Rate (ARRR) Computation                                             |  |
|  |    - Manifold Violation Ratio (MVR) & Stability Index Generation                                           |  |
|  +-------------------------------------------------------------------------------------------------------------+  |
+-----------------------------------------------------------+-------------------------------------------------------+
                                                            | Structured Audit Reports & Vector Logs
                                                            v
+-------------------------------------------------------------------------------------------------------------------+
| Persistence & Analytics Layer                                                                                     |
|  +-------------------------------------------------------------------------------------------------------------+  |
|  | SQLite Engine (WAL Mode Enabled, JSON1 Extension, Pragmas: synchronous=NORMAL, busy_timeout=5000)             |  |
|  | Tables: `audit_runs`, `perturbation_batches`, `manifold_profiles`, `stability_scores`                        |  |
|  +-------------------------------------------------------------------------------------------------------------+  |
+-------------------------------------------------------------------------------------------------------------------+
```

### 1.2 Subsystem Responsibilities

1. **Ingestion Layer (FastAPI + Pydantic v2)**: Provides strict API endpoints for posting counterfactual evaluation payloads, model definitions (via standardized wrapper interfaces), and distribution configurations. Enforces memory limits and boundary types.
2. **Perturbation Sampling Engine (NumPy)**: Executes high-dimensional sampling strategies centered around input vectors $\vec{x}$ to generate localized noise clouds.
3. **Manifold Calculus Engine (SciPy)**: Computes the Mahalanobis distance of perturbed recourse targets relative to empirical baseline feature distributions to determine if a counterfactual has drifted into an out-of-distribution (OOD) region.
4. **Adversarial Shift Simulator**: Executes stress-testing across decision boundaries by perturbing model weight parameters, simulating temporal data drift, or evaluating alternative model checkpoints.
5. **Stability Metrics Engine**: Aggregates output validity across perturbations and model shifts to compute the **Algorithmic Recourse Retention Rate (ARRR)** and the **Counterfactual Stability Score (CSS)**.
6. **Persistence Layer (SQLite WAL)**: Low-latency local database storage using Write-Ahead Logging (WAL) to enable multi-threaded read operations concurrently with write transactions.

---

## 2. Tech Stack Rationale

The technology choices maintain a strict balance between battle-tested performance foundations (70%) and specialized modern tooling (30%).

```
+-----------------------------------------------------------------------------------+
| 70% BATTLE-TESTED CORE HARDENING                                                  |
| - Python 3.11+: CPython performance optimizations, native Exception Groups.       |
| - NumPy: Vectorized matrix allocations and array operations.                      |
| - SciPy: High-performance LAPACK/BLAS linear algebra routines for covariance.     |
| - SQLite: Zero-network overhead, ACID compliance, lockless reads in WAL mode.     |
+-----------------------------------------------------------------------------------+
| 30% BLEEDING-EDGE SPECIFICITY                                                     |
| - Pydantic v2: Rust-core dynamic parsing, zero-copy validation layer.             |
| - FastAPI + Async SSE: Non-blocking client notifications without WebSockets.      |
| - Tailwind CSS Engine: Low-footprint, static asset delivery directly from API.    |
+-----------------------------------------------------------------------------------+
```

### 2.1 Component Deep Dive

| Component | Choice | Justification | Alternatives Rejected |
| :--- | :--- | :--- | :--- |
| **Language Runtime** | Python 3.11+ | 10-60% faster CPython execution speed over 3.10; refined typing support (`Self`, `TypeVarTuple`) essential for matrix dimension hinting. | Python 3.9/3.10 (Slower runtime), Rust/C++ binding wrapper (Unnecessary operational overhead for core numerical logic). |
| **Data Validation** | Pydantic v2 | Powered by `pydantic-core` (written in Rust). Delivers 5-20x validation speedups over Pydantic v1, allowing real-time matrix input serialization without blocking the async event loop. | Marshmallow (Slower), Cerberus (Lacks type integration and compiled performance). |
| **API Framework** | FastAPI + Uvicorn | Native async I/O support, seamless integration with Pydantic v2 schema generation, native SSE streaming support. | Flask (Synchronous bottleneck), Django (Overhead, monolithic bloat). |
| **Math & Algebra** | NumPy + SciPy | Access to underlying LAPACK/BLAS binaries for vectorized multidimensional matrix ops. SciPy `cdist` and `pinv` are required for numerical resilience against singular matrices during Mahalanobis computation. | Pure Python (Extreme compute inefficiency), PyTorch/TensorFlow (Excessive dependency footprint for host CPU execution). |
| **Persistence** | SQLite (WAL) | Zero maintenance, local sub-millisecond read latency, single-file isolation perfect for automated pipelines and containerized jobs. WAL mode guarantees concurrent reads during heavy write cycles. | PostgreSQL (Overkill operational complexity for local auditor CLI/API), DuckDB (Slower write lock performance for transaction-heavy metadata execution). |
| **Frontend/UI** | Tailwind CSS + Server-Sent Events | Zero build step UI pipeline using server-side rendered templates powered by lightweight Tailwind CSS assets. SSE handles real-time metric streams cleanly. | React/Vue SPA (Unnecessary build toolchains, JavaScript bloat, complex state synchronization). |

---

## 3. Module & Directory Layout

```
counterfactual_auditor/
├── config/
│   ├── __init__.py
│   ├── logging.py
│   └── settings.py
├── dashboard/
│   ├── __init__.py
│   ├── router.py
│   ├── static/
│   │   ├── css/
│   │   │   └── tailwind.min.css
│   │   └── js/
│   │       └── sse_dashboard.js
│   └── templates/
│       ├── base.html
│       ├── dashboard.html
│       └── components/
│           ├── metric_card.html
│           └── stability_table.html
├── src/
│   ├── __init__.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── exceptions.py
│   │   └── types.py
│   ├── db/
│   │   ├── __init__.py
│   │   ├── connection.py
│   │   ├── migrations.py
│   │   ├── models.py
│   │   └── repositories.py
│   ├── metrics/
│   │   ├── __init__.py
│   │   ├── arrr.py
│   │   ├── distance.py
│   │   └── stability_score.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   ├── dummy.py
│   │   └── wrapper.py
│   ├── sampling/
│   │   ├── __init__.py
│   │   ├── boundary.py
│   │   ├── gaussian.py
│   │   └── uniform.py
│   ├── schemas/
│   │   ├── __init__.py
│   │   ├── audit.py
│   │   ├── metrics.py
│   │   └── sampling.py
│   └── services/
│       ├── __init__.py
│       ├── audit_runner.py
│       ├── manifold_verifier.py
│       └── shift_simulator.py
├── tests/
│   ├── __init__.py
│   ├── conftest.py
│   ├── unit/
│   │   ├── test_arrr.py
│   │   ├── test_mahalanobis.py
│   │   ├── test_perturbation.py
│   │   └── test_shift.py
│   └── integration/
│       ├── test_api.py
│       └── test_audit_pipeline.py
├── app.py
├── pyproject.toml
└── README.md
```

---

## 4. Data Flow & Component Interaction Pipeline

The continuous stability auditing process flows through six distinct linear phases, ensuring that incoming inputs are validated, mathematically perturbed, scored against empirical data distributions, subjected to simulated drift, and summarized into an actionable stability score.

### 4.1 Detailed Pipeline Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    participant Client as Client Application / API
    participant API as Ingestion API (FastAPI)
    participant Orchestration as Audit Service Runner
    participant Sampler as Perturbation Sampler (NumPy)
    participant Manifold as Manifold Calculus (SciPy)
    participant Shift as Shift Simulator
    participant Metrics as Stability Metrics Engine
    participant DB as SQLite Storage Engine

    Client->>API: POST /api/v1/audit (CounterfactualAuditPayload)
    API->>API: Enforce Pydantic v2 Schema & Boundary Limits
    API->>Orchestration: Dispatch Audit Work Payload
    
    Orchestration->>Sampler: Request Local Perturbations(x_orig, radius, count=K)
    Note over Sampler: Generate noise matrices via Gaussian/Uniform<br/>hypersphere projection
    Sampler-->>Orchestration: Return Perturbed Batch X_p (Shape: [K, N])

    Orchestration->>Manifold: Verify Distance(X_p, Ref_Distribution_Sigma)
    Note over Manifold: Compute Empirical Covariance & Pseudo-Inverse<br/>Calculate Mahalanobis Distances: D_M(x)
    Manifold-->>Orchestration: Return Mahalanobis Distances & Manifold Mask

    Orchestration->>Shift: Execute Model Shift Perturbations(Base_Model, Shift_Specs)
    loop For Each Model Shift Iteration (1..S)
        Shift->>Shift: Apply Decision Boundary Drift / Weight Perturbation
        Shift->>Shift: Predict Outcomes over Perturbed Matrix X_p
    end
    Shift-->>Orchestration: Return Target Recourse Validity Matrix [K, S]

    Orchestration->>Metrics: Calculate Metrics(Validity_Matrix, D_M_Vector)
    Note over Metrics: Compute ARRR (Recourse Retention Rate)<br/>Compute CSS (Counterfactual Stability Score)
    Metrics-->>Orchestration: Return Computed Stability metrics

    Orchestration->>DB: Persist Run Logs, Metrics, & Configurations
    DB-->>Orchestration: Commit Confirmation (Tx ID)
    Orchestration-->>API: Yield Final Audit Report JSON
    API-->>Client: 200 OK (Audit Response Schema)
```

### 4.2 Data Processing Stages

#### Stage 1: Ingestion & Parsing
The payload enters via `POST /api/v1/audit`. Pydantic v2 parses inputs strictly, casting features into standard float64 structures. Range constraints, variance limits, and expected binary/multiclass target classes are locked in memory.

#### Stage 2: Local Input Perturbation Sampling
Given a baseline instance $\vec{x} \in \mathbb{R}^d$ and a counterfactual instance $\vec{x}' \in \mathbb{R}^d$, the perturbation engine generates a local evaluation neighborhood $\mathcal{N}(\vec{x}', \epsilon)$ containing $K$ vectors:

$$\vec{x}^{(k)} = \vec{x}' + \mathbf{\eta}^{(k)}, \quad \mathbf{\eta}^{(k)} \sim \mathcal{N}(0, \sigma^2 \mathbf{I})$$

Vectors are bounded by specified feature constraints (e.g., categorical invariance, non-negative bounds).

#### Stage 3: Mahalanobis Manifold Distance Verification
To prevent the auditor from deeming invalid counterfactuals as "stable" simply because an overfitted model accepts them, candidates are validated against the reference training set manifold using Mahalanobis distance.

Given an empirical dataset background mean $\vec{\mu}$ and covariance matrix $\mathbf{\Sigma}$:

$$D_M(\vec{x}^{(k)}) = \sqrt{(\vec{x}^{(k)} - \vec{\mu})^T \mathbf{\Sigma}^{-1} (\vec{x}^{(k)} - \vec{\mu})}$$

To avoid failure on collinear or rank-deficient datasets where $\det(\mathbf{\Sigma}) \to 0$, SciPy's Moore-Penrose pseudo-inverse routine (`scipy.linalg.pinv`) is utilized:

```python
import numpy as np
from scipy.linalg import pinv
from scipy.spatial.distance import cdist

def compute_mahalanobis_manifold_distances(
    samples: np.ndarray, 
    reference_data: np.ndarray
) -> np.ndarray:
    """
    Computes numerically stable Mahalanobis distances for sample points relative
    to a baseline reference data distribution.
    """
    mean_vec = np.mean(reference_data, axis=0)
    cov_mat = np.cov(reference_data, rowvar=False)
    
    # Compute Moore-Penrose pseudo-inverse for rank-deficient systems
    inv_cov_mat = pinv(cov_mat)
    
    # Compute pair-wise Mahalanobis distance array
    delta = samples - mean_vec
    left_term = np.dot(delta, inv_cov_mat)
    distances = np.sqrt(np.sum(left_term * delta, axis=1))
    return distances
```

Samples exceeding a critical threshold $\chi^2_{d}(1 - \alpha)$ are flagged as Manifold Violations.

#### Stage 4: Adversarial Model-Shift Simulation
The auditor subjects the perturbed samples $\vec{x}^{(k)}$ to $S$ simulated model shifts $\{M_1, M_2, \dots, M_S\}$. Shifts represent variance in real-world deployment contexts:
- **Decision Threshold Shift**: Perturbing the positive class boundary probability $\tau \to \tau \pm \Delta \tau$.
- **Linear Weight Drift**: Adjusting internal model weights $\mathbf{W} \to \mathbf{W} + \mathcal{N}(0, \sigma_w^2)$.
- **Covariate Input Noise**: Testing performance when downstream inputs suffer systematic calibration errors.

#### Stage 5: Recourse Retention Rate & Metric Aggregation
The **Algorithmic Recourse Retention Rate (ARRR)** quantifies the proportion of perturbed points in the neighborhood $\mathcal{N}(\vec{x}')$ that preserve the desired target classification outcome $y^*$ across all model shifts:

$$ARRR = \frac{1}{K \cdot S} \sum_{k=1}^{K} \sum_{s=1}^{S} \mathbb{I}\left(M_s(\vec{x}^{(k)}) = y^*\right)$$

Where $\mathbb{I}(\cdot)$ is the indicator function. 

The final **Counterfactual Stability Score (CSS)** combines ARRR with the mean manifold distance penalty:

$$CSS = ARRR \times \exp\left( -\beta \cdot \max(0, \bar{D}_M - D_{crit}) \right)$$

Where $\bar{D}_M$ is the average Mahalanobis distance of the counterfactual set, $D_{crit}$ is the manifold distance cutoff, and $\beta$ is a tuning parameter controlling manifold strictness.

#### Stage 6: Persistence & Real-time Visualization
Results, vector configurations, execution timings, and score distributions are transactionally written to SQLite in WAL mode. Concurrently, the dashboard endpoint streams metrics directly to the user interface using Server-Sent Events (SSE).

---

## 5. Security & Boundary Isolation

### 5.1 Sandbox & Execution Boundaries

```
+---------------------------------------------------------------------------------------+
| INGESTION SANITIZATION LAYER                                                          |
| - Boundary limit enforcement on input dimensions (Max features: 500, Max samples: 10k)|
| - NaN, Inf, and IEEE 754 precision exploit filtration                                 |
+---------------------------------------------------------------------------------------+
                                           |
                                           v
+---------------------------------------------------------------------------------------+
| MODEL EXECUTION ISOLATION (Stateless Evaluator Container)                             |
| - Arbitrary user model functions executed through isolated interface wrappers          |
| - Strict execution timeouts (Default: 30s per audit pass)                             |
| - Resource isolation: CPU thread allocation capped via standard OS primitives        |
+---------------------------------------------------------------------------------------+
                                           |
                                           v
+---------------------------------------------------------------------------------------+
| PERSISTENCE ISOLATION (SQLite Engine)                                                 |
| - Parameterized Query Binding (Zero SQL Injection exposure)                           |
| - File-system access bounded to restricted local directory paths                      |
+---------------------------------------------------------------------------------------+
```

### 5.2 Input Sanitization & Tensor Boundary Validation
- **Memory Inflation Defense**: Strict Pydantic validators cap maximum vector dimensions ($K \le 10,000$ perturbations per run, feature dimensionality $d \le 500$). Requests violating limits receive an HTTP 422 standard failure without reaching the execution pipeline.
- **Floating-Point Malformations**: Non-finite float values (`NaN`, `+Inf`, `-Inf`) are denied by global Pydantic v2 field validators before array initialization.

```python
from typing import Annotated
from pydantic import BaseModel, Field, field_validator
import numpy as np

class CounterfactualAuditRequest(BaseModel):
    reference_data: list[list[float]] = Field(..., description="Baseline training sample vectors.")
    counterfactual_vector: list[float] = Field(..., description="Target counterfactual instance.")
    target_class: int = Field(..., ge=0, description="Target classification outcome index.")
    perturbation_radius: float = Field(default=0.1, gt=0.0, le=5.0)
    sample_count: int = Field(default=1000, gt=10, le=10000)

    @field_validator("reference_data", "counterfactual_vector")
    @classmethod
    def validate_finite_numbers(cls, v: list) -> list:
        arr = np.array(v, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("Input array contains non-finite values (NaN, Inf).")
        return v
```

### 5.3 Storage Engine Concurrency & Isolation Controls
To support high-frequency audit logs without locking data files, SQLite relies on explicit pragmas set at connection startup:

```python
import sqlite3

def get_db_connection(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, timeout=5.0)
    # Enable Write-Ahead Logging for high throughput concurrent reads
    conn.execute("PRAGMA journal_mode = WAL;")
    # Set synchronous flag to NORMAL for balance between speed and durability
    conn.execute("PRAGMA synchronous = NORMAL;")
    # Configure busy timeout to avoid immediate lock errors under load
    conn.execute("PRAGMA busy_timeout = 5000;")
    # Enforce foreign key constraints
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn
```

### 5.4 Zero External Telemetry Leakage
The system runs completely self-contained. It contains zero external tracking calls, metrics reporting pings, or cloud API dependencies. Proprietary model weights and underlying dataset configurations remain entirely in local host memory throughout the evaluation process.