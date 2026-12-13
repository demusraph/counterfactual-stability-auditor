# Product Requirement Document (PRD)

## Project Title: Counterfactual Stability Auditor (`counterfactual-stability-auditor`)
**Tagline:** Automated stability evaluation and manifold constraint validation for ML counterfactual recourse explanations.

---

## 1. Executive Summary & Problem-Solution Fit

### 1.1 Context & Problem Statement
Machine Learning (ML) models deployed in high-stakes domain settings (e.g., credit underwriting, healthcare diagnostics, automated tenant screening) increasingly rely on Counterfactual Recourse (CR) explanations to satisfy algorithmic transparency regulations (e.g., GDPR Article 22, US Equal Credit Opportunity Act). CR algorithms output a vector shift $\Delta x = x_{\text{cf}} - x_0$ representing the minimum feature modifications required to flip a model's prediction $f(x_0) \to y'$ (e.g., "Increase income by $5,000 and reduce credit utilization by 15% to move from Loan Rejected to Loan Approved").

In production systems, these counterfactual explanations suffer from three critical failure modes:
1. **Input Noise Sensitivity (Recourse Instability):** Infinitesimal, non-semantic perturbations in the input query $x_0 + \delta$ (where $\|\delta\|_2 < \epsilon$) yield radically divergent counterfactual targets $x_{\text{cf}}'$, making recommendations non-deterministic and fragile.
2. **Manifold & Distribution Violations (Unrealistic Recourse):** CF generation algorithms frequently output counterfactual points $x_{\text{cf}}$ that reside in low-density, out-of-distribution (OOD) feature space, or violate immutable/causal feature covariance boundaries (e.g., recommending a reduction in age, or an impossible combination of education level and work experience).
3. **Model Parameter Shift Fragility (Epistemic Recourse Invalidation):** Slight adjustments to model weights $f_\theta \to f_{\theta + \Delta \theta}$ resulting from routine retraining or minor data drift invalidate previously issued recourse recommendations before the end-user can execute them.

### 1.2 Solution Statement
The `counterfactual-stability-auditor` (CSA) is a production-grade, framework-agnostic Python library designed to quantify, benchmark, and enforce stability and manifold plausibility for counterfactual recourse models. 

CSA isolates model predictions and counterfactual generators behind standard interfaces. It uses Monte Carlo local input sampling, Mahalanobis distance estimation via SciPy, and adversarial parameter shift simulations to compute deterministic metrics (Recourse Retention Rate, Lipschitz Stability Constants, Manifold Violation Indexes). The system produces programmatic pass/fail assertions for CI/CD ML pipelines and outputs standalone HTML dashboards for risk and compliance review.

```
+-----------------------------------------------------------------------------------+
|                        Counterfactual Stability Auditor                           |
+-----------------------------------------------------------------------------------+
|  +-----------------------+   +------------------------+   +--------------------+  |
|  | Local Perturbation    |   | Mahalanobis Manifold   |   | Adversarial Model  |  |
|  | Sensitivity Engine    |   | Constraint Auditor     |   | Shift Simulator    |  |
|  +-----------+-----------+   +-----------+------------+   +---------+----------+  |
|              |                           |                          |             |
|              +-------------------+-------+--------------------------+             |
|                                  v                                                |
|                   +------------------------------+                                |
|                   | Unified Audit Engine Core    |                                |
|                   +--------------+---------------+                                |
|                                  |                                                |
|            +---------------------+---------------------+                          |
|            v                                           v                          |
|  +-------------------+                       +-------------------+                |
|  | CI/CD Pass/Fail   |                       | Standalone Visual |                |
|  | CLI Exit Codes    |                       | HTML Dashboard    |                |
|  +-------------------+                       +-------------------+                |
+-----------------------------------------------------------------------------------+
```

---

## 2. Target Personas & Core User Stories

### 2.1 Personas
* **Persona A: MLOps & Governance Engineer (Alex):** Responsible for model validation, CI/CD automated test suites, and operationalizing compliance standards before models reach production.
* **Persona B: Senior ML Research Scientist (Elena):** Responsible for designing and benchmarking novel counterfactual recourse algorithms (e.g., DiCE, CARLA, Wachter, Actionable Recourse) and ensuring robust optimization constraints.
* **Persona C: Lead Risk & Model Compliance Officer (Marcus):** Responsible for auditing algorithmic risk, verifying non-discrimination under fair lending policies, and presenting audit trails to regulatory bodies.

### 2.2 Core User Stories

| ID | Persona | User Story | Acceptance Criteria |
| :--- | :--- | :--- | :--- |
| **US-01** | Alex (MLOps) | As an MLOps Engineer, I want to execute automated CLI audits on counterfactual recourse generators during model registration so that unstable models failing stability bounds are blocked from production deployment. | CLI outputs zero exit code on success, non-zero code on failure threshold breaches; exports structured JSON reports to CI artifacts within $< 30$ seconds for standard test sets. |
| **US-02** | Elena (Scientist) | As an ML Scientist, I want to calculate the local Lipschitz stability constant $\bar{L}_{\text{cf}}$ of a counterfactual generator given Gaussian input noise ($\sigma = 0.05$) so that I can quantify local recourse variance. | The Python API returns exact Lipschitz upper bounds and directional drift vector norms for any PyTorch, Scikit-Learn, or XGBoost classifier wrapper. |
| **US-03** | Marcus (Risk) | As a Compliance Officer, I want to evaluate if generated counterfactual recommendations fall into out-of-distribution feature spaces using Mahalanobis distance thresholds so that we never issue unachievable recommendations to users. | Audit generates an interactive metric distribution chart highlighting counterfactual points exceeding the empirical 99th percentile Mahalanobis distance of the reference training set. |
| **US-04** | Elena (Scientist) | As an ML Scientist, I want to simulate stochastic weight perturbations ($f_{\theta + \eta}$) on a retrained model so that I can evaluate the Recourse Retention Rate ($RRR$) of historical recommendations. | Engine executes parameterized model weight noise injection or dropout sampling and computes the precise ratio of historical counterfactuals that preserve their target class prediction. |
| **US-05** | Alex (MLOps) | As an MLOps Engineer, I want the visual interactive dashboard to compile into a single offline HTML file without external runtime network calls so that audit artifacts comply with air-gapped security policies. | HTML report renders without external CDN requests (embedded JS/CSS scripts), containing complete interactive distribution plots and audit parameter summaries. |

---

## 3. MoSCoW Feature Matrix

```
+-----------------------------------------------------------------------------------+
|                               MoSCoW Feature Matrix                               |
+-----------------------------------------------------------------------------------+
| [P0 - MUST HAVE]                                                                  |
|   ├── Local Input Perturbation Sensitivity Scoring Engine                         |
|   ├── Mahalanobis Manifold & Distribution Constraint Audit Engine                     |
|   ├── Adversarial Model-Shift Recourse Retention Verification Engine                  |
|   └── Programmatic Python API & CLI Entry Points                                  |
|                                                                                   |
| [P1 - SHOULD HAVE]                                                                |
|   ├── Interactive Offline Feature Recourse Stability HTML Dashboard                   |
|   ├── Categorical Feature Handling via Gower Distance & One-Hot Boundary Constraints  |
|   └── Pytest Plugin Extensions & Flexible Configuration Schema Engine                |
|                                                                                   |
| [P2 - DELIGHT]                                                                    |
|   ├── Structural Causal Model (SCM) Directed Acyclic Graph Violation Checker          |
|   └── Differential Privacy Sensitivity Limit Estimator                            |
+-----------------------------------------------------------------------------------+
```

### 3.1 P0: Must-Have Requirements

#### 3.1.1 Local Input Perturbation Sensitivity Engine
* **Monte Carlo Input Sampling:** Given a baseline query $x_0 \in \mathbb{R}^d$, sample $N$ points $x_0^{(i)} \sim \mathcal{N}(x_0, \Sigma_{\text{noise}})$, where $\Sigma_{\text{noise}} = \text{diag}(\sigma_1^2, \sigma_2^2, \dots, \sigma_d^2)$.
* **Lipschitz Upper Bound Estimator:** Compute the empirical local Lipschitz constant:
  $$\hat{L}_{\text{cf}}(x_0) = \max_{i} \frac{\|g(x_0^{(i)}) - g(x_0)\|_2}{\|x_0^{(i)} - x_0\|_2}$$
  where $g(x)$ is the vector-valued function yielding the counterfactual instance $x_{\text{cf}}$.
* **Recourse Vector Cosine Drift:** Compute pairwise cosine similarity between target direction vectors $\Delta x^{(i)} = g(x_0^{(i)}) - x_0^{(i)}$ and baseline direction $\Delta x_0 = g(x_0) - x_0$.

#### 3.1.2 Mahalanobis Manifold & Distribution Constraint Audit Engine
* **Empirical Covariance Computation:** Extract baseline data matrix $X_{\text{train}} \in \mathbb{R}^{n \times d}$, compute feature mean vector $\mu \in \mathbb{R}^d$ and regularized covariance matrix $\Sigma \in \mathbb{R}^{d \times d}$.
* **Mahalanobis Distance Metric:** Calculate Mahalanobis distance for each generated counterfactual $x_{\text{cf}}$:
  $$D_M(x_{\text{cf}}) = \sqrt{(x_{\text{cf}} - \mu)^T \Sigma^{-1} (x_{\text{cf}} - \mu)}$$
  using `scipy.spatial.distance.mahalanobis` with Ledoit-Wolf or Minimum Covariance Determinant (MCD) estimator for robust $\Sigma^{-1}$ inversion on high-dimensional data.
* **Manifold Violation Index (MVI):** Quantify proportion of $x_{\text{cf}}$ instances exceeding critical Chi-Square distribution threshold $\chi^2_{d}(1 - \alpha)$, where $\alpha$ is a configurable confidence bound (default $\alpha = 0.01$).

#### 3.1.3 Adversarial Model-Shift Recourse Retention Engine
* **Weight Perturbation Simulation:** Apply Gaussian noise parameter shifts $\theta' = \theta + \epsilon_\theta$, $\epsilon_\theta \sim \mathcal{N}(0, \sigma_m^2 I)$ to model parameters.
* **Recourse Retention Rate (RRR):** For a set of generated counterfactuals $\{x_{\text{cf}}^{(k)}\}_{k=1}^K$ that satisfy target prediction $f_\theta(x_{\text{cf}}^{(k)}) = y'$, calculate:
  $$RRR = \frac{1}{K} \sum_{k=1}^K \mathbb{I}\left(\arg\max_{y} f_{\theta'}(x_{\text{cf}}^{(k)}) = y'\right)$$
* **Decision Boundary Distance Shift:** Measure margin change for decision boundary shift under perturbed models: $\Delta M = f_\theta(x_{\text{cf}}) - f_{\theta'}(x_{\text{cf}})$.

#### 3.1.4 Core Python API & CLI Integration
* **Programmatic Interface:** Expose unified entry point `cs_auditor.AuditPipeline.run(model, dataset, recourse_generator, config)`.
* **CLI Interface:** Provide command `cs-audit --config config.yaml --model model.pkl --data test.csv --out-dir ./reports`.

---

### 3.2 P1: Should-Have Requirements

#### 3.2.1 Interactive Feature Recourse Stability Dashboard
* **Standalone HTML Compilation:** Generate single-file HTML reports containing interactive JavaScript plots using embedded Jinja2 templates and Plotly.js code. Zero external CDN dependencies.
* **Visualizations:**
  * Perturbation Sensitivity Scatter Matrix (Directional drift vs. input noise amplitude).
  * Mahalanobis Distance Density Plot (Comparing original data density vs. counterfactual density).
  * Model-Shift Invalidation Waterfall (Tracking recourse validity drop-off across increasing model noise thresholds).
  * Feature Immutability & Bound Breach Breakdown Heatmap.

#### 3.2.2 Categorical Feature Handling & Mixed-Space Metrics
* **Gower Distance Integration:** Extend manifold verification to mixed numerical/categorical tabular feature spaces using Gower's distance metric:
  $$S_{ij} = \frac{\sum_{k=1}^d w_k s_{ijk}}{\sum_{k=1}^d w_k}$$
* **Categorical One-Hot Boundary Enforcement:** Validate hard constraints on categorical features (e.g., non-sensical fractional intermediate states in one-hot encoded vectors).

#### 3.2.3 Pytest Plugin & Execution Extensions
* **Pytest Assertion Helpers:** Provide native test assertions `pytest.assert_recourse_stable(audit_results, min_rrr=0.95, max_mvi=0.05)`.
* **Config Engine:** Pydantic-validated YAML configuration schema specifying tolerance margins, sampling density, feature immutability flags, and metric thresholds.

---

### 3.3 P2: Delight Requirements

#### 3.3.1 Structural Causal Model (SCM) Constraint Validation
* Accepts an adjacency matrix representing a Directed Acyclic Graph (DAG) of causal features. Evaluates whether generated counterfactual vectors violate causal interventions (e.g., changing $X_j$ without propagating expected downstream shifts to $X_k$ where $X_j \to X_k$).

#### 3.3.2 Differential Privacy Sensitivity Boundary Estimator
* Estimates upper bounds on sample-level counterfactual leakage by evaluating empirical differential privacy parameter $\epsilon_{\text{DP}}$ across local neighborhood queries.

---

## 4. Non-Functional Requirements (NFRs)

### 4.1 Latency & Performance Benchmarks
* **Local Perturbation Analysis Latency:** P95 latency for evaluating local perturbation sensitivity on 100 Monte Carlo samples per test instance must execute in $\le 150\text{ms}$ on CPU (benchmarked on AMD EPYC 7763 / Intel Xeon 8380, single thread).
* **Mahalanobis Manifold Calculation:** Computing empirical covariance inversion and distance validation for $K=1,000$ counterfactual instances against a background dataset of $N=50,000$ rows and $P=50$ features must execute in $\le 2.0$ seconds.
* **Overall Execution Throughput:** The audit engine must sustain $\ge 500$ evaluation instances/second under multi-processing vector execution across 8 CPU cores.

### 4.2 Memory Footprint & Resource Utilization
* **Peak Memory Overhead:** Peak RAM utilization during audit execution must not exceed $512\text{MB}$ for datasets up to $N=100,000$ rows and $P=100$ tabular features.
* **Out-of-Core Processing:** Covariance matrices and distance calculations must leverage memory-mapped arrays (`numpy.memmap`) or batched chunk processing when background datasets exceed available physical RAM constraints.

### 4.3 Offline-Readiness & Security Constraints
* **Zero Network Dependency:** The core library, CLI, pytest extensions, and interactive HTML dashboard renderer must function fully in an air-gapped execution environment with strict `iptables` block rules (no outbound HTTP/S calls).
* **Dependency Isolation:** Zero runtime dependencies on network-downloaded assets (Plotly JS runtime assets must be inline-bundled within the Python package build).
* **Process Security:** Audit execution runs strictly within client user-space with no sub-process shell executions or dynamic native code compilation at runtime.

### 4.4 Software Design Standards & Type Safety
* **Python Runtime Target:** Python 3.11+.
* **Type Typing Strictness:** 100% type coverage verified via `mypy --strict`. All public interfaces, classes, methods, and return parameters explicitly annotated.
* **Configuration Schema:** All configuration parses through `pydantic` v2 strict validation models.
* **Code Architecture:** Modular architecture using standard Interfaces/Abstract Base Classes (ABCs) for classifiers (`BaseModelAdapter`) and counterfactual generators (`BaseRecourseAdapter`).

---

## 5. Quantitative Success Metrics & KPIs

### 5.1 System & Algorithmic Audit Metrics

```
+-----------------------------------------------------------------------------------+
|                            Quantitative Metric Formulas                           |
+-----------------------------------------------------------------------------------+
|                                                                                   |
|  1. Recourse Retention Rate (RRR):                                                |
|     RRR = 1/K * Sum[ I( argmax f_{theta + eta}(x_cf^{(k)}) == y' ) ]             |
|                                                                                   |
|  2. Mean Recourse Lipschitz Constant (L_cf):                                      |
|     L_cf = 1/N * Sum[ max_i ( ||g(x_0^{(i)}) - g(x_0)||_2 / ||x_0^{(i)} - x_0||_2 ) ]|
|                                                                                   |
|  3. Manifold Violation Index (MVI):                                               |
|     MVI = 1/K * Sum[ I( D_M(x_cf^{(k)}) > ChiSquare_{d, 1-alpha} ) ]               |
|                                                                                   |
|  4. Recourse Directional Drift (RDD):                                             |
|     RDD = 1 - CosineSimilarity( (x_cf - x_0), (x_cf' - x_0') )                    |
|                                                                                   |
+-----------------------------------------------------------------------------------+
```

#### 5.1.1 Core Formulas & Metrics Specifications
1. **Recourse Retention Rate ($RRR$):**
   * *Target:* $RRR \ge 0.95$ under model noise injection standard deviation $\sigma_m \le 0.02$.
2. **Mean Recourse Lipschitz Constant ($\bar{L}_{\text{cf}}$):**
   * *Target:* $\bar{L}_{\text{cf}} \le 2.5$. Higher values denote severe recourse instability.
3. **Manifold Violation Index ($MVI$):**
   * *Target:* $MVI \le 0.05$ (Less than 5% of counterfactuals breach the 99th percentile Mahalanobis boundary of empirical background distribution).
4. **Recourse Directional Drift ($RDD$):**
   * *Target:* Mean $RDD \le 0.10$ under input noise vector standard deviation $\sigma \le 0.05$.

### 5.2 Quality Assurance & Reliability KPIs

```
+---------------------------------------------------+-------------------------------+
| Target Engineering KPI                            | Target Operational Threshold  |
+---------------------------------------------------+-------------------------------+
| Test Coverage (Unit & Integration)                | >= 95% line coverage          |
| Type Completeness (mypy --strict)                 | 100% zero errors/suppressions |
| Latency P95 (100 Samples / Evaluation Instance)   | <= 150 ms                     |
| Static Analysis Cleanliness (Ruff)                | Zero warnings/violations      |
| Offline HTML Bundle Size                          | <= 3.5 MB standalone          |
+---------------------------------------------------+-------------------------------+
```

---

## 6. Target Software Architecture & API Interface Layout

### 6.1 Abstract Base Class (ABC) Interface Definitions

```python
from abc import ABC, abstractmethod
import numpy as np
from pydantic import BaseModel, Field

class AuditConfig(BaseModel):
    noise_sigma: float = Field(default=0.05, gt=0.0)
    num_samples: int = Field(default=100, gt=10)
    alpha_threshold: float = Field(default=0.01, gt=0.0, lt=1.0)
    model_perturbation_std: float = Field(default=0.02, ge=0.0)

class AuditReport(BaseModel):
    recourse_retention_rate: float
    mean_lipschitz_constant: float
    manifold_violation_index: float
    mean_directional_drift: float
    is_passed: bool

class BaseRecourseAdapter(ABC):
    @abstractmethod
    def generate_counterfactuals(self, x: np.ndarray) -> np.ndarray:
        """Given input queries x of shape (N, D), return counterfactuals of shape (N, D)."""
        pass

class BaseModelAdapter(ABC):
    @abstractmethod
    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Given input x of shape (N, D), return probabilities of shape (N, C)."""
        pass

    @abstractmethod
    def get_parameters(self) -> np.ndarray:
        """Extract continuous flat model parameter vector for noise perturbation testing."""
        pass

    @abstractmethod
    def set_parameters(self, params: np.ndarray) -> None:
        """Inject updated model parameter vector into underlying model structure."""
        pass
```

### 6.2 Primary Execution Pipeline Architecture

```python
class CounterfactualStabilityAuditor:
    def __init__(
        self,
        model: BaseModelAdapter,
        recourse_generator: BaseRecourseAdapter,
        reference_data: np.ndarray,
        config: AuditConfig
    ) -> None:
        self.model = model
        self.generator = recourse_generator
        self.reference_data = reference_data
        self.config = config

    def audit(self, test_instances: np.ndarray) -> AuditReport:
        # 1. Execute Local Input Perturbation Audit Engine
        # 2. Execute Mahalanobis Distribution Audit Engine
        # 3. Execute Adversarial Model-Shift Audit Engine
        # 4. Aggregate metrics and compile AuditReport
        ...
```

---

## 7. Operational Readiness & Release Gating

### 7.1 CI/CD Automated Quality Gates
Every Pull Request must strictly satisfy the following automated quality checks:
1. **Linting & Code Formatting:** Execution of `ruff check .` and `ruff format --check .` with zero warnings.
2. **Strict Type Verification:** Execution of `mypy --strict src/` returning zero typing errors.
3. **Execution Verification Test Suite:** Execution of `pytest --cov=counterfactual_stability_auditor --cov-fail-under=95`.
4. **Deterministic Synthetic Audits:** Benchmark verification test verifying stability metrics on synthetic Gaussian datasets against known ground-truth stability values.

### 7.2 Release Artifacts
* **PyPI Package Wheels:** Standard Python `sdist` and pure-Python `bdist_wheel` builds target PyPI release registries.
* **CLI Executable Distribution:** Single-file binary build via `PyInstaller` for deployment environments devoid of native Python runtimes.
* **Pytest Extension Suite:** Embedded entrypoint `pytest_plugins = ["counterfactual_stability_auditor.contrib.pytest_plugin"]` enabled natively upon package installation.