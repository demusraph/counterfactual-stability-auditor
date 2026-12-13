# Counterfactual Stability Auditor — Implementation Roadmap & Task Checklist

This document details the complete production engineering roadmap for the **Counterfactual Stability Auditor** (`counterfactual-auditor`). The system provides automated, enterprise-grade counterfactual stability auditing, causal invariance testing, and algorithmic recourse evaluation for high-stakes Machine Learning (ML) models across PyTorch, Scikit-Learn, and XGBoost ecosystems.

---

## Phase 1: Architecture Scaffolding & Foundation

Establish the core repository infrastructure, strict typing configurations, base protocols, Structural Causal Model (SCM) parsing abstractions, and schema definitions.

### Scaffolding & Tooling Setup
- [x] Initialize repository directory layout using Python 3.11+ layout adhering to src-layout standards (`src/counterfactual_auditor/`).
- [x] Configure `pyproject.toml` with `hatchling` build system, locking dependencies for PyTorch (>=2.1.0), NumPy (>=1.26.0), SciPy (>=1.11.0), NetworkX (>=3.1), Pydantic (>=2.5.0), and Structlog (>=23.2.0).
- [x] Set up strict code quality tooling in `pyproject.toml`:
  - `ruff` for linting and formatting (enforcing `E`, `F`, `W`, `C90`, `I`, `N`, `UP`, `YTT`, `ANN`, `ASYNC`, `BLE`, `B`, `A`, `COM`, `C4`, `DTZ`, `T10`, `EM`, `EXE`, `FA`, `ISC`, `ICN`, `G`, `INP`, `PIE`, `T20`, `PT`, `Q`, `RSE`, `RET`, `SLF`, `SLOT`, `SIM`, `TID`, `TCH`, `ARG`, `PTH`, `ERA`, `PD`, `PGH`, `PL`, `TRY`, `FLY`, `NPY`, `RUF`).
  - `mypy` configured with `strict = true`, `disallow_untyped_defs = true`, `no_implicit_optional = true`, and `warn_return_any = true`.
- [x] Configure `.pre-commit-config.yaml` to enforce `ruff format`, `ruff check --fix`, `mypy`, `check-yaml`, `check-toml`, and `no-commit-to-branch` (blocking direct commits to `main`).
- [x] Establish logging architecture in `src/counterfactual_auditor/telemetry/logging.py` utilizing `structlog` with JSON output formatters, contextual binding wrappers, and trace ID propagation.

### Core Data Models & Type Systems
- [x] Implement runtime type validation models in `src/counterfactual_auditor/types/schema.py` using Pydantic v2:
  - `FeatureDomain`: Range bounds, data type (continuous, categorical, ordinal), immutable flags, and actionable recourse constraints.
  - `StructuralEquation`: Representation of structural functions $X_i = f_i(PA_i, U_i)$ including deterministic functions and exogenous noise distributions.
  - `CausalGraphSchema`: NetworkX DAG validation enforcing acyclicity, parent-child mappings, and exogenous/endogenous variable segregation.
  - `PerturbationBound`: Multi-norm constraints ($L_0, L_1, L_2, L_\infty$) and custom Mahalanobis distance thresholds.
  - `CounterfactualQuery`: Factual instance vector $x$, target outcome $y^*$, immutable feature indices, maximum distance budget $\epsilon$, and intervention constraints.
- [ ] Implement abstract domain protocols in `src/counterfactual_auditor/interfaces/base.py`:
  - Protocol `ModelAdapter Protocol[T_in, T_out]` defining `predict()`, `predict_proba()`, and `gradient()` methods.
  - Protocol `CounterfactualGenerator Protocol` defining `generate(query: CounterfactualQuery) -> CounterfactualResult`.
  - Protocol `StabilityMetric Protocol` defining `compute(factual: Tensor, counterfactual: Tensor, model: ModelAdapter) -> MetricResult`.
  - Protocol `SCMEngine Protocol` defining `intervene(target: str, value: Any) -> CausalGraphSchema` and `sample(n_samples: int) -> DataFrame`.

### Configuration System & Exception Hierarchy
- [ ] Implement settings engine in `src/counterfactual_auditor/config/settings.py` reading environment variables via `pydantic-settings` with strict precedence parsing.
- [ ] Implement robust exception taxonomy in `src/counterfactual_auditor/exceptions.py`:
  - `CounterfactualAuditError` (Base exception class).
  - `CyclicCausalGraphError` (Raised when SCM DAG contains cycles).
  - `UnsatisfiableConstraintError` (Raised when recourse generation bounds exceed feasible feature space).
  - `ModelAdapterIncompatibilityError` (Raised when target model lacks required methods like gradients for gradient-based generators).
  - `ConvergenceFailureError` (Raised when optimization loop fails to find a valid counterfactual within step limits).

---

### Definition of Done (DoD) — Phase 1
1. `mypy --strict src/` executes with zero type errors across all foundation modules.
2. `ruff check src/` and `ruff format --check src/` complete clean with zero warnings or violations.
3. CI pipeline passes dry-run execution on Python 3.11 and 3.12 environments.
4. Schema validation unit tests reach 100% path coverage for DAG verification and constraint enforcement.

---

## Phase 2: Core Domain Logic & Engine Implementation

Build the mathematical evaluation engines, model wrappers, counterfactual generation algorithms, and parallelized execution runner.

### SCM Engine & Interventions
- [ ] Implement SCM DAG runner in `src/counterfactual_auditor/causal/scm.py`:
  - Construct topological sorting engine for explicit structural equation evaluation.
  - Implement Pearl's $do$-calculus operator engine ($do(X_i = x_i')$) mutating structural equations while preserving non-intervened mechanisms.
  - Implement counterfactual abduction step: infer exogenous noise vector $U = u$ given observed factual instance $x$.
  - Implement counterfactual prediction step: propagate interventions $do(X_i = x_i')$ through modified SCM using inferred noise $u$.
  - Add explicit unit-root checks and non-linear function solvers (`scipy.optimize.fsolve`) for implicit structural equations.

### Model Adapters Infrastructure
- [ ] Implement model adapter abstraction layer in `src/counterfactual_auditor/adapters/`:
  - `PyTorchAdapter` in `torch_adapter.py`: Torch module wrapping, automatic gradient extraction via `torch.autograd.grad`, automatic device placement (CPU/CUDA/MPS), and dynamic batching.
  - `ScikitLearnAdapter` in `sklearn_adapter.py`: Wrapper for `BaseEstimator`, probabilistic calibration checks, and numerical finite-difference gradient estimation.
  - `XGBoostAdapter` in `xgboost_adapter.py`: Direct handling of `xgb.Booster` and `XGBClassifier`, enabling leaf-path extraction and tree-aware perturbation boundary evaluation.
  - `BlackBoxCallableAdapter` in `callable_adapter.py`: Pure black-box prediction wrapper with adaptive numerical Jacobian approximation for gradient-free fallback execution.

### Counterfactual Generation Algorithms
- [ ] Implement gradient-based optimization generator in `src/counterfactual_auditor/generators/gradient_cf.py`:
  - Loss function formulation:
    $$\mathcal{L}(x_{cf}) = \text{Loss}_{target}(f(x_{cf}), y^*) + \lambda_1 \|x_{cf} - x\|_1 + \lambda_2 \|x_{cf} - x\|_2^2 + \text{ManifoldPenalty}(x_{cf})$$
  - Adam optimizer execution loop with projected gradient descent to strictly enforce feature domain bounds $[x_{min}, x_{max}]$ and immutable feature constraints.
- [ ] Implement Causal-Constrained Recourse Generator in `src/counterfactual_auditor/generators/causal_cf.py`:
  - Integrate SCM constraints into the optimization loop, penalizing counterfactuals that violate causal mechanism consistency:
    $$\mathcal{L}_{causal} = \sum_{i \in Endogenous} \|x_{cf, i} - f_i(PA_{cf, i}, u_i)\|_2^2$$
- [ ] Implement Actionable Minimum-Cost Recourse (MACE/DiCE-style) in `src/counterfactual_auditor/generators/actionable_cf.py`:
  - Mixed-integer continuous perturbation generator for mixed-type tabular features.
  - Diversity-enforcing counterfactual generator generating $k$ distinct counterfactual paths using determinantal point processes (DPP).

### Stability Metrics Evaluators
- [ ] Implement Local Lipschitz Stability Evaluator in `src/counterfactual_auditor/metrics/lipschitz.py`:
  - Calculate empirical Local Lipschitz Constant $L(x)$ around factual region:
    $$L(x) = \sup_{x' \in B_\epsilon(x), x' \neq x} \frac{\|f(x) - f(x')\|_q}{\|x - x'\|_p}$$
  - Compute Counterfactual Local Lipschitz Stability (CLLS) specifically along the counterfactual trajectory $(x \to x_{cf})$.
- [ ] Implement Counterfactual Prediction Flip Rate (CPFR) in `src/counterfactual_auditor/metrics/flip_rate.py`:
  - Evaluate prediction sensitivity under $\epsilon$-radius hyper-spherical noise applied directly to generated counterfactuals $x_{cf}$.
- [ ] Implement Individual Counterfactual Fairness Metrics in `src/counterfactual_auditor/metrics/fairness.py`:
  - Measure outcome divergence when intervening on protected attributes (e.g., race, gender) within the SCM framework:
    $$CF\_Fairness = \mathbb{E}[|f(x_{do(A=a)}) - f(x_{do(A=a')})|]$$
- [ ] Implement Manifold Proximity & Out-of-Distribution (OOD) Metric in `src/counterfactual_auditor/metrics/manifold.py`:
  - Compute Mahalanobis distance and Isolation Forest anomaly scores for $x_{cf}$ relative to empirical data manifold distribution $P(X)$.

### Auditing Execution Engine
- [ ] Implement asynchronous, multi-threaded worker pool orchestrator in `src/counterfactual_auditor/engine/runner.py`:
  - Support execution using `concurrent.futures.ProcessPoolExecutor` and optional `Ray` backend for distributed execution.
  - Implement memory-mapped tensor caching for intermediate generation steps to prevent RAM exhaustion on large datasets ($>100,000$ instances).
  - Implement real-time progress callbacks and dynamic work-stealing scheduling.

---

### Definition of Done (DoD) — Phase 2
1. SCM execution engine accurately evaluatesPearl's 3-level causal hierarchy (Association, Intervention, Counterfactual) on benchmark causal graphs (e.g., Loan Approval DAG, Synthetic Structural Models).
2. Gradient and non-gradient generators converge to valid counterfactual outcomes ($f(x_{cf}) = y^*$) on $>98\%$ of non-degenerate test cases.
3. All model adapters pass unified behavioral contract tests verifying identical prediction interface guarantees.
4. Parallel engine scales linearly across 8 CPU cores with less than $10\%$ multi-processing overhead.

---

## Phase 3: Automated Stress Testing & Verification (DoD Gates)

Execute exhaustive stress testing, edge-case validation, property-based testing, and strict performance/memory benchmarks.

### Unit & Integration Test Suite
- [ ] Write standard unit tests in `tests/unit/`:
  - SCM graph cycles, invalid functional dependencies, noise distribution sampling correctness.
  - Model adapter gradient accuracy against analytical derivatives.
  - Loss formulation correctness for Wachter, ProtoCF, and Causal generators.
- [ ] Write end-to-end integration tests in `tests/integration/`:
  - Audit complete PyTorch classifier on tabular dataset end-to-end.
  - Audit XGBoost model with high-dimensional continuous and categorical features.
  - Intervene on SCM, generate counterfactuals, and assert mathematical bounds on metric outputs.

### Property-Based Testing (`hypothesis`)
- [ ] Construct Hypothesis strategy generators in `tests/property/strategies.py`:
  - Random Directed Acyclic Graph (DAG) generation strategies with guaranteed acyclicity.
  - Arbitrary floating-point feature vectors, random loss functions, and model weights.
- [ ] Implement property verification suites in `tests/property/test_counterfactual_properties.py`:
  - **Monotonicity Property**: Increasing metric perturbation budget $\epsilon$ must never decrease the valid counterfactual search space size.
  - **Identicality Property**: Counterfactual distance for an already valid target instance $f(x) = y^*$ must evaluate to exactly $0.0$.
  - **Lipschitz Non-Negativity**: Computed Local Lipschitz constants must be strictly non-negative real numbers ($L \ge 0$).
  - **SCM Invariance Property**: Non-intervened parents $PA_i \notin Interventions$ must retain structural functional equality during abduction-prediction steps.

### Numerical Stability & Edge-Case Benchmark Suite
- [ ] Implement numerical stress suite in `tests/stress/test_numerical_stability.py`:
  - Evaluate behavior under ill-conditioned covariance matrices (condition number $> 10^{10}$) during Mahalanobis distance calculation.
  - Test gradient-based generator behavior when encountering zero-gradient regions (flat loss landscapes, saturated sigmoids).
  - Verify floating-point precision behavior across FP32 and FP64 precision modes, checking for numerical drift $< 10^{-6}$.
  - Test handling of constant/zero-variance features, extreme outliers ($10^{6} \times \sigma$), and high missingness rates ($>50\%$ NaNs in input data).

### Performance Benchmarks & DoD Verification Gates
- [ ] Implement benchmark suite in `tests/benchmarks/test_auditor_performance.py` using `pytest-benchmark`:
  - Benchmark 1: Audit throughput must exceed 200 instances/second for Scikit-Learn models on 8 cores.
  - Benchmark 2: Memory footprint must remain strictly under 2.0 GB RAM during 10,000 instance evaluation runs.
  - Benchmark 3: SCM counterfactual step generation latencies must remain $<5\text{ms}$ per sample.

---

### Definition of Done (DoD) — Phase 3
1. Code coverage report strictly enforces $\ge 95\%$ cumulative line coverage and $100\%$ branch coverage on critical core math packages (`metrics/`, `causal/`, `generators/`).
2. Zero flaky tests across 100 consecutive runs using `pytest-repeat`.
3. Memory profiling (`tracemalloc` / `memray`) confirms zero memory leaks during prolonged execution loops (100,000 iterations).
4. All Hypothesis property-based tests execute a minimum of 1,000 examples per test case without counterexample generation failures.

---

## Phase 4: Packaging, Documentation & README

Develop the production Command Line Interface (CLI), rich visualization reporting suite, API documentation, and standalone build artifacts.

### CLI Application Engine
- [ ] Implement CLI using `typer` and `rich` in `src/counterfactual_auditor/cli/main.py`:
  - Command `counterfactual-auditor run`: Executes audit based on YAML configuration file, rendering rich terminal progress bars and tabular summary outputs.
  - Command `counterfactual-auditor validate-scm`: Validates user-supplied SCM DAG and structural equations against dataset schema.
  - Command `counterfactual-auditor generate-report`: Compiles audit result raw JSON into static HTML/Markdown audit reports.
- [ ] Implement configuration auto-discovery and error formatting in CLI, displaying human-readable tracebacks for configuration mistakes.

### Reporting & Visualization Suite
- [ ] Implement Jinja2 HTML report generator in `src/counterfactual_auditor/reporting/html_reporter.py`:
  - Embed interactive charts using Vega-Lite / Plotly JS (standalone offline bundle, zero CDN dependence).
  - Visualizations:
    - Stability Landscape Curves (Prediction Probability vs. Perturbation Distance).
    - Causal Influence DAG heatmaps displaying perturbation cascade effects.
    - Recourse Path Visualizer (Factual $\to$ Counterfactual path in lower-dimensional UMAP/TSNE space).
    - Table of counterfactual validity, proximity, and local Lipschitz bounds.
- [ ] Implement Markdown and raw JSON export writers in `src/counterfactual_auditor/reporting/exporters.py` for CI/CD integration pipelines.

### Documentation & Developer Artifacts
- [ ] Create root `README.md` containing:
  - System Architecture Overview diagram (ASCII/Mermaid).
  - Quickstart guide demonstrating installation, model wrapping, SCM definition, and running an audit.
  - Mathematical formalization of counterfactual stability metrics.
  - Full CLI reference guide.
- [ ] Build Sphinx / MkDocs documentation suite under `docs/`:
  - API Reference generated automatically via `mkdocstrings`.
  - Step-by-step tutorials:
    1. Auditing a Financial Credit Scoring Model (PyTorch + SCM).
    2. Recourse Stability Analysis for XGBoost Healthcare Models.
    3. Counterfactual Fairness Verification under Structural Shifts.

### Package Distribution Setup
- [ ] Configure clean package building using `hatch`:
  - Ensure zero build artifacts, temporary files, or binary shared objects are included in source distributions (`sdist`).
  - Configure wheel build targets supporting pure Python execution.
- [ ] Create robust Docker image in `Dockerfile`:
  - Multi-stage build (`python:3.11-slim` base image).
  - Non-root user execution privileges for runtime security compliance.
  - Environment optimized for headless container execution.

---

### Definition of Done (DoD) — Phase 4
1. CLI tool installs globally via `pipx` or `pip install .` and correctly renders help, validation, and run commands.
2. HTML reporting engine generates fully self-contained HTML files (zero external visual assets or network requests required) that render cleanly across modern browsers.
3. Documentation site builds with zero warnings using `mkdocs build --strict`.
4. Docker container passes vulnerability scan (`trivy` / `grype`) with zero High or Critical CVEs.

---

## Phase 5: Release & Production Readiness

Execute security auditing, release workflows, CI/CD automation, and release readiness verification.

### Security & Compliance Hardening
- [ ] Execute Static Application Security Testing (SAST):
  - Run `bandit -r src/` enforcing zero security warnings (B101-B703 checks).
  - Run `pip-audit` to confirm zero known vulnerabilities across locked dependency trees.
- [ ] Implement input serialization guards:
  - Strict sandboxing for custom structural equation dynamic evaluations (disallow `eval()` / `exec()`, enforcing AST parsing via `ast.literal_eval` or compiled safe mathematical expression parsers like `numexpr`).
  - Strict file path sanitization preventing path traversal attacks ($../$) during configuration loading or report generation.

### CI/CD Automation Workflows
- [ ] Construct GitHub Actions pipeline in `.github/workflows/ci.yml`:
  - Job 1: Linter and Type Checks (`ruff`, `mypy`).
  - Job 2: Multi-OS / Multi-Python Test Matrix (Ubuntu, macOS, Windows across Python 3.11 & 3.12).
  - Job 3: Security & Dependency Auditing (`bandit`, `pip-audit`).
  - Job 4: Build artifact verification (`twine check`).
- [ ] Construct GitHub Actions release pipeline in `.github/workflows/release.yml`:
  - Triggered on tag creation (`v*.*.*`).
  - Automated version tagging verification matching `pyproject.toml`.
  - Automated building of source wheel and distribution tarball.
  - Automated deployment to PyPI via trusted PyPI OIDC publisher credentials.

### Production Maintenance & Governance
- [ ] Add standard open-source maintenance documents:
  - `CONTRIBUTING.md`: Development environment setup, branch naming conventions, pull request expectations.
  - `CODE_OF_CONDUCT.md`: Contributor Covenant v2.1 adherence.
  - `SECURITY.md`: Vulnerability reporting guidelines and PGP disclosure keys.
  - `LICENSE`: Apache 2.0 License file.
- [ ] Verify clean, reproducible end-to-end installation and audit run from scratch inside a blank environment.

---

### Definition of Done (DoD) — Phase 5
1. Automated CI build pipeline executes cleanly and successfully across all matrix permutations.
2. Security audit tools (`bandit`, `pip-audit`, `trivy`) yield zero unresolved vulnerabilities or warnings.
3. Automated release workflow successfully builds and verifies release wheels (`twine check dist/*`).
4. End-to-end sanity audit verified against target test repository using public PyPI or release artifacts.

---

## Overall Task Summary & Status Tracker

| Phase | Description | Total Tasks | Completed | Status |
| :--- | :--- | :---: | :---: | :---: |
| **Phase 1** | Architecture Scaffolding & Foundation | 12 | 8 | **In Progress** |
| **Phase 2** | Core Domain Logic & Engine Implementation | 15 | 0 | **Pending** |
| **Phase 3** | Automated Stress Testing & Verification (DoD Gates) | 12 | 0 | **Pending** |
| **Phase 4** | Packaging, Documentation & README | 12 | 0 | **Pending** |
| **Phase 5** | Release & Production Readiness | 10 | 0 | **Pending** |
| **Total** | | **61** | **8** | **13.1% Complete** |