# AGENTS.md: Counterfactual Stability Auditor

## 1. Project Overview & Core Mission
**Counterfactual Stability Auditor (CSA)** is a high-precision diagnostic engine designed to perform causal inference on software system states. The mission is to identify "stability bottlenecks" by simulating counterfactual scenarios (e.g., "What if this service latency increased by 50ms?") against live telemetry and static dependency graphs.

**Core Objective:** Maintain 99.99% deterministic output for causal impact scores. Agents must prioritize memory safety, O(1) lookup complexity for dependency resolution, and strict adherence to the functional programming paradigms defined in the codebase.

## 2. Local PowerShell Commands
Agents must execute these commands within the project root to validate state before committing changes.

*   **Setup Environment:**
    `python -m venv .venv && .\.venv\Scripts\Activate.ps1 && pip install -r requirements.txt`
*   **Run Test Suite:**
    `pytest tests/ --cov=src --cov-report=term-missing --durations=10`
*   **Linting & Type Checking:**
    `mypy src/ --strict && flake8 src/ --max-line-length=88 && black --check src/`
*   **Execution (Audit Run):**
    `python -m src.cli.audit --config configs/production.yaml --mode dry-run`

## 3. Engineering Invariants
*   **Zero-Placeholder Mandate:** No `TODO`, `FIXME`, or `pass` blocks are permitted in production code. If a function is incomplete, it must raise `NotImplementedError` with a specific tracking issue ID.
*   **Typing Strictness:** Every function signature must include PEP 484 type hints. Use `typing.Final`, `typing.Protocol`, and `typing.Generic` where applicable. No `Any` types allowed without explicit architectural justification.
*   **Line Endings:** All files must be saved with `LF` (Line Feed) endings. CRLF is strictly forbidden to prevent cross-platform diff noise.
*   **Immutability:** Data classes representing state snapshots must be defined with `frozen=True`.
*   **Error Handling:** Never swallow exceptions. Use custom exception hierarchies defined in `src/exceptions.py`.

## 4. Self-Healing & Error Recovery Protocol
When an agent encounters a runtime failure or test regression:

1.  **Traceback Analysis:** Agents must parse the `pytest` output or `stderr` to identify the exact line of failure.
2.  **State Isolation:** If a failure occurs, the agent must create a minimal reproduction script in `tests/repro/` that triggers the specific failure condition.
3.  **Root Cause Identification:**
    *   Check for race conditions in asynchronous event loops.
    *   Verify type-hint consistency between the caller and callee.
    *   Validate that the counterfactual perturbation logic does not violate the causal DAG (Directed Acyclic Graph).
4.  **Verification:** After applying a fix, the agent must run `pytest` on the specific reproduction script *and* the full suite to ensure no side-effect regressions.
5.  **Logging:** All fixes must be documented in the commit message using the format: `fix(module): [Issue ID] - [Brief technical description of the fix]`.

## 5. Definition of Done (DoD) Quality Gate
A task is only considered complete when the following criteria are met:

*   **Type Safety:** `mypy --strict` returns zero errors.
*   **Test Coverage:** Branch coverage is >= 95% for the modified module.
*   **Documentation:** All public-facing functions/classes have Google-style docstrings, including `Args`, `Returns`, and `Raises` sections.
*   **Performance:** Execution time for the modified logic must not exceed the baseline by > 5% (measured via `pytest-benchmark`).
*   **Style:** `black` formatting is applied and verified.
*   **Peer Review:** The agent has performed a self-review, verifying that no "TODO" comments or placeholder logic remain in the codebase.