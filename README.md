# ConPAREX (`dynamic_parex`)

Repository: https://github.com/shock-xiaoke/dynamic_early_exit

**Research implementation.** C1-C6 are trace-driven CPU simulations with assumed hardware profiles. The numerical audits test implementation invariants; they do not prove universal tracking/stability claims. C7 is an experimental chunked HTTP harness: APC hits, cache residency and engine-level KV release are not guaranteed. See [CONPAREX_CODE_REVIEW.md](CONPAREX_CODE_REVIEW.md) for the reviewed changes and remaining scope.

**Concurrency-Safe Dynamic Risk-Budgeted Early Exit with Risk-Safe KV Reclamation for Edge LLM Reasoning Serving**

This repository implements **ConPAREX**, the edge-serving journal extension of **PAREX** (`cs-paper-v0.3`),
including:
- Full **Phase 0** discrete-event continuous-batching CPU experiments (**C1–C6**) directly reusing existing
  server trace stores (`/mnt/primary/early-exit/main-experiments/cells/`);
- Full **Phase 1** live single-GPU vLLM Automatic Prefix Caching (APC) calibration and concurrent serving
  harness (**C7a / C7b**);
- Automated finite-stream score checks, delayed-feedback gain diagnostics, **GPU/timing resource conservation**, and numerical parity checks with
  `cs-paper-v0.3` in serial static mode.

For a concise technical specification and line-by-line audit checklist (for human or AI code review), see
[CONPAREX_REVIEW_GUIDE.md](CONPAREX_REVIEW_GUIDE.md).

---

## Key Components

- [src/dynamic_parex/conparex.py](src/dynamic_parex/conparex.py) — First-class **ConPAREX** API (`make_conparex`, `ConParexScheduler`, `ConParexConfig`).
- [src/dynamic_parex/controller.py](src/dynamic_parex/controller.py) — Concurrency-safe fixed-scale `DynamicLogThresholdController` + Theorem 1 auditor + `DecreasingStepDynamicController`.
- [src/dynamic_parex/predictor.py](src/dynamic_parex/predictor.py) — `cs-paper-v0.3`-faithful causal K1 features + EWMA forgetting / continual / freeze200 ridge-logistic predictor.
- [src/dynamic_parex/lyapunov.py](src/dynamic_parex/lyapunov.py) — `SimpleLoadRuleScheduler` (`ConParexScheduler`), `select_risk_safe_kv_shed` (Theorem-1-safe KV reclamation), plus `LyapunovQueueScheduler` comparator.
- [src/dynamic_parex/baselines.py](src/dynamic_parex/baselines.py) — `Full`, `StaticBudget`, `DEER@0.95`, full concurrent **LASER** (Tang et al., arXiv:2606.31580, Eqs. 5–8), `Static-PAREX`, `ConPAREX`, and `Lyapunov-PAREX`.
- [src/dynamic_parex/simulator.py](src/dynamic_parex/simulator.py) — Continuous-batching edge GPU simulator with **in-place preemption resume** and **machine-precision GPU & timing conservation**.
- [src/dynamic_parex/conparex_suite.py](src/dynamic_parex/conparex_suite.py) & [src/dynamic_parex/plotting_conparex.py](src/dynamic_parex/plotting_conparex.py) — Complete **C1–C6** journal experiment runners, automated matched-disagreement & 2×3 factorial delta tables, and PNG/PDF figures.
- [src/dynamic_parex/live/](src/dynamic_parex/live/) — **C7a** GPU microbenchmark calibrator (`calibrate_gpu.py`), prompt exporter (`export_prompts.py`), and **C7b** live vLLM APC concurrent serving runner (`vllm_runner.py`).

---

## Quick Start

### 1. Local Tests & Synthetic C1–C6 Smoke Check
```bash
pip install -e ".[dev]"
pytest -q
python -m dynamic_parex.cli conparex-smoke --out outputs/conparex_smoke
```

### 2. Server Execution (Phase 0 CPU `C1–C6` & Phase 1 Live GPU `C7`)
```bash
# Phase 0 (CPU on existing server trace stores)
bash scripts/run_conparex_server.sh

# Phase 1 (Live vLLM + APC on RTX 4090 / A6000)
bash scripts/run_conparex_live.sh
```
See [RUNBOOK_SERVER.md](RUNBOOK_SERVER.md) and [CONPAREX_REVIEW_GUIDE.md](CONPAREX_REVIEW_GUIDE.md) for detailed multi-pod commands and audit criteria.
