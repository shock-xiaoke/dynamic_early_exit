# Validation and experiment scope

This server-delivery version includes the reviewed ConPAREX 0.2.1 research implementation. The original source directory and recorded datasets are not modified. No model weights, trace stores, private gold labels, generated results, or old paper checkout are distributed in this repository.

## What the checks establish

- Delivery checks completed locally: **32 pytest tests passed** (including the optional old-checkout/real-store comparisons available on this machine), all six shell scripts passed `bash -n`, and the package built and installed successfully into an isolated target directory. These are CPU/local checks, not Linux GPU benchmarks.
- CPU tests exercise policy behavior, finite-stream numerical invariants, synthetic E1-E6 runs, plotting, and store loading.
- Two optional compatibility tests compare against the separately available PAREX v0.3 checkout and a local trace store. On another machine they are skipped unless those inputs are provided. Set `APEE_V03_SRC` and `APEE_TRACE_STORE` to run them; the paths are not runtime dependencies.
- A mock-client test checks that live-runner queue waiting is included in end-to-end latency. Requests keep their scheduled arrival time while executor workers are occupied.

## What is not established by these checks

- Tracking-error rates, Lyapunov optimality/stability tradeoffs, and strict capacity-region expansion need their own assumptions, proofs, and experiments. A finite synthetic test cannot establish a universal theorem.
- The bundled hardware parameters are illustrative simulation inputs, including KV capacity and interference coefficients; GPU names do not make them measured profiles. In particular, the Qwen profile needs architecture-specific memory validation.
- Phase 1 has not been run on a real GPU in this delivery. Its HTTP requests generate reasoning in chunks. Automatic prefix caching may help repeated prefixes, but cache hits and persistent live KV residency are not guaranteed. Shedding is checked between client operations and is not immediate server-side cancellation or KV eviction.
- Live summaries currently report latency, SLO attainment, exits, and controller feedback. They do not measure actual endpoint disagreement or gold accuracy, and do not report streaming TTFT. Obtain independent reference/gold evaluation before making those claims.
- `calibrate_gpu` is an initial HTTP microbenchmark. It includes endpoint overhead, uses estimated context lengths, and does not implement a held-out simulator-fidelity study. Updating `default_tpot_s` changes a fallback; traces with recorded timings continue using those timings. A calibrated JSON alone is not a validation of the simulator.
- The default synthetic/real E1-E6 suites use model assumptions and dataset-derived workload/SLO settings. Inspect and fix these settings before using output as paper evidence. No execution-time guarantee is made for a pilot or full sweep.

## Delivery fixes

- Added explicit installation and isolated-environment commands, concrete repository URL, and Linux line-ending rules.
- Made optional PAREX compatibility paths configurable on Linux.
- Fixed the Phase-1 arrival driver: arrivals are registered independently of available executor workers; backlog and E2E latency include client queue waiting. Dispatch KV utilization is captured at dispatch instead of using the last checkpoint state.
- Preflight now fails when core Phase-0 dependencies are missing.

See `RUNBOOK_SERVER.md` for commands and output locations.

## Targeted recheck update

- Synced the simulator's preemption/resume changes, accumulated GPU/readout accounting, and separate queue/service timing from the local research source.
- Added regression tests that force preemption, check that each session starts once and checkpoints are not replayed, and verify GPU/time/readout conservation on the fixtures.
- Added static EWMA sweeps, a simple load rule, decoupled KV shedding, and the `recheck` CLI/server script. The R1 block normalizes GPU busy time to paired concurrent Full; the existing serial-reference field remains available under its explicit name and backward-compatible alias.
- Dynamic controllers now use a default normalization scale of 0.05 in this implementation; this changes their effective gain relative to the initial four-Pod runs. Static paper-parity defaults remain covered by the compatibility tests.
- The original four-Pod results are from the earlier simulator. The new suite still needs server-side replay before drawing revised performance conclusions.

## ConPAREX review

See [CONPAREX_CODE_REVIEW.md](CONPAREX_CODE_REVIEW.md) for the review findings and fixes. The new regressions cover configuration propagation, repeated preemption, partial progress, hard KV limits, actual feedback-update oscillation metrics, comparison interpolation, fixed-flow concurrency scans, and live telemetry locking. C7 remains experimental and has not been run here on a GPU.

## 0.2.1 C3 feasibility fix

Added a regression reproducing a 16,480-token single-request footprint under a 16,384-token pool. C3 now plans the shared workload before running policies, records and skips infeasible pool points consistently for every policy, and fails early if no requested pool is feasible. Questions and budgets remain unchanged. The CLI persists partial per-cell audits and marks final completion explicitly.
