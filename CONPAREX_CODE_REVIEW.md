# ConPAREX code review and delivery

## Outcome

The reviewed release retains C1-C6 and the experimental C7 tools. The delivery checks include the original tests, the previously shipped live-arrival regressions, and nine new review regressions. The comparison percentages in the original design guide are author-provided context; this review does not independently reproduce those performance findings.

## Findings addressed

1. **Live arrival regression.** The incoming runner restored an older worker-local arrival clock that omitted executor queue time. Restored the scheduled-arrival driver and input validation. Dispatch KV utilization is captured at dispatch, and stale shed targets are cleared on completion.
2. **Custom `b_max` ignored.** The factory changed the configuration after the controller was constructed. It now passes the bound into the actual controller constructor and validates configuration endpoints.
3. **Rebuild work mixed with decode progress.** Adding resume overhead to the remaining decode segment could make estimated generated progress move backwards under repeated preemption. Rebuild work is tracked separately and consumed before decode work. Interrupted unfinished rebuilds are replaced, while actual processed rebuild seconds/tokens remain charged.
4. **In-progress generation at KV reclamation.** Resource accounting now includes estimated reasoning/readout tokens already processed even when an older answer is delivered. Within a recorded block, progress remains a linear timing-model estimate, not token-by-token GPU instrumentation.
5. **Impossible single-request KV footprints silently clipped.** An oversized request now raises an explicit error. The regression fixture's pool was increased to fit one complete request while still forcing multi-request preemption.
6. **Oscillation measured from stale dispatch snapshots.** Outcomes now record controller thresholds immediately before and after feedback updates. Oscillation statistics use those actual updates rather than old thresholds reordered by completion time.
7. **C2 comparison extrapolation and aggregation.** Comparisons are computed per workload seed. Out-of-range targets produce NaNs; duplicate disagreement points use a deterministic minimum-P95 tie choice consistently across metrics. Linear interpolation is descriptive and does not establish an executable policy with interpolated P95. Static EWMA configurations use a common effective controller gain of 1.0.
8. **C5 changed multiple factors.** The concurrency sweep now holds the arrival flow, arrival random seed, and queue-map endpoints fixed across concurrency settings. Both reference and per-concurrency capacity estimates are recorded. Changing concurrency can still change completion order, predictor data and dynamic targets; those are outcomes of the system experiment.
9. **Audit false positives and interpretation.** Empty or non-finite resource data fail validation. Raw errors and absolute/relative tolerances are recorded. At least one nonempty controller audit is required. Score checks are distinct from actual endpoint disagreement and Gold accuracy; finite examples do not prove the tracking theorem or capacity-region inclusion. Variable-step checks remain empirical diagnostics, and the fixed-step proof cannot simply be reused as a variable-step proof.
10. **Live HTTP under the policy lock.** Telemetry is polled outside the mutex; policy code reads a cached snapshot. Logical request counts avoid double-counting backend HTTP requests. Telemetry initialization fails visibly when unavailable, and subsequent polling failures are reported. Policy callback CPU counters use thread CPU time.
11. **Premature conclusions in figures.** Titles now describe measured tradeoffs instead of asserting frontier superiority or positive synergy before reading the data. C3 additionally writes per-seed interaction contrasts in `c3_interactions.csv`; their interpretation depends on the metric scale.
12. **Reproducibility and delivery.** Added `run_config.json` with commit, tracked-code dirty status, CLI parameters, hardware profile and store-manifest hashes. Failed experiments retain diagnostics in an archive while preserving the nonzero exit status. Preserved Linux-compatible paths, dependencies and executable shell modes. EWMA fit diagnostics use a bounded history.

## Scope of the checks

- Tests exercise serial paper compatibility, real local store loading, forced preemption, repeated preemption, resource/timing conservation, score feedback, C1-C6 synthetic pipelines and plotting, matched-comparison edge cases, and a mock HTTP harness.
- The hardware profiles and continuous-batching model remain assumptions. Conservation checks establish bookkeeping properties of that model; they do not validate it against a GPU runtime. Prefill/decode interference, readout cache lifetimes and partial-block token estimates need measurement or sensitivity analysis for hardware claims.
- C2 CPU counters cover instrumented Python policy callbacks with precomputed answer-equivalence data. They do not include a deployed text-equivalence judge, GPU execution, or HTTP latency.
- The physical-state map has no cumulative virtual queue, but it retains a smoothing state; it is not mathematically stateless.
- LASER and DEER are the implementations/adaptations included here. This review does not establish an independent reproduction of their official systems.

## C7 readiness

C7 is an experimental HTTP integration harness, not a persistent-sequence vLLM scheduler extension. Reclamation is observed between chunk requests; it does not abort an in-flight HTTP generation or explicitly evict cached blocks. APC hits and cache residency are not guaranteed. Cross-policy cache state, reference/Gold evaluation, streaming TTFT, and held-out hardware-calibration fidelity are not established by the CPU tests. Use an otherwise isolated server and independently control cache state before drawing serving-performance conclusions. The HTTP calibration utility remains an initial microbenchmark.

Start with the four-Pod CPU commands in `RUNBOOK_SERVER.md`; keep prior results separate from this reviewed release.
