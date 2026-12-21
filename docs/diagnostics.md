# Diagnostics

Diagnostics have stable codes, severity, stage, classification, message, scenario, evidence,
exception details, compact stack trace, and reproduction command when available.

Core codes:

| Area | Codes |
|---|---|
| Submission/startup | `SUB001` incomplete or invalid submission contract, `SET001` missing declared resources/dependencies in the matched environment, `INF001` checker/worker environment mismatch |
| Source/import | `SRC001` syntax, `SRC002` import/entry resolution, `SRC_ADAPTER_SIGNATURE001` incompatible adapter factory signature |
| Triton static | `TRITON001` launch/signature, `TRITON002` compile-time block dimensions, `TRITON003` block/mask broadcast, `TRITON004` dot shape, `TRITON005` proven active-lane bounds defect, `TRITON101` unresolved static coverage |
| Device/batch | `DEV001` hard-coded CUDA, `DEV002` direct `.cuda()`, `BAT001` literal batch |
| Data/shape | `DAT001` input contract, `DAT002` target dtype, `DAT003` declared dependency metadata, `SHP001` rank, `SHP002` matmul, `SHP003` residual/broadcast, `SHP004` reshape, `SHP005` trusted operator contract violation |
| Construction/output/loss | `CON001`, `OUT001`, `LOS001`, `VAL001`, `FIX001` |
| Autograd/optimizer | `AUT001` detached loss, `AUT002` backward, `AUT003` missing gradient, `OPT001` empty/invalid optimizer, `OPT002` foreign parameters |
| CPU algorithms | `RUN001` fit/execution exception; shared `DAT*`, `SHP*`, `OUT001`, and `NUM001` checks cover fixtures and predictions |
| Numeric | `NUM001` non-finite loss/output, `NUM002` non-finite gradient, `NUM003` non-finite parameter after optimizer step, `NUM004` observed CPU values overflow/underflow under a requested precision cast (risk only) |
| Hardware/resource | `GPU001` precision, `GPU002` architecture, `GPU003` GPU canary required, `GPU004` CUDA environment unavailable, `MEM001` analytical memory risk |
| Isolation/checker | `NET001` blocked network dependency, `INFRA003` CPU file resource unavailable, `CHK001` unsupported/resource limit, `CHK002` timeout, `CHK003` checker failure |

`confirmed_candidate_failure`, `inconclusive`, `checker_error`, `risk`, and `informational`
classifications are intentionally separate. Timeout alone never becomes a candidate defect, and
an export/meta failure alone never hard-rejects a candidate.

For [Triton](triton.md), completed guarded CPU interpretation and reference comparison can
resolve a static coverage gap for the same declared kernel. The original finding remains in
the report alongside its bounded resolution. Actual interpreter output, gradient or memory
contract violations use `RUN001`; unsupported interpreter behavior uses `RUN002` and keeps
incomplete coverage. Neither static nor interpreter success establishes native CUDA correctness.

`RUN002` also covers observed native multiprocessing creation failures with `EAGAIN` or
`ENOMEM`. The receipt identifies the verified stdlib call site and observed resource limits;
it does not assume which resource was exhausted. Arbitrary candidate-raised errors with the
same errno remain failures. These are execution-environment constraints, not dataset defects.

`INFRA003` includes a confirmed file-size limit during checkpoint writing. Torch may
wrap the write error with a cleanup error; the observer correlates the original exception,
installed writer and actual limit exhaustion. An error message alone is not sufficient.
Such infrastructure failures retain an inconclusive stage and the cause. Final admission is
`PASS_INCONCLUSIVE` only when validated launch prerequisites remain sufficient; otherwise it
is `BLOCK_INCONCLUSIVE`.

`SRC_ADAPTER_SIGNATURE001` confirms that `adapter.build_model(context)` cannot bind
to an undecorated local method whose binding is unchanged by module or constructor
effects. Inherited, decorated or dynamically replaced methods remain unclassified
by this rule; their runtime checks still apply.

In legacy component checks, an unexpected keyword argument reproduced during real CPU fixture preparation is
a confirmed `RUN001` execution failure. Missing fixture files or metadata remain
inconclusive; the same exception during abstract execution is not sufficient to
confirm a candidate defect.

An absent absolute local model path reported through Transformers' hub loader also
remains `FIX001`, even when that library wraps the missing path in `OSError`. Invalid
remote identifiers and malformed configuration files remain construction failures.

`GPU003` is emitted by `checks/source/ast_checker.py`. In the shared-contract path, a verified
zero-argument `torch.cuda.is_available()` probe is informational: CPU startup makes it false
without querying the local GPU. The declared CPU path and references are exercised; CUDA kernel
correctness remains unverified. Unresolved computation/import obligations remain separate.

For legacy component analysis, a literal CUDA/CPU device choice,
a CUDA seed-only guard, or DataLoader pinned-memory selection is informational: these
patterns alone do not establish an untested computation branch. Other availability-based
branches, GPU-only imports, streams and extension builds remain inconclusive. Function
names such as `main` do not exempt computation from this rule.
Plain zero-argument helpers that only return literal `"cuda"` or `"cpu"` choices are
also device selection when their body and torch binding are verified. Additional work,
decorators, arguments or ambiguous bindings keep the availability check inconclusive.
Allocator cleanup is also informational for a verified `empty_cache()`-only guard,
including `device != "cpu" and torch.cuda.is_available()`: the preceding comparison
runs on CPU too. Reversed conditions, additional branch effects and ambiguous torch
bindings remain inconclusive; CUDA allocator behavior itself remains untested.

A CUDA availability choice used exclusively for a nonnegative DataLoader worker count
is also informational when the loader binding and uses can be resolved. Its evidence
explicitly leaves multiprocessing, worker RNG and data order untested. Uses in computation,
custom worker hooks, additional worker options or ambiguous bindings remain inconclusive.

Job outcomes are `PASS`, `PASS_WITH_RISK`, `PASS_INCONCLUSIVE`, `BLOCK_INCONCLUSIVE` and `FAIL`.
The two inconclusive outcomes distinguish provisional admission from blocked launch; neither
is a startup certificate. Stage `INCONCLUSIVE` and source `UNKNOWN` remain unchanged.
Successful bounded
startup alone does not verify the complete declared workflow. Source `UNKNOWN` may be
resolved by runtime evidence covering the relevant obligation; missing required CPU evidence
remains inconclusive. `PASS_WITH_RISK` is limited to identified GPU-only verification gaps
after all applicable CPU checks pass. Syntax errors in declared source files still fail.
Old adapter signature/shape findings do not establish a defect in a different declared
pipeline; they remain visible in the report.

`coverage.startup.outcome_category` distinguishes `contract_failure`, `setup_failure`,
`software_failure`, `inconclusive`, `checker_infrastructure_error` and `pass`.
The stage status `INTERNAL_ERROR` denotes checker/infrastructure errors. A required stage
that is skipped, times out or lacks its completion receipt cannot produce a startup `PASS`.
Missing or inconsistent contract/isolation receipts are checker errors.

Explicit `--only` runs preserve component diagnostic aggregation. They have
`coverage.scope: component_diagnostics`, no startup certificate and no whole-job submission
recommendation. `gpu_check_required` and `cuda_execution: NOT_RUN` retain their coverage
meaning; no result claims CUDA numerical correctness.

