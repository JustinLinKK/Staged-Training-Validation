# Architecture

The default path validates one immutable execution contract and performs bounded CPU startup.
The controller parses source and metadata without importing candidate code. Runtime hooks execute
in an isolated CPU child using the same preparation and model code declared for real execution.

| Stage | Evidence |
| --- | --- |
| `submission_contract` | Resolved code/helper hashes, worker identity, dependencies, resources, paths and shared callable hooks |
| `static_source` | Declared-source analysis bound to the resolved contract; established defects and unresolved source obligations |
| `hardware` | Intended target GPU/software/backend/precision compatibility; CPU jobs do not require a GPU |
| Speculative snapshot | Provisional admission only after contract, source and applicable target prerequisites pass |
| `startup` | Bounded real preparation, collation, model construction, neural update or CPU fit/predict, then tiny validation |
| Final report | Completed evidence, remaining obligations, risk and one of the five admission states |

`PASS` and `PASS_WITH_RISK` require completed bounded obligations. `PASS_INCONCLUSIVE` permits
provisional admission with validated prerequisites but incomplete execution evidence.
`BLOCK_INCONCLUSIVE` withholds admission when prerequisites or trustworthy evidence are missing.
Confirmed candidate defects and target incompatibilities produce `FAIL`. Raw stages retain their
own statuses, including `INCONCLUSIVE`; the final admission state does not erase them.

## Asynchronous execution

`submit()` uses a shared four-check service by default. A slot covers the API supervisor and its
CPU startup child; it is not a cap on every operating-system process or on GPU jobs. The service
also applies a 60 GiB aggregate reservation ceiling and checks available host memory. Reservations are shared within one Python process. Separate host processes require external
coordination for a deployment-wide memory ceiling.

A single request clock covers queue wait and execution, capped at 300 seconds. An initial
validated snapshot may return while startup continues. The completion preserves observed failure,
checks source identity and emits final evidence. Cancellation stops the owned process group and
releases admission resources. The host cancels unfinished checks on every terminal execution path.
See [integration](agent-integration.md) for late rejection and dispatch races.

## Bounded startup

Supported workload reductions are enabled by default. They sample declared real inputs and lower
supported iteration/estimator/model controls while preserving algorithm constraints and recording
original/tested settings. They do not certify full training, convergence, full-data refit, prediction
export or target CUDA correctness. `execution.reduced_workload: false` disables optional reductions
without turning preflight into full execution.

Custom CUDA operations require declared CPU references and metadata contracts. CUDA availability
is false in CPU simulation. Target capability checks use explicit target metadata; a local GPU or
successful FP32 reference does not prove target precision or kernel correctness.

## Isolation and retained component interfaces

Startup uses a separate process with private output paths and Python audit hooks by default.
The optional Linux bubblewrap mode requires read-only inputs, private writable paths, isolated
devices/PIDs and no network. Missing bubblewrap prerequisites block startup in that mode.
Worker requests/results use JSON, with bounded time, memory and process budgets.
These controls are not a complete security boundary against hostile native code; see
[security](security.md) for deployment requirements.

`--only` retains component diagnostics for legacy adapters, construction, abstract execution,
CPU training, validation and memory estimates. Component success does not authorize a whole job.
The v0.2 adapter-only pipeline and hidden-width reduction studies are historical; current admission
requires the shared execution contract.
