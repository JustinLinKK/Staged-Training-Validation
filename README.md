# Staged Training Validation

Validate a generated training job's launch contract and bounded CPU startup before GPU execution.
The checker follows the declared real data preparation, model, loss and optimizer, or the real
fit/predict path for CPU algorithms. It does not initialize or execute a GPU.

[Explicit Triton kernels](docs/triton.md) are supported standalone and inside PyTorch pipelines.
The CPU worker interprets declared kernels and compares outputs and required gradients with
their references; native CUDA behavior remains a separate GPU validation obligation.
The [merged checker validation](docs/evaluation/triton-contracts-20261220.md) covers the 26
incomplete contracts from the [500-case CPU evaluation](docs/evaluation/triton500-20261220.md).
All 26 completed contracts passed the bounded checks with GPU risk retained. The original
controls remain inconclusive. [Jetson results](docs/evaluation/triton-jetson-20261219.md)
have their own version and device scope.

The current workflow enables reduced workloads and speculative static admission by default.
`submit()` shares **four concurrent checks** in one host process. Each request has a **300-second
total budget**, including waiting for a slot. A provisional result permits queuing while the same
check continues in the background.

[Agent integration](docs/agent-integration.md) · [Manifest and submission contract](docs/manifest.md) ·
[Diagnostics](docs/diagnostics.md) · [Development](docs/development.md)

The [consolidated recorded evaluation](docs/recorded-node-results.md) reports 750 unique nodes
in one table, retaining each node's latest recorded result. It includes per-node provenance
and explicitly identifies its measured checker versions; it is not a rerun of this release.

## Install

Use Python 3.10+ on Linux or WSL2 in the intended candidate environment. The default CPU
worker uses `process_sandbox`. Select `MODEL_PREFLIGHT_ISOLATION=bubblewrap` to require
namespace isolation. Install the candidate's dependencies and make its declared assets available.
The public PyPI package named `model-preflight` is unrelated; install this repository:

```bash
git clone https://github.com/JustinLinKK/Staged-Training-Validation.git
cd Staged-Training-Validation
python -m pip install -e .
```

Pin a commit in production. The Python import and executable names remain `model_preflight`
and `model-preflight`. No package download or dataset substitution occurs during candidate startup.

## Quickstart

Generate a contract for the included synthetic CPU demonstration in the current environment:

```bash
python -m pip install numpy  # dependency of this demonstration
python examples/shared_startup/prepare.py --output /tmp/preflight-demo/manifest.json
model-preflight check /tmp/preflight-demo/manifest.json --report /tmp/preflight-demo/report.json
```

This demonstration verifies setup and interfaces, not corpus accuracy, real model quality or CUDA.
For production, provide the complete [shared submission contract](docs/manifest.md) with real
resources and the same callable hooks used by training.

```python
from model_preflight import submit

handle = submit("preflight.yaml")
print(handle.initial.status, handle.initial.admission_allowed)
# Continue agent work and GPU queuing when admission_allowed is true.
update = handle.poll()  # nonblocking; inspect update.terminal
# When the corresponding GPU job finishes, fails or is discarded:
handle.cancel("gpu_job_finished")
```

Use `PreflightService(max_workers=4)` when explicitly owning a service's lifecycle, and call
`service.close()` on shutdown. Share a service across nodes; separate Python processes need
an external coordinator for a global limit. The service reserves each manifest's memory limit
plus 1 GiB supervisor overhead, checks host availability and applies a 60 GiB aggregate ceiling.
GPU scheduling concurrency is independent.

A synchronous audit uses `from model_preflight import check; report = check("preflight.yaml")`.
CLI event streaming uses `model-preflight check preflight.yaml --format events`. Neither path
requires a training adapter to imitate a different model or algorithm.

## Outcomes

| Status | Admission | Interpretation |
| --- | --- | --- |
| `PASS` | Allowed | All applicable bounded CPU startup checks completed. |
| `PASS_WITH_RISK` | Allowed | CPU obligations completed; explicit remaining risks require GPU execution. |
| `PASS_INCONCLUSIVE` | Provisional | Launch prerequisites passed; required CPU evidence is still incomplete. |
| `BLOCK_INCONCLUSIVE` | Blocked | A valid launch contract or trustworthy prerequisite evidence is unavailable. |
| `FAIL` | Rejected | An established candidate defect or target incompatibility. |

`PASS_INCONCLUSIVE` is never a startup certificate or a validated success. Stage-level
`INCONCLUSIVE`, source `UNKNOWN`, raw diagnostics and the cause of missing coverage remain
visible. A missing helper or dataset path blocks launch without implying an algorithm bug.
Unsupported CPU sampling after valid prerequisites can retain provisional admission. Confirmed
candidate or hardware failures take precedence over uncertainty elsewhere.

A pending speculative event has `terminal=false`. The initial event may already be terminal
if checking finishes quickly. A completed unresolved event may also say `PASS_INCONCLUSIVE`,
with `terminal=true`; use both fields. Event schema 2 replaces the old
`STATIC_PASS` / `FULL_PASS` lifecycle. Existing report and stage evidence remain separately scoped.

CLI exit codes are 0 for admitted statuses (including provisional), 10 for `FAIL`, 20 for
`BLOCK_INCONCLUSIVE` or legacy inconclusive reports, 30 for an invalid outer manifest/profile,
and 40 for an unreported CLI controller error. Consumers must inspect the report, not exit 0 alone.

## What runs

1. Validate code/helper hashes, dependencies, resource paths, worker identity, execution paths
   and the shared submission contract without importing candidate code.
2. Analyze declared source and check the intended target's hardware/software requirements.
   A CPU check does not query its local GPU to guess the target. Established Ada/Blackwell,
   CUDA/runtime/backend or precision incompatibilities reject the candidate.
3. Publish the static snapshot and provisional admission decision when prerequisites permit.
4. In an isolated CPU worker, execute bounded real preparation, collation and model construction,
   then one neural forward/loss/backward/update or a small CPU fit/predict, followed by tiny validation.
5. Preserve completed evidence, diagnostics, original/tested settings and the final admission state.

Supported workload reductions are enabled by default. Set `execution.reduced_workload: false`
to disable optional reductions; startup remains bounded and does not become full training.
Declare algorithm-specific minimum samples and coupled model overrides in the contract instead
of replacing the model or inventing inputs. The legacy full-workflow flag does not launch extra
training, cross-validation, full-data refits or prediction export during default admission.

The process worker redirects writes to private output and scratch paths and uses Python audit
hooks. See the [security model](docs/security.md) for OS-level isolation requirements.
`torch.cuda.is_available()` resolves to false in CPU startup. Custom CUDA operators need
declared CPU references; successful CPU references do not certify the CUDA implementation.
FP32 startup does not establish target precision numerics, convergence or full-data feasibility.

The checker retains component diagnostics through `--only`, including source, hardware, abstract
forward, construction and legacy adapter checks. These do not grant whole-job admission.
The [adapter API](docs/adapter-api.md) is retained for component users; new agent integrations
should use the shared contract and [current integration guide](docs/agent-integration.md).

## Framework responsibilities

Revalidate identities and target compatibility at dispatch. Revoke queued admission after a late
`FAIL` or `BLOCK_INCONCLUSIVE`, record whether cancellation succeeded, and preserve the actual
GPU result if the job already started. Any terminal execution outcome or superseded revision
must cancel its unfinished CPU check. Do not restart the five-minute clock on queue waits.

Count provisional inconclusive admissions separately from validated passes. Classify checker,
reconstruction/harness, candidate and dataset failures separately; exclude datasets only with
evidence. Historical experiment totals and v0.2 paper artifacts describe their recorded versions,
not this implementation. See [the integration guide](docs/agent-integration.md) for migration,
reporting, MLEAgent hooks and regression controls.
