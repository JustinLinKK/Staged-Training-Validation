# Integrating staged validation into an MLE agent

For explicit Triton kernels, including kernels called by PyTorch models, see the
[Triton contract and integration guide](triton.md). The same speculative admission,
background checking and cancellation lifecycle applies to these mixed dependencies.

This guide describes the current contract-based workflow. It replaces the v0.2 adapter-only
`STATIC_PASS` / `FULL_PASS` integration. The Python import remains `model_preflight`; the
repository is [Staged-Training-Validation](https://github.com/JustinLinKK/Staged-Training-Validation).
Install this repository at a pinned commit, not the unrelated package of the same name on PyPI.

## Default execution policy

| Setting | Default | Meaning |
| --- | --- | --- |
| Reduced workload | Enabled | Use supported reductions and small real samples before expensive work. |
| Speculative static admission | Enabled in `submit()` | Queue after validated launch prerequisites; active checking continues. |
| Concurrent checks | 4 per shared service | Slots include static setup and active CPU checking. |
| Total deadline | 300 seconds per request | Includes queue wait, imports, validation, CPU work and reporting. |
| GPU use by preflight | None | Target metadata is checked without initializing the local GPU. |
| Full-training execution | Disabled | Check startup and tiny validation, not every epoch or export path. |
| Report cache | Disabled for speculative submissions | Keep the active result bound to this invocation. |

A check has an API supervisor and an isolated CPU worker; four concurrent checks does not mean
four operating-system PIDs including every child. `execution.maximum_processes` controls the
worker's process budget separately. Neither setting limits GPU training concurrency. Multiple
framework processes must share a service or an external admission coordinator if four is to be
a deployment-wide limit. Memory admission can reduce concurrency below four.

## States and evidence

| Final status | Admit? | What has been established |
| --- | --- | --- |
| `PASS` | Yes | All applicable bounded CPU startup obligations completed. |
| `PASS_WITH_RISK` | Yes | CPU obligations completed; explicit remaining risks require target-GPU execution. |
| `PASS_INCONCLUSIVE` | Provisionally | Launch prerequisites passed, but some required CPU evidence remains unavailable. |
| `BLOCK_INCONCLUSIVE` | No | Launch prerequisites or trustworthy admission evidence are missing. |
| `FAIL` | No | Evidence establishes a candidate software defect or target incompatibility. |

Stages and diagnostics retain `INCONCLUSIVE` and source `UNKNOWN`. They describe missing
knowledge; final status adds the admission decision. Legacy overall `INCONCLUSIVE` input is
not an instruction to launch. Never turn an unknown string into a pass.

`PASS_INCONCLUSIVE` is **not** a startup certificate and must not count as a validated success.
It is allowed only with a validated, hash-bound resolved contract, completed nonblocking source
checks and passing target-compatibility prerequisites when CUDA is requested. Missing required
files, invalid contracts, changed code, missing target prerequisites and untrusted receipts block.
A CPU timeout or unsupported operation after valid prerequisites may retain provisional admission.
Confirmed candidate failures take precedence over uncertainty elsewhere.

Examples: unsupported nested sampling can permit provisional admission; a missing declared helper
blocks; a design requiring Blackwell on an Ada target fails when the incompatibility is established.
A checker sampling error is not a dataset defect. A failure introduced by reconstructed helper
code is not evidence that the original candidate is buggy.

## Install and verify the worker

```bash
git clone https://github.com/JustinLinKK/Staged-Training-Validation.git
cd Staged-Training-Validation
# In production, check out the commit pinned by your framework.
python -m pip install -e .
python -c 'import model_preflight; print(model_preflight.__version__)'
```

Use Linux or WSL2 and the interpreter that will execute the candidate's shared hooks. Install
candidate dependencies there. Bounded startup defaults to a separate `process_sandbox` worker
with CPU-only device visibility, private output paths and offline settings. To require mount
and network namespace isolation, configure `MODEL_PREFLIGHT_ISOLATION=bubblewrap` on a worker
with `bwrap` and working user namespaces. Keep generated code out of the controller process.

Run the included **synthetic demonstration**, which is not corpus or GPU validation:

```bash
python -m pip install numpy  # dependency of this demonstration
python examples/shared_startup/prepare.py --output /tmp/preflight-demo/manifest.json
model-preflight check /tmp/preflight-demo/manifest.json --report /tmp/preflight-demo/report.json
```

The preparation script records the current worker identity and installed dependency version.
Regenerate its manifest if moving to another worker. The demo deliberately uses CPU fit/predict;
there is no artificial neural-network adapter requirement for ordinary CPU algorithms.

## Generate the execution contract with the candidate

Require the agent to generate shared callable hooks and a literal `PREFLIGHT_SUBMISSION` mapping.
Parse the mapping without importing candidate code. The framework resolves paths, pins code and
fills trusted worker identity. Persist the resolved submission and its canonical hash.

The [manifest reference](manifest.md) and [schema](../src/model_preflight/manifest/schema_v1.json)
define the complete wire format. Do not guess missing helpers or manufacture missing data.

| Declaration | Required contents |
| --- | --- |
| `entrypoint` | The real `module:function` training entrypoint. |
| `code_files` | Candidate and every helper, with immutable SHA-256 identities. |
| `worker` | Trusted Python executable/version, worker ID and environment identity. |
| `dependencies` | Distribution versions and import names; GPU-only dependencies identify their execution phase. |
| `resources` | Named datasets, metadata, tokenizers, checkpoints and caches with actual paths and identities where required. |
| `paths` | Existing working, output and scratch directories with explicit writable scope. |
| `inputs` | Named feature shapes/dtypes and target convention; runtime-dependent dimensions stay explicit. |
| `settings` | Seed, training/CPU batch sizes, precision, intended device and parameters. |
| `pipeline` | Shared hooks for the real preparation, model and startup operations. |
| `target_environment` / `requirements` | Intended GPU/software and selected backend/precision capabilities for CUDA jobs. |

Resolve the contract on the intended execution worker before handing it to the checker. CPU
simulation can use a CUDA-capable Python environment with GPU access hidden; a different CPU
machine does not automatically satisfy an execution-worker identity declaration. Target-device
metadata describes the eventual training GPU, not whichever GPU happens to be near the checker.

### Shared hook interfaces

```python
def dataset(context): ...
def transform(sample, context): ...
def collate(samples, context): ...
def model(context): ...
def optimizer(model, context): ...
def forward(model, batch, context): ...
def loss(prediction, batch, context): ...
def train(state, context): ...
```

`collate` returns `{"features": {"name": values}, "target": targets}`. The hooks use resolved
`context["resources"]` paths and respect the checker-provided batch/device/settings context.
`train(state, context)` consumes the same prepared pipeline objects when actual execution starts.
Keep module import free of training, GPU initialization and downloads.

For `kind: cpu`, replace `optimizer`, `forward` and `loss` with `fit(model, batch, context)` and
`predict(model, batch, context)`. Preserve fitted state; a stateless algorithm can use a no-op fit.
Do not wrap a tree, retrieval method or ordinary CPU algorithm in a dummy neural model.

Held-out validation declares `validation_dataset`, `validation_predict` and `validation_metric`
together; optional validation transform/collate hooks otherwise reuse training hooks. Without
separate validation, the report explicitly identifies reuse of the startup batch. Data access
observations alone do not prove disjoint train/validation splits.

### Reduction and CPU references

The default executes one bounded neural forward/loss/backward/update, or a small CPU fit/predict,
then tiny validation. It reduces supported iteration/estimator counts and declared data/model
controls before expensive work. It records original/tested settings and selected real data.
It does not run full cross-validation, full-data refitting, final prediction export or convergence
checks. `cpu_execute_full_workflow` does not enable those phases in default admission.

Use `settings.parameters.bounded_startup` for explicit supported sampling requirements and
coupled model overrides. Samples must satisfy the algorithm: class counts, holdout sizes,
quantile strata, vocabulary thresholds and nested sampling matter. If no valid bounded sample
can be established within the budget, retain uncertainty instead of inventing labels or claiming
the original algorithm failed. Sampling and scheduler horizons must remain distinguishable.

GPU-only imports belong behind the declared GPU execution path. A custom CUDA operator needs
an explicit CPU reference and metadata/gradient contract for the operations being exercised.
The CPU worker treats `torch.cuda.is_available()` as false; that does not verify CUDA kernels.
FP32 startup does not prove FP8/NVFP4 numerics or target precision equivalence. Metadata-based
hardware rejection and actual GPU execution evidence are separate obligations.

## Python integration

The default `submit` service shares four slots across calls in this Python process:

```python
from model_preflight import submit

handle = submit("preflight.yaml")
initial = handle.initial
persist(initial.to_dict())  # framework-owned journal
if initial.admission_allowed:
    job = enqueue_training(initial.request_id)  # retain this correlation
else:
    route_diagnostics(initial)

# Keep the service process alive. This call never blocks.
update = handle.poll()
if update.terminal:
    persist(update.to_dict())
```

`persist`, `enqueue_training` and `route_diagnostics` are framework callbacks, not checker APIs.
A pending `PASS_INCONCLUSIVE` has `terminal=false`; a completed unresolved result may have the
same status with `terminal=true`. Inspect `terminal`, not the spelling of the status. A job can
finish checking before `submit` returns, in which case `initial` is already terminal.

For explicit lifecycle ownership:

```python
from model_preflight import PreflightService

service = PreflightService(max_workers=4)
handle = service.submit("preflight.yaml")
# When the matching GPU job succeeds, fails, is discarded or is superseded:
handle.cancel("gpu_job_finished")
service.close()  # cancel remaining checks owned by this service
```

Do not call `completion.result()` on the agent's critical path unless intentionally waiting.
Register a completion callback or poll alongside the scheduler's existing event loop. Use
`check("preflight.yaml")` for synchronous audits; it does not provide early return.

CLI JSON events expose the same interface:

```bash
model-preflight check preflight.yaml --format events
```

The event envelope is version 2. Statuses `STATIC_PASS` and `FULL_PASS` from the old release are
replaced by the states above. A final event contains the checker report when available; controller
errors/cancellation carry explicit error metadata. Do not treat successful JSON parsing or a
process exit alone as evidence of validation. If `--report` or `--junit` is requested but a
controller error leaves no report, the CLI emits the terminal event and returns 40 explicitly. CLI exit 0 includes provisional admission; inspect
status and certificate. Exit 10 is `FAIL`, 20 is blocked/legacy inconclusive, 30 invalid outer
manifest, and 40 a CLI controller exception before a structured result.

## Queue integration and cancellation

```mermaid
flowchart TD
    A[Generate candidate and contract] --> B[Resolve and validate launch prerequisites]
    B -->|Invalid or unavailable| C[BLOCK_INCONCLUSIVE]
    B -->|Confirmed defect| D[FAIL]
    B -->|Eligible| E[PASS_INCONCLUSIVE: provisional queue admission]
    E --> F[Bounded CPU check continues]
    E --> G[GPU queue and resource admission]
    F -->|Checks completed| H[PASS or PASS_WITH_RISK]
    F -->|Supported uncertainty or timeout| I[PASS_INCONCLUSIVE: unresolved]
    F -->|Defect or invalid evidence| J[Reject or revoke queued admission]
    G --> K[GPU execution terminates]
    K --> L[Cancel unfinished CPU check]
```

1. Start preflight once for each immutable candidate revision; persist the intermediate result.
2. After provisional admission, continue review and GPU queuing while the same CPU check runs.
3. Revalidate source/contract/resource identity and actual target compatibility at dispatch.
   A changed revision must receive a new check; do not reuse a stale certificate.
4. A later `FAIL` or `BLOCK_INCONCLUSIVE` revokes pending admission. Request cancellation if
   queued. Record whether cancellation actually succeeded; it may race with GPU dispatch.
5. Preserve the GPU outcome if execution has already started. A late checker result must not
   overwrite the actual execution result or pretend that GPU work was prevented.
6. Any terminal GPU outcome, superseded revision, discarded node or host shutdown cancels that
   request's unfinished checker process group. Never kill unrelated training or checker jobs.
7. The 300-second clock is never reset by queue waits or repeated polling. Preserve completed
   evidence on timeout; do not automatically start another full check.

Four worker slots bound this service's checking concurrency. The service reserves each manifest's
maximum CPU memory plus 1 GiB supervisor overhead under a 60 GiB aggregate ceiling and checks
available host memory; fewer than four checks may fit. Memory waiting consumes the same request
deadline. The host must additionally budget CPU and disk. MLEvolve's native coordinator also
retains its 60 GiB guard. Memory reservations are shared across services within one Python process; separate host processes
need an external coordinator for a deployment-wide memory ceiling.

## MLEvolve integration points

In the local flat checkout, the integration lives in `engine/preflight.py`,
`engine/preflight_background.py`, `engine/executor.py`, node state and generation prompts.
The published multi-agent repository places its agent implementations under `Agent/`.
Follow the [MLEAgent integration guide](https://github.com/JustinLinKK/MLEvolve/blob/hardware-awared/Agent/MLEvolve/docs/model_preflight_admission.md)
for framework hooks and migration; installing or updating the checker gitlink alone does not
insert these hooks into another agent.

The flat integration defaults are:

```yaml
preflight:
  enabled: true
  reduced_workload: true
  speculative_admission: true
  maximum_concurrent_workers: 4
  cpu_timeout_seconds: 300
  cache: false
```

These are host settings, not fields to paste into the checker's outer manifest. GPU scheduling
remains independent. To disable early return for an audit, set `speculative_admission: false` or
use the synchronous checker API. Turning off optional workload reductions does not remove the
bounded startup scope or the 300-second deadline.

## Reporting, repair and migration

Store request/node/revision IDs, checker commit/version, contract and source hashes, stages,
raw diagnostics, intermediate/final admission, cancellation, durations and actual execution result.
Keep `checker_status`, `admission_allowed` and `execution_status` separate. Count both inconclusive
states as unresolved validation, even when execution is permitted.

Classify failures before repair: confirmed candidate defects, checker defects, contract or harness
problems, and evidenced dataset defects. Preserve dataset exclusions with evidence and report them
separately from attempted nodes. Do not repair candidate algorithms merely to improve checker
pass rates. Do not label missing reconstruction helpers as missing datasets.

When migrating from v0.2:

- Replace adapter-only declarations with the shared submission contract. `--only` remains component
  diagnostics and never grants whole-job admission.
- Replace `STATIC_PASS`/`FULL_PASS` branching with `admission_allowed`, `terminal`, the five final
  statuses and the startup certificate. Preserve unknown diagnostic details.
- Connect completion, cancellation and immutable source identity to the scheduler's node lifecycle.
- Use one shared four-slot coordinator. Do not create one four-worker service per node.
- Test known-valid, known-buggy, missing-contract, timeout, late-failure, cancellation and source-change
  cases. Verify that worker slots and memory reservations are released on every termination path.
- Pin the checker commit and test the affected subset once. Historic audit totals belong to their
  original implementation; do not present them as measurements of the new release.
