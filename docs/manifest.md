# Manifest v1

The authoritative contract is `model_preflight/manifest/schema_v1.json`. YAML is accepted as the
wire format. Unknown fields are rejected to catch misspellings.

## Required startup submission

The default workflow requires `submission` version 1. A missing mapping or required field is
`BLOCK_INCONCLUSIVE` with a contract diagnostic (`SUB001`). The loader retains incomplete
mappings so the cause appears in the report without blaming the candidate algorithm.
Explicit `--only` runs component diagnostics; their results
do not establish that a complete job can start. The adapter and scenario fields described
below remain available for those diagnostics.

`submission` names the actual shared functions and resources used by training. It does not
authorize a simpler model or a substitute dataset. In MLEvolve, authors provide a top-level
literal `PREFLIGHT_SUBMISSION` dictionary. The integration fills the staged candidate path
and hash, worker identity and execution paths. Authors must explicitly declare helper files,
dependencies, resources, inputs, settings, pipeline functions and the training entrypoint.
Empty dependency/resource lists are allowed where applicable; missing lists are incomplete.

This example shows the resolved structure for a supervised PyTorch job. Replace all example
paths, worker values and hashes with values from the execution worker:

```yaml
submission:
  version: 1
  kind: pytorch
  entrypoint: candidate:train
  code_files:
    - path: /jobs/example/candidate.py
      sha256: <64 lowercase hexadecimal characters>
    - path: /jobs/example/data_helpers.py
      sha256: <64 lowercase hexadecimal characters>
  worker:
    id: <execution worker hostname>
    environment_id: <environment fingerprint>
    python_executable: /jobs/venv/bin/python
    python_version: <exact Python version>
  dependencies:
    - name: torch
      version: <exact installed distribution version>
      import_name: torch
  resources:
    - name: training_rows
      kind: dataset
      path: /datasets/example/train.csv
      required: true
      startup_read: true
    - name: heldout_rows
      kind: dataset
      path: /datasets/example/test.csv
      required: true
      startup_read: false
  paths:
    workdir: /jobs/example
    output_dir: /jobs/example/output
    scratch_dir: /jobs/example/scratch
  inputs:
    source: files
    features:
      values: {shape: [batch, 16], dtype: float32}
    target: {shape: [batch], dtype: int64, convention: class_index, num_classes: 3}
  settings:
    seed: 42
    train_batch_size: 128
    cpu_batch_size: 2
    precision: fp32
    device: cuda
    parameters: {learning_rate: 0.001}
  pipeline:
    dataset: data_helpers:dataset
    transform: data_helpers:transform
    collate: data_helpers:collate
    model: candidate:model
    optimizer: candidate:optimizer
    forward: candidate:forward
    loss: candidate:loss
    validation_dataset: data_helpers:validation_dataset
    validation_predict: candidate:validation_predict
    validation_metric: candidate:validation_metric
  target_environment:  # intended deployment, not the CPU checker's local GPU
    device: cuda
    gpu: {name: NVIDIA GeForce RTX 5090}
    platform: {os: linux}
    software: {driver: "580.100", cuda_runtime: "13.0", torch: "2.11.0", torch_cuda_build: "13.0"}
  requirements: {}  # explicitly no additional selected GPU/backend constraints
```

CUDA submissions must declare `target_environment.gpu.name`, for example
`NVIDIA L40S`, `NVIDIA B200` or `NVIDIA GeForce RTX 5090`, together with `device: cuda`,
`platform.os` and the intended deployment's `software` versions (`driver`, `cuda_runtime`,
`torch`, `torch_cuda_build` and selected backends). The bundled NVIDIA model registry
resolves compute capability without discovering a local GPU. A contradictory explicit
compute capability fails; an unrecognized model or missing required software metadata
remains unresolved. The integration preserves this declaration and never substitutes
local hardware observations. Only actual GPU training admission queries its assigned worker
to verify the declared target before importing candidate code.

For shared submission contracts, CPU startup resolves `torch.cuda.is_available()`
to `False` before importing candidate code and restores the function afterward.
The probe does not query local GPU hardware or make the result inconclusive;
`GPU003` is informational for a zero-argument availability check. The checker
executes the declared CPU path and operator references, while target compatibility
still uses the declared metadata. This does not verify CUDA kernel correctness.

`requirements` may specify `gpu.min_compute_capability` or an exact
`gpu.allowed_compute_capabilities` list; `software` entries with `name`, `min_version`,
`max_version` and `phase: runtime|build`; and selected `features` with `name`, `backend`,
`operation` and recipe `config`. FP8/NVFP4 require the specific selected feature. Rules are
versioned in `profiles/compatibility_rules_v1.json`; unsupported versions remain unresolved.
Runtime CUDA, driver, toolkit compiler and library versions are separate observations.
Prebuilt wheels do not require nvcc unless a build phase is explicitly selected.

Custom binary checks use `requirements.binaries: true` and an inspected
`target_environment.binaries` inventory: `complete`, `cubins: [sm_90, ...]` and
`ptx: [{target: compute_90, min_driver: ...}]`. The PTX driver floor must come from the
actual PTX toolchain, not a guessed CUDA runtime. An optional `kernels` list provides
separate coverage for each selected kernel. A flat inventory must cover every selected
kernel. Missing/incomplete inventories are inconclusive; only complete evidence of no
compatible binary rejects the job. These metadata checks do not execute or prove kernels.

`kind` is `pytorch` or `cpu` and must equal `candidate.kind`. Code paths resolve against
`candidate.root`; `workdir` resolves there too. Resource paths, version files, output and
scratch directories resolve against `workdir`. All three directories must already exist;
output and scratch must be writable. The worker uses private writable locations for bounded
startup and records its execution settings. Preflight cannot stage missing files by guessing
another location or downloading them.

Callables use `module:qualname`. Every referenced module must resolve to exactly one declared
Python file under `candidate.root`. Include imported local helpers in `code_files`, with the
SHA256 of each file's bytes. The resolver never imports candidate code. Runtime verifies the
loaded callable source paths and hashes before exercising them. `code_root` and
`callable_files` are resolver-owned fields, reproduced when the saved contract is validated.

`current_worker_identity()` in `model_preflight.manifest.submission` supplies the worker
fields. Its environment fingerprint binds the real interpreter binary path, Python version,
environment prefix and platform. `python_executable` preserves the invocation path so a
virtual environment's interpreter is launched correctly. The checker compares these fields
before checking dependencies or resources. A mismatch is `INFRA_ERROR` (`INF001`); absent or
incorrect declared dependencies/resources on the matching worker are setup `FAIL` (`SET001`).
Dependencies use exact installed distribution versions, with optional `import_name` for a
top-level module availability check. Dependencies and resources default to `required: true`;
an explicitly optional missing dependency or resource does not fail setup validation.

Resource kinds are `dataset`, `metadata`, `checkpoint`, `tokenizer` and `cache`. Required
checkpoints, tokenizers and caches need `sha256` or both `version` and `version_file`. A version
file must contain the declared version after whitespace is stripped. A required regular file
without a declared hash receives its observed SHA256 in the resolved contract; subsequent
validation rejects changed contents. Directory hashes, when declared, hash the canonical
sorted mapping of relative file names to file SHA256 values. Unpinned dataset directories
retain their declared paths; startup separately records the dataset files actually read.

`inputs.source: files` requires at least one required dataset with `startup_read: true`.
Startup verifies that those datasets were actually opened. `startup_read` defaults to true
for datasets and false for other resource kinds. Use false for required held-out/test inputs
that must exist but must not be read during training startup. `source: procedural` explicitly
declares an inherently generated input pipeline; training and preflight still use the same
pinned dataset callable. It does not permit replacement of a file dataset with random data.

Feature names map to required `shape` and `dtype` declarations. Dimensions are positive
integers or `batch`; an empty shape denotes a scalar. Pipelines may also declare
data-dependent feature dimensions as `null`, for example `[batch, null]`, with `batch`
required as the leading dimension. Startup records the positive feature dimensions
produced by real preparation and requires the same dimensions during held-out validation.
Rank, dtype and target dimensions remain checked. The actual model must accept the observed
feature dimensions; this declaration does not change hard-coded model dimensions.
The collated batch is
`{"features": {name: tensor_or_array}, "target": tensor_or_array_or_none}`. Supported dtypes
are bool, uint8, int8, int16, int32, int64, float16, float32, float64, bfloat16 and string.
CPU feature inputs may also declare `dtype: dataframe` to preserve a native pandas
DataFrame with mixed column types. The checker binds its column/index metadata and values
without converting the candidate's input to a numeric matrix. This declaration requires
an actual DataFrame and does not relax target dtype or label checks.
The `target` key is required but may be null for targetless algorithms; then the batch target
must be `None`. Otherwise declare shape, dtype and a label convention: regression, class_index,
binary, multilabel or one_hot. Class-index and one-hot targets also require `num_classes`.
Optional `minimum`, `maximum` and `ignore_index` describe relevant target constraints.

The shared callable signatures are `dataset(context)`, `transform(sample, context)`,
`collate(samples, context)` and `model(context)`. PyTorch also requires
`optimizer(model, context)`, `forward(model, batch, context)` and
`loss(prediction, batch, context)`. CPU algorithms instead require
`fit(model, batch, context)` and `predict(model, batch, context)`. Both use the same declared
`entrypoint(state, context)` for actual training, after shared pipeline preparation. The
prepared state contains the dataset, transformed samples, batch, model, optimizer and
callables. There is no preflight-only flag for selecting a replacement implementation.
The dataset must support `len(dataset)` and integer indexing for the first bounded batch.
Iterable-only datasets, including generators, remain `INCONCLUSIVE` as an unsupported required
path; they are not reported as software failures solely for lacking this protocol.

Declaring any validation hook requires the complete `validation_dataset(context)`,
`validation_predict(model, batch, context)`, `validation_metric(prediction, batch, context)`
triplet. Optional `validation_transform` and `validation_collate` reuse the training
implementations by default. `settings.cpu_validation_batch_size` defaults to `cpu_batch_size`.
After the real training step, the checker prepares the declared held-out data, predicts under
eval/no_grad and checks prediction shapes, dtypes and metric interfaces. Numerical quality,
reference values and convergence do not determine bounded startup admission. It restores the
model modes afterwards. Required checks and observed data reads appear in the receipt.
Reading a dataset file does not establish row-disjointness: preserve the real split in the
shared functions. Without separate validation hooks, tiny validation reuses the declared
dataset, transform, collate and prediction functions; the report identifies this fallback.

All settings shown above are required. Batch sizes must be positive, seed must be in
`[0, 2**32 - 1]`, precision is fp32/fp16/bf16/tf32/fp8/nvfp4 and device is cpu/cuda/cuda:N.
CPU algorithms must declare cpu. Parameters must be finite JSON. Bounded startup records its CPU device,
batch and precision overrides without changing the declared training settings. Existing
`execution` memory limits still bound the check. `execution.total_timeout_seconds` defaults
to 300 and cannot exceed 300; one absolute deadline covers setup, imports, CPU resource waiting, preparation,
analysis, execution and reporting. CPU admission/worker-slot waiting consumes that budget;
the eventual GPU job's queue time does not extend it.
Timeouts retain completed checks and the stage that exhausted the budget.

`execution.reduced_workload` defaults to `true`. Active startup reduces data, supported model
settings and steps before expensive work where
available, while retaining the candidate's actual pipeline and constructors. Reports record
the original and tested configuration, sample selection and reasons for increasing a sample
above one real record. Reduced execution covers that configuration without a full-size or
numerical-equivalence rerun. Full training and final output export are outside this scope.
Disabling optional reductions retains bounded startup and the same total deadline.
Dataset hooks must honor the bounded context before loading or transforming a full dataset.
The CSV reader sampler uses `settings.parameters.bounded_startup` to declare training and
validation record counts, input filenames and any required class balance. Without that
declaration, a dataset hook must provide lazy reads itself; a small returned batch alone
does not establish bounded preparation.

The following native-workflow declarations describe legacy deep audits. Default admission
does not launch these phases, including when `settings.cpu_execute_full_workflow` is true.
Supported pinned CPU programs can additionally
declare `workflow.native_program.kind: cpu_refit` to bind the original train/held-out split,
full-data refit, test prediction and CSV output. Its code, call sites, variables and resource
paths must match the formal schema and observed execution. By default, refit uses the same
estimator and explicit train/validation indices.

For an installed `train_test_split` call returning four named array aliases, declare
`native_program.split` with `kind: sklearn_train_test_split`, `symbol` and `call_site`,
and omit the index variables. The checker binds the actual selected indices and returned
arrays; it does not infer indices from values or rerun the split. For a fresh estimator
before refit, declare `native_program.replacement_estimator` with `factory` and `call_site`.
The factory must be a pinned top-level zero-argument function returning the declared installed
estimator with literal parameters or immutable literal globals. The checker authenticates
its constructor and fresh instance while retaining the original full-data binding.
Unsupported splits or replacements remain unresolved.

For a native stratified index cap before feature preparation, the optional
`native_program.population_selection` names `kind: sklearn_stratified_index_cap`,
`symbol`, `call_site`, the source DataFrame `frame` and `selected_indices`. This narrow
profile requires the full CSV population to exceed the pinned integer cap and the actual
installed split to run in both preparation and entrypoint. It binds the returned indices,
sorted row IDs, targets and RNG boundaries; it never filters the candidate's CSV input.
An unused cap branch stays unresolved. Full-refit buffers are checked at the fit call,
so a subsequent native `del X` does not remove the already captured evidence.

PyTorch contracts can declare `settings.train_accumulation_steps` and
`settings.cpu_accumulation_steps` (both default to 1). CPU startup checks one
optimizer update using the declared number of microbatches, up to 64. It divides
each microbatch loss by that count, retains gradients between microbatches and
steps the optimizer once. The loss callback must return the unscaled loss.
Preparation, model execution, loss and gradients are checked for every microbatch;
validation runs after the update. The report records the selected rows, losses
and completed microbatches. A difference from the training accumulation count is
recorded alongside the other bounded CPU settings. CPU estimator contracts accept
only an accumulation count of 1.

`validate_submission()` returns typed contract/setup/infrastructure outcomes and, on success,
the resolved dictionary plus `contract_sha256`. `submission_hash()` computes the prefixed
SHA256 of canonical sorted compact ASCII JSON. The integration persists that exact dictionary
as `resolved_submission.json`, verifies the hash before launch and supplies it to actual
training. Training revalidates the pinned code/resources and calls the same pipeline
preparation function. A successful startup covers that bounded CPU execution; CUDA numerical
behavior remains unexecuted.

### Declared opaque operators

PyTorch submissions may declare an optional `operators` mapping. Use this only for an
identified opaque operation in the actual pipeline, not to replace the model or data path:

```yaml
operators:
  activation:
    implementation: opaque_cuda:activation
    cpu_reference: cpu_reference:activation
    inputs:
      - {shape: [null, 64], dtype: float32}
    gradient_inputs: [0]
    metadata: {output_like: 0}
```

Both references must belong to hash-pinned `code_files`. The CPU reference must implement
the declared operation and import without loading CUDA. The shared pipeline calls
`context['operators']['activation'](tensor)`. Startup imports and selects only the CPU
reference; actual training selects the declared implementation. Other pipeline callables
remain unchanged. Direct calls bypassing this explicit boundary are not substituted.

The initial contract supports positional ordinary strided tensor inputs and one tensor
output, without input mutation. Each input declares rank, dtype and dimensions; null permits
any size in that dimension. `gradient_inputs` lists the input indices whose gradients must
be observed through this reference during the actual surrounding backward pass. Those
inputs must require gradients. An uncalled operator or unexercised required backward path
leaves startup inconclusive. An empty list explicitly declares no required input gradients.

Optional `metadata.output_like` declares that output shape, dtype and device match the named
input index. The numerical reference result is checked against that rule. The separate
`operator_metadata()` helper accepts only abstract tensors and derives its output from the
input; it cannot satisfy numerical startup or backward checks. General metadata programs
and fixed expected output tensors are not supported by this initial contract.

Each exercised CPU reference records the selected references, output metadata and observed
input gradients. The original implementation and CUDA remain `NOT_RUN`; agreement between
the CPU reference and CUDA implementation is `NOT_ESTABLISHED`. A passing CPU startup does
not establish CUDA numerical equivalence or correctness.

## Component diagnostic fields

`candidate.root` and `task.fixture_root` resolve against the manifest's directory. `adapter` is a
`module:attribute` entry point, required for legacy manifests without `submission`; the shared
startup pipeline does not require it. `task.input_rank`, when set, excludes the batch
dimension. `task.target_dtype` enables an explicit target check rather than relying on loss
heuristics. Set `task.output_class_dimension` (often `-1` for classification/transformers or
`1` for segmentation) to enforce `num_classes` on the captured model output.

Each worker binds `MLEVOLVE_INPUT_DIR` to the declared `task.fixture_root`, overriding
the inherited value without changing the controller environment. MLEvolve declares its
existing workspace input directory automatically. Source analysis may read bounded CSV
header metadata and inspect paths only within that root; row values and undeclared host
paths remain unknown. Keep task-specific values in `scenarios.parameters` when they
cannot be derived from supported metadata. Fixture contents are hashed only when report
caching is enabled; fixtures containing symlinks disable caching because linked inputs
are excluded from the tree hash. CUDA remains hidden in every worker.

Source analysis preserves the declared input root across valid changes to unrelated
environment keys. Changing or removing `MLEVOLVE_INPUT_DIR` makes subsequent path
reads unknown; `setdefault` preserves the worker's already declared value.

`train_batch_sizes` should contain every scheduler proposal. Abstract execution forms the cross
product of batch sizes, normal and boundary input shapes, and requested precisions. Real CPU
training uses the first normal proposal plus `last_batch_size` when `test_last_batch` is true.
The last-batch scenario is omitted when `task.drop_last` is true.

Abstract execution remains meta-only by default. `allow_real_cpu_abstract_fallback` permits a
resource-bounded real CPU forward when an operation has no meta implementation.
Each fallback backend runs in a fresh worker within the original stage timeout, so failed
imports or native registrations cannot contaminate the next attempt. Reports retain the
earlier diagnostics in `abstract_fallback_attempts`; a successful CPU fallback does not
establish CUDA metadata or numerical correctness.

`execution.cpu_model_initialization: true` declares that the job constructs and initializes
its model on CPU before transferring it to the target device. This supports lazy modules
whose uninitialized parameters cannot be created inside FakeTensorMode. The worker runs
the actual factory on CPU, initializes any remaining lazy parameters with the declared
CPU fixture at the first configured training batch size, then converts registered
parameters and buffers to logical CUDA tensors. Partial-batch checks keep that initial
feature width rather than constructing a differently sized lazy layer for each batch.
Construction evidence also records the materialized parameter count for memory estimates.
The target forward still executes under FakeTensorMode, so CUDA-device branches and
downstream shape errors remain checked. This contract must match the actual job; it does
not validate an alternative CUDA-only constructor. Existing worker memory/time limits
apply; the stage uses the larger of the CPU and abstract timeouts. Evidence records
`model_initialization: real_cpu`. CPU loss/backward checks
and GPU numerical validation remain separate.

`execution.cpu_fixture_initialization: true` declares that input preparation runs on CPU
before transfer to CUDA. The abstract worker builds and validates the actual CPU fixture,
then transfers its metadata to logical CUDA. Dense and COO tensors are supported; COO
indices are validated on CPU and the actual number of nonzeros is retained. No tensor
values or sparse sizes are guessed. This declaration must match the job's input pipeline;
a CUDA-specific fixture builder must remain on the normal target path. Evidence records
`fixture_initialization: real_cpu`; the larger CPU/abstract timeout applies. The integration
accepts `CandidateAdapter.preflight_cpu_fixture_initialization = True`.

For PyTorch 2.11.0, validated COO fixtures can use a scoped sparse-times-dense metadata
contract. It checks dimensions, device and effective AMP dtype. Nonempty FP16/BF16 CUDA
COO multiplication is rejected, matching PyTorch's `SparseBlasLegacy.cpp` dispatch and
local Blackwell probes; empty matrices are handled separately. Other sparse layouts,
reductions and framework versions remain unsupported. This validates metadata and known
kernel eligibility, not sparse CUDA numerical results or gradients.

`execution.operator_evidence` optionally names a JSON descriptor for an offline GPU
calibration database. Relative paths resolve against the manifest; paths inside the
descriptor resolve against that descriptor. The format is:

```json
{
  "schema_version": 1,
  "database": "evidence.sqlite",
  "target_environment": {
    "torch": "2.11.0+cu130", "cuda_build": "13.0",
    "compute_capability": "12.0", "driver": "621.01"
  },
  "operators": [{
    "operation": "my_extension::operation",
    "implementation_paths": ["candidate/kernel.py"]
  }]
}
```

The calibration helpers `profile_key`, `tensor_metadata` and `record_profile` in
`model_preflight.execution.operator_evidence` store append-only observations. A reusable
observation must record `status: PASS`, `scope: metadata`, `value_independent: true`,
`schema_checked: true`, `fake_checked: true`, at least one `negative_controls` case,
and the output tensor metadata. Validate the real CUDA operation with a numerical
reference and PyTorch `opcheck` schema/FakeTensor checks before recording it. Establish
value independence from the implementation; a few successful samples alone cannot
establish it. Include every implementation dependency in `implementation_paths`.

CPU reuse requires an exact operator schema, implementation hashes, declared environment,
and input metadata/scalars, including shape, stride, dtype and gradient requirement.
Keys also bind the Python version, referenced scalar/container configuration and
PyTorch/Triton module versions. Opaque state such as captured tensors is unsupported.
The loaded CUDA implementation must belong to the declared files. Negative observations
or conflicting output metadata prevent reuse. The worker supplies a scoped fake kernel
only for a Python custom CUDA operator with one non-aliasing output, no input mutation
and no existing fake implementation. Unseen inputs remain inconclusive. Built-in PyTorch
operators and value-dependent outputs are not replaced.
Entries for operators not loaded by this candidate are skipped, so one descriptor can
hold calibration examples for multiple candidates.

This validates downstream metadata under a declared target environment. The CPU host
cannot verify the target driver's current version; keep that declaration synchronized
with the GPU runtime. Reuse does not execute CUDA, validate gradients or certify a job's
numerical behavior. Reports retain `cuda_execution: NOT_RUN`. Whole-report caching is
disabled when this feature is enabled so each worker rechecks the live kernel bindings;
the operator database still supplies exact metadata matches without GPU execution.

Required scalar metadata can be declared as `scenarios.parameters`, for example
`{n_targets: 30, metadata_file: labels.json}`. These values reach both the model context
and every batch scenario, including partial batches. They must match the actual task;
the checker never guesses them from a missing key. Resolve file names against
`context["fixture_root"]` so their contents participate in fixture hashing. Values are
finite JSON scalars, with at most 32 entries. Reserved checker fields such as `device`,
`batch_size`, `fixture`, `manifest` and `precision` cannot be overridden. The integration
accepts a literal `CandidateAdapter.preflight_scenario_parameters` mapping.

CPU validation checks the first and largest configured batch sizes, plus the partial
batch when `test_last_batch` is enabled. This can expose fixture value errors, such as
an out-of-range embedding index, that metadata checks cannot detect.

Dense GRU metadata uses PyTorch's decomposition. For CUDA autocast on PyTorch 2.11.0,
it follows the selected backend: cuDNN returns fp16 even when bf16 was requested;
the native backend follows the requested autocast dtype. Float64 remains float64.
Incompatible input, hidden-state and parameter dtypes are rejected. Packed sequences
remain unsupported. These checks validate metadata, not numerical equivalence.

During FakeTensor execution on PyTorch 2.11.0, a CUDA generator with an explicit seed can supply
`torch.randperm` metadata without initializing CUDA. Its logical device is retained
and output-device mismatches are rejected. Generator state, offsets, random seed
queries and other generator consumers remain unsupported. Random permutation values
are not simulated; value-dependent loss decisions still require the declared CPU
loss-validation contract below.
The supported output dtypes are int64, fp32, fp64 and fp16 within their exact integer
ranges. Nonempty bf16 permutations are rejected, matching this CUDA implementation;
empty bf16 permutations are supported.

Prefer an explicit contract for value-dependent shapes or scalar extraction:

```yaml
execution:
  data_dependent_shapes:
    - operation: aten.nonzero.default
      metadata_path: model.forward
      depends_on:
        - path: [target]
          dtype: float32
          shape: [batch]
      fallback: real_cpu
```

`operation` also accepts `aten._local_scalar_dense.default`, used by tensor `.item()`
and tensor-valued conditions such as `if mask.any()`. Use the same `model.forward`
boundary when those operations occur in the loss. Scalar extraction inside the model
does not satisfy that boundary. The actual CPU loss must still pass; the checker does
not guess a tensor value to select a branch.

`torch.Tensor.numpy` covers a loss that converts target values to NumPy after the
model has completed, for example CPU rank computation. It has the same declared
dependency and CPU loss-validation requirements. NumPy conversion inside the model
remains inconclusive under the `model.forward` boundary.

`path` traverses the actual batch using dictionary keys or integer tuple/list indices;
`[1]` identifies the target in an `(inputs, target)` tuple. `batch` in a shape means the
requested scenario batch size. Missing paths, wrong shapes and wrong dtypes fail with
`DAT003`. These are declared dependencies, not a proof of arbitrary Python data flow.
The worker records their observed metadata and the operation that actually blocked tracing.
With `metadata_path: model.forward`, the worker must complete the model call before the
declared operation blocks the training-step tail. It retains that actual abstract trace for
every requested batch size and requires the CPU training stage to pass on the normal and
configured partial fixtures, including the real loss, backward and optimizer step. A failure
inside the model cannot satisfy this contract, and `--only abstract_forward` remains
inconclusive when CPU loss validation is missing. This checks model metadata at GPU batch
sizes and the training-step tail on CPU fixture sizes; it does not validate that tail for
every GPU batch size.

Without `metadata_path`, the declared operation instead authorizes a real CPU execution of
each entire abstract scenario; use this only for small scenarios. Existing worker time and
memory limits still apply. No output values or shapes are fabricated, and target CUDA
metadata remains `UNKNOWN` when the entire scenario falls back to CPU.

Precision evidence records the requested abstract scenario, observed parameter/output
dtypes and actual CPU training dtypes separately. For requested FP16/BF16, the CPU
training stage probes casts of observed outputs, loss and gradients for overflow and
underflow to zero (`NUM004`, a risk warning). This is a representability check of those
fixture values, not reduced-precision execution or a comparison of GPU kernels.
`coverage.precision.target_numerics` remains `NOT_RUN` for PyTorch candidates.

`execution.target_autocast: true` declares CUDA AMP around the job's forward/loss.
For FP16/BF16 scenarios, the checker runs that portion of target metadata tracing
under CUDA autocast and records `autocast_enabled` plus observed parameter/output
dtypes. FP32 scenarios remain outside autocast. CPU loss/backward checks keep their
actual CPU behavior. Leave this false for jobs that do not use AMP; whole-model
casts must remain in the actual adapter. In MLEvolve, declare the literal class
attribute `CandidateAdapter.preflight_target_autocast = True` to populate the field.

A `GPU003` warning for a recognized, side-effect-free scalar precision selector can
become informational after target metadata passes for every declared precision scenario
with this contract and CPU training also passes. Static-only checks retain the warning.
This covers the selector's choices for this job's declared precisions and adapter paths;
unrequested precision modes are not certified. A changed precision requires a new check.
it does not resolve CUDA-dependent model computation, GPU-only imports, numerical
accuracy or kernel execution. Reports retain the original location and record
`resolution: target_autocast_metadata`; a GPU canary is still required.

Data-contract checks cover the normal and largest requested batch before training. An
adapter that silently shrinks either batch fails with `DAT001`; a confirmed data-contract
failure skips dependent execution. CPU estimators must fit only the supplied training
fixture and predict on separate validation fixtures.

Built-in profile names omit `.yaml`, for example `nvidia/v100_32gb`. A relative `.yaml` path
selects a custom profile relative to the manifest.

`memory_failure_fraction` is optional. Crossing it remains an inconclusive estimate—not a
confirmed defect—but recommends blocking in balanced/strict modes.
