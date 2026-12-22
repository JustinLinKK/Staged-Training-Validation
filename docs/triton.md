# Explicit Triton kernels and mixed PyTorch pipelines

The checker supports explicit `triton.jit` kernels in two paths: operators called by the
existing PyTorch training pipeline, and standalone kernel submissions. Both use the same
hash-pinned source contract, dependency validation, target checks, admission states and
300-second total deadline. No CUDA execution occurs inside the production checker.

Install `python -m pip install -e '.[triton]'` in the CPU checking environment. The guarded
interpreter adapter currently supports **Triton 3.6.0**. Pin `torch`, `triton` and `numpy` in
`submission.dependencies`, including when `submission.kind` is `pytorch`. Other dependencies
used by preparation or training still need their usual declarations. Unsupported interpreter
versions produce incomplete coverage; they are not silently treated as successful checks.
Both standalone and mixed Triton contracts must declare the intended CUDA target; CPU
interpretation is a checking mode and does not make native Triton a CPU backend.

MLE Agent can collect the required pins with
`model_preflight.manifest.preparation.triton_dependency_pins()`. This reads installed package
metadata without importing Torch or Triton. Run it in the actual checking environment, and
retain separate target-environment evidence from the intended GPU worker. Merge these pins
with the candidate's other dependencies; the checker still blocks missing or incompatible pins.

## Contract

Add each explicit kernel-backed operation to `submission.operators`:

```yaml
scale:
  backend: triton
  implementation: candidate:implementation
  cpu_reference: candidate:reference
  inputs:
    - {shape: [null], dtype: float32}
  gradient_inputs: [0]
  metadata: {output_like: 0}
  triton:
    kernels: [candidate:scale_kernel]
    rtol: 0.0001
    atol: 0.00001
```

The implementation and reference are ordinary Python wrappers taking positional tensor
arguments and returning one tensor. Include their modules and every declared kernel module
in `code_files` with SHA256 hashes. Inputs must be ordinary strided tensors; no input mutation
is allowed. Shape, dtype, strides, storage offsets and aliasing are retained during interpreter
comparison. The reference defines expected behavior and must be reviewed with the candidate.
A matching reference does not independently prove that the algorithm is correct.
For fixtures with a fixed layout, collect operator inputs in the isolated CPU fixture worker:

```python
from model_preflight.manifest.preparation import describe_operator_inputs

operator["inputs"] = describe_operator_inputs(x, y)
```

Each input receives exact `shape`, `dtype` and a `layout` containing `stride`, `storage_offset`
and `storage_size` (both storage quantities are in elements). `alias_of` names the earlier
input sharing its storage, when present. For example, a view into a 40-element allocation can
declare `{shape: [8], dtype: float32, layout: {stride: [2], storage_offset: 3, storage_size: 40}}`.
Exact layouts require fixed dimensions. Omit layout metadata for genuinely dynamic layouts;
do not describe a noncontiguous tensor as contiguous to satisfy analysis. The checker verifies
each declaration against real inputs before executing the operator. Different fixtures or
layouts require matching contracts and invalidate previously cached evidence.

For mixed pipelines, feature declarations can additionally specify `tensor_layout: strided`.
This promises ordinary, non-nested Torch tensors or parameters, outside inference mode;
it does not promise contiguity or a particular storage size. The active check verifies this
promise before model execution. Static analysis can then prove supported fresh allocations
derived from these features. Sparse tensors, custom tensor subclasses and unknown layouts
must not use this declaration. Batch and feature mappings must be exact `dict` instances or
exact `collections.OrderedDict` instances without instance attributes; custom mapping dispatch
cannot establish this guarantee.

Prepare these facts once per candidate revision in the isolated CPU fixture worker. MLE Agent
should supply actual resource paths, pinned dependencies, representative operator inputs,
called kernel/helper references and one declared autotune configuration. Include an executable
fixture for each declared operator; a reference function alone does not exercise its kernel.
Keep the total 300-second request deadline, including preparation performed inside the check.
Avoid full-dataset scans and autotuning during preparation. A timeout remains incomplete
coverage; missing prerequisites remain blocked rather than being guessed.

MLE Agent should resolve missing evidence before submitting the bounded check:

| Required evidence | What it resolves | Bounded collection |
| --- | --- | --- |
| Installed dependency pins and intended GPU toolchain metadata | Missing prerequisites and incompatible targets | Read package metadata; reuse target metadata only for the same environment |
| Measured operator shapes, dtypes, strides, storage sizes and aliases | Layout-dependent static UNKNOWNs | Inspect the representative CPU inputs once; verify them again at execution |
| Ordinary strided feature declarations for mixed pipelines | Unsupported assumptions about feature storage | Observe the bounded collated batch; do not scan the dataset |
| One actual declared autotune configuration | Autotuning that requires a GPU benchmark | Select a configuration; do not run autotuning in preflight |
| An executable fixture reaching every required kernel and backward path | Declared code with no execution evidence | Use small representative inputs within the shared deadline |

An unused helper should not be removed from the contract solely to improve the result count.
Establish whether it is required by the submitted execution path; required paths need a fixture.
If bounded fixtures cannot cover a required path, retain the coverage gap. Source, dependency,
configuration or fixture changes require new hash-bound evidence. A cached result from a
similar kernel is not sufficient.

Include called `@triton.jit` device helpers in `triton.kernels` too. Completed helper calls
count toward declared coverage and are recorded separately from grid launches.
Triton's own standard-library helpers, such as `tl.sum` and `tl.max`, do not need candidate
declarations. The worker captures their installed identities before importing candidate code
and records observed builtin calls separately. Renamed or modified candidate helpers do not
gain builtin status.

`gradient_inputs` declares which input edges must be differentiated. The checker compares
the actual wrapper's gradients with the reference under the output gradient generated by the
surrounding loss. A detached forward or an unexercised backward cannot establish gradient
coverage. Empty `gradient_inputs` explicitly declares a forward-only operation.

For mixed code, keep `submission.kind: pytorch` and the existing dataset, transform, collate,
model, optimizer, forward and loss hooks. Invoke `context['operators']['scale']` from the
pipeline or pass that callable into the model. The checker runs the actual PyTorch layers,
the actual Triton wrapper and interpreter, loss, backward, optimizer step and bounded
validation. Ordinary opaque CUDA operators may coexist with Triton operators; their CPU
reference receipts retain their narrower scope. Merely importing Triton or running only the
reference cannot fulfill a declared Triton operation.

For standalone kernels, set both `candidate.kind` and `submission.kind` to `triton`, use
`pipeline: {inputs: candidate:inputs}`, and set `inputs.target: null`. The inputs hook receives
the context and returns `{operator_name: (tensor, ...)}`. The entrypoint receives `(state,
context)`, calls each declared bound operator using `state.batch[operator_name]`, and returns
`{operator_name: output_tensor}`. The returned tensors must be the checked operator outputs.
The checker executes backward for the declared differentiable outputs. No dummy neural
model, optimizer or training dataset is needed. Existing settings and scenario envelope fields
remain required. Use `inputs.source: procedural` for deliberate generated fixtures, or declare
the actual file resources with `inputs.source: files`; required reads must be observed.

## Static checks and target compatibility

Static checking analyzes declared kernel source without importing the candidate or initializing
CUDA. It records kernel declarations, launch information, diagnostics and inferred target
requirements. A proven invalid supported expression can reject the candidate; dynamic or
unsupported expressions remain explicit coverage gaps. Imports bound to declared Triton
operations no longer receive the generic opaque GPU-only import warning.
Resolved local wrappers, declared JIT device helpers and an unmodified
`torch.autograd.Function.apply` can be followed within shared expression and call-depth
limits. Overridden dispatch, opaque side effects and unresolved strides remain unknown.
Logical tensor shapes do not establish storage layout, backward correctness or CUDA safety.
Constant builtin `range` loops, kernel `tl.range` and `tl.static_range` loops with resolved
integer bounds and compile-time `tl.cdiv` with a positive divisor share one expression budget.
The analyzer unrolls `tl.static_range` with constexpr indices. Ordinary kernel loop
indices retain runtime integer semantics. For `tl.range`, resolved `num_stages`,
`loop_unroll_factor`, `flatten`, `disallow_acc_multi_buffer` and `disable_licm` hints
do not change the iteration sequence. The checker does not simulate compiler scheduling.
For `tl.range`, direct `tl.program_id` and `tl.num_programs` expressions can supply
resolved scalar bounds and positive runtime steps. Unresolved bounds and effects
remain unknown. For direct atomic adds the
analyzer can enumerate grids of up to 64 programs. A resolved `tl.num_programs(axis)`
provides the actual launch extent for that axis, including implicit dimensions of size one.
The result remains a runtime integer, even when the grid is known statically.
Atomic address checks require exhaustive coverage before claiming disjointness.

The target metadata must describe the intended GPU environment, including Triton, PyTorch,
CUDA runtime, driver and selected PTX assembler versions. Triton JIT requires a supported
GPU architecture; additional operations can impose higher floors. For example, Orin's SM 8.7
does not satisfy an operation requiring Ada's SM 8.9. The collector recognizes Orin and can
read installed Jetson runtime packages without treating an `nvcc` version or CUDA wheel build
tag as an observed runtime. Metadata compatibility is not proof that compilation will succeed.

## Active checks and limitations

The worker enables `TRITON_INTERPRET=1` before candidate imports. It executes the declared
kernel with CPU tensors, checks enabled load/store addresses before interpreter memory
access, and compares outputs and observed gradients with the reference. Evidence includes
each launched kernel, grid, input layout, comparison result and checker scope. Interpreter
guards are scoped to the isolated worker and restored after execution.

Autotuning cannot run a GPU benchmark in this worker. An autotuned kernel needs an explicit
entry in `triton.configurations`, keyed by its kernel reference. The selected values must match
one real declared configuration, for example:

```yaml
configurations:
  candidate:scale_kernel: {BLOCK: 128, num_warps: 4}
```

The checker adds bounded BF16 interpretation over Triton 3.6.0: storage stays BF16, explicit
BF16/FP32 conversions preserve rounding, and supported BF16 addition, subtraction and
multiplication round each result. Wider algorithms can use their existing explicit FP32
accumulation. BF16 dot supports FP32 accumulation and at most 1,048,576 multiply-add terms
per invocation. Triton 3.6.0 ignores `input_precision` for BF16 operands, so its default
setting and the explicit `ieee`, `tf32` and `tf32x3` settings use the same BF16 path here.
This does not establish TF32 emulation for FP32 operands. The adapter decodes BF16 inputs exactly without
rounding the FP32 accumulator back to BF16. Direct BF16 reductions, unsupported conversions
and other uncovered BF16 operations remain inconclusive. This does not certify device rounding, subnormal handling
or compiler fusion, and it does not silently replace the candidate with an FP32 algorithm.

The CPU worker reads scalar int32 tensor bounds for `tl.range` from the interpreter's
single-element storage. Vector bounds, including one-element vectors, remain unsupported.

Guarded `tl.atomic_add` supports int32 and float32 output addresses that do not repeat within
a launch, up to 65,536 observed addresses. Bounds and input-mutation guards precede the native
CPU interpreter operation. Outputs and required gradients still need to match the reference.

One shared-write case is supported. A straight-line kernel ends in a single GPU-scope
scalar FP32 add per program and discards its return value. The worker requires a fresh
`torch.zeros` or `torch.zeros_like` output, reads confined to input storage and exactly
two or three contributions per output element from at most 64 programs. A scalar
boolean mask must enable every contribution for shared writes. The worker checks
every addition order against the observed result, bit for bit. The launch
records `paired_atomic_add` or `bounded_atomic_add` evidence respectively. Order-sensitive
sums, other repeated targets, unsupported atomics, indirect pointer chasing, descriptors
and inline assembly remain inconclusive. GPU concurrency, native lowering and performance
remain unverified. Compiler-generated Inductor kernels and Gluon are outside this contract.

Valid complete CPU checks return `PASS_WITH_RISK` for a CUDA target. A demonstrated output,
gradient or bounds defect returns `FAIL`. Incomplete active coverage with valid prerequisites
can return `PASS_INCONCLUSIVE`; missing contracts, dependencies or target evidence return
`BLOCK_INCONCLUSIVE`. Correct hardware incompatibility rejection remains `FAIL`.

## Agent integration and examples

Use the same `submit()`/`PreflightService` workflow documented in
[agent integration](agent-integration.md). Speculative admission and reduced workloads remain
enabled by default, with four service workers and a 300-second total request budget. The
initial event is provisional, not proof of a successful Triton launch. When the associated GPU
job finishes, fails or is discarded, call `handle.cancel(...)` to terminate remaining CPU work.
Cancellation and deadline expiry stop owned descendants even when the isolated worker starts
a separate process session; slots and memory reservations are then released.
On small shared-memory systems, explicitly reduce worker count and per-request memory.

Collect target metadata on the GPU worker in its actual environment:

```bash
python -c 'import json; from model_preflight.execution.target_environment import collect_target_environment; print(json.dumps(collect_target_environment()))' > target.json
```

Generate each contract on its checking worker, using the supplied target metadata:

```bash
python examples/shared_triton/prepare.py --kind triton --target-environment target.json --output /tmp/kernel-check/manifest.json
python examples/shared_triton/prepare.py --kind pytorch --target-environment target.json --output /tmp/mixed-check/manifest.json
model-preflight check /tmp/kernel-check/manifest.json --report /tmp/kernel-check/report.json
model-preflight check /tmp/mixed-check/manifest.json --report /tmp/mixed-check/report.json
```

The example uses the same masked, differentiable kernel in both modes. Native validation must
run separately on the intended GPU with `TRITON_INTERPRET` unset. A GPU result is bound to
that source, configuration and device; it does not certify arbitrary future candidates.
