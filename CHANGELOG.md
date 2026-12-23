# Changelog

## Unreleased

- Collect observed dependency pins and exact operator layouts for Triton contracts; verify
  optional ordinary-strided feature declarations in mixed PyTorch pipelines.
- Extend bounded static inference for layouts, supported PyTorch metadata, constant loops and
  exhaustive disjoint atomic addresses while retaining unknown integer and mutation effects.
- Interpret bounded BF16 storage, rounded arithmetic and FP32-accumulating dot products, plus
  disjoint int32/float32 atomic addition. Native GPU numerics and concurrency remain unverified.
- Document the preparation evidence MLE Agent must supply without extending the request deadline.
- Resolve more floating PyTorch activations, loop bounds and launch-grid expressions.
- Check independent scalar FP32 atomic sums with two or three writers per output in
  every addition order on CPU. Order-sensitive sums remain inconclusive.

## 0.4.0 - 2026-12-19

- Add explicit Triton kernels to mixed PyTorch pipelines and standalone submissions.
- Analyze declared launches and target requirements without candidate imports; recognize Orin
  metadata and record the selected Triton/PTXAS toolchain.
- Run Triton 3.6.0 in the bounded CPU interpreter with guarded memory access, reference output
  and gradient comparisons, pinned autotune configurations and per-kernel receipts.
- Preserve incomplete coverage for unsupported operations and native CUDA obligations.
  Existing speculative admission, cancellation and total request budgets remain in effect.
- Add worker-bound standalone and mixed examples and the Triton integration guide.
- Preserve scientific-notation numbers in JSON manifests and distinguish verified native
  process-creation resource failures from candidate execution errors.

## 0.3.0 - 2026-12-11

Contract-based bounded startup and explicit speculative admission.

- Replace adapter-only whole-job admission with a hash-bound shared execution contract for neural,
  CPU and non-ML pipelines; retain component diagnostics and the independent Lightning interface.
- Add PASS_INCONCLUSIVE for validated prerequisites with unresolved CPU evidence, and
  BLOCK_INCONCLUSIVE for missing prerequisites or untrusted evidence. Neither is a certificate.
- Enable supported bounded-workload reductions and speculative static admission by default,
  with four shared concurrent checks, aggregate memory admission and a 300-second total deadline.
- Preserve background failures, validate immutable inputs, cancel owned checks on execution
  termination and expose event schema 2 through submit()/CLI events.
- Check explicit hardware/software/precision requirements and declared CUDA CPU references;
  CPU success does not certify target kernels or precision numerics.
- Replace agent integration, installation and architecture guidance; add a worker-bound synthetic
  CPU demonstration. Historical corpus reports and v0.2 reduction evidence remain version-scoped.

Migration: use the shared submission contract and new admission states. Component-only checks no
longer authorize whole-job execution. The old hidden-width `shape_reduction` option belongs to the
v0.2 pipeline; `execution.reduced_workload` controls current bounded-startup reductions.

## 0.2.1 - 2026-10-17

Paper software release, superseding v0.2.0.

- Fix strict type checking across PyTorch versions with different `ShapeProp` annotations.
  Shape propagation and reduction behavior are unchanged.
- Declare the existing compatibility tests' Torchvision dependency in the development extra
  and select its CPU build in CI. Runtime dependencies remain unchanged.
- Update repository installation and citation pins to the verified patch release.

## 0.2.0 - 2026-10-17

Research software release for the paper, installed from this repository or its wheel.
No public PyPI publication is part of this release.

- Add opt-in hidden-width reduction after original-shape checks, conservative full-width
  fallback, and original-width confirmation of failed reduced workflows.
- Support eligible PyTorch Transformer feed-forward widths and Hugging Face Mamba-1 CPU
  expansions; preserve unsupported architectures at original width.
- Check nested validation results and post-update parameters/optimizer state; guard against
  the width-dependent defects reproduced by the adversarial audit.
- Add bounded scenario concurrency and configurable CPU threads with isolated workers.
- Add nonblocking `submit()` and JSONL speculative admission events, preserving the blocking
  `check()` API, existing CLI, manifest/report schemas, and Lightning compatibility interface.
- Prepare repository/wheel installation, a versioned documentation wiki, software citation,
  and research evidence/reproduction guidance. Keep the existing Docker images and defaults.

Reduction remains disabled by default. The original reduction comparison failed its quality
and end-to-end performance gates; later audits and concurrency measurements have narrower
claims. See `docs/paper-release.md`.

## 0.1.0 - Development baseline

- Add the standalone PyTorch preflight controller, isolated worker protocol, schemas, CLI,
  static checks, runtime checks, hardware profiles, and transparent memory-risk estimate.
- Require an isolated, CPU-only candidate probe image before speculative scheduler admission;
  use read-only source mounts and writable scratch, remove the exact probe container on timeout,
  and treat read-only fixture failures as inconclusive rather than candidate defects.

