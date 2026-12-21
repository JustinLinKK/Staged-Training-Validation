# Triton and mixed PyTorch validation — 2026-12-19

This evaluates the new **0.4.0** explicit-Triton implementation on Jetson Orin Nano Super
(SM 8.7), using procedural standalone and mixed PyTorch–Triton controls. These are **11 new
controls**, not a rerun of the historical 750 task nodes. Correct rejection of deliberately
buggy or incompatible controls is a successful checker result.

CPU controls used Python 3.10.12, PyTorch 2.11.0+cu126, Triton 3.6.0 and NumPy 2.2.6.
Their target metadata is an explicit test fixture, including the deliberately incompatible
V100 control; it is not GPU discovery by the CPU checker. Native device observations are
reported separately below.

The implementation starts from `77fbe4fce586e2a761e62610ff729a1f75b76e2e`.
The final source-tree digest is
`f576d9e9f0874835be89fe90d1d65b16bfea983792fb517b67f54a1adb4b8d22`.
It hashes canonical compact sorted JSON mapping each file under `src/` (excluding
`__pycache__`) and `pyproject.toml` to its SHA256. The local evidence manifest contains
the individual hashes.

## Evaluation procedure

The first implementation was frozen before one complete selected regression batch. The
batch was allowed to finish; repairs were followed only by affected tests and controls.
The selected batch covered contracts, source and target analysis, operator execution,
startup, subprocess isolation, reporting and speculative service behavior.
The rows below overlap; their test counts must not be added as distinct candidate nodes.

| Evaluation | Result | Pytest duration |
|---|---|---:|
| Frozen v1 selected suite, 14 files | 914 passed, 10 failed; 924 attempted | 853.94 s |
| v2 manifest repair and all original Triton startup controls | 41 passed | 66.36 s |
| v3 static arithmetic regressions and invalid-block control | 46 passed | 0.68 s |
| v4 resource regression subset and two mixed controls | 11 passed, 4 failed; Python 3.10 spawn gap identified | 51.49 s |
| v6 final resource subset on Jetson/Python 3.10 | 13 passed; 2 IPC controls could not complete under host resource limits | 25.45 s |
| v6 resource regressions on local Python 3.11 | 13 passed | 0.06 s |
| Final mixed/standalone CUDA-target contract regressions, local CPU | 2 passed | 0.08 s |
| v7 JIT-helper runtime, policy and mixed public control | 8 passed | 16.65 s |

The listed batches used approximately **16.9 minutes** of pytest time, excluding environment
setup, diagnostic probes and separate native validation. Wheel building and scoped Ruff pass.
Mypy retains one unchanged baseline error in `execution/refit_workflow.py:903`; it reports
no error in the added or changed implementation. All 93 production source/metadata files
on the final remote checking environment match the final source manifest.

The v1 failures were eight public-runner controls blocked by JSON scientific-notation
tolerances being parsed as YAML strings, and two DataLoader worker-creation failures.
The missing-dependency control was also rerun because its original expected status had
masked the manifest parsing problem. Both DataLoader cases remain in the problematic
subset rather than being dropped.

An earlier base-checker test collection attempt failed because the test environment lacked
Pandas. Test dependencies were installed before the frozen v1 batch. This is a harness
setup issue, not a dataset or checker result. The full suite was not repeatedly restarted.

## Latest public-control results

The [CSV](triton-jetson-20261219.csv) records the exact repair snapshot, report SHA256,
speculative result and checker duration for each control. The table contains one latest
recorded result per control, consolidated from the bounded repair subsets.

| Final outcome | Controls | Interpretation |
|---|---:|---|
| PASS_WITH_RISK | 3 | Standalone, mixed and mixed-with-JIT-helper CPU interpretation, output and gradient checks completed; CUDA obligations remain |
| FAIL | 6 | Four output/gradient mismatches, one invalid compile-time block and one incompatible target |
| PASS_INCONCLUSIVE | 1 | BF16 interpreter coverage is unsupported; no FP32 substitution |
| BLOCK_INCONCLUSIVE | 1 | Required pinned Triton dependency missing from the mixed contract |
| Total | 11 | No dataset exclusions |

Mean recorded checker time is **7.12 seconds** per control; the maximum is **12.98 seconds**.
Mean speculative static time is **0.046 seconds**. These averages include three controls
that stop before active execution and are not estimates for arbitrary training candidates.

| Control | Speculative admission | Final result | Checker seconds |
|---|---|---|---:|
| Mixed, valid | PASS_INCONCLUSIVE | PASS_WITH_RISK | 12.930 |
| Mixed, valid JIT helper | PASS_INCONCLUSIVE | PASS_WITH_RISK | 12.980 |
| Standalone, valid | PASS_INCONCLUSIVE | PASS_WITH_RISK | 8.868 |
| Mixed, wrong output | PASS_INCONCLUSIVE | FAIL | 12.608 |
| Standalone, wrong output | PASS_INCONCLUSIVE | FAIL | 4.945 |
| Mixed, wrong gradient | PASS_INCONCLUSIVE | FAIL | 12.608 |
| Standalone, wrong gradient | PASS_INCONCLUSIVE | FAIL | 8.564 |
| Standalone, unsupported BF16 | PASS_INCONCLUSIVE | PASS_INCONCLUSIVE | 4.655 |
| Mixed, missing pinned dependency | BLOCK_INCONCLUSIVE | BLOCK_INCONCLUSIVE | 0.007 |
| Standalone, incompatible GPU | FAIL | FAIL | 0.035 |
| Standalone, invalid block size | FAIL | FAIL | 0.077 |

The static stage provisionally admits eligible controls as `PASS_INCONCLUSIVE` while CPU
startup is pending. It rejects the invalid block and incompatible target, and blocks the
missing dependency. Output/gradient bugs are discovered by the active check. The initial
result is not a startup certificate. The 300-second total deadline, four-worker service
default, reduced workloads and cancellation API are preserved; the Jetson validation
batch ran serially to fit the device.

![Latest control timing and outcomes](triton-jetson-20261219.png)

## Repairs and remaining coverage

- **Checker defects fixed:** JSON numeric parsing; unsafe static proofs involving narrow
  integers, negative division and floating arithmetic; missing CUDA-target validation for
  mixed Triton operators; omitted coverage for completed JIT device-helper calls; and
  incorrect candidate rejection of verified native process creation resource failures.
- **Execution-environment constraints:** `fork` and `spawn` encountered native `EAGAIN`
  during worker creation with an observed process limit of 32. The checker now records
  the verified stdlib call site, errno and limits as incomplete coverage. It does not claim
  which host resource was exhausted. Candidate-raised errors with the same errno still
  fail, and production limits were not relaxed.
- **Confirmed dataset problems:** zero. All new controls are procedural. No datasets or
  candidate algorithms were repaired in this cycle.
- **Intentional incomplete coverage:** BF16 and other unsupported interpreter operations
  remain explicit. Static unresolved launches can be resolved only by completed
  interpretation and matching reference evidence for that declared kernel. Native CUDA
  lowering, precision, races and synchronization are not certified by CPU success.

The two original IPC tests still fail their unchanged `PASS` assertions because the host
cannot create their workers. Both now correctly return **startup INCONCLUSIVE / RUN002**:
`fork` took 12.430 seconds and `spawn` 12.422 seconds, each recording native `EAGAIN`,
`RLIMIT_NPROC=[32,32]` and `RLIMIT_AS=[8589934592,8589934592]`. They remain unresolved
execution-environment controls; no successful IPC execution is claimed. They were attempted,
not hidden as dataset exclusions.

## Separate native Jetson validation

The same example source, SHA256
`9cd38613af2168542c79ad994e6223b5b3f5a89c24dd627986980209324372be`, was run separately
with interpretation disabled. Masked scale kernels at lengths **1, 17, 33 and 65** matched
the expected outputs with zero maximum absolute error. The mixed PyTorch model completed
forward, backward and SGD with the expected parameter update.

Native tests used a separate PyTorch 2.11.0/CUDA 12.6 environment built with `sm_87` support.
The first ARM64 wheel lacked that architecture and failed a basic PyTorch CUDA operation;
that environment issue was corrected without changing the CPU checker environment.

**Compute Sanitizer did not validate memory safety:** it exited with “GPU debugging
features are disabled.” The accompanying program outputs were correct, but the sanitizer
run is not a clean memcheck result. No GPU-debugging or system configuration was changed.
These native checks validate only this example, configuration and device.

## Evidence locations and reproduction

Local receipts are under `records/2026-12-19_preflight_triton/` in the MLEvolve workspace:

- `frozen-checker-v1.json` and `repair-v2.json` through `repair-v7.json`: source hashes;
- `problematic-nodeids.txt`: all 10 original failing test IDs;
- `final-checker-source.json`: final production source hashes;
- `latest-controls.json` and `latest-control-provenance.json`: consolidated control receipts;
- `exclusions-and-unresolved.json`: zero dataset exclusions and both resource-constrained IPC controls;
- `triton_jetson/receipts/`: JUnit files, logs, environment versions and native test evidence.

The [integration guide](../triton.md) provides contract generation and public checker
commands. Public controls are in `tests/unit/test_triton_startup.py`; interpreter, static
and process-resource regressions are in the corresponding focused unit-test files.
