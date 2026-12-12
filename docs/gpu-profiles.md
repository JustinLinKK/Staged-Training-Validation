# GPU profiles and intended target compatibility

Profiles are YAML documents validated by `profiles/schema.json`. They record vendor, name,
architecture, compute capability, VRAM bytes, native training dtypes and unsupported features.
Bundled profiles include V100 16/32GB, A10 24GB, A100 40/80GB, H100 80GB, L40S 48GB and B200 180GB
under `profiles/nvidia/`. These profiles support component checks; current whole-job admission
also requires the shared contract's intended target metadata.

CUDA submissions declare `target_environment` and selected `requirements`. The checker compares
GPU model/compute capability, runtime and build software versions, selected backends/operations,
precision recipes and declared binary inventories using `profiles/compatibility_rules_v1.json`.
Runtime CUDA, driver, toolkit compiler and library versions are distinct inputs. A prebuilt wheel
does not automatically require nvcc. Do not substitute the CPU checker's local GPU for the target.

An established requirement mismatch rejects the candidate, such as a selected operation requiring
a higher compute capability than the declared target. Missing metadata, unknown models and
unsupported rule versions remain unresolved and block provisional admission when target
prerequisites cannot be established. Generic architecture-family similarity is not proof that
an operation or a precision recipe is supported.

The CPU checker performs no CUDA execution or local GPU discovery. Declared CPU references can
exercise software interfaces but do not certify custom CUDA kernels, precision equivalence,
performance or memory feasibility. The framework must revalidate the actual assigned target at
dispatch and retain real execution results. See the [manifest](manifest.md) for complete examples
and the [integration guide](agent-integration.md) for admission and cancellation policy.
