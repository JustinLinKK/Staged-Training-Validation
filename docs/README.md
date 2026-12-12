# Documentation

These guides describe the current contract-based checker. Start with the
[README](../README.md) and [agent integration guide](agent-integration.md).

| Goal | Guide |
| --- | --- |
| Install the current checker | [Installation](installation.md) |
| Integrate generation, provisional admission and cancellation | [Agent integration](agent-integration.md) |
| Declare shared hooks, resources and target requirements | [Manifest and submission contract](manifest.md) |
| Understand the execution stages and trust boundaries | [Architecture](architecture.md) |
| Interpret admission states and diagnostics | [Diagnostics](diagnostics.md) |
| Maintain isolation | [Security](security.md) |
| Run tests and verify a packaged installation | [Development](development.md) |
| Inspect retained component adapters | [Adapter API](adapter-api.md) |
| Check hardware profiles | [GPU profiles](gpu-profiles.md) |

The independent [Lightning compatibility plugin](../README-lightning.md) remains a component
interface, not a shared-contract startup certificate. New integrations use `submit()`.

## Historical evidence

The [consolidated recorded evaluation](recorded-node-results.md) contains one table for
750 unique nodes, a per-node CSV and source-version provenance. Repair reruns replace earlier
records for the same node; this consolidation does not constitute a current-release rerun.

The v0.2.1 [paper-release guide](paper-release.md), shape-reduction studies and figures are
preserved for their recorded implementation. Read that tagged version to reproduce them.
They do not measure the current reduced-startup workflow, admission states or four-check default.
No historical corpus totals are promoted to current-version results by this release.

[CHANGELOG.md](../CHANGELOG.md) records the workflow migration. The
[initial plan](history/initial-plan.md) is historical design material.
