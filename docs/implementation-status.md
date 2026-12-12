# Current implementation and limits

| Capability | Current behavior |
| --- | --- |
| Shared execution contract | Resolves and binds code, helper paths, dependencies, resources, worker identity and pipeline hooks |
| Source/target checks | Analyze declared shared code and explicit target capability requirements without local GPU execution |
| Bounded startup | Real preparation and one neural update or CPU fit/predict, plus tiny validation |
| Reduced workload | Enabled by default; supported reductions retain original/tested settings and sampling constraints |
| Speculative admission | Enabled in `submit()`; valid prerequisites permit queuing while startup continues |
| Concurrency | Four concurrent checks per shared service, subject to a 60 GiB memory guard |
| Deadline/cancellation | One capped 300-second request clock; owned checks are cancelled on execution termination |
| Admission states | PASS, PASS_WITH_RISK, PASS_INCONCLUSIVE, BLOCK_INCONCLUSIVE and FAIL |
| Legacy interfaces | Component adapter checks and the separate Lightning plugin remain diagnostic interfaces |

Incomplete validation remains visible even when provisional admission is permitted. A status
migration is not new experimental evidence. Corpus measurements must identify the exact checker
implementation, contracts and evaluated nodes; historical replay counts are not current results.

CPU startup does not prove CUDA kernel correctness, precision equivalence, full-data feasibility,
convergence or all execution paths. Hardware metadata checks can reject established incompatibility;
actual target execution remains necessary. No GPU canary or automatic algorithm repair is run by
default. See [integration](agent-integration.md) for evidence, migration and host responsibilities.
