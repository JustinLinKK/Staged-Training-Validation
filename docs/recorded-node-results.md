# Consolidated recorded node results

This table contains **750 distinct recorded nodes**, keeping each node's latest completed
bounded-startup evaluation. It combines the original 250-node set and 500 additional nodes;
the 200-, 80-, 44- and 82-node repair runs replace earlier results for the same nodes.
Thus 1,156 recorded evaluations produce 750 rows, with 406 superseded attempts counted only
in the audit history. The earlier 1,000-node target was not a completed 1,000-node evaluation.

These are **latest recorded results across five checker source snapshots**, all predating
the published v0.3.0 implementation at `9e6bca9`. They are not a fresh evaluation of that
release. Recorded outcomes are preserved; `PASS_INCONCLUSIVE` and `BLOCK_INCONCLUSIVE` are
not retroactively assigned to old reports.

| Task | Unique nodes | PASS | PASS_WITH_RISK | FAIL (raw) | INCONCLUSIVE (recorded) | Source UNKNOWN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Google QUEST | 281 | 126 | 108 | 47 | 0 | 77 |
| PetFinder | 138 | 18 | 98 | 22 | 0 | 0 |
| SETI | 331 | 35 | 249 | 45 | 2 | 1 |
| **Total** | **750** | **179** | **455** | **114** | **2** | **78** |

The four final-outcome columns sum to 750. **Source UNKNOWN overlaps those outcomes** and
must not be added to the node total: static uncertainty can remain even after bounded runtime
observations. PASS and PASS_WITH_RISK cover the declared bounded CPU checks, not full training,
all inputs, model quality or CUDA kernel correctness.

The **114 raw FAIL results are not 114 verified original-candidate bugs**. Saved causal reviews
classify 57 as candidate-code or execution-environment failures, 56 as checker sampling,
contract/reconstruction or missing-dependency limitations, and one as causally uncertain.
These classifications are evidence reviews, not independent ground-truth accuracy labels.
The two recorded INCONCLUSIVE cases retain nested-sampling limitations. Raw statuses remain
unchanged in the table and CSV so that these distinctions are not hidden by relabelling.

Mean recorded node duration across the 750 retained evaluations is **9.25 seconds**. This is
the mean of saved per-node durations, not a newly timed batch or a GPU execution measurement.
There are **zero confirmed dataset exclusions** from the selected 750-node cohorts. Selection
and reconstruction limitations outside those cohorts are not converted into dataset exclusions
or evaluated nodes.

## Accounting and provenance

- [Per-node CSV](evaluation/recorded-node-results.csv): one row per `(task, node_id)`, with the
  retained status, duration, source status, checker source hash, run identity and report,
  manifest and contract hashes. It also retains available causal-review categories.
- [Machine-readable summary](evaluation/recorded-node-summary.json): input result-file hashes,
  run counts, version counts, deduplication rule and verification totals.
- For each identity, choose the greatest recorded completion timestamp. Do not choose the
  most favorable outcome. Original manifest identities and available original candidate
  hashes were checked for conflicts; none were found.
- All 750 selected report hashes were verified against the saved reports, and their raw
  overall statuses matched the retained rows. No candidates were executed during consolidation.

The source run identifiers are `baseline250_v1`, `subset200_v1`, `subset80_v1`, `run44_v1`,
`run500_v1` and `run82_v1`; full relative run identities and SHA-256 pins are in the summary.
The CSV contains evaluation metadata, not candidate source or dataset contents. The original
full reports remain in the local experiment archive.
