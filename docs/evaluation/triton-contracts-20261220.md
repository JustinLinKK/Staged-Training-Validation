# Triton contract validation after the hardware rules merge

Checker 0.4.0, analysis revision 71, source and package configuration SHA256
`ffdeb05cd530cdaa56640033617650a1f3bbd607a8d00773a0a85f592d0d33f8`.
This CPU follow-up selected all 26 inconclusive cases from the
[revision 70 evaluation](triton500-20261220.md). The inputs were generated fixtures.
No dataset files or production GPU scheduler were involved.

| Why the original contract was incomplete | Cases | Evidence supplied for the paired check |
| --- | ---: | --- |
| Missing required package version | 20 | Observed Torch (8), Triton (6) or NumPy (6) version on the checking worker |
| Multiple autotune choices | 2 | The fixture's intended declared configuration, `BLOCK=32` and `num_warps=4` |
| Unused helper listed as required | 4 | The operator's original kernel list, verified against its matching generator template |

The runner evaluated 86 cases in 42.95 seconds with six workers and a 300-second deadline
per case. These include repeated checks of the same algorithms. All results matched their
expected outcome. No cases were excluded.

- The 26 original controls still returned 20 `BLOCK_INCONCLUSIVE` and 6 `PASS_INCONCLUSIVE`.
  Ten mixed contracts stopped before shape analysis, and six had unresolved static Triton
  checks. These 16 raw UNKNOWNs overlap the same 26 outcomes.
- All 26 paired contracts returned `PASS_WITH_RISK` with zero raw UNKNOWNs. Each pair had
  identical candidate source bytes. Mean checker time was 3.80 seconds and maximum 4.47.
- Another 26 runs used the MLEvolve coordinator with a literal submission declaration in
  the staged file. It supplied the omitted package pins. The fixture author supplied the
  configuration and kernel list. All returned `PASS_WITH_RISK` with zero raw UNKNOWNs.
  Mean checker time was 3.81 seconds and maximum 5.42, excluding preparation.
- Eight controls yielded two valid results and six correct rejections for incorrect outputs,
  incorrect gradients or incompatible hardware.

For the four helper controls, the generator appends a function and a matching declaration
only in the negative variant. Its name occurs exactly once in the candidate, at the definition.
Excluding that definition for the AST comparison reproduced the positive template exactly.
The submitted source retained the function. Only the extra coverage requirement was removed.
The checker verified every required launch and helper call, output and requested gradient
in the completed cases. A required but unexecuted path still needs a representative fixture.
The checker never prunes declarations or guesses which autotune configuration to test.

The [per-case CSV](triton-contracts-20261220.csv) records group, hashes, duration and status.
The target was declared metadata. Native GPU compilation, races and precision remain unverified.
