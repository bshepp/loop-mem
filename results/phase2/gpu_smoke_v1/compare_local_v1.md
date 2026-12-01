# gpu_smoke_v1 against local_v1

14 prompts in both runs, 436 positions (the first of each prompt left out). `[measured]`

## Classes

| Window | Positions | Different class | Which |
|---|---|---|---|
| 4 | 436 | 0 | none |
| 8 | 436 | 0 | none |
| 16 | 436 | 0 | none |
| 32 | 436 | 0 | none |
| 64 | 436 | 0 | none |
| 128 | 436 | 0 | none |
| 256 | 436 | 0 | none |
| 512 | 436 | 0 | none |

## Relative step at the reported recurrences

Where the first run's step is above 0.001: 4362 values compared, median relative difference 0.00e+00, largest 9.96e-04, 0 beyond 1%.

Below it: 3486 values, largest absolute difference 5.73e-06.

## Decoded top-1 token (coda), every decoded recurrence and position

0 of 6540 differ.

## Leading Jacobian eigenvalue (modulus)

| Prompt | At | Map | First run | Second run | Difference | Converged (first, second) |
|---|---|---|---|---|---|---|
| arith-0197 | step16 | full_sequence | 0.8600 | 0.8600 | 9.4e-07 | yes, yes |
| arith-0197 | step16 | one_position | 0.8600 | 0.8600 | 0.0e+00 | yes, yes |
| arith-0197 | step64 | full_sequence | 0.8821 | 0.8821 | 0.0e+00 | yes, yes |
| arith-0197 | step64 | one_position | 0.8821 | 0.8821 | 9.6e-07 | yes, yes |
| code-0036 | step16 | one_position | 0.8424 | 0.8424 | 0.0e+00 | yes, yes |
| code-0036 | step64 | one_position | 0.8247 | 0.8247 | 0.0e+00 | yes, yes |
| pointer-0258 | step16 | one_position | 0.7651 | 0.7651 | 1.0e-06 | yes, yes |
| pointer-0258 | step64 | one_position | 0.7637 | 0.7637 | 0.0e+00 | yes, yes |
| prose-0265 | step16 | one_position | 0.7703 | 0.7703 | 6.4e-07 | yes, yes |
| prose-0265 | step64 | one_position | 0.7604 | 0.7604 | 0.0e+00 | yes, yes |
| repeat-0116 | step16 | one_position | 0.7897 | 0.7897 | 0.0e+00 | yes, yes |
| repeat-0116 | step64 | one_position | 0.7889 | 0.7889 | 1.0e-06 | yes, yes |
| shuffle-0088 | step16 | one_position | 0.7892 | 0.7892 | 0.0e+00 | yes, yes |
| shuffle-0088 | step64 | one_position | 0.7679 | 0.7679 | 0.0e+00 | yes, yes |
| twohop-0207 | step16 | full_sequence | 0.8791 | 0.8791 | 8.5e-07 | yes, yes |
| twohop-0207 | step16 | one_position | 0.7626 | 0.7626 | 0.0e+00 | yes, yes |
| twohop-0207 | step64 | full_sequence | 0.8914 | 0.8914 | 0.0e+00 | yes, yes |
| twohop-0207 | step64 | one_position | 0.7739 | 0.7739 | 6.8e-08 | yes, yes |
