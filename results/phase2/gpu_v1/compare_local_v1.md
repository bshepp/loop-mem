# gpu_v1 against local_v1

19 prompts in both runs, 575 positions (the first of each prompt left out). `[measured]`

## Classes

| Window | Positions | Different class | Which |
|---|---|---|---|
| 4 | 575 | 0 | none |
| 8 | 575 | 0 | none |
| 16 | 575 | 0 | none |
| 32 | 575 | 0 | none |
| 64 | 575 | 0 | none |
| 128 | 575 | 0 | none |
| 256 | 575 | 0 | none |
| 512 | 575 | 0 | none |

## Relative step at the reported recurrences

Where the first run's step is above 0.001: 5904 values compared, median relative difference 0.00e+00, largest 1.28e-03, 0 beyond 1%.

Below it: 4446 values, largest absolute difference 3.56e-06.

## Decoded top-1 token (coda), every decoded recurrence and position

0 of 8625 differ.

## Leading Jacobian eigenvalue (modulus)

| Prompt | At | Map | First run | Second run | Difference | Converged (first, second) |
|---|---|---|---|---|---|---|
| arith-0197 | step16 | full_sequence | 0.8600 | 0.8600 | 9.4e-07 | yes, yes |
| arith-0197 | step16 | one_position | 0.8600 | 0.8600 | 0.0e+00 | yes, yes |
| arith-0197 | step64 | full_sequence | 0.8821 | 0.8821 | 0.0e+00 | yes, yes |
| arith-0197 | step64 | one_position | 0.8821 | 0.8821 | 0.0e+00 | yes, yes |
