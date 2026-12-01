# The published detector on this run's series

210 prompts. Lookback 32 recurrences before the final one, fixed-point fraction 0.9. The first position of every prompt is left out. `[measured]`

| Final recurrence | Closeness | Positions | Fixed point | Orbit | Slider | Unknown | Not a fixed point | Prompts with one |
|---|---|---|---|---|---|---|---|---|
| 128 | 0.05 | 8176 | 8158 | 2 | 10 | 6 | 18 (0.22%) | 3 of 210 (1.43%) |
| 128 | 0.01 | 8176 | 8149 | 9 | 13 | 5 | 27 (0.33%) | 3 of 210 (1.43%) |
| 512 | 0.05 | 8176 | 8174 | 2 | 0 | 0 | 2 (0.02%) | 2 of 210 (0.95%) |
| 512 | 0.01 | 8176 | 8167 | 8 | 0 | 1 | 9 (0.11%) | 2 of 210 (0.95%) |

## Against our classifier at the same window

| Final recurrence | Closeness | Ours: converged | of those, published: not a fixed point | Ours: not converged | of those, published: fixed point |
|---|---|---|---|---|---|
| 128 | 0.05 | 224 | 0 (0.00%) | 7952 | 7934 (99.77%) |
| 128 | 0.01 | 224 | 0 (0.00%) | 7952 | 7925 (99.66%) |
| 512 | 0.05 | 250 | 0 (0.00%) | 7926 | 7924 (99.97%) |
| 512 | 0.01 | 250 | 0 (0.00%) | 7926 | 7917 (99.89%) |

## By category (not a fixed point: positions, prompts)

| Final | Closeness | Category | Positions | Not a fixed point | Prompts with one |
|---|---|---|---|---|---|
| 128 | 0.05 | arithmetic | 353 | 0 (0.00%) | 0 of 30 |
| 128 | 0.05 | code | 2489 | 2 (0.08%) | 2 of 30 |
| 128 | 0.05 | pointer | 1150 | 0 (0.00%) | 0 of 30 |
| 128 | 0.05 | prose | 1488 | 0 (0.00%) | 0 of 30 |
| 128 | 0.05 | control_repeat | 848 | 16 (1.89%) | 1 of 30 |
| 128 | 0.05 | control_shuffle | 1477 | 0 (0.00%) | 0 of 30 |
| 128 | 0.05 | two_hop | 371 | 0 (0.00%) | 0 of 30 |
| 128 | 0.01 | arithmetic | 353 | 0 (0.00%) | 0 of 30 |
| 128 | 0.01 | code | 2489 | 9 (0.36%) | 2 of 30 |
| 128 | 0.01 | pointer | 1150 | 0 (0.00%) | 0 of 30 |
| 128 | 0.01 | prose | 1488 | 0 (0.00%) | 0 of 30 |
| 128 | 0.01 | control_repeat | 848 | 18 (2.12%) | 1 of 30 |
| 128 | 0.01 | control_shuffle | 1477 | 0 (0.00%) | 0 of 30 |
| 128 | 0.01 | two_hop | 371 | 0 (0.00%) | 0 of 30 |
| 512 | 0.05 | arithmetic | 353 | 0 (0.00%) | 0 of 30 |
| 512 | 0.05 | code | 2489 | 2 (0.08%) | 2 of 30 |
| 512 | 0.05 | pointer | 1150 | 0 (0.00%) | 0 of 30 |
| 512 | 0.05 | prose | 1488 | 0 (0.00%) | 0 of 30 |
| 512 | 0.05 | control_repeat | 848 | 0 (0.00%) | 0 of 30 |
| 512 | 0.05 | control_shuffle | 1477 | 0 (0.00%) | 0 of 30 |
| 512 | 0.05 | two_hop | 371 | 0 (0.00%) | 0 of 30 |
| 512 | 0.01 | arithmetic | 353 | 0 (0.00%) | 0 of 30 |
| 512 | 0.01 | code | 2489 | 9 (0.36%) | 2 of 30 |
| 512 | 0.01 | pointer | 1150 | 0 (0.00%) | 0 of 30 |
| 512 | 0.01 | prose | 1488 | 0 (0.00%) | 0 of 30 |
| 512 | 0.01 | control_repeat | 848 | 0 (0.00%) | 0 of 30 |
| 512 | 0.01 | control_shuffle | 1477 | 0 (0.00%) | 0 of 30 |
| 512 | 0.01 | two_hop | 371 | 0 (0.00%) | 0 of 30 |
