# The published detector on this run's series

1827 prompts. Lookback 32 recurrences before the final one, fixed-point fraction 0.9. The first position of every prompt is left out. `[measured]`

| Final recurrence | Closeness | Positions | Fixed point | Orbit | Slider | Unknown | Not a fixed point | Prompts with one |
|---|---|---|---|---|---|---|---|---|
| 128 | 0.05 | 68821 | 68769 | 9 | 32 | 11 | 52 (0.08%) | 14 of 1827 (0.77%) |
| 128 | 0.01 | 68821 | 68711 | 47 | 50 | 13 | 110 (0.16%) | 32 of 1827 (1.75%) |
| 512 | 0.05 | 68821 | 68810 | 10 | 1 | 0 | 11 (0.02%) | 11 of 1827 (0.60%) |
| 512 | 0.01 | 68821 | 68766 | 42 | 3 | 10 | 55 (0.08%) | 23 of 1827 (1.26%) |

## Against our classifier at the same window

| Final recurrence | Closeness | Ours: converged | of those, published: not a fixed point | Ours: not converged | of those, published: fixed point |
|---|---|---|---|---|---|
| 128 | 0.05 | 67898 | 29 (0.04%) | 923 | 900 (97.51%) |
| 128 | 0.01 | 67898 | 42 (0.06%) | 923 | 855 (92.63%) |
| 512 | 0.05 | 67940 | 0 (0.00%) | 881 | 870 (98.75%) |
| 512 | 0.01 | 67940 | 1 (0.00%) | 881 | 827 (93.87%) |

## By category (not a fixed point: positions, prompts)

| Final | Closeness | Category | Positions | Not a fixed point | Prompts with one |
|---|---|---|---|---|---|
| 128 | 0.05 | arithmetic | 3535 | 0 (0.00%) | 0 of 300 |
| 128 | 0.05 | code | 22501 | 8 (0.04%) | 7 of 285 |
| 128 | 0.05 | pointer | 11636 | 0 (0.00%) | 0 of 300 |
| 128 | 0.05 | prose | 15007 | 4 (0.03%) | 3 of 300 |
| 128 | 0.05 | control_repeat | 4205 | 39 (0.93%) | 3 of 150 |
| 128 | 0.05 | control_shuffle | 7561 | 1 (0.01%) | 1 of 150 |
| 128 | 0.05 | two_hop | 4376 | 0 (0.00%) | 0 of 342 |
| 128 | 0.01 | arithmetic | 3535 | 2 (0.06%) | 1 of 300 |
| 128 | 0.01 | code | 22501 | 29 (0.13%) | 13 of 285 |
| 128 | 0.01 | pointer | 11636 | 1 (0.01%) | 1 of 300 |
| 128 | 0.01 | prose | 15007 | 20 (0.13%) | 9 of 300 |
| 128 | 0.01 | control_repeat | 4205 | 45 (1.07%) | 3 of 150 |
| 128 | 0.01 | control_shuffle | 7561 | 10 (0.13%) | 2 of 150 |
| 128 | 0.01 | two_hop | 4376 | 3 (0.07%) | 3 of 342 |
| 512 | 0.05 | arithmetic | 3535 | 0 (0.00%) | 0 of 300 |
| 512 | 0.05 | code | 22501 | 7 (0.03%) | 7 of 285 |
| 512 | 0.05 | pointer | 11636 | 0 (0.00%) | 0 of 300 |
| 512 | 0.05 | prose | 15007 | 3 (0.02%) | 3 of 300 |
| 512 | 0.05 | control_repeat | 4205 | 0 (0.00%) | 0 of 150 |
| 512 | 0.05 | control_shuffle | 7561 | 1 (0.01%) | 1 of 150 |
| 512 | 0.05 | two_hop | 4376 | 0 (0.00%) | 0 of 342 |
| 512 | 0.01 | arithmetic | 3535 | 0 (0.00%) | 0 of 300 |
| 512 | 0.01 | code | 22501 | 30 (0.13%) | 13 of 285 |
| 512 | 0.01 | pointer | 11636 | 0 (0.00%) | 0 of 300 |
| 512 | 0.01 | prose | 15007 | 14 (0.09%) | 7 of 300 |
| 512 | 0.01 | control_repeat | 4205 | 0 (0.00%) | 0 of 150 |
| 512 | 0.01 | control_shuffle | 7561 | 10 (0.13%) | 2 of 150 |
| 512 | 0.01 | two_hop | 4376 | 1 (0.02%) | 1 of 342 |
