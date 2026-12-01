# Numbers for the predictions of D59, run gpu_v1

1827 prompts. The first position of every prompt is left out. `[measured]`

## G2: positions not labelled converged at window 128

| Group | Prompts | Prompts with one | 95% interval (prompts) | Positions | Not converged | 95% interval (positions, prompts resampled) | Labels |
|---|---|---|---|---|---|---|---|
| all | 1827 | 147 (8.05%) | 6.88% to 9.38% | 68821 | 923 (1.34%) | 1.00% to 1.73% | cyclic: 733, drifting: 1, unclassified: 189 |
| arithmetic | 300 | 1 (0.33%) | 0.06% to 1.86% | 3535 | 1 (0.03%) | 0.00% to 0.09% | unclassified: 1 |
| code | 285 | 50 (17.54%) | 13.57% to 22.38% | 22501 | 302 (1.34%) | 0.74% to 2.09% | cyclic: 229, unclassified: 73 |
| pointer | 300 | 11 (3.67%) | 2.06% to 6.45% | 11636 | 15 (0.13%) | 0.06% to 0.21% | cyclic: 15 |
| prose | 300 | 69 (23.00%) | 18.60% to 28.09% | 15007 | 466 (3.11%) | 2.25% to 4.14% | cyclic: 419, unclassified: 47 |
| control_repeat | 150 | 3 (2.00%) | 0.68% to 5.71% | 4205 | 12 (0.29%) | 0.00% to 0.68% | unclassified: 12 |
| control_shuffle | 150 | 5 (3.33%) | 1.43% to 7.57% | 7561 | 93 (1.23%) | 0.03% to 3.03% | cyclic: 39, drifting: 1, unclassified: 53 |
| two_hop | 342 | 8 (2.34%) | 1.19% to 4.55% | 4376 | 34 (0.78%) | 0.23% to 1.49% | cyclic: 31, unclassified: 3 |
| 0 to 16 tokens | 664 | 7 (1.05%) | 0.51% to 2.16% | 8130 | 23 (0.28%) | 0.06% to 0.58% | cyclic: 21, unclassified: 2 |
| 49 to 96 tokens | 470 | 78 (16.60%) | 13.51% to 20.23% | 28025 | 586 (2.09%) | 1.39% to 2.87% | cyclic: 442, unclassified: 144 |
| 97 tokens and more | 80 | 20 (25.00%) | 16.81% to 35.48% | 9200 | 71 (0.77%) | 0.34% to 1.37% | cyclic: 53, unclassified: 18 |
| 17 to 48 tokens | 613 | 42 (6.85%) | 5.11% to 9.13% | 23466 | 243 (1.04%) | 0.59% to 1.56% | cyclic: 217, drifting: 1, unclassified: 25 |

## G2: positions not labelled converged at window 256

| Group | Prompts | Prompts with one | 95% interval (prompts) | Positions | Not converged | 95% interval (positions, prompts resampled) | Labels |
|---|---|---|---|---|---|---|---|
| all | 1827 | 130 (7.12%) | 6.02% to 8.39% | 68821 | 891 (1.29%) | 0.96% to 1.68% | cyclic: 711, unclassified: 180 |
| arithmetic | 300 | 0 (0.00%) | 0.00% to 1.26% | 3535 | 0 (0.00%) | 0.00% to 0.00% | none |
| code | 285 | 44 (15.44%) | 11.71% to 20.09% | 22501 | 297 (1.32%) | 0.71% to 2.06% | cyclic: 217, unclassified: 80 |
| pointer | 300 | 11 (3.67%) | 2.06% to 6.45% | 11636 | 16 (0.14%) | 0.06% to 0.23% | cyclic: 16 |
| prose | 300 | 65 (21.67%) | 17.38% to 26.67% | 15007 | 457 (3.05%) | 2.16% to 4.06% | cyclic: 412, unclassified: 45 |
| control_repeat | 150 | 0 (0.00%) | 0.00% to 2.50% | 4205 | 0 (0.00%) | 0.00% to 0.00% | none |
| control_shuffle | 150 | 3 (2.00%) | 0.68% to 5.71% | 7561 | 88 (1.16%) | 0.00% to 2.92% | cyclic: 38, unclassified: 50 |
| two_hop | 342 | 7 (2.05%) | 0.99% to 4.16% | 4376 | 33 (0.75%) | 0.21% to 1.46% | cyclic: 28, unclassified: 5 |
| 0 to 16 tokens | 664 | 5 (0.75%) | 0.32% to 1.75% | 8130 | 21 (0.26%) | 0.05% to 0.55% | cyclic: 19, unclassified: 2 |
| 49 to 96 tokens | 470 | 68 (14.47%) | 11.58% to 17.94% | 28025 | 559 (1.99%) | 1.31% to 2.78% | cyclic: 430, unclassified: 129 |
| 97 tokens and more | 80 | 17 (21.25%) | 13.71% to 31.42% | 9200 | 74 (0.80%) | 0.31% to 1.46% | cyclic: 48, unclassified: 26 |
| 17 to 48 tokens | 613 | 40 (6.53%) | 4.83% to 8.76% | 23466 | 237 (1.01%) | 0.57% to 1.52% | cyclic: 214, unclassified: 23 |

## G2: positions not labelled converged at window 512

| Group | Prompts | Prompts with one | 95% interval (prompts) | Positions | Not converged | 95% interval (positions, prompts resampled) | Labels |
|---|---|---|---|---|---|---|---|
| all | 1827 | 130 (7.12%) | 6.02% to 8.39% | 68821 | 881 (1.28%) | 0.94% to 1.67% | cyclic: 708, drifting: 1, unclassified: 172 |
| arithmetic | 300 | 0 (0.00%) | 0.00% to 1.26% | 3535 | 0 (0.00%) | 0.00% to 0.00% | none |
| code | 285 | 45 (15.79%) | 12.01% to 20.47% | 22501 | 298 (1.32%) | 0.72% to 2.07% | cyclic: 216, unclassified: 82 |
| pointer | 300 | 11 (3.67%) | 2.06% to 6.45% | 11636 | 16 (0.14%) | 0.06% to 0.23% | cyclic: 16 |
| prose | 300 | 64 (21.33%) | 17.08% to 26.32% | 15007 | 447 (2.98%) | 2.10% to 3.97% | cyclic: 408, drifting: 1, unclassified: 38 |
| control_repeat | 150 | 0 (0.00%) | 0.00% to 2.50% | 4205 | 0 (0.00%) | 0.00% to 0.00% | none |
| control_shuffle | 150 | 3 (2.00%) | 0.68% to 5.71% | 7561 | 87 (1.15%) | 0.00% to 2.89% | cyclic: 37, unclassified: 50 |
| two_hop | 342 | 7 (2.05%) | 0.99% to 4.16% | 4376 | 33 (0.75%) | 0.21% to 1.46% | cyclic: 31, unclassified: 2 |
| 0 to 16 tokens | 664 | 5 (0.75%) | 0.32% to 1.75% | 8130 | 21 (0.26%) | 0.05% to 0.55% | cyclic: 20, unclassified: 1 |
| 49 to 96 tokens | 470 | 69 (14.68%) | 11.77% to 18.17% | 28025 | 550 (1.96%) | 1.29% to 2.72% | cyclic: 427, drifting: 1, unclassified: 122 |
| 97 tokens and more | 80 | 17 (21.25%) | 13.71% to 31.42% | 9200 | 76 (0.83%) | 0.31% to 1.50% | cyclic: 48, unclassified: 28 |
| 17 to 48 tokens | 613 | 39 (6.36%) | 4.69% to 8.58% | 23466 | 234 (1.00%) | 0.56% to 1.51% | cyclic: 213, unclassified: 21 |

## G3: the published detector (closeness 0.05, last 32 of 128 recurrences)

Not a fixed point: 52 of 68821 positions (0.08%), in 14 of 1827 prompts (0.77%). Labels: {'fixed_point': 68769, 'orbit': 9, 'slider': 32, 'unknown': 11}.

Of the 923 positions our classifier does not call converged at window 128, it calls 900 a fixed point (97.51%).

## G4: relative step by recurrence, all positions

| Recurrence | Positions | Mean | Median | 90th percentile | Largest |
|---|---|---|---|---|---|
| 16 | 68821 | 0.0517 | 0.0488 | 0.0876 | 0.359 |
| 32 | 68821 | 0.00486 | 0.00292 | 0.0105 | 0.361 |
| 64 | 68821 | 0.000979 | 2.21e-05 | 0.00122 | 0.334 |
| 128 | 68821 | 0.0006 | 1.35e-06 | 6.63e-05 | 0.326 |
| 256 | 68821 | 0.00057 | 1.29e-06 | 2.07e-06 | 0.347 |
| 512 | 68821 | 0.000553 | 1.29e-06 | 1.83e-06 | 0.326 |

## G5: the same prompts in float32 and in gpu_bf16_v1 (210 prompts in both)

| Recurrence | float32 mean | float32 median | other mean | other median |
|---|---|---|---|---|
| 16 | 0.0541 | 0.0512 | 0.0568 | 0.0536 |
| 32 | 0.00548 | 0.00337 | 0.0153 | 0.014 |
| 64 | 0.0012 | 2.98e-05 | 0.0137 | 0.013 |
| 128 | 0.000665 | 1.35e-06 | 0.0135 | 0.0129 |
| 256 | 0.000608 | 1.27e-06 | 0.0133 | 0.0129 |
| 512 | 0.000562 | 1.26e-06 | 0.0133 | 0.0129 |

## Positions still moving at recurrence 512, by the size of the step

168 of 1827 prompts (9.20%) have a position whose step is above 1e-05. 95% interval for the share of positions above 1e-05, prompts resampled: 5.04% to 7.34%.

| Step above | Positions | Share of 68821 | Label at window 512 |
|---|---|---|---|
| 1e-05 | 4246 | 6.17% | converged: 3365, cyclic: 708, drifting: 1, unclassified: 172 |
| 0.0001 | 3960 | 5.75% | converged: 3079, cyclic: 708, drifting: 1, unclassified: 172 |
| 0.001 | 3109 | 4.52% | converged: 2228, cyclic: 708, drifting: 1, unclassified: 172 |
| 0.01 | 873 | 1.27% | cyclic: 705, drifting: 1, unclassified: 167 |

## Prompts run from two initial states

229 prompts, 8619 positions. Median distance between the two end states: 2.2e-06 of the state's length. Same top-1 token at every position: 227 prompts. The two runs end more than 0.001 apart at some position in 6 prompts: in 5 only at positions where the first run is still moving, in 1 at positions where it is settled.

| Prompt | Category | Tokens | Positions apart | First | Largest distance | Of those, settled in the first run | First settled |
|---|---|---|---|---|---|---|---|
| `prose-0253` | prose | 47 | 21 | 26 | 1.02 | 21 | 26 |
| `code-0105` | code | 84 | 59 | 20 | 0.0848 | 0 | – |
| `code-0109` | code | 92 | 1 | 91 | 0.0451 | 0 | – |
| `code-0280` | code | 93 | 1 | 3 | 0.00107 | 0 | – |
| `prose-0142` | prose | 57 | 37 | 20 | 0.258 | 0 | – |
| `prose-0212` | prose | 50 | 41 | 7 | 0.0838 | 0 | – |
