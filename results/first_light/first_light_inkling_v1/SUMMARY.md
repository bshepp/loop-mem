# First light — Inkling 2 Mini, local, 2026-11-25

**What this is.** A first run on the real model to check that it loads, generates and can be captured, and that
statistics Goodfire has already published come out the same through this project's loader and hooks. Six short prompts,
96 token positions in total, three passes (the shipped count), CPU, float32.

**What this is not.** A Phase 3 result. The sample is tiny, nothing is classified (`thresholds.yaml` is unset), there
are no controls and no interventions. New observations below are leads to test, not findings.

Tags: `[measured]` computed in this run; `[replicated]` a published number or pattern reproduced here; `[inferred]`
interpretation.

Provenance: config `configs/first_light_inkling.yaml`; checkpoint `thinkingmachines/Inkling-2-Mini` at revision
`c9d02830…`, file SHA-256 `65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1`; transformers 5.24.1,
torch 2.11.0. The manifest records the commit as `b6e0b98+dirty`: the run was launched from a working tree that was
committed unchanged a minute later as `fb296bf`. Expert weights are decoded to float32 from the native NVFP4/MXFP8
file on demand; the rest of the model is cast from bf16 to float32. Raw block states are in `raw/states.npz` (not in
git); per-prompt numbers in `metrics.json`.

## 1. The model loads, generates and is captured without being disturbed

| Check | Result |
|---|---|
| Generates | "The capital of France is" → " Paris.\n\nA. Noun clause" (8 new tokens, greedy) `[measured]` |
| Cached token-by-token path agrees with an uncached forward | yes: the last generated token is the uncached argmax `[measured]` |
| Recording hidden states and router logits changes the logits | no: bitwise identical `[measured]` |
| Recorded entries | 49 hidden states (embedding + 48 layer visits), 48 router calls `[measured]` |
| Recording order is pass by pass | yes: everything up to the end of pass 1 is bitwise identical in a 1-pass and a 3-pass run `[measured]` |
| Decoder agrees with transformers' own de-quantisation on the real file | yes: all 128 experts of layer 0 (NVFP4) and layer 23 (MXFP8), both matrices, bit-identical in float32 (`tests/test_inkling_real_checkpoint.py`) `[measured]` |
| Memory | 1.61B elements held instead of 26.4B; process working set about 9 GB `[measured]` |
| Speed on this CPU | 18–45 s per 3-pass forward for 5–28 tokens `[measured]` |

Not checked: the full model against stock transformers at full size (needs about 53 GB; planned for the first cloud
session). The two were compared on a tiny synthetic checkpoint only.

## 2. Goodfire's published statistics reproduce

![Coordinate 2027 across the three passes, and what each core layer writes to it](marker_coordinate.png)

Coordinate 2027 of the RMS-normalised block sums, pooled over the 96 positions:

| State | Mean | SD | Share of squared norm |
|---|---|---|---|
| block 1 (prelude output) | −7.1 | 1.8 | 0.02 |
| block 2, pass 1 / 2 / 3 | +21.0 / +25.0 / +24.4 | 4.3 / 6.1 / 5.5 | 0.20 / 0.29 / 0.27 |
| block 3, pass 1 | **+32.1** | 2.3 | **0.45** |
| block 3, pass 2 | **+29.6** | 1.5 | 0.38 |
| block 3, pass 3 | **−2.5** | 5.1 | 0.01 |

- Goodfire reports an average normalised value of +32.4 occupying about 46% of the squared norm; here block 3 after
  pass 1 gives +32.1 and 45%. `[replicated]`
- Goodfire reports that the last core layer writes to this coordinate with a large positive spike in loops 1 and 2 and
  a large negative spike in loop 3. Here the last core layer (layer 17) writes, in units of the block's RMS, **+20.8**
  in pass 1, **+15.8** in pass 2 and **−13.5** in pass 3 (per-prompt ranges 18.4…22.8, 15.3…16.9, −19.0…−11.0). The
  sign pattern holds in all six prompts. `[replicated]`
- Goodfire reports that cross-pass readers prefer block 3, and that block 3's layers almost always read block 3 of the
  previous pass. Here the mean weight on block 3 is 0.90 for readers in block-3 layers and 0.76 for readers in
  block-2 layers in pass 2 (0.88 and 0.68 in pass 3); the four readers of the first block-3 layer put 1.00, 0.98,
  1.00, 1.00 on block 3. `[replicated]`
- Goodfire reports that coordinate 2027 alone supplies 17%, 19%, 11% and 6% of the score gap for the Q, V, K and MoE
  readers of the first block-3 layer in loop 2. Here: Q 19%, V 21%, K 13%, MoE 7% (per-prompt ranges 15–24, 17–26,
  9–16, 5–9). `[replicated]`

That these agree is the main evidence that the loader, the decoding and the capture indexing are right on the real
weights. `[inferred]`

## 3. New observations (leads only)

1. **Block 2 is not cleared.** The marker stays at about +24 in block 2 after pass 3; only block 3 is cleared.
   `[measured]`
2. **There is more than one marker.** After passes 1 and 2 the three largest normalised coordinates of block 3 are
   2027 (+32), 2230 (−19) and 378 (+19). After pass 3 none of the three is among the five largest (2230, at +3.8,
   is the sixth and 378 the eighth; corrected 2026-12-05, this said "six").
   `[measured]`
3. **Pass 3's block-3 state is a different object, not a small step from pass 2's.** Mean angular step
   (1 − cosine) of block 3: 0.08 from pass 1 to 2, 0.75 from pass 2 to 3; with coordinate 2027 removed, 0.12 and
   0.64. Block 2 moves by 0.13 and 0.11. `[measured]` So at the shipped count the final state is not near the
   previous one, and the difference is not only the marker. `[inferred]` Whether that is "mid-trajectory" or "the last
   pass writes for the coda rather than for a next pass" cannot be told from three passes; it is the question the
   research model at higher pass counts answers.
4. **The marker matters half as much to pass 3's readers as to pass 2's.** Coordinate 2027's share of the reader gap
   at the first block-3 layer (Q/K/V/MoE) falls from 19/13/21/7% in pass 2 to 8/8/10/3% in pass 3. `[measured]` What
   a reader sees is the coordinate's difference between block 3 and block 2 of the previous pass, and that shrinks
   from about 11 (32.1 − 21.0) to about 5 (29.6 − 25.0) because block 2's value rises. `[measured]` Whether the rest
   of the gap also changes was not separated out.
5. **Routing.** The fraction of a pass's eight experts already used at the same layer and position in the previous
   pass is 0.72 (pass 1→2) and 0.68 (2→3); between passes 1 and 3 it is 0.61. The same measure between adjacent
   positions within one pass is 0.52, so position-to-position sharing is a high baseline here. Top-1 expert unchanged:
   0.66 and 0.59. `[measured]` The last core layer is the exception: overlap 0.44 (1→2) and 0.30 (2→3), below the
   adjacent-position baseline, against 0.65–0.81 for every other core layer. `[measured]` That is the layer that
   writes and clears the marker. `[inferred]`
6. **Output by pass count** (the coda reads only the last pass, so this is the model run at n passes; **n = 1 and 2
   are extrapolation for this checkpoint**):

   | Prompt | n = 1 | n = 2 | n = 3 |
   |---|---|---|---|
   | "478 + 256 =" | " " (0.80) | " " (0.73) | " " (0.36) |
   | "The capital of the country where the Eiffel Tower stands is" | " France" (0.21) | " Paris" (0.43) | " Paris" (0.10) |
   | "A->C, C->F, F->B, B->D. Start at A and follow three arrows. You arrive at" | " B" (0.28) | " D" (0.26) | ":" (0.38) |
   | "The old lighthouse keeper climbed the stairs every evening, and" | " the" (0.36) | " the" (0.37) | " the" (0.19) |
   | "def fibonacci(n): … return" | " n" (0.42) | " " (0.75) | " " (0.96) |
   | "the the the …" | " the" (0.80) | " the" (0.85) | " the" (0.92) |

   `[measured]` On the two-lookup prompt one pass names the intermediate entity and two passes name the answer. One
   prompt; an anecdote consistent with prediction 3, nothing more. On the pointer prompt the correct answer (B) is the
   one-pass output and is lost at two and three passes: a reminder that these prompts are raw continuations, not the
   task format the model was trained on. `[inferred]`
   Mean KL from the n−1 to the n distribution is larger for 2→3 (0.29–0.62) than for 1→2 (0.12–0.27) in all six
   prompts. `[measured]`

## 4. Against the brief's predictions

| Prediction | First-light status |
|---|---|
| 1. Pass-phase state | Consistent: pass 3 behaves differently from pass 2 at layer 17 in every prompt, and the two passes differ only in the state they read. Not yet tested causally. |
| 2. Routing state | Consistent for expert routing at the last core layer; elsewhere routing mostly repeats. Reader routing (which block is read) is strongly block 3. No intervention yet. |
| 3. Carried intermediate results | One suggestive prompt. |
| 4. Storage at low-information positions | Not examined. |
| 5. Latched scratch register | Not examined. |

Nothing here refutes a prediction and nothing here confirms one.

## 5. What to do with this

Predictions for four passes and for the research model were written down before any such run:
`NOTES/plan_revision_proposal.md`, section 4a.
