# Architecture note — Inkling 2 Mini and TML-d24-varloop-research

> **Status on 2026-12-05.** Written on 2026-11-24 from reading the code, before anything was run, and kept as
> written. Where it says something is not built, unknown or open, read it as of that date. Since then: the
> capture and intervention points of section 5 were built and tested (`loopmem.hooks.inkling`,
> `loopmem.hooks.inkling_loop`); what a pass hands the next, and whether it is carried or recomputed, was measured
> in Phase 3 (`results/phase3/SUMMARY.md`); Inkling 2 Mini itself was run to 33 passes and its trajectories
> classified in Phase 4, so that did not need the research model alone (`results/phase4/SUMMARY.md`); and
> bfloat16 was compared with float32 on 2026-12-04 through the library, not through the lab's own kernels: some
> core layer chooses other experts at 97% of positions within three passes (Phase 4 note). No run contradicted
> the description of the architecture given here.

Source read in full on 2026-11-24: `src/transformers/models/inkling2_loop/modeling_inkling2_loop.py`,
`modular_inkling2_loop.py` and `configuration_inkling2_loop.py` at transformers tag `v5.24.1`; `config.json` of both
checkpoints at the revisions pinned in `verification.md`; the load-time conversion in `conversion_mapping.py` and
`core_model_loading.py` (same tag). Cross-checked against the appendix of Goodfire's write-up and Thinking Machines'
announcement; where those use different names they are given in brackets. Nothing here has been executed yet, so every
statement is from reading code, not from running it.

Layer indices are zero-based as in the code (Goodfire and TM count from 1).

## 1. Answers to the questions in Phase 0 step 4

| Question | Answer |
|---|---|
| Exact layer counts and which repeat | 24 decoder layers in four blocks of six. Layers 0–5 (block 1, "prelude") run once; layers 6–17 (blocks 2 and 3, the "core") run `loop_num_passes` times with the same weights; layers 18–23 (block 4, "coda") run once. Shipped: 3 passes, 48 layer visits. |
| Where the loop is implemented | `Inkling2LoopTextModel.forward`: a plain Python loop over `self.layers[loop_start:loop_end]`, once without messages and then `loop_num_passes − 1` times with messages. |
| Loop count: config, argument or hard-coded | **Config value read at forward time**: `self.config.loop_num_passes` (from `loop_config.num_passes`). It can be set at load (`text_config={"loop_num_passes": n}`) or changed on the live model's text config. Validation requires n ≥ 1. With n = 1 no message machinery runs. |
| Normalisation at the loop boundary | There is no boundary at which a stream is handed over. The previous pass's two block outputs are each RMS-normalised (no gain) before they are mixed into a message; gates are computed from RMS-normalised inputs; the mixing itself acts on un-normalised layer input and the normalised message. |
| KV cache per pass; can a pass attend to another pass's keys | Each pass has **its own** KV cache and its own short-convolution state for every core layer (`cache.layers` is extended by deep copies; `cache_offset` selects the copy). A pass never attends to keys or values written by another pass. |
| How routing works; recomputed per pass? | Top-k router per layer: logits = W·x in float32, scores = sigmoid(logits), top 8 of 128 by score + a per-expert correction bias, weights = selected scores normalised to sum 1 then × 8. The router input is that layer's MoE input, which differs between passes, so **routing is recomputed on every pass**. |
| Hidden width | 2304. |

## 2. There is no residual stream

The model uses block attention residuals (Kimi Team, arXiv 2603.15031). Instead of one accumulating stream:

- Within a block, the layers' attention and MoE outputs are summed into a running **partial block state**, starting from
  zero at the block's first layer.
- When a block completes, its sum is appended to a list of **block states**. Block state 0 is the RMS-normalised token
  embedding.
- Every sublayer builds its own input by attending over the available sources — all completed block states plus the
  current partial block state — with a learned query that is the same at every position:

  `x = Σ_j α_j · n(v_j)`, `α_j = softmax_j( q · n(v_j) / √d )`, `n(v) = v / RMS(v)`

  Sliding-window layers use one query for the attention sublayer; full-attention layers use three (separate inputs for
  query, key and value projections); every MoE sublayer has one; the final readout has one. Layer 0 reads the embedding
  directly. Goodfire counts 56 of these "depth-wise readers".

Consequences: a layer input is a convex combination of unit-RMS vectors, so its scale carries no information; what the
model can communicate between blocks is the *direction* of each block sum and, through the query dot products, *which*
block a reader chooses.

Notation used in the rest of the project:

| Symbol | Meaning | Goodfire |
|---|---|---|
| `b0` | normalised token embedding | v_0 |
| `b1` | sum of the outputs of layers 0–5 | v_1 |
| `b2[k]` | sum of the outputs of layers 6–11 in pass k | v_2^[k] |
| `b3[k]` | sum of the outputs of layers 12–17 in pass k | v_3^[k] |
| `b4` | sum of the outputs of layers 18–23 | v_4 |

## 3. What a pass is

```
b1                = Prelude(b0)
(b2[1], b3[1])    = Core(b0, b1)                               # pass 1: no message, gates not evaluated
(b2[k], b3[k])    = Core(b0, b1; M(b2[k-1], b3[k-1]))          # passes k = 2..n
logits            = softcap30( W_U · RMSNorm( Readout(b0, b1, b2[n], b3[n], b4) ) ),  b4 = Coda(b0, b1, b2[n], b3[n])
```

Three facts follow directly from the code and change how the brief's questions have to be posed:

1. **Every pass restarts.** At the top of each pass after the first, the running state is reset to the prelude output and
   the block-state list is reset to `[b0]`. Nothing computed inside pass k−1 is on the direct path of pass k.
2. **The only thing that crosses from pass k−1 to pass k is the pair `(b2[k−1], b3[k−1])`,** read at the same token
   position. It reaches pass k as *messages*: for each of the 12 core layers and each of four inputs (query, key, value,
   MoE), a learned query attends over the two normalised vectors:

   `m = β_2 · n(b2[k−1]) + β_3 · n(b3[k−1])`, `(β_2, β_3) = softmax( u · n(b2[k−1]) / √d , u · n(b3[k−1]) / √d )`

   That is 48 "cross-loop readers" `u`. Each message is a convex combination of the same two unit-RMS vectors; the 48
   messages differ only in their mixing weight β.
3. **A learned gate merges each message into the layer input** (TM: "gate"; Goodfire: "keep" κ and "gain" γ):

   `z = P · [ n(x) ; n(m) ]` (P is 64 × 4608), `κ = 1 − tanh(F z)`, `γ = tanh(G z)` (F, G are 2304 × 64),
   `x' = κ ⊙ x + γ ⊙ m`

   κ ∈ (0, 2) per coordinate, γ ∈ (−1, 1) per coordinate, both controlled through a rank-64 bottleneck that sees the
   current input and the message. In both layer types the query, key and value inputs are gated separately, each with
   its own message and its own gate; sliding-window layers start the three from one shared depth-wise read,
   full-attention layers from three separate reads. The MoE input is gated after its own depth-wise read, so the message
   also influences expert routing. That makes 4 gates × 12 core layers = 48 gates, one per cross-loop reader.

After the last pass, the coda and the final readout read `b2[n]` and `b3[n]` directly as ordinary block states.

### The recurrence, stated as a dynamical system

Per token position the cross-pass state is `s_k = (b2[k], b3[k]) ∈ R^(2×2304)`. Over a sequence of T tokens it is
`S_k ∈ R^(T×2×2304)`, and

`S_1 = G_0(b0, b1)`, `S_{k+1} = G(S_k ; b0, b1)` for k ≥ 1.

- `G` is weight-tied and, for a fixed prompt, autonomous: this is the map whose fixed points, cycles and Jacobian the
  project is about. Its Jacobian `∂S_{k+1}/∂S_k` is 4608-dimensional per position.
- `G_0` is **not** `G` with a zero message. With a zero message the gates still act on the layer input (κ depends on
  n(x)); in pass 1 they are skipped entirely. Pass 1 is therefore structurally distinguishable from every later pass,
  before any learned pass counter is considered.
- Passes 2, 3, … are structurally identical. If the model behaves differently in pass 3 than in pass 2 (Goodfire's
  coordinate-2027 result says it does), the difference has to be carried by `S_k`.
- Corollary: a pass given the state of pass j is an exact repeat of pass j+1. In particular, handing pass 3 the
  state `S_1` yields exactly the two-pass model's output. This is checked on a tiny model of the real architecture
  in `tests/test_inkling_interventions.py`, so whole-state "replay" carries no information beyond a run at a
  lower pass count; only partial (subspace) swaps do.
- Positions interact inside a pass through ordinary causal attention and the short causal convolutions. Because caches
  are per pass, position t in pass k+1 attends to other positions' pass-(k+1) keys and values, which themselves depend on
  those positions' messages from pass k. So the full-sequence map couples positions; a per-position map with other
  positions frozen is an approximation that must be labelled as such.

## 4. Other components that matter for interventions

- **Attention.** Per-head learned scale and L2 clip on queries and keys (threshold 22.63), values RMS-normalised,
  content-dependent relative-position bias over the last 1024 positions, a per-token learned attention *sink* (one extra
  logit that absorbs probability mass), and an output projection gated by a sigmoid of the layer input. Full-attention
  layers add dynamic key/value convolutions and a logarithmic length scaling beyond 8192 tokens. Only the eager attention
  path is supported (`_supports_sdpa = False`, no flash attention), because of the sinks.
- **Short causal convolutions.** A depthwise causal convolution of kernel 4 follows every attention and every MoE
  sublayer (and sits inside key and value projections). Information therefore moves between adjacent positions outside
  attention. Each pass has its own convolution state when caching.
- **Experts.** `out = down( softcap4(g)·sigmoid(g) · softcap25(u) )` with `[g; u] = gate_up(x)`; expert outputs are
  accumulated in float32.
- **Output head.** Depth-wise readout → RMSNorm with gain → untied unembedding (2304 → 200,058) → `30·tanh(logits/30)`.
- **Precision inside the forward.** Normalisations, routers, convolutions, depth-wise readers, message readers and gate
  output projections are kept in float32 even when the rest runs in bf16 (`_keep_in_fp32_modules_strict`).

## 5. Capture and intervention points (design, not yet built)

Built-in recording (`_can_record_outputs`) already exposes, without hooks:

- `output_hidden_states=True` → the output of every decoder-layer visit, 48 at three passes
  (`total_num_hidden_layers`). A layer's output is the partial block state after that layer, so `b2[k]` is the output of
  the layer-11 visit in pass k and `b3[k]` is the output of the layer-17 visit in pass k. `b1` is the layer-5 output.
- `output_router_logits` → router logits for every router call, i.e. per layer visit, per pass.
- `output_attentions` → sequence attention weights per visit.

How the recorded tuples are ordered across passes has to be confirmed empirically (pass-major is the natural reading).

Not exposed, so hooks are required:

| Quantity | Where |
|---|---|
| message mixing weights β (48 readers × passes) | inside `Inkling2LoopMessageAttentionResidual.forward` (`model.message_input`); recompute from its inputs and `query`, or hook the attention interface |
| gate values κ, γ (48 gates × passes) | inside each `Inkling2LoopMessageGate.forward`; recompute from its two inputs |
| depth-wise mixing weights α | inside each `Inkling2LoopBlockAttentionResidual.forward` |
| selected expert indices | `Inkling2LoopTopKRouter.forward` returns them; only logits are recorded by default |

The clean intervention point for everything "between passes" is the call
`self.message_input(previous_block_states, previous_hidden_states, loop_layer_idx)`: its first two arguments are exactly
`b2[k−1]` and `b3[k−1]`. A forward pre-hook on `message_input` that edits those arguments changes what pass k reads
without touching anything pass k−1 computed. Options this gives:

- ablate a subspace of the state as read by the next pass (mean or resample ablation);
- swap in another prompt's state (the swap test);
- feed pass k the state from pass k−2 or pass 1 (to test for a pass counter);
- replace the state by a fixed point estimate.

For the final pass, `b2[n]` and `b3[n]` are *also* read directly by the coda and the readout, so "ablate after the last
pass" means editing the block-state list seen by layers 18–23 and by `final_input`.

Forcing routing: wrap `Inkling2LoopTopKRouter.forward` to return recorded indices (recomputing weights from the current
scores at those indices) for the "reuse pass-1 experts" test.

## 6. Loading, precision and memory

- The checkpoint stores expert weights packed: NVFP4 as two 4-bit E2M1 codes per byte with one FP8 scale per 16 values
  and a per-expert factor `amax / outer_scale_denominator`; MXFP8 as FP8 values with one power-of-two scale per 32
  values. E2M1 code values are {0, 0.5, 1, 1.5, 2, 3, 4, 6} and their negatives.
- transformers v5.24.1 **de-quantises every expert tensor at load** to the parameter dtype
  (`Inkling2LoopDequantizeExperts`, described in the source as "temporary ... until these formats can be loaded
  quantized"). Consequences:
  - no Blackwell GPU, CUDA kernel or `modelopt` package is needed; the model becomes ordinary dense tensors and runs on
    any device, including CPU;
  - memory is about **53 GB in bf16** (26.4B × 2 bytes) or about 106 GB in float32 — not the 20 GB / "32 GB or more"
    quoted for native runtimes;
  - casting to bf16 rounds each de-quantised weight to 8 significant bits. The values NVFP4 encodes are products of a
    2-significant-bit code, a 4-significant-bit FP8 scale and a float32 per-expert factor, so bf16 does not represent
    them exactly; float32 does to within 2⁻²⁴. Whether Thinking Machines' own kernels apply the per-expert factor in a
    way that makes bf16 exact is unknown.
- `_no_split_modules` keeps each decoder layer on one device; a layer is about 2.1 GB in bf16, so multi-GPU placement by
  `device_map="auto"` works at layer granularity.
- A lazy loader that keeps experts packed and de-quantises only the experts a forward actually selects would cut the
  footprint to about 20 GB plus transients and would give exact float32 expert weights. It does not exist yet; see
  `compute.md` and decision D4.

## 7. Differences between the two checkpoints

Same architecture, same shapes, same parameter count, same tokenizer. `loop_config.is_varloop` is `false` for Inkling 2
Mini and `true` for the research model, but transformers v5.24.1 does not read that field: both run with whatever
`loop_num_passes` says. The research model's config additionally has `tool_call_author_name_mode: "independent"`.

| | Inkling 2 Mini | TML-d24-varloop-research |
|---|---|---|
| Pass counts seen in training | 3 only (after looping was introduced) | 1–5 in ratio 1:2:6:2:1 during the rest of midtraining, then post-trained at 3 |
| In-distribution pass counts | 3 | 3 fully; 1, 2, 4, 5 with less exposure; nothing above 5 |
| Later training | SFT + RL as shipped | different later stages; TM cautions against direct comparison |
| Intended use | production | research artifact, open weights only |

For this project that means: loop-count sweeps on the research model are in-distribution for 1–5 passes and
extrapolation above 5; any pass count other than 3 on Inkling 2 Mini is extrapolation.

## 8. What this does to the brief's working assumptions

- Section 2 says that in a weight-tied loop "every pass reads the whole state with the same weights" and that memory
  "cannot be an address that some passes leave alone". In this architecture the state of earlier passes is **not** on
  the main path at all: pass-1 and pass-2 outputs are read *only* through the message channel. They are, by
  construction, written by the loop, read by the next pass, and not read by the output layers — the brief's
  scratch-subspace conditions 1, 2 and 4 hold for the whole of `S_1` and `S_2` trivially. The open question is what the
  gates actually let through and whether it is stored or recomputed.
- Phase 5 item 3 ("explicit carry: a gated residual between passes") describes something the shipped model already has.
- Section 5 defines `h_k` as the residual stream at the loop boundary, with `h_0` entering the first pass. Here every
  pass is entered by the same `(b0, b1)`, and the natural state is `S_k`. `S_k` exists only for k ≥ 1, so at the shipped
  count there are three states and two steps — too few to classify a trajectory. Trajectory classification needs the
  research model at higher pass counts.
- The dynamical-systems framing survives intact for `G`: fixed points, cycles and the Jacobian spectrum of
  `S_{k+1} = G(S_k)` are well defined, and the map is properly weight-tied from pass 2 onward.

A proposed restatement of sections 2, 5 and 6 for this architecture is in `plan_revision_proposal.md`. The brief itself
has not been edited.
