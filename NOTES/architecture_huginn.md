# Architecture note — Huginn-0125

> **Status on 2026-12-05.** Written on 2026-11-24 and kept as written. The cost estimates at the end of the note
> were replaced by measured timings when Phase 2 ran (`NOTES/compute.md`, `results/phase2/SUMMARY.md`).

Source read in full on 2026-11-24, as text, without executing it: `raven_modeling_minimal.py` (1,903 lines) and
`raven_config_minimal.py` (99 lines) from `tomg-group-umd/huginn-0125` at revision
`bb6621b65e90b6a4b9b29ef88dc83866d450470c`, plus `config.json`, `generation_config.json` and the model card at the same
revision. Paper-level facts come from the full-text digest in `research_notes/huginn_paper_2502.05171.md`.

## 1. Security review (required before `trust_remote_code=True`)

Both Python files were read line by line and scanned for process, network, filesystem, dynamic-code and deserialisation
calls.

- Imports: `torch`, `math`, `dataclasses`, `typing`, `functools`, and `transformers` (`PreTrainedModel`,
  `GenerationMixin`, `GenerationConfig`, cache classes, `ModelOutput`, `GenerateDecoderOnlyOutput`, and the `Auto*`
  classes for registration). Nothing else.
- No `subprocess`, `os.system`, `socket`, `urllib`/`requests`, `open(...)`, `pickle`, `torch.load`, `eval`, `exec`,
  `importlib`, `ctypes`, environment access or base64 handling. The only URL is inside a comment.
- Side effects at import: registers `RavenConfig` and `RavenForCausalLM` with the `Auto*` classes. No downloads.
- Weights are `.safetensors` (no pickle).

Conclusion: the code is an ordinary PyTorch model definition. It is acceptable to load it with `trust_remote_code=True`
**provided the revision is pinned to the hash above** so that the code that runs is the code that was read. The remote
code is not re-fetched if the files are loaded from a local snapshot of that revision, which is how the harness will
load it.

Compatibility caution, not a security matter: the code was written against transformers 4.44–4.53 (`DynamicCache`
subclassing, `StaticCache`, `GenerateDecoderOnlyOutput`) and uses `torch.nn.attention.flex_attention` (PyTorch ≥ 2.5).
It should be run in its own environment with transformers pinned to 4.53.x rather than the 5.24 environment Inkling
needs. The analysis path below avoids the cache and `generate` entirely.

## 2. Answers to the questions in Phase 0 step 4

| Question | Answer |
|---|---|
| Exact layer counts and which repeat | 8 blocks: 2 prelude, 4 recurrent ("core"), 2 coda. Only the 4 core blocks repeat. Effective depth 2 + 4r + 2. |
| Where the loop is implemented | `RavenForCausalLM.iterate_forward`, calling `core_block_forward` once per step. |
| Loop count: config, argument or hard-coded | **Argument**: `forward(..., num_steps=r)`. `num_steps=None` in eval mode uses `config.mean_recurrence` = 32. A pair `(n_no_grad, n_grad)` is also accepted. `generate(..., num_steps=r)` passes it through. |
| Normalisation at the loop boundary | Every block ends in an RMSNorm with learned gain (`norm_4`), so the state leaving each recurrence is already normalised. `ln_f` is applied to the final state before the coda and again after it. |
| KV cache per pass; cross-pass attention | With the default `HuginnDynamicCache` (`lookup_strategy="full"`) every block application has its own cache slot, indexed by a running block counter, so a token at recurrence i attends to other tokens' keys from recurrence i only. Other lookup strategies deliberately share or reuse slots. In a full-sequence forward without a cache there is no cross-step attention at all. |
| Routing | Not applicable: dense gated MLP, no experts. |
| Hidden width | 5280; 55 heads of dimension 96; MLP intermediate width 17,920; vocabulary 65,536; context 4096. |

## 3. The forward pass

```
e   = Prelude( wte(tokens) · √5280 )                     # 2 blocks; fixed for the whole recurrence
x_0 ~ truncated normal, std √(2/5) ≈ 0.632, cut at 3σ    # fresh on every forward unless input_states is given
x_k = Core( Adapter( [x_{k-1} ; e] ) )                   # Adapter: Linear(2·5280 → 5280), no bias; Core: 4 blocks
out = lm_head( ln_f( Coda( ln_f(x_r) ) ) )               # lm_head tied to wte
```

Block ("SandwichBlock"): `y = norm_2(attn(norm_1(x)) + x)`, then `out = norm_4(mlp(norm_3(y)) + y)`. Attention is
standard causal attention with RoPE (base 50,000) and a learned query/key bias; the MLP is SiLU-gated.

Loop state: `h_k := x_k`, the raw output of the fourth core block after recurrence k, shape positions × 5280. This is
exactly the brief's section 5 object, and `h_0` is the random initial state.

The pass map is `X_k = F(X_{k−1}; E)` over the whole sequence: weight-tied, autonomous for a fixed prompt, with the
prelude output re-injected through the adapter on every pass. The brief's dynamical picture applies to Huginn without
modification. The core block receives no step index.

## 4. Things the harness must get right

1. **Random initial state.** `initialize_state` draws new noise on every call. For reproducible and comparable runs,
   construct `x_0` explicitly from a seeded generator and pass it as `input_states`. This is also the entry point for
   path-independence checks (several `x_0` for the same prompt).
2. **`latent_states` is not `h_k`.** The `forward` output field `latent_states` is `ln_f(x_r)`, a normalised copy of the
   last state only. Per-step states must be collected by driving the recurrence step by step.
3. **Step-by-step driver.** `embed_inputs(input_ids)` returns `e`; `core_block_forward(x, e, freqs_cis, mask, cache,
   block_idx, step)` performs one recurrence; `iterate_one_step` wraps it but is decorated `@torch.no_grad()`.
4. **Gradients and JVPs.** `iterate_forward` runs its first `num_steps` iterations under `torch.no_grad()` unless the
   count is passed as `(0, r)`. Jacobian products must call `core_block_forward` directly (or pass `(0, r)`); otherwise
   every Jacobian through the loop is exactly zero. Gradient checkpointing must stay off. (The same trap is documented
   in arXiv 2609.01924, appendix G.)
5. **Coda lens.** `predict_from_latents(x)` applies `ln_f`, the coda, `ln_f` again and the head. It must be given the
   raw state `x_k`, not the already-normalised `latent_states`.
6. **Logit lens.** `lm_head(ln_f(x_k))`, as in arXiv 2507.02199.
7. **Test-time noise.** `config.test_time_noise` is 0 by default; `_maybe_inject_noise` is then a no-op. Leave it at 0.
8. **Precision.** Weights are stored in float32 (14.6 GB). Run in float32 on CPU; no bf16 needed.

## 5. Built-in exit criteria (useful as reference thresholds)

The code ships per-step exit evaluators with default thresholds: relative latent change
`‖x_k − x_{k−1}‖ / ‖x_k‖ < 0.03` (mean over positions), KL between successive output distributions `< 1e-3` (the card's
example uses `5e-4`), entropy change `< 1e-3`, cosine distance `< 1e-3`, and argmax stable for 5 steps. These are the
authors' own notions of "converged" and are worth reporting next to whatever thresholds Phase 1 sets.

## 6. Training facts relevant to interpreting sweeps

- Recurrence count per training step: `r ~ Poisson(Λ) + 1` with `Λ` log-normal (mean 32, σ = 0.5); no cap in the code.
  Backpropagation through the last 8 iterations only.
- So step counts well above 32 were seen in training, with rapidly decreasing frequency. Sweeps to 64 are comfortably
  in-distribution; 128 and above are in the far tail; 256 and 512 should be treated as extrapolation.
- Card: improvement "up to around `num_steps=64`. Beyond that, more steps generally do not hurt".
- Eight intermediate recurrent checkpoints are public (`tomg-group-umd/step-000XXXXX-recurrence_full_512_0`).

## 7. Memory and speed on the local machine

- 3.9B float32 elements, 14.6 GB on disk and in RAM; fits in 48 GB of system RAM, not in the 4 GB GPU.
- One recurrence is four blocks of about 395M parameters each, so roughly 3.2 GFLOP per token per recurrence; a 32-step
  forward costs on the order of 100 GFLOP per token. Expect seconds per short prompt on the i5-13500 and minutes for the
  512-step end of the sweep. These are estimates, to be replaced by timings from the first run.
