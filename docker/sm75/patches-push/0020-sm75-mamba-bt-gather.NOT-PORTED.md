# 0020-sm75-mamba-bt-gather — NOT PORTED (upstreamed in v0.34)

The N8 fused Triton mamba block-table gather (0.2.x `VLLM_N8_MAMBA_BT=1`,
7 integer torch ops -> 1 Triton launch, bitwise-exact, ~2.4% worker CPU)
is **already implemented upstream in vLLM v0.34.0** as
`_mamba_align_block_table_kernel` + the CUDA branch of
`mamba_get_block_table_tensor` in `vllm/v1/attention/backends/utils.py`
(present in the v0.3.5-post7 fork's installed site-packages; no fork patch
touches it). It is a hardened SUPERSET of the N8 kernel:

- `block_table_stride_0: tl.int64` — no i32 wrap at 2^31 row elements
  (N8 kernel computes `row * bt_stride0` in i32).
- `do_not_specialize_on_alignment` on all three pointers — no mid-step
  JIT variant on offset views (25-28 ms cold compile hazard).
- explicit `block_table_stride_1` — correct for non-contiguous views
  (N8 kernel assumes column stride 1 — its load has no stride_1 term;
  upstream passes a stride-2 view bitwise test, verified).
- CPU-tensor fallback to the torch expression (shared utility contract).
- row-count/device asserts matching the old torch.gather semantics.

Porting the N8 kernel under an env gate would therefore be a regression
risk with zero upside: the 7->1 launch saving (the entire N8 win) is
already in the default path. `VLLM_N8_MAMBA_BT` has no reader in v0.34.

Evidence: p2/RESULTS.md gate 1 (9/9 bitwise vs the 7-op torch reference,
incl. zero-length graph rows, boundaries, int32/int64, non-contiguous,
CPU), p2/out/p2_probe_results.json, p2/probe.py §3. Serving A/B shows
12/12 byte-identical realistic outputs with the knob set vs unset.

Decision: no 0020 patch file. Number reserved so the 0018/0019 sequence
and the P2 task brief remain cross-referenceable.