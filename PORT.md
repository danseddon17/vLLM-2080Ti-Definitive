# PORT.md — Our fork of vLLM 2080 Ti Definitive Edition (SM75 push all-reduce)

This is a fork of **[weicj/vLLM-2080Ti-Definitive](https://github.com/weicj/vLLM-2080Ti-Definitive)**
(v0.3.5-post7, branch `0.3.x`, upstream vLLM **v0.34.0**) carrying our validated
**push (LL16p) topology-aware custom all-reduce** for 4× NVLink-capable SM75 GPUs on
dual-socket PCIe+NVLink boards (validated on RTX 2080 Ti 22 GB; TITAN RTX and Quadro RTX
6000/8000 also have NVLink). The push collective requires NVLink pairs, so NVLink-less SM75
cards such as Tesla T10 and T4 cannot use it.

## Attribution (required)

Built on and fully credited to:
- **Upstream vLLM** (Apache-2.0) — https://github.com/vllm-project/vllm (base v0.34.0, commit `62d4bc3c7e`).
- **vLLM 2080 Ti Definitive Edition** by **github.com/weicj** (Apache-2.0 AND MIT) — the SM75 patch-overlay fork this derives from.
- **FlashQLA**, **Humming kernels** (Inkling, `humming_kernels`), **flash-linear-attention**, and the other upstream/community components retained under their own licenses (see `licenses/`).
- Our additions: the **push LL16p** and **hier** custom all-reduce kernels + the split-KV draft-attention knob (this fork).

Do not remove upstream license/copyright notices, benchmark provenance, or project
identity. This is a derivative of weicj's project; it is not upstream vLLM behavior.

## What we add

### Patch 0018 — push (LL16p) custom all-reduce (the value-add)
A 2+2-island TP4 all-reduce (NVLink pair {0↔3, 1↔2} + same-socket PCIe pair
{0↔1, 2↔3}) using NCCL-LL-style **fused data+flag 16-byte posted writes** ("push"):
NVLink reduce-scatter → posted PCIe write-push of each reduced half into the peer's
local inbox → local poll/reduce → NVLink all-gather. **Zero system fences, zero
remote reads/atomics**; cross-socket SYS diagonals (0↔2, 1↔3) are never touched.
fp16/bf16 (bf16 accumulated in fp32), CUDA-graph-replay-safe (device-side generation
counters, parity slots), bounded-escape fault detection (`push_status` op).
Selected with `VLLM_CUSTOM_ALLREDUCE_ALGO=push` (`hier` = reference two-stage kernel).

**Opt-in by design (default preserves upstream behavior):** push is OFF unless
explicitly requested. With `VLLM_CUSTOM_ALLREDUCE_ALGO` unset, `force_push` is false
and the kernel falls through to upstream vLLM's standard all-reduce dispatch — nothing
changes for users who don't opt in. Valid values: `1stage`/`oneshot`, `2stage`/`twoshot`,
`hier`, `push` (an invalid value raises a clear error). Enabling `push` additionally
requires world_size 4 with a verified 2+2 NVLink/PCIe topology (otherwise a clear
runtime error) and fp16/bf16 (fp32 falls back to NCCL). It is not a forced replacement.

**Why it wins:** PCIe reads are non-posted round-trips; posted write-push + local
polling avoids them, and eliminating `__threadfence_system()` (4–8 µs each on TU102)
via data+flag fusion cuts the collective from ~24.5 µs (NCCL) to ~11.6 µs.

**Measured (4× 2080 Ti 22 GB TP4, Qwen3.8-27B NVFP4, DFlash2 n=7, fp8 KV, 280 W, unlocked):**
| Metric | Fork baseline (fi_pcie AR) | + push (0018) | Gain |
|---|---|---|---|
| Filler decode 4K/128 | 204.7 tok/s | **313.2 tok/s** | **+53.0%** |
| Realistic decode (12 prompts) | 121.9 tok/s | **191.2 tok/s** | **+56.9%** |
| Realistic acceptance (draft/cycle) | 3.606 | 3.558 | preserved (±0.1 gate) |
| Filler acceptance | 8.0 / rate 1.0 | 8.0 / rate 1.0 | identical |

Same-image/same-session control reproduces the baseline within 1.4% → gain
attributable to the push swap. Correctness 11/11 (eager fp16/bf16, 250 graph replays
× 8 ops, cross-rank bitwise, mixed base/aux). LL16 16-byte single-TLP atomicity
re-audited on the v0.34 toolchain: torn=0 over ~10¹¹ samples (positive control caught
6.9×10¹⁰ deliberate tears). Zero Xid.

**Required env:** `VLLM_CUSTOM_ALLREDUCE_ALGO=push`, `CUSTOM_ALL_REDUCE_MODE=auto`,
**`VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=0`** (v0.34 dispatches fi_pcie *before*
custom AR; without this, push is intercepted), `GPU_UTIL=0.94` (0.96 OOMs the Humming
MoE prefill on the 262K profile).

### Patch 0019 — split-KV 3D draft-attention knob (default OFF, inert at n=7)
Extends v0.34's `MAX_3D_QUERY_LEN=8` 3D allowance to q 9..16 (n=8..15 spec blocks)
with all v0.34 safety guards + a short-query warp override. **At the validated n=7
(q=8) config this is inert** — v0.34 already dispatches 3D by default. Kept only as
an n>7 experiment knob; do not enable for n>7 serving without the full
acceptance-cliff battery.

### Not ported — fused mamba block-table gather
v0.34 already ships `_mamba_align_block_table_kernel` (a hardened superset of our
0.2.x N8 fusion: int64 strides, alignment guards, stride_1, CPU fallback). Porting
ours would regress; see `0020-sm75-mamba-bt-gather.NOT-PORTED.md`.

> **Note:** both of our 0.2.x "N8" latency levers (split-KV draft attention + mamba
> gather) were independently upstreamed in vLLM v0.34.0. The push all-reduce (0018)
> is the unique value-add of this fork.

## Companion: Turing tensor-core unlock (host-level, optional)

See [`docs/turing-unlock-sm75.md`](docs/turing-unlock-sm75.md). A boot-time module
releases NVIDIA's half-rate limiter on the FP16-FP32-accum tensor path (rate-only,
bit-identical). Gives **prefill/TTFT +7–16%** (decode ~0%, memory-bound). Requires the
ACPI/DSDT MMIOH override on dual-socket boards (regeneration-proof initramfs hook).

## Build

The fork is a patch-overlay on `vllm/vllm-openai:v0.34.0`. Our push kernel modifies
`csrc/` (the main `_C` extension), which the fork ships precompiled — so it requires
an extension rebuild:

1. Build the base fork image: `./build.sh` (or pull `ghcr.io/weicj/vllm-2080ti-definitive:v0.3.5-post7`).
2. Rebuild `_C_stable_libtorch.abi3.so` with patch 0018's csrc hunks applied to an
   upstream v0.34.0 checkout (sm75, torch 2.14+cu130, CUDA 13, cutlass v4.7.1):
   `cmake -G Ninja -S csrc -B build -DCMAKE_CUDA_ARCHITECTURES=75 && ninja -C build _C_stable_libtorch`.
3. Derived image (`Dockerfile.push`): FROM the fork image, COPY the rebuilt `.so` over
   site-packages, apply `0018` Python hunks + `0019` (`patch --strip=1 --fuzz=0`),
   `compileall`. Tag `vllm-2080ti:0.3.5-post7-push`.

Reproduce + evidence: `p1/RESULTS.md`, `p2/RESULTS.md`, `p4/RESULTS.md` (validation),
harnesses `p1/{build-ext.sh,Dockerfile.push,push_correctness.py,run_atomicity.sh,launch_p1.sh}`.

## Validation

- **P1** (push port): correctness 11/11, atomicity torn=0, acceptance 3.558, filler +53%. PASS.
- **P2** (N8): both levers upstreamed, no-ops at n=7 (A/B noise, 12/12 byte-identical). PASS.
- **P4** (extended serving): >=120 requests, greedy push-vs-baseline, >=3 restarts
  byte-exact, needle 4K–128K, sustained 10 min, refbench2 1K/4K/32K. See `p4/RESULTS.md`.

## Hardware validated

4× RTX 2080 Ti 22 GB (TU102 SM75), 2× Xeon E5-2697 v2 (dual socket), ASUS Z9PE-D8 WS,
64 GB DDR3-1866, driver 615.71.09 (patched dynbar1, BAR1 32 GiB ×4), kernel 7.0.0-42,
CUDA 13.x, torch 2.14+cu130. NVLink NV2 {0↔3, 1↔2}; PCIe PHB {0↔1, 2↔3}; SYS diagonals
unsafe (never enabled). 280 W ×4 (2nd PSU), turing-unlock permanent.