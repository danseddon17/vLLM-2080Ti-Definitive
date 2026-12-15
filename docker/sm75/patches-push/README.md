# SM75 push all-reduce patch series (this fork's additions)

Applied ON TOP of the base fork image (vllm-2080ti-definitive:v0.3.5-post7, which
already carries patches 0001-0017 + inkling/humming/gguf/flash-next/qwen4 overlays).

- 0018-sm75-push-allreduce.patch : push LL16p custom all-reduce. csrc hunks apply to
  an upstream vLLM v0.34.0 checkout (rebuild _C_stable_libtorch.abi3.so); vllm hunks
  apply to the fork image installed site-packages (patch --strip=1 --fuzz=0).
- 0019-sm75-splitkv-draft-attention.patch : split-KV 3D knob (default OFF, inert n=7).
- 0020-...NOT-PORTED.md : mamba gather intentionally not ported (upstream superset).
- build-ext.sh : rebuild the _C extension (sm75, torch2.14+cu130, CUDA13, cutlass4.7.1).
- Dockerfile.push : FROM fork image, COPY rebuilt .so + apply 0018 python + 0019.

See ../../PORT.md (Build + Validation) and ../../docs/turing-unlock-sm75.md.
Required runtime env: VLLM_CUSTOM_ALLREDUCE_ALGO=push CUSTOM_ALL_REDUCE_MODE=auto
VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=0 GPU_UTIL=0.94.

## Opt-in (default preserves upstream behavior)
Push is OFF unless VLLM_CUSTOM_ALLREDUCE_ALGO=push is set. With the var unset the
kernel falls through to upstream vLLM standard all-reduce (force_push=false). Valid
values: 1stage/oneshot, 2stage/twoshot, hier, push (invalid -> clear error). push
requires world_size 4 + verified 2+2 NVLink/PCIe topology (else clear runtime error)
and fp16/bf16 (fp32 -> NCCL). Not a forced replacement; safe for others to adopt selectively.
