# vLLM 2080 Ti Definitive — Topology-Aware All-Reduce

A performance-focused fork of [weicj/vLLM-2080Ti-Definitive](https://github.com/weicj/vLLM-2080Ti-Definitive), optimising multi-GPU inference on NVIDIA Turing (SM75) hardware.

This fork adds **LL16p**, a topology-aware, push-based custom all-reduce designed to reduce communication latency on four-GPU systems combining NVLink and PCIe, particularly dual-socket workstations and servers.

Based on Definitive `v0.3.5-post7` and upstream vLLM `v0.34.0`. The new collective is opt-in; existing users retain the normal upstream dispatch unless they enable it.

## Performance

![Measured decode throughput: 204.7 to 313.2 tokens/s on synthetic prompts and 121.9 to 191.2 tokens/s on realistic prompts.](docs/assets/ll16p-performance.svg)

| Metric | Definitive baseline | LL16p | Change |
| --- | ---: | ---: | ---: |
| Synthetic decode (4K/128) | 204.7 tok/s | 313.2 tok/s | +53.0% |
| Realistic decode (12 prompts) | 121.9 tok/s | 191.2 tok/s | +56.9% |
| Collective latency (vs NCCL) | ~24.5 µs | ~11.6 µs | −52.7% |
| Realistic speculative acceptance (draft/cycle) | 3.606 | 3.558 | Within validation tolerance (±0.1) |

Decode results use Qwen3.8-27B NVFP4, DFlash2 (n=7), FP8 KV cache, TP4, four RTX 2080 Ti 22 GB cards at 280 W each, and a host with the optional Turing tensor-core unlock. Decode comparisons use the existing Definitive FlashInfer PCIe all-reduce path as the baseline; the collective latency measurement compares against NCCL. The decode A/B runs use the same image and session.

The synthetic workload has perfect speculative acceptance. The realistic-prompt results are more representative of everyday use, but throughput remains model-, prompt-, acceptance- and hardware-dependent.

**Host memory limitation:** These benchmarks were obtained with only four of the ASUS Z9PE-D8 WS motherboard's eight memory channels populated (two per CPU, 64 GB DDR3-1866). Populating all eight channels at the same memory speed could increase theoretical aggregate host memory bandwidth by up to 2× and may reduce host-side bottlenecks, particularly once GPU communication latency has been reduced. Higher inference throughput is possible, but the improvement has not yet been measured and GPU-bound workloads may benefit little. See the [ASUS motherboard manual](https://dlcdnets.asus.com/pub/ASUS/mb/LGA2011/Z9PE-D8-WS/Manual/E12544_Z9PE-D8_WS_UM_V5_WEB.pdf).

## How LL16p works

![Two NVLink pairs span the CPU sockets; each socket's two GPUs exchange reduced data through posted PCIe writes. Cross-socket PCIe diagonals are avoided.](docs/assets/ll16p-topology.svg)

The hierarchical collective uses NVLink reduce-scatter, posted PCIe write-push of reduced data into a peer's local inbox, local polling and reduction, followed by NVLink all-gather. Fusing data and flags into a 16-byte write avoids remote reads, atomics and expensive system-wide fences in the push path.

- Topology-aware TP4 communication using two NVLink pairs and same-socket PCIe connections.
- Supports FP16 and BF16 (FP32 accumulation for BF16).
- CUDA Graph replay support, device-side generation counters and bounded-escape fault detection.
- Validated speculative decoding acceptance within the stated tolerance.
- Correctness and stability testing documented in [PORT.md](PORT.md), including 11/11 correctness checks, zero torn samples in the reported atomicity audit, and zero Xid errors in the reported validation.

## Validated hardware

| Component | Configuration |
| --- | --- |
| GPUs | 4 × RTX 2080 Ti 22 GB (TU102 / SM75) |
| Total VRAM | 88 GB |
| Interconnect | 2 × NVLink pairs; same-socket PCIe 3.0 P2P |
| CPUs | 2 × Intel Xeon E5-2697 v2 |
| Motherboard | ASUS Z9PE-D8 WS |
| Host memory | 64 GB DDR3-1866; 4 of 8 channels populated |
| Tensor parallelism | TP4 |
| Runtime base | Definitive v0.3.5-post7 / vLLM v0.34.0 |

Other SM75 GPUs that have NVLink — such as TITAN RTX and Quadro RTX 6000/8000 — may be able to use the push collective where a compatible four-card 2+2 NVLink/PCIe topology exists; this has not been validated and requires independent testing. The Tesla T10 has no NVLink and therefore cannot use the push collective, which requires NVLink pairs; NVLink-less SM75 cards may still benefit from the fork's other SM75 optimisations on PCIe-only systems. The push collective has been validated only on the four-card RTX 2080 Ti system above.

## Build and launch

Clone the performance branch:

```bash
git clone -b sm75-push-port https://github.com/danseddon17/vLLM-2080Ti-Definitive.git
cd vLLM-2080Ti-Definitive
```

**Important:** The custom CUDA extension must be rebuilt. Pulling the standard Definitive container or building only the base image is not sufficient to enable LL16p. Follow the build notes and requirements in [PORT.md](PORT.md).

Once the patched runtime has been built, the following settings select LL16p:

```bash
export VLLM_CUSTOM_ALLREDUCE_ALGO=push
export CUSTOM_ALL_REDUCE_MODE=auto
export VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=0
```

The push path requires TP4 with the supported 2+2 NVLink/PCIe topology and FP16/BF16. FP32 uses the NCCL fallback. See [PORT.md](PORT.md) for additional configuration, including the benchmark's GPU memory utilisation setting, and for verification notes.

To use the normal upstream all-reduce dispatch, leave `VLLM_CUSTOM_ALLREDUCE_ALGO` unset.

## Documentation

- [Port notes, configuration, build and validation](PORT.md)
- [Optional Turing tensor-core unlock (host-level)](docs/turing-unlock-sm75.md)
- [Original Definitive project and usage documentation](https://github.com/weicj/vLLM-2080Ti-Definitive/tree/0.3.x)
- [Upstream vLLM](https://github.com/vllm-project/vllm)

## Project goals

- Extend the useful life of affordable, high-VRAM Turing GPUs.
- Reduce multi-GPU inference latency and improve real-world decode performance.
- Maintain correctness and stability.
- Make the optimisations reproducible and contribute generally applicable improvements upstream where appropriate.

Independent testing on compatible hardware is welcome.

## Credits and licensing

This work builds on the excellent SM75 runtime, launcher, profiles and model support maintained by [weicj/vLLM-2080Ti-Definitive](https://github.com/weicj/vLLM-2080Ti-Definitive), which in turn builds on [vLLM](https://github.com/vllm-project/vllm).

This fork contributes the LL16p push and hierarchical custom all-reduce kernels, associated experimental patches and hardware validation. The inherited SM75 patches and acceleration components remain credited to their respective authors, including the FlashQLA and other community kernel projects described in [PORT.md](PORT.md).

Original license and copyright notices are retained. See [LICENSE](LICENSE), [licenses/](licenses/) and [PORT.md](PORT.md) for attribution and component-specific terms.
