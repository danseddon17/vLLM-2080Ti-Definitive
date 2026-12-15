# Turing Tensor-Core Unlock on SM75 (RTX 2080 Ti / T10 / T40 / T4 / TITAN RTX / Quadro RTX)

Optional host-level boot module that releases NVIDIA's driver-imposed **half-rate
limiter on the FP16-input / FP32-accumulate tensor-core HMMA path** on GeForce
Turing (SM75). It is a **rate-only** change — bit-identical numerics — and gives a
**prefill / TTFT** speedup. It does **not** speed up memory-bound single-stream
decode. This document explains what it does, the measured gains, the critical
ACPI/DSDT dependency on dual-socket boards, setup, and rollback.

> Status: validated on 4× RTX 2080 Ti 22 GB (TU102), dual Xeon E5-2697 v2,
> driver 615.71.09 (patched dynbar1), kernel 7.0.0-42, CUDA 13.x. Companion to the
> vLLM 2080 Ti Definitive Edition SM75 runtime.

## 1. What it does

NVIDIA throttles the GeForce Turing **FP16-in / FP32-accum** HMMA issue rate to
half (FP16-in / FP16-accum is already full rate). The unlock is a boot-time kernel
module (`turing_unlock`) that, **before `nvidia` binds**, writes the tensor-pipe
speed selectors **SS0 = 0x88888888, SS1 = 0x8** through the NVIDIA-signed
ACR/Booter firmware (pinned **610.43.03**), releasing the limiter. On success the
kernel log prints `TU102 FEAT UNLOCKED` and
`unlock result: ss0=0x88888888 ss1=0x8 readout=0x0`.

It adds **no** SMs, cores, tensor cores, or VRAM. It only restores the
FP16-FP32-accum HMMA to full rate. Because the datapath, accumulation precision,
and K-order are unchanged, **output is bit-identical** (verified: 12 cuBLAS GEMM
hashes identical locked vs unlocked). This is why it is safe for speculative
decoding (see §5).

## 2. Measured gains (4× 2080 Ti 22 GB TP4, 280 W, vLLM serving)

Raw cuBLAS FP16-in/F32-acc GEMM: **1.66–1.71×** (8192³ 63→106 TFLOPS;
2048×5120×5120 prefill-chunk 59.2→102.7 = 1.74×). M=8 decode shape: **1.00×**.

| Workload | Decode | Prefill | TTFT |
|---|---|---|---|
| NVFP4 W4A16 (Marlin) | ~0% (300.3→301.4) | **+7–10%** (1654→1778 @4K) | −7–9% |
| BF16 W16A16 (native fp16) | +0.5% (171.6→172.4) | **+13.6–15.8%** (1730→1966 @4K) | −12–13.6% |

**Why decode ≈ 0%:** single-stream decode (M=8 with spec) is **memory-bound**
(arithmetic intensity ≈32 FLOP/byte ≪ ridge ≈87; the weight-streaming GEMM sits at
84–86% of effective DRAM peak). Faster tensor cores cannot shorten a
bandwidth-bound kernel. **Why prefill is modest:** Amdahl — the GEMM is only ~19%
of NVFP4 prefill wall time (rest is INT4→FP16 dequant, attention, fp8-KV writes,
chunking) and ~40–45% of BF16 prefill (no dequant). BF16-unlocked prefill overtakes
NVFP4-unlocked because more of its prefill is unlockable GEMM. This matches
published results: raw GEMM ~2×, compute-bound FP16 training/large-batch ~1.4–1.5×,
**quantized LLM inference ~0–7%**.

## 3. CRITICAL: the ACPI/DSDT dependency on dual-socket boards

On a dual-socket board (e.g. ASUS Z9PE-D8 WS, GPUs 0/1 on socket 0, 2/3 on socket 1),
the production initramfs must carry a **patched ACPI DSDT override** that splits the
dual-socket MMIOH into **disjoint per-socket windows**. Without it, both root buses
re-declare the identical 8 TiB window, the dynamic-BAR1 P2P driver refuses socket-1
BAR1 resize (`fits no host bridge window`), GPU2/3 BAR1 stays at 256 MiB, and you get
a flood of `dynBar1P2PLogRefusal: BAR1 is smaller than VRAM` → broken P2P → TP4
serving dies silently at startup.

**The unlock test initrd must carry EVERY override the production initrd carries,
not just the new module.** `pci=realloc` cannot fix this (it cannot change
host-bridge `_CRS`). Diagnose by comparing `pci_bus 0000:00/80: root bus resource
[mem 0x38...]` lines between boots.

**Make the DSDT override regeneration-proof** with an initramfs-tools hook
(`/etc/initramfs-tools/hooks/acpi-dsdt-override`) that prepends the canonical
`kernel/firmware/acpi/DSDT.aml` as an uncompressed early-cpio to **every** initrd via
`prepend_earlyinitramfs`, validating signature/length/checksum and the 8 patched
QWord `_CRS` constants, and **failing the build loudly** if the override is missing.
Otherwise `update-initramfs -u` (e.g. on a kernel update) silently drops it and
re-breaks socket-1. Verified: after `update-initramfs -u`, DSDT.aml + turing_unlock.ko
+ all 6 firmware blobs survive.

## 4. Setup

1. Firmware: pin the NVIDIA-signed ACR/Booter blobs from `nvidia-utils-610.43.03`
   (`gsp_tu10x.bin`, `gsp_boot.bin`, `gsp_boot_desc.bin`, `booter_load.bin`,
   `sec2_bl.bin`, + v67). Verify SHA-256 against the pin (Arch archive
   `nvidia-utils-610.43.03-1-x86_64.pkg.tar.zst` is a known-good source).
2. Build the `turing_unlock` DKMS module (writes SS0/SS1 before nvidia binds).
3. Add `turing_unlock` to `/etc/initramfs-tools/modules`; install the DSDT hook (§3).
4. Regenerate the initrd; verify with `lsinitramfs` that it contains
   `kernel/firmware/acpi/DSDT.aml`, `turing_unlock.ko`, and the 6 firmware blobs.
5. Add `turing_unlock.targets=all panic=10` to the production kernel cmdline
   (`/etc/grub.d/45_*`), `update-grub`, reboot.
6. Verify live: `uptime -s`, `/proc/cmdline` (targets=all present),
   `lsmod | grep turing_unlock`, **4× `TU102 FEAT UNLOCKED`**, BAR1 32768 MiB on all
   4 (`nvidia-smi -q -i N | grep -A1 BAR1`), **0 `dynBar1P2PLogRefusal`**, P2P audit
   12/12 pairs byte-identical to locked. Re-apply the power cap after every reboot
   (reboot resets to factory).

## 5. Numerics safety & speculative decoding

The unlock is **rate-only / bit-identical**, so it preserves DFlash2 speculative
acceptance exactly (BF16 realistic acceptance 3.4704 bit-identical locked vs
unlocked). This matters because of the **acceptance cliff**: a *systematic*
decode-numerics bias (even ≤1 fp16 ulp, same direction every op/layer) accumulates
coherently through the deep stack and chaotically shifts decode logits, collapsing
realistic spec acceptance (e.g. 3.5→2.1 tokens/cycle, −28% tok/s). Random-order
diffs of similar magnitude do not. **Do not** substitute FP16-accumulate (already
full rate on Turing) to "go faster" — it changes numerics and risks the cliff. The
unlock is the safe option precisely because it restores FP16-**FP32**-accum to full
rate without changing numerics.

## 6. Power & thermal

Full-rate tensor cores draw more power under heavy prefill. On the validated box
(2nd PSU, 280 W caps ×4) sustained TP4 prefill peaked **294.7 W transient / 86 °C**,
no PSU trip, Xid 0. **Run a sustained prefill-heavy TP4 load test at your power limit
and watch for PSU trips / Xid / temps before adopting.** Decode is memory-bound so
higher power gives only ~+1% decode; prefill (compute-bound) benefits more.

## 7. Rollback

Remove `turing_unlock.targets=all` from the production cmdline + `update-grub` +
reboot → locked (the DSDT override stays, harmless). Full removal:
`turing-unlock-rollback.sh` (removes the module + hook + firmware). A one-shot GRUB
test entry (`46_turingtest`) allows attended A/B without changing the default.

## 8. Caveats

- GeForce `nvidia-smi -r` (GPU reset) is "Not Supported"; a fault requires a reboot.
- The unlock requires a reboot to take effect (boot-time module).
- Verify boot identity LIVE before trusting an "unlocked" premise — a one-shot test
  entry falls back to the default after any crash/reboot; BAR1 size or driver version
  alone are NOT unlock evidence.
- A silent hard death on an experimental boot (journal ends mid-line, no
  Xid/MCE/panic) is a STOP-and-report event, not a retry.

---
*Evidence: ~/gpu-validation-202612/{turing-unlock,turing-unlock-fix,turing-unlock-adopt,bf16-unlock}/RESULTS.md,
LOG.md, TECHNICAL-BRIEF-UNLOCK-GAINS.md. Module source ~/turing-unlock-src/.*