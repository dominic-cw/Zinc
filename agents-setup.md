# Running Zinc on AMD Strix Halo (Ryzen AI Max, RDNA 3.5 iGPU) with Vulkan

A setup guide for agents and people bringing up Zinc on a Strix Halo machine: an AMD APU
whose integrated Radeon GPU shares system memory (up to ~96 GB assignable to the GPU).
Written for Qwen4-35B-A3B on the Vulkan backend. Paths below are placeholders: substitute
your own.

## What this fork changes for Strix Halo

All of it is in the Vulkan path; other backends are untouched.

- Every layer's routed experts resident in VRAM, and prefill reads them there
  (`src/engine/xpf_res.zig`) instead of streaming them as on an 8 GB discrete card.
- A 4-bit trunk (`ZINC_TRUNK_Q4=2`, q4g32 incl. the lm_head) with `mvn_q4q8` / `mm_q4_h`
  kernels: decode is bandwidth-bound, so fewer bytes per token is the main decode lever.
- Kernels that fit AMD's 32 KB compute shared-memory limit (the stock attention kernels
  need up to 48 KB and fail to launch), f16 cooperative-matrix GEMMs with an exponent-trick
  dequant, two-pass prefill attention, a GPU PLE (n-gram embedding) core, batched expert
  rows for verify and multi-stream rounds.
- Prefill: buffers kept across a prompt's slices, the MTP head's feed run on the GPU.
- Measured slower on AMD's Windows Vulkan driver and so turned off by default: graph
  replay (`ZINC_VK_GRAPHS=1` turns it on) and ping-pong batching when all experts are resident.
- `zn serve --dflash DIR`: the DFlash2 block drafter in the server (one session).

## Prerequisites

- Strix Halo with the GPU memory carve-out set high in firmware (the model wants ~30 GB
  of VRAM for weights, experts and the PLE table; more for long contexts).
- An up-to-date AMD graphics driver with Vulkan 1.3 and `VK_KHR_cooperative_matrix`.
- Zig 0.17.x.
- The Vulkan SDK (for `glslc`) only if you change `.comp` shaders: the compiled SPIR-V is
  checked in under `src/gpu/vk/spv/`.

## Build

```sh
zig build --release=fast -Dui=off
```

The binary is `zig-out/bin/zn` (`zn.exe` on Windows). If you edit a shader, rebuild its
SPIR-V first, for example:

```sh
glslc -fshader-stage=compute --target-env=vulkan1.2 -O -Isrc/gpu/vk -DK_<kernel> \
  src/gpu/vk/<source>.comp -o src/gpu/vk/spv/<kernel>.spv
```

New kernels must also be listed in `src/gpu/vk/kernels.zig`. `vulkan_kern.c`, `vulkan_buf.c`
and `vulkan_xfer.c` are included into `vulkan_hal.c`: touch it (or `vulkan.zig`) so the
build notices C changes.

## Model files

- The checkpoint directory (`--model <MODEL_DIR>`), e.g. Qwen4-35B-A3B BF16.
- 4-bit experts built once with Zinc's quantizer (`--experts <EXPERTS_FILE>`).
- The PLE n-gram table is larger than most machines' RAM in BF16; extract a 4-bit copy once
  and run with `ZINC_PLE_CODEC=q4`:

  ```sh
  zn ple-extract --model <MODEL_DIR> --format q4
  ```

- Optional drafters: an MTP head file (`--mtp <MTP_FILE>`) or a DFlash2 directory
  (`--dflash <DFLASH_DIR>`, e.g. RadixArk/Qwen4-35B-A3B-Dflash2: config.json and
  model.safetensors). MTP measured faster than DFlash2 on a 4-bit target here.

## Environment

| Variable | Value | Why |
|---|---|---|
| `ZINC_GPU` | `vulkan` | the Vulkan backend |
| `ZINC_XRES_LAYERS` | `40` | every layer's experts resident in VRAM |
| `ZINC_EXPERTS_RAM` | `0` | keep experts file-mapped (they live in VRAM); saves host RAM |
| `ZINC_TRUNK_Q4` | `2` | 4-bit trunk incl. lm_head |
| `ZINC_PLE_CODEC` | `q4` | the extracted 4-bit PLE table |
| `ZINC_ATTN_CTX` | e.g. `163840` | plan the GPU attention mirror for long contexts |
| `ZINC_PREFILL_CHUNK` | `4096` | prefill slice size |
| `ZINC_PREFIX_EVERY` | `4096` | server prefix-snapshot interval (also its slice boundary) |

Do not set `ZINC_GPU_WEIGHTS=q8`: it selects a tiered trunk that keeps hyper-connection
and GDN projections in BF16 and roughly halves decode speed.

## Run

```sh
zn serve --model <MODEL_DIR> --experts <EXPERTS_FILE> --port 8080 --sessions 3 \
  --ctx 163840 --mtp <MTP_FILE> --spec 3
```

On Windows run it from an interactive shell (a WMI/CIM-detached launch has failed to read
the checkpoint index). Stop a server by its process (for example, the one listening on the
port), not by image name, so other `zn` jobs (an extraction, a benchmark) survive.

The first long prompt uploads the PLE table to VRAM (~11 GB, seconds); `ZINC_PLE_PRELOAD=1`
does it at startup instead, but decode measured ~5% slower afterwards, so it is off by
default. Warm the server with one short request before timing.

## Checking and profiling

- Numerics: `zn kld --model <MODEL_DIR> --experts <EXPERTS_FILE> --text <TEXT> --save <REF>
  --tokens 4400` (BF16 PLE for the reference), then the same with `--ref <REF> --prefill 4300`
  and the GPU options: median KL should stay around 1e-3 nats.
- `ZINC_VK_PROF=1` prints GPU time per kernel at exit (`=2` splits matrix kernels by shape;
  it disables graph replay). The window is 131072 dispatches; `ZINC_VK_PROF_SKIP=N` starts it
  N dispatches in and prints at the next host sync, which works inside a long-running server.
- `ZINC_VK_ISA=<DIR>` dumps per-pipeline VGPR / LDS / scratch use and ISA: spills from full
  unrolling were a recurring cost (`[[dont_unroll]]`).
- `ZINC_TTFT_PROF=1` breaks a prompt's time-to-first-token into setup, GPU waits,
  attention, PLE and the rest.

## Opt-out switches for the new paths

`ZINC_PLE_CORE_GPU=0`, `ZINC_PF_FOLD=0`, `ZINC_PREP_PAR=0`, `ZINC_MTP_FUSE_GPU=0`,
`ZINC_XPF_H2=0`, `ZINC_XPF_RES=0`, `ZINC_PLE_ROUND_GPU=0`, `ZINC_PLE_HOST_ROWS=1`,
`ZINC_BATCH_ROWS=0`, `ZINC_PINGPONG=1` (forces it back on), `ZINC_BATCH_DRAFTS=N`
(drafts a stream in batched rounds, default 1), `ZINC_VK_FCACHE=0`.

## Gotchas

- `Dev` is created with `d.* = undefined`: every new field must be set in `Dev.init`, or
  it holds garbage and crashes later.
- Large single-kernel shaders can crash AMD's shader compiler; splitting the kernel in two
  (as `k_pf_attend_h` / `k_pf_attend_h2`) avoided it.
- Decode speed varies run to run by several tokens/s even with the same build: compare
  medians of several runs on one server.
