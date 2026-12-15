# 22 — Roadmap status (the December 2026 engineering audit)

The audit ("ZINC — Engineering audit & research roadmap", 7 December 2026, revision a76d1f6) is
the backlog. This page reconciles it with main: each item fixed (with its test), not real, or
deferred. Each fix has a regression test that failed before it. Real-model measurements are
listed separately; nothing below is claimed faster until measured.

## M0 — stabilize

| Item | Status |
|---|---|
| MEM-01, MEM-02 (graph params read 8 bytes; signature hashed 4) | fixed: each kernel's parameter sizes come from its PTX; records copy and the signature hashes exactly those bytes |
| MEM-14 (graph errors) | fixed: segAbort ends an open capture and drops buffered launches on any failure |
| MEM-03, MEM-04, MEM-06, MEM-07, MEM-08 (partial init and upload) | fixed: one cleanup path each, all-or-none region inserts |
| MEM-09 (top_k above the 8-entry hit lists) | fixed: no expert cache then (the CPU path runs); top_k itself is not bounded in config yet |
| GPU-11 (cache admission before the upload) | fixed: fills run after the step and claim the slot only when they land |
| MEM-11 (pool job publication) | fixed: the pool waits for tasks; a late worker could claim a task of the next job through the old counter (done overshot, the caller hung). Jobs are closed before their task count changes. Stress: 100 x 30,000 jobs with injected yields. |
| MEM-05 (pool spawn failure) | fixed: the thread slice grows as workers start; a failed spawn stops the started ones and frees once (it freed with a shrunk length and destroyed the pool twice) |
| MEM-10 (anonymous expert copy ownership) | fixed |
| GPU-02, IO-08 (wizard device choice and config) | fixed: JSON config, schema 2, typed devices; the wizard says several GPUs are not used together yet |
| IO-01, IO-02, IO-03 (safetensors and checkpoint bounds, shard names, duplicates) | fixed |
| IO-05 (pull --mtp lengths, atomic file) | fixed (checksums deferred: no published hashes) |
| IO-09 (setup by argv, not a shell) | fixed |
| IO-12 (available RAM, cgroups) | fixed: the expert copy needs MemAvailable + 4 GB (`ZINC_EXPERTS_RAM=1` forces it) |
| DISK-01, DISK-03 (16 GiB ceiling, validation before allocation) | fixed (checksum deferred: format change) |
| QUANT-01, QUANT-03, QUANT-05 (group sizes, bitplane header, calibration) | fixed |
| TOK-05 (dangling reverse-map keys) | fixed |
| TOK-02 (unknown bytes dropped) | deferred: real byte-level vocabularies have every byte; the patch breaks the server test's toy vocabulary |
| API-01, API-02, API-05 (Host/Origin, Content-Length, connection cap, sampler NaN/inf) | fixed |
| API-03 (deadlines, cancellation, auth) | fixed: whole-request read deadline (`--read-timeout`, 60 s, 408); model-queue cap (`--queue-timeout`, 600 s, 503/529 + Retry-After), queued and buffered requests check the client between waits and prefill chunks (on TCP this sees a reset, not a clean close: only streams, by their writes, notice that); optional `--api-key`. Open: output backpressure limits, clean-close detection without writing |
| API-04 (per-request sampling) | PRNG part fixed: every request reseeds (its `seed`, else fresh entropy); settings never carry over (tested). Per-client KV/GDN state and prefix-sharing scope still open |
| API-07 (compatibility tests) | started: malformed UTF-8 bodies (400), characters split across tokens (whole; a reply cut inside one gives U+FFFD), disconnect mid-stream for all three APIs |
| Buffered OpenAI SSE dropped tool calls (found during the audit work) | fixed |
| xcache rows misaligned at 128 columns (found while testing ZIR) | fixed: rows padded to 8 bytes |
| xcache fills shifted CUDA graph segments (found on the real model: 1725 re-recordings in 120 tokens) | fixed: fills run after the step; 0 re-recorded since |

## M1 — prefill

A chunk's time by part, the steps of 2026-12-07 and what is next: docs/32.

| Item | Status |
|---|---|
| PF-02 (batched CPU expert GEMM) | done: each 8x128 tile decoded once for up to 64 tokens (AVX-512 VNNI/GFNI, src/cpu/gemm_bpx_avx512.c), bit-identical to the per-token kernels; `zn bench experts` prefill phase 1.75-1.8x faster at 8 threads (12.9 GMAC chunk-layer: 12.9 -> 7.2 ms quiet) |
| Trunk GEMM (the audit's "batched trunk projections") | done earlier: tiled int8 GEMM, 4-9x per matrix |
| GDN state copies per chunk | done earlier: resident for the whole prefill |
| PF-06 (chunk-parallel GDN) | done: WY form, chunks of 64 (k_gdn_prep, k_gdn_state, k_gdn_out); within 1.6e-5 of the sequential kernel at n = 1..512 and 32 heads; 512 tokens x 32 heads 1.28 -> 0.60 ms (`ZINC_GDN_SEQ=1` keeps the old kernel) |
| KV-04, PF-07 (indexer scan) | done: decode scores groups on the pool; prefill selects a whole chunk's groups at once (16 tokens a SIMD lane set, 64-group tiles, causal per token, candidates past a running threshold) with the same selection as token by token, then attends in parallel; 512-token chunk at 8192 groups 127 -> 6.85 ms (`ZINC_IDX_SEQ=1` keeps the old path) |
| Decode launch fusions (GPU audit) | done: GDN conv + head + int8 copy in one launch (3 -> 1 a GDN layer), streams update + next norm in one launch (2 -> 1 a boundary); synthetic at real shapes in graphs: GDN 7.99 -> 6.70 us, boundary 3.65 -> 2.83 us, ~100 us a token; within 1e-5 of the separate kernels; `ZINC_NO_FUSE=1` for A/B; the tiny model takes the fallbacks, so the real-model run must confirm |
| Routed experts streamed to the GPU (src/engine/xpf.zig) | built, waiting for a model session: chunks of `ZINC_XPF_MIN` (256) tokens or more copy each layer's bitplane experts raw (348 MB a layer, not 33) through a ring of VRAM slots (at least a layer's) under the trunk, page-locked in place or through a pinned ring; tiles decoded in shared memory, dp4a over each expert's tokens. `zn bench experts --prefill-gpu`: copy 13.2 ms a layer (26 GB/s; pinned ring ~19), kernels 2.6-3.1 ms at 512 tokens, overlap ~100%; with a 35 ms trunk stand-in 269 -> 339 tok/s at 512 tokens, 172 -> 240 at 128. Widened tiny model KL 1.8e-4 against the CPU prefill (per-64 int8 activations). `ZINC_XPF=0` off, `ZINC_XPF_CPU` a CPU share, `ZINC_XPF_MB` the budget |
| PF-01 (instrumentation on the real model) | waiting for a model session |

## Real-model measurements (2026-12-07, RTX 3070 Ti, 9700X, desktop busy: load ~9, 10 GB in swap)

New figures come from `zn bench model` (`just perf`, `just perf-compare`): fixed prompts, 3 repeats with median and spread, machine facts, and an INVALID mark when the machine was too loaded to say anything about the code (docs/27-status.md, "Measuring performance"). History: `~/.zinc/perf/history.jsonl`.

| What | Result |
|---|---|
| Decode, 39-token prompt, 200 tokens | CPU attention 50.0-50.4 tok/s; GPU attention 52.6-54.1 tok/s (3 interleaved runs each). Earlier figure: 10-29 tok/s |
| Decode after an 8,029-token prompt, 150 tokens | CPU attention 37.0-37.7 tok/s; GPU attention 48.6-51.5 tok/s |
| Prefill, 8,029 tokens | 242-254 tok/s (earlier: 65 tok/s) |
| Launch fusions (`ZINC_NO_FUSE=1` A/B, GPU attention on) | 52.2-54.2 vs 52.6-54.1 tok/s: within noise (~0.1 ms of ~19 ms a token) |
| Quality, `zn kld` (511 positions vs BF16 reference) | CPU attention: KL 0.1019, top-1 86.9%, ppl 6.374; GPU attention: KL 0.1037, top-1 86.3%, ppl 6.375 (reference 6.340): same within run-to-run noise |
| Quality gate, first real run (512 tokens a set, bitplane experts) | FAILED (exit 3). code: KL 0.063, top-1 93.7%, ppl 1.991 -> 1.974; math: KL 0.041, top-1 96.1%, ppl 1.624 -> 1.609; prose: KL 0.222, top-1 77.3%, ppl 5.084 -> 5.357; tools: KL 1.10, top-1 54.6% (see the next row). Fixed on the way: the gate did not push the device state after each reset, so later sets started from the previous set's GDN state on the GPU (prose read 0.95) |
| Chat-format text | The BF16 tool-use reference scores perplexity 1885 over all next-token targets. This includes chat headers and turn separators, which the checkpoint’s chat encoder masks from training loss. Low probability for these targets is consistent with ordinary chat working. See the checks below. Not yet confirmed against a transformers reference. |
| MTP (head from `zn pull --mtp`, 1.7 GB) | acceptance (`zn mtp-accept`, 400 tokens): prose depth-1 49.5%, depth-2 chained 20.4%; code depth-1 81.2%, depth-2 chained 64.7%. Host verify (before): plain 47.2 tok/s, `--spec 1` 9.9, `--spec 2` 7.5. Device verify (batched rounds on the GPU trunk, rollback in VRAM), 300 tokens: prose plain 42.5 / spec 1 27.4 / spec 2 20.0; code plain 38.5 / spec 1 22.4 / spec 2 30.6 (2.65 tokens a round). Still a loss: a round costs ~87 ms vs ~26 ms a plain step, ~170 round trips and no graphs a round; being fixed. Keep it off for now |
| `serve` on the real model | every request failed with GpuOom: the CUDA context was current only on the main thread, and requests run on connection threads (all CUDA calls failed; allocation reported it as out of memory). Fixed: each HAL entry point binds the context once per thread; regression test calls the GPU from a second thread. After the fix, text and image requests work |
| Vision tower vs transformers | `zn vision-check`: 8x12 grid max diff 1e-5, 20x14 grid max diff < 1e-5, cosine 1.000000 both. End to end through `serve`: a half red / half blue PNG is described as "red on the left and blue on the right" |
| First real ZIR package (q8g128 PLE, with MTP and vision) | `zir build` from revision f0e908cc of OBLITERATUS/Qwen4-35B-A3B-OBLITERATED (first shard's sha256 matches the hub): 45 shards, 37.98 GiB (PLE 19.37, experts 12.97, MTP 1.60, vision 0.83); `zir verify` 34 s; `kld --model PKG`: KL 0.108, top-1 86.5%, ppl 6.399 (raw checkpoint: 0.102, 6.374), so q8 PLE costs ~0.006 KL; decode 46-49 tok/s. Not published |
| Bits ceiling: all 4-bit experts (gate_up 4/128 + down 4/128, imatrix-fitted scales, 15.47 GiB, file-mapped) | KL 0.0586, top-1 87.9%, ppl 6.454 (bitplane 3/4: 0.102). More bits alone do not pass the 0.050 gate; both files share 4-bit down, so much of the rest may be down_proj. GPTQ (error-compensating rounding with per-expert Hessians) is the next step |
| GPTQ experts (`zn quant --gptq`, `--probe LAYER`) | built, not yet run on the real model. Teacher-forced layer-major walk (each layer's inputs come from the original weights); per-expert Hessians blended with the layer average (`--prior`, default 64 tokens), damped (`--damp` 0.01); same Q4ZB layout and kernels. Synthetic: 31.8 ms an expert on 8 threads, ~5.4 min of GPTQ for 40 x 256 experts plus the walk. Tiny model KL vs imatrix rounding: 0.0219 vs 0.0251. `ZINC_BF16_DOWN=1` keeps down BF16 under a qmat experts file, to measure down's share |
| Trunk int8 cost (prose, 512 tokens, KL vs a true bf16 CPU run, expert cache off: runs then bit-identical) | true bf16 ppl 5.023; all int8 0.0291 (ppl 5.084); hyper-connection + GDN matrices bf16 (`ZINC_GPU_EXACT=hyper,gdn`): 0.0015. The rest of the int8 trunk is near lossless. With the expert cache on, runs differed and KL rose ~0.015 (GPU-cached experts, other arithmetic); since 2026-12-07 the cache's kernels replay the CPU's bit for bit (`src/gpu/xexact.cuh`) and decode and batched rounds are the same with it on or off (tiny model; real model to recheck) |
| Trunk precision vs VRAM (prose, KL vs true bf16, expert cache off) | all int8 (2.25 GiB) 0.027; tiered default when room: hyper + GDN bf16 (3.46 GiB) 0.0167; every class bf16 (3.36 GiB + 0.95 GiB on the CPU) 0.0007; whole trunk bf16 when it fits (4.31 GiB) ~0.001. Adding any one more class to the tiered set (attention, shared, lm_head, mixer, PLE) or float activations: no visible change; the rest is spread over them. Finer int8 (per 32, float activations) for hyper: ~0.025 |
| GPTQ probe, real layer 20 (8192 calib tokens, held-out error) | gate 2.15e-2 -> 1.26e-2, up 2.67e-2 -> 1.59e-2, down 4-bit 1.02e-2 -> 0.86e-2 (6-bit down 6.9e-4, 8-bit 4.5e-5); in-sample gate_up 4.3e-3: more calibration tokens should help |
| GPTQ experts, full real run (`zn quant --bitplane --gptq`, 16384 calib tokens from docs and source, 787 s) | KL 0.0794 (was 0.102), top-1 86.1%, ppl 6.272 (reference 6.340); same size and kernels. Still above the 0.050 gate: next are rotation, finer trunk precision, more bits for down |
| GPTQ + Hadamard rotation experts (`zn quant --bitplane --gptq --rotate`, 16384 calib tokens) | KL 0.0675, top-1 89.0%, ppl 6.387 (expert cache off; GPTQ alone 0.079 / 86.1% with the cache on). Now the default experts file here. Next: self-generated chat calibration, learned rounding, per-layer mixed precision, per-group CPU activation scales |
| `zn compile` (one resumable command; `zn setup` runs it) | calib text (+ `calib-gen`) -> error tables -> (`--sens`) -> `alloc` at `--budget-gib` 15 -> final mixed file -> KL vs BF16 for it and the current file -> `FILE.json` report; experts.q4x linked to it only if KL is lower (old file kept). Status as JSON lines. Synthetic: GPTQ 32.5 -> 19-22 ms an expert (8 threads, loaded box); the walk's trunk on the GPU when resident (tiny: within 4.9e-4 of the CPU walk). Opt-in, synthetic only: `--scale-tune` (held-out ~0%), `--gptaq` (down, held-out -1.3% / -0.3%), `--balance M`. Non-uniform 3-bit levels by LUT: MSE -10%, gemv +21% hot / +6% cold single-thread: not used. Not yet run on the real model |
| Determinism | greedy output differs between identical runs after a few hundred tokens (seen with CPU attention too); suspect was VRAM expert cache fills landing at different steps; since 2026-12-07 the cache cannot change a bit (xexact.cuh, `determinism_test`), so look elsewhere if it recurs |

### Chat-format checks

- The checkpoint maps `<|im_start|>` to 248045 and `<|im_end|>` to 248046. All 33 entries in its compatibility tokenizer match the native tokenizer. The native tokenizer also names 243 reserved slots absent from the compatibility file.
- `zn tokenize` uses the same raw encoder as `kld --save --text`. Its IDs match the checkpoint’s native tokenizer on all four gate files, including all 1,542 tokens in `tools.txt`. `gate` replays the IDs stored in the reference. It applies no chat template.
- The checkpoint’s `apply_chat_template` uses `encoding_qwen4.py`. It supplies role names immediately after `<|im_start|>`. Its label encoder assigns `-100` to those names and to the newline and next header after `<|im_end|>`. The assistant’s closing `<|im_end|>` is a training target. The engine’s chat path supplies the header and opening `<think>` before sampling and recognizes control tokens only in template segments.
- The training mask explains why these positions are poor tests of chat generation. The exact BF16 logits and the contribution of masked positions to perplexity 1885 remain unverified against an independent forward pass. The tool-set KL result above still measures disagreement with the saved BF16 reference.

## M2 — context capacity

| Item | Status |
|---|---|
| KC-01, KC-03 (NVFP4 KV and FP8 index codecs) | done (codec only): 4.625 bits a value, ~5.5 GiB for 1M tokens; Gaussian relative RMS error 0.095 (NVFP4) and 0.026 (FP8 keys) |
| KV-01 (NVFP4 in attention, CPU) | done, opt-in (`ZINC_KV=nvfp4`): rows encoded once from f32, attention dots against the codes of the rows it reads; 592 vs 2048 bytes a token and layer; tiny model vs BF16: mean KL ~1e-3, 92-98% same greedy token (the real model's quality is still to measure); snapshots and rewinds bit-identical; the disk cache skips NVFP4 states |
| KC-04, KV-08 (paged cache, prefix sharing, release) | done (CPU): 256-token refcounted pages, copy-on-write, snapshots fork page tables, reset returns pages; bit-identical logits; overhead vs contiguous: BF16 +5-11% at the decode budget (2048 of 32K tokens), NVFP4 ~1%; most of the BF16 cost is lost 2 MB huge pages (carving pages from 2 MB blocks is the follow-up); index keys are paged too (256 a page, forked by snapshots; tiled scoring unchanged in speed) |
| KC-02 (GPU KV kernels) | done for decode, on by default since 2026-12-07 (`ZINC_GPU_ATTN=0` turns it off): BF16 K/V and index keys mirrored in VRAM (host stays authoritative; new rows come back with the step's last download), prep/score/top-k/attend kernels, 5 launches a layer, graph-stable; tiny model within 1.2e-6 of the CPU core, same selections on random data; synthetic per layer 0.05 ms (4K) / 0.10 ms (32K) vs 0.44 / 0.62 ms on 8 CPU threads, and 10 fewer round trips a token. The mirror needs ~0.67 GB at 32K and competes with the expert cache for VRAM; f32 KV and prefill stay on the CPU |
| KC-02 follow-up (NVFP4 KV and FP8 keys on the GPU) | done: NVFP4 host KV is mirrored as codes (prep encodes to the CPU's bytes, attend decodes the selected rows); tiny model within 1.2e-6 of the CPU NVFP4 step; 100K tokens, a layer: attend 0.054 ms (NVFP4, 59 MB) vs 0.030 (BF16, 204 MB). `ZINC_IDX_FP8=1`: FP8 index keys in the mirror (132 vs 512 B a group), 96-99% the same top groups on random data, no faster (scoring is not bandwidth-bound), opt-in. The mirror's budget is the startup plan's (max_cap BF16 rows' bytes, so NVFP4 fits ~3x the tokens), at most free VRAM - 256 MB: room, what room is left, fewer layers (the rest on the CPU), none; speculative rounds (two-branch too) take the mirror only whole. Mirror per token, 10 layers: BF16 21.8 KB, NVFP4 7.2 KB, +FP8 keys 6.3 KB; max context (BF16 / NVFP4 / +FP8), expert cache off: 8 GB with the 3.46 GiB trunk 177K / 537K / 619K, 16 GB with 4.31 GiB 530K / 1M+; with the default 3 GB cache taken first: 49K / 148K / 171K and 401K / 1M+ (on 8 GB the cache sets the limit: `ZINC_XCACHE_MB`). NVFP4 KV at runtime is not opt-in; it is the fallback in `kv_room.zig`: BF16 while it fits in the RAM free now; past `--kv-nvfp4-after` (131072 tokens), NVFP4 from the first token only when BF16 would not fit; at or below that, or with it `never`, BF16 or refuse; if neither fits the request is refused up front. `ZINC_KV=nvfp4` still starts a state in NVFP4. Its real-model KL is unmeasured (docs/04); measuring it is decision D6 (`zn kld --env-a ZINC_KV=bf16 --env-b ZINC_KV=nvfp4` once paired mode lands, G5 B4) |
| Test hygiene: `ZINC_KV` applied to every test State | fixed: test builds ignore it; NVFP4 tests set the codec themselves |
| API-04 (per-client state) | done: `--sessions N` (default 3) slots, each its own State/history/snapshot; a request goes to the slot whose history is the longest exact token prefix (images matched), else a free or the least recently used slot; a RAM budget (half the free RAM after load, 1..N full --ctx conversations) evicts LRU slots; /health lists slots. Alternating agents keep their prefixes. Slots share no KV pages yet. |
| Clean TCP close while queued (API-03 gap) | open by choice: POLLRDHUP would also catch clients that half-close after sending (tried; it broke such a client); streams notice on their next write |

## Model features

| Item | Status |
|---|---|
| Image input (vision tower, preprocessing, M-RoPE, server) | built; matches transformers (cosine 1.000000, max diff 1e-5); works end to end through `serve` on the real model (2026-12-07) |
| MTP | head fetched by `zn pull --mtp` (wizard offers it); drafting built, opt-in (`--mtp FILE`, depth `--spec N`, default 2): greedy output identical to plain decoding (3 prompts x depths 1-4 x stops/limits); the head is fed the prompt during prefill (chunk streams, batched; no copies when MTP is off) and its cache follows prompt reuse (kept, cut back at snapshot restore, empty past a disk-cache prefix); speed and acceptance wait for a model session |
| PLE tables (Q-06) | q8g128 / q4g32 row codecs (src/quant/rowq.zig), read by ple.zig, written by `zn zir build --ple-codec`; real rows: 0.65% / 8.1% relative RMS error; text-only package 35.5 / 26.9 GiB; q4 (the lite package) is opt-in only (`--variant lite`) pending a real-model KL measurement: never picked automatically by `zn pull` / setup / doctor (owner D3) |
| ZIR package (M3) | stage 1 done (docs/23): manifest + content-addressed shards, strict validation, `zn zir build` (streaming) and `zn zir verify`; tested on synthetic inputs, not yet built from the real model. Estimated size 54.3 GiB with BF16 PLE tables, 37.6 GiB with q8 PLE (`--ple-q8`, needs a quality check); a 4-bit PLE codec would give ~27 GiB. Stage 2 done: `--model` of gen/serve/kld takes a verified package (install stamp, shards mapped as a Checkpoint, q8r64 rows uploaded as they are, experts mapped back to back with the manifest's fingerprint); raw packages give the raw checkpoint's logits bit for bit. PLE row-codec packages load (q8g128/q4g32 tables); vision and mtp may be left out at install (`zir verify --allow-missing-optional`). Stage 3 built (synthetic tests only): packages carry today's formats (rotated/per-layer experts, PLE q8g32 with BF16 hot rows as the build default, the MTP draft vocabulary), `zn pull REPO|URL|--from DIR` (parallel, resumable, hashed as it streams, components, variants by RAM, first fitting non-lite one; lite only with an explicit --variant, D3), Ed25519 manifest signatures (`zn zir keygen|sign`; trusted key list empty until the owner adds the release key), `zn zir publish` (hf upload steps, dry run unless --yes). Not yet built from the real model with these formats or published. |

## Licensing

zinc is MIT OR Apache-2.0 (LICENSE-MIT, LICENSE-APACHE). Wuffs v0.4, the PNG/JPEG decoder
(`src/third_party/wuffs-v0.4.c`), is vendored under Apache-2.0 (its header: Apache-2.0 OR MIT).

`src/engine/awq.zig` ports the scale search of mit-han-lab/llm-awq (MIT, notice in the file).
`src/engine/autoround.zig` ports intel/auto-round's SignRound (Apache-2.0 only for that file's
derived part, notice and changes in the file).
