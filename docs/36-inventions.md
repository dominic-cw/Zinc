# 36 — Inventions, December 2026: split-link experts, and the ideas that did not pay

Ideas aimed at this box (9700X, one CCD; RTX 3070 Ti on PCIe 4.0 x16; 30 GB DDR5),
checked against `21`, `24`, `30` and `docs/research` first. Each section gives the design, the
measurement and a verdict. The machine was at load 18-26 the whole time (other agents and a
real-model run), so speed figures are medians of noisy runs. No real-model run was made.
Scratch sources: `/home/brook/data/zinc-scratch/inv36/` and `inv36b/`.

Measured figures come from benches on this box; modelled ones are arithmetic on measured
inputs. The two are kept in separate columns.

| Technique | Measured | Modelled | Verdict |
|---|---|---|---|
| 1. Split-link expert decode: the GPU runs some experts' gate_up straight from page-locked RAM, bit-identical | synthetic layer bench: k = 3 is -19 to -22 us a layer (paired median), -4.5% mean; 0 of 1.6M GPU rows differ from the oracle | ~2-5% decode if the bench carries over | **keep**, but not wired into the engine: `ZINC_SPLIT_K` does not exist yet. Needs wiring, then a real-model run |
| 2. Entropy-coded expert codes | order-0 entropy of real codes: 2.77 of 3 bits (gate_up), 3.64 of 4 (down) | at most 8% fewer bytes; decode would need ~1.7 G symbols/s a core | drop |
| 3. Low-rank correction of the quantization error (rank 1-16) | real layers 5 and 20: rank 4 removes ~2% of the error energy (white-noise-like spectrum) | - | drop |
| 4. Keeping experts hot in the 32 MB L3 across tokens | - (`21`: L3 turns over every ~9 layers) | under 1% of reads | drop |
| 5. Layer-skip self-speculation | - (the tiny model's random weights can't give acceptance) | needs > 76% acceptance at 75% of layers skipped to beat MTP | drop |
| 6. Plane-split cache (top bitplanes of many experts in VRAM) | replayed Qwen-skew traces, default slot policy: 3.1x the slots give 1.5-1.85x the hits (2.96x needed); whole slots leave 9-36% fewer CPU bytes | i.i.d. Zipf: whole slots save 1.7-2x more | drop |
| 7. Low-plane skip for low-weight experts | real gate_up error 0.19-0.26 -> 0.36-0.40 | 0.3-4.8% fewer bytes for ~+0.001-0.014 KL | drop (tiny-model KL not run: random router) |
| 8. PLE rows read ahead from draft tokens | real n-gram hashes: 6.7 rows to read a decode token, 13.3 a round of 2; NVMe: one row 71-168 us; 16 rows on 8 threads 0.14-0.19 ms median quiet, 0.84 contended | rounds (no read-ahead today; each token's misses read serially): at least ~2-5% of a round; draft rows a step early in plain decode: nothing on a quiet drive | **round read-ahead kept**, landed off (`ZINC_PLE_ROUND_AHEAD=1`), needs a real-model run; step-early draft read-ahead dropped |
| 9. Next-layer expert prediction (L3 prefetch) | not measured here: already built (`prefetch.zig`, `ZINC_PREFETCH=1`) | - | real-model run pending (§9) |

## 1. Split-link expert decode

**Idea.** The CPU's expert reads are capped by the CCD's fabric link (~51-64 GB/s, `21`), not
by DRAM. The GPU's reads of host RAM come over PCIe through the IO die and never cross that
link. If both read at once, the total should be higher than either alone. During the CPU
expert phase the GPU is idle anyway: it has routed and is waiting for the CPU.

**Lineage.** The engines doc lists "stage some decode misses over PCIe" (row 3, "bench first
whether DMA reads add to the CCD's ~64 GB/s"). IsoMoE's bit-faithful GPU kernel is in the arXiv
crawl. What is new here:
- The GPU reads the expert bytes **zero-copy** from the page-locked experts file, with no host
  copy or launch in the critical path.
- It runs **only the gate_up** of k experts, bit-identical to the CPU oracle. The CPU still
  does every SiLU, activation quantization, down projection and the sum, all in its usual
  order.
- So the output is **unchanged**. The only kernel that has to match bit for bit is a plain
  gemv, and every CPU kernel already matches the scalar oracle bit for bit (`kern.zig`).

**Step 1: do the two links add?** `twolink.cu` streams a 1.5 GB buffer on 8 CPU threads while
the GPU reads another buffer from page-locked host memory.

| run | CPU alone | GPU alone | both: CPU + GPU = sum |
|---|---|---|---|
| zero-copy kernel, rep 1 | 50.6 GB/s | 24.0 | 43.4 + 21.6 = **65.0** |
| cuMemcpy, rep 1 | 50.6 | 26.3 | 43.6 + 26.0 = **69.7** |
| zero-copy, rep 2 (load 25) | 50.9 | 22.3 | 35.3 + 19.7 = 55.0 |
| cuMemcpy, rep 2 | 50.9 | 22.7 | 22.7 + 23.0 = 45.7 |

When the box is quiet they add: about 65-70 GB/s together against 51 for the CPU alone. When
it is loaded, the other agents' traffic takes the headroom. A zero-copy kernel reads a cold
1.36 MB expert in 54-57 us (24-25 GB/s), with no ramp.

**Step 2: the layer bench (`split.cu`).**
- Shapes: real (H 2048, I 512, 8 of 256 experts, BP3 gate_up + Q4 down). The synthetic layer
  is 348 MB, page-locked. The pool is 8 threads running the repo's AVX-512 kernels.
- GPU kernel `k_tl_gu`: persistent blocks. Each block reads the go-flag, the int8 activations
  and the ids once, then walks 12 KB items (2 row tiles) with the next item's loads in flight.
  Per-group terms are computed in parallel, then summed in the oracle's order with `__f*_rn`.
- Bit check: **0 of 1.6M GPU rows differ from `quarry_gemv_bp3_oracle`** (several runs).
- CPU schedule: its own 8-k experts in full first, then the k GPU gate_ups' SiLU and downs.

First runs (2026-12-07), median of 150-200 layers a run, modes interleaved in a fixed order, load 24-25:

| GPU gate_ups k | run 1 | run 2 | run 3 | run 4 |
|---|---|---|---|---|
| 0 (today) | 222 us | 228 | 243 | 233 |
| 2 | -8.1% | +10.2% | -6.9% | -10.0% |
| 3 | **-12.4%** | -3.8% | -12.7% | -13.8% |
| 4 | -6.1% | -3.7% | -11.4% | -11.2% |
| 5 | +11% | +14% | +4% | +6% |

Rerun on 2026-12-08 at load ~8, with the mode order rotated each layer and each mode paired
with k = 0 by layer index (`tools/split_bench.cu`, 200-300 layers a run):

| GPU gate_ups k | median, 4 runs | paired median vs k=0, 4 runs | mean (last run) |
|---|---|---|---|
| 0 | 200-232 us | 0 | 202.1 us |
| 2 | -0.7 to -8.1% | -6 to -15 us | 200.8 us |
| 3 | **-5.7 to -12.4%** | **-19 to -22 us** | 193.1 us (-4.5%) |
| 4 | -0.1 to -7.2% | -4 to +1 us | 217.5 us |
| 5 | +9 to +19% | +25 to +38 us | 257.0 us |

- k = 3 wins in every run.
- The mean gains less than the median: each GPU mode had one layer over 1 ms in 300.
- One earlier run, made beside a real-model bench on the same GPU, had a 2.4 ms p90 for every
  GPU mode. The rerun did not.
- If 9-22 us a layer carries over, that is 0.4-0.9 ms of a ~19 ms token: **about 2-5%
  decode**. It is lossless, so it could be on by default if the real model confirms it.

**What the bench taught about the kernel.** Each of these was measured:
- Lanes must load 16 B each (512 B requests). With 4 B loads the kernel reached 12 GB/s.
- Host atomics are serialized over PCIe and cost about 1 us per block. Count blocks in device
  memory and let the last block write the host flag.
- Small dependent host reads (flag, activations, ids) queue behind the bulk weight reads.
  Taken after the weights, they doubled the kernel's time. Take them first, once per
  persistent block: 12.5 -> 23 GB/s at k = 6.
- The GPU must not idle into a low P-state, or the link drops to Gen 2/3. The trunk keeps it
  busy in real use; the bench runs a 300 us spin kernel before each layer to match.

**In tree:**
- `k_tl_gu` in `src/gpu/matvec.cu`, with the PTX regenerated. The generator gives no churn on
  a clean tree; the change is additions only.
- `src/engine/split_test.zig` checks it bit for bit against `quarry_gemv_bp3_oracle`, reading
  from page-locked host RAM. It covers quantizer-made 1024x2048 experts, a zero activation
  group, 5 row tiles (half an item, more items than blocks) and raw bits with f16 scales from
  1 ulp to 65504. Passes with the default PTX and with `ZINC_PTX=61`.
- Benches: `tools/twolink_bench.cu`, `tools/split_bench.cu` (self-contained copy of the kernel,
  modes rotated per layer, paired differences), `tools/xcode_entropy.c`,
  `tools/lqer_spectrum.py`.

**Checked before wiring it into `devstep`** (`hang.cu` in scratch):
- **Which memory can be page-locked.** A `PROT_READ`, `MAP_SHARED` mapping of `experts.q4x`
  cannot be registered: read-only registration is "operation not supported" and plain
  registration is "invalid argument". A writable `MAP_PRIVATE` mapping and anonymous memory
  can be. So split-link needs the anonymous expert copy the engine already makes when RAM
  allows (`ZINC_EXPERTS_RAM`, `placement.zig`). xpf already registers that range for prefill,
  so the pinned RAM is no extra cost. Otherwise split-link stays off.
- **The hang is CUDA lazy module loading.** A kernel's first launch blocks while any kernel
  that never returns is resident, even a 1-block spinner on another non-blocking stream that
  polls device memory. All 8 cases (host or device poll, legacy or created stream) hang by
  default and finish with `CUDA_MODULE_LOADING=EAGER`. The engine has to load eagerly, or
  launch every kernel once before a spinning kernel exists.
- **What else runs in that phase** (`devstep.zig` ~750-800). On a layer that is not resident,
  the GPU runs the shared expert and the cached hits, both from VRAM, while the CPU runs the
  misses. The link carries only the handoff. Routing for these layers happens on the CPU
  (logits come down), so the CPU has to publish the ids along with the activations: the
  bench's protocol, one flag. The ~96 persistent blocks share the SMs with the shared expert,
  which is ~10 us of VRAM reads.

Better still: have the GPU quantize (and rotate) x itself. It can then start reading before
the handoff reaches the CPU, which would allow k = 4. That port has to be bit-exact too.

## 2. Entropy coding of the expert codes

Measured on the real `experts-gptq-rot.q4x`: 6 layers x 8 experts, every code (`entropy.c`).

| | stored | order-0 entropy | given the previous code |
|---|---|---|---|
| gate_up (BP3) | 3 bits | 2.769 | 2.769 |
| down (Q4) | 4 bits | 3.639 | 3.638 |

- Code use is near Gaussian (BP3 levels: 4.2 / 8.1 / 15.7 / 22.1 % each side). Every layer is
  the same to 0.003 bits.
- Conditioning on the previous code gains nothing.
- With scales stored as they are, a perfect coder saves **8% of an expert's bytes**.

Decode can't pay for it on the CPU. 55 GB/s of codes is ~140 G symbols/s, ~17 G a core. The
kernels have ~10x compute headroom (`30`: ~70 GB/s hot on one thread), so a coder would need
~1.7 G symbols/s a core on top of the dot products for an 8% gain. That is the top end of
SIMD rANS.

For the prefill PCIe stream (GPU decode), 8% is the ceiling: not worth a new format.
Non-uniform levels (`30`, LUT) are the better use of the same skewed histogram.

## 3. Low-rank error correction

**The angle tried.** Keep the V projections in VRAM. The GPU already holds x, so it can
compute V x and ship r numbers per expert with the handoff. The CPU reads only U (4 KB at
rank 4). That removes the ~0.19 bpw cost that `30` charged.

**Measured on real weights** (`lqer.py`):
- Error E = W R^T - deq(Q) from the BF16 checkpoint and the rotated GPTQ file, layers 5 and 20.
- Relative weight error: gate_up 0.19-0.26, down 0.10-0.12 (sanity check).

| top-r energy of E | r 1 | r 4 | r 8 | r 16 |
|---|---|---|---|---|
| gate, up | 0.5-0.6% | 1.8-2.3% | 3.5-4.4% | 6.8-8.5% |
| down | 0.5-0.7% | 1.8-2.9% | 3.5-5.6% | 6.9-10.7% |
| iid Gaussian 512x2048 | 0.43% | 1.70% | 3.37% | 6.6% |

- Unweighted, on real weights, the spectrum is 1.1-1.7x that of iid noise. Rank 4 removes
  about 2% of the error.
- The activation-weighted case was not run on real data. `30` bounds it at 11-17% in-sample
  at rank 8 (synthetic).
- Cheaper bytes don't rescue a correction that removes this little. **Drop.**

## 4. Experts hot in L3 across tokens

A token reads ~435 MB of experts, so ~435 MB passes between two uses of the same expert,
against a 32 MB L3. Pinning the 23 experts that fit would cover well under 1% of reads, and
the GPU phase evicts them anyway. `21` measured the same thing on the X3D: L3 turns over every
~9 layers. Not built.

## 5. Layer-skip self-speculation (Draft&Verify, LayerSkip, Kangaroo, SWIFT)

**Idea.** Draft with the model itself, skipping a set of layers. On this box a skipped MoE
layer also skips that layer's CPU expert reads. Skipped GDN layers are rebuilt by the verify
pass, whose rollback already exists (`verify_dev.zig`).

**It cannot be measured on the tiny model.** Its weights are random
(`tools/golden/make_golden.py`), so the late-layer refinement that layer skipping relies on
does not exist there. Any acceptance figure from it would be noise.

**Cost model against what we already have.** Measured inputs (`22`, `24`):
- Plain step ~19 ms: ~8 ms CPU experts + ~11 ms GPU trunk, handoffs and syncs.
- A depth-1 verify round V ≈ 23.4 ms.
- The MTP head drafts for D_M ≈ 0.5 ms with depth-1 acceptance 49.5% (prose) and 81.2% (code).
- A draft that skips a fraction s of whole layers costs D_L ≈ (1 - s) x 19 ms.
- Layer skipping beats MTP only if (1 + a_L) / (V + D_L) > (1 + a_M) / (V + D_M).

| s skipped | D_L | a_L needed, prose | a_L needed, code |
|---|---|---|---|
| 0.50 | 9.5 ms | > 1.06 (impossible) | impossible |
| 0.75 | 4.75 ms | > 0.76 | > 1.13 (impossible) |
| 0.90 | 1.9 ms | > 0.58 | > 0.92 |

Skipping only the MoE (keeping every mixer) is worse. The draft still pays the ~11 ms GPU
trunk, so D_L ≥ ~11 ms even with zero expert reads, and a_L would need to exceed 1.15. The
training-free papers skip 40-50% of layers. LayerSkip and Kangaroo need training: an
early-exit loss or an adapter. No training-free result approaches 76% acceptance at 75% of
layers skipped.

The unique angle (skipped layers skip the CPU reads) is real, but the verify round dominates
a round's cost, and the MTP head is already a ~1-layer draft.

**Verdict: drop.** Revisit only if MTP is unavailable (a head that does not match the
checkpoint). There is no real-model command: the engine has no per-layer skip knob, and
`ZINC_MIN_EXPERT_W` always keeps one expert a layer.

## 6. Plane-split cache: the top bitplanes of many experts in VRAM

**Idea.** A BP3 dot product is s·(d0 + 2·d1 + 4·d2 − zp·sum), with each d_k an integer dot
product against one plane. The VRAM cache would hold only the top 1-2 gate_up planes, so it
covers 3-6x more experts. The GPU computes their integer partials and ships them (int16 a
row-half-group, 64 KB an expert). The CPU reads only the low plane and adds the partials in
the integer domain before the scale step, so the output would be bit-exact. That exactness
is a design claim: no combine was built or tested, because the cache loses on bytes.

**Sizes.**

| slot | VRAM | CPU bytes saved a hit |
|---|---|---|
| whole expert (xcache slot) | 1.62 MB | 1.36 MB |
| top 2 of 3 gate_up planes | 0.52 MB | 0.46 MB (after the 64 KB of partials) |
| top plane only | 0.26 MB | 0.20 MB |
| top 2 gate_up planes + top 2 of 4 down planes | 0.78 MB | 0.70 MB |

For the same VRAM, 2-plane slots give 3.1x the slots, and each hit saves 2.96x less. They
win only where hits(3.1N) ≥ 2.96·hits(N). The 1-plane slot needs 6.8x the hits from 6.2x
the slots, which is impossible for any hit curve that is not convex, so it is out by
arithmetic.

**Down can be split too.** Any 4-bit code is four planes arithmetically, so Q4 down could
be stored as BP4. The real obstacle is that down's input (SiLU(gate)·up, quantized) exists
only after the CPU has combined gate_up. The GPU's down partials would need a second
handoff inside the layer (~60 us a round trip, `zn bench xcache`'s model). The table above
does not charge for that handoff.

**Model 1, i.i.d. picks** (`tools/planesplit_model.py`): Zipf popularity fitted to one point
(3-4 slots serve 14-22%, `21`).

| whole slots a layer (same VRAM) | whole: MB saved a token | 2-plane | 1-plane |
|---|---|---|---|
| 4 | 84.6 | 49.2 | 28.0 |
| 15 | 158 | 83 | 45 |
| 50 | 253 | 125 | 63 |

**Model 2, replayed traces** (`tools/planesplit_traces.py`). Model 1 assumes a hit curve
shape, and a cache with 3x the slots could catch a working set that 1x thrashes on. So the
curve was measured instead.
- Traces: three synthetic route traces from `zn bench xcache --gen` (seeds 1-3, 8192 tokens,
  40 x 256, top 8), replayed through the default slot policy (lfu f3 h64).
- Both the generation and the replay used the main checkout's `zn`, built 2026-12-08 12:13
  from local `main`. That build has `bench xcache --slots`, which the script needs and this
  branch's `zn` lacks; it also has policy rows this branch lacks.
- The generator is fitted to the real router (`docs/09`): its busiest 10% / 25% of experts
  take 58% / 80% of uses (real: 53% / 81%), and 4 slots serve 20.6% (real: 14-22%).
- One figure does not match: 32 experts a layer go unused, against 72 for the real router.
  A more concentrated real router makes the hit curve rise faster and flatten sooner, which
  favours whole slots further.
- CPU expert MB a token below (all experts on the CPU: 435). Lower is better. Seed 1;
  seeds 2-3 are within 4%.

| VRAM (whole slots a layer) | whole | 2-plane (3.1x slots) | 2-plane, 8 fills | 2+2-plane (2.1x slots) | Belady bound: whole, 2-plane | hits(3.1N) / hits(N) (2.96 needed) |
|---|---|---|---|---|---|---|
| 4 | **346** (21% hits) | 379 (38%) | 377 | 366 | 237, 336 | 1.84 |
| 8 | **301** (31%) | 357 (53%) | 355 | 335 | 165, 322 | 1.71 |
| 12 | **270** (38%) | 344 (62%) | 341 | 317 | 141, 315 | 1.63 |
| 16 | **246** (43%) | 333 (69%) | 331 | 303 | 126, 309 | 1.59 |
| 25 | **205** (53%) | 318 (80%) | 316 | 278 | 102, 302 | 1.51 |

- The hit curve is concave everywhere from 4 to 124 slots a layer. Tripling the slots gives
  1.5-1.85x the hits, never 2.96x. The same holds for every policy replayed: lfu f3 and f8,
  lru1, static, and the Belady bound.
- 2-plane fills are a third the size, so the same PCIe bytes allow 8 fills a token rather than
  3. That adds about 1 point of hits.
- The 2+2 variant comes closest, and it still leaves 6-36% more CPU bytes than whole slots,
  before the second handoff is charged.

**Verdict: drop**, now by measured hit curves, not just an assumed one.

## 7. Precision by router weight: skip the low plane for low-weight experts

**Idea.** For each token's experts whose routing weight is under a threshold, read only the
top 2 of the 3 gate_up planes. The missing bit is taken as its mean, 0.5.

**Error on real weights** (`tools/lsbdrop_error.py`, layers 5/20/35): gate_up relative error goes from
0.19-0.26 to 0.36-0.40, which is 2.5-3.7x the error energy.

**Bytes saved are capped by the router.** `21` measured the real router's weights:
- Under 0.06: 1.5% of expert uses. With the low plane at 19% of an expert's bytes, that saves
  0.3% of expert bytes.
- Under 0.10: 25% of uses, saving 4.8%. Skipping those experts outright cost +0.14 KL. At
  roughly 1/10 of the error energy, this would still cost about +0.014 KL (a quadratic
  estimate) for ~2.5% decode.

The owner's quality budget is +0.005 KL in total, so this buys about 1% of speed with all of
it. Not measured on the tiny model: its random weights and router say nothing about the real
router's weight spread, which is what decides this. **Drop.** A real-model check would need a
new knob (a per-expert low-plane skip in the CPU kernels); not worth building at these bounds.

## 8. PLE rows read ahead from draft tokens

**Where the rows are read today.**
- PLE runs at layer index 1 (`ple_layer_ids` [2], one-indexed). A token needs 16 n-gram rows
  (2 n-grams x 8 heads), 256 B each in BF16. They come from a 19 GB table on the NVMe,
  through a resident row cache (512 MB by default).
- Plain decode posts the token's rows to 8 helper threads at step start (`ple.prefetch`). They
  are read while layer 0 runs, about 0.45 ms (a ~19 ms step over 40 layers).
- Verify rounds post nothing. `Warm` wants 64 tokens or more, so the PLE layer gathers the
  round's rows itself. `gatherChunk` gives the pool one task per token, each task reads its
  16 rows one after another, and the segments run in turn. So a round waits for its slowest
  token's misses, read serially.
- The drafts a round verifies (MTP or lookup) are known before its first layer. So for
  rounds, "read ahead from the draft tokens" just means posting the round at its start.

**Measured: rows a step must read** (`bench-ple-stream ... 0 0`). This is hash-only: the real
n-gram hashes over `calib.txt` (136K tokens) through a `RowCache`, with no table reads.

| 512 MB row cache | rows to read: mean | p50 | p90 | p99 | steps needing over 8 |
|---|---|---|---|---|---|
| decode token, today | 6.67 | 8 | 16 | 16 | 31.5% |
| verify round of 2 | 13.3 | 8 | 32 | 32 | 49% |
| verify round of 4 | 26.7 | 24 | 56 | 64 | 66% |
| draft's rows read a step early, draft right 50% of the time | 3.32 (6.5 more read in vain) | 0 | 16 | 16 | 16% |
| ... right 80% of the time | 1.33 (2.7 in vain) | 0 | 8 | 16 | 6% |

- The cache hits 50.6 / 54.5 / 57.3 / 58.3% at 64 / 128 / 256 / 512 MB.
- Most misses are compulsory: the trigram rows of new text. A bigger cache barely helps.

**Measured: a row miss on this NVMe** (`tools/ple_rowlat.c`): O_DIRECT 4 KiB reads at random
offsets of a 4 GiB uncompressed file, on persistent threads, 200 batches a shape. The drive
was shared with other agents' builds, so three runs (load 5-7) are given:

| rows, threads | run 1 median (p90) | run 2 | run 3 |
|---|---|---|---|
| 1 on 1 | 131 us (196) | 168 (821) | 71 (397) |
| 8 on 8 | 93 (119) | 221 (246) | 227 (253) |
| 16 on 8 | 144 (213) | 185 (283) | 841 (1237) |
| 32 on 8 | 243 (270) | 263 (283) | 822 (868) |
| 64 on 16 | 264 (366) | 349 (1327) | 829 (5072) |

**Modelled.**
- *Plain decode.* Today's post gets ~0.45 ms of lead against 0.1-0.3 ms (p90) to read a
  token's misses on a quiet drive, so it already hides them. Only a contended drive (run 3)
  leaves a stall: up to ~0.4 ms on the third of tokens with more than 8 misses, ~0.1 ms a
  token on average.
  - Reading a draft's rows a step early would cut the rows still missing to 3.3 or 1.3.
  - But without spec rounds there is no draft. Running the MTP head just for this costs
    ~0.5 ms a token, more than it could save.
  - **Drop.**
- *Verify rounds.* Their misses are read on the critical path today, serially within each
  token. One row on one thread took 71-168 us (median, three runs).
  - A round waits for its slowest token: at least the mean 6.67 misses, which is 0.5-1.1 ms
    a round. At a token's p90 of 16 misses it is 1.1-2.7 ms.
  - Against a ~23 ms round (§5), that is **at least ~2-5% of a round**.
  - Read ahead, the same 13-27 rows go 8 at a time on the helpers. That takes 0.14-0.26 ms on
    a quiet drive, hidden behind layer 0. No extra rows are read: the round reads its drafts'
    rows either way.
  - Conditions: `ple_rowlat` uses O_DIRECT reads of an uncompressed file. The engine faults
    through an mmap. That costs about the same on an extract (`zn ple-extract`, uncompressed),
    but far more on the zstd-compressed checkpoint, where a 4 KiB fault decompresses a whole
    extent. So these are lower bounds for a checkpoint-backed table.

**Landed, off by default: `ZINC_PLE_VRAM=1` (Vulkan).** The whole row-encoded table moves at startup
to VRAM the CPU can address (`ple_vram.zig`), where 24 GiB stay free after it: no row waits on the
drive. Unified memory, a 34K prompt, five runs each: prefill 1,060-1,160 -> 1,296-1,305 tok/s; decode
73-75 tok/s in all five, where the mapped file fell to 23-26 in two (a prompt state being saved to the
same drive). Short prompts: no change. 10.9 GiB, 8 s more to start.

**Landed: `ZINC_PLE_ROUND_AHEAD=1`; on by default on Windows, off elsewhere.**
- `ple.prefetchRound` posts every node's rows before the round's first layer. Each branch is
  a path from the round's start.
- `Ahead` now takes posts of up to 256 rows (16 tokens).
- Reads only, so rows and logits are unchanged. `ple_cache_test` checks that both branches'
  rows land, and that nothing is read with the switch off. No test runs a whole round
  with it on.
- Not measured on the real model. MTP rounds are themselves off by default (`22`), so this
  matters once they pay.
- `ple_ahead.zig` is also being changed on branch `worktree-agent-a53b20f0f0efb37bb` (direct
  I/O), so expect a small merge there.

## 9. Next-layer expert prediction

Already built, so not rebuilt here. `prefetch.zig` predicts layer L+1's experts from layer L's
MoE input (router L+1 times x_L, on the host). While the GPU runs L+1's mixer, helper threads
read those experts' bytes, so the CPU finds them in L2/L3. It pauses itself when its hit
rate drops under `ZINC_PF_MIN`.
- On this box the idle window is real. Per layer, the GPU's part is ~275 us and the CPU's
  expert part ~200 us (§5's 11 ms / 8 ms split of a step). The two run strictly in turn
  (`26`), so the DRAM sits idle for more than half of each layer.
- 8 experts are 10.9 MB, which fits in L2 + L3 (8 + 32 MB).
- Fate reports 79-84% recall for this predictor (`24`). `docs/01`'s rejection was based on a
  different one (copying the last token's routes, 7%).
- Neither the recall nor the speed has been measured on Qwen4. That needs the real model;
  see the commands below.

## Real-model commands (for the main session)

None of these has run: real-model runs wait for the owner's own `zn serve`. Each switch reads
only and must leave the output bit for bit unchanged, so check `zn kld` against the baseline.

```
zn bench model                                   # baseline, 3 repeats
ZINC_ROUTE_PREDICT=1 zn bench model              # §9: prints prediction recall at exit
ZINC_PREFETCH=1 zn bench model                   # §9: speed with the L3 prefetch
ZINC_PLE_ROUND_AHEAD=1 zn bench model --spec 1   # §8: rounds read their PLE rows ahead (vs --spec 1 alone)
```

Split-link (§1) needs wiring first (`ZINC_SPLIT_K=k`, default off). After that:

```
ZINC_SPLIT_K=3 zn bench model                    # same prompts
ZINC_SPLIT_K=3 zn kld --model ...                # must equal the baseline bit for bit
```
