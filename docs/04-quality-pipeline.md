# 04 — Quality pipeline

**Status 2026-12-07:** none of S0–S3 is built. What exists: `zn calib` (input importance), `zn quant` (fitted, importance-weighted scales), `zn kld` (KL, top-1 and perplexity against saved BF16 logits) and the fast gate, `zn gate` (below). Measured on this doc (511 positions, experts only quantized): bitplane BP3/Q4 **KL 0.108**, top-1 86.5%, ppl 6.357 vs 6.340. **The current experts fail the original gate:** KL 0.108 is over twice the 0.050 hard fail, and top-1 is under 92%. The gate reports that failure as it is, with exit code 3 (gate_failed); the thresholds were not loosened to let them pass. The only end-to-end check is still a Codex session that fixed a planted bug. The per-set figures wait for a run on the real model. Also waiting for the gate on the real model: the int8 activations of the tiled prefill GEMM, NVFP4 KV (tiny model: mean KL ~1e-3 vs BF16; not opt-in at runtime — `kv_room.zig` keeps BF16 while it fits, uses NVFP4 from the first token past `--kv-nvfp4-after` (131072) only when BF16 would not fit, and otherwise refuses the request; docs/22; its real-model KL is unmeasured, decision D6) and the q8g128 / q4g32 PLE row codecs of ZIR packages (docs/23). The estimates below are the plan. Calibration volume (128K-token balanced mix) is measured in the section below; the estimates for S2/S3 remain unbuilt.

### Running the gate

`zn gate --model DIR [--experts FILE|none] --refs DIR [--json OUT] [--thresholds FILE]` compares the model with every `DIR/<set>.logits` reference that `zn kld --save` wrote from the BF16 model. For each set and for all positions pooled it reports KL mean, median, p99 and max, top-1, top-5 (the reference's top token in our top 5), top-5 overlap and perplexity before and after. It judges mean KL (the code bound for `code*` sets), p99 KL, top-1, top-5 and non-finite logits against the ship gates below. Defaults are built in; `tools/gate/thresholds.json` holds the same values. A value between target and hard fail is a MISS. A hard fail, a missing set (prose, code, tools, math) or a NaN logit gives exit 3 (`gate_failed` in src/config.zig); a pass gives exit 0. The text report and the `--json` file record the commit, the model and experts fingerprints, the KV codec (`ZINC_KV`), the PLE codec, int8 activations, the GPU trunk weight format (bf16, int8 or tiered — hyper and GDN bf16 beside int8 elsewhere; picked by free VRAM) and the thresholds used. With `--prefill N` the first `N` tokens of each set go in as a prompt through the GPU-resident prefill (`st.trunk`, as serving runs it) and only the rest is scored, from position `N-1`; without it, decode is scored from token 0 and the GPU prefill path is never measured. When the trunk upload left matrices on the CPU, the report also records those bytes and says so on the codecs line: part of the trunk was exact BF16 on the CPU, which is not what serve runs after its retry.

```
just gate-refs   # real model, BF16: tools/gate/*.txt -> ~/.zinc/gate/*.logits (~1 MB a token)
just gate        # real model: ~/.zinc/gate/report.txt and report.json, exit 3 on a hard fail
```

The texts in `tools/gate/` are held out: never use them for `zn calib`. The gate covers the five fast (unmarked) rows of the ship-gate table. Needle, IFEval, HumanEval+ and the agentic trace are not built.

### Stale references: refused, not scored

A reference whose own perplexity on its text is absurd (`max_ref_ppl`, default 100, in the thresholds) makes `zn gate` exit 3 and name the file instead of judging against it. This happened in practice: the `tools` reference in `~/.zinc/gate` was a stale v2 file with perplexity 1885, so every KL against it was meaningless. Perplexity is computed from the reference logits themselves, so no model run is needed to spot it. Regenerate that set (BF16 model, over its text) and re-run:

```
zn gate --model M --experts E --refs ~/.zinc/gate   # refuses a stale set, exit 3
zn kld --model M --text tools/gate/tools.txt --save ~/.zinc/gate/tools.logits --tokens 512
zn gate --model M --experts E --refs ~/.zinc/gate   # now judged for real
```

`just gate-refs` regenerates all four short sets the same way (the `tools` text is read whole, the others truncated to `--tokens`).

### Long-context gate (`zn gate --long`)

Short prompts cannot see quality loss that grows with context. `zn gate --long` judges the same thresholds per position bucket — 0-1k, 1-4k, 4-16k, 16k+ — on long references, so a pack that is fine at 500 tokens and rotten at 12k fails in the bucket where it rots. Two sets ship in `tools/gate/`: `long.txt` (natural long text, ~16k tokens at 4 chars a token) and `longneedle.txt` (a multi-hop needle text in the style of `tools/needle.py`: an access code, a named keeper, and a town-to-pet hop planted mid-document). Without `--thresholds`, `--long` wants exactly those two sets (`longprose`, `longneedle`); with one, its `sets` list wins.

Make the references once, on the raw BF16 model (never `--experts`, never a package; `zn kld --save` refuses those), then gate:

```
mkdir -p ~/.zinc/gate-long
zn kld --model M --text tools/gate/long.txt --save ~/.zinc/gate-long/longprose.logits --tokens 16384
zn kld --model M --text tools/gate/longneedle.txt --save ~/.zinc/gate-long/longneedle.logits --tokens 32768
zn gate --long --model M --experts E --refs ~/.zinc/gate-long --json ~/.zinc/gate-long/report.json
```

Each reference is ~1 MB a token (16 GB and 32 GB of logits); `--skip` exists for scoring only the tail if disk is short. The JSON report carries per-bucket KL mean/p99, top-1 and perplexities per set.

### Small task set (`zn eval --only tasks`)

Alongside the public suites, `evals/tasks/items.jsonl` is a tiny curated set scored by the same harness, one category (`tasks`): exact-answer math, code with a hidden test (run in the sandbox), and multi-hop retrieval from a generated haystack (`src/eval/recall.zig`). Run it with:

```
zn eval --local M --only tasks            # against a server it starts
zn eval --only tasks                      # against a running `zn serve`
zn eval --dry --local M --only tasks      # tiny model plumbing check (3 items)
```

The items are hand-written and few on purpose: they catch a pack that lost a capability outright, which KL averaged over positions can hide. They are not a benchmark score.

### Paired decisions (`zn kld` paired mode)

The quick gate above stays the default: 512 tokens a set, hard thresholds, fast enough for CI. It cannot resolve small differences, and its first real run was corrupted by a state bug (tools KL 1.10) that a mean alone could not call out. Decisions between two candidates use paired mode on the cached top-k references (docs/34):

```
zn kld --model RAW --refs-topk --experts-a old.q4zb --experts-b new.q4zb --ref-topk KLREF [--rows N] [--json OUT] --gpu off
zn kld --model RAW --experts PKG --env-a ZINC_KV=bf16 --env-b ZINC_KV=nvfp4 --ref-topk KLREF --gpu off
```

Both candidates score the **same rows**; the report gives, per domain and pooled, each candidate's mean KL and the per-row delta B−A with a paired bootstrap 95% interval (rows resampled, fixed seed 42, 2,000 resamples by default), a window-block interval alongside it, and the top-1-agreement delta. An interval clear of zero is a decision; one covering zero is not, however the means look. `--rows N` caps the rows a domain (`0` = all); the reference logits are the cached `.topk` files, so reruns cost only the two candidate passes.

**Sizing.** For a paired delta with per-row sd σ, the 95% interval half-width is ≈ 1.96σ/√n. Basalt's published paired intervals imply σ ≈ 0.25 (e.g. −0.0225 ± 0.0013 over ~2×10⁵ rows gives σ ≈ 0.0013·√200000/1.96 ≈ 0.30; their ±0.001-scale intervals at ~10⁵ rows give σ ≈ 0.16–0.30). Taking σ = 0.25, resolving a 0.005 delta (interval narrower than the delta, so the true value lands clear of zero) needs half-width ≤ 0.0025, i.e. n ≥ (1.96·0.25/0.0025)² = 38,416 rows. The default `--rows 65536` a domain gives half-width ≈ 0.0019 at that σ, with margin for σ up to ~0.33. The report also prints each run's own `required_rows` for a 0.005 delta at its measured σ, so an under-powered run says so. If your domains are smaller, `--rows 0` scores every cached row and the interval is what it is.

Paired mode refuses the GPU (VRAM expert state would go stale when candidates swap; the candidates must also be alike in kind: two files, or one file under two env switches). Tonight's expert-file comparison, once both files exist and the top-k reference is dumped:

```
zn kld --model RAW --experts-a tonight-old.q4zb --experts-b tonight-new.q4zb --ref-topk ~/data/zinc-scratch/kl-ref --json paired.json --gpu off
```

needs the real-model check before any shipping decision (see the run report).

The goal is not "a 3.55-bit model". The goal is **a model that behaves like 4.5-bit while weighing 16 GB**, and a number that proves it before it is allowed to run.

## Run order: translation first, training only if it fails

The default run **does not train**. Rotation, GPTQ, measured per-expert bit allocation, repack, gate. About 12 minutes.

Training is the **escalation tier**, and it only runs if the gate fails:

```
translate ──► gate ──PASS──► install
                │
               FAIL
                ▼
      promote bits on worst 5% of experts (2 min) ──► gate
                │                                          │
               FAIL                                       PASS
                ▼                                          ▼
      block QAT (5:40) + scale refit (3:50) ──► gate ──► install
```

Why this order is right:

- Mixed-precision PTQ at 3.5 bpw is strong on its own. Q-Strata reached 6.90 PPL at **2.0 bpw with no training** (versus 11.37 uniform), and we are at 3.55 with rotation.
- QAT buys roughly 20–30% of the remaining KL. That matters only if we are sitting near the threshold.
- It is also the largest engineering lift in the project: teacher streaming, straight-through estimators, optimizer states, 4-chunk scheduling. Deferring it shrinks the first milestone by more than half.

Expected KLD by tier, on the same corpus (estimates; measured translation-only is 0.108, above):

| Tier | Time | Expected KLD | Verdict |
|---|---|---|---|
| translation only | 12 min | 0.045–0.055 | ships if ≤0.050 |
| + bit escalation | 14 min | 0.042–0.050 | usually enough |
| + QAT + refit | 22 min | 0.036–0.043 | the "behaves like 4.5-bit" claim lives here |

So the honest promise is: **the default run is translation, and it may well be enough.** The gate decides, not an assumption in either direction.

## Calibration volume (measured 2026-12-09, real model, gate n=1, KL vs BF16)

Calibrating the GPTQ+rotation experts on more balanced text keeps helping. Default is now the
balanced mix (`calib/mix`, built by `tools/calib/mix_fetch.py` + `mix_build.py --tokens`,
default 131072) at 128K tokens:

| calibration | prose KL | code KL | math KL |
|---|---|---|---|
| current default (built-in text) | 0.161 | 0.041 | 0.030 |
| full 40K-token mix corpus | 0.145 | 0.034 | 0.031 |
| 128K tokens of the 257K-token mix | **0.127** | 0.037 | **0.019** |

(source: night/RESULTS.md H2, gate tools ref caveat there applies; modelled/measured numbers
stay separate — the table is measured, the times below are modelled from H2's 2000 s at 128K.)

### Memory-bounded quantization

`zn quant --gptq` (and `scripts/recal.sh`) now stream by default (`--stream DIR`,
`--no-stream` for the old path; GPTAQ/AWQ/AutoRound/`--errors`/`--probe` still use the
in-memory walk). Each expert's Hessian `X^T X` is accumulated in exactly-256-row flushes during the
layer-major walk, the walk's HC streams spill under `--stream DIR` past 65536 tokens, and
each finished layer is checkpointed under DIR (a rerun resumes, walking the checkpointed
layers with collection off so later layers still see the right streams). 256 is `gemm`'s k-block,
with the layer averages summed in the same 256-row block order over rotated rows, so streamed
Grams, averages and codes are bit-identical to the in-memory ones at the same token count
(tiny-model test: streamed vs in-memory Hessians/codes equal, rotated, multi-row chunks;
`--balance` with a cap keeps the first rows past the cap instead of evenly spaced ones, so its counts differ).

Peak RAM (excluding the mmap'd model itself) is

```
65536 tok head (H*hc*4 B) + E experts * (H^2 + I^2) * 4 B Grams + H^2*4 B average
+ 8 workers * O(rows*cols) weights/codes + chunk/state scratch
```

Modelled (arithmetic, not measured) for the real model (H=2048, I=512, E=256, hc=4): the head
is 2.0 GiB and the Grams 4.25 GiB, so ~6.3 GiB plus workers/scratch -- roughly the ~7 GiB
figure before. RAM no longer grows with the token count, but **disk does**: a token's HC stream
is H*hc*4 B = 32 KiB, so the spill file (past the 65536-token head) is ~3.3 GB per 100K tokens
of streams (131072 tokens: 2.0 GiB spilled, 4.0 GiB of streams in all; 512K: 14 GiB spilled).
The earlier "~33 MB per 100K tokens" understated this by ~100x. Per-layer checkpoints sum to
the experts-file size. The old in-memory form was `n*(H*hc + k*(H+I) + H)*4 B` (~29 GiB at 257K tokens,
over the 24 GB cap).

### Night runs: 256K and 512K tokens (exact commands)

Fetch/build the bigger mix first (same sources, permissive licenses only; hashes and
licenses land in the manifest):

```
python3 tools/calib/mix_fetch.py calib/mix-fetch --tokens 262144   # or 524288 for 512K
python3 tools/calib/mix_build.py calib/mix-fetch ~/.zinc/models/raw/tokenizer.json calib/mix-fetch --tokens 262144
TOKENS=262144 OUT=$HOME/.zinc/models/experts-mix256k.q4x scripts/recal.sh
TOKENS=524288 OUT=$HOME/.zinc/models/experts-mix512k.q4x scripts/recal.sh
```

`recal.sh` quantizes (streamed, resumable under `$WORK/stream`) and gates old vs new against
`$REFS` (gate-refs-new). Modelled from H2 (128K = 2000 s quant): **256K ≈ 67 min quant +
~3 min gate, 512K ≈ 133 min quant + ~3 min gate**, both at the same modelled ~6–7 GiB RAM peak
(plus the model's streamed pages inside the 26G scope; disk spill 6 GiB at 256K, 14 GiB at 512K). A killed 512K run resumes from the last
checkpointed layer.

## The ladder (S0–S4)

### S0 — Rotation (seconds)

Apply a 2048-point Fast Walsh–Hadamard Transform to the input dimension of every expert projection, and the inverse on the output side of the previous layer.

Why: extreme weight and activation values are what break low-bit quantization. Spreading them out makes every weight look more like every other weight, which is exactly what a uniform grid wants. This is not an approximation — folded into the neighbouring dense matrices it is mathematically *identical* to the original model at full precision.

Two details that matter:

- Rotate **before** RoPE for the attention keys (RotateKV result: pre-RoPE grouped-head rotation is what keeps 2-bit KV usable; post-RoPE rotation does not).
- Use a *learned* rotation only if free rotation fails the gate. SpinQuant shows up to 13 points of zero-shot difference between random rotations, so a fixed random Hadamard is a lottery ticket. If we need more, FitQuant/PeRQ-style permutation-then-rotate is the cheap upgrade.

### S1 — GPTQ with activation ordering (6 minutes)

Per expert, per projection: Hessian-weighted error compensation, group size 128, asymmetric, act-order.

GPTQ is not optional here, it is the *initialisation* that makes the next stage converge in one epoch instead of ten. Published result: PTQ initialisation before QAT improves final accuracy and cuts training cost.

Output: a working 3.55-bit pack, probably around KLD 0.08–0.10 at this point (*built without GPTQ: 0.108*). **This is the "before" number.** If S2 does not beat it, we stop and investigate.

### S2 — Block-wise QAT (optional, 9:30) — the quality engine

**Only runs if the gate fails.** Everything below is the escalation tier.

This is the stage that turns "3.55-bit model" into "behaves like 4.5-bit".

**Structure.** Chunk-major, not block-major. The calibration set is split into 4 chunks of 250K tokens. Within a chunk, walk the blocks in order and train each student block immediately, while its teacher output is still in the buffer:

```
for chunk in 1..4:
    x = embeddings(chunk)
    for block in 0..39:
        y = teacher_block(x)          # streamed from NVMe, used, discarded
        qat_train(block, x, target=y) # fake-quant + STE, KL objective
        x = y
```

Block-major order ("train block 0 everywhere, then block 1") would require the teacher's block-0 output for all 1M tokens to be resident — 41 GB of activations — or 40 replays of the teacher. Chunk-major needs two 1 GB buffers.

Because only one block is resident, peak memory is set by the block, not the 113 GB model. Our MoE block is 800M parameters, so it is further split into **4 expert groups of 64** (201M trainable parameters each) to fit 8 GB.

**Memory per group:** fp32 master 0.80 + gradient 0.80 + Adam moments 1.61 + bf16 shadow 0.40 + activations 0.30 = **3.9 GB**. Comfortable inside 6 GB.

**Why KL and not MSE.** MSE on the block output weights every dimension equally. What we care about is the next-token distribution. QUASAR (2026) shows loss-aware reconstruction reduces held-out KL by 29% at 2 bits and 10% at 3–4 bits versus MSE-based QAT, with the largest gains exactly where we live.

**Why nobody trains the whole model.** Full QAT needs the whole model's gradients resident. Block-wise keeps QAT-grade adaptation at PTQ-grade memory — the EfficientQAT result (70B, 2-bit, 29.9 GB peak, 41 h on one A100). We have 1/12th of an A100's throughput but 1/40th of the parameters per block, which is how 11 minutes comes out.

**Why one epoch is enough.** The calibration set is 1M tokens by default, and the model already routes them. Each expert sees ~31K of them (1M × 8 routes / 256 experts). That is a lot for a 3.1M-parameter function when the target is its own full-precision self, not a new task.

**Compensators.** For the 128 most sensitive experts, add a rank-8 fp16 low-rank correction on `down_proj`, trained jointly. Cost: 5 MB. This is the LoTA-QAF/ApiQ idea — a small exact-precision escape valve for the weights that refuse to compress. It is 5 MB, it is not counted in the bit budget, and it is the cheapest insurance in the pipeline.

### S3 — End-to-end scale refit (2 minutes)

Now that every weight is a frozen integer, the *only* free parameters are the per-group scales. Train those, end to end, against the teacher's logits on a held-out slice.

Two properties make this cheap and safe:

- The weights never move, so there is no rounding in the graph and no straight-through estimator lie. The gradient to the scales is exact.
- 36.3B parameters / 128 = 284M scales. Too many to train freely. We train a per-tensor and per-expert affine correction on top of them (~0.5M parameters), which is the EfficientQAT E2E-QP structure.

Expected gain: 5–10% KL, for two minutes.

### S4 — Out of scope

Domain LoRA / fine-tuning is explicitly **not** part of `ZInC`. This is an inference engine, not a fine-tuning framework.

## The gates — and they are the point

Gates are measured against the **BF16 teacher** on a held-out set, in the same sampling regime we actually use (temperature 1.0, top-p 0.95). They are also measured against the best pack you could otherwise run.

### Reference points (Unsloth evals, same protocol)

| Pack | bpw | KLD | top-1 |
|---|---|---|---|
| Q8_K_XL | 8.0 | 0.0171 | 95.49% |
| Q6_K_XL | 6.5 | 0.0247 | 94.52% |
| Q5_K_XL | 5.6 | 0.0278 | 94.20% |
| **Q4_K_XL** | **5.0** | **0.0375** | **93.20%** |
| IQ4_XS | 4.2 | 0.0532 | 91.83% |
| UD-IQ3_XXS (best you can run today) | 3.5 | 0.0760 | 89.96% |

### Ship gates

The first six rows run in the **fast gate** at the end of the translation run (~2.5 min). The last four are marked † and run in the **separate verification step** (~15 min), because they require prefilling 256K–1M tokens and that cannot fit in the 30-minute budget.

| Metric | Target | Hard fail | Rationale |
|---|---|---|---|
| Mean KLD | **≤ 0.040** | > 0.050 | Target = Q4_K_XL quality at 3.55 bpw. Hard fail = worse than IQ4_XS, which would mean the pipeline bought nothing. |
| Top-1 agreement | **≥ 93.5%** | < 92.0% | Matches Q4_K_XL. |
| Top-5 containment | **≥ 99.6%** | < 99.3% | This is the metric that matters for sampling. Strata Compact hits 99.5% at 2.13 bpw; we should beat it easily at 3.55. |
| p99 per-token KLD | **≤ 0.50** | > 0.80 | Agentic sessions fail on rare bad tokens, not on the mean. A p99 blowup is invisible in mean KLD and fatal in a 200-step run. |
| Code-slice KLD | **≤ 0.030** | > 0.040 | Your actual workload. Measured on a separate code-only held-out set. |
| Needle @ 256K / 512K / 1M † | **≥ 0.99 / 0.98 / 0.98** | < 0.95 | Gates the KV cache specifically, independent of weights. |
| IFEval † | **≥ BF16 − 1.0** | −2.0 | Instruction adherence survives quantization differently from knowledge. |
| HumanEval+ † | **≥ BF16 − 1.5** | −2.5 | Pass@1 absolute points. |
| 20-step agentic trace † | **≥ BF16 − 2.0** | −3.0 | Custom: run a real multi-step tool-use trace, score completion. This is the only test that sees tail errors compound. |

**Hard fail on any row → the pack is not installed.** The previous pack stays. This is the mechanism behind "never worse": it is not a hope, it is an `if`.

### The escalation loop

If the gate fails, do not throw the pack away and do not add bits everywhere:

1. Rank experts by their contribution to the failing metric (KL attribution per expert, computed during S2).
2. Promote the worst 5% by one level (3 → 4 bits, 2.67 → 3).
3. Re-run S1–S3 **for those experts only** (~2 minutes).
4. Re-gate. Max 3 iterations.

Each iteration adds ~0.15 GB. Three iterations is +0.45 GB, still inside the 3.6 GB RAM headroom. This converges because the damage is concentrated: in every published MoE allocation study, a small fraction of experts carries most of the error.

### What the gate looks like at runtime

```
QUARRY  translation  ·  Qwen4-35B-A3B  ·  zen5-avx512  ·  rtx3070ti
──────────────────────────────────────────────────────────────────
[✓] S0 rotation                        0:04
[✓] S1 teacher+GPTQ+allocate           3:38   KLD 0.052
[✓] repack                             1:57
[✓] autotune                           2:58
[✓] fast gate                          2:29
    KLD       0.0472  target ≤0.0400   MISS
    top-1     93.1%   target ≥93.5%    MISS
    top-5     99.58%  target ≥99.6%    MISS
    p99 KLD   0.51    target ≤0.50     MISS
    code KLD  0.0288  target ≤0.0300   PASS
──────────────────────────────────────────────────────────────────
gate failed on translation only → escalating to QAT (adds 9:30)
```

And on the run where translation passes, the same screen ends one block earlier:

```
pack built → quarry.qpk.new  16.1 GB   total 12:06
gate PASSED on translation alone — no training run
verification queued: needle 256K/512K/1M, IFEval, HumanEval+, 20-step trace
install blocked until verification passes
```

Passing by 0.0009 is not a pass. Any metric within 2% of its limit is flagged and the escalation loop runs anyway — the margin is the product.
