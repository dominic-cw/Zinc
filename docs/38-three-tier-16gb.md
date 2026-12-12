# 38 — Full-quality experts on a 16 GB machine, at 2-bit speed

The default 3.5-bit experts file is 12.97 GiB. On a 16 GB box (GTX 1080 8 GB + 16 GB
DDR4 + NVMe) it does not fit beside the trunk, KV and the desktop, and quantizing it
further to a 9.2 GiB 2/3-bit file costs quality (KL 0.31 against 0.08–0.10 for the
default file, docs/32 §4). The owner's call: keep the quality, keep the speed a 2-bit
pack would give. So the experts stay at 3.5 bits and are placed in three tiers by how
often they are routed (docs/26 §12 replay curves, `xfreq` counts):

| Tier | Where | Sized by | Holds |
|---|---|---|---|
| 1 GPU | VRAM expert cache (`xcache.zig`, LFU) + resident layers | `placement.zig` from free VRAM | the hottest experts |
| 2 RAM | `xtier.zig` partial copy in anonymous memory | `--ram`/`--lite`/`--ram auto` budget, else free RAM minus margin, one conversation and the PLE room (`xtier_plan.zig`) | the next hottest |
| 3 SSD | the file mapping, read on demand | the experts file on NVMe | the cold tail |

Every tier holds the same bytes, so an output is bit-identical whichever tier serves
an expert (the tiny-model test in `xtier_test.zig` decodes the same tokens file-mapped,
tiered, and all-in-RAM). No requantization anywhere; the opt-in KL probe
(`zn bench xtier-kl`) is documented at the end, for completeness only.

## 1. GPU tier on an 8 GB card

`placement.zig` already gives the cache the room: on 8 GiB free VRAM the plan is the
int8 trunk (2.21 GiB), the 32K mirror (~0.85 GiB), 700 MiB headroom, and the expert
cache takes the rest — 4,352 MB in 256 MB steps, 83 slots a layer; with MTP's head
and mirror first, 3,328 MB, 64 slots. That is the planned ~3–4 GiB, like llama.cpp's
4 GB expert cache. With less free (a desktop using some), 3,840 MB / 74 slots at
7.5 GiB free. `xtier3.zig`'s test pins these numbers. The cache's own LFU policy
(`xslots.zig`, counts halved every 64 tokens) does the adapting; putting the hottest
83 of 256 experts in VRAM serves, by construction of the replay curve, the large
majority of routed uses.

## 2. RAM tier

`--ram N` / `--lite` (docs/36) splits one budget; `--ram auto` (new) sizes it from
free RAM at load, so a 16 GB box with the desktop already holding its share plans the
tier the free-RAM path would. On the real model's sizes, 13 GiB free (16 GB total
less ~3 GiB of OS/desktop): 7.76 GiB resident (60% of experts), as `xtier_plan` has
long planned; `--ram 16` gives 11.76 GiB. `xtier.zig`'s driver (2 s rounds) copies
routed experts in, hottest first, while the budget has room: 256 MB a round, up to
1 GiB while far from full but never more than 500 ms of copying a round. It drops
nothing under budget and never copies an expert that was not routed. Scores decay by
routed uses (half-life 4 uses an expert), not by time, and serve seeds them from the
last session's saved counts (`xfreq`). When full, a resident expert is **swapped**
out only for one that beats it by the **hysteresis** (`Tiers.hyst`, default 0.5,
`ZINC_XTIER_HYST` to tune, 0 for a lead of one use): it stays while its score is at
least half the candidate's, so a fluid conversation does not swap two near-equal
experts every round (each swap is a full copy in, a remap out). The rewrite (12-11)
replaced a round that dropped under budget and filled ties in file order: in replay,
SSD expert reads a token at steady state fell from 13.7 / 23.2 to 4.8 / 8.8.

Copies stop short of `vm.max_map_count` (each copied expert can add 8 mappings;
Debian's default 65530 holds about 6,100), counted from `/proc/self/maps`, with one
line naming the sysctl; at the limit the tier still swaps. The experts' file views
use the kernel's read-around; `ZINC_EXPERTS_RANDOM=1` advises them `MADV_RANDOM`
instead (8x slower per cold expert in a probe; for A/B runs only).

## 3. SSD tier and the layer-ahead prefetch

Cold experts fault in from the file. Two readers keep them off the critical path:

- `xtier.note` issues `MADV_WILLNEED` (now `POSIX_FADV_WILLNEED` on the mapping's fd,
  `filemap.advise`) for a cold expert's ranges when it is routed, so a layer's misses
  load together (measured standalone in docs/36: 2.6 GB/s at 8 in flight against
  0.31 GB/s one fault at a time; labelled synthetic there).
- The GPU-trunk decode's next-layer predictor (`prefetch.zig`: score layer L+1's
  router from layer L's MoE input while the GPU runs L+1's mixer; 57% top-8, 72%
  top-16 recall measured, docs/26) now turns itself on in **advise mode** when a
  partial RAM tier exists: the toucher threads `fadvise(WILLNEED)` the predicted
  ranges instead of touching them, so the kernel reads them from NVMe in parallel
  while the current layer runs, and the expert is usually resident by its layer.
  `ZINC_PREFETCH=0` (via `ZINC_PREFETCH_OFF`) still disables it; `ZINC_PF_MODE=advise`
  forces the mode. The prediction never changes a result — reads only. With no partial
  tier, the unset default is load mode only for fully resident experts on 8+ physical
  cores (`prefetch.zig` `defaultOpts`/`Slot.get`); file-mapped experts get none.

## 4. Replay numbers (modelled and measured, labelled)

`zn bench xtier` replays a route trace through the three tiers (`xtier3.zig`):
GPU set = hottest per layer, RAM set = next hottest within its byte budget, the rest
SSD; both re-picked from decayed counts every 128 steps. The SSD-hidden share is
*modelled* at the predictor's measured 72% top-16 recall (one draw per layer group);
the tier hit rates are the replay's own counts on the trace.

Synthetic trace (the generator `zn bench xcache --gen` uses, 4,096 tokens, 40×256,
top-8; this box, 2026-12-08):

| | GPU | RAM | SSD | SSD hidden (modelled) |
|---|---|---|---|---|
| 8 GiB VRAM free, 13 GiB RAM free (the 16 GB box) | 79.2% | 16.6% | 4.2% | 99.9% of SSD reads, 0.01 blocking/token |

The hidden figure is the model's own arithmetic (recall 72% per layer group, and the
groups that miss are mostly already predicted by last-token stickiness in the
generator) — treat it as "modelled", per the standing rule. The measured predictor
recall and the measured SSD read rates are the inputs; the product is not measured
until the night runner (§6) runs.

## 5. Last resort (not built): a 2-bit cold copy

Only if the tiers cannot reach the target: a lower-bit copy of just the coldest
experts, gated by a printed KL. The probe exists (`zn bench xtier-kl`, tiny model,
whole-model BP2/BP2 against the default — an upper bound for a cold-only copy):

```
cold-copy probe (tiny model, whole-model BP2/BP2 vs default BP3/Q4, 16 greedy tokens): mean KL 0.3044, max 0.4181 nats (measured here, tiny model)
```

It is off by default and nothing loads it. On the real model the gate would be
`zn kld` against the 3.5-bit reference, coldest quarter only; docs/27's ladder
(2/3-bit at KL 0.31 whole-model) suggests a cold-quarter copy lands far below that,
but that is a guess until measured — which is why it stays a probe.

## 6. Real-model check for the night runner

`scripts/xtier16_bench.sh` — three runs, MemoryMax=15G, `ZINC_ISA=avx2`,
`ZINC_PTX=61` (the GTX 1080's sm_61 PTX):

```
A tiers:   --ram auto     (GPU cache + RAM tier + prefetched SSD tail)
B target:  (no --ram)     all experts in RAM — the speed to match
C --lite:  --ram 8        the documented lite budget
```

Report tok/s and major faults for each; B is the target, A is the product. If A's
blocking SSD reads/token (from `ZINC_ROUTE_PREDICT` stats at exit) are not near
zero, widen the prefetch (`ZINC_PF_MODE=load`, more `ZINC_PF_THREADS`) before
touching quality.

## 7. Tests

- `xtier3.zig`: the 8 GB plan (≥2.5 GiB cache at 8 GiB free, with and without MTP),
  the 16 GB RAM tier size, and a synthetic-topic-shift replay (promotion on the
  shift, GPU/RAM/SSD split, prefetch hiding at the modelled recall).
- `xtier_test.zig`: tiny-model decode bit-identical all-in-RAM vs tiered (a quarter
  resident) with hysteresis on and advise prefetch forced.
- `xtier.zig`: the hysteresis predicate itself.
