# 26 — A conductor: scheduling, threads, batching and memory budgets

The question: can one runtime scheduler improve threading, batching and cross-GPU work, and
can it give RAM back when the desktop needs it and take more when RAM is free?

Short answer. One stream on one machine is already at its ceiling: one token reads ~435 MB of
experts. The gains are elsewhere:

- keep the CPU reading expert bytes while the GPU works, which needs two or more
  conversations at once;
- stop the desktop's swap from slowing decode, and stop decode from pushing the desktop into
  swap;
- give VRAM back before a desktop app runs out.

Multi-GPU applies to neither machine today.

Written 2026-12-07 against main (135e116) and the batching branch
(`worktree-agent-a7d3dc0fb6b088ef3`, head ed3b41c, not merged). Nothing here is measured
unless marked. Labels used below:

- **measured**: from `21`/`22`, or tested on this box today;
- **derived**: arithmetic from measured or published sizes;
- **guess**: no basis beyond judgement.

The three source documents are research input, not specifications:

- **R**: "ZINC — Engineering audit & research roadmap", 7 December 2026, revision a76d1f6.
- **T1**: TurboQwenFare Master v1.
- **T2**: TurboQwenFare Master v2. T1 and T2 share section numbers 1-114.

TurboQwenFare targets Qwen3.6 with experts streamed from SSD under a 4 GiB budget, mainly on an
M4. Our experts sit in RAM and run on the CPU. Its I/O machinery does not transfer; its
memory-accounting discipline does.

## 1. The budget we schedule against

| Fact | Value | Label |
|---|---|---|
| Decode, 39-token prompt | 52.6-54.1 tok/s (~19 ms a token), GPU attention | measured (`22`) |
| Prefill, 8K prompt | 242-254 tok/s | measured (`22`) |
| Expert bytes a token | ~435 MB (320 experts x 1.36 MB) | derived (`24`) |
| CPU expert phase | ~8 ms a token at ~54 GB/s | derived (`24`); "bound by DRAM or by unpacking" is still open (`24`, tension) |
| GPU trunk + copies + waits | the other ~11 ms | derived (19 - 8) |
| Phases | strictly serial within a token: while the GPU runs, the CPU's DRAM stream is idle, and the reverse | `24`, `11` §1 |
| CCD read ceiling | ~64 GB/s at FCLK 2.0 GHz | published (`24`) |
| Handoffs | ~52-78 waits a token, CUDA graphs between copies | `11`, `devstep.zig` |
| CPU | 8 cores, SMT siblings are CPU i and i+8, one CCD, 32 MB L3 | measured (lscpu) |
| RAM today | 30 GiB total, 14 GiB available, 17 GiB of swap in use | measured (`free`, 2026-12-07) |
| VRAM today | 2.4 GiB in use at the time of writing (owner reports ~3.5 GiB for the desktop at busy times) | measured (nvidia-smi) |
| PSI | `/proc/pressure/memory` present; unprivileged poll triggers work with a 2 s window; a 1 s window is refused (EINVAL) | measured (kernel 7.3.7) |
| Locked-memory limit | `ulimit -l` = 8 MiB in the owner's shell: the experts' `mlock2` fails. Raised to 16 GiB on 2026-12-07 (new logins) | measured |
| cgroup | zn runs in a systemd app scope; `memory.events`, `memory.pressure`, `memory.high` exist on the user service | measured |

The one ceiling that matters: **CPU DRAM bandwidth divided by the unique expert bytes each
token needs.** A scheduler can raise throughput only in three ways. It can keep that stream busy
all the time, reduce the unique bytes, or move bytes to VRAM. It cannot make one stream's token
faster than ~8 ms of expert reads plus whatever part of the GPU half is not overlapped.

### What the startup plan gives each box

Hand-run through `placement.zig` (`headroom` 700 MiB, mirror 21,760 B a token, an expert in VRAM
1.62 MB, a whole layer 415 MB, `min_slots` 16). The arithmetic is derived; the free-VRAM inputs
are a guess for the 16 GB box.

| Box | Free VRAM | Trunk | Attention mirror | Resident expert layers | Expert cache |
|---|---|---|---|---|---|
| 3070 Ti, desktop at 3.5 GiB | ~4.5 GiB | int8 (2.21 GiB) | full 32K (0.83 GiB) | 2 | off (nothing left) |
| 3070 Ti, desktop at 2.4 GiB | ~5.6 GiB | bf16 (4.31 GiB) | ~32K tokens (short of the full 40K) | 0 | off |
| 4070 Ti Super, guess ~1 GiB desktop | ~14.5 GiB | bf16 | full | ~22 of 40 | off |

So on the 8 GB card the expert cache is usually off, and VRAM elasticity is about the trunk
tier, the mirror and up to two resident layers. On the 16 GB card about half the layers keep their
experts in VRAM, and the CPU half of a token shrinks to roughly 18/40 of 8 ms (derived, not
measured). Overlap and batching therefore have different payoffs on the two boxes. Nothing has
been measured on the 16 GB box.

## 2. What exists now

| Piece | Where | State |
|---|---|---|
| Startup placement plan (VRAM: trunk tier, mirror, MTP, resident layers, expert cache; RAM: experts copy, slots, PLE cache) | `src/engine/placement.zig` | built; decided once, never revised |
| Expert pool: one job at a time, caller counts as a worker, ~0.5 ms spin then futex, pinning on by default (worker i on physical core i, both SMT siblings, from sysfs; the caller free; `ZINC_PIN=0` off, `ZINC_PIN=cpu` the first sibling only) | `src/engine/pool.zig` | built |
| Process nice | `preflight.zig` -> `zinc_set_high_priority`; per-thread roles in `src/gov/prio.zig` | decode threads unchanged; helper threads nice +10 (§10) |
| Experts locked as they fault in (`mlock2` MLOCK_ONFAULT); else an anonymous 2 MB-page copy if RAM holds file + 4 GB; else file-mapped | `src/cli/load.zig` `attach`, `toRam`, `lockExperts` | built. File-mapped under pressure measured 4-8 tok/s against 12-23 for the copy (older figures, `load.zig` comment). **On the owner's box today the lock fails (8 MiB limit), and the copy is refused (14 GiB available < 13 + 4 GiB), so the experts run file-mapped: the slowest mode under pressure.** |
| Session slots: RAM budget = half of free RAM after load, LRU eviction, refuse before evicting | `src/server/slots.zig` `defaultBudget` | built; `setBudget` lets the governor drop idle slots (§10) |
| PLE row cache: default 512 MB, at most 1/8 of available RAM, committed a page at a time | `src/engine/ple_cache.zig`, `load.zig` `pleCache` | built; `setWays` shrinks and grows it by ways (§10) |
| PLE read-ahead helpers (decode) and prefill warmers | `ple_ahead.zig`, `ple_warm.zig` | built |
| VRAM expert cache, fills after the step (graph-stable) | `xcache.zig` | built; no resize |
| Prefill experts streamed to the GPU; ring freed after each prefill and asked for again | `xpf.zig`, `xpf_stage.zig` (e73ab66) | built; the one existing case of VRAM given back |
| Attention mirror grows with the context | `attn_dev.zig` | built; grows, never shrinks |
| Cross-layer expert prefetch into L3 (router L+1 on x_L) | `prefetch.zig` (36e376f) | built, opt-in, no real-model figure |
| Disk prompt-state cache (~20 KiB a token + ~60 MB) | `disk_cache.zig` | built; writes on the serving thread |
| Continuous batching: one thread owns the model; each tick runs one prefill chunk or one decode step for every stream; time shared evenly (`owed`); prefix cache 256 MB | branch: `src/server/scheduler.zig`, `lane.zig`, `prefix_cache.zig` (656ef06, ed3b41c) | built on the branch, unmerged, no tok/s figure recorded |
| n streams through one pass: trunk batched in VRAM; routed experts once a layer over the union of rows; attention per stream on the CPU (the mirror is skipped) | branch: `batch.zig`, `batch_dev.zig` (8721676, c03465a) | built on the branch; `--spec`/`--mtp` bypass it (60c66ae) |
| Multi-GPU | `src/gpu/pool.zig` (discovery and a proportional layer split, used only by the wizard); `cuda_hal.c` holds one global context `G.ctx` bound per thread | not built: GPU-03/HW-01 are open |
| PSI, cgroup events, VRAM polling while running | `src/gov/` | built (§10) |

## 3. Ideas in the three documents

"Have it" cites the evidence. "Verdict" is ours.

### R (the audit)

| Idea | Section | Have it | Verdict |
|---|---|---|---|
| Resource planner from free VRAM/RAM, cgroups, measured bandwidth; `--vram-budget`, `--ram-budget` overrides; "replan on pressure at safe boundaries, shrink optional caches" | §7 VRAM-aware planning, HW-05 | Planner yes (`placement.zig`), cgroup headroom yes (`load.zig`). Replanning, live shrinking and budget flags: no | The replanning part is the core of §5 below |
| "Physical VRAM is not free VRAM" | §7 | yes: the planner reads free VRAM | Keep. It must also be re-read while running (§5.2) |
| Bounded scheduler: per-request sessions, shared prefix pages, continuous batching, chunked prefill, cancellation, fairness, admission, backpressure | §10, PF-12 | Sessions, cancellation, queue caps: main (`22` API-03, API-04). Batching and prefix sharing: branch only | Take it, but continuous batching (lockstep) is not the first tool here (§6) |
| Interleave decode with bounded prefill work, starve neither | PF-12 | branch: even time sharing (`owed`) | Refine with deadlines (§6.2) |
| Split CPU/GPU expert work by measured completion time | PF-05 | partly: `ZINC_XPF_CPU` share, fixed | A conductor can set it per chunk. Small gain (guess) |
| Memory-aware chunk size; allocation failure shrinks the tile | PF-10 | no (fixed 256/512) | Cheap once a governor exists |
| KV tiers host/GPU/NVMe with migration; "cold page eviction means moving it, not forgetting it" | §5 | host pages yes (KC-04); GPU mirror yes; NVMe tier no; `disk_cache` saves whole prompt states | Slot hibernation (§5.1) is the cheap version |
| Inference on dedicated threads; CUDA context bound on every thread that calls in | MEM-12 | fixed (`22`, the `serve` row: each HAL entry binds the context per thread) | done; the conductor keeps all GPU work on one thread anyway |
| VRAM reserve covering scratch, cache growth, graphs, desktop; retry a smaller plan on failure | GPU-09 | fixed reserve (`placement.headroom` 700 MiB) and a startup plan; no retry while running | the VRAM governor (§5.2) |
| Per-device, per-stream profiling state | GPU-15 | no (global `gpu_prof`) | needed only with a second device |
| Double-buffered pinned staging, copy/compute overlap | PF-04 | yes: `xpf_stage.zig`, ~100% overlap in `zn bench experts --prefill-gpu` (`22`) | done |
| Expert-cache quotas by latency saved; trace replay | Q-08 | planned (`01` D20) | after the bit-faithful kernel |
| Topology-based pinning, adaptive worker spin, NUMA scheduling, measure DRAM bandwidth under load | Q-09 | pinning opt-in, fixed spin; NUMA does not apply (one CCD, `24`) | Thread roles (§5.3); measure first |
| Multi-GPU: layer, expert, tensor parallelism, prefill/decode split | §7 options, HW-06/07/08, PF-14 | no | §7. Neither box has a second GPU |
| Per-device contexts, no global shutdown | GPU-03, HW-01 | no: one global context | Prerequisite for any multi-GPU |
| Remote prefill worker | R-13 | no | §7, research |
| MTP adaptive depth, off when it loses | MTP-05 | partial: `spec.zig` pauses drafting under a low accept share | Belongs in the conductor (§6.3) |
| Baseline 30.9 tok/s decode, 65 tok/s prefill | §1 | stale | Now 53 and 245 (`22`) |

### T1 and T2 (TurboQwenFare)

| Idea | Section | Have it | Verdict |
|---|---|---|---|
| One memory broker; every large allocation holds a lease with an owner tag and a class (Fixed, Protected, Elastic, Transient) | T1 §37, T2 §128, A2 | no: each subsystem sizes itself once | **Take.** It is how "free RAM, request more" stays correct |
| Pressure algorithm: reclaim transient, then elastic caches by value per byte, then demote context; fail with an explanation, never exceed the budget | T1 §38, T2 §130 | no | **Take the order, adapted** (§5.1). Their trigger is a self-imposed 4 GiB wall; ours is the OS's pressure |
| Loss order: safety reserve and correctness state last, speculative buffers and diagnostics first | T2 §131 | no | **Take** (§5.1 table) |
| One pressure coordinator; never call reclaimers under the accounting lock; reclaimers only release | T2 §129 | n/a | **Take.** Simpler for us: the conductor thread is the only thread that changes model memory |
| OS-observed footprint checks (RSS, pinned, device bytes), peaks during transitions | T2 §132, §245 | `zn bench model` records machine facts and marks loaded runs INVALID (`22`) | **Take** for the governor's tests |
| Continuous value-per-byte allocation instead of fixed cache sizes | T1 §39 | no | Right idea; on the 8 GB box nearly moot (the cache is off) |
| Global expert cache keyed by tile, value = P(reuse) x saved latency / bytes | T1 §41, T2 §138 | no: per-layer fixed quota by decision (`01` D24) | Not now. With 0-4 slots a layer, size matters more than policy (`24`) |
| Cache trace simulation before policy changes | T2 §139 | planned (`01` D20) | Keep as planned |
| Parallel miss filling (+28% in NVMAI), I/O priority queues, coalescing, read-ahead control | T1 §43, T2 §140-142 | n/a | Poor fit: our misses run on the CPU from RAM, with no SSD reads. The +28% is an SSD figure. `21` shows read-ahead (MADV_WILLNEED) hurting under pressure |
| Shared expert overlapping routed work | T1 §44 | yes: the shared expert runs beside the routed ones (`devstep.zig`, `ZINC_SERIAL_SHARED` A/B) | done |
| Predictive prefetch with an online controller that turns it off when wrong | T1 §45 | `prefetch.zig` pauses under `ZINC_PF_MIN`% hits | It has a controller. Its 7% figure (copying routes, `12` R1) is a different predictor from ours; ours is unmeasured on the real model |
| Online controller retuning live parameters | T1 §46 | no | **Take, narrowly:** MTP on/off, prefill share, cache sizes. Not kernel switching |
| SSD write discipline | T1 §47 | `disk_cache` keeps the newest N, writes a temp file then renames | Add low-priority background writes (§5.3) |
| Single active request in v1, FIFO, no priorities | T1 §25, §75; T2 §213 | main is like this; the branch goes further | Superseded by the branch |
| MTP as a schedule candidate, on only when it pays; count unique expert bytes per accepted token | T1 §68 | partial (`spec.zig`) | **Take** (§6.3) |
| "Idle cores are not free compute" (NVMAI CPU drafting) | T1 §56 | consistent with `21` | Keep in mind for helpers on SMT siblings (§5.3) |
| Per-machine profile of measured choices | T1 §77, T2 §220 | decision `01` D22; `~/.zinc/perf/history.jsonl` | The governor's watermarks belong there |
| KV precision demotion under pressure, only to certified precisions | T2 §162 | NVFP4 KV opt-in, not KL-checked on the real model (`22`) | Not a pressure action until the KL check passes |
| Thermal adaptation, Metal I/O queues, GDS | T1 §53, §21; T2 §253 | n/a | Does not apply (desktop, CUDA, GeForce) |
| Session state machine (Queued, Prefill, Decode, CancelRequested ...) | T2 §133 | the branch's tickets (`lane.zig`) carry the same states implicitly | fine as is |
| Per-token stage accounting; overlap contract: at most one earlier layer's routed work pending; an `ExpertPlan` pins hits and reserves miss slots until GPU completion | T2 §134-136 | stage timing yes (`round_dev`, `mtp` timing fields); fills claim a slot only when they land (GPU-11 fix, `22`); deeper pipelining measured slower and output-changing (`12` R3) | keep ours; the transaction rule is what GPU-11 already does |
| Prefill chunk shrinks when memory is short | T2 §152 | no | take, with PF-10 |
| KV pages to an SSD backing store | T2 §156, §168 | no (whole prompt states in `disk_cache`) | slot hibernation first (§5.1); page-level later |
| MTP records: unique experts in the draft union, extra expert bytes, net accepted tok/s; off when net benefit is negative | T2 §172 | `round_dev` counts slots and distinct experts | take the net-benefit rule (§6.3) |
| Cooperative cancellation at safe boundaries; resources freed after pending GPU work drains | T2 §214 | yes: chunk hook and client checks (`22` API-03, ed3b41c) | done |
| Inference on dedicated threads, control plane apart | T2 §232 | yes (branch: one model thread; HTTP threads stream) | done |
| Phases: global cache broker, tiled experts, statistical prefetch, hard 4G broker certification | T2 §293-296 | no | broker certification ideas taken (§5); the rest fit SSD experts |
| Multi-GPU, PSI, SMT, thread affinity, continuous batching | — | — | T1/T2 do not cover these. Our design does not come from them |
| Not tabled | T2 §115-127, §143-151, §173-231 | — | formats, Metal, reference math, retrieval, APIs: read by heading only, no scheduling content |

### Contradictions to state plainly

- `11` §10 and `24` §5 reject plain continuous batching for one user. The branch builds it, and R §10 asks for it. Both can hold: lockstep batching is for several agents at once, and it costs each stream speed (§6.1).
- `01` rejects cross-layer prefetch on TurboQwenFare's 7%. `prefetch.zig` is built with a different predictor (Fate reports ~79-84%, `24`). No real-model figure decides it yet.
- T1 §42 and `12` say LRU beat LFU by 36% in traffic. T2 §138 makes decayed LFU its baseline. TurboQwenFare disagrees with itself; our trace replay must decide.

## 4. The conductor

One thread owns the model, as on the branch. It becomes the owner of three things:

- the **lanes**: the CPU expert pool, the GPU stream(s) and copy stream, the helper threads;
- the **leases**: every large RAM and VRAM allocation, each with a reclaim hook;
- the **queue** of work items, ordered by priority and deadline.

Only the conductor thread resizes model memory, and only between ticks, never inside a step.
Helpers still touch some of it: PLE read-ahead writes the row cache under per-set spin locks.
A shrink takes those locks or pauses the helpers first. CUDA graphs see buffer changes only at those
boundaries. Mid-step fills once caused 1,725 re-recordings in 120 tokens (`22`).

### 4.1 Lanes

| Lane | Resource | Who drives it |
|---|---|---|
| CPU | the expert pool (DRAM stream) | a CPU-lane thread that calls `pool.run`; today the conductor is the pool's caller |
| GPU | one CUDA stream per device context, plus the copy stream | the conductor (launches, copies, event waits) |
| I/O helpers | PLE read-ahead, prefill warmers, prefetch | existing helper threads |
| Background | disk-cache writes, prefix-cache inserts, stats | one SCHED_IDLE thread |

The key change from today: the GPU lane and the CPU lane must make progress at the same time
for different streams. `pool.zig` runs one job at a time and counts its caller as a worker. A
second thread can call `run` only if the conductor stops being that caller. Either a CPU-lane
thread owns `pool.run`, or the pool gains a submit/wait split. One job at a time stays: the
CPU lane is serial anyway.

### 4.2 Work items

| Item | Lane | Priority | Deadline | Pre-emptible | Notes |
|---|---|---|---|---|---|
| Decode step, one stream or a lockstep group | GPU then CPU, per layer | 1 | TPOT target (e.g. 50 ms) | between tokens | the half-step per layer is the unit of overlap (§6.1) |
| Speculative round | as decode | 1 if the controller says it pays, else not issued | as decode | between rounds | `round_dev.zig` |
| Prefill chunk | GPU (trunk, xpf experts) + CPU (attention, CPU expert share) | 2 | TTFT target | between chunks (the branch's chunk hook) | slice size from the deadline, not fixed |
| xcache fill | GPU copy | 3 | after the step | yes | already after the step |
| PLE gather (next token) | I/O helper | 1, but off the critical path | before the PLE layer | no | `ple_ahead.zig` |
| Expert prefetch to L3 | idle CPU cores during the GPU half | 4 | next layer | yes | only if §8 shows it pays |
| Prefix-cache insert | background | 4 | none | yes | memory comes from the governor |
| Disk-cache write | background, SCHED_IDLE | 5 | none | yes | after the reply is sent |
| Governor action (shrink or grow) | conductor, between ticks | 0 when red, 5 when growing | — | — | §5 |

## 5. Memory and threads

### 5.1 RAM: give back under pressure, take more when free

**Signals.** In order of trust:

- **PSI.** Poll a trigger on `/proc/pressure/memory`, for example `some 500000 2000000` (500 ms
  stalled in a 2 s window). Tested unprivileged today; a 1 s window is refused. Also read
  `avg10`/`avg60` for state.
- **MemAvailable** against a target: `placement.ram_margin`, 4 GiB.
- **Swap traffic**: `pswpin`/`pswpout` deltas in `/proc/vmstat`. Swap *in use* is not a signal;
  17 GiB sit there idle today.
- **Our own cgroup**: `memory.events` (`high`, `max`) and `memory.pressure`, when a limit is set.

**States.**

- **Green**: no stall, MemAvailable above target + 2 GiB for 30 s.
- **Yellow**: MemAvailable below target, or `some avg10` > 5%.
- **Red**: the trigger fires, or swap-in climbs during a step.

Hysteresis on every edge (guess at the numbers; they go in the machine profile). On red, admit
no new slot allocations: queue, or 503/529 with Retry-After as today (`22` API-03).

**Loss order** (first to give, last to give). zn's RAM on the 30 GB box (derived from
`placement.zig`, `slots.zig` `defaultBudget`, `load.zig`):

- experts 12.97 GiB;
- slots: half of free RAM, clamped to N full conversations. At 3 sessions and 32K that is
  ~0.76 GiB each, ~2.3 GiB in all;
- PLE cache ≤ 0.5 GiB; prefix cache 0.25 GiB (branch); MTP experts ~0.4 GB.

**How much the governor can free.** While generating: about 3 GiB (items 1-4: idle slots, PLE
and prefix caches, transients). When idle: up to 13 GiB more, by unlocking the experts
(item 5). So the large, cheap win is the idle unlock. Live cache shrinking is small and costs
more.

| # | What | Size | Shrink | Grow back | Cost of losing it | Built? |
|---|---|---|---|---|---|---|
| 1 | Transient: xpf pinned staging, scratch, dirty disk-cache pages | 100s of MB | free; `fdatasync` + `POSIX_FADV_DONTNEED` after a disk-cache write | on demand | none | xpf ring is freed after prefill; the rest no |
| 2 | Prefix cache (branch) | 256 MB budget | drop LRU entries | raise the budget | re-prefill a shared prefix (seconds at 245 tok/s) | no live budget |
| 3 | PLE row cache | ≤ 512 MB | drop ways per set, `MADV_DONTNEED` the freed pages | add ways | rows re-read from the extract; the read-ahead hides most of it (guess) | no |
| 4 | Idle session slots | 20 KiB a token + 120 MB each (BF16) | hibernate: write in `disk_cache` format, free the State | restore on the slot's next request | one state read (~0.2-0.8 GB, ~0.1-0.3 s from NVMe, derived) | format yes, hibernation no |
| 5 | Experts when the server is idle (locked mode only) | 12.97 GiB | `munlock` after N idle minutes; the kernel reclaims only if it needs to | `mlock2` ONFAULT at the next request; refaults only what was evicted | first token slow while evicted pages come back (NVMe, seconds, derived) | no |
| 6 | Active stream KV, GDN state, experts while generating | — | never | — | correctness or a 2-4x slowdown | protected |

Notes:

- In anonymous-copy mode, item 5 does not apply. Pages could only go to swap, which is worse
  (`load.zig` comment). Locked file mode is the elastic one.
- **On the owner's box the experts are neither locked nor copied today** (§2: 8 MiB memlock
  limit, 14 GiB available). They are file-mapped. The kernel already reclaims them under
  pressure, with no control, mid-token. The first step costs no code: raise the memlock limit
  (`load.zig` prints the `limits.conf` line). The experts then stay locked while generating, and
  item 5 gives them back when idle.
- NVFP4 KV as a pressure demotion (T2 §162) waits for its real-model KL check (`22`).
- **Growing back is the "request more" half.** In green, raise budgets in steps: PLE cache
  first (it pays every token), then the prefix cache, then the slot budget. `slots.zig`'s fixed
  "half of free RAM" becomes the governor's current grant.

### 5.2 VRAM: the desktop grabs memory too

`cuMemGetInfo` free memory is read between tokens. It costs microseconds; once a second is
plenty (guess). When free memory falls while our own leases are unchanged, another process is
allocating. We assume the Linux driver does not page our allocations out for that process
(to verify). The other app then fails or stutters, so we must give memory back before free
memory reaches zero. The watermark is `placement.headroom` (700 MiB) plus a margin.

| # | What (first to give) | Free | Cost | Built? |
|---|---|---|---|---|
| 1 | xpf ring | per layer ≥ 348 MB | prefill falls back to the CPU (chunks the budget refuses) | freed after each prefill (e73ab66); add a refuse-on-yellow check |
| 2 | Expert cache slots | 1.62 MB each | fewer hits | no resize |
| 3 | Resident expert layers | 415 MB each | that layer's experts move back to the CPU (+~0.2 ms a token each, derived) | no |
| 4 | Attention mirror layers | 21.8 KB a token over 10 layers | the dropped layers attend on the CPU (all on the CPU: 37 vs 50 tok/s at 8K, measured) | no (grow only) |
| 5 | Trunk tier bf16 -> tiered -> int8 | 0.87 / 1.28 GiB | KL vs bf16 0.001 -> 0.017 -> 0.027 (measured, `22`); re-upload takes seconds | no; only between requests |

Constraints:

- **Graphs.** Every change happens at a token boundary (items 1-2) or a request boundary
  (3-5). Graphs that point at moved buffers are re-recorded (MEM-02). Count the re-records and
  their time.
- **Output depends on the cache.** With the cache on, KL rises ~0.015 and greedy runs stop
  being identical (`22`). An elastic cache makes output depend on what the desktop is doing.
  Gate cache elasticity on the bit-faithful GPU expert kernel (`24` rec. 2). Resident layers
  likely share the same 4-bit-row path; check that.
- **On the 8 GB box,** items 3-5 are what move (the cache is usually off). On the 16 GB box,
  item 3 holds ~22 layers, so shrinking costs decode speed a layer at a time. That is graceful.

### 5.3 CPU threads

Facts: 8 cores, siblings i/i+8, one CCD. Expert decode is near a bandwidth ceiling; the open
question in `24` is whether that ceiling is DRAM or unpacking. Pinning stays opt-in, because a
pinned thread cannot leave a core the desktop is loading (`pool.zig`).

| Role | Threads | Placement | Priority |
|---|---|---|---|
| Expert workers | as many as reach the bandwidth ceiling (8 today; measure 5-8, §8) | one per physical core; if pinned, to the core's sibling pair {i, i+8}, not one logical CPU | normal, process nice as today |
| Conductor (GPU feeder) | 1 | its own core if 7 workers reach the ceiling; otherwise a sibling | normal; it waits on events, so it must not spin long on a worker's core |
| PLE read-ahead | 1-2 | siblings | normal (critical path, mostly I/O wait) |
| Prefetch, prefill warmers, xpf staging | as now | siblings | nice +10 |
| Disk-cache writes, prefix inserts, stats | 1 | any | SCHED_IDLE (per thread via `sched_setattr`, no privilege needed) |
| HTTP connection threads | per connection | any | normal; they only stream text |

SMT: if the expert kernel is unpack-bound, a busy sibling slows its core's worker; if it is
DRAM-bound, it costs little. The A/B in §8 decides. Per-thread nice and SCHED_IDLE are cheap
and safe either way.

## 6. Batching across clients

### 6.1 Overlap first, lockstep second

Two ways to serve n conversations:

- **Lockstep** (the branch). One pass for all n. The trunk is batched on the GPU (nearly flat
  in n); experts run once a layer over the union of rows. Unrelated conversations share few
  experts. Adjacent tokens of *one* stream reuse 0.48 of their experts on Qwen3-30B (Expert
  Bytes, `24`); on our model family an accepted draft pair needs 20.81% fewer bytes
  (`11` §2, o ≈ 0.42). Unrelated streams share less (guess: ~10%). So expert bytes grow almost n-fold, and attention runs on the CPU
  per stream on the branch (no mirror).
- **Ping-pong** (dual-batch overlap, OSDI'26, `24` §5). Two streams step half a layer apart:
  while the GPU runs stream B's mixer, the CPU runs stream A's experts. Expert bytes do not
  grow; idle time shrinks.

Estimates from the ~8 / ~11 ms split. Ping-pong figures are derived upper bounds. Lockstep
figures are guesses: they assume a flat batched trunk and ~10% overlap, and leave out the
branch's per-stream CPU attention, which makes them optimistic.

| Streams | Lockstep (branch) | Ping-pong | Lockstep pairs, ping-ponged |
|---|---|---|---|
| 1 | 53 tok/s | 53 | 53 |
| 2 | ~11 + 14.4 ms for 2 tokens: ~79 total, ~39 each | ~22 ms for 2 (if the GPU half is all busy) to ~16 ms (if CPU-bound): ~90-125 total, ~45-60 each | — |
| 4 | ~11 + 25.6 ms for 4: ~109 total, ~27 each | — | CPU-bound: ~4 x 435 MB x 0.9 / 55 GB/s ≈ 28.5 ms for 4: ~140 total, ~35 each |

Two numbers decide whether ping-pong is worth building. One is how much of the ~11 ms GPU half
is GPU-busy rather than handoff waits (§8). The other is the expert overlap between unrelated
conversations. Ping-pong costs:

- a second set of GDN buffers and graph banks (`batch_dev.zig` already gives each stream a
  VRAM slot);
- a second CUDA stream;
- the pool's caller change (§4.1);
- an attention mirror per stream, or CPU attention for one of the two.

For one user with one conversation, none of this helps. Agents running side by side do benefit.

*Built 2026-12-07, opt-in (`ZINC_PINGPONG=1`, `batch_pp.zig`).* A round's streams split into
two halves on one CUDA stream: half A's router logits and x come down by a flag of their own
(`Handoff.post`) queued before half B's trunk, so the CPU runs A's experts while the GPU runs
B's trunk, then B's while the GPU runs A's next layer. Same per-row math as a batched round;
tests match each stream alone. A PLE layer or the CPU attention core waits for the queue (no
overlap in that layer); deferral rounds run batched. `zn bench step streams` (synthetic,
loaded box): two streams 1.68-1.77 ms a token ping-ponged against 2.37-2.50 batched (+40%),
1.78-2.00 for one stream alone.

*Measured 2026-12-08, real model* (`tools/loadgen.py` against `zn serve --sessions 8`, 128 tokens
each, greedy, lookup drafts, no MTP; 2 servers x 2 reps per cell; box shared, load 4-10, so one
stream alone swung 61-94 tok/s between runs). Aggregate tok/s, median of 4:

| Streams | Lockstep | Ping-pong |
|---|---|---|
| 1 | 69 | 78 |
| 2 | 69 | 82 |
| 4 | 76 | 85 |
| 8 | 79 | 88 |

Lockstep batching does not scale: expert bytes grow n-fold (8 streams x 8 experts of 256 overlap
~11%), so the CPU's DRAM reads (~54 GB/s, 8 ms a token) set the ceiling near 125 tok/s total,
and the runs reach ~65-70% of it. Ping-pong adds +10-20% at n >= 2 (it hides the GPU half, not
the DRAM reads); hundreds of tok/s total need fewer expert bytes a token, not more overlap.

### 6.1.1 What overlaps inside one token, exactly

A layer is trunk (GPU) then routed experts (CPU), and the next layer's trunk needs this
layer's sum, so within one token the two sides can only overlap on work that does not feed
that sum's consumer:

- the shared expert (GPU) beside the routed experts (CPU): built in `Dev.step`; rounds queued
  it before the router wait until 2026-12-07 and now send it after x comes down (~1-3% on a
  two-stream round in `zn bench step streams`);
- VRAM-cached experts (GPU) beside the CPU's misses: built in `Dev.step`; in batched rounds
  the hits run after the CPU's batch (each row's sum goes to one shared buffer), left as is;
- expert-cache fills, the lm_head with fill conversion, PLE row prefetch, expert read-ahead:
  built;
- not exact: anything of layer L+1 (its norms, K/V or GDN projections read the streams after
  layer L's sum). Expert deferral (`defer.zig`) moves a sum one layer later, so it changes
  outputs; it stays opt-in until its KL is measured on the real model.

Two tokens' chains (ping-pong above) are the exact way to fill the waits.

### 6.2 Prefill and decode together

The branch alternates one prefill chunk with decode steps and shares time evenly. A 256-token
chunk is ~1 s at 245 tok/s, so each decoding stream drops to about half speed while a prompt
prefills. Better:

- Size prefill slices from deadlines. Streams get a TPOT bound; a new prompt gets a TTFT target
  from its length.
- On large chunks, prefill experts go to the GPU (xpf), which leaves the CPU to decode the other
  streams. That is real overlap, if the ring fits beside the mirror (it often does not on the
  8 GB box). The xpf copy reads host RAM at ~26 GB/s by DMA, which does not cross the CCD link.
  Whether DRAM serves both that and ~55 GB/s of expert reads is not measured (§8).

### 6.3 Speculation inside batches

A one-draft verify reads ~1.55x the expert bytes (`24`). That pays only when the CPU has spare
bandwidth, which means only with one stream decoding. Policy: MTP rounds only when one stream is
active, and only while the controller's measured tokens per second beat plain steps (Cascade,
`24`; MTP-05). Off as soon as a second stream decodes. Today a round costs ~87 ms against ~26 ms
for a plain step (`22`), so this stays off until the round is fixed. The branch sends
`--spec`/`--mtp` requests around the scheduler; folding them in is part of the conductor.

### 6.4 Admission

- **Seats** stay one per slot (branch).
- **New slots** need a RAM lease. If the governor is yellow, hibernate an idle slot first; if
  red, queue.
- **Prefix sharing** keeps its trust-domain rule (R §10: no sharing across unrelated clients).

## 7. Multi-GPU

Neither machine has a second GPU. Everything here is for later. The HAL is single-device:

- `cuda_hal.c` keeps one global struct `G` with one current context `G.ctx`, bound per thread
  by `bind()`;
- modules, graphs and `engine/gpu.zig` assume that one device.

Two devices need:

- a device handle (or a per-thread current device) in every HAL entry;
- per-device module loads, graph banks and `Dev`;
- a planner per device;
- staging through pinned host memory (GeForce cards mostly lack P2P).

That is GPU-03/HW-01. The options, best fit first for a CPU-expert MoE:

| Option | What it buys here | Cost | Verdict |
|---|---|---|---|
| Expert layers resident on GPU 2 | Each 415 MB layer takes 1/40 of the CPU's bytes. A headless 8 GB card holds ~16 layers: CPU bytes -40%, the one lever that speeds up a single stream (derived) | a hop per resident layer, through host staging, like today's CPU handoff | best |
| One GPU per conversation | doubles the GPU half for ping-pong; the CPU still sets the ceiling | two `Dev`s; experts still shared on the CPU | good with ≥ 2 agents |
| Prefill on one, decode on the other | xpf ring and prefill kernels stop competing with decode for VRAM and time; TTFT stops stalling streams | handing the state over (GDN ~60 MB + KV) | good |
| Trunk layers split | capacity only; the trunk already fits one card (2.2-4.3 GiB) | a hop per boundary | no |
| Tensor parallel | needs a fast link | collectives over PCIe | no |
| Remote prefill on the other box (R-13) | an 8K prompt's state is ~220 MB (derived), ~2 s over 1 GbE, against ~33 s of local prefill. The 4070 Ti Super's prefill speed is unmeasured | auth, privacy; `disk_cache` format as the wire format | research; cheap to prototype |

## 8. What to measure

Synthetic (unit tests and benches; allowed now):

| Measure | Decides | Tool |
|---|---|---|
| Expert GB/s at 5, 6, 7, 8 threads; with helpers busy on the siblings | worker count; whether the conductor gets its own core; SMT policy | `zn bench experts` |
| Expert reads with pinned H2D copies running at the same time | whether xpf prefill can overlap CPU decode | `zn bench experts` + `zn bench experts --prefill-gpu` together |
| Cache-resident vs DRAM-resident expert kernel | DRAM- or unpack-bound (`24` item 3); prefetch and SMT verdicts | new microbench |
| Pool handoff latency with a non-participating caller | the cost of the CPU-lane split | `pool.zig` stress test |
| Governor state machine on fake `/proc` files; PSI trigger plumbing | correctness of shrink and grow | unit tests |
| PLE cache and xcache resize; slot hibernate and restore bit-identical | the reclaim hooks | tiny-model tests |
| Ping-pong of two streams on the tiny model, each bit-identical to running alone | correctness | tiny-model test |

Model session (real-model runs are paused; each needs the owner's go):

| Measure | Decides |
|---|---|
| A token's GPU-busy vs handoff-wait split (gpu_prof; `round_dev` timing fields) | ping-pong's gain (90 vs 125 tok/s total) |
| Expert overlap between unrelated conversations (`route_stats.zig`) | lockstep's cost |
| 1/2/4 streams, total and per-stream tok/s, lockstep vs ping-pong (`ZINC_BENCH_BATCH`, branch) | batching policy |
| tok/s, p99 TPOT and swap-in a second under desktop load, governor on vs off | the governor's value on the 30 GB box |
| Free VRAM over an hour of desktop use (nvidia-smi log) | VRAM watermarks |
| Re-record count and time when the VRAM plan changes | how often the VRAM plan may change |
| The same plan arithmetic and decode figures on the 4070 Ti Super box | everything in §1 marked guess for that box |

## 9. Ranking and build order

By expected gain over cost. "8 GB" is the owner's box, "16 GB" the collaborator's.

| # | Piece | Gain | Cost | 8 GB box | 16 GB box |
|---|---|---|---|---|---|
| 0 | Raise the memlock limit on the owner's box (one `limits.conf` line, no code) | the experts stop being file-mapped: they stay resident while generating (file-mapped measured 4-8 vs 12-23 tok/s under pressure, older figures) | none | high | check its limit |
| 1 | RAM governor, read-only: PSI trigger, MemAvailable, swap-in, cgroup events, VRAM free; in `/health` and perf history | finds out whether pressure is what makes runs vary | low | high (17 GiB swapped today; `22`'s runs had 10 GB swapped) | low |
| 2a | Unlock the experts when idle, lock again on the next request (needs 0) | up to 13 GiB back to the desktop while zn idles | low | high | low |
| 2b | Live cache budgets: prefix and PLE shrink and grow, slot hibernation; admission tie-in | ~3 GiB while generating | medium | medium | low |
| 3 | Thread roles: per-thread nice/SCHED_IDLE for background work, worker count from the bench | less jitter under desktop load; frees a core if 7 workers suffice | low | medium | low |
| 4 | Land the branch scheduler as the conductor's base; fold in `--spec` | several agents served at once | medium (built) | medium | medium |
| 5 | Ping-pong two streams | ~1.7-2.3x total tok/s with 2 agents (derived upper bound); nothing for one | medium-high | if agents run in parallel | smaller: the CPU half is ~half as long |
| 6 | VRAM governor (mirror, resident layers, trunk tier at request boundaries; cache after the bit-faithful kernel) | games and the desktop keep their VRAM; zn degrades instead of failing | medium | medium | medium |
| 7 | Deadline-based prefill slicing; xpf beside decode | streams keep speed while a prompt prefills | low-medium | low (ring rarely fits) | medium |
| 8 | Speculation controller inside the conductor | 1.2-1.45x for one stream at best (`24`), once the round is fixed | low after the round fix | medium | medium |
| 9 | Multi-GPU (HAL per-device contexts first) | expert layers on GPU 2: the only multi-GPU option that speeds up one stream | high | n/a (one GPU) | n/a (one GPU) |

Does not help, or not now:

- **More threads or kernel tuning for one stream's decode.** It is at the bandwidth ceiling
  (`24`; `21`: VNNI activations, 4x4 tiling).
- **Lockstep batching to speed up one user.** It slows each stream (`11` §2, `24` §5).
- **Zero-copy handoffs** (`11` §4). About 0.35 ms a token at most, derived.
- **Work stealing** (`11` §10).
- **Clever cache policy on 8 GB.** The cache is off or at 3-4 slots, which measured no gain
  (`21`).
- **T1/T2's SSD I/O scheduler** (queues, coalescing, parallel miss fill). Our experts are in
  RAM.
- **Read-ahead under pressure** (`21`: MADV_WILLNEED made it worse).
- **NVFP4 KV demotion under pressure** until its KL check.
- **L3 prefetch,** unless the kernel proves DRAM-bound and the predictor works on Qwen4 (`24`).

Build order:

1. Memlock limit (0). Governor read-only (1). Synthetic benches from §8.
2. Idle unlock (2a), thread roles (3), then live budgets (2b).
3. Merge the branch (4).
4. After the model-session split figure, ping-pong (5).
5. VRAM governor (6).
6. Prefill slicing (7) and the speculation controller (8).
7. Multi-GPU (9) only when a second GPU is in a machine.

## 10. Built (2026-12-07): governor, idle unlock, thread roles

Build order items 1, 2a, the PLE and slot parts of 2b, and 3. Unit tests only: nothing here
has been measured on the real model yet.

| Piece | Where | What it does |
|---|---|---|
| Signals | `src/gov/psi.zig`, `sample.zig` | PSI `some`/`full` avg10/avg60, MemAvailable, `pswpin`/`pswpout`/`pgmajfault` rates, our cgroup's `memory.events` (`high`, `max` + `oom` deltas). Fixture files in `src/gov/testdata/`; a fake `/proc` root for tests |
| Level and ladder | `src/gov/ladder.zig` (pure) | raw level from one sample: critical (trigger, full10 > 10%, swap-in > 10 MB/s, cgroup max/oom, MemAvailable < 2 GiB); tight (< 4 GiB, some10 > 5%, swap-in > 1 MB/s, cgroup high); ok (≥ 6 GiB, some10 < 1%, no swap-in); else hold. Rises at once; falls one level per 30 s calm. A rung up every 10 s while tight, every 2 s while critical (only while the sample itself says so, not while hysteresis alone holds the level); a rung down after 30 s ok, if MemAvailable minus what the rung takes back still clears 6 GiB. Thresholds are guesses |
| Governor thread | `src/gov/governor.zig` | `zn serve` starts it (`ZINC_GOV=0`: off). nice +10, not SCHED_IDLE: it must run when the desktop is busy. Polls a PSI trigger (`some 500000 2000000`) with a 2 s timeout, else sleeps 2 s. Free VRAM via `cuMemGetInfo` (the HAL binds the context per thread); a VRAM level against `headroom` + 300 MiB, reported only |
| Rungs | same | 1: PLE row cache 8 -> 4 ways; 2: 4 -> 1 way; 3: idle slots dropped (`Slots.setBudget(0)` keeps the latest; long prompts are already in `disk_cache`). Undone in reverse order |
| Gate | `Slots.hook` | a request takes it in `pick` and gives it back in `finish`. The governor acts only after a CAS takes it, and skips the tick if it can't; it never blocks a request for longer than one action |
| Idle unlock | `src/gov/xlock.zig` | in locked mode only: `munlock` after `ZINC_GOV_IDLE_MIN` (10) idle minutes when the level is not ok; the next request runs `mlock2` ONFAULT before it starts, plus a SCHED_IDLE `MADV_WILLNEED` thread when the level is ok (docs/21: read-ahead hurts under pressure). While unlocked, the experts' bytes are subtracted from MemAvailable so the ladder does not regrow caches into RAM the relock needs. The "ram" copy mode is never touched |
| Reporting | `/health` `"memory"`, `Governor.json` | level, raw level, rung, shrinks and grows, RAM and swap figures, PSI, rates, cgroup counts, PLE ways, experts locked/unlocked, idle seconds, free VRAM and its level. `Governor.json` is the hook for `/zinc/stats` |
| Thread roles | `src/gov/prio.zig` | `prio.set(.helper)` (nice +10, never lowers) at the top of the PLE read-ahead, prefill warmer, L3 prefetch and xpf staging threads; `.background` (SCHED_IDLE) for WILLNEED. Step thread and pool workers unchanged. PLE read-ahead runs at +10, against §5.3's "normal": it is one line in `ple_ahead.zig` to flip if the model session shows decode waiting on it |
| Pinning | `src/gov/topo.zig`, `pool.zig` | Default (`ZINC_PIN=0` off) pins pool worker i to physical core i's siblings (from `thread_siblings_list`); `ZINC_PIN=cpu` pins it to the first sibling only. `zn bench experts` has a pinned 8-thread row |

Pin A/B (`zn bench experts`, 8 threads, 2 parts, best / median of 7 µs a layer). Two runs on the
loaded desktop, with `zn chat` open and load average ~7, so noisy: unpinned 206 / 234, pinned
197-208 / 213-218. Pinned has the same best time and a ~7% better median. That is not enough
to make pinning the default.

Not built:

- the prefix cache rung: the cache is on the batching branch. Give `Options` a hook when the
  branch merges.
- the VRAM expert cache rung: `xcache` is one VRAM allocation, so a lower quota frees nothing.
  Making it elastic also waits on the bit-faithful kernel (§5.2).
- trunk, mirror and resident layers (§5.2);
- slot hibernation to disk;
- admission tie-in (refuse new slots on red);
- the background disk-cache writer.

Verifying on the real model (owner's go):

- `curl -s localhost:8080/health | jq .memory` while `zn serve` runs.
- Start a memory hog (for example `stress-ng --vm 1 --vm-bytes 12G`). The level should go
  tight or critical, `rung` should climb, `ple_ways` should drop to 4 and then 1, and the
  slots should drop. Stop it: after ~30-90 s the rung should come back to 0.
- `ZINC_GOV_IDLE_MIN=1` and a hog with zn idle: `experts` should go `unlocked` (VmLck in
  `/proc/$(pgrep -f 'zn serve')/status` falls by ~13 GiB). The next request should relock it.
  Time the first token after the relock.
- For tok/s, p99 TPOT and swap-in under desktop load, compare governor on and off (§8).

## 11. Built (2026-12-07): adaptive VRAM

The expert cache and the resident expert layers follow free VRAM while serve runs
(`ZINC_VRAM_ADAPT=0`: off). Tiny-model and synthetic tests only: no real-model run yet.

| Piece | Where | What it does |
|---|---|---|
| Slabs | `xslab.zig`, `hal` VMM calls | One reserved address range; 64 MB slabs mapped and unmapped at its top (`cuMemCreate`/`cuMemMap`). The base never moves, so kernels and graphs keep their pointers. Without VMM: one fixed allocation |
| Cache on slabs | `xcache.zig` `setQuota`, `xslots.zig` `resize` | xslots slot ids map to pool slots. A resize keeps each layer's strongest entries (lfu count, lru2 recency), copies kept ones out of a dropped slab, then unmaps it |
| Decision | `gov/vram.zig` (pure) | Outside = total - free - the ledger's VRAM (mem.zig; kernels and untagged allocations are zn's). `Ctl` keeps zn's grant under total - outside - keep: under keep, cut at once by the deficit + 128 MiB; 5 s calm, then grow leaving keep + 128 MiB (64 MiB steps). `cacheBudget`: the cache gets the grant less zn's other VRAM and plans (mirror room, gather, MTP head); zn's own allocations take the band, then the cache byte for byte, given back at once. keep: 256 MiB with no display on a CUDA GPU, else 512 (`--vram-keep`, §11.1). Admin `vram` cap bounds the grant |
| Layers or slots | `placement.split` (swappable: `xadapt.policy`) | The startup plan's rule over the budget: the cache first, whole layers past 96 slots a layer |
| Apply | `xadapt.zig` | Step thread after each step's fills (`XCache.after_step`): shrinks whole; grows 256 MB of slabs and 4 experts of a new resident layer a step (published when whole). Governor thread between requests (gate): all slabs, 32 experts a chunk. One lock, try-locked on both sides |
| Poll | `governor.zig` `vramTick` | Every 250 ms (the RAM tick stays at 2 s) |
| OOM | `hal.oom_hook` -> `xadapt.oomHook` | A refused `Backend.alloc` on the step thread, outside a capture: budget less the size + 64 MB, applied at once, one retry. Other threads: no retry |
| Prefill ring | `xpf.planner` -> `xadapt.xpfGrant` | Free less keep; if short of the ring's least, the cache gives the rest back first |
| Prefill chunks | `prefill_dev.run` -> `hal.oom_hook` | Before the first chunk: what the chunk buffers, attention's K/V (with its 300 MB reserve) and the ring have yet to take, past free; what is held (buffers, a kept slice's K/V) is not asked for again |
| MTP head's experts | `mtp_x.room` -> `xadapt.mtpGrant` | Free less keep; short: the cache gives the rest back at once when it holds that much (step thread), else `mtp_want` (a plan) keeps it from growing into the room and the head waits |
| Reporting | `/health` `memory.vram_adapt`, `/zinc/stats` `engine.vram_plan` | budget, held, free, outside, others, plans, grant, keep, cache MB, slab MB, slots a layer, resident layers, layer being filled, grows, shrinks, OOM retries, last/max shrink ms, MB freed |

`zn bench vram` (3070 Ti, desktop running): `cuMemGetInfo` 18 us; 1 GB of slabs grows in ~5 ms
and gives 1 GB back in 18 ms; a 396 MB resident layer allocates in 0.2 ms and frees in 0.3 ms;
an expert converts in 0.24 ms (+1 ms of CPU a step while a layer fills, 64 steps a layer).

Output: which experts run on the GPU changes the logits slightly (as `ZINC_XCACHE_MB` did).
The tiny-model test (`xadapt_test.zig`) grows, adds two resident layers, drops them and most
slots, and grows again mid-generation: all 96 greedy tokens equal the fixed cache's (worst
logit difference 2e-2), logits are bit-identical up to the first resize, and the same
schedule gives the same logits run to run. At a fixed size the slab cache gives the old
logits (golden hash at 2, 3 and 8 slots, one slab and many).

Limits: no shrink during a prefill (no step ends, the gate is held) unless one of its own
allocations is refused; a grown cache leaves prefill's ring only what is free less keep
(effect unmeasured); a leading 8-bit expert layer stops resident layers (`max_layers`).

Not built: trunk tier changes (int8 <-> bf16) at idle (seconds of re-upload and every graph
re-recorded; left out); the attention mirror's layers; growth from a live admin `vram` change
(it applies at restart, as before).

Verifying on the owner's box (no model run done yet):

- `zn serve`, then `watch -n1 'curl -s localhost:8080/zinc/stats | jq .engine.vram_plan'`.
- Close Discord or a browser: ~30 s later `budget_mb` rises, `cache_mb` or `resident_layers`
  grow, `grows` counts.
- Start a game (or any app that holds 1-2 GB of VRAM for seconds; `zn bench vram` holds its
  1 GB only ~20 ms, too short for the 250 ms poll): `shrinks` rises within a poll,
  `last_shrink_ms` should be tens of ms, `last_freed_mb` at least the deficit.
  `nvidia-smi` shows zn's share fall.
- `ZINC_VRAM_ADAPT=0` for the old fixed plan, to compare tok/s.

### 11.1 Sharing a GPU with another server (2026-12-12, issue 74)

The cache grows into whatever VRAM is free. A second server that waits for free VRAM
instead of allocating never puts zn under pressure, so when zn starts first the other one
may never get its room. Two knobs, each a `zn serve` flag, a variable or a key in
`~/.zinc/config.json` (flag over variable over file; also `zn plan`'s flags). Unset, zn
behaves as before.

| Knob | Flag / variable / config key | What it does |
|---|---|---|
| Experts' cap | `--expert-cache-max MIB` / `ZINC_XCACHE_MAX_MB` / `expert_cache_max_mib` | The most VRAM the routed experts hold, the cache's slots and resident layers together, at start (the plan, the first build, a pinned `ZINC_XCACHE_MB`) and in every growth after (a calm, zn's own VRAM coming back, a budget set directly, a resident layer being filled). A program that starts in the room it leaves is not pressure: the cache only gives way past keep. `0`: no VRAM expert cache. The rest of zn's VRAM is not under it: the trunk, the attention mirror (up to its planned size as a conversation grows), the MTP head, per-request buffers. |
| Keep | `--vram-keep MIB` / `ZINC_VRAM_KEEP_MB` / `vram_keep_mib` | VRAM zn leaves free (per-request buffers aside: see the limits below). At start the plan, the trunk upload and its retry, the cache's first size, the MTP head and a vision tower kept resident plan around it as if another program held it (zn starts as it would second). While it runs the cache shrinks when free VRAM falls under it, grows only past it plus the 128 MiB band, and the attention mirror and the MTP head's experts leave it free. Default 256 MiB with no display on the GPU, 512 with one. |

Keep is a standing margin: when another program takes it, zn frees about as much again
(tiny-model test: a 200 MiB keep taken, the cache gave 200 MiB more). So for a known
co-tenant use the cap, and leave keep at its default unless the desktop needs more:

1. Start the other server alone; `nvidia-smi` shows what it holds (X).
2. `zn plan` (or `zn serve --verbose`'s `zn: plan:` line) shows zn's fixed part: the trunk,
   the attention mirror and the MTP head (F).
3. The cap: total VRAM - X - F - keep - about 0.3 GiB for zn's CUDA context and
   per-request buffers. Put it where a boot start reads it: `"expert_cache_max_mib": N` in
   `~/.zinc/config.json`, or `ZINC_XCACHE_MAX_MB=N` in `~/.zinc/serve.env` (`zn service`).
   Check it with zn alone, under load: `engine.vram_plan.free_mb` must be at least X (the
   other server can start) plus keep and `plans_mb` (zn's cache does not give way when it
   does); else lower the cap by the difference. Streams' state (~66 MB each) and a vision
   tower kept resident are zn's too.
4. `zn doctor` shows the setting; serve's ready line and `/zinc/stats`
   (`engine.vram_limits`, `engine.vram_plan.cache_max_mb`) show what it runs with.

Limits: per-request buffers (decode rounds, prefill chunks and its expert ring, an image's
encode) can dip under keep for a moment when the cache has nothing left to give. The mirror's room the
plan leaves for a growing conversation counts as zn's: another program that takes it makes
the cache give as much back; with no cache left, that conversation's attention layers run
on the CPU. The admin `vram` setting (`vram_mib`)
caps all of zn's VRAM while it runs, not the plan at start. Tested on the tiny model and
the plan's arithmetic; not run on the real model beside another server.

## 12. Measured in replay (2026-12-07): cache policy, miss split, VRAM

`zn bench xcache` on synthetic traces (8,192 tokens, Qwen-like skew: busiest 10% of a layer
take 58%, 25% take 80%; "wide": layers drawn from flat to peaked), hits per routed entry over
every layer as Strata counts them, warm (skip 1024; cold skip 0 is ~1.4 points lower):

| expert VRAM (slots a layer) | lfu f3 (today) | per-layer shares | heat pool | single LRU pool | Strata f192 | belady |
|---|---|---|---|---|---|---|
| 510 MB (8) | 30.9% (wide 25.7) | 30.8 (wide 26.6) | 31.1 (26.9) | 7.9 | 30.9 | 62.2 |
| 1,500 MB (24) | 51.9 (44.0) | 51.7 (43.9) | 52.0 (44.2) | 17.0 | 52.2 | 76.1 |
| 3,100 MB (50) | 69.1 (59.3) | 68.9 (59.2) | 69.1 (59.5) | 30.0 | 69.1 | 85.4 |

(per-layer shares: rebalanced every 64 tokens; heat pool: margin 0.5.)

- The community's 46% -> 87% was a single shared pool fed in arrival order against per-layer
  slots; ZInC has had per-layer slots since D24. Reallocating slots between layers (live
  shares, a ranked quota from the counts, or one pool scored by decayed heat) moves at most
  ~1 point even on the wide trace. Strata's batched swaps reach the same hits with 3-6x the
  fills. All stay opt-in (`ZINC_XCACHE_REBAL`, `ZINC_XCACHE_STRATA`); a real trace decides.
- More fills help only with cheap fills: f16 is +2-3 points with raw copies (built since:
  below; `--conv-us 250` replays the old conversion).
- The lever is slots. At 4.4 GB free the plan reserves the attention mirror for 40K tokens
  (~0.85 GB); sized to a 4K conversation the cache goes 512 -> 1,280 MB: 30.9% -> 48.0%,
  60.6 -> 65.7 tok/s modelled. `zn gen` now sizes the mirror for prompt + reply (same trunk
  tier: `Want.need`); serve can lend the unbuilt room to the cache (`ZINC_MIRROR_BORROW=1`,
  opt-in, untested on the real model). KV on the CPU instead loses: CPU attention
  costs ~7 ms a token at 8K (37 vs 50 tok/s) for ~110 MB more slots.
- Raw-copy fills (built 2026-12-08, `xexact.cuh`): a slot holds the file's tiles, so a fill
  copies an expert's four blocks into the pinned ring and uploads them. Measured (`zn bench
  vram`, random experts): 27-31 us to copy an expert against 180 us to convert it before; the
  upload 67-71 us (1.6 MB at Q4 size). `zn bench step` (4 layers, 128 MB cache, median of 3,
  shared GPU): fills cost the step thread 0.058 ms a token against 0.483. BP3/Q4 slots are
  1.36 MB, not 1.62 (19% more slots, modelled). The kernels decode the tiles bit for bit as
  the CPU does. Against the old 4-bit-row kernels at equal slots (4 layers, gate_up / down):
  97% hits 84.6 / 48.5 vs 84.5 / 49.3 us, 59% 51.7 / 31.7 vs 46.2 / 30.2, 18% 31.4 / 19.6 vs
  27.1 / 19.2 (the inexact kernels before them ~24 / 22 at 18%, an earlier run). BP3 gate_up
  is 12-16% slower below full hits; why is not established (2-row warps were slower still).
- Miss split (xsplit.zig): the CPU took every miss while a fill needed the conversion; with
  the 27 us copy it uploads 1 of 7 misses, ~12% of a layer's expert time (14% from page-locked
  experts). `zn bench dma` (load ~26, provisional): the CPU reads 50 GB/s alone and 45 beside
  24 GB/s of uploads, so uploads mostly add bandwidth (steal ~0.1); with that the split saves
  ~10% of a layer's expert time (modelled). Not built in the engine yet.
- A saved profile (the counts at exit, `~/.zinc/cache/xfreq.bin`, xfreq.zig) fills the slots
  at start: on a 600-token cold trace of the same model, 41 -> 61% at 3.1 GB and 39 -> 46% at
  1.5 GB; once warm it changes nothing (as the community found).
- Pinning (`zn bench experts`, load ~25): 8 workers pinned 378 / 469 us a layer (best /
  median) against 608 / 710 unpinned and 767 / 850 with 16 threads on the SMT siblings. Now on
  by default with the step thread unpinned (core 0 left to it); `ZINC_PIN=0` turns it off.
  Prefill's batched kernels still gain from 16 threads (9.1 vs 12.1 ms a chunk-layer).
- Real-model checks: `ZINC_ROUTE_TRACE=$HOME/rt.zrt zn gen --model M --prompt-file T
  --max-tokens 2000`, then `zn bench xcache --trace $HOME/rt.zrt --mb 3100 --mb 1500 --mb 600
  --vram-free 4.4G`; `zn gen` and `/zinc/stats` (`served_rate`) print the live hit rate.
