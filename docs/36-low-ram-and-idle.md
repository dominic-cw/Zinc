# Low RAM and idle cost (2026-12-07)

ZInC on a 16 GB machine, and cheap when nobody is using it. Four parts, each off or inert
unless the plan or the governor picks it. Every figure here is synthetic (files in
`~/data/zinc-scratch` on this NVMe, the box under load: load average ~20, IO PSI ~20%) or
modelled; nothing was run on the real model.

## 1. PLE rows by direct I/O (`ple_direct.zig`, `sys/dio.zig`)

As Strata does (`docs/research/strata-comparison.md` §3): the read-ahead (decode) and warmer
(prefill) threads `pread` the 4 KiB page(s) under each row from the extract opened with
`O_DIRECT` (macOS: `F_NOCACHE`), then copy the row into the row cache. 16 threads each
(were 8): blocking reads, so threads are the queue depth. The table's pages never enter the
page cache; RAM holds the row cache (512 MB default) and the BF16 hot rows (still mapped).
Not done: rows are not laid out to stay within a page (Strata's advice). A 136-byte q8g32
row straddles a boundary 3% of the time and then reads two pages; padding needs a new
extract format. Prefill's dedup, sort and 256 in flight are not built either: the warmers
skip rows already cached and read one row a thread. A keep-alive reads one page after
200 ms with no reads (drives that sleep stall the next read 50-150 ms), for 10 s after the
last real read, then lets the drive sleep; a 256-read probe at load prints the drive's
speed and warns below 100 MB/s. `ZINC_PLE_IO=mmap`: the old path.

`zig build bench-lowram -- ple 4` (4 GiB file, a token = 16 random rows on 16 threads):

| path | p50 | p90 | p99 | page cache after 4000 tokens |
|---|---|---|---|---|
| direct | 104 us | 1.5 ms | 5.6 ms | 0 |
| mmap, no drop | 136 us | 2.5 ms | 6.0 ms | grows with use (to the whole table) |

The rows are posted before layer 0 (CPU and GPU-trunk steps) and gathered at the PLE layer.
Whether that hides the p99 on the real model is not checked: it depends on which layer
gathers, and a step-thread miss now issues its own read instead of joining a fault already
in flight. Compare the decode profile's PLE time with `ZINC_PLE_IO=mmap` (below).
Keep-alive: no difference here (this drive does not sleep). RAM saved: against the mapping without drops (`ZINC_PLE_DROP=0`, or Strata's
baseline) up to the table, 10-21 GB over a long session; against today's default (mapping
with per-row `MADV_DONTNEED` + `fadvise`) the page cache was already small, so the saving
is the churn and two syscalls a row, not gigabytes.

## 2. Expert residency tiers (`xtier.zig`, `xtier_plan.zig`, `xtier_model.zig`)

When the experts (12.97 GiB) do not fit with 2 GiB to spare, the plan keeps the hottest
part in RAM: free - 4 GiB (the governor ladder's target, 2026-12-08: it was 2 GiB, so the governor sat at tight for good; a ladder rung now halves the tier under pressure) - one 32K conversation - 0.5 GiB for PLE. Experts start
file-mapped; `bpx.experts` and `bpx.expertTokens` (prefill) count each use; every 2 s a
helper thread moves at most 256 MB toward the hottest set (counts halved each round), in
place (`warm.moveChunk`); cold ones go back by mapping the file over them. All or none (the
whole copy, idle, pause) moves the file's span at once with `warm.swapIn` (2 MB pages, one
mapping). A partial tier splits the mapping up to 8 pieces an expert, so it holds at most
(vm.max_map_count - 16384) / 8 experts apart: 6143 (60%) at the old default 65530, no
limit at systemd's 1048576. Addresses never change, so outputs cannot: the tiny-model test
decodes the same tokens file-mapped, a third resident, none, all, and paused mid-way.
Cold experts get `MADV_WILLNEED` when routed, so a layer's misses read together, but only
on a file marked not to compress (`chattr +m`; on a compressed btrfs file WILLNEED reads
synchronously on the step thread). `ZINC_XTIER=0`: off.

`bench-lowram experts 4` (1.6 MB experts at random): page faults 0.31 GB/s one at a time,
2.6 GB/s 8 at a time with WILLNEED; O_DIRECT 1.05 / 3.5 GB/s. The model has two ends.
Hit rate f^k: k = 0.152 from docs/09 (the busiest 25% serve 81% of a document's choices)
or k = 0.459 from 8 cache slots a layer serving ~20% (placement.zig); misses read
serially at 0.31 GB/s (low end, flat curve) or 2.6 GB/s (high end, docs/09's curve), on
top of 42.5 tok/s. The range is wide; a run on the real model decides.

| machine (free = total - 3 GiB) | experts | RAM: experts + 1 conversation + PLE | decode (modelled) |
|---|---|---|---|
| 16 GB | 60% hottest resident, 7.76 GiB | 7.76 + 0.74 + 0.5 = 9.0 GiB | `zn plan` prints it (the 4-31 tok/s above was for 9.76 GiB) |
| 24 GB | all in RAM | 12.97 + 0.74 + 0.5 = 14.2 GiB | ~42 tok/s |
| 32 GB | all in RAM | as 24 GB, more sessions | ~42 tok/s |

`zn plan` prints this table and the tier in its line. Before: under ~15 GiB free the
experts stayed wholly file-mapped (4-8 tok/s measured on a loaded desktop, older figures).
VRAM-resident layers and the VRAM cache leave fewer CPU uses than the model's 320 a token.

## 3. KV spill store (`kv/spill.zig`)

Built and tested on its own; not wired into `kv/pages.zig` (the long-context work owns it).
Pages go to an unlinked `O_DIRECT` file in whole 4 KiB slots; a token's selected groups come
back with parallel reads of only the pages under each group; `coldest` picks pages not
selected within `keep` steps. `bench-lowram spill 2` (512 KiB pages, 8 KiB groups): 256
cold groups 8 ms a token at 8 in flight; all 5120 cold 82 ms at 16, 1.5 s on one thread.
Worth it only when few selected groups are cold (docs/35). Next: a governor rung that
spills the coldest full, unshared pages of idle conversations, and a fault-back in the
attention gather.

## 4. Idle release and pause (`gov/idle.zig`, `server/idle_api.zig`)

After `ZINC_IDLE_RELEASE_MIN` minutes with no request (default 15, 0: never) the governor,
holding its gate, sets the tiers' budget to 0 (the file mapped back over the copy), the PLE
cache to 0 ways and the VRAM adapter's ceiling to 0 (its next polls give back the expert
cache and resident layers), then refills the page cache with the experts at idle priority
(`readahead`): clean pages the kernel takes if it needs them. The next request wakes it:
caches back at once, experts moved back in the background while that request reads them
from the file. `POST /zinc/pause` (`zn pause`) does the same and drops the experts' page
cache; `POST /zinc/resume` (`zn resume`), `GET /zinc/power` for a UI button (state in
`/health` `memory.idle`). The routes sit behind the same Host/Origin/key checks (tested);
409 if the experts are still being copied in at startup. What stays: the trunk (2.2-4.3 GiB
VRAM), the attention mirror, the CUDA context, the session slots and the process. The
VRAM release goes through the adapter's ceiling and is not tested here (no GPU in tests).
Only file-mapped or warm-copied experts are released; locked or cgroup-floored ones keep
the governor's existing idle unlock.

`bench-lowram resume 2` (the path a full resume takes, `warm.swapIn`): moving 2 GiB back
takes 1.65 s from the SSD (1.3 GB/s), 0.83 s from the page cache; releasing 40-50 ms. For
12.97 GiB: ~5.4 s from the page cache, ~10.7 s from the SSD, with requests served (slower)
meanwhile; release ~0.3 s. A partial tier comes back expert by expert, slower (not timed).

## Lite mode: one RAM budget (`ram_budget.zig`)

`zn serve|chat|gen|bench model|plan --ram N` (GB = GiB, resident RAM for the whole engine) or
`--lite` (= `--ram 8`). Without either, nothing changes. The budget is split once, when the
experts file is known, and printed at load:

```
zn: RAM budget 8.0 GB: experts 4.2 GB resident (83/256 per layer hot, the rest read from the file), PLE cache 0.5 GB, KV 0.5 GB before eviction, other conversations 0.2 GB, fixed 2.5 GB (context stays up to 1M)
```

| share | size | where it goes |
|---|---|---|
| fixed | 2.5 GB (modelled: int8 trunk 2.2 GB, runtime) | not enforced |
| PLE row cache | N/16, 64 MB to 512 MB | `pleCache` (load.zig) |
| KV, first conversation | N/16, from 8K tokens up to one 32K conversation | serve's session budget (with the next row) |
| other conversations, prefix cache | N/32; all spare once the experts fit | serve's session budget |
| experts resident | the rest, at most the file | `xtier` budget: the hottest by routing counts; the rest from the file |

Every share grows with N and they sum to at most N. The minimum is 3.4 GB (fixed, 64 MB PLE,
KV for 8K tokens, 512 MB of experts); below it `--ram` is refused with the figure, before
anything loads. With a budget the experts are not locked, floored or scoped (`scope.maybe` is
skipped): a partial tier is the point. If the budget holds the whole file the experts are
copied as usual. `bench model` accepts a tiered run without `--force`.

Not enforced: the fixed share; "KV before eviction" is the conversation budget (past it
serve evicts conversations, it does not spill: the spill store is still not wired to
`kv/pages.zig`, so the 1M context is reachable but its KV is in RAM; since issue #73 a reply
that grows evicts the idle conversations as it goes, and with a budget the replies running
at once share its KV share, counted as admission counts it: they are cut, finish length,
where it is full; the prefix cache has its own budget; serial serving, ZINC_SERIAL=1, has
no such check mid-reply); tiers are capped by
`vm.max_map_count` (above); `--ram` plans RAM only, VRAM is planned as before.

Plan at 8, 12 and 16 GB on the real model's sizes (12.97 GiB of experts; computed, modelled;
`zn plan --ram N` prints the line; the fixed 2.5 GB is an assumption):

| budget | experts resident | hot per layer | PLE cache | KV | other conversations | fixed |
|---|---|---|---|---|---|---|
| 8 GB | 4.25 GB | 83/256 | 0.50 GB | 0.50 GB | 0.25 GB | 2.5 GB |
| 12 GB | 7.88 GB | 155/256 | 0.50 GB | 0.74 GB | 0.38 GB | 2.5 GB |
| 16 GB | 11.76 GB | 232/256 | 0.50 GB | 0.74 GB | 0.50 GB | 2.5 GB |

Measure (the main session; RSS and tok/s at the three budgets):
`scripts/lite_bench.sh` (`just lite-bench`).

## Checks on the real model (not run here)

```
zn plan                                   # the tier line and the 16/24/32 GB table
ZINC_PLE_IO=mmap zn bench model           # then without: tok/s should match
fincore ~/.zinc/cache/ple/ple-*.q8g32     # direct: ~0 cached after a long chat
systemd-run --user --scope -p MemoryMax=14G zn serve   # forces a tier; /health memory.idle.experts
ZINC_IDLE_RELEASE_MIN=1 zn serve          # idle a minute: RSS drops; next request: time it
zn pause; grep Rss /proc/$(pgrep -f 'zn serve')/smaps_rollup; zn resume
```
