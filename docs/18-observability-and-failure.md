# 18 — Observability and failure

A single-user engine that gets 30% slower has no dashboard to notice. This is what it records, what it prints, and what it does when a component fails.

**Status 2026-12-06:** none of the counters, stats line, run log or failure matrix is built. What exists: `zn gen` prints a time breakdown (MoE, attention/GDN, hyper-connections, PLE, GPU calls, round trips) and major/minor page faults; `serve` logs failed requests. `ZINC_GPU_PROF=1` times every GPU kernel and prints totals per kernel and matrix shape; `gen` also reports graph replays and re-recorded segments. The engine does not refuse on swap (row 2): it runs under memory pressure and decode swings 12–31 tok/s. Exit codes are defined in `src/config.zig`.

**Status 2026-12-07:** still no counters, stats line or run log. Added since: `gen` prints speculative rounds, drafted and accepted tokens and tokens a round; the VRAM expert cache prints its slots a layer, the share of expert uses served from VRAM and its fills; `zn gate` writes a text and JSON report (commit, fingerprints, KV and PLE codec, GPU weight format, thresholds) and exits 3 on a hard fail. The server fails requests with a status, not a hang: 400 for malformed JSON or UTF-8, 401 for a missing or wrong API key, 403 for a non-local Host or Origin, 400 for an image that is remote, undecodable or too large, 408 when the request does not arrive within `--read-timeout`, 503 (Anthropic 529) with Retry-After past `--queue-timeout` or past 64 connections. A reply past `--gen-timeout` (default an hour from its first token) or `--gen-idle` (300 s without progress) ends as at `max_tokens`, with a log line (issue #73). Queued requests drop clients that left. Failure-matrix rows 1–13 are still not built; partial GPU init and failed graph segments unwind instead of leaking (`22` M0).

## 1. Per-token counters

Every counter is a `u64` accumulated in the scheduler's thread and merged once per token. Cost: ~40 adds, unmeasurable.

| Group | Counter | Why it is tracked |
|---|---|---|
| Time | `t_total`, `t_attn`, `t_router`, `t_exp_cpu`, `t_exp_gpu`, `t_barrier`, `t_handoff`, `t_lmhead`, `t_mtp` | The budget in `07` is nine numbers; each needs a live counterpart or the model drifts from the machine. |
| Cache | `hits`, `misses`, `admissions`, `evictions_before_reuse`, `shrinks` | Hit rate is the design's central assumption. `evictions_before_reuse` is the tell that the cache is too small to help. |
| Traffic | `ddr_bytes`, `vram_bytes`, `pcie_bytes`, `nvme_bytes` | Bytes, not ratios — the throughput model consumes bytes. |
| Context | `kv_pages_read`, `kv_page_bytes`, `snap_restore_ms`, `snap_write_bytes` | A snapshot that writes 5 GiB per turn is a bug the timer will show. |
| Engram | `engram_hits`, `engram_misses`, `engram_wait_us` | 16 rows/token; a bad row cache shows up as `engram_wait_us`. |
| MTP | `draft_proposed`, `draft_accepted`, `mtp_net`, `mtp_toggles` | `mtp_toggles` should be near zero — flapping means the hysteresis window is wrong. |
| Correctness | `router_oracle_diffs`, `page_hash_mismatches`, `nan_outputs` | Must be zero. Non-zero is a stop-the-line event, not a warning. |

## 2. The stats line

`--stats` prints one line per token to stderr, aligned so a diff between runs is readable:

```
tok 18432  t 12.9ms  attn 1.42 exp 5.81 (cpu 4.12 gpu 1.69) bar 0.09 ring 0.06
           hit 58% (186/320)  ddr 168MB  vram 219MB  kv 0  engram 16/16  mtp 1.31x
```

Every five seconds, a summary:

```
[d] 71.4 tok/s  p50 12.7ms p99 15.9ms  hit 58% (min layer 41%)  ddr 6.9 GB/s
    cache 2.20GB  evict-before-reuse 1.2%  mtp 1.29x  swaps 0
```

`min layer` is not optional. An aggregate 58% with one layer at 41% is a cache that is mis-quota'd, and the aggregate hides it.

## 3. Histograms

Latency percentiles come from a fixed 1 µs-resolution log-linear histogram per phase, 2,048 buckets, ~16 KiB total. `p50` matters for throughput; `p99` matters more, because one 200 µs outlier per token is 2% of the total and it is always the same cause — a page fault, a scheduler preemption, or a mistimed barrier.

## 4. Run log

One file per run in `$QUARRY_HOME/log/`, plain text, 20 kept. Header records pack hash, profile fingerprint, config diff from defaults, and the `Sizing` struct. Then: one line per snapshot event, one per cache resize, one per MTP toggle, and any refusal. **No prompts, no completions, no token ids** — the log is for performance archaeology, not for keeping your code.

## 5. Failure matrix

| # | Condition | Detection | Behaviour | Exit |
|---|---|---|---|---|
| 1 | RAM short at startup | preflight vs `Sizing` | refuse, print shortfall and the tier that would fit | 2 |
| 2 | Swap already in use > 256 MB | `swapon --show` equivalent | refuse — paging a 16 GiB pack is not a degraded mode, it is a hang | 2 |
| 3 | `MADV_COLLAPSE` fails | return code | continue with 4 KB pages, log once, expect −6% | 0 |
| 4 | VRAM free drops (display, browser) | periodic query every 256 tokens | shrink cache by coldest slots to the 1.5 GiB floor; below floor disable and re-plan | 0 |
| 5 | GPU reset / driver loss | CUDA error on next launch | seal and flush KV pages, write manifest, stop | 7 |
| 6 | Pack checksum mismatch | BLAKE3 at load | refuse; the pack is the only artifact that must be intact | 4 |
| 7 | Profile device mismatch | fingerprint CRC | refuse, name `recert` | 5 |
| 8 | Snapshot manifest corrupt | parse or hash | drop that snapshot, log, continue cold — never partially restore | 0 |
| 9 | Disk full during snapshot | `ENOSPC` | abort that snapshot, keep the previous one, log | 0 |
| 10 | Engram row read fails after 2 retries | NVMe error | stop. A missing row is a wrong embedding, not a slow one | 8 |
| 11 | Router oracle divergence | periodic top-8 diff | stop the token, dump both routes | 9 |
| 12 | NaN or Inf in hidden state | cheap check per layer | stop; report layer and counter set | 10 |
| 13 | Trace ring wraps mid-session | write pointer | drop oldest 128 MB, continue | 0 |

### The rule behind the table

**Only performance may degrade. Correctness may not.** Conditions 1, 2, 5, 6, 7, 10, 11 and 12 stop the process. Conditions 3, 4, 8, 9 and 13 degrade a measurable amount and say so in one line.

The asymmetry is deliberate: a cache that shrinks costs 10 tok/s and you notice. A router that silently picks a different expert, or an embedding row that reads as zeros, produces plausible text that is subtly wrong — the one failure mode this whole project exists to avoid.

## 6. What "healthy" looks like

A run is healthy when these hold simultaneously. If one is off, the others are not evidence.

| Signal | Healthy | If not |
|---|---|---|
| `p99/p50` | < 1.35 | scheduling jitter, page faults, or the barrier |
| `ddr_bytes` per token | 160–200 MB at 55% hit | hit rate is not what you think |
| `pcie_bytes` per token | < 2 MB | something is copying weights |
| `t_barrier` | < 0.15 ms | barrier contention; check affinity |
| `evictions_before_reuse` | < 3% | cache too small for its quota |
| `min layer hit` | > 0.7 × mean | quota is wrong |
| `mtp_toggles` per 1K tokens | 0–1 | thresholds too close together |
| `router_oracle_diffs` | 0 | stop |

## 7. Benchmark mode

`quarry run --bench <trace.jsonl>` replays prompts with fixed seeds, MTP off, `deterministic = true`, and emits the full counter set per token as JSON. That is what the perf gates in `19` compare against; interactive numbers are for humans, bench numbers are for regressions.
