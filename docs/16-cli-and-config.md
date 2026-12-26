# 16 — CLI and configuration

One binary, `quarry`, no daemon, no network, no plugin system. Every command either measures something or refuses to.

**Superseded 2026-12-06; status 2026-12-07.** The binary is `zn` and its commands are `gen`, `chat`, `serve`, `quant`, `calib`, `kld`, `sensitivity`, `gate`, `zir build` / `zir verify` (docs/23), `tokenize`, `preflight`, `pull`, `pull --mtp` (the base model's MTP head only), `mtp-accept`, `vision-check`, `pack`/`inspect` (old `.qpk`, unused by the engine), `bench` (also `bench gpu`: int8 matvec and prefill GEMM on random matrices; `bench experts`: the expert phase without a model, decode and prefill), `setup` (= `wizard`; `--yes` takes every default: on btrfs `chattr +m` on `~/.zinc/models`, `pull --run`, GPTQ experts from the built-in calibration text `src/cli/calib.txt` (docs and source, not the KL or gate texts; `tools/calib/make.py`), `pull --mtp`, devices, context, a 10-token smoke test stamped in `~/.zinc/smoke.ok`; rerunning skips what is done)/`devices`, `status`, `service install|uninstall|status|print` (a systemd user unit for `zn serve`: `--port`, `--model`, `--sessions` flags, `Restart=on-failure` except exit 1 and 4, journal logs, optional `~/.zinc/serve.env` for `ZINC_API_KEY`; hints `loginctl enable-linger`), `doctor` (checks CPU features, RAM, memlock, GPU and driver, btrfs compression, disk, the model files and the experts file; exit 2 on a blocker; `--deep` checks the experts fingerprint), and agent launchers `claude`, `codex`, `pi`, `hermes`, `opencode` (start `zn serve` detached in a 22G scope when it is not up, wait for /health; `pi` always registers `providers.zinc` and passes `--model zinc/qwen4-35b-a3b` unless given; `claude` maps its model env to the served model; `--serve-args ...` feeds the auto-started serve, `--dry-run` prints the plan). `gen`, `serve`, `kld` and `gate` take `--model` as a checkpoint directory or a verified ZIR package. Options are flags and environment variables (`ZINC_*`); `zn wizard` saves devices, ASCII mode and context length in `~/.zinc/config.json` (JSON, schema 2), not `quarry.toml`. `serve` and `pull` exist despite §5. Of the commands below, `preflight`, `inspect`, a `.qpk`-writing `pack` and a `gate` were built; `zn gate` takes a model and reference logits, not a pack, and exits 3 on a hard fail. The exit-code table matches `src/config.zig`. Kept as the original spec.

## 0. What is built: environment variables and request options (2026-12-07)

| Variable | Effect |
|---|---|
| `ZINC_EXPERTS_RAM` | `0`: keep the experts file mapped; `1`: copy it into anonymous RAM even on a small machine. Default: copy when `mlock` fails and available RAM (cgroup limit included) >= file + 4 GB. |
| `ZINC_EARLY_200` | `1`: a slow buffered (non-stream) reply sends its 200 headers early (after 15 s) plus whitespace keep-alives, so a proxy's idle timeout does not abort it. Trade-off: a failure after that point arrives as a 200 with an error body, which SDKs like openai-python return as an empty reply instead of raising/retrying. Default off (unset/`0`): real status codes. Once admitted only; a request queued for memory keeps its 503/529 + Retry-After either way. |
| `ZINC_NO_MLOCK` | Do not try to lock the experts in RAM. |
| `ZINC_GPU_WEIGHTS` | `bf16` or `q8` for the trunk in VRAM; default int8. `q8` keeps hyper+GDN bf16 when they fit. |
| `ZINC_GPU_EXACT` | With int8 weights, classes kept bf16 (default `none`). Classes: `lm_head mixer hyper_down hyper_up hyper_inj gdn_ab gdn_qkv gdn_z gdn_out attn shared ple`, groups `hyper gdn gdn_rest`. |
| `ZINC_GPU_FINE` | Classes as int8 with a scale per `ZINC_GPU_FINE_GROUP` (16, 32 default, 64) and float activations (default `none`). |
| `ZINC_GPU_SIZES` | Print each class's VRAM bytes as int8, fine int8 and bf16. |
| `ZINC_GPU_ACT8` | `0`: float activations into the int8 matvecs (default int8, per 64). |
| `ZINC_NO_DEVSTEP` | Decode with host copies per matvec instead of the GPU-resident trunk. |
| `ZINC_NO_DEVPREFILL` | Prefill on the host path. |
| `ZINC_NO_GRAPHS` | No CUDA graphs. |
| `ZINC_XCACHE_MB` | VRAM expert cache size; `0` off. Default: the plan's (what is left after the trunk, the attention mirror and the MTP head, 700 MB kept; none under 8 experts a layer). |
| `ZINC_XCACHE_POLICY` | `lfu` (default: use counts halved every 64 tokens, the token's best 3 misses filled after it) or `lru2` (the old cache: LRU, second-miss admission, 2 fills a token). `ZINC_XCACHE_FILLS`, `ZINC_XCACHE_HALF`, `ZINC_XCACHE_WEIGHTED=1` (count router weight) tune `lfu`. `ZINC_XCACHE_STRATA=N`: Strata's batched swaps (every 2 tokens, gain 1.5, count 2, x0.92, N fills a round). `ZINC_XCACHE_REBAL=N`: per-layer quotas follow the counts every N tokens (`ZINC_XCACHE_FLOOR`, default 2 a layer). All opt-in: the replay finds them within ~1 point of the default (docs/26 §12). |
| `ZINC_XRES_LAYERS` | Layers whose 256 experts all sit in VRAM (the file's tiles: ~332 MiB a layer at BP3/Q4, 396 at Q4), run there with no CPU experts. Default: the plan's (only past 96 cache slots a layer; a layer if there is no room for 8). |
| `ZINC_VRAM_ADAPT` | `0`: serve sizes the expert cache and resident layers once at startup. Default on: they follow free VRAM (docs/26 §11); `ZINC_XCACHE_MB` / `ZINC_XRES_LAYERS` pin their part. |
| `ZINC_VRAM_KEEP_MB` | VRAM (MiB, or `3G`) zn leaves free for other programs, as `serve --vram-keep`. Default: 256 MiB with no display on the GPU, 512 with one. Set, the startup plan, the trunk upload and its retry, the cache's first size, the attention mirror and the MTP head's experts all leave it free (docs/26 §11.1). |
| `ZINC_XCACHE_MAX_MB` | The most VRAM (MiB, or `3G`) the routed experts may hold, the cache's slots and resident layers together, as `serve --expert-cache-max`; `0`: no VRAM expert cache. Default: no cap. It also bounds `ZINC_XCACHE_MB`. |
| `ZINC_NO_VMM` | The cache's slots in one plain allocation (no CUDA virtual memory): it cannot resize. |
| `ZINC_ROUTE_TRACE` | File: every routing choice, for `zn bench xcache --trace FILE` (`--slots N`, `--conv-us 0` raw-copy fills, `--seed-from TRACE` a saved profile). |
| `ZINC_XCACHE_SEED` | `0`: no saved counts; `1`: saved counts in every command. Default: `zn serve` writes the cache's counts to `~/.zinc/cache/xfreq-VARIANT.bin` (per weights and experts file) at exit and fills the slots from them at start; other commands start cold, so their outputs do not depend on the last session. |
| `ZINC_MIRROR_BORROW` | `1`: serve's expert cache holds the attention mirror's unbuilt room; the mirror takes it back as the context grows. |
| `ZINC_DEFER`, `ZINC_DEFER_MINW` | Expert deferral (`engine/defer.zig`, docs/24), off by default, lossy: each layer's `k` lowest-weight routed experts (or those under weight `x`; with both, at most `k` under `x`; 2 always stay) run while the GPU runs the next layer, and land at the end of that layer's MoE block with their own layer's inject weights. Device-step decode only (not prefill, verify rounds, resident layers or the last layer). `zn bench defer`: synthetic critical path. |
| `ZINC_DEFER_THREADS` | Threads of deferral's own (default 2, so the pool never waits for them); `0`: the pool's idle workers (steadier on a busy box, but a pool job in the GPU phase, PLE or CPU attention, waits for them first). |
| `ZINC_CPU_ROUTE` | `1`: resident layers route on the CPU (router logits come back) instead of the GPU's k_route; same logits either way. |
| `ZINC_XROUTE` | Decode routes cached layers on the GPU (`engine/xroute.zig`; off until measured on the real model): k_xroute picks the experts and finds the cached ones, the hits start at once, x comes down only for a miss, and the host runs a layer behind. `2` (any value but `0` or `1`): on, as designed; `1`: on, each flag taken at once (no layer behind); `0` or unset: the CPU routes. Same logits, hits and fills in all three. lfu only; tracing, deferral and prefetch keep the CPU routing; batched and verify rounds are unchanged (their hit lists are one row's). `ZINC_BENCH_HITS=5,38,85 zn bench step` compares them at set hit rates (`ZINC_BENCH_ALLHIT`, `ZINC_BENCH_ROUNDS`). |
| `ZINC_PLAN_DRY` | `serve`/`gen` print the plan for the real model's sizes and exit, loading nothing (also `zn plan [--vram-free 12G --ram-free 50G --ctx N --mtp]`). |
| `ZINC_VERBOSE` | `1` (or `--verbose` on `serve` and `chat`): the startup log as every `zn: ...` line the loaders print. Default: a header, one aligned row a stage, warnings marked `!`, a ready line. One line per generating request goes to stderr either way (time, route, client, prompt tokens and cached, tokens out, tok/s, tools, finish). Color and the check mark only on a terminal; `NO_COLOR`, pipes, `--no-color` and `--ascii-only` give plain ASCII. |
| `ZINC_GPU_PROF` | `1`: time every kernel (graphs off), print totals per kernel and matrix shape. |
| `ZINC_EMBED_VRAM` | With `ZINC_PLE_VRAM=1` the token embedding rows move to VRAM the CPU maps too, so a token not lately seen never waits on the drive. `0`: they stay in the mapped file. |
| `ZINC_PLE_ROUND_GPU` | A drafted round's PLE step on the GPU (default on Vulkan; not for two-branch rounds). `0`: on the CPU, with a stream round trip. |
| `ZINC_VK_GRAPHS` | Vulkan only. `1` / `0`: replay captured command buffers in decode, or record them again each step. Default: replay, except on AMD's Windows driver, where it is slower, and under `ZINC_VK_PROF`. |
| `ZINC_VK_PROF` | Vulkan only. `1`: GPU time per kernel at exit (a timestamp around each dispatch, summed by kernel name, most first). `2`: matrix kernels (`mm*`, `mmw_*`, `mmb_*`) split by shape (`rows x cols`). The window is 131072 dispatches. `ZINC_VK_PROF_SKIP=N`: start the window N dispatches in; with a skip it prints at the next host sync once the window fills, so it works in a long-running server. |
| `ZINC_VK_F16_GEMM` | Vulkan only. `0`: prefill's matrix products on int8 cooperative matrices (the int8 kernels' floats, bit for bit) instead of the f16 ones, which round each operand once to f16. |
| `ZINC_VK_ISA` | Vulkan only. A directory: per pipeline, the driver's statistics (register count, binary size, stack and local memory as reported) to stderr as `zn vk isa:`, and the ISA text to `<dir>/<kernel>.<block>.txt`. Needs `VK_KHR_pipeline_executable_properties`; skipped cleanly when the driver does not offer it. |
| `ZINC_TTFT_PROF` | `1`: break a prompt's time to first token into tokenize, prefix lookup, setup, chunks, finish, head, snapshot and push (host wall time), and inside the chunks: GPU waits, experts, attention, attention prep, GDN, PLE, hyper-connections and the rest. Backend-neutral (CUDA, Vulkan, Metal, CPU prefill). |
| `ZINC_PIN` | Default on: pool worker i on physical core i (both SMT siblings), core 0 left to the step thread. `0`: off; `cpu`: the first sibling only. |
| `ZINC_SERIAL_SHARED`, `ZINC_OLD_GDN_HEAD` | A/B switches: shared expert after the routed ones; two-pass GDN head kernel. |
| `ZINC_MIN_EXPERT_W`, `ZINC_ROUTE_HIST` | `kld` only: dynamic top-k threshold (a dead end, `21`); routing histogram. |
| `ZINC_KV` | `nvfp4`: NVFP4 KV cache (opt-in, `05`); default BF16. Tests ignore it. |
| `ZINC_QCH` | `0`: ignore a correction head `<experts>.qch` beside the experts file (docs/37). Tests ignore it. |
| `ZINC_EXPERT_PARTS` | Row parts per routed expert in decode; default 2, `1` = one task an expert. |
| `ZINC_NO_GEMM` | Prefill uses the old batched int8 kernel (float activations), not the tiled int8 GEMM. |
| `ZINC_NO_GROUP` | Matrices uploaded together still run one launch each. |
| `ZINC_GDN_SEQ`, `ZINC_IDX_SEQ` | `1`: the sequential GDN prefill kernel; prefill attention token by token, not the tiled chunk indexer. |
| `ZINC_PLE_CACHE_MB` | PLE n-gram rows kept in RAM (as stored, 256 B a BF16 row); `0` off. Default 512, at most 1/8 of available RAM. Decode's read-ahead threads come with it. |
| `ZINC_API_KEY` | `serve`: the API key, as `--api-key` (kept out of the process list). |
| `ZINC_GPU_ATTN` | `0`: decode attention on the CPU. Default: on the GPU. |
| `ZINC_NO_FUSE` | A/B switch: no fused decode kernels. |
| `ZINC_BF16_DOWN` | With a qmat experts file, keep `down` BF16. |
| `ZINC_MTP_HOST` | Keep the MTP head off the GPU-resident path. |
| `ZINC_DRAFT_VOCAB` | MTP draft vocabulary size (default 32768; `0`: the whole vocabulary). |
| `ZINC_MTP_XHOST` | Keep the MTP head's routed experts on the CPU (not in VRAM, whatever the plan reserved); otherwise the plan reserves them beside the mirror's first 16K tokens when they fit past the expert cache's floor, and the plan and head lines say when they are on the host instead. |
| `ZINC_DFLASH_MIX` | With `gen --dflash DIR`: lookup, the DFlash2 drafter and (with `--mtp`) the MTP head as sources; each round takes the one, or the two-branch tree of two, with the most expected tokens a ms (`spec_mix.zig`). |
| `ZINC_MTP_LOWRANK` | `r[,k[,shards]]` (r a multiple of 16; default k 8, shards 16): drafts on the host score the head's rows through a rank-r factor (subspace iteration on its weights, no training) and score exactly only the top k of each shard (`lowrank_head.zig`). Off by default. `ZINC_MTP_LOWRANK_CHECK=1` also runs the exact head and counts top-1 agreement (`gen` and `mtp-accept` print it). |
| `ZINC_SPEC_SIBLING` | `n` (1..8): the MTP head's runner-up at the first draft, and n - 1 head drafts after it, as the second branch of a two-branch device round; with the adaptive depth `spec_pick` keeps it only where its acceptance pays for the experts it adds. `gen` only; off by default. |
| `ZINC_BENCH_MTP_SMALL` | `zn bench mtp` times only the new draft path (less VRAM). |
| `ZINC_HOST_VERIFY` | Verify speculative drafts on the host path (A/B). |
| `ZINC_SPEC_MIN_ACCEPT` | Plain steps while the share of accepted drafts is below this (e.g. `0.5`); default off. Only with `ZINC_SPEC_FIXED=1`. |
| `ZINC_SPEC_FIXED` | `1`: always draft `--spec N` (MTP default 2) with the acceptance gate, instead of the adaptive depth (`spec.Depth`: per-position acceptance and measured round times, 0 when plain steps win; MTP up to `--spec N`, else 4). |
| `ZINC_SPEC_COPY` | `N` (0..15, default 7): the most tokens a round of `serve` copies from text already seen (the prompt, the reply so far) after a match of 8 tokens, where that beats the drafter by its measured acceptance; a request alone, with the adaptive depth. `0`: off. |
| `ZINC_SPEC_EVICT` | `0`: verify every draft, as before. Default (with the adaptive depth): `spec_pick` keeps the prefixes of both branches with the most tokens per ms, each draft priced by the distinct CPU experts it is guessed to add (a token's last routing; resident and cached experts free). |
| `ZINC_SPEC_PRIOR` | `1`: the adaptive depth starts each position's MTP acceptance at the head's measured chat rates (`spec.mtp_prior`: 0.69 / 0.65 / 0.63 / 0.58) instead of 0.5. `gen` only; off by default. |
| `ZINC_SPEC_CONF` | `0`: the MTP head reports no draft confidences (`spec_pick` then uses each position's mean acceptance). |
| `ZINC_SPEC_RECYCLE` | `1`: prompt lookup with no match drafts a chain of the model's last top token after each token (token recycling, arXiv 2408.08696; every verified row's argmax is kept). Default off. `zn bench recycle TOKENIZER FILE...`: lookup with and without it on recorded text, no model. |
| `ZINC_SPEC_ROUTE_KEY`, `ZINC_SPEC_ROUTE_STATS` | `pair`: guess a draft's experts by (previous, token) instead of token. `1`: print the guesses' recall and how many rounds were cut, at exit. |
| `ZINC_BENCH_PROF`, `ZINC_BENCH_VRAM`, `ZINC_BENCH_DRAFT_US` | `bench round`: kernel times of a 1- and 9-row round; the model's VRAM share of expert uses (%, default 20) and draft cost. |
| `ZINC_COMMIT` | `gate`: the commit recorded in the report. |
| `ZINC_THINK_SECONDS` | `serve`: seconds of thinking an API turn with no budget or effort gets, at the last measured decode rate. Default `90` (~900 tokens at 10 tok/s) since the 12-12 eval A/B (docs/34: same tool-call and coding scores, ~30% less coding time); `0` turns it off (the level's tokens only). |
| `ZINC_THINK_PRESENCE` | `serve`: presence penalty (-2 to 2) while the model thinks, up to `</think>`; the answer and tool calls keep the request's own (0 with tools, else 1.5). Replaces the default for requests that send no sampling fields (a harness turn: no `presence_penalty`). A request's `thinking_presence_penalty` field sets it for that request, whatever else it sends. Unset: the same penalty all through. |
| `ZINC_BENCH_TOKENS` | `bench gpu`: tokens in the prefill GEMM (default 32). |
| `ZINC_GDN_BENCH`, `ZINC_FUSE_BENCH`, `ZINC_ATTN_BENCH`, `ZINC_NO_THP` | Tests and benchmark programs only. |

Thinking budget (2026-12-07; `src/tok/think_level.zig`, `src/engine/think_budget.zig`): a level is a cap on thinking tokens, never a template change. `low` 512, `medium` 2K, `high` 8K, `xhigh` 32K, a number, `off`, or `auto` (the default in `zn chat` and the web UI; an API client gets it only on the `X-Zinc-Think: auto` opt-in, below: by word matching on the user's last typed words, no model call. A greeting or short chat 512, a story, poem or joke 1K, a plain question 1K-2K, code, maths, proofs, debugging 4K (about a minute at 70 tok/s), 8K when the message is long; a tool-result turn is judged on the typed ask before it, 2K when there is none). Under one shared cap (a server's `max_tokens`) a quarter of it, 256 at least, stays for the answer. At the cap the reply stops, a closing sentence (Qwen's: "Considering the limited time by the user, I have to give the solution based on the thinking directly now.") and `</think>` go in, and a second `generateStream` carries on: the history is a prefix, so only those tokens are prefilled, and the end-of-prompt snapshot stays at the user's prompt (`Session.mid_reply`). The system turn's effort line says `high` for every level but `xhigh` (`chat.Options.stable_effort`, set by `serve`, `chat` and `gen`), so changing levels keeps every cached prefix. API fields: OpenAI `reasoning_effort` (`none`, `minimal` 256, `low`, `medium`, `high`, `xhigh`), `thinking_budget` (top level or `chat_template_kwargs`), `enable_thinking: false`; Anthropic `thinking: {type: enabled, budget_tokens}` / `disabled` / `adaptive` and `output_config.effort` (an API turn honours the client's explicit `budget_tokens`/effort exactly (no ask: `high`); Zinc Auto applies only on the client's opt-in (`X-Zinc-Think: auto`, which `zn claude` sends via `ANTHROPIC_CUSTOM_HEADERS`; docs/29); with no explicit ask, Auto included, `ZINC_THINK_SECONDS=90` (opt-in for now; off by default until the eval A/B) also stops the thinking after about 90 s at the last measured decode rate: about 900 tokens at 10 tok/s, the level's cap from about 91 tok/s, no time cap until a reply has been measured; it closes as at a token cap); ``thinking: {type: adaptive}`` takes `output_config.effort` when given (``max`` -> xhigh), else Auto; returned thinking blocks carry a signature, and an assistant turn's history is rendered verbatim, so each tool round's prompt extends the last byte for byte (no trimmed preamble, no repeated greeting); a Claude Code `memory_*` entry is a client-executed tool, kept as sent (its built-in schema supplied when none); Responses `reasoning.effort`. `max_tokens` / `max_completion_tokens` / `max_output_tokens` cap thinking and answer together. `zn gen --user` takes `--think`. In `zn chat` the thinking and the answer have separate budgets: `/think auto|off|low|medium|high|xhigh|N`, `/max N|auto`; a reply cut at `/max` says so and `continue` (or `/continue`) carries on from its own tokens.

`serve` (OpenAI chat, Anthropic messages, Responses): `max_tokens` (default 131072, at most 1M; the context caps it; thinking and answer share it, the thinking has its own cap; a reply the repeat guard stops, a span of 16 tokens seen 3 times, ends as at `max_tokens`: `finish_reason: length`, Anthropic `max_tokens`, Responses `incomplete`; it never watches a tool call's body or a reply under a grammar, `response_format` or `tool_choice` constraint), `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `stop` / `stop_sequences` (up to 8; the stop text is not sent; Anthropic reports `stop_reason: stop_sequence`), tools, reasoning effort. Image parts (2026-12-07) in all three APIs as base64 data: OpenAI `image_url` data URLs, Anthropic `image` with a base64 source, Responses `input_image`; remote URLs are refused; PNG and JPEG, resized within a 2048x2048 pixel budget.

For `gen` and `serve`, indexed prompt lookup drafts up to 8 tokens per round by default. Use `--spec N` to set the depth or `--spec 0` to disable speculative decoding. With `--mtp FILE`, the MTP head drafts at depth 2 unless you set `--spec`. The main model verifies drafts with greedy argmax or the usual filtered sampling distribution. Switching speculation on or off can change the sampled sequence for a fixed seed. Batched verification and single-token decoding can round logits differently, which can affect close greedy choices.

`serve` flags besides `--model`, `--port`, `--threads`, `--ctx`, `--gpu`, `--experts`: `--spec N`, `--mtp FILE`, `--read-timeout SECS` (whole request, default 60, then 408), `--queue-timeout SECS` (wait for the model, default 600, then 503, Anthropic 529, with Retry-After), `--gen-timeout SECS` / `--gen-idle SECS` (each generation's time caps, issue #73: default 3600 from the first generated token (prefill does not count), and 300 with no progress, 0 off; a tool loop's every step is a generation of its own; else `ZINC_GEN_TIMEOUT` / `ZINC_GEN_IDLE`, e.g. in `~/.zinc/serve.env` for `zn service`, else `"gen_timeout"` / `"gen_idle"` in `~/.zinc/config.json`; progress is a token, a prefill chunk, or the model's work for a request this one waits behind; a cut reply ends as at `max_tokens`: `finish_reason: length`, Anthropic `max_tokens`, Responses `incomplete`, a clean end of stream and one log line; checked between tokens and chunks, so a step that hangs ends after it), `--api-key KEY` (needed by peers other than loopback on every route, and by Tailscale peers for anything but chat; docs/29), `--tool-grammar` (also constrain tool calls under `tool_choice` auto; off by default), `--compact-at N` (tokens at which a stored conversation is compacted, default 131072, provisional; 0 off; docs/28), `--no-grammar` (do not enforce `response_format`, tool schemas or `tool_choice`, `docs/24`), `--no-tools` (no built-in tools anywhere, /zinc conversations included; on `/v1` they run only when a request opts in with `"zinc_tools": true` or a web_search server-tool entry, `docs/29`), `--host IP` (bind address), `--sessions N` (client state slots, 1-64, default 3), `--conv-budget GB` / `--conv-idle MIN` (saved conversations and spilled prefixes: default budget 10% of the free space where `~/.zinc/cache` lives, within 2 and 20 GB, re-read at each save so a filling disk lowers it; an explicit GB wins, 0 is off; idle default 5 min; docs/28), `--ascii-only` / `--no-ascii-only` / `--ascii-output`, `--ui DIR`, `--ram N` / `--lite` (a resident-RAM budget in GB for the whole engine, also on `chat`, `gen`, `plan` and `bench model`; `--lite` = `--ram 8`; refused below the minimum; context stays up to 1M; docs/36 "Lite mode"), `--vram-keep MIB` (VRAM left free for other programs, at start and while it runs; default 256 MiB, 512 with a display on the GPU) and `--expert-cache-max MIB` (the most VRAM the routed experts hold; `0` none; default no cap), for a card shared with another server (docs/26 §11.1; each also from `ZINC_VRAM_KEEP_MB` / `ZINC_XCACHE_MAX_MB`, else `"vram_keep_mib"` / `"expert_cache_max_mib"` in `~/.zinc/config.json` or the admin API's `vram_keep` / `expert_cache_max`; flag over variable over file, so the admin API shows the value in force and refuses a change a flag or variable would override; `zn plan` takes the same two flags). The chat UI at `/` comes from `--ui DIR`, else the copy compiled in (`zig build -Dui=auto|on|off`, from `build/ui`), else `~/.zinc/ui` (`~/.q4z/ui` if that is the data directory), else a built-in page; hashed assets under `/_app/immutable/` are sent `immutable`, embedded files gzipped when the client accepts it, and its MIT license is at `/licenses/llama-ui.txt`. Keyless peers must send a local (or this machine's Tailscale) Host and Origin; at most 64 connections, the last 16 for loopback (503 past that). Every request reseeds sampling from its `seed`, else fresh entropy. `--image-max-pixels N` (images are resized to at most N pixels; unset, up to the model's 4194304 (2048 x 2048, 4096 image tokens) when the GPU tower fits, else 1048576 for the CPU, and less when the context is short; smaller images keep their size; the vision tower runs on the GPU when its VRAM allows, else the CPU; streams send `prompt_progress` or keep-alives while it runs).

`just` wraps the common tasks (`just --list`): `setup`, `ui`, `build`, `test`, `ci`, `serve`, `gen`, `quant` (GPTQ bitplane, rotated, over `ZINC_CALIB_TEXT`), `kld`, `gate`, `gate-refs`, `bench [gpu|experts|mtp]`, `ptx`, `install` (to `ZINC_BIN_DIR`, default `~/.local/bin`), `clean`.

`zn ple-extract [--model DIR] [--format q8|bf16|q8g128|q4] [--from FILE.bf16] [--hot N] [--hot-text FILE]`: writes the PLE n-gram table once, uncompressed (btrfs `FS_NOCOMP_FL`), to `~/.zinc/cache/ple/ple-<fingerprint>.<codec>`: 41 GB BF16, 21.8 GB q8 (`q8g32`, the default: int8 in 32-value groups, least-squares scales, 0.47% row error), 20.8 GB q8g128, 11.5 GB q4g32. In q8 the `--hot N` rows (default 1% of the table) that `--hot-text` (default `~/.zinc/calib.txt`) reads most stay BF16 in a side table (+256 B each). `--from` converts a BF16 extract instead of reading the checkpoint (the model dir is still read for the hot rows: config, tokenizer, hash vectors). A stopped run resumes. The loader takes the q8 extract, else the BF16 one; `ZINC_PLE_CODEC=bf16` (or a codec) picks one. Cold random rows: 4x faster than the zstd-compressed checkpoint.

`chat` (2026-12-07): an interactive REPL on one `Session` (`src/cli/chat.zig`, `src/cli/chat/`). Flags as `serve` (`--model`, `--experts`, `--gpu`, `--threads`, `--ctx`, `--spec`, `--mtp`, `--ascii-only`) plus `--system`, `--think`, `--temp`, `--top-p`, `--top-k`, `--seed`, `--max-tokens` (the answer's budget: default 128K within the context left: Qwen advises 32K, 80K for hard problems, and the thinking is capped by `/think`, not by this; `/max` alone prints it), `--prompt TEXT` and `--image FILE` (one reply and exit; piped stdin is appended), `--show-thinking`, `--no-color`. Sampling defaults come from `generation_config.json`. Each turn renders the whole conversation through the chat template; the session reuses the prefix. After each reply chat keeps the end-of-prompt snapshot (`ZINC_CHAT_MARKS`, default 3, `0` off), so `/retry` and `/undo` restart from the previous prompt's end instead of prefilling everything again. The snapshots copy the recurrent state and share KV pages; `/stats` shows their size. Ctrl+C is read as a byte between tokens, so it cannot cut a prefill short. Input history: `<data dir>/chat_history`, 1000 entries. Terminal (2026-12-08): Enter echoes and starts the spinner before any tokenizing; the live area redraws as one synchronized update and re-flows on a narrower terminal; thinking (`/think show`) wraps dim at word boundaries a column short of the edge, re-reading the width as it streams; a `∴ thought 4.2s · 380 tok` line follows it; while it thinks the live line is one clean line, a headline read off the thinking stream (`src/tok/headline.zig`, no model pass: "Sketching the characters…") and a timer, cut by display width, with fences, block art and markup left out; engine diagnostics (stderr) go to `<data dir>/chat_diag.log` and each new line shows once above the prompt (`diag.zig`); Shift+Enter (CSI u or modifyOtherKeys), Alt+Enter or a trailing `\` add a line; SIGWINCH redraws the prompt; two Ctrl+C at an empty prompt quit; `NO_COLOR` keeps the line editor (TERM=dumb or a pipe gets plain lines of any length).

Project instructions and headless mode (2026-12-09, harness-only; never on /v1 turns; code in `src/cli/chat/instructions.zig`, `headless.zig`, `agent_turn.zig`): at session start `zn chat` loads AGENTS.md and CLAUDE.md — `~/.config/zinc/AGENTS.md` and `~/.claude/CLAUDE.md` first, then both files in each directory from the git root (first ancestor with `.git`) down to the cwd (`--cwd DIR` in headless mode), farthest first so the nearest wins on conflict, each headed `[Instructions from <path>]`. A line `@file` (or `@/abs/file`) imports that file too, one level deep only (imports of imports stay literal text). Containment: each file is opened once and read from that handle, checked by the opened file's real path. A project file (and its `@import`s) must lie under the project root (the git root, or the cwd when there is no `.git`); the two home files are allowed by exact path only, and only their own imports may use home — a project `@import` into home (even when home is the repo's parent) is refused, as is a symlink escaping either root; without a `.git` the walk stops at the cwd. Caps: 32 KiB a file (with imports) and 128 KiB for the block; a cut is noted in the block and in `/instructions`. The block joins the system prompt after Zinc's own text (and after `--system`/`/system`'s text; `/system -` drops only the user's part; `/clear` keeps both, once). `/instructions` lists the files loaded (path, bytes, cut note), or says none was found.

Headless: `zn chat -p "task"` (`-p -` reads the prompt from stdin) runs one task non-interactively and exits — 0 on a final answer, non-zero on error or `--timeout SEC` expiry. With a `zn serve` running, `-p` uses it as a harness turn through the conversations API (one model in RAM, not two; `--output-format` honored, local instructions folded into the turn's settings); with no server it loads the model locally as before. `--local` forces the local engine. `--prompt TEXT` (not `-p`) stays a plain one-shot with no tools, and piped stdin appends to it as before. Options: `--output-format text|json|stream-json` (text: the reply through the usual display; json: one object `{answer, reasoning, usage{prompt_tokens, cached_tokens, completion_tokens, total_tokens}, truncated, outcome}`; stream-json: one JSON event per line — `reasoning_delta`, `text_delta`, `tool_start`/`tool_call`/`tool_result` (zinc events verbatim), and a final `{type:final, text, usage, outcome}`), `--max-turns N` (tool-loop steps; 0 = the loop default, 8), `--allowed-tools a,b` (only these built-ins/MCP tools are offered; `--no-tools` or `--allowed-tools ""` offers none), `--cwd DIR`, `--timeout SEC` (fraction allowed; 0 = none; checked between tokens, after each prefill chunk, and between loop steps after a tool call, so a runaway sandbox call still finishes). Headless runs zn's built-in tools and MCP servers through the same loop as the server (docs/29), honouring the user's tool approval setting; `--allowed-tools` is the explicit approval list for `-p` (a named tool runs, others are not offered). Tool calls are grammar-constrained only when the auto grammar is switched on (off by default). A call that would need approval is an error, not a wait. The reply is saved to the conversation store like a one-shot chat.

`chat` smooth inline (2026-12-09, owner: "smooth and simple, inline like Claude Code, no extra animation"): output stays in the terminal scrollback with the prompt and one status line at the bottom. Streaming redraws only the growing block (DEC 2026 synchronized output where supported, cursor hidden while drawing, ~30 fps ticker, no full-screen redraw per token); markdown renders as it streams (headings, lists, quotes, pipe tables, fenced code highlighted by language with restrained colours: keywords cyan, strings amber, comments dim). One status line while working: a single spinner character (no braille animation), the live thinking headline, elapsed, and a context meter (% used); nothing else moves. Tool calls print as one-line summaries (`Read src/x.zig · 120 lines`, `Bash zig build test · ok 3.2s`, `Edit a.py · +3 -1`) with output collapsed; Ctrl+O shows the last call in full, edits show a plain coloured diff, errors show their first lines. Remote (`zn serve`) tool events arrive as zinc SSE events (`zinc_tools:true` in the request) and approvals are an inline `y / n / always` prompt answered via `POST /zinc/tools/approve`. Input: multi-line (Ctrl+J, Shift/Alt+Enter, trailing `\`), history (Up, Ctrl+R reverse search), slash commands with Tab completion and one-line descriptions, `@file` completion over `git ls-files`, Esc or Ctrl+C interrupts, typing while it works queues the message. `NO_COLOR`, narrow terminals, light/dark backgrounds and non-TTY output all stay plain/safe. Demo: `python3 scripts/chat-demo.py [cast]` drives `zn chat` against a fake model server in a pty and writes an asciinema cast (no real model).

## 1. Commands

```
quarry preflight [--json]
quarry pack   --teacher <dir> --out <pack> [--tokens 1M] [--tier auto|L0|L1|L2] [--qat auto|off|force]
quarry inspect <pack> [--tensors] [--profile]
quarry gate   <pack> --corpus <dir> [--scope fast|full]
quarry replay <trace> --pack <pack> [--cache-bytes N] [--slots-per-layer N] [--write-profile]
quarry recert <pack>
quarry run    --pack <pack> [--ctx 1m] [--snapshot auto|off] [--stats] [--trace-out <file>]
quarry snap   ls | rm <id> | gc [--dry-run]
```

### `preflight`

Measures and prints. Never writes anything except the profile it is asked to write.

What it prints on **this** machine as of 2026-12-04 — i.e. it refuses today:

```
RAM          30 GiB total, 18 in use, 11 available   ✗
SWAP         30 GiB zram, 16 in use                  ✗  refuse (failure matrix cond. 2)
VRAM         8.0 GiB total, 3.31 in use, 4.69 free
DDR5 triad   -- not measured yet
PCIe H2D     -- not measured yet
NVMe         -- not measured yet, 241 GiB free
Huge pages   2 MiB: available

tier: none
quarry: cannot start. L0 needs 28.3 GiB free; 11 GiB is available (shortfall 17.3 GiB).
        16 GiB of swap is already in use — resolve that first.
        Close applications, or run with --tier L2 for a lower-quality pack.
```

A healthy run on an L0 box would look like this instead:

```
RAM          30.6 GiB usable, 3.2 in use, 27.4 available   ✓
DDR5 triad   68.4 GB/s (8 threads, 1 GiB)
PCIe H2D     23.9 GB/s (pinned, 256 MiB)
VRAM         8.0 GiB total, 2.14 in use, 5.86 free
NVMe         4.7 GB/s (4 MiB qd32), 241 GiB free
Huge pages   2 MiB: available (MADV_COLLAPSE ok)

tier: L0
  pack          16.1 GiB  (3-bit hot experts, 4-bit down_proj)
  context       5.7 GiB   (4-bit KV + indexer + window + GDN state)
  engram cache  3.0 GiB
  expert cache  2.2 GiB VRAM  -> slots_per_layer 40
  decode        51 tok/s uncached, ~76 at 55% hit (unmeasured — see `07`)
```

Exit 0 if any tier fits, **2 if none does**, with the reservation printed. Note the two independent refusals in the sample above: low free RAM *and* live swap. Either alone stops the run.

That message is the whole point of the command. Refusing with a number beats swapping for an hour.

### `pack`

Translation. Streams the teacher block-wise, quantizes, writes the pack, then the profile. Prints S0–S4 (`04`).

`--qat auto` runs translation, evaluates the fast gate, and escalates only if the gate fails. `force` always trains; `off` never does.

**Exit:** 0 pack written and fast gate passed; 3 pack written but gate failed (pack is kept, `--qat force` is the next step); 2 insufficient disk or RAM; 4 teacher hash mismatch.

### `gate`

`--scope fast` is the in-run KLD check (~90 s). `--scope full` adds the needle sweep and the agentic trace (~15 min).

Output is a table, never a single word:

```
mean KLD      0.0381   (limit 0.040)   pass
p99 KLD       0.3812   (limit 0.500)   pass
top-5 agree   99.71%   (limit 99.60%)  pass
needle@1M     0.99     (limit 0.98)    pass
agentic 20/20 17 pass  (limit 16)      pass
```

**Exit 3 on any failure.** The pack stays on disk so the escalation can reuse it.

### `run`

The interactive path. Loads pack and profile, restores the newest matching snapshot, then reads prompts from stdin.

```
quarry> explain the scheduler in src/sched/scheduler.zig
[snapshot] hit 41,728 tokens, restored in 31 ms
[decode] 71.4 tok/s, 1M ctx, hit 58%, p99 9.1 ms
```

`--stats` prints a per-token line to stderr; `--trace-out` records routing for replay.

### `recert`

Re-runs every autotune measurement and rewrites the profile. Required after a CPU, driver or kernel change. ~4 minutes.

## 2. `quarry.toml`

Searched in `./quarry.toml`, then `$QUARRY_HOME/quarry.toml`. Every key has a defensible default; the file exists to override, not to configure from scratch.

```toml
[general]
home = "~/.local/share/quarry"
log_keep = 20
threads = 8
affinity = [0,1,2,3,4,5,6,7]      # physical cores on Ryzen 7 9700X (siblings 8..15 left for indexer/OS; auto-discovered from sysfs)

[context]
max_tokens = 1048576
kv_bits = 4                        # 2 is an experiment behind a flag
recent_window = 4096               # fp16 tail, always exact
snapshot = "auto"                  # auto | off
snapshot_dir = "~/.local/share/quarry/snap"

[cache]
mode = "auto"                      # auto | off | fixed
bytes = 0                          # 0 = let preflight decide
slots_per_layer = 0                # 0 = derive from bytes
admission = "two_hit"              # lru | two_hit
shrink_floor_bytes = 1610612736    # never smaller than this

[decode]
mtp = true
mtp_depth = 1
mtp_window = 64                    # hysteresis window, tokens
mtp_enable_net = 0.12              # enable above this net benefit
mtp_disable_net = 0.04             # disable below this (separate threshold)

[prefill]
chunk_tokens = 16384
graph_replay = true

[correctness]
fast_math = false                  # never true on a path that feeds a metric
deterministic = false              # true disables MTP and fixes reduction order (−25%)
router_on_cpu = true
router_oracle_check = true         # diff top-8 against GPU once per 100K tokens

[trace]
enabled = true
max_bytes = 524288000              # the 500 MB ring
include_mtp = false

[gate]
mean_kld = 0.040
p99_kld = 0.500
top5 = 0.996
needle_1m = 0.98
agentic_pass = 16
```

Two keys worth calling out. **`fast_math = false` by default** because the gate must see the same arithmetic every run (`08`). **`deterministic = false`** because MTP speculation and nondeterministic reductions are worth ~25% and the user asked for speed; flipping it is a one-line way to get reproducible output for diffing agent behaviour.

## 3. Exit codes

| Code | Meaning | What the caller should do |
|---|---|---|
| 0 | Success | — |
| 1 | Usage error | Fix the command line |
| 2 | **Refused: resources** (also: a failed download) | Free memory, pick a lower tier, or accept the printed reservation |
| 3 | Gate failed | Pack is usable-but-unproven; escalate with `--qat force` |
| 4 | Pack invalid | Checksum, magic, or version mismatch; re-run `pack` |
| 5 | Device mismatch | Profile is for another machine; run `recert` |
| 6 | Snapshot store corrupt | `quarry snap gc --dry-run`, then `gc`; the pack is unaffected |
| 7 | GPU reset / driver loss | KV pages flushed; restart after GPU recovers (`18`) |
| 8 | Engram NVMe read failure | Hardware/disk error after 2 retries; check NVMe health (`18`) |
| 9 | Router oracle divergence | Stop-the-line correctness bug; inspect dumped routes (`18`) |
| 10 | NaN or Inf in hidden state | Stop-the-line correctness bug; inspect reported layer (`18`) |

Code 2 is the one that matters. Nothing in this system is allowed to degrade silently except the expert cache, and even that must print one line when it shrinks.

## 4. The refusal contract

Three rules, because a memory-hungry tool that lies about its footprint is worse than one that will not start:

1. **Reserve before allocate.** A component asks the broker for bytes and either gets them or fails; there is no "allocate and check after". Same discipline TQF adopted, and it is what makes the preflight numbers enforceable.
2. **Never touch swap.** If the pack would page, refuse at startup rather than during decode. Paging a 16 GB weight set turns 7 ms into seconds and looks like a kernel bug.
3. **Say the number.** Every refusal names what was needed, what was available, and which tier would fit. "Out of memory" is not an error message.

## 5. What there is deliberately no command for

- ~~**No `serve`.**~~ Built: `zn serve` (OpenAI chat, Anthropic messages, Responses), one request generating at a time; agents need it.
- ~~**No `download`.**~~ Built: `zn pull --run` (resumable download from Hugging Face; without `--run` it only prints the plan; compiled, not yet exercised).
- **No `export`.** The pack is the format. If another tool wants the weights, it can read the spec.
- **No `convert`.** No GGUF in either direction (D1).
