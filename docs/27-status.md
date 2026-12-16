# 27. Detailed status

The full status table and command details that used to open the README (moved 2026-12-07). Measurements live in [docs/22](22-roadmap-status.md).

## Status

Checked means there is a test or a measurement behind it.

| Part | State |
|---|---|
| Forward pass (`src/engine`) | Checked against a NumPy port of the reference `transformers` code on a tiny model, per layer and per token, and that port matches real `transformers` (torch 2.15 CPU): logits within 5e-6 over the whole sequence and token by token with the cache, hidden states within 1.2e-5 (`tools/golden/check_against_transformers.py`). Generates sensible text from the real checkpoint and has completed a Codex session. |
| Chat format (`src/tok/chat.zig`) | 12 request shapes render byte-identical to the base model's template, and the token ids for the vendor's example match on the real tokenizer. User and tool text cannot become control tokens. |
| `zn serve` (OpenAI, Anthropic and Responses APIs) | Runs the checked engine. `/v1/chat/completions`, `/v1/messages` and `/v1/responses` (what Codex speaks), streaming or not; tool-call arguments are typed by the request's schemas. Each prompt's end state is snapshotted, so an agent's next turn only prefills what is new. On the real checkpoint a non-streaming chat completion returned the right answer with the reasoning split out; the streaming routes and tool calls have run on the tiny model and against captured Codex requests, and Codex has completed a full session against the real model (see launchers). Connections are threaded: health and model lists answer during a generation; long prefills send keep-alive events and resume if the client reconnects. Local Host/Origin only, at most 64 connections, read and queue deadlines (408, 503/529), optional `--api-key`; sampling reseeds per request. |
| `zn gen` | Works, raw (`--prompt`) or chat (`--user`). |
| Speed | 2026-12-07 measurement (the README carries the current headline numbers; this row is the dated run behind `docs/22`). RTX 3070 Ti (8 GB), Ryzen 9700X, DDR5-6000, 30 GB RAM shared with a busy desktop. Decode runs the trunk on the GPU (`devstep.zig`: streams, hyper-connections, GDN and its state, shared expert in VRAM; one CPU handoff a layer for the routed experts; CUDA graphs; int8 weights x int8 activations) and the routed experts on the CPU with the AVX-512 bitplane kernels: 52.6-54.1 tok/s after a 39-token prompt and 48.6-51.5 after an 8,029-token one, with decode attention on the GPU too (the default; `ZINC_GPU_ATTN=0`: 50.0-50.4 and 37.0-37.7), measured on the loaded desktop (`docs/22`). The experts are locked in RAM if the memlock limit allows, otherwise copied into anonymous memory at startup (6 s), which keeps them from being dropped under memory pressure (file-mapped: 4-8 tok/s). Prefill keeps the trunk on the GPU too (`prefill_dev.zig`): 242-254 tok/s at 8,029 tokens. A VRAM expert cache uses what VRAM is left (3-4 experts a layer here; no measurable gain). `gen` prints a time breakdown and page faults. |
| Long prompts | Sparse attention (past 2,048 tokens) has its output checked on the tiny model only. The KV cache is BF16 by default: 20 KiB a token for the real model, so 100K tokens is about 2 GB. `ZINC_KV=nvfp4` stores 4-bit NVFP4 instead (592 of 2048 bytes a token and layer); on the tiny model it stays close to BF16 (mean KL ~1e-3), not yet measured on the real model. KV rows sit in shared 256-token pages, so prompt snapshots do not copy them. The context limit defaults to 1M (`--ctx` in serve, chat, gen and setup): a cap, nothing is sized for it. The plan sizes the GPU attention mirror, the MTP head and the session RAM for 32K (`placement.working`); a longer conversation puts mirror layers on the CPU (the plan line says so). Before each request its KV (prompt plus up to 32K of reply) must fit in free RAM: if BF16 would not but NVFP4 would and the conversation is past `--kv-nvfp4-after` tokens (default 131072; `never` to refuse), its KV is re-encoded to NVFP4 at that request boundary (tiny model: KL vs BF16 within the NVFP4-from-start bounds); else the request fails with "context too large for available memory". A new conversation starts in BF16 again. NVFP4 states skip the disk cache. Not measured on the real model. The prefill indexer selects a whole chunk at once, on the GPU when its keys fit (`pf_sel.zig`); prefill attention past what VRAM holds runs over gathered K/V; decode keeps every layer's index keys in VRAM when whole layers do not fit (docs/35: cost model, `zn bench long`, needle tests to 1.1M positions on the tiny model). On the real model an 8,029-token prompt has been timed (see Speed); nothing longer has run, and long-context quality is not measured. |
| Tokenizer | Pre-splits text like `tokenizer.json`'s regex, then BPE per piece, honouring `model.ignore_merges` (Qwen4 sets it: a piece that is itself a vocabulary token encodes to that one token, as tiktoken and the reference do). Matches the reference `tokenizers` library (0.23) token for token on the real vocabulary across 114 files (every doc and source file here) plus a Unicode stress text (CJK, emoji with joiners, combining marks, RTL scripts, CRLF, digit runs): `zn tokenize` and `tools/golden/tokcmp.py`. That corpus is mostly English and missed 201 `ignore_merges` words (e.g. ` факт`, `加拿大`, ` selanjutnya`; review C4) that merges cannot reach; those now match too (the tiny-vocabulary test in `bpe.zig` and the `zn tokenize` checks against tiktoken/HF), but broad multilingual parity is otherwise unmeasured. |
| Web UI, ASCII-only input | `GET /` serves a chat page; `--ascii-only` (or the wizard) reduces client text to ASCII (#5). Unit-tested; neither has been used against the real model. |
| Quantized experts (#4: `zn quant`, `zn calib`) | One-time conversion of the experts into a file beside the checkpoint. Without `--gptq`: `quant --bitplane` (gate_up 3-bit BP3, down 4-bit Q4, groups of 128) weighted by `zn calib` importance, 12.97 GiB; `serve` and `gen` load `~/.zinc/models/experts.q4x` (`--experts none` for BF16). Real model against the original weights, 511 positions of `docs/04`: KL 0.102-0.104 nats, same top token 86.3-86.9%, perplexity 6.37 vs 6.34. `quant --bitplane --gptq` (`zn setup` builds its experts with `--gptq`) measured KL 0.079, top token 86.1%, perplexity 6.27. Both are above the gate's 0.050 mean-KL hard fail by `zn kld`; the gate itself has run only on the non-GPTQ experts. 2-bit (KL 0.39) and 2/3-bit (0.31) are too lossy. The quantizer fits scales with 16-wide vectors (~10 ns a weight). |
| Correction head (`zn qch-train`, `37`) | A rank-r head on `lm_head`'s input, `x += B A n(x)`, trained by KL against BF16 reference logits; `<experts>.qch` beside the experts is applied on the CPU and GPU paths (`ZINC_QCH=0` off). Widened tiny model, held-out text: -5% KL at r/H = 1/8, -15% at full rank. EoRA corrections on the experts (variant C) go further but cost 12-25x the values on the expert path; measured, not integrated. **Not run on the real model.** |
| Bitplane kernels (`BP2`/`BP3`/`Q4`) | Hand-written AVX-512 (Zen 5 asm for BP3/BP2, C intrinsics for Q4), bit-exact with C oracles, 176-189 GMAC/s a core in L2. The engine uses BP3 and Q4 for the routed experts (decode and prefill); int8 activations with one scale per vector measured harmless. |
| Image input | `serve` takes images in all three APIs (base64 PNG or JPEG; no remote URLs): the vision tower runs on the CPU, image tokens get M-RoPE positions, prompt reuse checks the images. The tower matches transformers (cosine 1.000000, max diff 1e-5), and image requests work end to end through `serve` on the real model. |
| Quality gate (`zn gate`) | KL, top-1 and top-5 over held-out prose, code, tool and math texts against `docs/04`'s thresholds; exit 3 on a hard fail. **It fails on the real model** (exit 3, bitplane experts, 512 tokens a set): mean KL 0.063 on code (hard fail above 0.040), 0.222 on prose and 1.10 on tool use (above 0.050); math, at 0.041, is under the hard fail. The tool-use set's chat-format text is discussed in `docs/22`. |
| ZIR packages (`zn zir`) | A download format: manifest plus content-addressed shards (`docs/23`). `zir build`, `zir verify`, and `--model PKG` for `gen`/`serve`/`kld`; PLE tables may be stored as q8 or q4 rows. `zn pull` downloads one (resumable, signed manifest, `--no-vision`/`--no-mtp`); `zn zir sign|keygen|publish`. Tested on synthetic inputs; not published yet (repository name and release key are the owner's to choose). |
| `zn pull --run` | Downloads the checkpoint into `~/.zinc/models/raw` (resumable, deletes nothing). Rewritten and compiled, not yet exercised. |
| `zn pack` / `.qpk` | Left over from the old pipeline: the engine cannot load a `.qpk`, quantization quality was never measured, and the n-gram table is mis-packed. |
| GPU (`--gpu auto\|off\|N`) | CUDA, compute 7.5+, or 6.1+ (Pascal) on the sm_61 kernels (docs/31). The per-token weights go to VRAM (2.25 GiB as int8 with an f16 scale per 64 when bf16 does not fit; routers stay bf16); decode and prefill keep the trunk resident there. Kernels are checked against the CPU; the real model through the GPU path measured KL 0.102. `auto` is the default. A card shared with another server: `--expert-cache-max MIB` caps the experts' VRAM, `--vram-keep MIB` leaves VRAM free for other programs (docs/26 §11.1). |
| Indexed prompt lookup | `zn gen` and `zn serve` draft up to 8 tokens per round by default. `--spec N` sets the depth. `--spec 0` disables speculative decoding. Prior measurements showed about 10% higher throughput on a code rewrite and no change on an essay. |
| MTP | The checkpoint has no MTP weights; `zn pull --mtp` fetches the base model's head (1.7 GB). `gen`/`serve --mtp FILE` draft with it (depth `--spec N`, default 2), and it is fed the prompt during prefill. Greedy output matches plain decoding on the tiny model. On the real model, draft acceptance is 49.5% on prose and 81.2% on code (depth 1), but speculation is **slower** than plain decoding (prose 27.4 vs 42.5 tok/s at depth 1, code 30.6 vs 38.5 at depth 2): leave it off. Since (not timed on the real model): rounds serve resident and cached experts from VRAM for every row (they ran every expert on the CPU), the depth adapts per conversation (`ZINC_SPEC_FIXED=1` for the old fixed depth), and two-branch rounds run at any temperature. `zn bench round` (random weights, 3070 Ti): a 9-row round 9.6 ms vs a 2.5 ms step (4 layers); the trunk's small-n GEMMs cost ~2x the matvecs, the next lever. Drafts since: a 32K draft vocabulary and the head's experts in VRAM while drafting, ~1.7 -> ~0.7 ms a draft in `zn bench mtp` (docs/07, with the measurement run for `zn mtp-tune`). |
| Constrained output (`docs/25`) | `serve` enforces `response_format` (`json_object`, `json_schema`), Responses `text.format`, Anthropic `output_format`, tool-call names, parameters and typed values, and `tool_choice` (`required`, a named tool). Masks come from a byte automaton walked over a vocab trie (on the real vocabulary 0.25 ms inside strings, 0.01 ms elsewhere, 1.2 ms in the last characters of a `maxLength` string); tokens the grammar forces are fed in one batch (2.1x tokens/s for tool calls on the tiny model). Unit-tested on the tiny model; not yet run on the real one. `--no-grammar` turns it off. |
| Agent launchers (`zn claude`, `codex`, `pi`) | Start the agent against the local server. `zn codex` sets ZInC up as a Responses provider and turns off MCP servers, apps, memories, plugins, browser/image tools and web search (first request 806 KB -> 38 KB); `zn claude` skips MCP servers (62 KB). **Codex 0.174 on the real model fixed a planted bug end to end**: read the file, edited it, ran a check and reported, four model turns in about 11 minutes, each follow-up turn resuming from the previous prompt's snapshot. Claude Code's requests parse and render; a full Claude Code session has not been run yet. |

## Branches

`main` has run its tests, except the `zn pull` rewrite, which was only compiled. The old `untested` branch is merged.

## Install

`install.sh` (Linux, and macOS on Apple Silicon) installs the release binary for the CPU (`zn-x86_64-linux-avx512`: x86_64-v4 plus AVX-512 VNNI and GFNI, which the expert kernels need, i.e. Zen 4+ or Ice Lake+; else `zn-x86_64-linux-v3`, AVX2, slower experts), checked against `SHA256SUMS`, or builds from source (`ZINC_FROM_SOURCE=1`, or when run in a checkout) with the Zig on `PATH` if it is 0.17.0 or newer, else 0.17.1 fetched into `~/.zinc/toolchain`. Then `zn doctor` checks the machine and `zn setup` gets to a working model in one go, resumably: `chattr +m` on a compressed btrfs, the checkpoint (`zn pull --run`, ~104 GiB), GPTQ bitplane experts from a built-in calibration text (~15 min), the MTP head, devices and context, and a 10-token smoke test. It first asks whether to set up in the terminal or the browser (the browser path is a TODO until the web wizard's hook lands; it continues in the terminal), and after a working model offers Claude Code on it (an install hint if `claude` is missing; then `zn claude`, checked with `zn claude -p "say hi"`). `zn setup --yes` asks nothing. Then `zn chat` or `zn serve`; `zn service install` runs `zn serve` as a systemd user service. Releases are built by `.github/workflows/release.yml` on `v*` tags for Linux (x86_64 and aarch64), macOS (Apple Silicon) and Windows (x86_64); after the upload it installs the published release with these installers on real Windows, macOS and Linux runners (reports only, nothing there can fail the release). That is runner coverage, not a fresh user machine with a GPU.

**Windows (x86_64) builds and installs; CUDA there is not validated yet.** CI cross-builds `zn.exe` on every push and a tag releases `zn-x86_64-windows-{avx512,v3}.exe`; `install.ps1` installs one (checksum verified, data in `%LOCALAPPDATA%\zinc`). Known limits: the `run_code` sandbox is off, there is no `zn service`, and `zn stop` ends the server without a graceful save. CUDA through `nvcuda.dll`, large pages and the console raw mode still need a real Windows box: [docs/34](34-windows.md).

The command is `zn` (it was `zinc`). For one release `install.sh` leaves a link `zinc -> zn` where an old `zinc` was installed, so scripts keep working; it removes an old `q4z` binary. ZInC uses an existing `~/.q4z` data directory when `~/.zinc` is absent.

## Quick start

```sh
just build && just serve      # then open http://127.0.0.1:8080
```

`just build` builds the chat UI first when bun is present and compiles it into `zn`; without them `zn` serves a small built-in page. `just serve` serves the checkpoint in `~/.zinc/models/raw` (`ZINC_MODEL`, `ZINC_PORT`; extra flags pass through). `just setup` checks the tools; `just` lists every task.

## Try it

```sh
zig build --release=fast
hf download OBLITERATUS/Qwen4-35B-A3B-OBLITERATED --local-dir model   # ~112 GB
./zig-out/bin/zn gen --model model --user "What is 17 * 3?"

./zig-out/bin/zn serve --model model          # http://127.0.0.1:8080
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is 17 * 3?"}],"max_tokens":64}'
```

Quantized experts (one-time conversion, then load the file each run):

```sh
./zig-out/bin/zn quant --model model --measure 10                       # compare formats on one layer
./zig-out/bin/zn calib --model model --text other.txt --out imatrix.cal  # not the KL text
mkdir -p ~/.zinc/models                    # with an existing ~/.q4z, use ~/.q4z here and below
./zig-out/bin/zn quant --bitplane --model model --out ~/.zinc/models/experts.q4x --imatrix imatrix.cal
./zig-out/bin/zn kld --model model --text some.txt --save ref.logits      # original weights, once
./zig-out/bin/zn kld --model model --experts ~/.zinc/models/experts.q4x --ref ref.logits
./zig-out/bin/zn serve --model model                                     # picks up experts.q4x
```

## Chat in the terminal

`zn chat` is an interactive chat. With a `zn serve` (or `zn service`) running it is a client of that server: each turn is one streamed `/v1/chat/completions` request with the whole conversation, so the server's slots, prefix cache and batching apply and no second copy of the model loads. Slash commands become request fields (`/temp`, `/top_k`, `/seed`, `/max`, `/think` as `reasoning_effort`, `/system`, `/image` as a base64 data URL); `/stats` reads the server's `/health`. The port is `ZINC_PORT`, else `"port"` in `~/.zinc/config.json`, else the service unit's `--port`, else 8080; the key is `ZINC_API_KEY`, else `~/.zinc/serve.env`, else `"api_key"` in the config. With no server, or with `--local` or an engine flag (`--model`, `--experts`, `--gpu`, `--threads`, `--ctx`, `--mtp`, `--spec`), it loads the model in-process on one engine session: each turn prefills only what is new (`just chat` runs it).

Plain `zn` lists the main commands and the web UI's URL. `zn status`: is the server up, its pid, uptime, model, port, last reply's tok/s, RAM and VRAM (nvidia-smi), conversations held (`/health` now carries `pid`, `uptime_s`, `last_tok_s`). `zn stop`: `systemctl --user stop zn` when the service is active, else SIGTERM to the `zn serve` on the port (or in `~/.zinc/serve.pid`, which serve writes; a stale file is removed) and a wait of up to 60 s. It signals only a process whose command line is `zn serve`.

```sh
./zig-out/bin/zn chat                          # interactive; /help lists the commands
./zig-out/bin/zn chat --prompt "What is 17 * 3?"
git diff | ./zig-out/bin/zn chat --prompt "Review this" --think low
```

Replies stream with light Markdown (headings, bold, inline code, fenced code blocks, lists) wrapped to the terminal; thinking collapses to one line (`/think show` shows it). A status line follows each reply: tokens, tok/s, prefill time, new and reused prompt tokens, context used. Keys: Alt+Enter or a trailing `\` for a new line (pasted text stays one message), Up/Down history (kept in `~/.zinc/chat_history`), Tab completes commands, Ctrl+C clears the line or stops a reply at the next token (the partial reply stays), Ctrl+D quits. Commands: `/clear`, `/system`, `/think on|off|low|high|xhigh|show|hide`, `/temp`, `/top_p`, `/top_k`, `/seed`, `/max`, `/image FILE`, `/save FILE` and `/load FILE` (an OpenAI chat request as JSON), `/stats`, `/retry`, `/undo`, `/model info`, `/exit`. With `--prompt` or piped stdin it prints one reply on stdout (status on stderr). Without a color terminal (`TERM=dumb`, `NO_COLOR`) it reads plain lines.

## Chat UI

`zn` carries a chat UI inside the binary (gzipped, about 2.8 MB) and serves it at `/`. It is our fork of llama.cpp's, in `ui/` (`ui/NOTICE` names the upstream commit, `ui/ZINC_CHANGES.md` lists our changes): a stats panel (CPU, RAM, GPU, tok/s, context, experts; `GET /zinc/stats`), model settings (instructions, context window sent as `max_context`, sampling) and a thinking-level picker. `just ui` (or `scripts/get-ui.sh build/ui`) builds it with bun (no Node needed); it rebuilds only when `ui/` changes. `zig build` embeds `build/ui` when it exists. `-Dui=auto` (default) embeds it if built, `-Dui=on` builds it first and fails without bun, `-Dui=off` leaves only the built-in page. `zn serve --ui DIR` serves another build from disk instead; a binary without the UI still serves `~/.zinc/ui` (`~/.q4z/ui` if that is the data directory) if present (`scripts/get-ui.sh` with no argument installs there).

The chat UI supports streaming, the thinking toggle, and measured token throughput. Image attachments require a loaded vision encoder. The chat-only build disables agent mode, tool execution, and MCP. ZInC does not provide audio or video input, model downloads or switching, stream replay, or live reasoning controls. Some llama.cpp sampling settings and assistant-message continuation are unavailable.

The llama.cpp chat UI is copyright © 2023–2026 The ggml authors and licensed under MIT (`ui/LICENSE`). Its license ships in the binary and is served at `/licenses/llama-ui.txt`. [Upstream source we forked](https://github.com/ggml-org/llama.cpp/tree/9b2d8001a3c9a1451e5de7cc480833801b8f4b82/ui/apps/chat)

## Tests

`just` lists the common tasks (`just ci` before a push; recipes marked "real model" map the 112 GB checkpoint). Tests come in tiers (docs/TESTING.md): `just test` is the unit tier (no GPU, no spawned servers; ~40 s of tests after a ~3 min build), `just test-gpu`, `just test-e2e` (forked `zn serve`, `zn eval --local`, sandboxes) and `just test-all` (every test). After a run a report lists every skip with its reason and the slowest tests. `just ci` runs `test-all` with `ZINC_REQUIRE_GPU=1` where there is a GPU (a GPU skip fails), the GPU tier again on the sm_61 PTX, and the aarch64 macOS/Linux cross builds; GitHub Actions runs the CPU tests, formatting and the cross builds.

```sh
zig build test --release=fast         # the unit tier; test-gpu, test-e2e, test-all
python3 tools/golden/make_golden.py   # regenerate the reference fixture (needs numpy)
```

## Measuring performance

`just perf` (`zn bench model`) runs a fixed suite on the real model, 3 times each: decode tok/s after a short prompt and after an 8,192-token one, prefill tok/s at 8K, speculative rounds with `--mtp FILE` or `--spec N`, and KL against `~/.zinc/ref.logits` when it exists (`just kld-ref`). It records the commit, build, CPU, GPU, free RAM and VRAM, the placement plan, where the experts live, major page faults, swap traffic, load average, the governor and the biggest other processes. Each run appends one JSON line to `~/.zinc/perf/history.jsonl`.

A run is marked INVALID, and `zn` exits 2, when the experts stayed file-mapped (it stops before measuring in that case unless you pass `--force`), when the 1-minute load average is above `--max-load` (default: 3/4 of the CPU threads), or when the measured window had more than `--max-majflt` major page faults (1000) or `--max-swap` swapped pages (256). These defaults are first guesses, not calibrated.

`just perf-compare` adds `--compare`. It compares against the last valid record with the same machine and config and flags a regression when a median drops by more than the noise. The noise is the larger of 3%, either run's spread, and the spread of the last 5 records. For KL, a rise above 0.02 counts as a regression. A regression exits with 3. `just perf-dry` runs the whole harness on the tiny model and writes to `~/.zinc/perf/dry.jsonl`.

`zn eval` (`just eval`) measures task quality through a running `zn serve`'s OpenAI API, so templates, grammar and tool parsing are in the path (`--local DIR` starts its own server). Categories: coding (55 HumanEval + 13 original Python tasks, hidden tests run in bubblewrap with no network), tool calls (22 scenarios with stubbed tools: choice, arguments, final answer), long-context recall (generated haystacks at 8K/32K, 128K with `--long`; codes with decoys and two-hop facts, a haystack's questions in one request) and math (100 GSM8K + 16 harder, thinking on, exact answers). Decoding is greedy. `--quick` runs a subset (~5-10 min). Each run appends one JSON line to `~/.zinc/evals/history.jsonl` with per-category scores, 95% intervals and the failed item ids; every reply goes to `~/.zinc/evals/trace/`. `--compare` pairs the items with the last valid run of the same key (machine, model, config, data, scorer version) and flags a regression when a category, or all pooled, lost significantly more items than it gained (one-sided exact sign test at p < 0.05: 5 lost and none gained is the smallest flagged loss; exit 3). Datasets, licences and generators: `evals/`.

## Docs & License

Design notes are in [`docs/`](./): mostly the plan, each opening with a dated status of what is built. [`docs/22`](22-roadmap-status.md) tracks the audit backlog.

Dual-licensed under either of [MIT](../LICENSE-MIT) or [Apache-2.0](../LICENSE-APACHE), at your option. Contributions are accepted under the same terms and need a DCO sign-off (`git commit -s`), see [DCO.md](../DCO.md). The vendored PNG/JPEG decoder, Wuffs (`src/third_party/wuffs-v0.4.c`), is Apache-2.0 OR MIT. The model weights zinc runs are Qwen's, under their own license (Apache-2.0).
