# Zinc (Zig INference Core)

[![CI](https://github.com/bybrooklyn/Zinc/actions/workflows/ci.yml/badge.svg)](https://github.com/bybrooklyn/Zinc/actions/workflows/ci.yml)
[![License: MIT or Apache-2.0](https://img.shields.io/badge/license-MIT%20%7C%20Apache--2.0-blue)](LICENSE-APACHE)
[![Zig](https://img.shields.io/badge/Zig-F7A41D?logo=zig&logoColor=white)](https://ziglang.org)
[![CUDA](https://img.shields.io/badge/CUDA-76B900?logo=nvidia&logoColor=white)](docs/)
[![Contributions welcome, DCO](https://img.shields.io/badge/contributions-welcome%2C%20DCO-brightgreen)](CONTRIBUTING.md)
[![AI contributions welcome](https://img.shields.io/badge/AI%20contributions-welcome-brightgreen)](CONTRIBUTING.md)

Qwen4-35B-A3B, a 35-billion-parameter model, running on a gaming PC with an 8 GB graphics card. One binary, `zn`, written in Zig, C and CUDA.

## This should not work

The model download is about 104 GB. The graphics card holds 8 GB. The machine Zinc is built on has 30 GB of RAM, a Ryzen 9700X and an RTX 3070 Ti from 2021, with a desktop and a browser open the whole time.

It runs at 80+ tokens a second (on an RTX 3070 Ti 8 GB + Ryzen 9700X, short context).

Only about 3B of the 35B parameters work on any one token. The model has 256 experts per layer and each token asks a few of them, so Zinc keeps what every token needs on the GPU and runs the experts on the CPU with AVX-512. That is about 13 GB of experts, squeezed to roughly 3.5 bits a weight. Another table of about 22 GB never leaves the SSD. Every token reads 16 small rows of it from disk while the rest of the model works.

The context window is 1M tokens by default.

Zinc was started from an empty folder on 5 December 2026.

## Speed and quality

Today is measured on that machine, desktop running. Each target gets a measured number when its work lands.

| | today | target |
|---|---|---|
| Decode | 80+ tok/s | 100-140 tok/s |
| Decode, code, with MTP | 80+ tok/s | 160-220 tok/s |
| Prefill, 8K tokens | ~2,600 tok/s | 5,000-8,000 tok/s |
| First token, short prompt | 0.2 s | 0.1 s |
| Expert quality, KL vs BF16 | 0.0675 | 0.040 |
| 16 GB RAM PC | runs, `--lite` | faster |

<details>
<summary>How, and this hardware's limits</summary>

A token is the GPU reading the trunk, the CPU reading 8 experts a layer from RAM, and the handoffs between them. Every part has someone working on it, and the gains multiply.

- **Decode** (limit ~200 tok/s). A 4-bit trunk halves the GPU's read and frees VRAM. The freed VRAM holds more experts (replays of real routing hit 69% with a 3.1 GB cache), so most expert reads move from RAM to the GPU. Tighter experts and one GPU graph a token do the rest. The limit is reading even a 4-bit trunk once a token.
- **MTP.** Drafts get 3.3-3.5 tokens accepted a round on code and math, 1.8 on prose, and one trunk read checks all of them. The draft head costs 9.8 ms and has to get under 1 ms.
- **Prefill** (limit ~15,000 tok/s). Chunks of up to 16K tokens, attention on the GPU, int8 tensor cores. The new kernels already do 1,900-3,100 tok/s in synthetic tests with small chunks. The limit is the tensor cores. Prefill is also the wait for the first token: a 32K prompt at 2,600 tok/s is about 12 s, and the target is 4-7 s.
- **Quality.** GPTQ with rotation at ~3.5 bits a weight; a calibration corpus balanced across prose, code and math is next. Details and history: [docs/22](docs/22-roadmap-status.md).
- **`--lite`** keeps the busiest experts in 8 GB of RAM and reads the rest from the SSD.

</details>

## Install

**Linux (x86_64 or ARM64) and macOS (Apple Silicon):**

```sh
curl -fsSL https://raw.githubusercontent.com/bybrooklyn/Zinc/main/install.sh | bash
```

**Windows (x86_64), in PowerShell:**

```powershell
irm https://raw.githubusercontent.com/bybrooklyn/Zinc/main/install.ps1 | iex
```

On Windows **CUDA is not validated yet** — the Windows build is new; expect to
report GPU issues rather than a confirmed-working setup.

**From source** (any supported platform; Intel Macs build from source — there is
no Intel macOS binary):

```sh
git clone https://github.com/bybrooklyn/Zinc.git && cd Zinc
zig build --release=fast        # embeds the chat UI when bun is present
```

The installer puts `zn` in `~/.local/bin` (Linux/macOS; override with
`ZINC_BIN_DIR`) or `%LOCALAPPDATA%\zinc\bin` on Windows, checks its SHA-256
against the release's `SHA256SUMS`, backs up any previous `zn` to `zn.bak`, and
is safe to re-run. No admin/root rights are needed. It then runs `zn doctor`
and `zn setup`. Set `ZINC_SKIP_SETUP=1` to install only the binary
(`zn doctor` still runs).

What gets downloaded, and where:

- the `zn` binary itself, ~90 MB, from the GitHub release (or built locally
  from source; a release download falls back to a source build when no binary
  fits this machine);
- on the first `zn setup`: the signed model package via `zn pull`, ~29–39 GB
  (variant depends on your RAM/disk; `zn pull --help`), into `~/.zinc/models`
  (`%LOCALAPPDATA%\zinc\models` on Windows) — or, on the raw-checkpoint path,
  the ~104 GiB checkpoint plus the locally built experts file.

## Run it

That installs `zn`, checks your machine (`zn doctor`) and runs `zn setup` (see
above for what it downloads). Then:

```sh
zn serve      # chat UI + OpenAI/Anthropic APIs at http://127.0.0.1:8080
zn chat       # chat in the terminal (uses the running server)
zn status     # or zn stop
```

`zn` alone lists the main commands. From a checkout: `just build && just serve`. `just` lists every task.

**Needs:** Linux or Windows (see the Windows CUDA note above) with an x86-64 CPU with AVX2
(AVX-512 with VNNI/GFNI, Zen 4+ / Ice Lake+, runs the experts faster), an NVIDIA GPU (compute
6.1+, GTX 10-series or newer, 8 GB+), ~30 GB RAM and ~150 GB disk. No root needed: `zn doctor`
says how the experts are kept in RAM on your machine and lists the optional root-only changes.

**macOS (Apple Silicon) is a preview:** the experts run on the CPU (NEON/i8mm kernels), the Metal
GPU backend is experimental and off by default (`zn metal-check` tests it), and a 16 GB Mac needs
a smaller experts file built on a Linux box ([docs/32](docs/32-apple-silicon.md)).

## What it does

- **Chat UI** (a fork of llama.cpp's, compiled into the binary) and **APIs**: OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, `/v1/responses`. Works with Claude Code, Codex and pi (`zn claude`, `zn codex`, `zn pi`).
- **Images** (PNG/JPEG), **tool calls** (web search, page reading, files, a sandbox), **JSON / schema-constrained output**, thinking levels.
- **Long context**: 1M tokens, a cap and not a reservation. The KV cache is paged and grows as it is used. Several conversations at once, each with its own prompt cache.
- **Quantizer** built in: GPTQ + Hadamard rotation, per-layer mixed precision (`zn quant`, `zn alloc`), quality checks (`zn kld`, `zn gate`).
- **Speculative decoding** with the MTP head (`--mtp`), and `zn mtp-tune` to adapt the head to your model.

## Telemetry

Off by default, and only ever on if you say so (`zn setup` asks once at a terminal, default No; `--yes` and a
setup with no terminal never turn it on).
Turn it on with `zn telemetry on`, off again with `zn telemetry off` (or `ZINC_TELEMETRY=0`, which always wins).
A report holds only: zn version/commit, OS/arch, CPU model, GPU name + driver, total RAM, the command name
(not its arguments; "other" for anything that is not a zn command), the error name and stack trace, the time,
a random install id (made on this machine, from nothing about it, so reports from one install group together),
and the last 200 lines of zn's own log output — scrubbed
(home, user and host names, e-mails, IP addresses, token-looking strings and absolute paths outside zn's data
folder). Never prompts, model output, file contents, tool arguments/results, environment, conversations or
hostnames. Reports are written to `~/.zinc/telemetry/outbox/` on a crash or fatal error and sent from there
on the next start (max 5 per start, 64 KB each, deleted after a 2xx; kept at most 20 and 7 days).
See exactly what would be sent: `zn telemetry preview`. See the state: `zn telemetry status`.

## Support Zinc

Zinc is made by two people on their own gaming PCs. Sponsoring pays for test hardware (an AMD card, a 16 GB Mac, a 50-series card to compare against), power, and GPU time for the tests: [sponsor on GitHub](https://github.com/sponsors/bybrooklyn).

## Benchmarks

- `zn bench model` (`just perf`) measures speed and quality on your machine (history, KL, load/RAM/VRAM validity) — for bisecting changes, not for posting numbers.
- To share numbers other people can compare, run:

```sh
zn bench --share
```

It runs a short, fixed, deterministic suite on the installed model (built-in frozen prompts, greedy decoding, temperature 0, no thinking): prefill at 512 and 4,096 tokens, 256-token single-stream decode with `--spec 0` and with the default speculation, and first-token latency — median of 3 runs each — and prints ONE Markdown table (GPU/VRAM/driver, CPU/cores/ISA level, RAM, OS, zn version, model and expert format, expert-cache placement) to stdout; progress goes to stderr. It finishes in a few minutes on an 8 GB card (`--ram`/`--lite` and the usual `--model`/`--gpu`/`--threads` flags are accepted). Paste the table into an issue or PR.

## More

- [docs/27](docs/27-status.md): status of every part, commands and flags.
- [docs/](docs/): design notes.

Dual-licensed [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE). Contributions are welcome, AI-assisted ones too, under the DCO: see [CONTRIBUTING.md](CONTRIBUTING.md). Bundled: Wuffs (Apache-2.0 OR MIT), the llama.cpp chat UI (MIT). The model weights are Qwen's (Apache-2.0).
