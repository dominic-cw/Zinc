# Evals: public benchmarks and KL at scale (2026-12-07)

Two measurements. Task accuracy on fixed subsets of public benchmarks (`zn eval --suite`),
and KL against the original weights over ~64,000 held-out tokens in five domains
(`zn kld --save-topk` / `--ref-topk`). Both work as gates against a saved baseline. The
older checks are still there: `zn eval --quick` (coding, tools, recall, math on our own
items) and `zn gate` (docs/04). None of the figures below come from the real model yet.

## Data

`evals/manifest.json` names every dataset: URL, pinned commit or release, licence, size,
sha256. It also lists the item ids each suite uses. The data itself is not checked in:
some licences are unclear. `zn eval fetch` (`just eval-fetch`) downloads 198 MB into
`~/.zinc/evals/data` with curl and checks every sha256; a file whose hash differs is not
kept. It then splits LiveCodeBench into one file a problem and writes the KL texts
(`~/.zinc/evals/kl/DOMAIN.txt`, 150-200 KB each). In all, 318 MB on disk.

Items were picked by `evals/gen/select.py`: the ids sorted, then shuffled with
`random.Random("20261207/SUITE")`, then cut to the suite's count. A quick run takes a
prefix of that order, so it is a random subset of the full run too.

| suite | source (pinned) | items | quick | scored |
|---|---|---|---|---|
| gsm8k | openai/grade-school-math@3101c7d, test | 200 of 1,319 | 30 | the final number, exactly (`math.zig`) |
| humanevalplus | EvalPlus HumanEvalPlus v0.1.10 | all 164 | 20 | base + plus inputs vs the canonical solution's outputs, in the sandbox |
| livecodebench | code_generation_lite@0fe84c3, test6 (release_v6, 2025-01..04) | all 175: 112 AtCoder stdin, 63 LeetCode call-based | 10 | public + private tests in the sandbox |
| bfcl_simple | gorilla@6ea5797, BFCL v4 simple_python | 200 of 400 | 10 | AST match of the tool call |
| bfcl_multiple | same, multiple | all 200 | 10 | AST match |
| bfcl_parallel | same, parallel | all 200 | 10 | AST match, calls in any order |
| ruler_4k .. ruler_64k | generated from the manifest seed | 30 / 15 / 10 / 6 a task at 4K / 16K / 32K / 64K | 2 a task at 4K and 16K | every expected string in the reply |

What each one measures, and how it is scored:

- **GSM8K**: grade-school arithmetic word problems. Thinking is off in quick runs (1,024
  tokens) and on in full runs (4,096). Scored on the last `Answer:`, `\boxed{}` or
  `####` number, compared as a number.
- **HumanEval+**: Python function completion, with EvalPlus's extra inputs. The reply's
  code runs on every base and plus input. Expected outputs come from running the
  canonical solution in the same sandbox. EvalPlus's rules apply: each input gets
  max(4 s, 4x the canonical's time); floats must agree within atol (1e-6 when atol is 0)
  and rtol 1e-7; `find_zero` is checked as |poly(x)| <= atol. EvalPlus's own canonical
  `find_zero` fails its atol on one plus input (HumanEval/32, |poly| 2.3e-3), so that
  task can only be passed by a more accurate root.
- **LiveCodeBench**: contest problems newer than most training data. The prompt is
  LiveCodeBench's own wording. The rules are LiveCodeBench's (`testing_util.py`): its
  import prelude, 6 s a test, stdin output compared line by line after stripping (then
  as Decimals), call-based problems compared with `==` (tuples taken as lists). The
  first failing test ends the problem. The private tests are base64, then zlib, then a
  pickle of one JSON string. A Zig reader takes the string out and refuses any other
  pickle opcode; the bytes never reach a real unpickler. test6 is the newest release at
  the pinned commit, and has 175 problems, fewer than the ~200 aimed for.
- **BFCL**: function calling through the server's OpenAI tools API, with no thinking. The
  functions are sent as tools: `.` in a name becomes `_`, and BFCL's `dict`, `float`,
  `tuple` and `any` become JSON Schema types. The calls that come back are matched by a
  port of `ast_checker.py` at the pinned commit: required parameters present, no unknown
  ones, values among the possible answers (`""` means it may be left out), strings
  compared lowercased without ` ,./-_*^`, an int accepted for a float parameter. Nested
  types are strict: `[1, 3]` is not a list of floats, exactly as in BFCL. Parallel
  calls match in any order; multiple means one call to the right function.
- **RULER**: long-context retrieval, generated from RULER's recipes with the seed:
  `niah_single` (niah_single_1: a 7-digit number for a word key, in the repeated
  "The grass is green..." noise), `niah_multikey` (niah_multikey_3: a uuid for a uuid
  key, in a haystack made only of such lines), and `vt` (one chain of five variables,
  four hops, in the noise). The context is sized with the server's tokenizer. Scoring is
  binary: all the expected strings must appear, so Wilson intervals apply (RULER's own
  `string_match_all` gives partial credit). A length over the server's n_ctx is
  skipped, and the run is then invalid, not passed. Full runs need `zn serve --ctx 65536`
  or more; quick runs need 16384.

The sandbox is the one `run_code` uses (`src/tools/sandbox.zig`): bwrap with no network,
read-only `/usr`, seccomp, 2 GB address space per process, and a 3 GB systemd scope when
there is a user manager. HumanEval+ gets 120 s of CPU and 180 s of wall clock a task.
LiveCodeBench gets 60 s plus 7 s a test (6 s a test, as upstream, plus start-up), at most
20 min a problem. The test data goes into a
fresh workspace under `~/.zinc/evals/work`, on disk, because LiveCodeBench tests reach
32 MB. The workspace is removed afterwards.

`zn eval check` (`just eval-check`, no model) runs the reference answers through the
scorers. Every HumanEval+ canonical solution passes in the sandbox (HumanEval/32 as
above). Every BFCL ground truth matches the matcher. The 7,000 LiveCodeBench tests
decode. The GSM8K answers parse, and the RULER samples hold their answers.

## Running

The model is served as usual (`zn serve`, or `--local MODEL_DIR` to start one for the run):

```
just eval-fetch                        # once: datasets + KL texts
just eval-quick                        # ~20 min: compares with ~/.zinc/evals/baseline-quick.json if present
just eval-quick --save-baseline ~/.zinc/evals/baseline-quick.json   # make the baseline
just eval-full                         # overnight; baseline-full.json likewise
zn eval --suite quick --only gsm8k,bfcl --port 8080
zn eval --suite dry --local DIR        # the tiny model: 2 items a suite, short replies
```

Quick, as an estimate at ~50 tok/s decode and ~250 tok/s prefill: ~30K generated tokens,
plus ~120K prompt tokens for RULER at 4K and 16K. Full: about 7 h, of which RULER is
about 3.5 h of prefill (3.2M tokens). `--ruler 4096,16384` cuts RULER down. `--think` and
`--no-think` set thinking for GSM8K; the rest runs without it, except BFCL under
`--think-tools`: thinking on with no budget (so the server's own cap applies) and 16K tokens a
reply. It is how the API turn's thinking time cap (docs/29, off by default until this decides)
is A/B'd: the same command twice, once with no cap (`ZINC_THINK_SECONDS` unset or `0`) in the
server's environment and `--save-baseline`, once with it on and `--baseline` on that file. The
cap is seconds x the last decode rate, so on a fast box 90 s is ~3K tokens at 35 tok/s and
rarely binds: to measure the slow box's ~900 tokens, give the second run `ZINC_THINK_SECONDS` =
900 / `last_tok_s` (`/health`); `90` is the setting the default would get.
Quick is 30 BFCL items (about +-15 points); full is 600. Both arms think, so neither compares
with a no-thinking BFCL baseline.

## Reading results

Each suite prints passes / items, accuracy and its 95% Wilson interval. Then
truncations (replies cut at max_tokens, which count as failures), errors (items that
could not run: HTTP, sandbox; left out of n, and they make the run invalid) and time.
`overall` pools every item, so BFCL's 600 weigh most. The last line is the one-line
summary:

```
zn eval quick: gsm8k 80.0% [62.7,90.5] n30; humanevalplus ...; overall 71.2% [64.9,76.8] n160; valid
```

Files: `~/.zinc/evals/results/TIME-SUITE.json` (the record: commit, model, config,
manifest hash, per-suite counts and the failed ids), `trace/TIME-SUITE.jsonl` (every
reply, to check the scorers), and one line a run appended to `bench-history.jsonl`.

**The gate.** `--baseline FILE` compares the run with a saved results file. It must be
the same suite, the same manifest hash and scorer version, and the same config; a
mismatch is refused (exit 2). A suite, or overall, regresses when its accuracy falls
below the baseline's Wilson lower bound (exit 3). The paired sign test on items that
flipped (`record.compare`) is printed as well. At n = 200 an interval is about ±6
points, at n = 30 about ±15: the quick gate catches only large drops, which is its job.
Exit codes: 0 ok, 2 invalid, 3 regression, 4 no server or missing data.

## KL at scale

```
zn kld --model RAW --texts ~/.zinc/evals/kl --save-topk ~/data/zinc-scratch/kl-ref   # BF16, once
zn kld --model RAW --experts experts.q4x --ref-topk ~/data/zinc-scratch/kl-ref --json kl.json [--baseline kl-base.json]
```

Five domains of 12,800 tokens each, 64,000 positions in all:

- wiki: the WikiText-103 test set. WikiText-2-raw's test split is byte for byte the same,
  so its 4.7 MB zip is used instead of the parquet files.
- code: click 8.1.7 `core.py` and `types.py`, BSD-3. Not in the calibration text.
- chat: OASST1 English trees, the top-ranked reply at each turn, in ChatML.
- tools: Hermes function-calling single-turn conversations, in ChatML.
- math: GSM8K train questions with their worked answers. The test split is the GSM8K
  suite above.

Each domain is cut into 2,048-token windows, with a fresh state for each window
(`--window`, `--tokens`). The full reference costs 1 MB a token (248,320 logits): 64 GB
here. Instead, each position keeps the reference's top k logits and ids, its logsumexp
and the logit of the true next token: 8 + 8k bytes, 520 B at k = 64, 33 MB in all. Each
window is its own file (`DOMAIN-NNN.topk`, magic `Q4ZT`), written to `.new` and renamed
when done. A stopped dump resumes at the first missing window. Put it on disk
(`~/data/zinc-scratch`), not `/tmp`, which is RAM.

For a decision between two candidates, paired mode scores both on the same cached
rows (`--experts-a`/`--experts-b`, or one file under two `--env-a`/`--env-b` switches
such as `ZINC_KV`): per-domain and pooled mean KL for each, the per-row delta B−A
with a paired bootstrap 95% interval (fixed seed, 2,000 resamples; a window-block
interval rides along), and the top-1 delta, as a table and JSON (`zinc-paired-kl/1`).
`--rows N` caps the rows a domain (default 65,536, sized in docs/04 so a 0.005 KL
delta resolves; `0` = every cached row). The quick `--ref-topk` gate stays the CI
default; paired mode is for choosing. It refuses the GPU, whose expert state would
go stale when the candidates swap.

KL(P‖Q) is summed over the reference's top k, plus one tail term for the rest of the
mass: p_tail log(p_tail / q_tail). By the log-sum inequality this is a **lower bound**
on the full KL. With k = vocab it equals the full KL (a unit test checks both). The
report gives the mean reference mass inside the top k. Per domain and pooled, it reports
mean KL with a 95% interval, median and p99, top-1 agreement with an interval, and
perplexity (reference and this model, with an interval). The intervals come from the
spread of the window means, because positions inside a window are correlated; 6-7
windows a domain makes them rough. `--baseline` takes an earlier `--json`; a domain
regresses when its KL rises above the baseline's upper bound or its top-1 falls below
the lower bound (exit 3).

Time, from `zn compile`'s step estimates (not measured): the BF16 reference took ~4 min
for 512 tokens, so ~8 h for 64,000; the compare ~1.5 min for 512, so ~3 h. To check the
lower bound on the real model, take the existing 511-token docs/04 reference
(`just kld-ref`) and compare full against top-k on the same text:

```
mkdir -p T && cp docs/04-quality-pipeline.md T/doc.txt
zn kld --model RAW --texts T --save-topk R --tokens 512 --window 512
zn kld --model RAW --experts experts.q4x --ref-topk R      # vs: zn kld ... --ref ~/.zinc/ref.logits
```

docs/04 is in the calibration text's held-out list but shares no 13-gram with it, so
`--save-topk` accepts it.

## Held out from calibration

The GPTQ calibration text is `src/cli/calib.txt`, built from our docs and source
(`tools/calib/make.py`), plus `zn calib-gen` chat. The check is a word 13-gram
overlap (`src/eval/ngram.zig`, the GPT-3 decontamination test), and where it runs
depends on the text:

- Texts in the repo (docs/04, `tools/gate/*.txt`, `evals/**/*.jsonl`) are checked by a
  unit test against the embedded calibration text, so `zig build test` fails on an
  overlap. Known: `tools/gate/code.txt` shares 3 of its 1,050 13-grams, a `zn kld` print
  format it quotes that other source repeats. The test allows those 3.
- Downloaded texts can only be checked at run time. `zn eval fetch` reports the overlap
  of each KL text, and `zn kld --save-topk` refuses a text with any. At fetch time all
  five shared 0.
- The calibration side: `zn compile` refuses a calibration text that shares a 13-gram
  with `~/.zinc/evals/kl/*.txt`, and `zn calib-gen` skips seeds that quote them.

Eval texts must stay under `evals/` (or `tools/gate/`). `make.py` reads `docs/*.md` and
`src/**`, so anything checked in there ends up in the calibration text the next time it
is regenerated. It now holds out `src/eval/*.zig` (prompt templates, RULER's recipes)
and this doc. The current `calib.txt` predates both, and neither has been regenerated.
