# t-replay: replay benchmark from real agent sessions

Replays realistic agent request sequences (system prompt + tool schemas +
message prefix at each assistant turn) against `zn serve` over OpenAI
`/v1/chat/completions` with tools, and reports per case: finish reason,
tool calls parsed (known tool name? valid JSON object args?), TTFT (first
output token; server `ttft_ms` also recorded), prefill tok/s and decode tok/s (from the server's `timings`
when present, else usage over wall clock), per-case `prompt_n`/`cache_n`
(new vs reused prompt tokens, so a session pair's 2nd case shows only its
new tokens in `prompt_n`), and speculative
acceptance when the server reports draft/accept fields (else `null`).

## Corpus (never in this repo)

Cases are extracted from Ember/pi sessions by a redacting extractor kept
outside the repo (`/home/brook/data/zinc-traces/analysis/t-replay/`,
corpus under its `corpus/`). Every text value is replaced by same-length
neutral filler; only structure survives (roles, tool names, JSON keys,
sizes, token counts). Current corpus: 788 cases / 394 sessions.

Regenerate (counts only printed):

```
python3 -I /home/brook/data/zinc-traces/analysis/t-replay/extract.py
```

Case shape (JSONL, one per line):

```
{"id": "case_00000",
 "messages": [{"role": "system", "content": "..."},
              {"role": "user", "content": "..."},
              {"role": "assistant", "content": "", "tool_calls": [...]},
              {"role": "tool", "tool_call_id": "call_0", "content": "..."}],
 "tools": [{"type": "function", "function": {"name": "read",
              "description": "...", "parameters": {...}}}],
 "meta": {"expected_finish": "tool_calls", "expected_tools": ["read"],
          "prompt_chars": 12345, "orig_usage": {"input": 1, "output": 2}}}
```

## Run against a real `zn serve`

```
# 1. start the server (owner/main session; agents never run the real model)
zn serve --port 8080

# 2. pick a few cases for a smoke run, then the whole corpus
python3 -I tools/replay/replay.py --url http://127.0.0.1:8080 \
  --cases /home/brook/data/zinc-traces/analysis/t-replay/corpus/cases.jsonl \
  --limit 20 --out /tmp/replay-report.json

python3 -I tools/replay/replay.py --url http://127.0.0.1:8080 \
  --cases /home/brook/data/zinc-traces/analysis/t-replay/corpus/cases.jsonl \
  --out /tmp/replay-full.json
```

Notes: requests are streamed with `stream_options.include_usage`, so
`zn serve` also emits its `timings` chunk (prompt/predicted counts and
ms) — prefill/decode tok/s come from those, not wall clock. Add
`--max-tokens N` to cap generation per case (default 512). The report's
`aggregate` object summarizes finish reasons, tool_ok/bad counts, and
average TTFT / prefill / decode tok/s / spec acceptance.

## Tests (fake server responses, no model)

```
python3 -I tools/replay/test_replay.py
```

Covers streamed tool-call assembly by index, bad-name/bad-args flags,
SSE `[DONE]`/junk handling, and spec-rate extraction.
