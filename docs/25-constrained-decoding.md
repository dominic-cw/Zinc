# 25. Constrained decoding

Status 2026-12-07: built and unit-tested on the tiny model (`src/tok/grammar*.zig`, `src/engine/constrained.zig`). Not yet run on the real model.

## Request parameters

| API | Parameter | Effect |
|---|---|---|
| OpenAI chat | `response_format: {type: json_object}` | the answer is one JSON object |
| OpenAI chat | `response_format: {type: json_schema, json_schema: {schema}}` | the answer matches the schema |
| Responses | `text: {format: {type: json_schema, schema}}` (or `json_object`) | same |
| Anthropic | `output_format: {type: json_schema, schema}` | same |
| all | `tools` with `tool_choice` auto (default), only with `zn serve --tool-grammar` | prose stays free; once the model writes `<tool_call>` the name must be a declared tool, keys that tool's parameters, required ones present, values of their declared type |
| all | `tool_choice: required` (Anthropic `{type: any}`) | the answer is one or more tool calls |
| all | `tool_choice: {type: function, function: {name}}` (Responses `{type: function, name}`, Anthropic `{type: tool, name}`) | calls to that tool only |
| all | `tool_choice: none` | no constraint |

Thinking (`<think>` ... `</think>`) is never constrained; the grammar starts after it. Its phase switches and the call tags it requires are the control tokens, never the same characters as ordinary tokens (the stream decoder reads calls the same way), so where only a tag can come its control token is forced. With both `tools` (auto) and a JSON format the answer is either that JSON or tool calls. An unknown tool name or unsupported format is a 400. `zn serve --no-grammar` turns all of it off. Tool calls under `tool_choice` auto are not constrained by default: on 2026-12-09 the auto grammar steered Claude Code and pi into the wrong tool and filled every optional argument (0 of 3 real tasks passed with it, 3 of 3 without); `--tool-grammar` turns it back on until that is fixed.

## Schemas

Supported: `type` (and type lists), `properties` with `required`, `items`, `minItems`/`maxItems`, `minLength`/`maxLength`, `enum`, `const`, `anyOf`/`oneOf` (the first alternative taking the next byte), `$ref` into `$defs`/`definitions` (recursion works). Ignored: `pattern`, `format`, numeric bounds, `additionalProperties` (unknown keys are refused when `properties` is given). An object without `properties` takes any keys.

The output is canonical: keys in declared order (optional ones may be skipped), `", "` and `": "` separators as Python's `json.dumps` (what the model saw in tool schemas), no other whitespace except up to 4 spaces or newlines before the value. Numbers have at most 16 integer and 16 fraction digits. Tool values follow `tool_call.zig`: a string (or untyped) parameter is raw text up to `\n</parameter>`, a string enum one of its values written bare, other types JSON.

## How

- `grammar.zig`: a pushdown automaton over bytes; one `step` per byte, frames for values, objects, arrays, strings (UTF-8 checked), numbers, literal sets (keys, enums, tags) and the tool-call format.
- `grammar_vocab.zig`: every token's decoded bytes in a trie (sorted ids, DFS node arrays). A mask walks the trie with the automaton, dropping a subtree at its first rejected byte. Each node records whether all tokens below it are plain JSON-string (or raw tool) text; inside a string such a subtree is taken whole. Real vocabulary: 248,046 tokens, 591,573 nodes, built in 0.15 s at `serve` start (about 18 MB by its array sizes); masks take 0.003-0.010 ms for keys, numbers and punctuation and 0.20-0.30 ms inside strings, where nearly every token is allowed; near a `maxLength` bound fewer subtrees are taken whole (0.4 ms with 20 characters left, 1.2 ms with 2) (`zig build bench-grammar`).
- `grammar_constraint.zig`: one request's phases (thinking, free prose, grammar, done). When the grammar allows a single next byte string (keys, `": "`, closing tags), it is tokenized with the BPE and queued as forced tokens; the mask then allows only the next one.
- `engine/constrained.zig`: without a drafter, forced tokens are not sampled and go into the model with the token before them in one batch (a verify round on the GPU trunk, prefill on the host). Runs are cut to the device round's size (`Verify.maxTokens`). With a drafter (MTP), forced tokens replace its drafts (up to 8 a round, beyond `--spec`), and every verified row is masked. `ZINC_NO_FORCED_BATCH=1` feeds forced tokens one decode step each (A/B).

## Measured

`zig build bench-grammar -- [tokenizer.json]`:

- One typical `read_file` call on the real vocabulary: 34 of 57 tokens forced.
- The tiny model writing tool calls (greedy, 20 x 200 tokens, 69% forced with the fixture tokenizer): 3,800-4,300 tokens/s one decode step a token, 7,600-8,700 batched (2.0-2.1x). The same tokens either way (the tests check this, also for MTP rounds).
