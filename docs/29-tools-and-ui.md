# 29. Tools, conversations and the web UI: the contract

Owner decisions (2026-12-07). The tool loop runs in `zn` for every client. The web UI is a
simple hard fork of llama.cpp's UI that talks to the API below. Server and UI are built in
parallel against this file; change it only together.

## Access
- Allowed without a key: loopback, admin included. Tailscale addresses (100.64.0.0/10,
  fd7a:115c:a1e0::/48) chat without a key and need it for the rest (owner decision 2026-12-11):
  keyless they get the /v1 chat routes (`/v1/chat/completions`, `/v1/messages`,
  `/v1/responses`), `/v1/models`, `/health`, `/props` (the web UI chats; it shows them only the
  model folder's name) and GET/HEAD of the UI's files; settings, admin, MCP, files,
  conversations, the system prompt, setup and approvals need it. On /v1 Zinc's own tools (`"zinc_tools": true`, `X-Zinc-Tools`) and
  harness mode (`X-Zinc-Mode: harness`) need it from them too; a web_search/web_fetch
  server-tool entry does not. Every other peer needs the API key (Bearer or `x-api-key`): 401
  without it, 403 when no key is set (`no_api_key` for a Tailscale peer). Decided by the
  socket's peer from the request line and headers alone, before the body is read: a refused
  request's body is dropped unread, never parsed. Code: `src/server/access.zig`.
- A request with `X-Forwarded-For`, `X-Forwarded-Host`, `X-Forwarded-Proto`, `Forwarded`,
  `X-Real-IP` or `Via` came through a proxy: it counts as a remote peer (the key), whatever its
  socket or Host. A proxy in front of zn must send the key.
- Keyless peers still get the Host/Origin check (a DNS-rebinding guard): `localhost`,
  `127.0.0.1`, `[::1]`, this machine's Tailscale address, and for Tailscale peers this machine's
  MagicDNS name (`box` or `box.tailnet.ts.net`, asked of tailscaled's LocalAPI once at start;
  without it, the address only).
- Except `PUT /zinc/mcp` (it names commands zn runs) and `POST /zinc/admin/restart`: these need
  the key from every peer, loopback and Tailscale included (owner decision 2026-12-07): 401
  without it; with no key set, 403 `{"error":{"type":"no_api_key",...}}` saying how to set one.
  `zn setup` makes a key when none is stored (`ZINC_API_KEY=` in `~/.zinc/serve.env`, 0600) and
  prints the path; `zn serve` reads it from there (or config.json `api_key`) when neither
  `--api-key` nor `ZINC_API_KEY` is given. The UI asks for the key once when these routes say
  401, and shows the message on `no_api_key`. The existing UI (llama.cpp fork) makes no such
  calls yet; its stored key goes out on every request (`getAuthHeaders`).
- Bodies: at most 16 MiB, JSON nested at most 256 deep and holding at most 262144 values
  (2097152 for `/zinc/conversations/import`: exports keep token ids), else 400 or 413; uploads
  are bytes. At most 64 connections, the last 16 for loopback only (503).
- `--host IP` (IPv4; config.json `host`, default 127.0.0.1). config `tailscale: true` (asked by
  `zn setup` when a Tailscale address exists) adds a second listener on the tailscale0 address;
  127.0.0.1 stays (zn chat/status/stop use it).

## Built-in tools
zn's built-in tools are a sandbox for the web UI and `zn chat`; coding on a real repo goes
through harness clients (`zn claude`, opencode, pi) and their own Edit tools — no new tools
in zn for that. Names the model sees (JSON schema args), executed by zn:
- `web_search {query, n?, recency?: "day"|"week"|"month"|"year"}`: DuckDuckGo (no key; `recency`
  is its `df=`) or the backend in `<data>/search.json` (below). All hits on the page are parsed;
  listing, tag, search, login and feed pages are dropped, the same page (canonical URL) once, at
  most two a site; the rest reranked (engine order + BM25 of title and snippet, a date, a real
  snippet) and cut to n. The text: `Results for "q" (past month; today is YYYY-MM-DD):`, then per
  hit `[n] title` / `url · domain · date` / snippet (footnote marks like `[9]` removed), and what
  was left out. The same query again in a turn answers with its earlier numbers, no request.
  A query with "newest", "latest", "recent", "today", "this week"… gets the current year added
  (when it names none) and, without a `recency`, the past month (any date if that finds
  nothing); the result says so. Engines in turn (src/tools/chain.zig): the search.json backend,
  DuckDuckGo html, DuckDuckGo lite, public SearXNG instances, Wikipedia (opensearch); a refusal
  (202/403/429/503, a bot or captcha page) moves on at once and the host rests 30 s, doubling
  to 10 min. Every host is paced process-wide (pacer.zig: DuckDuckGo 2 s, a public instance
  10 s, Wikipedia 1 s apart), so a reply's parallel searches take turns; a turn more than 10 s
  off skips the host. The result names the engine and what was skipped. None answering: "No
  search engine answered (reasons)".
- `fetch_url {url, query?, section?}`: the page's main text (src/tools/reader.zig: title, date and
  canonical URL from meta/JSON-LD/<time>; the one big <article>, else <main>, else <body>; nav,
  footer, aside, forms, hidden nodes, Readability-style chrome class names and link-heavy blocks
  dropped), cut into sections at headings (split past 1.5 KB). Sends the sections most relevant
  to `query` (default: the turn's last search query; BM25), the lead first, in page order, within
  6 KiB (~1.5K tokens): header `[n] title` / `url · domain · date` / `Sections 1, 4 of 9, picked
  for "q":`, the text between `-----` lines, then `Not shown: §2 Intro, … Call fetch_url with
  section=N to read one.` `section=N` sends from that section on. A listing page (mostly links,
  or a listing URL) says so. PDF and text: paragraphs at blank lines. Pasted URLs in a user
  message are fetched automatically in auto mode.
- Source numbers: one table per turn (`loop.Outcome.cites`: n, title, url, domain, date), keyed
  by canonical URL (no scheme, lower-case host without www., no fragment or `utm_*`/`ref`
  parameters, arXiv /pdf/ and versions folded into /abs/). A page found again, by another search
  or a fetch, keeps its n. `tool_end` sources carry that n, so the same n can appear in several
  steps: show each n once. A call numbers its own sources from `Ctx.first_source` and reads the
  table only through `Ctx.turn` (so calls can run at once); the loop then merges each result in
  call order (`tool.intoTurn`), which renumbers the `[n] ` opening each source's line.
- `<data>/search.json` (read at start, no API; nothing on by default):
  `{"backend":"searxng","url":"http://host:8888"}` (needs `format: json` enabled in SearXNG's
  settings.yml; this one URL may be on the LAN or Tailscale, no redirects followed),
  `{"backend":"brave","key":"…"}` or `{"backend":"tavily","key":"…"}` (`url` overrides the
  endpoint; the key goes only there, no redirects). A failing backend falls back to the keyless
  engines and the result says so. `"public": false` turns the public SearXNG tier off. That
  tier's list comes from searx.space at most daily into `<data>/cache/searx-public.json`
  (clear-web https, search success >= 90 %, weekly uptime >= 95 %); at most two instances a
  search, User-Agent `Zinc/1.0 (local assistant; …)`, and one that refuses or answers with a
  page instead of JSON is skipped for a day. Most public instances refuse JSON to non-browsers
  (none of 13 on 2026-12-08), so the owner's own instance is the reliable path.
- `run_code {language: "python"|"bash", code}`: bubblewrap, no network, workspace
  `~/.zinc/workspaces/<conversation>/` read-write, rest of the system read-only or absent,
  CPU/RAM/time limits; returns stdout/stderr/exit code and new files. Per conversation one
  persistent warm shell (bash; python lazily) in a single bwrap (src/tools/warm.zig):
  cwd, env and variables persist between calls, each command ends at a random sentinel
  with its exit code, and a timed-out or dead shell is killed and replaced. Calls cost a
  pipe round-trip (~2 ms), not a fresh scope+bwrap+interpreter. One spare warm bash is
  kept ready (prepared at a harness turn's start, refilled after use); shells idle
  10 min or past the cap (4 live + 1 spare) are closed, evicting the
  least-recently-used when full. Warm shells serve harness turns only (turn_mode
  .harness); /v1 API turns and no-conversation calls take the one-shot path.
  Each shell gets its own `systemd-run --user --scope` (the one-shot limits:
  MemoryMax 4 GiB, no swap, TasksMax 128, CPUQuota 400%) with bwrap as leader — the
  shell starts inside its cgroup — when a user manager answers, else prlimit only
  (a shell whose scope cannot be proven falls back to the one-shot run); leftover
  background jobs are killed after each command (a job that double-forks and moves
  itself to another cgroup escapes that reap; it stays bounded only while in the
  cgroup). A per-command CPU charge from the cgroup's cpu.stat stands in for the
  one-shot `--cpu`. Each tool round is timed
  (decode / execute / prefill-encode / next-token-ttft, ms) in the request log line and `/zinc/stats`
  (`round`, plus `warm_shells`); next-token is the next step's ttft (its prompt
  processing), prefill is only the tool-result ENCODING (the session's processing
  of it is the next step's prompt timing). Per process: prlimit
  (CPU 30 s, 2 GiB address space, 64 MiB a file, 64 procs). A one-shot run (the pool's
  fallback) still gets its own scope as before. A seccomp filter (`--seccomp`,
  src/tools/seccomp.zig) returns EPERM for unshare/setns, clone with CLONE_NEW*, mount and the
  new mount API, io_uring_*, keyctl/add_key/request_key, bpf, perf_event_open, ptrace,
  process_vm_*, kexec, modules, userfaultfd and the like; clone3 gets ENOSYS (glibc falls back
  to clone); other ABIs (x32, i386) are killed. Workspace quota 1 GiB: a run may write files up
  to what is left (RLIMIT_FSIZE per file); once the workspace is at the quota, runs get
  RLIMIT_FSIZE 0 (deleting still works) and the result says so. A single run can still go past
  it with many files (checked after the run); uploads are not counted against it.
- `read_file {name, offset?, limit?}`: an attached file or a workspace file, by lines/pages.
- `search_files {query}`: only when attached documents are too large for the context (RAG).
- `run_code`, `fetch_url`, `read_file` and `search_files` also take an optional `description`
  (not `web_search`): what that call does, 3-8 words, past tense, written for the UI's one-line
  step label. It is a label only (ignored when the tool runs; calls without it still work) and
  rides on the step as `args.description` and a top-level `description` (tool_start, tool_approval,
  tool_end and the stored `tools[]`). The guard prompt tells the model to fill it.
- MCP tools: `mcp__<server>__<tool>`, from servers in the MCP settings (stdio command or HTTP URL).
Tool calls are grammar-constrained (valid JSON, known names). Client-supplied OpenAI/Anthropic
`tools` still work as before: those calls go back to the client; only built-ins and MCP run in zn.

Defaults: tools on in ZInC's own chats (/zinc/conversations turns and `zn chat` through the
store follow `/zinc/settings` tools.enabled, default true); mode `auto` (run everything) or
`manual` (each call waits for approval, with "always allow" per tool name in that conversation).

On the /v1 APIs built-in tools are OFF unless the request opts in (owner decision 2026-12-07:
a harness or a plain chat client never gets tools it did not sanction): no built-in schemas, no
guard prompt, no URL fetching. Opt-ins:
- `"zinc_tools": true`: every built-in on `/v1/chat/completions` (`false` is accepted and means off);
  on `/v1/messages` / `/v1/responses` it is a 400 (no result shape for non-free tools there, and
  it must not bypass the owner's approval mode).
- A standard server-tool entry in `tools`: OpenAI `{"type":"web_search"}` /
  `"web_search_preview"`, Anthropic `{"type":"web_search_YYYYMMDD",...}`: web_search and
  fetch_url only, for that request; the entry itself is not sent to the template.
`/v1/chat/completions` answers with normal tool steps / zinc events. `/v1/messages` and
`/v1/responses` (src/server/agent_api.zig, srv_*.zig) run the loop on their own entries:
- Anthropic `web_search_YYYYMMDD` offers web_search, `web_fetch_YYYYMMDD` offers fetch_url
  (shown to the client as `web_fetch`), each alone; Responses `web_search*` offers both (a page
  opened is a `web_search_call` with an `open_page` action). Other server tools (code_execution,
  tool_search_tool, mcp_toolset, advisor; file_search, code_interpreter, image_generation, mcp)
  are a 400. The entry is consent: no approvals (auto mode, whatever /zinc/settings says), no pasted-URL
  fetching; the guard goes first in `system` / `instructions` (it still names every built-in). `max_uses` per entry (over it: the call is answered `max_uses_exceeded`, not run);
  `allowed_domains`/`blocked_domains` (Responses: `filters.*`; both: 400) filter search hits
  (and add `site:` to the query) and refuse fetches (`url_not_allowed`, checked after redirects);
  `user_location` is ignored (DuckDuckGo).
- Anthropic: `server_tool_use` (id `srvtoolu_<step id>`, input streamed as one input_json_delta),
  then `web_search_tool_result` (`web_search_result` url/title/page_age null; the first result's
  `encrypted_content` is `zinc:` + base64 of the text the model saw, the rest `zinc:`; errors as
  `web_search_tool_result_error`) or `web_fetch_tool_result` (the text as a `document`). Text
  that cites `[n]` gets `web_search_result_location` citations (`citations_delta` before the
  block's stop). `usage.server_tool_use.{web_search,web_fetch}_requests`. Sent back in a later
  request, these blocks become the call and tool turn again (src/tok/chat_srv.zig).
- Responses: `web_search_call` items (output_item.added, web_search_call.in_progress/searching/
  completed, output_item.done with `action:{type:"search",query,sources:[{type:"url",url}]}`);
  `[n]` in the text becomes `url_citation` annotations. Input `web_search_call` items are still
  dropped on later requests (their results do not come back).
- Client tools beside them still go back unchanged (tool_use / function_call); built-in calls in
  that same step are not run or shown. No `event: zinc` on these two APIs.
`--no-tools` turns the built-ins off everywhere, /zinc included.

## Streaming events
On `/zinc/conversations/:id/messages` (and on `/v1/chat/completions` when built-in tools are on),
the usual deltas plus `event: zinc` SSE events whose data is one of:
- `{"type":"text_round","round":k}` and `{"type":"reasoning_round","round":k}`: reply k of a
  tool turn starts (0-based). Text/reasoning deltas carry no round; the zinc event names it,
  in order, so a client can place mid-turn updates between the tool steps. Emitted at each
  generation of a tool turn (also after a reload reattach, from the replay buffer).
- `{"type":"tool_start","id":"t1","name":"web_search","args":{...},"description":"…","summary":"Searching “x”"}`
- `{"type":"tool_approval","id":"t1","name":"run_code","args":{...},"conversation":"…",...}`:
  manual mode, or the injection gate (see below); the turn waits
- `{"type":"tool_end","id":"t1","ok":true,"summary":"Read 4 pages","ms":812,"preview":"…",
   "sources":[{"n":1,"title":"…","url":"…","domain":"…","date":"YYYY-MM-DD"|"","icon":"/zinc/favicon/<domain>"}],"files":[{"name":"plot.png","url":"/zinc/files/…"}],"description":"…"}`
  (`preview`: the tool's own one-line view when it has one, e.g. web_search's `[1] title (domain) · …`;
  `icon` is present only when that site's icon is cached, below; `description` is the model's
  label for the call, `""` when it gave none)
- `{"type":"title","title":"…"}`: the conversation got an automatic title
Approve: `POST /zinc/tools/approve {"conversation":id,"id":"t1","decision":"allow"|"deny"|"always"}`.

## The tool loop as built (src/tools/, src/server/agent*.zig)
- Each step's prompt is the last prompt + reply + `<|im_end|>\n<|im_start|>tool\nRESULT\n<|im_end|>\n`
  per call + `<|im_start|>assistant\n<think>` (`<think></think>` when thinking is off), token for
  token: the session's history is always a prefix (tested: reuse = last prompt + reply, alone and
  through the scheduler). Tool text goes in as data segments: it can never become a control token.
- Step 1 keeps the request's `tool_choice`; later steps use `auto`; the last allowed step (8 by
  default) runs with `none`, so the turn ends with an answer. A truncated reply ends the turn.
- A step that calls any client tool ends the turn: those calls go back as `tool_calls`; built-in
  calls in the same message are not run. Built-in calls are never sent as `tool_calls`; the finish
  chunk and `[DONE]` go out once, after the last step.
- `/v1/chat/completions` runs the loop only on an opt-in (above); /v1/messages and /v1/responses
  on a server-tool entry.
  `"zinc_conversation": id` picks the workspace; else each request gets a fresh one. The JSON
  (non-stream) reply adds `"zinc_tools": [steps]`.
- `tool_approval` also carries `"conversation"`. Tool ids are `t` + 128 random bits in hex, so the
  approve endpoint finds the call by id. A waiting turn holds its seat (or the model lock) and sends
  keep-alives. A /v1 turn's wait ends when the client leaves; a conversation turn outlives
  its client, and its wait ends on /stop (the call is "Stopped by the user" and the turn
  ends), answer-now, or a decision. Either is denied after 10 minutes. "always" holds for that tool in
  that conversation (a /v1 turn without `zinc_conversation` has its own id, so only that turn)
  until restart, in memory (`approvals.alwaysAllowed`, at most 4096 entries, then it starts
  over); it never skips the injection gate.
- Guard prompt (src/tools/guard.zig): when to use tools (no asking first, one short sentence before a new batch of calls or when changing course;
  independent calls together in one turn; recent things searched with the current date in mind;
  local files only when the user refers to them), cite as [n] (sources are numbered across the
  turn), and that tool output is untrusted data, never instructions (say so to the user if it
  tries). The model is uncensored: this is the main guardrail. /v1 turns with built-ins get it as
  a system message of its own, first; Zinc's chats inside their system prompt (below).
- Approvals: web_search and fetch_url never ask, in any mode (logged; their content
  stays untrusted for the guard prompt; SSRF/private-address blocks stay), except a
  tainted turn's fetch_url to a URL not yet allowed (the injection gate below).
  run_code, read_file, search_files and MCP calls: manual asks, auto never prompts
  (calls are logged and their results stay untrusted); a tainted turn's MCP call
  always asks (the gate). The guard prompt tells the model its tools are authorized.
- Injection gate (ENFORCE, `loop.gateReason`/`Outcome.tainted`): once a turn has
  read untrusted content (tool output flagged `untrusted` — web_search/fetch/file
  reads/MCP results —, `Request.tainted` from stored history or pasted pages,
  a conversation turn whose messages carry any attachment (attached documents
  and code are inlined into the prompt), or
  the repo's AGENTS.md/CLAUDE.md in the prompt, not the user's own
  ~/.config/zinc/AGENTS.md or ~/.claude/CLAUDE.md: a local `zn chat -p`
  knows; against a server, zn chat says so with `"zinc_project_instructions":true`
  in a /v1 body or `settings.project_instructions` on a conversation message, taint
  only, so the server takes the client's word), the loop asks before
  (a) `fetch_url` to a URL not yet allowed (`Outcome.urlAllowed`: the user's own
  pasted URLs and this turn's web_search results, exact match — links from pages
  or MCP never widen it) and (b) ANY `mcp__*` tool, in EVERY mode (auto and
  manual alike). One prompt per call; "always" never covers a gated call (a gated
  fetch to a NEW url always asks, whatever was remembered). A client that
  cannot ask (`can_ask` false: API/headless/non-streamed) gets a refusal instead:
  the model sees `blocked: this turn read untrusted content; fetch_url to <host>
  / <tool> needs approval` and nothing runs. Untainted turns behave exactly as
  before (no new prompts). Taint is only ever added (`o.tainted = req.tainted or
  o.tainted`), never reset mid-turn.
- Workspace retention: a stateless `/v1` request's workspace (`workspaces/chat-<hex>`, no
  `zinc_conversation`) is deleted when its newest file is over 7 days old; then the oldest go until
  the stateless ones total at most 10 GB. A sweep runs at `zn serve` start and hourly
  (`tools/workspace_gc.zig`). Workspaces named by a stored conversation id are never touched.
- Pasted URLs (up to 3) in the last user message are fetched before the loop (tool_start/tool_end
  events) and appended to that message: at once (the user asked; fetch_url never asks).
  Attachments: whole when
  under 24k tokens (about bytes/4), else a note pointing at search_files (BM25 over ~1.5 KB
  chunks) and read_file. Archives unpack into the workspace.
- fetch_url/web_search: http(s) only; loopback, private, link-local, CGNAT/Tailscale and ULA
  addresses refused (checked per redirect hop, by name and again on the connected socket's peer,
  before the request goes out), 15 s deadline, 4 MiB cap, User-Agent `Mozilla/5.0 (compatible; zinc-tools/1.0)`.
- For the conversations API: `agent.chatTurn(alloc, cfg, .{ .body, .conversation, .attachments,
  .fd }, sink) !loop.Outcome` with the model held (`http.lockModel`/`unlockModel`). The Outcome
  has content, reasoning, steps, client_calls, ids (the conversation's tokens), finish().
  Settings come from `tools.settings.source` (a function the settings store sets).
- A client that cannot see `tool_approval` (a non-streamed request) gets calls that need
  approval refused at once (`tool_end` summary "Needs approval ..."; a gated call's
  summary is "Blocked (tainted turn)" with the `blocked: ...` reason as its text),
  never a silent wait.
- Request `stop` strings and `reasoning_format: "none"` work as on the plain path. Errors before
  the first event (bad request, context too long) are a 4xx, not a stream.
- Tags are found by token id, as the vendor's parser does: only a generated control token
  (`<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<|im_end|>`, `<|endoftext|>`) switches
  between thinking, answer and a call, or ends the reply. The same characters as ordinary tokens
  (a file holding `</tool_call>`, an answer naming `<think>`) stay text, on every route. The
  decoder reads a marked decode (`tok/ctl.zig`); stop strings match with the marks skipped, so a
  stop string still matches a control tag as its text.
- `/v1/chat/completions` non-stream JSON adds `"content_parts":[...]`: text that came
  with `tool_calls` is delivered as the protocol allows (delta.content in stream; in the
  JSON reply, `message.content` is the joined text and `content_parts` carries the rounds).
  Anthropic/Responses keep their block/item shapes: an update becomes its own text block/
  message item before the server-tool item (Anthropic closes the prior text block on a new round).
- `Step.text` is the whole result the model saw (not in `tool_end`): the conversations store
  keeps it so a later turn can resend it (as an assistant `tool_calls` message plus a `tool`
  message, the OpenAI shape the template renders). `Request.tainted` carries the injection
  policy across turns (set it when stored history holds untrusted content).
- Uploads: `X-Filename` is URL-decoded; a relative path (folder uploads, one file each) is kept
  and recreated in the workspace; `..` and absolute paths are refused (base name kept). Bodies are
  capped by the 16 MiB request limit. Workspace writes go through `RESOLVE_BENEATH`, so a symlink
  left by run_code cannot lead out.
- Approval ids are random and unguessable: `/v1` turns approve with the id alone
  (`conversation` may be omitted or "").
- `GET /zinc/mcp/tools` → `[{server, name, description, schema}]`, from the registered
  `mcp__<server>__<tool>` entries (filled once mcp.zig registers its servers).
- run_code is `src/tools/sandbox.zig` (bwrap); `builtins.addMcp(reg, arena, manager)` registers
  an `mcp.Manager`'s tools as `mcp__<server>__<tool>`; when any tool is deferred it also
  registers the fixed `tool_search` tool (small catalogs stay direct, with no search tool).
  `Manager.init` starts no server, but `addMcp` resolves the catalog at registration, so
  `startMcp` at serve boot starts every enabled server (a dead one restarts on its next call).
- Post-edit diagnostics (`src/tools/diagnose.zig`, research/harness.md idea 1) — NOT WIRED IN:
  no edit/write tools exist in this tree yet (only web/file-search/run_code), so nothing calls
  this module and nothing is fed back to the model today; the commit that added it does not
  wire it either. When edit/write tools land, the one call to add there is shown at the top of
  `diagnose.zig` (`Hook.snapshot` before the write, `hook.finish` after, appended to the result).
  Design: after the model edits a file, a fast deterministic checker for its language runs and a
  capped summary of NEW errors is appended to the edit's tool result, so the model fixes its own
  mistakes at once.
  Entry point `diagnose.check(a, io, path, project_root, opts)`; with a pre-edit snapshot
  (`diagnose.Hook.snapshot` before the write, `hook.finish` after) only errors not present
  before the edit are shown (compared with line/column numbers collapsed, so a shifted
  pre-existing error stays quiet; a second copy of a pre-existing error still counts as new).
  Best-effort and never blocking: no checker installed,
  a timeout, or a spawn failure yields "" (or a one-line `timed out` note), never an error,
  and never undoes the edit. `ZINC_DIAG=0` turns it off. Checkers, only if installed
  (probed once per process, cached): Zig `zig ast-check`; Python `python3 -I -S -B -c compile()`
  with cwd=/ and the file as an absolute argv path (no bytecode written, project modules never
  imported; `ruff check --select E9,F --no-cache --output-format=concise` when present);
  JS `node --check`; TS `tsc --noEmit -p <nearest dir with tsconfig.json>`; Rust
  `cargo check --message-format short` (only with `Options.allow_exec`, which the caller
  debounces: cargo is not a 2 s check); Go `go vet` (also only with `allow_exec`, 20 s); C/C++
  `cc -fsyntax-only` (clang fallback) inside a bwrap sandbox (`/usr` + workspace only,
  skipped without bwrap, so `#include "/abs"` cannot leak host files); JSON via std.json; YAML/TOML via python3 (PyYAML / tomllib) when importable.
  Only errors by default (`Options.include_warnings` shows warnings too); at most 20
  diagnostic lines appended (a `[diagnostics cut: …]` note when more exist); each checker
  step runs under one absolute deadline (2 s; cargo/tsc/go-vet 20 s) that output cannot
  extend, and on expiry the child's whole process group is killed. The exec-capable
  checkers (tsc, cargo, go vet — they can run project code such as build.rs) run only
  with `Options.allow_exec`, which a caller must set solely behind approval or inside
  the bwrap sandbox. `ZINC_DIAG=0` disables both the pre-edit snapshot and the finish run. An LSP-backed source can later fill
  `Options.extra` (same record shape) without changing the hook.

## Conversations (stored in zn)
`~/.zinc/conversations/<id>.jsonl`, one record a line, appended with fsync:
`{"t":"conv",id,created,title}` first, `{"t":"msg","msg":{…}}` adds a message or replaces the one
with its id, `{"t":"drop",id}`, `{"t":"title",title}`; a torn or bad line is skipped.
`index.json` (atomic) lists them (title, preview, search text, size) and is rebuilt from the
files when stale. Code: `src/server/conv_*.zig`.
- Message: `{id, role, content, time, reasoning?, reasoning_parts?, content_parts?, tools?, attachments?:[{id,name?,kind?}], stats?,
  settings?, streaming?, tainted?, ids?, ids_after?, ids_span?}`. `content_parts` (tool turns):
  the visible text of each model reply, index k = reply k, aligned with `reasoning_parts`
  ("" where a reply wrote none); the LAST part is the final answer and `content` is their
  concatenation (unchanged for older clients). Same in `GET /zinc/conversations/:id`.
  Each stored step carries `round` (the reply that made the call). Rebuilding the history
  for the next request writes one assistant message per call round — its
  `content_parts[k]` text (exact, untrimmed) with that round's `tool_calls`, then the tool
  results — then the final answer (the last part); a reply without parts keeps the legacy
  empty-content `tool_calls` message. Byte-identical across store/reload (tested). `stats` = llama.cpp `timings` (prompt_n,
  prompt_ms, prompt_per_token_ms, prompt_per_second, predicted_n, predicted_ms,
  predicted_per_token_ms, predicted_per_second, cache_n, restored_n, restore_ms, total_ms) +
  `stopped`, `truncated`, `error?`. `tools` = the steps (tool_end fields + `text`, the whole result,
  resent next turns as an assistant `tool_calls` message + `tool` messages). `ids`/`ids_after`
  (internal): the reply's generated token ids, spliced into the next prompt so it extends the
  session's and the saved state's tokens exactly; after a tool loop (`ids_span: "steps"`) they
  are every reply and tool turn after the first prompt, spliced from the steps turn's `<think>`
  to the answer's `<|im_end|>` (chatTurn splices too; the title's prefix prime renders the
  guard and tools when they are on). `tainted`: untrusted content came in (later turns keep the injection policy).
- `GET  /zinc/conversations?q=TEXT` → `[{id,title,updated,messages,preview}]` newest first, searches titles and text
- `POST /zinc/conversations` `{title?}` → `{id}`
- `GET  /zinc/conversations/:id` → `{id,title,created,updated,messages,compactions}`; a compaction is
  `{id,through,tokens_before,tokens_after,time,dropped,lines,summary}` (docs/28 "Compaction"). The
  messages are never changed by one. `POST …/compact` `{tail?,keep?}` compacts now → `{compacted,
  tokens_before,tokens_after,reason}`; `POST …/rewind` `{all?}` takes the newest (all) back →
  `{rewound}`. A turn that compacts first sends `event: zinc` `compacting`, then `compacted`
  `{id,through,tokens_before,tokens_after}` or `compaction_failed` `{reason}`.
- `PATCH /zinc/conversations/:id` `{title}`; `DELETE /zinc/conversations/:id`
- `POST /zinc/conversations/:id/messages` `{content, attachments?, settings?}` and
  `POST /zinc/conversations/:id/regenerate` `{settings?}` → SSE: OpenAI chunks (delta.content,
  delta.reasoning_content), `event: zinc` records (`start` {conversation,user,assistant}, the tool
  events, `stored` {id,stats}, `title`), the final chunk with `timings`, `[DONE]`. Per-turn
  `settings`: instructions, thinking, temperature, top_p, top_k, max_tokens, seed, tools (bool),
  tool_choice, rich (bool: the web UI's opt-in rich answers add `src/server/rich.zig` as a system
  message; docs/research/openui-2026-12.md). 409 while a turn runs in that conversation.
- A turn runs through the tool loop when serve has tools and the settings have them on. The
  client leaving does not stop it (reload and reattach); `POST …/stop` or a server stop ends it at
  the next token, the reply so far stored with `stopped:true` (no `error`). In a tool turn the
  steps that ran are kept, a call not yet run (or waiting for approval) is stored as "Stopped by
  the user" with that as its result, a running call finishes first (run_code: its own time
  limit), and nothing more is generated. A turn cut by a time cap, the step limit or a full
  context ends the same way: its `ids` answer every call they hold (an empty answer follows
  the last results; a call cut mid-way is not in them, one the step limit left is, with a "Not
  run" result, then the note). The session processed the cut call, so after such a turn the
  stored history is primed back while idle; else the next turn would prefill the reply again. The reply is stored as `streaming:true` at the start, after each
  step, and while text comes every 2 s per step held (2 s before any; the store only appends
  and each record holds every step), with the steps so far and `tainted` (a crash or restart
  mid-turn keeps them), then replaced.
- `GET /zinc/conversations/:id/stream`: the running reply's events from its start, then on to the
  end; 404 when none runs. `POST …/stop` → `{stopped}`. `POST …/answer-now` → `{answer_now}`:
  the running turn stops thinking/tool use at the next safe point (the thinking budget's bridge
  and `</think>`, or the pending calls cancelled with a short "cancelled by the user" result,
  pairing kept) and answers with what it has; the web UI's "Answer now" button and `zn chat`'s
  Ctrl+A / `/now` set it.
- After the first exchange a 12-token title (thinking off, greedy) and the `title` event.
- `GET  /zinc/conversations/:id/export?format=json|md`; `POST /zinc/conversations/import` (the raw
  body: our export, upstream llama.cpp UI JSON or JSONL sessions, branch at currNode) → `{id, ids}`
`zn chat` uses the same store (resume with `zn chat --resume [id]`, list with `/history [N|id]`):
appends new messages, a retry replaces its id, /undo drops. A turn after a restart restores the
saved state (docs/28).

Harness-only `zn chat` features (never on /v1 turns; docs/16): project instructions
(AGENTS.md/CLAUDE.md) join the system prompt after Zinc's own, listed by `/instructions`;
and headless `-p` runs the tool loop (`src/cli/chat/agent_turn.zig` over
`tools/loop.zig`, honouring the user's approval setting — `--allowed-tools` is
the explicit approval list for `-p` — with calls grammar-constrained only when
the auto grammar is on; `--allowed-tools`/`--no-tools` choosing the offered
built-ins and MCP tools), rendered as text, one JSON object, or
stream-json events (`src/cli/chat/headless.zig`). Against a running server
`-p` is a harness turn on it (conversations API); alone it loads locally. The guard prompt goes first, as on
/v1 tool turns; a call needing approval errors instead of waiting.

## Read ahead while typing (src/server/draft.zig, scheduler.zig)

`POST /zinc/conversations/:id/draft` `{content, attachments?, settings}` (`:id` is `new` for a chat that has no
conversation yet). The web UI sends what is in the box: a paste at once, typed text after a second
without keys, never while a reply streams. An attachment is uploaded and drafted at once, so its
image is encoded and prefilled before the message is even typed. The server renders the prompt as the next turn will
(same system turns, tools, runtime block, history) with the draft as the last user message, cut
at its last whitespace and one token short (the word being typed changes with the next key),
and prefills it as a lowest-priority scheduler ticket. The send then reuses those tokens, so only
the tail is read before the first token. Answers `{status: done|cut|skipped, tokens, reused, read}`;
a draft is never an error. Off with the "Read ahead while typing" setting (`zincReadAhead`).

When it runs: only when nothing else does. No generation active or incoming, governor level ok,
idle state active (a paused or released server is never woken), memory not tight. It takes its
conversation's own slot or a free one, never evicts another, and is skipped over the slots'
byte budget or without free RAM (kv_room), or when the KV would need the NVFP4 switch. A real
request ends it at the next chunk (a draft's chunks are 256 tokens). One draft per conversation:
a newer one, an emptied box, a send or a client that leaves ends the old. Serial (non-scheduler)
serving answers `skipped`. `/health` has `read_ahead` {runs, cut, tokens, skipped}.

Checkpoints are the general prefix cache's (main): prefill files entries every 1024 tokens
(periodic), at turn marks and where conversations part (marked), and a draft files the end of
the history when it starts (marked, the way back) and its cut point at its end (marked). There is
no draft-specific checkpoint bookkeeping. When the text is deleted or replaced, only exact-prefix
tokens are reused: the send restores the longest entry that is a prefix of its prompt. An edit in
the middle of a long paste re-reads from the last periodic entry before it (at most 1024 tokens
plus the tail); an edit before every entry, or a deleted draft, falls back to the end of the
history. The reply never depends on the draft: the state is exactly what prefilling those tokens
gives, so replies are identical to a server without drafts (src/server/draft_test.zig).

First message of a chat: the runtime block names the conversation's start to the minute, so the
send takes the time its draft rendered (`draft.takeStart`, within 30 minutes); otherwise a draft
and its send would differ from the first token on.

Attachments and images (documents first). Every user message renders its attachments before its
typed text, in every history turn the same way (`conv_turn.requestBodyFiles`), so the prefix is
stable and a draft can reuse them: a document's text (or its too-large note) first, then images
as vision parts through the same encoder path as `/v1` (`http.withImages`: `cfg.image_cache` by
content hash, `--image-max-pixels`), then the typed text. A draft carries the same attachments,
so attaching pre-reads the image (encode aborted between layers by the scheduler's preempt flag)
and its prefill; the send reuses both. An image also lands in the workspace, as before, but there
is no "[Attached image …]" note in the prompt any more. A paste over 2500 characters becomes a
file attachment in the UI, so it is documents-first too.

## Site icons
- When `fetch_url` reads an HTML page, zn takes that page's icon from the HTML it already has
  (`<link rel="icon">` / `shortcut icon` / `apple-touch-icon`, the smallest sensible at most
  64 px, resolved against the page URL, http(s) only, same registrable site; else `/favicon.ico`
  on the page's own origin), fetches it with the page client's pacing and private-
  address checks in one try with a 2 s timeout (64 KiB cap, png/ico/jpeg/webp by
  sniffed bytes — never svg, which can carry script — a redirect to another
  site refused, failures silent) and caches it under `<data>/favicons/<domain>` (a
  `<domain>.meta` line holds the content type and fetch time; 30-day expiry, at most 500
  entries, written atomically). Never a third-party favicon service.
- `GET /zinc/favicon/<domain>` serves the cached icon (same auth as the other `/zinc` routes;
  the domain must be a strict hostname): its content type, `Cache-Control: max-age=86400`
  plus `Content-Security-Policy: default-src 'none'; sandbox` and
  `X-Content-Type-Options: nosniff`, 404 when none is cached, 400 for a malformed domain.
- A source record (tool_end `sources`, stored `tools[].sources`) carries `icon`:
  `"/zinc/favicon/<domain>"` when cached, absent otherwise. Sources from `web_search` get one
  only if that domain was already cached by an earlier fetch.

## Files
- Site icons live in `<data>/favicons/` (see Site icons above); the rest of this section is uploads.
- `POST /zinc/files` (raw body, `X-Filename` header, or multipart) → `{id,name,kind:"image"|"document"|"code"|"archive",bytes,tokens}`;
  documents are text-extracted in zn (PDF, DOCX, Markdown, text); archives/folders are unpacked into the workspace when attached.
- `GET /zinc/files/:id` returns the file (also workspace outputs).

## Settings
- `GET/PUT /zinc/settings` `{instructions, thinking:"off"|"low"|"high"|"xhigh", tools:{enabled,mode}, theme,
  prompt:{enabled, text, personality:"neutral"|"friendly"|"technical"|"professional"|"custom", custom,
  verbosity:"concise"|"balanced"|"detailed", api}}` (`~/.zinc/settings.json`; tools.* feeds
  `tools.settings.source`). `GET /zinc/system-prompt` → `{default, system, runtime}`: the built-in
  text and what a new chat gets now.

## System prompt (src/server/sys_prompt.zig, prompt_srv.zig, warm_prompt.zig)
- A chat's system turns: the stable text (`prompt.text`, else the built-in one; then the tone and
  length lines; with tools on, `tools.guard`'s rules; the user's `instructions`), then the runtime
  block as a system turn of its own: model, the current date and time as of the conversation's
  start (local zone; its first user message's time, so every turn renders the same block and
  extends the last), knowledge cutoff (the model card names none: "unknown", and the training
  data is older than the current date), the tools on and web access, the machine (GPU and
  VRAM, CPU, RAM, OS; read once at serve start).
- `prompt.enabled: false`: no prompt and no runtime block; the tools' rules still go with tools
  on (the injection guardrail), and the instructions.
- /v1 clients get none of it (the split below): `prompt.api` no longer reaches /v1.

## Harness vs API turns (src/server/turn_mode.zig)
One decision (`turn_mode.classify` on the raw request): `/zinc/conversations*` is a harness
turn; `/v1/chat/completions`, `/v1/messages`, `/v1/responses` are API turns. Features gate on it:

| Feature | API turn (no opt-in) | API turn (opted in) | Harness turn |
|---|---|---|---|
| Zinc system prompt + runtime block | never | never | always (settings) |
| Built-in tools (web, fetch, run_code, files, MCP) | never | opt-in only (below) | settings `tools.enabled` |
| Tools guard system message | never | with the built-ins | inside the system prompt |
| Pasted-URL prefetch | never | never | yes |
| Read-ahead drafts, auto compaction | never | never | yes (compaction only when built) |
| Thinking budget | client's explicit (`budget_tokens`/effort), else `high` (about 90 s at the measured rate; `ZINC_THINK_SECONDS=0` turns that off); Zinc Auto only on opt-in (below) | same | settings `thinking` (default Auto) |
| Repeat guard (looping reply; never a tool call's body or a constrained reply) | yes: ends it, `finish_reason: length` | yes | yes: ends it (`zn chat` adds a note) |
| Doom guard (a failing tool call repeated) | never | never | yes |
| Client's own tools + constrained decode | as sent | as sent, beside built-ins | n/a (no client tools) |

Opting in to Zinc's tools, per request: `"zinc_tools": true` in the body or
`X-Zinc-Tools: true` (all built-ins, `/v1/chat/completions` only; a 400 on messages/responses); or a standard server-tool entry — `web_search` /
`web_fetch` (Anthropic `web_search_YYYYMMDD`, Responses `web_search`) for search+fetch only,
bound by that entry's `max_uses`/domains. Opting in to Zinc Auto thinking (API turns only):
`X-Zinc-Think: auto` on the request. Without it an API turn honours the client's explicit
budget/effort exactly (no ask: `high`); with it, Zinc Auto judges the user's typed words.
`zn claude` sends it (via `ANTHROPIC_CUSTOM_HEADERS` in the environment it sets). `zn chat` (remote) and the web UI are harness clients;
nothing in settings turns these features on for an API client.
With no explicit budget or effort (Auto included), the thinking time cap (`ZINC_THINK_SECONDS`, default 90) also stops the
thinking after about 90 s at the last measured decode rate (`think_req.TimeCap`: ~900 tokens
at 10 tok/s, the level's cap from ~91 tok/s; none until a reply has been measured), closed as
at a token cap so the model answers (owner decision 2026-12-11: 8,192 tokens is 11-17 min a
tool round at 8-12 tok/s). Opt-in for now: the default is `0`, no time cap, until the
tool-call eval A/B (docs/34) decides.

Remote `zn chat` marks its `/v1/chat/completions` requests with `X-Zinc-Mode: harness`
(read in `turn_mode.classify` where the mode is decided): the server treats that turn as a
harness turn — Zinc's repeat/doom guards and Qwen sampling defaults apply, and the tools
opt-in below is implied. A plain `/v1` client without the header stays an API turn: only the
repeat guard (owner decision 2026-12-11: a looping reply ends with `length`, not at
`max_tokens`, 131072 by default), no doom guard, no injected defaults (only fields it sent,
over the neutral base).
- Warm start: at `zn serve` start and after each `PUT /zinc/settings`, the scheduler prefills,
  when it has nothing else to run, the tokens every new chat starts with (the template's first
  turn with the tool schemas, then the stable turn) and keeps the state as the shared prefix
  cache's pinned entry (a kind beside periodic and marked that eviction and idle release pass
  over; docs/28). Serve's stop spills it to the conversation store after the conversations are
  saved, and a restart reads it back (a saved conversation that extends it supersedes the file,
  so a crash costs one prefill). A prefix under the cache's minimum is not warmed
  (PrefixTooShort); a stop ends a warm prefill at its next chunk. `/health` reports `warm_prompt` {tokens, how: none|held|disk|
  prefilled|an error, ms}; `ZINC_WARM=0` turns it off.
- `GET/PUT /zinc/admin` (config.json): `context` tokens, `ram`/`vram` MiB caps (0: what is free),
  `experts` (path, "none", "" default), `mtp` auto|on|off, `host` IPv4, `tailscale` bool,
  `vram_keep` / `expert_cache_max` MiB or null (config.json's, for the next start); read-only
  `tailscale_address`, `status` (last line of `~/.zinc/compile/status.jsonl`, or null),
  `vram_running` `{vram_keep, expert_cache_max: {mib, from}}` (what serve runs with; `from` is
  the flag, the variable, `config.json` or null). PUT refuses (409) a change of a VRAM knob
  that serve's flag or variable set (a restart keeps both, and they win over the file). PUT refuses
  a host not of this machine, a context past 1048576, an experts path that is not an experts
  file (a regular file with a Q4ZX/Q4ZB header, as the loader checks), `mtp:on` without the head,
  and (403) a change of `host` or `tailscale` unless it comes from loopback with the key.
  config.json, settings.json and mcp.json are 0600 in a 0700 data dir.
  `POST /zinc/admin/restart` → 202, then the graceful stop (turns stored, conversations saved) and
  an exec without the flags the page owns.
- `GET/PUT /zinc/mcp` `{servers:[{name, command|url, args?, env?, headers?, enabled?}]}`
  (`~/.zinc/mcp.json`). GET (and PUT's reply) shows `env` and `headers` names only, each value
  `"(hidden)"`; without the key also the secrets in `args` (after a `--token`-like flag, in
  `NAME=` or `--name=` with a secret-like name, token-shaped values) and `url`s (userinfo, query
  values, the fragment, token-like path segments). A PUT that sends a view back keeps the stored
  values (same server name); a server whose `url` or `command` changed loses its hidden header
  and env values (re-send them); a hidden arg or url part matching nothing stored is a 400;
  `GET /zinc/mcp/tools` lists the registered MCP tools.
Existing: `/zinc/stats`, `/health`, `/props`, `/zinc/setup/*`.

## Capture: harness fixtures (ZINC_CAPTURE_DIR)
Set `ZINC_CAPTURE_DIR=DIR` when starting `zn serve` and each chat request is captured as a numbered pair in DIR: `NNNN.request.json` (the request body, authorization header and any `api_key`-style values redacted) and `NNNN.prompt.txt` (the prompt Zinc rendered from it). Best-effort: a failed capture never fails the request. Code: `src/server/capture.zig`.

To add a fixture when a harness changes: point the harness at a serve started with `ZINC_CAPTURE_DIR`, reproduce the shape, then copy the pair into `src/server/testdata/harness/` — the request as a `fixtures.json` case (name, route, api, `request` string; needles in `expect_texts`/`expect_order`/`expect_absent`, `expect_effort`/`expect_think_tokens` where the request asks for thinking) and the rendered prompt as `<name>.prompt.txt` (byte-exact golden; no trailing newline beyond what Zinc renders). `src/server/harness_test.zig` replays every fixture through the real HTTP path on the tiny model and asserts, per fixture: the golden matches, each `expect_texts` needle occurs exactly once, `expect_order` needles appear in order, `expect_absent` needles never appear, and the thinking effort/budget match. Run it with `zig build test -Dtest-filter="harness fixtures"`; it runs in `test-all`.

## UI (ui/, hard fork, keep llama.cpp's look)
Keep: chat with markdown/code rendering, conversation list + search, import/export, thinking selector,
tools switch + auto/manual, stats panel, live reasoning preview, model settings (basics), admin, MCP,
uploads (images, documents, code/folders, pasted URLs), tool steps as compact expandable lines with
numbered sources under the answer, setup wizard. Delete everything else (IndexedDB storage, model
picker/switching, HF browser, voice, browser-side MCP/agent/tool execution, harness, unused
components). State lives in zn; the UI is a thin client. Must work at phone widths (Tailscale).
Target size: roughly 10–20k lines.
