// Dev-only mock of zn's API (docs/29) with canned replies; not shipped.
// bun mock/server.ts [--port 9932] [--legacy] [--key SECRET] [--setup] [--dist DIR] [--rich]
// Serves dist/ too, so `bun run build && bun mock/server.ts` is the whole app.
// --think-ms N slows the thinking (40); --think-art puts code fences and block art in it.
// --legacy answers only /v1 (an old zn); --key wants a Bearer key; --setup shows the wizard;
// --rich seeds rich answers (mock/rich.ts), which a turn with settings.rich also gets.
// --setup-ok: package downloaded; --setup-none: no package offered (the raw fallback).
import { existsSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { HOSTILE, RICH } from './rich.ts';

const argv = process.argv.slice(2);
const opt = (n: string) => (argv.includes(n) ? (argv[argv.indexOf(n) + 1] ?? '') : undefined);
const PORT = Number(opt('--port') ?? 9932);
const LEGACY = argv.includes('--legacy');
const SETUP = argv.includes('--setup');
const SETUP_OK = argv.includes('--setup-ok');
const SETUP_NONE = argv.includes('--setup-none');
const KEY = opt('--key');
const THINK_MS = Number(opt('--think-ms') ?? 40);
const THINK = argv.includes('--think-art')
	? '**Analyze the Request:**\nOkay, so the user wants a story. Let me sketch the characters first.\n```rust\nfn main() { println!("♥"); }\n```\n████████████████████████████████████████████████████████████████████████████████\n▓▓▓▒▒▒░░░ ████ ▓▓▓▒▒▒░░░ ████ ▓▓▓▒▒▒░░░ ████ ▓▓▓▒▒▒░░░ ████ ▓▓▓▒▒▒░░░ ████ ▓▓▓▒▒▒░░░\nNow let me check the ending of the second paragraph carefully.\n思考は日本語で続きます、とても長い文です。\nWait, I should double-check the rules before writing.\n'
	: 'Let me think about this.\nThe user asked something.\nI will answer with a table, code and math.\nCheck the sources.\n';
const DIST = opt('--dist') ?? join(import.meta.dir, '..', 'dist');

type Msg = Record<string, unknown> & { role: string; content: string };
type Conv = { id: string; title: string; updated: number; messages: Msg[] };
const convs = new Map<string, Conv>();
const files = new Map<string, { name: string; type: string; data: Uint8Array }>();
const approvals = new Map<string, (d: string) => void>();
const stopped = new Set<string>();
const answerNow = new Set<string>();
const always = new Set<string>();
let settings = {
	instructions: '',
	thinking: 'auto',
	tools: { enabled: true, mode: 'auto' },
	theme: 'system',
	prompt: { enabled: true, text: '', personality: 'friendly', custom: '', verbosity: 'balanced', api: false }
};
// zn's built-in text (src/server/sys_prompt.zig)
const PROMPT = "You are a helpful AI assistant running in Zinc.\n\nBe accurate, direct and honest. Correctness comes before agreement: if the user is wrong, say so and explain why. No flattery or empty praise. Say when you are unsure. Never invent facts, sources, quotes, numbers, results or abilities.\n\nSkip filler, repeated disclaimers and needless caveats. Ask a clarifying question only when you cannot reasonably go on without one. Reply in the user's language.\n\nWork through problems that need reasoning step by step, and check the result before you answer. When you write code, follow the existing architecture, style and dependencies, and add no abstraction it does not need. Never claim to have run, tested or measured anything you have not.\n\nUse Markdown when it helps. You know only what is in this conversation and what tools return: you have no memory of other conversations and no internet access unless a tool gives it.";
let admin = { context: 262144, ram: 0, vram: 0, experts: '', mtp: 'auto', host: '127.0.0.1', tailscale: false };
let mcp = { servers: [{ name: 'git', command: 'uvx', args: ['mcp-server-git'], env: {}, enabled: true }] };
let seq = 0;
const id = () => `c${Date.now().toString(36)}${seq++}`;
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const now = () => Math.floor(Date.now() / 1000);

const PNG = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAKAAAABaCAIAAACwpMoFAAABf0lEQVR4nO3VAQmAUBTFUOMYx/4YxhQyrh5YALl78x/3deLDCxz5F4BgR6BgR+AX/c8j8Ab3DgjuZ9pFwb0DgvuZdlFw74DgfqZdFNw7ILifaRcF9w4I7mfaRcG9A4L7mXZRcO+A4H6mXRTcOyC4n2kXBfcOCO5n2kXBvQOC+5l2UXDvgOB+pl0U3DsguJ9pFwX3DgjuZ9pFwb0DgvuZdlFw74DgfqZdFNw7ILifaRcF9w4I7mfaRcG9A4L7mXZR8Jk7eJUHGza5VwOZ8noAAAAASUVORK5CYII=';
const IMAGES = `Images in a reply: an attached picture, an inline one and an outside one.

![dot.png](${PNG})

![inline dot](${PNG})

![secret diagram](https://example.com/secret.png?d=chat) and ![](https://example.com/no-alt.png)

Some closing text.`;
const ANSWER = `Here is a short answer with **markdown**, a table and code.

| Engine | Decode |
| --- | ---: |
| ZInC | 28.4 tok/s |

\`\`\`python
def fib(n):
    return n if n < 2 else fib(n - 1) + fib(n - 2)
\`\`\`

Math works too: $e^{i\\pi} + 1 = 0$. Sources: [1], [2]. <b>raw html stays text</b>`;
const SOURCES = [
	{ n: 1, title: 'Zig language reference', url: 'https://ziglang.org/documentation/master/' },
	{ n: 2, title: 'Qwen3 technical report', url: 'https://arxiv.org/abs/2505.09388' }
];

function seed() {
	const add = (title: string, messages: Msg[], ago: number) => {
		const c = { id: id(), title, updated: now() - ago, messages };
		convs.set(c.id, c);
	};
	add('Fibonacci in Python', [
		{ id: 'm1', role: 'user', content: 'Write fib in python' },
		{ id: 'm2', role: 'assistant', content: ANSWER, reasoning: 'The user wants fib.\nRecursion is simplest.', stats: { predicted_ms: 4225, predicted_n: 120, predicted_per_second: 28.4, prompt_ms: 73, prompt_n: 30, prompt_per_second: 410 } }
	], 300);
	add('What is new in Zig 0.16', [
		{ id: 'm3', role: 'user', content: 'search: what is new in zig 0.16' },
		{ id: 'm4', role: 'assistant', content: 'Zig 0.16 brings the new `std.Io` interface [1].', tools: [{ id: 't1', name: 'web_search', args: { query: 'zig 0.16' }, summary: 'Searched “zig 0.16” · read 4 pages', ok: true, ms: 812, sources: SOURCES }] }
	], 7200);
	add('Images in a reply', [{ id: 'm8', role: 'user', content: 'Show the images' }, { id: 'm9', role: 'assistant', content: IMAGES, attachments: [{ id: 'att1', name: 'dot.png', kind: 'image' }] }], 200000);
	add('Plot a sine wave', [{ id: 'm5', role: 'user', content: 'plot sin' }, { id: 'm6', role: 'assistant', content: 'Done.' }], 200000);
	if (!argv.includes('--rich')) return;
	add('Rich answers', [{ id: 'm7', role: 'user', content: 'Compare the engines' }, { id: 'm8', role: 'assistant', content: RICH }], 100);
	add('Rich answers: bad blocks', [{ id: 'm9', role: 'user', content: 'Show the hostile blocks' }, { id: 'm10', role: 'assistant', content: HOSTILE }], 60);
}

const J = (v: unknown, status = 200) => Response.json(v, { status });
const E = (status: number, message: string) => J({ error: { message } }, status);

function sse(conv: Conv | null, user: string, wantSettings: typeof settings): Response {
	const enc = new TextEncoder();
	// a turn's settings.tools is on/off (docs/29); the mode is the saved one
	const want = (wantSettings as { tools?: unknown } | undefined)?.tools;
	const tools = { ...settings.tools, enabled: typeof want === 'boolean' ? want : settings.tools.enabled };
	return new Response(
		new ReadableStream({
			async start(ctl) {
				const send = (data: unknown, event?: string) =>
					ctl.enqueue(enc.encode(`${event ? `event: ${event}\n` : ''}data: ${JSON.stringify(data)}\n\n`));
				const delta = (d: Record<string, string>) => send({ object: 'chat.completion.chunk', model: 'qwen3.6-35b-a3b', choices: [{ index: 0, delta: d }] });
				const msg: Msg = { id: id(), role: 'assistant', content: '', reasoning: '', tools: [] };
				const cid = conv?.id ?? '';
				const steps = msg.tools as Record<string, unknown>[];
				const tool = async (name: string, args: unknown, start: string, end: Record<string, unknown>, reason?: string) => {
					const tid = `t${seq++}`;
					if (tools.enabled && (tools.mode === 'manual' || reason) && !always.has(name)) {
						send({ type: 'tool_approval', id: tid, name, args, conversation: cid, reason }, 'zinc');
						const d = await new Promise<string>((r) => approvals.set(`${cid}/${tid}`, r));
						if (d === 'deny') {
							const s = { id: tid, name, args, ok: false, summary: `Denied ${name}`, ms: 0 };
							steps.push(s);
							return send({ type: 'tool_end', ...s }, 'zinc');
						}
						if (d === 'always') always.add(name);
					}
					send({ type: 'tool_start', id: tid, name, args, summary: start }, 'zinc');
					await sleep(700);
					const s = { id: tid, name, args, ok: true, ...end };
					steps.push(s);
					send({ type: 'tool_end', ...s }, 'zinc');
				};
				if (conv) send({ type: 'start', conversation: cid, user: conv.messages.at(-1)?.id, assistant: msg.id }, 'zinc');
				try {
					for (const w of THINK.split(/(?<= )/)) {
						if (stopped.has(cid)) throw 0;
						if (answerNow.has(cid)) break; // answer now: skip the rest of the thinking
						msg.reasoning += w;
						delta({ reasoning_content: w });
						await sleep(THINK_MS);
					}
					if (conv && tools.enabled && /search|zig/i.test(user))
						await tool('web_search', { query: user }, `Searching “${user.slice(0, 30)}”`, { summary: `Searched “${user.slice(0, 30)}” · read 4 pages`, ms: 812, preview: 'Zig 0.16 release notes…', sources: SOURCES });
					if (conv && tools.enabled && /mcp/i.test(user))
						await tool('mcp__git__git_log', { n: 3 }, 'git log', { summary: 'Read the log', ms: 90 }, 'untrusted_content');
					if (conv && tools.enabled && /python|plot/i.test(user))
						await tool('run_code', { language: 'python', code: 'print(2**10)' }, 'Running Python', { summary: 'Ran Python', ms: 412, preview: '1024\n', files: [] });
					const answer = (wantSettings as { rich?: unknown } | undefined)?.rich === true ? RICH : /show the images/i.test(user) ? IMAGES : ANSWER;
					for (const w of answer.split(/(?<= )/)) {
						if (stopped.has(cid)) throw 0;
						answerNow.delete(cid);
						msg.content += w;
						delta({ content: w });
						await sleep(15);
					}
					msg.stats = { predicted_ms: 5634, predicted_n: 160, predicted_per_second: 28.4, prompt_ms: 82, prompt_n: 42, prompt_per_second: 512.3 };
					if (conv) send({ type: 'stored', id: msg.id, stats: msg.stats }, 'zinc');
					send({ object: 'chat.completion.chunk', model: 'qwen3.6-35b-a3b', choices: [{ index: 0, delta: {}, finish_reason: 'stop' }], timings: msg.stats });
					if (conv && !conv.title) {
						conv.title = user.slice(0, 40) || 'New chat';
						send({ type: 'title', title: conv.title }, 'zinc');
					}
					ctl.enqueue(enc.encode('data: [DONE]\n\n'));
				} catch {
					// stopped
				}
				stopped.delete(cid);
				if (conv) {
					conv.messages.push(msg);
					conv.updated = now();
				}
				ctl.close();
			}
		}),
		{ headers: { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache' } }
	);
}

async function api(req: Request, url: URL): Promise<Response | null> {
	const p = url.pathname;
	const m = req.method;
	if (p === '/zinc/mock/reset') return (convs.clear(), always.clear(), seed(), J({ ok: true }));
	if (p === '/health') return J({ status: 'ok', model_loaded: true });
	if (p === '/props') return J({ model_path: 'raw', n_ctx: 262144 });
	if (p === '/zinc/setup/status' && SETUP && SETUP_OK)
		return J({ set_up: true, serving: false, can_set_up: true, data_dir: '/home/me/.zinc', package: { ok: true, offered: null }, checkpoint: { ok: false, missing_shards: 12 }, experts: false, mtp: false, contexts: [{ tokens: 65536, gib: 6.2 }, { tokens: 262144, gib: 24.8 }], recommended_ctx: 65536, job: { running: false, done: false, step: null, line: '', percent: null, error: null } });
	if (p === '/zinc/setup/status' && SETUP && SETUP_NONE)
		return J({ set_up: false, serving: false, can_set_up: true, data_dir: '/home/me/.zinc', package: { ok: false, offered: null }, checkpoint: { ok: false, missing_shards: 12 }, experts: false, mtp: false, contexts: [{ tokens: 65536, gib: 6.2 }, { tokens: 262144, gib: 24.8 }], recommended_ctx: 65536, job: { running: false, done: false, step: null, line: '', percent: null, error: null } });
	if (p === '/zinc/setup/status' && SETUP)
		return J({ set_up: false, serving: false, can_set_up: true, data_dir: '/home/me/.zinc', package: { ok: false, offered: { name: 'lite', bytes: 30836023716, gib: 28.7, repo: 'Zinc-Inference-Runtime/Zinc-Qwen4-35B-A3B' } }, checkpoint: { ok: false, missing_shards: 12 }, experts: false, mtp: false, contexts: [{ tokens: 65536, gib: 6.2 }, { tokens: 262144, gib: 24.8 }], recommended_ctx: 65536, job: { running: false, done: false, step: null, line: '', percent: null, error: null } });
	if (p === '/zinc/setup/status') return J({ set_up: true, serving: true, can_set_up: false, data_dir: null, package: { ok: true, offered: null }, checkpoint: { ok: true, missing_shards: 0 }, experts: true, mtp: true, contexts: [], recommended_ctx: 0, job: { running: false, done: false, step: null, line: '', percent: null, error: null } });
	if (p === '/zinc/stats')
		return J({ cpu: { cores: 16, utilization: 0.31, per_core: Array.from({ length: 16 }, () => Math.random()) }, memory: { total: 64 * 2 ** 30, used: 41 * 2 ** 30, available: 23 * 2 ** 30, swap_total: 0, swap_used: 0, process_rss: 38 * 2 ** 30 }, gpu: { vram_total: 16 * 2 ** 30, vram_used: 14 * 2 ** 30, utilization: 0.8, temperature_c: 61, power_w: 220, power_limit_w: 285 }, engine: { model: 'raw', loaded: true, generating: false, context: { used: 5120, limit: 262144 }, experts: 'locked', expert_cache: { hits: 900, lookups: 1000, fills: 100, hit_rate: 0.9 }, last: { prompt_tokens: 42, cached_tokens: 0, prefill_tok_s: 512.3, decode_tokens: 160, decode_tok_s: 28.4 } } });
	if (p === '/v1/chat/completions' && m === 'POST') {
		const b = await req.json();
		const last = b.messages.at(-1)?.content;
		return sse(null, typeof last === 'string' ? last : '', settings);
	}
	if (LEGACY || !p.startsWith('/zinc/')) return null;

	if (p === '/zinc/settings') {
		if (m === 'PUT') settings = await req.json();
		return J(settings);
	}
	if (p === '/zinc/system-prompt') return J({ default: PROMPT, system: settings.prompt.text || PROMPT, runtime: 'Runtime facts for this conversation:\nModel: Qwen4-35B-A3B' });
	if (p === '/zinc/admin') {
		if (m === 'PUT') admin = await req.json();
		return J({ ...admin, tailscale_address: '100.101.102.103', status: 'experts: compiled 2026-12-07 (13.1 GB)' });
	}
	if (p === '/zinc/admin/restart') return J({ ok: true });
	if (p === '/zinc/mcp') {
		if (m === 'PUT') mcp = await req.json();
		return J(mcp);
	}
	if (p === '/zinc/mcp/tools') return J([{ name: 'mcp__git__git_log', server: 'git', description: 'Show the log' }, { name: 'mcp__git__git_diff', server: 'git' }]);
	if (p === '/zinc/tools/approve' && m === 'POST') {
		const b = await req.json();
		approvals.get(`${b.conversation}/${b.id}`)?.(b.decision);
		return J({ ok: true });
	}
	if (p === '/zinc/files' && m === 'POST') {
		const name = decodeURIComponent(req.headers.get('x-filename') ?? 'file');
		const data = new Uint8Array(await req.arrayBuffer());
		const fid = `f${seq++}`;
		const type = req.headers.get('content-type') ?? '';
		files.set(fid, { name, type, data });
		const kind = /\.(png|jpe?g|gif|webp)$/i.test(name) ? 'image' : /\.(zip|tar|gz)$/i.test(name) ? 'archive' : /\.(pdf|docx?|md|txt)$/i.test(name) ? 'document' : 'code';
		return J({ id: fid, name, kind, bytes: data.length, tokens: Math.ceil(data.length / 4) });
	}
	const f = p.match(/^\/zinc\/files\/(.+)$/);
	if (f) {
		const file = files.get(f[1]);
		return file ? new Response(file.data, { headers: { 'Content-Type': file.type } }) : E(404, 'no such file');
	}
	if (p === '/zinc/conversations' && m === 'GET') {
		const q = (url.searchParams.get('q') ?? '').toLowerCase();
		const hit = (c: Conv) => !q || c.title.toLowerCase().includes(q) || c.messages.some((x) => x.content.toLowerCase().includes(q));
		return J([...convs.values()].filter(hit).sort((a, b) => b.updated - a.updated).map((c) => ({ id: c.id, title: c.title, updated: c.updated, messages: c.messages.length, preview: c.messages[0]?.content.slice(0, 80) ?? '' })));
	}
	if (p === '/zinc/conversations' && m === 'POST') {
		const b = await req.json().catch(() => ({}));
		const c = { id: id(), title: b.title ?? '', updated: now(), messages: [] };
		convs.set(c.id, c);
		return J({ id: c.id });
	}
	if (p === '/zinc/conversations/import' && m === 'POST') {
		const b = await req.json().catch(() => null);
		if (!b) return E(400, 'not JSON');
		// upstream export (the branch to currNode, as zn takes it) or ours
		const byId = new Map<string, Msg>((b.messages ?? []).map((m: Msg) => [m.id as string, m]));
		const path: Msg[] = [];
		for (let m = byId.get(b.conv?.currNode); m; m = byId.get(m.parent as string)) if (m.role !== 'system' || m.content) path.unshift(m);
		const src = b.conv ? { title: b.conv.name, messages: path.length ? path : b.messages } : b;
		const c = { id: id(), title: src.title ?? 'Imported', updated: now(), messages: (src.messages ?? []).map((x: Msg) => ({ ...x, id: x.id ?? id() })) };
		convs.set(c.id, c);
		return J({ id: c.id });
	}
	if (p.match(/^\/zinc\/conversations\/[^/]+\/draft$/) && m === 'POST') return J({ status: 'skipped', reason: 'mock' }); // read ahead
	const cm = p.match(/^\/zinc\/conversations\/([^/]+)(?:\/(\w+))?$/);
	const conv = cm && convs.get(cm[1]);
	if (!cm) return null;
	if (!conv) return E(404, 'no such conversation');
	const sub = cm[2];
	if (!sub && m === 'GET') return J({ id: conv.id, title: conv.title, messages: conv.messages });
	if (!sub && m === 'PATCH') {
		conv.title = (await req.json()).title;
		return J({ ok: true });
	}
	if (!sub && m === 'DELETE') {
		convs.delete(conv.id);
		return J({ ok: true });
	}
	if (sub === 'messages' && m === 'POST') {
		const b = await req.json();
		const atts = (b.attachments ?? []).map((a: string) => ({ id: a, name: files.get(a)?.name ?? a, kind: 'document' }));
		conv.messages.push({ id: id(), role: 'user', content: b.content, attachments: atts });
		return sse(conv, b.content, b.settings);
	}
	if (sub === 'regenerate' && m === 'POST') {
		if (conv.messages.at(-1)?.role === 'assistant') conv.messages.pop();
		const b = await req.json().catch(() => ({}));
		return sse(conv, conv.messages.at(-1)?.content ?? '', b.settings);
	}
	if (sub === 'stop') {
		stopped.add(conv.id);
		return J({ ok: true });
	}
	if (sub === 'answer-now') {
		answerNow.add(conv.id);
		return J({ answer_now: true });
	}
	if (sub === 'export') {
		if (url.searchParams.get('format') === 'md')
			return new Response(`# ${conv.title}\n\n` + conv.messages.map((x) => `**${x.role}**: ${x.content}`).join('\n\n'), { headers: { 'Content-Type': 'text/markdown' } });
		return J(conv);
	}
	return E(405, 'method not allowed');
}

seed();
Bun.serve({
	port: PORT,
	hostname: '127.0.0.1',
	idleTimeout: 0,
	async fetch(req) {
		const url = new URL(req.url);
		const isApi = /^\/(zinc|v1|health|props)/.test(url.pathname);
		if (isApi && KEY !== undefined && req.headers.get('authorization') !== `Bearer ${KEY}`) return E(401, 'API key needed');
		if (isApi) {
			const r = await api(req, url);
			if (r) return r;
		}
		// the UI; unknown paths get index.html, like zn
		// an immutable chunk of a build a page still runs may be in an older one under builds/
		if (url.pathname.includes('..')) return E(400, 'bad path');
		const builds = join(DIST, '..', 'builds');
		const dirs = [DIST, ...(existsSync(builds) ? readdirSync(builds).map((d) => join(builds, d)) : [])];
		for (const d of url.pathname === '/' ? [DIST] : dirs) {
			const file = Bun.file(join(d, url.pathname === '/' ? 'index.html' : url.pathname));
			if (await file.exists()) return new Response(file);
		}
		return url.pathname.startsWith('/_app/') ? E(404, 'no such file') : new Response(Bun.file(join(DIST, 'index.html')));
	}
});
console.log(`mock zn on http://127.0.0.1:${PORT}${LEGACY ? ' (legacy)' : ''}`);
