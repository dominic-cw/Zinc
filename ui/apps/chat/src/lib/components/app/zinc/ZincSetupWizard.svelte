<script lang="ts">
	// ZInC: first-run setup (`zn setup --web`). Shown over the chat while the server reports
	// "not set up"; runs the same steps as `zn setup`, then restarts the server as `zn serve`.
	import { Button } from '#lib/llama-ui/components/ui/button/index.ts';
	import { getAuthHeaders, getJsonHeaders } from '#lib/utils/api-headers.ts';
	import { onDestroy, onMount } from 'svelte';
	import { retryPath, type SetupPath } from './setup-retry.ts';

	interface SetupStatus {
		set_up: boolean;
		serving: boolean;
		can_set_up: boolean;
		data_dir: string | null;
		package: {
			ok: boolean;
			offered: { name: string; bytes: number; gib: number; repo: string } | null;
		};
		checkpoint: { ok: boolean; missing_shards: number | null };
		experts: boolean;
		mtp: boolean;
		contexts: { tokens: number; gib: number }[];
		recommended_ctx: number;
		job: {
			running: boolean;
			done: boolean;
			step: 'package' | 'download' | 'experts' | 'mtp' | null;
			line: string;
			percent: number | null;
			error: string | null;
		};
	}

	const STEP_NAMES = {
		package: 'Downloading the ready-made package',
		download: 'Downloading the model (~104 GiB, resumable)',
		experts: 'Compiling the experts file (GPTQ, 13 GB)',
		mtp: 'Downloading the MTP head (1.7 GB)'
	};

	let status = $state<SetupStatus | null>(null);
	let phase = $state<'choose' | 'running' | 'restarting'>('choose');
	let advanced = $state(false);
	let started = $state<SetupPath | null>(null);
	let mtp = $state(false);
	let gpu = $state(true);
	let ctx = $state(0);
	let error = $state<string | null>(null);
	let timer: ReturnType<typeof setTimeout> | null = null;
	let stopped = false;

	async function refresh() {
		try {
			const res = await fetch('./zinc/setup/status', { headers: getAuthHeaders() });
			if (!res.ok) return;
			status = (await res.json()) as SetupStatus;
			if (!ctx) ctx = status.recommended_ctx;
			if (status.job.running) phase = 'running';
		} catch {
			// an older zn without these routes: no wizard
		}
	}

	function poll() {
		if (stopped) return;
		timer = setTimeout(async () => {
			await refresh();
			poll();
		}, 1000);
	}

	onMount(async () => {
		await refresh();
		if (status && !status.serving) poll();
	});
	onDestroy(() => {
		stopped = true;
		if (timer) clearTimeout(timer);
	});

	async function post(path: string, body: object): Promise<boolean> {
		const res = await fetch(path, {
			body: JSON.stringify(body),
			headers: getJsonHeaders(),
			method: 'POST'
		});
		if (res.ok) return true;
		error =
			((await res.json().catch(() => null))?.error?.message as string) ?? `HTTP ${res.status}`;
		return false;
	}

	async function startPackage() {
		error = null;
		started = 'package';
		if (await post('./zinc/setup/start', { ctx, package: true, gpu })) phase = 'running';
	}

	async function start() {
		error = null;
		started = 'raw';
		if (await post('./zinc/setup/start', { ctx, download: true, experts: true, gpu, mtp }))
			phase = 'running';
	}

	async function finish() {
		error = null;
		if (!(await post('./zinc/setup/finish', { ctx, gpu }))) return;
		phase = 'restarting';
		stopped = true;
		// the server comes back as `zn serve` once the model is loaded
		const wait = async () => {
			try {
				const h = await (await fetch('./health')).json();
				if (h.model_loaded) return location.reload();
			} catch {
				// still restarting
			}
			setTimeout(wait, 2000);
		};
		setTimeout(wait, 2000);
	}

	// a server in setup mode always shows it (ready: a button to start chatting)
	let show = $derived(status !== null && !status.serving && (status.can_set_up || !status.set_up));
	let ready = $derived(!!status && (status.package.ok || (status.checkpoint.ok && status.experts)));
	let job = $derived(status?.job);
</script>

{#snippet item(ok: boolean, name: string, detail: string)}
	<li class="flex items-baseline gap-2">
		<span class={ok ? 'text-green-600' : 'text-muted-foreground'}>{ok ? '✓' : '○'}</span>
		<span class="font-medium">{name}</span>
		<span class="text-caption text-muted-foreground">{detail}</span>
	</li>
{/snippet}

{#snippet ctxControls()}
	<div class="space-y-3 text-body-sm">
		<label class="flex items-center gap-2">
			<input bind:checked={gpu} type="checkbox" />
			Use the GPU
		</label>
		<div class="space-y-1">
			<div class="font-medium">Context window</div>
			{#each status!.contexts as c (c.tokens)}
				<label class="flex items-center gap-2">
					<input bind:group={ctx} name="zinc-ctx" type="radio" value={c.tokens} />
					{c.tokens.toLocaleString()} tokens
					<span class="text-caption text-muted-foreground">
						{c.gib.toFixed(1)} GiB of RAM{c.tokens === status!.recommended_ctx ? ' · recommended here' : ''}
					</span>
				</label>
			{/each}
		</div>
	</div>
{/snippet}

{#if show && status}
	<div
		class="fixed inset-0 z-50 flex items-center justify-center bg-background/95 p-4 backdrop-blur"
		data-slot="zinc-setup-wizard"
	>
		<div
			class="w-full max-w-lg space-y-5 rounded-xl border border-border bg-background p-6 shadow-xl"
		>
			<div>
				<h1 class="text-xl font-semibold">Set up ZInC</h1>
				<p class="text-body-sm text-muted-foreground">
					The model is not set up yet{status.data_dir ? ` in ${status.data_dir}` : ''}.
				</p>
			</div>

			<ul class="space-y-1 text-body-sm">
				{#if status.package.ok || status.package.offered}
					{@render item(
						status.package.ok,
						'Model package',
						status.package.ok
							? 'downloaded (signed)'
							: status.package.offered
								? `ready-made ${status.package.offered.name} variant, ${status.package.offered.gib.toFixed(1)} GiB, signed`
								: ''
					)}
				{/if}
				{@render item(
					status.checkpoint.ok,
					'Model',
					status.checkpoint.ok
						? 'downloaded'
						: status.checkpoint.missing_shards
							? `${status.checkpoint.missing_shards} shards to go`
							: 'not downloaded (~104 GiB)'
				)}
				{@render item(
					status.experts,
					'Experts file',
					status.experts ? 'built' : 'to compile (13 GB)'
				)}
				{@render item(status.mtp, 'MTP head', status.mtp ? 'downloaded' : 'optional (1.7 GB)')}
			</ul>

			{#if !status.can_set_up}
				<p class="text-body-sm">
					Run <code>zn setup --web</code> (or <code>zn setup</code>) on this machine to set it up.
				</p>
			{:else if phase === 'choose' && !job?.done && !ready}
				{#if status.package.offered}
					<div class="space-y-3 text-body-sm">
						<p class="text-muted-foreground">
							The ready-made package needs no checkpoint download or experts compile, and
							is checked against its signature as it downloads.
						</p>
						{@render ctxControls()}
						<Button class="w-full" onclick={startPackage}>
							Download the package ({status.package.offered.gib.toFixed(1)} GiB)
						</Button>
						<details open={advanced} ontoggle={(e) => (advanced = e.currentTarget.open)}>
							<summary>Advanced: raw checkpoint (~104 GiB) + experts compile</summary>
							<div class="mt-3 space-y-3">
								<label class="flex items-center gap-2">
									<input bind:checked={mtp} disabled={status.mtp} type="checkbox" />
									Also download the MTP head (for speculative decoding)
								</label>
								<Button variant="secondary" class="w-full" onclick={start}>Start setup</Button>
							</div>
						</details>
					</div>
				{:else}
					<div class="space-y-3 text-body-sm">
						<label class="flex items-center gap-2">
							<input bind:checked={mtp} disabled={status.mtp} type="checkbox" />
							Also download the MTP head (for speculative decoding)
						</label>
						{@render ctxControls()}
						<Button class="w-full" onclick={start}>Start setup</Button>
					</div>
				{/if}
			{:else if job && (job.running || phase === 'running') && !job.done}
				<div class="space-y-2 text-body-sm">
					<div class="font-medium">{job.step ? STEP_NAMES[job.step] : 'Starting…'}</div>
					<div class="h-2 w-full overflow-hidden rounded-full bg-muted-foreground/15">
						<div
							class="h-full rounded-full bg-foreground/70 transition-[width] duration-700"
							style:width="{job.percent ?? 0}%"
						></div>
					</div>
					<div class="truncate font-mono text-caption text-muted-foreground">{job.line}</div>
				</div>
			{:else if job?.done && job.error}
				<p class="text-body-sm text-destructive">{job.error}</p>
				<Button
					class="w-full"
					onclick={retryPath(started, !!status.package.offered && !status.package.ok) === 'package'
						? startPackage
						: start}
				>
					Try again
				</Button>
			{:else if phase === 'restarting'}
				<p class="text-body-sm">Loading the model… this page reloads when it is ready.</p>
			{:else if ready}
				<p class="text-body-sm">Ready.</p>
				<Button class="w-full" onclick={finish}>Start chatting</Button>
			{/if}

			{#if error}<p class="text-caption text-destructive">{error}</p>{/if}
		</div>
	</div>
{/if}
