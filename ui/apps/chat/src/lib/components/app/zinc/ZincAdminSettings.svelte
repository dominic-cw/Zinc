<script lang="ts">
	// ZInC: GET/PUT /zinc/admin, the server's own settings; most apply after a restart.
	import { Button } from '#lib/llama-ui/components/ui/button/index.ts';
	import { Input } from '#lib/llama-ui/components/ui/input/index.ts';
	import { Label } from '#lib/llama-ui/components/ui/label/index.ts';
	import { Switch } from '#lib/llama-ui/components/ui/switch/index.ts';
	import SettingsGroup from '#lib/components/app/settings/SettingsGroup.svelte';
	import { json } from '#lib/services/zn.service.ts';
	import { onMount } from 'svelte';
	import { toast } from 'svelte-sonner';

	type Value = string | number | boolean;
	const LABELS: Record<string, [string, string]> = {
		context: ['Context window', 'Tokens'],
		experts: ['Experts file', 'A path, none, or empty for the default'],
		host: ['Listen address', 'IPv4, e.g. 127.0.0.1'],
		mtp: ['MTP (speculative decoding)', 'auto, on or off'],
		ram: ['RAM cap', 'MiB; 0 uses what is free'],
		tailscale: ['Also over Tailscale', 'A second listener on the tailscale0 address'],
		vram: ['VRAM cap', 'MiB; 0 uses what is free']
	};
	// read-only fields zn reports beside the settings
	const READ_ONLY = ['status', 'tailscale_address', 'vram_running'];

	let cfg = $state<Record<string, Value> | null>(null);
	let status = $state<unknown>(null);
	let tsAddress = $state<string | null>(null);
	let error = $state('');

	onMount(async () => {
		try {
			const all = await json<Record<string, unknown>>('/zinc/admin');
			status = all.status ?? null;
			tsAddress = (all.tailscale_address as string) ?? null;
			for (const k of READ_ONLY) delete all[k];
			cfg = all as Record<string, Value>;
		} catch (e) {
			error = (e as Error).message;
		}
	});

	async function save(restart: boolean) {
		try {
			await json('/zinc/admin', 'PUT', $state.snapshot(cfg));
			if (restart) await json('/zinc/admin/restart', 'POST', {});
			toast.success(restart ? 'Restarting…' : 'Saved; restart to apply');
		} catch (e) {
			toast.error((e as Error).message);
		}
	}
</script>

<SettingsGroup sub title="Server">
	{#if cfg}
		{#each Object.keys(cfg) as k (k)}
			{@const [name, h] = LABELS[k] ?? [k, '']}
			{@const hint = k === 'tailscale' && tsAddress ? `${h} (${tsAddress})` : h}
			{#if typeof cfg[k] === 'boolean'}
				<div class="flex items-center justify-between gap-12">
					<div class="grid gap-1.5">
						<Label class="text-label" for="admin-{k}">{name}</Label>
						{#if hint}<p class="text-caption text-muted-foreground">{hint}</p>{/if}
					</div>
					<Switch
						checked={cfg[k] as boolean}
						id="admin-{k}"
						onCheckedChange={(v) => cfg && (cfg[k] = v)}
						size="md"
					/>
				</div>
			{:else}
				<div class="grid gap-2">
					<div class="grid gap-1.5">
						<Label class="text-label" for="admin-{k}">{name}</Label>
						{#if hint}<p class="text-caption text-muted-foreground">{hint}</p>{/if}
					</div>
					{#if typeof cfg[k] === 'number'}
						<Input bind:value={cfg[k]} id="admin-{k}" type="number" />
					{:else}
						<Input bind:value={cfg[k]} id="admin-{k}" />
					{/if}
				</div>
			{/if}
		{/each}

		{#if status}
			<div class="grid gap-2">
				<Label class="text-label">Compile status</Label>
				<pre class="max-h-40 overflow-auto rounded-md bg-(--surface-code) px-3 py-2 text-caption">{typeof status ===
					'string'
						? status
						: JSON.stringify(status, null, 2)}</pre>
			</div>
		{/if}

		<div class="flex flex-wrap justify-end gap-2">
			<Button onclick={() => save(false)} variant="outline">Save</Button>
			<Button onclick={() => save(true)}>Save and restart</Button>
		</div>
	{:else}
		<p class="text-body-sm text-muted-foreground">{error || 'Loading…'}</p>
	{/if}
</SettingsGroup>
