<script lang="ts">
	// The settings: General (the look, the instructions, notifications, data), and on a zn that
	// keeps its own settings, Admin and MCP servers (ZInC).
	import { Monitor, Moon, Plug, Server, Settings, Sun } from '@lucide/svelte';
	import {
		SettingsChatDesktopSidebar,
		SettingsChatEssentials,
		SettingsChatImportExportTab,
		SettingsChatMobileHeader,
		ZincAdminSettings,
		ZincMcpSettings,
		ZincNotifySetting
	} from '#lib/components/app/index.ts';
	import SettingsGroup from '#lib/components/app/settings/SettingsGroup.svelte';
	import { SETTINGS_KEYS } from '#lib/constants/index.ts';
	import { ColorMode } from '#lib/enums/index.ts';
	import { SettingsFieldType } from '#lib/enums/settings.enums.ts';
	import { conversationsStore, settingsStore } from '#lib/stores/index.ts';
	import type { SettingsFieldConfig, SettingsSection, SettingsSectionTitle } from '#lib/types/index.ts';
	import { type Snippet, tick } from 'svelte';
	import { fade } from 'svelte/transition';

	const FADE_MS = 150;

	interface Props {
		initialSection?: string;
		/** Where the phone's section tabs pin, see SettingsChatMobileHeader */
		mobileHeaderClass?: string;
		/** Reports whether the section menu is on offer, so the dialog sizes itself around it. */
		onMenuVisibilityChange?: (shown: boolean) => void;
		onSectionChange?: (section: SettingsSectionTitle) => void;
		/** The title over the content while the menu is hidden, e.g. the dialog's own. */
		title?: Snippet;
	}

	let { initialSection, mobileHeaderClass, onMenuVisibilityChange, onSectionChange, title }: Props =
		$props();

	const DISPLAY: SettingsFieldConfig[] = [
		{
			key: SETTINGS_KEYS.THEME,
			label: 'Theme',
			options: [
				{ icon: Monitor, label: 'System', value: ColorMode.SYSTEM },
				{ icon: Sun, label: 'Light', value: ColorMode.LIGHT },
				{ icon: Moon, label: 'Dark', value: ColorMode.DARK }
			],
			type: SettingsFieldType.SELECT
		},
		{
			help: 'Use Enter to send messages, and Shift + Enter or Ctrl/Cmd + Enter for new lines. When disabled, and always on a touch screen, Enter adds a line and Ctrl/Cmd + Enter sends.',
			key: SETTINGS_KEYS.SEND_ON_ENTER,
			label: 'Send message on Enter',
			type: SettingsFieldType.CHECKBOX
		},
		{
			help: 'Speed and token counts under each reply.',
			key: SETTINGS_KEYS.SHOW_MESSAGE_STATS,
			label: 'Show statistics',
			type: SettingsFieldType.CHECKBOX
		},
		{
			help: 'Keep the reasoning open while it streams instead of its last lines.',
			key: SETTINGS_KEYS.SHOW_WORK_IN_PROGRESS,
			label: 'Show work in progress',
			type: SettingsFieldType.CHECKBOX
		},
		{
			// ZInC: the draft goes to zn (src/server/draft.zig), which prefills it only when idle
			help: 'While you type or paste, zn reads your message ahead in its free time, so the reply starts sooner. It never slows another request.',
			key: SETTINGS_KEYS.READ_AHEAD,
			label: 'Read ahead while typing',
			type: SettingsFieldType.CHECKBOX
		},
		{
			// ZInC: zn adds a short system prompt section to this browser's turns (src/server/rich.zig)
			help: 'Replies may include tables, charts, cards, checklists and follow-up buttons. Adds a short section to the system prompt.',
			key: SETTINGS_KEYS.RICH,
			label: 'Rich answers (experimental)',
			type: SettingsFieldType.CHECKBOX
		}
	];
	const INSTRUCTIONS: SettingsFieldConfig[] = [
		{
			help: 'Sent as the system message in every chat, by every client of this zn.',
			key: SETTINGS_KEYS.SYSTEM_MESSAGE,
			label: 'Instructions',
			placeholder: 'You are a helpful assistant. Answer briefly and ask when something is unclear.',
			type: SettingsFieldType.TEXTAREA
		}
	];
	// ZInC: zn's system prompt (a zn that has one); its parts hide while it is off
	const choice = (key: string, label: string, options: [string, string][]): SettingsFieldConfig => ({
		key,
		label,
		options: options.map(([value, text]) => ({ label: text, value })),
		type: SettingsFieldType.SELECT
	});
	const promptFields = $derived<SettingsFieldConfig[]>([
		{
			help: 'Sent first in every chat. Off: only your instructions, and the tools’ rules while tools are on.',
			key: 'zincPromptOn',
			label: 'Use the system prompt',
			type: SettingsFieldType.CHECKBOX
		},
		...(settingsStore.config.zincPromptOn === false
			? []
			: [
					choice('zincPersonality', 'Personality', [
						['neutral', 'Neutral'],
						['friendly', 'Friendly'],
						['technical', 'Technical'],
						['professional', 'Professional'],
						['custom', 'Custom']
					]),
					...(settingsStore.config.zincPersonality === 'custom'
						? [{ key: 'zincPersonalityText', label: 'Your personality', placeholder: 'Dry and to the point; a little humour is fine.', type: SettingsFieldType.TEXTAREA }]
						: []),
					choice('zincVerbosity', 'Verbosity', [
						['concise', 'Concise'],
						['balanced', 'Balanced'],
						['detailed', 'Detailed']
					]),
					choice('zincThinking', 'Reasoning', [
						['off', 'Off'],
						['low', 'Low'],
						['high', 'High'],
						['xhigh', 'Extra High']
					]),
					{ help: 'Clear it to go back to the built-in text.', key: 'zincPrompt', label: 'Prompt', type: SettingsFieldType.TEXTAREA }
				]),
		{ ...INSTRUCTIONS[0], help: 'Added after the system prompt in every chat.' },
		{
			help: 'Also before the system messages of /v1/chat/completions requests.',
			key: 'zincPromptApi',
			label: 'For API clients too',
			type: SettingsFieldType.CHECKBOX
		}
	]);
	// ZInC: sent with each turn; empty leaves zn's default
	const SAMPLING: SettingsFieldConfig[] = [
		['temperature', 'Temperature', 'Randomness; 0 always picks the likeliest token.'],
		['top_p', 'Top P', 'Sample from the smallest set of tokens this likely in total.'],
		['top_k', 'Top K', 'Sample from this many likeliest tokens.'],
		['presence_penalty', 'Presence penalty', 'Penalise tokens already used once; 1.5 is Qwen\u2019s anti-repetition default (0 with tools). Empty: model default.'],
		['frequency_penalty', 'Frequency penalty', 'Penalise each reuse of a token. Empty: model default.'],
		['repetition_penalty', 'Repetition penalty', 'Multiplicative penalty for reused tokens; 1 turns it off. Empty: off.'],
		['max_tokens', 'Max reply tokens', 'Stop a reply at this length.']
	].map(([key, label, help]) => ({ help, key, label, placeholder: 'Default', type: SettingsFieldType.INPUT }));
	const API_KEY: SettingsFieldConfig[] = [
		{
			help: 'Not needed on this machine. Tailscale devices chat without it; history, settings and files need it.',
			key: SETTINGS_KEYS.API_KEY,
			label: 'API Key',
			type: SettingsFieldType.INPUT
		}
	];

	const sections = $derived<SettingsSection[]>([
		{ icon: Settings, slug: 'general', title: 'General' },
		...(conversationsStore.mode === 'full'
			? [
					{ icon: Server, slug: 'admin', title: 'Admin' as SettingsSectionTitle },
					{ icon: Plug, slug: 'mcp', title: 'MCP servers' as SettingsSectionTitle }
				]
			: [])
	]);
	const showMenu = $derived(sections.length > 1);

	$effect(() => {
		onMenuVisibilityChange?.(showMenu);
	});

	let activeSlug = $derived<string | undefined>(initialSection);
	let active = $derived(sections.find((s) => s.slug === activeSlug) ?? sections[0]);
	let contentEl = $state<HTMLDivElement>();

	function showSection(title: SettingsSectionTitle) {
		const found = sections.find((section) => section.title === title);
		if (found && found.slug !== active.slug) {
			activeSlug = found.slug;
			void tick().then(() => contentEl?.scrollIntoView({ block: 'start' }));
		}
		onSectionChange?.(title);
	}

	function handleConfigChange(key: string, value: string | boolean) {
		if (String(settingsStore.config[key] ?? '') === String(value)) return;
		settingsStore.updateConfig(key, value);
	}
</script>

<div in:fade={{ duration: FADE_MS }} class="mx-auto flex size-full flex-col">
	<div class="flex flex-1 flex-col md:flex-row">
		<div
			class="hidden shrink-0 overflow-clip transition-[width] duration-300 ease-out md:block {showMenu
				? 'w-68'
				: 'w-0'}"
		>
			<div
				class="h-full w-68 pr-4 transition-[opacity,visibility] duration-150 ease-out {showMenu
					? 'delay-150 opacity-100 duration-200'
					: 'invisible opacity-0'}"
			>
				<SettingsChatDesktopSidebar
					isActive={(section) => section.slug === active.slug}
					onSectionChange={showSection}
					{sections}
				/>
			</div>
		</div>

		{#if showMenu}
			<SettingsChatMobileHeader
				class={mobileHeaderClass}
				isActive={(section) => section.slug === active.slug}
				onSectionChange={showSection}
				{sections}
			/>
		{/if}

		<div bind:this={contentEl} class="mx-auto w-full min-w-0 max-w-2xl flex-1 px-4 md:px-0">
			{#if !showMenu}
				{@render title?.()}
			{/if}

			<div class="space-y-6 pt-6 md:pt-8">
				<div class="min-w-0 space-y-12">
					{#if active.slug === 'admin'}
						<ZincAdminSettings />
					{:else if active.slug === 'mcp'}
						<ZincMcpSettings />
					{:else}
						<SettingsGroup sub title="Display">
							<SettingsChatEssentials
								fields={DISPLAY}
								localConfig={settingsStore.config}
								onConfigChange={handleConfigChange}
								onThemeChange={(t) => settingsStore.updateTheme(t)}
							/>
							<ZincNotifySetting />
						</SettingsGroup>

						<SettingsGroup sub title={settingsStore.promptDefault ? 'System prompt' : 'System message'}>
							<SettingsChatEssentials
								fields={settingsStore.promptDefault ? promptFields : INSTRUCTIONS}
								localConfig={settingsStore.config}
								onConfigChange={handleConfigChange}
							/>
						</SettingsGroup>

						<SettingsGroup sub title="Sampling">
							<SettingsChatEssentials
								fields={SAMPLING}
								localConfig={settingsStore.config}
								onConfigChange={handleConfigChange}
							/>
						</SettingsGroup>

						<SettingsGroup sub title="Server">
							<SettingsChatEssentials
								fields={API_KEY}
								localConfig={settingsStore.config}
								onConfigChange={handleConfigChange}
							/>
						</SettingsGroup>

						{#if conversationsStore.mode === 'full'}
							<SettingsGroup title="Data">
								<SettingsChatImportExportTab />
							</SettingsGroup>
						{/if}
					{/if}
				</div>

				<div class="mt-8 border-t border-border/30 pt-6 pb-6">
					<p class="text-caption text-muted-foreground">
						The system prompt, instructions, thinking, tools and theme are kept in zn; the rest in this browser.
					</p>
				</div>
			</div>
		</div>
	</div>
</div>
