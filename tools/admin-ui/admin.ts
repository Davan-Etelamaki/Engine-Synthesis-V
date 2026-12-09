// ESV admin console client logic (TypeScript source).
// Compiled artifact is checked in at web/admin.js:
//   cd tools/admin-ui && ./build.sh
// Served by the engine itself at GET /admin + GET /admin/app.js (src/server/http.v).
// Talks only to same-origin engine endpoints: /admin/knobs, /admin/loop_count, /metrics.

type KnobVal = number | boolean | string;
type MetricMap = Record<string, number>;

interface Snapshot {
	epoch: number;
	port: number;
	served_name: string;
	[k: string]: KnobVal | undefined;
}

interface ApiError {
	message?: string;
	type?: string;
	code?: string;
}

const META_KEYS: Record<string, boolean> = {
	epoch: true, port: true, served_name: true, graph_buckets_empty: true,
};

const HOSTS: Array<[string, string, boolean]> = [
	['this engine', '', false],
	['ws :8888 (post-flip)', 'http://198.51.100.1:8888/admin', false],
	['sm89-host :8888', 'http://198.51.100.20:8888/admin', false],
	['jetson :8010 (foreign)', '', true], // llama.cpp host: never admin-writable from here
];

const JETSON_URL = 'http://198.51.100.30:8010/';

const INT_KNOBS = ['max_batch_size', 'contexts', 'max_seq_len', 'chunk_size', 'shared_chunk_size',
	'draft_tokens', 'hybrid_tokens', 'min_gs_draft_len', 'replay_max_tokens', 'replay_gate_rounds',
	'replay_batch_cap', 'replay_ramp_cap', 'moe_conf_topk', 'loop_passes', 'sealkv_tail_pages'];
const FLOAT_KNOBS = ['moe_conf_thresh'];

// Truthful unit/domain hints only where the engine contract is known; unknown knobs get no hint.
const KNOB_HINT: Record<string, string> = {
	max_batch_size: 'rows', contexts: 'slots', max_seq_len: 'tokens',
	chunk_size: 'tokens', shared_chunk_size: 'tokens', draft_tokens: 'spec tokens',
	hybrid_tokens: 'tokens', min_gs_draft_len: 'tokens', replay_max_tokens: 'tokens',
	replay_gate_rounds: 'rounds', replay_batch_cap: 'rows', replay_ramp_cap: 'tokens/step',
	moe_conf_topk: 'experts', moe_conf_thresh: 'prob 0..1', loop_passes: 'iterations',
	sealkv_tail_pages: 'pages',
};

function el<T extends HTMLElement>(id: string): T {
	return document.getElementById(id) as T;
}

function apiKey(): string {
	return localStorage.getItem === undefined ? '' : (localStorage.getItem('esv_key') || '');
}

async function reqRaw(path: string, method: string, body?: string): Promise<Response> {
	const headers: Record<string, string> = {};
	const k = apiKey();
	if (k.length > 0) {
		headers['Authorization'] = 'Bearer ' + k;
	}
	if (body !== undefined) {
		headers['Content-Type'] = 'application/json';
	}
	return fetch(path, { method, headers, body });
}

// Errors thrown by reqJson carry the HTTP status so callers can distinguish
// 401 (bad/missing key) from 404/405 (surface absent — foreign or pre-flip host).
async function reqJson<T>(path: string, method: string, body?: string): Promise<T> {
	const r = await reqRaw(path, method, body);
	const txt = await r.text();
	if (!r.ok) {
		const err = new Error(path + ' -> HTTP ' + r.status + ': ' + txt.slice(0, 200));
		(err as Error & { status?: number }).status = r.status;
		throw err;
	}
	return JSON.parse(txt) as T;
}

// ---------- diagnostics ring ----------

function logLine(msg: string): void {
	const ring = el<HTMLDivElement>('ring');
	const stamp = new Date().toISOString().slice(11, 19);
	const div = document.createElement('div');
	div.textContent = stamp + '  ' + msg;
	ring.prepend(div);
	while (ring.children.length > 12) {
		ring.removeChild(ring.lastChild as Node);
	}
}

// ---------- knobs pane ----------

let loadedVals: Record<string, KnobVal> = {};
let surfaceDown = false;

function setSurfaceDown(reason: string): void {
	surfaceDown = true;
	el<HTMLDivElement>('knob_err').textContent = reason;
	el<HTMLDivElement>('knob_err').style.display = 'block';
	(el<HTMLButtonElement>('apply')).disabled = true;
	el<HTMLButtonElement>('loop_set').disabled = true;
	el<HTMLButtonElement>('reload_knobs').disabled = false; // retry is always allowed
	el<HTMLDivElement>('knobs').textContent = 'settings unavailable — will retry on Reload';
}

function currentVal(input: HTMLInputElement): KnobVal {
	if (input.type === 'checkbox') {
		return input.checked;
	}
	const raw = input.value;
	const num = Number(raw);
	return raw !== '' && !Number.isNaN(num) ? num : raw;
}

function normLoaded(v: KnobVal | undefined): string {
	if (typeof v === 'boolean') {
		return v ? 'true' : 'false';
	}
	return String(v ?? '');
}

function inputDirty(input: HTMLInputElement): boolean {
	const knob = input.dataset['knob'] as string;
	const cur = currentVal(input);
	const curS = typeof cur === 'boolean' ? (cur ? 'true' : 'false') : String(cur);
	const numCur = typeof cur === 'number' ? cur : Number(curS);
	const numOld = Number(normLoaded(loadedVals[knob]));
	if (!Number.isNaN(numCur) && !Number.isNaN(numOld) && normLoaded(loadedVals[knob]) !== '') {
		return numCur !== numOld;
	}
	return curS !== normLoaded(loadedVals[knob]);
}

function refreshDirtyState(): void {
	let changed = 0;
	document.querySelectorAll<HTMLInputElement>('#knobs input[data-knob]').forEach((i) => {
		const row = i.closest('.krow') as HTMLElement | null;
		const dirty = inputDirty(i);
		if (row !== null) {
			row.classList.toggle('dirty', dirty);
		}
		if (dirty) {
			changed++;
		}
	});
	const btn = el<HTMLButtonElement>('apply');
	btn.disabled = surfaceDown || changed === 0;
	btn.textContent = changed > 0 ? 'Apply (' + changed + ') pending' : 'Apply changes';
}

function inputFor(knob: string, val: KnobVal | undefined): HTMLElement {
	if (INT_KNOBS.indexOf(knob) >= 0) {
		const i = document.createElement('input');
		i.type = 'number';
		i.min = '0';
		i.value = String(val ?? 0);
		i.dataset['knob'] = knob;
		return i;
	}
	if (FLOAT_KNOBS.indexOf(knob) >= 0) {
		const i = document.createElement('input');
		i.type = 'number';
		i.step = '0.001';
		i.min = '0';
		i.max = '1';
		i.value = String(val ?? 0);
		i.dataset['knob'] = knob;
		return i;
	}
	if (typeof val === 'boolean') {
		const i = document.createElement('input');
		i.type = 'checkbox';
		i.checked = val;
		i.dataset['knob'] = knob;
		return i;
	}
	const i = document.createElement('input');
	i.type = 'text';
	i.value = String(val ?? '');
	i.dataset['knob'] = knob;
	return i;
}

async function loadKnobs(): Promise<void> {
	try {
		const snap = await reqJson<Snapshot>('/admin/knobs', 'GET');
		surfaceDown = false;
		el<HTMLDivElement>('knob_err').style.display = 'none';
		el<HTMLButtonElement>('loop_set').disabled = false;
		el<HTMLSpanElement>('epoch').textContent = String(snap.epoch);
		whoLabel = snap.served_name + ' :' + snap.port + ' @ ' + location.host;
		el<HTMLSpanElement>('who').textContent = whoLabel + (lastIdle ? ' (idle)' : '');
		const grid = el<HTMLDivElement>('knobs');
		grid.textContent = '';
		loadedVals = {};
		const keys = Object.keys(snap).filter((k) => !META_KEYS[k] && k !== 'epoch'
			&& k !== 'port' && k !== 'served_name').sort();
		for (const key of keys) {
			loadedVals[key] = snap[key] as KnobVal;
			const row = document.createElement('label');
			row.className = 'krow';
			const nameCell = document.createElement('span');
			const name = document.createElement('span');
			name.textContent = key;
			nameCell.appendChild(name);
			const hint = KNOB_HINT[key] !== undefined ? KNOB_HINT[key]
				: (typeof snap[key] === 'boolean' ? 'flag' : '');
			if (hint.length > 0) {
				const meta = document.createElement('span');
				meta.className = 'kmeta';
				meta.textContent = ' ' + hint;
				nameCell.appendChild(meta);
			}
			const err = document.createElement('span');
			err.className = 'kerr';
			err.style.display = 'none';
			err.dataset['errfor'] = key;
			nameCell.appendChild(err);
			const ctl = inputFor(key, snap[key]);
			ctl.addEventListener('input', () => {
				clearKnobErrors();
				refreshDirtyState();
			});
			ctl.addEventListener('change', () => {
				refreshDirtyState();
			});
			row.appendChild(nameCell);
			row.appendChild(ctl);
			grid.appendChild(row);
		}
		el<HTMLInputElement>('loop_n').value = String(snap['loop_passes'] ?? 1);
		refreshDirtyState();
	} catch (e) {
		const status = (e as Error & { status?: number }).status;
		let reason = 'knobs: ' + String(e);
		if (status === 401) {
			reason = 'API key missing or wrong (401) — enter it in the header field above, then Reload.';
		} else if (status === 404 || status === 405 || status === undefined) {
			reason = 'this host has no /admin/knobs surface — foreign engine or pre-flip build '
				+ '(HTTP ' + String(status) + '). Settings disabled; stats keep polling.';
		}
		setSurfaceDown(reason);
		logLine(reason);
	}
}

function clearKnobErrors(): void {
	document.querySelectorAll<HTMLElement>('.kerr').forEach((s) => {
		s.style.display = 'none';
	});
	el<HTMLDivElement>('knob_err').style.display = 'none';
}

// Extract the offending knob name from the engine's rejection message, e.g.
// {"error":{"message":"invalid integer for chunk_size: banana","code":"invalid_knob"}}
function attributeKnob(message: string): string {
	// Nit (d): anchored patterns for the exact shapes apply_knob_locked emits, then
	// a longest-known-name fallback so 'shared_chunk_size' can never be stolen by
	// the 'chunk_size' substring (old scan returned the first key in load order).
	let m = /(?:invalid (?:integer|float) for|unknown knob:|requires restart:) ([a-z0-9_]+)/i.exec(message);
	if (m === null) {
		m = /^([a-z0-9_]+) out of range/i.exec(message);
	}
	if (m !== null && loadedVals[m[1]] !== undefined) {
		return m[1];
	}
	let best = '';
	for (const key in loadedVals) {
		if (key.length > best.length && message.indexOf(key) >= 0) {
			best = key;
		}
	}
	return best;
}

async function applyKnobs(): Promise<void> {
	if (surfaceDown) {
		return; // never write to a host without the admin surface
	}
	const updates: Record<string, KnobVal> = {};
	document.querySelectorAll<HTMLInputElement>('#knobs input[data-knob]').forEach((i) => {
		if (inputDirty(i)) {
			updates[i.dataset['knob'] as string] = currentVal(i);
		}
	});
	clearKnobErrors();
	if (Object.keys(updates).length === 0) {
		return;
	}
	let r: Response;
	let txt = '';
	try {
		r = await reqRaw('/admin/knobs', 'POST', JSON.stringify(updates));
		txt = await r.text();
	} catch (e) {
		logLine('knobs POST unreachable: ' + String(e));
		return;
	}
	if (!r.ok) {
		// Inline rejection beside the offending knob; typed values are preserved
		// (no reload on failure — no optimistic flash).
		let msg = txt.slice(0, 300);
		try {
			const body = JSON.parse(txt) as { error?: ApiError };
			if (body.error !== undefined && body.error.message !== undefined) {
				msg = body.error.message + (body.error.code !== undefined
					? ' [' + body.error.code + ']' : '');
			}
		} catch (_e) { /* keep raw text */ }
		const knob = attributeKnob(msg);
		if (knob.length > 0) {
			const span = document.querySelector<HTMLElement>('.kerr[data-errfor="' + knob + '"]');
			if (span !== null) {
				span.textContent = ' ← ' + msg;
				span.style.display = 'inline';
			}
		} else {
			const banner = el<HTMLDivElement>('knob_err');
			banner.textContent = 'apply rejected: ' + msg;
			banner.style.display = 'block';
		}
		logLine('rejected ' + r.status + ': ' + msg);
		return;
	}
	logLine('knobs applied: ' + Object.keys(updates).join(',') + ' → ' + txt.slice(0, 120));
	await loadKnobs(); // honest re-read of live truth, not intent
}

async function setLoop(): Promise<void> {
	if (surfaceDown) {
		return;
	}
	const n = el<HTMLInputElement>('loop_n').value;
	try {
		const r = await reqJson<{ ok: boolean; loop_passes: number; epoch: number }>(
			'/admin/loop_count', 'POST', JSON.stringify({ loop_count: Number(n) }));
		logLine('loop_passes = ' + r.loop_passes + ', epoch -> ' + r.epoch);
		el<HTMLSpanElement>('epoch').textContent = String(r.epoch);
	} catch (e) {
		logLine('loop_count POST failed: ' + String(e));
	}
}

// ---------- metrics pane ----------

const NUM_RE = /^(?:NaN|[+-]?Inf(?:inity)?|[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)$/;

function parseMetrics(text: string): MetricMap {
	const out: MetricMap = {};
	for (const line of text.split('\n')) {
		if (line.length === 0 || line.charAt(0) === '#') {
			continue;
		}
		const parts = line.trim().split(/\s+/);
		if (parts.length >= 2 && NUM_RE.test(parts[1])) {
			out[parts[0]] = Number(parts[1]);
		}
	}
	return out;
}

function fmtNum(n: number): string {
	if (!Number.isFinite(n)) {
		return String(n);
	}
	if (Math.abs(n) >= 1e6) {
		return n.toExponential(3);
	}
	return Number.isInteger(n) ? String(n) : n.toFixed(4);
}

// ---------- module state ----------
let lastTs: number = 0;
let lastMetrics: Record<string, number> | null = null;
let timer: number = 0;
let POLL_MS: number = 2000;
let lastOkAt: number = 0;     // ms since epoch of last successful /metrics
let downSince: number = 0;    // ms since epoch when /metrics last started failing
let paused: boolean = false;  // interval selector is 'off' — staleness aging must not nag
let lastIdle: boolean = false;
let whoLabel: string = 'connecting…'; // base host label; visible idle marker appends at render

function showPollStatus(): void {
	const span = el<HTMLSpanElement>('last_poll');
	if (paused) {
		// Nit (a): intentional pause is not staleness — hold the last data honestly.
		span.textContent = 'polling paused — holding last data';
		span.className = '';
		return;
	}
	if (lastOkAt === 0) {
		span.textContent = downSince > 0 ? 'endpoint down (' + String(downNote) + ')'
			: 'no successful poll yet';
		span.className = 'stale_bad';
		return;
	}
	const ago = Math.round((Date.now() - lastOkAt) / 1000);
	span.textContent = 'last successful poll ' + ago + ' s ago'
		+ (ago > 3 * (POLL_MS / 1000) ? ' — STALE' : '');
	span.className = ago > 3 * (POLL_MS / 1000) ? 'stale_amber' : '';
}

let downNote = 'never reachable';

async function pollMetrics(): Promise<void> {
	try {
		const r = await reqRaw('/metrics', 'GET');
		if (!r.ok) {
			if (downSince === 0) {
				downNote = 'HTTP ' + r.status;
			}
			downSince = downSince === 0 ? Date.now() : downSince;
			el<HTMLDivElement>('stat_fail').style.display = 'block';
			el<HTMLDivElement>('stat_fail').textContent =
				'metrics endpoint down or rejecting: HTTP ' + r.status + ' (last good data kept below)';
			showPollStatus();
			logLine('metrics HTTP ' + r.status);
			return;
		}
		const now = Date.now();
		const cur = parseMetrics(await r.text());
		const dt = lastTs > 0 ? Math.max((now - lastTs) / 1000, 0.001) : 0;
		const tbody = el<HTMLTableSectionElement>('stats');
		tbody.textContent = '';
		const names = Object.keys(cur).sort();
		let activity = 0;
		for (const name of names) {
			const val = cur[name];
			const prev = lastMetrics !== null && lastMetrics[name] !== undefined ? lastMetrics[name] : NaN;
			const delta = Number.isFinite(prev) ? val - prev : NaN;
			if (Number.isFinite(delta)) {
				activity += Math.abs(delta);
			}
			const rate = Number.isFinite(delta) && dt > 0 ? delta / dt : NaN;
			const tr = document.createElement('tr');
			const c1 = document.createElement('td');
			c1.textContent = name;
			const c2 = document.createElement('td');
			c2.textContent = fmtNum(val);
			if (!Number.isFinite(val)) {
				c2.className = 'bad';
			}
			const c3 = document.createElement('td');
			c3.textContent = Number.isFinite(rate) ? fmtNum(rate) + ' /s' : '';
			tr.appendChild(c1);
			tr.appendChild(c2);
			tr.appendChild(c3);
			tbody.appendChild(tr);
		}
		lastOkAt = now;
		downSince = 0;
		showPollStatus();
		el<HTMLDivElement>('stat_fail').style.display = 'none';
		lastMetrics = cur;
		lastTs = now;
		// Nit (e): endpoint-alive-but-idle stays distinct from endpoint-down, and the
		// idle state is now VISIBLE next to the host label, not tooltip-only.
		const idle = lastTs > 0 && activity === 0 && names.length > 0;
		lastIdle = idle;
		const who = el<HTMLSpanElement>('who');
		who.textContent = whoLabel + (idle ? ' (idle)' : '');
		who.title = idle ? 'engine idle at last poll' : 'engine active';
		if (names.length === 0) {
			logLine('metrics: 0 series parsed');
		}
	} catch (e) {
		if (downSince === 0) {
			downNote = String(e);
		}
		downSince = downSince === 0 ? Date.now() : downSince;
		showPollStatus();
		el<HTMLDivElement>('stat_fail').style.display = 'block';
		el<HTMLDivElement>('stat_fail').textContent =
			'metrics endpoint unreachable: ' + String(e) + ' (last good data kept below)';
		logLine('metrics: ' + String(e));
	}
}

function reschedule(): void {
	if (timer !== 0) {
		clearInterval(timer);
		timer = 0;
	}
	const sel = el<HTMLSelectElement>('interval').value;
	paused = sel === 'off';
	if (!paused) {
		POLL_MS = Number(sel);
		timer = setInterval(pollMetrics, POLL_MS);
	}
	showPollStatus(); // reflect pause/unpause immediately
}

// ---------- boot ----------

function wire(): void {
	const keyInput = el<HTMLInputElement>('apikey');
	keyInput.value = apiKey();
	keyInput.addEventListener('change', () => {
		localStorage.setItem('esv_key', keyInput.value.trim());
		loadKnobs();
		pollMetrics();
	});
	el<HTMLButtonElement>('reload_knobs').addEventListener('click', loadKnobs);
	(el<HTMLButtonElement>('apply')).addEventListener('click', applyKnobs);
	el<HTMLButtonElement>('loop_set').addEventListener('click', setLoop);
	el<HTMLSelectElement>('interval').addEventListener('change', reschedule);
	const jump = el<HTMLSelectElement>('hostjump');
	for (const [label, href, foreign] of HOSTS) {
		const o = document.createElement('option');
		o.textContent = label;
		o.value = foreign ? '@foreign' : href;
		jump.appendChild(o);
	}
	jump.addEventListener('change', () => {
		if (jump.value === '@foreign') {
			// llama.cpp host: foreign, no admin surface — render honestly, never write.
			jump.value = '';
			logLine('jetson :8010 is a foreign (llama.cpp) host — no /admin or /metrics here;'
				+ ' its own status page opened in a new tab, zero writes sent.');
			window.open(JETSON_URL, '_blank');
			return;
		}
		if (jump.value.length > 0) {
			location.href = jump.value;
		}
	});
	setInterval(showPollStatus, 1000); // staleness aging
	reschedule();
}

document.addEventListener('DOMContentLoaded', () => {
	wire();
	loadKnobs();
	pollMetrics();
});
