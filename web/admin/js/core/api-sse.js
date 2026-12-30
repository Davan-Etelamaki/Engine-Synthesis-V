import { state } from '../store/state.js';
import { loadModels, pollAll } from '../tabs/metrics-telemetry.js';
import { loadKnobs } from '../tabs/settings-knobs.js';
import { requestTraceTmRefresh } from '../tabs/trace-treemap.js';

// ESV admin console client logic (ES modules under web/admin/js/, embedded by tools/admin-ui/gen_assets.sh).
// Served by the engine at GET /admin + GET /admin/assets/* (compat shim at GET /admin/app.js) via src/server/router_dispatch.v.
// Talks only to same-origin engine endpoints: /admin/knobs, /admin/loop_count,
// /admin/reallocate, /admin/benchmark, /v1/status, /v1/models, /v1/chat/completions, /metrics.
export const CHATS_STORAGE_KEY = 'esv_chats_v1';
export const BENCH_DVR_KEY = 'esv_bench_dvr_v1';
export const LAYOUT_MODE_STORAGE_KEY = 'esv_layout_mode';
export const BENCH_DVR_MAX = 16;
export const MAX_IMAGE_EDGE = 1280;
export const DOC_EXT_RE = /\.(txt|md|json|csv|v|rs|ts|js|py|c|cu|h|sh|yml|yaml|toml|html|css)$/i;
export const META_KEYS = {
    epoch: true,
    graph_buckets_empty: true,
    descriptors: true,
};
export const DEFAULT_HOSTS = [
    ['this engine', ''],
];
export const CLUSTER_HOSTS_STORAGE_KEY = 'esv_cluster_hosts_v1';
export const STAGE_DEFS = [
    ['ple_ms', 'PLE Embed', '#38bdf8'],
    ['gr_mix_ms', 'GR Mix', '#818cf8'],
    ['gdn_proj_ms', 'GDN Proj', '#a78bfa'],
    ['gdn_recur_ms', 'GDN Recur', '#c084fc'],
    ['qsa_proj_ms', 'QSA Proj', '#2dd4bf'],
    ['qsa_attn_ms', 'QSA Attn', '#14b8a6'],
    ['moe_route_ms', 'MoE Route', '#fbbf24'],
    ['moe_experts_ms', 'MoE Experts', '#f59e0b'],
    ['shared_expert_ms', 'Shared Expert', '#fb923c'],
    ['lm_head_sample_ms', 'LM Head + Sample', '#f43f5e'],
];
export const SPARK_MAX_SAMPLES = 60;
export function el(id) {
    return document.getElementById(id);
}
export function readStoredKey() {
    try {
        return sessionStorage.getItem('esv_key') || '';
    }
    catch (_e) {
        return '';
    }
}
export function writeStoredKey(val) {
    try {
        if (val.length === 0) {
            sessionStorage.removeItem('esv_key');
        }
        else {
            sessionStorage.setItem('esv_key', val);
        }
    }
    catch (_e) {
        // storage blocked (private mode / sandbox)
    }
}
export function apiKey() {
    const inp = document.getElementById('apikey');
    if (inp !== null && inp.value.trim().length > 0) {
        return inp.value.trim();
    }
    return readStoredKey();
}
function createLinkedAbortTimeout(signal, timeoutMs) {
    const ctrl = new AbortController();
    let onCallerAbort = null;
    let timerId = 0;
    let cleaned = false;
    const cleanup = () => {
        if (cleaned)
            return;
        cleaned = true;
        if (timerId !== 0) {
            clearTimeout(timerId);
            timerId = 0;
        }
        if (signal && onCallerAbort && typeof signal.removeEventListener === 'function') {
            signal.removeEventListener('abort', onCallerAbort);
            onCallerAbort = null;
        }
    };
    const abortCtrl = (reason) => {
        if (ctrl.signal && ctrl.signal.aborted)
            return;
        try { ctrl.abort(reason); } catch (_e) { try { ctrl.abort(); } catch (_e2) { } }
    };
    try {
        if (signal) {
            if (signal.aborted) {
                abortCtrl(signal.reason);
                return { signal: ctrl.signal, cleanup };
            }
            if (typeof signal.addEventListener === 'function') {
                onCallerAbort = () => {
                    abortCtrl(signal.reason);
                };
                signal.addEventListener('abort', onCallerAbort, { once: true });
            }
        }
        timerId = setTimeout(() => {
            abortCtrl();
        }, timeoutMs);
        return { signal: ctrl.signal, cleanup };
    }
    catch (err) {
        cleanup();
        throw err;
    }
}
export async function reqRaw(path, method, body, signal, timeoutMs) {
    const headers = {};
    const k = apiKey();
    if (k.length > 0) {
        headers['Authorization'] = 'Bearer ' + k;
    }
    if (body !== undefined) {
        headers['Content-Type'] = 'application/json';
    }
    const upperMethod = String(method || 'GET').toUpperCase();
    if (upperMethod === 'POST' || upperMethod === 'PUT' || upperMethod === 'PATCH' || upperMethod === 'DELETE') {
        headers['X-ESV-Write'] = '1';
    }
    const canAbort = typeof AbortController === 'function' && typeof setTimeout === 'function';
    // Default 8000ms GET/HEAD timeout bounds response headers only; body readers like SSE pass their own signal.
    const defaultTimeoutMs = (!signal && (upperMethod === 'GET' || upperMethod === 'HEAD')) ? 8000 : 0;
    const effTimeoutMs = (timeoutMs !== undefined && Number.isFinite(timeoutMs)) ? timeoutMs : defaultTimeoutMs;
    if (!canAbort || !(effTimeoutMs > 0)) {
        return fetch(path, { method, headers, body, signal });
    }
    const linked = createLinkedAbortTimeout(signal, effTimeoutMs);
    try {
        return await fetch(path, { method, headers, body, signal: linked.signal });
    }
    finally {
        linked.cleanup();
    }
}
export async function reqJson(path, method, body, signal, timeoutMs) {
    const upperMethod = String(method || 'GET').toUpperCase();
    const canAbort = typeof AbortController === 'function' && typeof setTimeout === 'function';
    const defaultTimeoutMs = (!signal && (upperMethod === 'GET' || upperMethod === 'HEAD')) ? 8000 : 0;
    const effTimeoutMs = (timeoutMs !== undefined && Number.isFinite(timeoutMs)) ? timeoutMs : defaultTimeoutMs;
    let r;
    let txt;
    if (!canAbort || !(effTimeoutMs > 0)) {
        r = await reqRaw(path, method, body, signal, 0);
        txt = await r.text();
    }
    else {
        const linked = createLinkedAbortTimeout(signal, effTimeoutMs);
        try {
            r = await reqRaw(path, method, body, linked.signal, 0);
            txt = await r.text();
        }
        finally {
            linked.cleanup();
        }
    }
    if (!r.ok) {
        let detail = txt;
        try {
            const j = JSON.parse(txt);
            if (j && j.error && typeof j.error.message === 'string') {
                detail = (j.error.code ? '[' + j.error.code + '] ' : '') + j.error.message;
            }
        }
        catch (_e) { }
        const err = new Error(path + ' -> HTTP ' + r.status + ': ' + detail.slice(0, 1000));
        err.status = r.status;
        throw err;
    }
    return JSON.parse(txt);
}
// ---------- diagnostics ring ----------
export function logLine(msg) {
    const ring = el('ring');
    const stamp = new Date().toISOString().slice(11, 19);
    const div = document.createElement('div');
    div.textContent = stamp + '  ' + msg;
    ring.prepend(div);
    while (ring.children.length > 48) {
        ring.removeChild(ring.lastChild);
    }
}
// ---------- formatting helpers ----------
export function fmtNum(n) {
    if (!Number.isFinite(n)) {
        return String(n);
    }
    if (Math.abs(n) >= 1e6) {
        return n.toExponential(3);
    }
    return Number.isInteger(n) ? String(n) : n.toFixed(4);
}
export function fmtCompact(n) {
    if (!Number.isFinite(n)) {
        return '–';
    }
    const abs = Math.abs(n);
    if (abs >= 1e6) {
        return (n / 1e6).toFixed(2) + 'M';
    }
    if (abs >= 1e3) {
        return (n / 1e3).toFixed(1) + 'k';
    }
    return Number.isInteger(n) ? String(n) : n.toFixed(1);
}
export function fmtCtx(tokens) {
    if (!Number.isFinite(tokens) || tokens <= 0) {
        return '';
    }
    if (tokens >= 1024 && tokens % 1024 === 0) {
        return String(tokens / 1024) + 'k ctx';
    }
    return fmtCompact(tokens) + ' ctx';
}
export function fmtBytesExact(bytes) {
    if (bytes === null || bytes === undefined) {
        return 'n/a';
    }
    const n = Number(bytes);
    if (!Number.isFinite(n) || n < 0) {
        return 'n/a';
    }
    if (n >= 1073741824) {
        return (n / 1073741824).toFixed(2) + ' GiB';
    }
    if (n >= 1048576) {
        return (n / 1048576).toFixed(1) + ' MiB';
    }
    if (n >= 1024) {
        return (n / 1024).toFixed(1) + ' KiB';
    }
    return String(Math.round(n)) + ' B';
}
export function clampPct(val) {
    if (!Number.isFinite(val) || val < 0) {
        return 0;
    }
    return val > 100 ? 100 : val;
}
export function isNearBottom(node, thresholdPx) {
    if (!node) {
        return false;
    }
    const tol = thresholdPx === undefined ? 64 : thresholdPx;
    return (node.scrollHeight - node.scrollTop - node.clientHeight) <= tol;
}
export const ESV_SSE_MAX_ATTEMPTS = 8;
export const ESV_SSE_BASE_BACKOFF_MS = 1000;
export const ESV_SSE_MAX_BACKOFF_MS = 30000;
export const ESV_SSE_SNAPSHOT_INTERVAL_MS = 10000;
export const ESV_POLL_MAX_BACKOFF_MS = 30000;
export const ESV_SSE_SETTLE_MS = 400;
export const ESV_SSE_MAX_SETTLE_MS = 1600;
export const ESV_SSE_KEEPALIVE_MS = 25000;
export const esvSseState = {
    connected: false,
    persistentStream: false,
    usingFallback: false,
    attempts: 0,
    lastEventId: 0,
    lastEpoch: -1,
    abortCtrl: null,
    reconnectTimer: 0,
    edgeTimer: 0,
    edgeFirstQueuedAt: 0,
    edgeTopics: Object.create(null),
    keepaliveTimer: 0,
    lastKeepaliveAt: 0,
    sawHello: false,
    pollErrBackoffMs: 0,
    pollNextAllowedAt: 0,
};
export function esvRecordPollSuccess() {
    esvSseState.pollErrBackoffMs = 0;
    esvSseState.pollNextAllowedAt = 0;
}
export function esvRecordPollError(basePollMs) {
    const base = Math.max(1000, Number(basePollMs) || 2000);
    const prev = (Number.isFinite(esvSseState.pollErrBackoffMs) && esvSseState.pollErrBackoffMs > 0)
        ? esvSseState.pollErrBackoffMs
        : 0;
    const next = Math.min(ESV_POLL_MAX_BACKOFF_MS, prev > 0 ? prev * 2 : base * 2);
    esvSseState.pollErrBackoffMs = next;
    esvSseState.pollNextAllowedAt = Date.now() + next;
    return next;
}
export function esvRecordHealthMeta(data) {
    if (data === null || typeof data !== 'object') {
        return false;
    }
    const enabled = (data.image_engine !== null && typeof data.image_engine === 'object' && data.image_engine.enabled === true)
        || (Array.isArray(data.capabilities) && data.capabilities.indexOf('image_gen') >= 0);
    state.imageEngineEnabled = enabled;
    return enabled;
}
export function esvIsSurfaceVisible(node) {
    if (typeof document !== 'undefined' && document.hidden) {
        return false;
    }
    if (!node || node.isConnected === false) {
        return false;
    }
    let cur = node;
    while (cur) {
        if (cur.hidden === true) {
            return false;
        }
        if (cur.style && cur.style.display === 'none') {
            return false;
        }
        if (cur.classList && typeof cur.classList.contains === 'function' && cur.classList.contains('tab-panel') && !cur.classList.contains('active')) {
            return false;
        }
        cur = cur.parentElement || cur.parentNode || null;
    }
    return true;
}
export function esvFlushEdgeRefresh() {
    if (esvSseState.edgeTimer !== 0) {
        clearTimeout(esvSseState.edgeTimer);
        esvSseState.edgeTimer = 0;
    }
    esvSseState.edgeFirstQueuedAt = 0;
    const topics = Object.keys(esvSseState.edgeTopics || {});
    esvSseState.edgeTopics = Object.create(null);
    if (topics.length === 0 || (typeof document !== 'undefined' && document.hidden) || state.paused) {
        return { flushed: 0, topics: [] };
    }
    let needPoll = false;
    let needTrace = false;
    let needIndex = false;
    for (let i = 0; i < topics.length; i++) {
        const t = topics[i];
        if (t === 'trace')
            needTrace = true;
        else if (t === 'index')
            needIndex = true;
        else
            needPoll = true;
    }
    if (needTrace) {
        const autoCb = document.getElementById('trace_tm_autopoll');
        const tracePanel = document.getElementById('trace_tm_panel');
        if (autoCb && autoCb.checked && esvIsSurfaceVisible(tracePanel)) {
            requestTraceTmRefresh();
        }
    }
    if (needIndex) {
        void loadModels();
        void loadKnobs();
    }
    if (needPoll) {
        const activeSurface = (typeof document.querySelector === 'function')
            ? document.querySelector('.tab-panel.active')
            : undefined;
        if ((activeSurface === undefined || esvIsSurfaceVisible(activeSurface))
            && !(esvSseState.pollNextAllowedAt > 0 && Date.now() < esvSseState.pollNextAllowedAt)) {
            void pollAll();
        }
    }
    return { flushed: topics.length, topics, needPoll, needTrace, needIndex };
}
export function esvScheduleEdgeRefresh(topic, delayMs) {
    const key = String(topic || 'status');
    if (!esvSseState.edgeTopics) {
        esvSseState.edgeTopics = Object.create(null);
    }
    const nowMs = Date.now();
    if (!esvSseState.edgeFirstQueuedAt) {
        esvSseState.edgeFirstQueuedAt = nowMs;
    }
    esvSseState.edgeTopics[key] = true;
    if (esvSseState.edgeTimer !== 0) {
        clearTimeout(esvSseState.edgeTimer);
        esvSseState.edgeTimer = 0;
    }
    const baseWait = (delayMs !== undefined && Number.isFinite(delayMs) && delayMs >= 0) ? delayMs : ESV_SSE_SETTLE_MS;
    const elapsed = Math.max(0, nowMs - esvSseState.edgeFirstQueuedAt);
    const remaining = Math.max(0, ESV_SSE_MAX_SETTLE_MS - elapsed);
    if (remaining === 0) {
        esvFlushEdgeRefresh();
        return;
    }
    const waitMs = Math.min(baseWait, remaining);
    esvSseState.edgeTimer = setTimeout(() => {
        esvFlushEdgeRefresh();
    }, waitMs);
}
export function esvSyncKeepaliveTimer() {
    if (esvSseState.keepaliveTimer !== 0) {
        clearInterval(esvSseState.keepaliveTimer);
        esvSseState.keepaliveTimer = 0;
    }
    if (esvSseState.connected && esvSseState.persistentStream && !state.paused && !(typeof document !== 'undefined' && document.hidden)) {
        esvSseState.keepaliveTimer = setInterval(() => {
            if (state.paused || (typeof document !== 'undefined' && document.hidden) || !esvSseState.connected || !esvSseState.persistentStream) {
                esvSyncKeepaliveTimer();
                return;
            }
            const activeSurface = (typeof document.querySelector === 'function')
                ? document.querySelector('.tab-panel.active')
                : undefined;
            if (activeSurface !== undefined && !esvIsSurfaceVisible(activeSurface)) {
                return;
            }
            esvSseState.lastKeepaliveAt = Date.now();
        }, ESV_SSE_KEEPALIVE_MS);
    }
}
export function esvShouldRunPeriodicPoll(state, isPaused, isHidden) {
    if (isPaused || isHidden) {
        return false;
    }
    return !(state && state.connected && state.persistentStream);
}
export function esvComputeSseBackoffMs(attemptIdx, randVal) {
    const exp = Math.min(ESV_SSE_MAX_BACKOFF_MS, ESV_SSE_BASE_BACKOFF_MS * Math.pow(2, Math.max(0, attemptIdx)));
    const r = (randVal !== undefined && Number.isFinite(randVal)) ? Math.max(0, Math.min(1, randVal)) : Math.random();
    const jitter = Math.floor(exp * 0.25 * r);
    return Math.min(ESV_SSE_MAX_BACKOFF_MS, exp + jitter);
}
export function esvBuildSseHeaders(keyVal, lastEventId) {
    const headers = { 'Accept': 'text/event-stream' };
    if (keyVal && String(keyVal).trim().length > 0) {
        headers['Authorization'] = 'Bearer ' + String(keyVal).trim();
    }
    if (Number.isFinite(Number(lastEventId)) && Number(lastEventId) > 0) {
        headers['Last-Event-ID'] = String(Math.floor(Number(lastEventId)));
    }
    return headers;
}
export function esvParseSseChunk(buffer, onEvent) {
    const normalized = String(buffer || '').replace(/\r\n/g, '\n');
    const parts = normalized.split('\n\n');
    const rest = parts.pop() || '';
    for (let i = 0; i < parts.length; i++) {
        const block = parts[i];
        if (!block)
            continue;
        let evId = -1;
        let evName = 'message';
        const dataLines = [];
        const lines = block.split('\n');
        for (let j = 0; j < lines.length; j++) {
            const line = lines[j];
            if (!line || line.charAt(0) === ':')
                continue;
            const colon = line.indexOf(':');
            const field = colon >= 0 ? line.slice(0, colon) : line;
            let val = colon >= 0 ? line.slice(colon + 1) : '';
            if (val.charAt(0) === ' ')
                val = val.slice(1);
            if (field === 'id') {
                const parsedId = Number(val);
                if (Number.isFinite(parsedId) && parsedId >= 0)
                    evId = Math.floor(parsedId);
            }
            else if (field === 'event') {
                evName = val || 'message';
            }
            else if (field === 'data') {
                dataLines.push(val);
            }
        }
        if (dataLines.length > 0) {
            onEvent({ id: evId, event: evName, data: dataLines.join('\n') });
        }
    }
    return rest;
}
export function esvSyncFallbackPoller() {
    state.pollGen = (state.pollGen || 0) + 1;
    const myGen = state.pollGen;
    if (state.timer !== 0) {
        clearTimeout(state.timer);
        clearInterval(state.timer);
        state.timer = 0;
    }
    if (typeof esvSyncKeepaliveTimer === 'function') {
        esvSyncKeepaliveTimer();
    }
    if (esvShouldRunPeriodicPoll(esvSseState, state.paused, document.hidden)) {
        const scheduleNext = () => {
            if (myGen !== state.pollGen) {
                return;
            }
            state.timer = setTimeout(async () => {
                if (myGen !== state.pollGen) {
                    return;
                }
                state.timer = 0;
                if (!esvShouldRunPeriodicPoll(esvSseState, state.paused, document.hidden)) {
                    return;
                }
                const activeSurface = (typeof document.querySelector === 'function')
                    ? document.querySelector('.tab-panel.active')
                    : undefined;
                const visible = activeSurface === undefined || typeof esvIsSurfaceVisible !== 'function' || esvIsSurfaceVisible(activeSurface);
                const backoffActive = esvSseState.pollNextAllowedAt > 0 && Date.now() < esvSseState.pollNextAllowedAt;
                if (visible && !backoffActive) {
                    try {
                        await pollAll();
                    }
                    catch (_e) { /* pollAll handles errors internally */ }
                }
                if (myGen !== state.pollGen) {
                    return;
                }
                if (state.timer === 0 && esvShouldRunPeriodicPoll(esvSseState, state.paused, document.hidden)) {
                    scheduleNext();
                }
            }, state.POLL_MS);
        };
        scheduleNext();
    }
}
export function esvStopSseStream() {
    if (esvSseState.reconnectTimer !== 0) {
        clearTimeout(esvSseState.reconnectTimer);
        esvSseState.reconnectTimer = 0;
    }
    if (esvSseState.edgeTimer !== 0) {
        clearTimeout(esvSseState.edgeTimer);
        esvSseState.edgeTimer = 0;
    }
    esvSseState.edgeFirstQueuedAt = 0;
    esvSseState.edgeTopics = Object.create(null);
    if (esvSseState.keepaliveTimer !== 0) {
        clearInterval(esvSseState.keepaliveTimer);
        esvSseState.keepaliveTimer = 0;
    }
    esvSseState.lastKeepaliveAt = 0;
    if (esvSseState.abortCtrl !== null) {
        const ac = esvSseState.abortCtrl;
        esvSseState.abortCtrl = null;
        try { ac.abort(); } catch (_e) { }
    }
    esvSseState.connected = false;
    esvSseState.persistentStream = false;
}
export function esvDispatchSseEvent(ev) {
    if (!ev)
        return;
    if (ev.id > esvSseState.lastEventId) {
        esvSseState.lastEventId = ev.id;
    }
    let payload = {};
    try {
        payload = JSON.parse(ev.data || '{}') || {};
    }
    catch (_e) {
        payload = {};
    }
    if (ev.event === 'hello') {
        const prevEpoch = esvSseState.lastEpoch;
        const firstHello = prevEpoch < 0;
        const nextEpoch = Number.isFinite(Number(payload.epoch)) ? Number(payload.epoch) : prevEpoch;
        const epochChanged = !firstHello && nextEpoch !== prevEpoch;
        const recentOk = state.lastOkAt > 0 && (Date.now() - state.lastOkAt) < Math.max(1000, state.POLL_MS);
        esvSseState.sawHello = true;
        esvSseState.attempts = 0;
        esvSseState.usingFallback = false;
        esvSseState.lastEpoch = nextEpoch;
        if (epochChanged) {
            state.imageEngineEnabled = undefined;
        }
        esvSyncKeepaliveTimer();
        if ((firstHello && !state.pollInFlight && !recentOk) || epochChanged || (state.lastOkAt === 0 && !state.pollInFlight)) {
            void pollAll();
        }
        return;
    }
    if (ev.event === 'index') {
        esvScheduleEdgeRefresh('index', ESV_SSE_SETTLE_MS);
        return;
    }
    if (ev.event === 'degraded') {
        const reason = typeof payload.reason === 'string' ? payload.reason.slice(0, 64) : 'degraded';
        logLine('events stream degraded: ' + reason);
        void pollAll();
        return;
    }
    if (ev.event === 'changed') {
        const topic = typeof payload.topic === 'string' ? payload.topic : '';
        esvScheduleEdgeRefresh(topic === 'trace' ? 'trace' : 'status', ESV_SSE_SETTLE_MS);
    }
}
export function esvScheduleSseReconnect(wasCleanSnapshot) {
    if (esvSseState.reconnectTimer !== 0) {
        clearTimeout(esvSseState.reconnectTimer);
        esvSseState.reconnectTimer = 0;
    }
    if (document.hidden || state.paused) {
        esvSyncFallbackPoller();
        return;
    }
    if (wasCleanSnapshot) {
        esvSyncFallbackPoller();
        const baseWaitMs = Math.max(state.POLL_MS, ESV_SSE_SNAPSHOT_INTERVAL_MS);
        const backoffMs = (Number.isFinite(esvSseState.pollErrBackoffMs) && esvSseState.pollErrBackoffMs > 0)
            ? esvSseState.pollErrBackoffMs
            : 0;
        const waitMs = Math.max(baseWaitMs, backoffMs);
        esvSseState.reconnectTimer = window.setTimeout(() => {
            esvSseState.reconnectTimer = 0;
            void esvConnectSseStream();
        }, waitMs);
        return;
    }
    esvSseState.attempts++;
    if (esvSseState.attempts >= ESV_SSE_MAX_ATTEMPTS) {
        esvSseState.connected = false;
        esvSseState.usingFallback = true;
        esvSyncFallbackPoller();
        logLine('events SSE reached max attempts (' + String(ESV_SSE_MAX_ATTEMPTS) + '); using REST poll fallback');
        return;
    }
    const delayMs = esvComputeSseBackoffMs(esvSseState.attempts - 1);
    esvSseState.reconnectTimer = window.setTimeout(() => {
        esvSseState.reconnectTimer = 0;
        void esvConnectSseStream();
    }, delayMs);
}
export async function esvConnectSseStream() {
    if (document.hidden || state.paused || esvSseState.abortCtrl !== null) {
        return;
    }
    const ctrl = new AbortController();
    esvSseState.abortCtrl = ctrl;
    esvSseState.sawHello = false;
    let timedOut = false;
    let sseTimer = 0;
    const clearSseTimer = () => {
        if (sseTimer !== 0) {
            clearTimeout(sseTimer);
            sseTimer = 0;
        }
    };
    const readTimeoutMs = Math.max(30000, ESV_SSE_KEEPALIVE_MS * 2);
    const armSseTimer = (ms) => {
        clearSseTimer();
        if (typeof setTimeout === 'function') {
            sseTimer = setTimeout(() => {
                timedOut = true;
                try { ctrl.abort(); } catch (_e) { }
            }, ms);
        }
    };
    armSseTimer(10000);
    try {
        const resp = await fetch('/api/events', {
            method: 'GET',
            headers: esvBuildSseHeaders(apiKey(), esvSseState.lastEventId),
            signal: ctrl.signal,
        });
        armSseTimer(readTimeoutMs);
        const ct = resp.headers && typeof resp.headers.get === 'function' ? String(resp.headers.get('content-type') || '') : '';
        if (!resp.ok || !ct.toLowerCase().includes('text/event-stream')) {
            throw new Error('HTTP ' + String(resp.status));
        }
        esvSseState.connected = true;
        esvSseState.persistentStream = false;
        esvSseState.usingFallback = false;
        esvSyncFallbackPoller();
        let buf = '';
        if (resp.body && typeof resp.body.getReader === 'function') {
            const reader = resp.body.getReader();
            const decoder = new TextDecoder('utf-8');
            while (true) {
                const chunk = await reader.read();
                armSseTimer(readTimeoutMs);
                if (chunk.done)
                    break;
                buf += decoder.decode(chunk.value, { stream: true });
                buf = esvParseSseChunk(buf, esvDispatchSseEvent);
            }
            buf += decoder.decode();
            esvParseSseChunk(buf, esvDispatchSseEvent);
        }
        else {
            const fullText = await resp.text();
            esvParseSseChunk(fullText, esvDispatchSseEvent);
        }
        clearSseTimer();
        if (esvSseState.abortCtrl === ctrl) {
            esvSseState.abortCtrl = null;
            esvSseState.connected = false;
            esvSseState.persistentStream = false;
            esvScheduleSseReconnect(esvSseState.sawHello);
        }
    }
    catch (err) {
        if (esvSseState.abortCtrl === ctrl) {
            esvSseState.abortCtrl = null;
            esvSseState.connected = false;
            esvSseState.persistentStream = false;
            esvSyncFallbackPoller();
            if (timedOut || !(err && err.name === 'AbortError')) {
                esvScheduleSseReconnect(false);
            }
        }
    }
    finally {
        clearSseTimer();
    }
}
export function esvFormatLeafPath(rawPath) {
    const clean = String(rawPath || '').trim();
    if (!clean)
        return '';
    return '\u200E' + clean + '\u200E';
}
export async function copyToClipboardWithStatus(text) {
    let denied = false;
    let hadApi = false;
    try {
        if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
            hadApi = true;
            await navigator.clipboard.writeText(text);
            return { ok: true, method: 'clipboard', reason: '' };
        }
    }
    catch (_e) {
        denied = true;
    }
    try {
        if (typeof document !== 'undefined' && typeof document.execCommand === 'function') {
            hadApi = true;
            const ta = document.createElement('textarea');
            ta.value = text;
            ta.style.position = 'fixed';
            ta.style.left = '-9999px';
            ta.style.top = '0';
            document.body.appendChild(ta);
            ta.focus();
            ta.select();
            const ok = !!document.execCommand('copy');
            document.body.removeChild(ta);
            if (ok)
                return { ok: true, method: 'execCommand', reason: '' };
            return { ok: false, method: 'execCommand', reason: 'exec_command_rejected' };
        }
    }
    catch (_e) {
        denied = true;
    }
    return { ok: false, method: 'none', reason: denied ? 'clipboard_denied' : (hadApi ? 'copy_rejected' : 'clipboard_unavailable') };
}
export async function copyToClipboard(text) {
    const res = await copyToClipboardWithStatus(text);
    return !!res.ok;
}
export function flashButtonLabel(btn, tempLabel, origLabel) {
    btn.textContent = tempLabel;
    window.setTimeout(() => {
        btn.textContent = origLabel;
    }, 1400);
}
