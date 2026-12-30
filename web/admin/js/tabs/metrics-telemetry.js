import { apiKey, BENCH_DVR_KEY, BENCH_DVR_MAX, clampPct, el, esvConnectSseStream, esvFormatLeafPath, esvIsSurfaceVisible, esvRecordHealthMeta, esvRecordPollError, esvRecordPollSuccess, ESV_SSE_KEEPALIVE_MS, esvSseState, esvStopSseStream, esvSyncFallbackPoller, fmtCompact, fmtNum, logLine, reqJson, reqRaw, STAGE_DEFS } from '../core/api-sse.js';
import { Actions, dispatch, state } from '../store/state.js';
import { pushSpark, sparkDecode, sparkItl, sparkKvPct, sparkPfxHits, sparkSlots, updateHeaderIdentity, updateOverview } from './overview.js';

// ---------- metrics, /v1/status & /v1/models ----------
export const NUM_RE = /^(?:NaN|[+-]?Inf(?:inity)?|[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)$/;
export const METRIC_LINE_RE = /^([^\s{]+(?:\{[^}]*\})?)\s+(\S+)(?:\s+\S+)?$/;
export function parseMetrics(text) {
    const out = {};
    for (const rawLine of text.split('\n')) {
        const line = rawLine.trim();
        if (line.length === 0 || line.charAt(0) === '#') {
            continue;
        }
        const m = METRIC_LINE_RE.exec(line);
        if (m !== null && NUM_RE.test(m[2])) {
            out[m[1]] = Number(m[2]);
        }
    }
    return out;
}
export function showPollStatus() {
    const span = el('last_poll');
    const staleBanner = document.getElementById('stale_alarm_banner');
    if (document.hidden) {
        span.textContent = 'paused (hidden)';
        span.className = 'meta mono';
        if (staleBanner !== null) {
            staleBanner.style.display = 'none';
        }
        return;
    }
    if (state.paused) {
        span.textContent = 'paused';
        span.className = 'meta mono';
        if (staleBanner !== null) {
            staleBanner.style.display = 'none';
        }
        return;
    }
    const staleThreshMs = Math.max(5000, state.POLL_MS * 2.5);
    const staleThreshSec = Math.round(staleThreshMs / 1000);
    if (state.lastOkAt === 0) {
        span.textContent = state.downSince > 0 ? 'down (' + String(state.downNote) + ')' : 'awaiting poll…';
        span.className = 'meta mono stale_bad';
        if (staleBanner !== null && state.downSince > 0 && (Date.now() - state.downSince) > staleThreshMs) {
            staleBanner.style.display = 'block';
            staleBanner.textContent = 'STALE SERVER ALARM: engine unreachable for >' + String(staleThreshSec) + 's (' + String(state.downNote) + ')';
        }
        return;
    }
    const ageMs = Date.now() - state.lastOkAt;
    const ago = Math.round(ageMs / 1000);
    const stale = ageMs > staleThreshMs;
    const kaActive = esvSseState.connected && esvSseState.persistentStream && esvSseState.lastKeepaliveAt > 0;
    const kaAgeMs = kaActive ? Math.max(0, Date.now() - esvSseState.lastKeepaliveAt) : 0;
    const kaAgeSec = Math.round(kaAgeMs / 1000);
    const kaMaxMs = ESV_SSE_KEEPALIVE_MS * 2;
    const kaStale = kaActive && kaAgeMs > kaMaxMs;
    const kaSuffix = kaActive ? (' · sse ka ' + String(kaAgeSec) + 's' + (kaStale ? ' — KA STALE' : '')) : '';
    span.textContent = ago + 's ago' + (stale ? ' — STALE' : '') + kaSuffix;
    span.className = (stale || kaStale) ? 'meta mono stale_amber' : 'meta mono';
    if (staleBanner !== null) {
        if (stale) {
            staleBanner.style.display = 'block';
            staleBanner.textContent = 'STALE SERVER ALARM: last successful telemetry poll was ' + String(ago) + 's ago (>' + String(staleThreshSec) + 's). Server may be stalled or overloaded.';
        }
        else if (kaStale) {
            staleBanner.style.display = 'block';
            staleBanner.textContent = 'STALE SERVER ALARM: SSE keepalive overdue (' + String(kaAgeSec) + 's > ' + String(Math.round(kaMaxMs / 1000)) + 's).';
        }
        else {
            staleBanner.style.display = 'none';
        }
    }
}
export function renderMetricsTable(cur, prevMap, dt) {
    const tab = document.getElementById('tab-metrics');
    if (tab !== null && !esvIsSurfaceVisible(tab)) {
        return;
    }
    const tbody = el('stats');
    const filter = el('metrics_search').value.trim().toLowerCase();
    tbody.textContent = '';
    const names = Object.keys(cur).sort();
    for (const name of names) {
        if (filter.length > 0 && name.toLowerCase().indexOf(filter) < 0) {
            continue;
        }
        const val = cur[name];
        const prev = prevMap !== null && prevMap[name] !== undefined ? prevMap[name] : NaN;
        const delta = Number.isFinite(prev) ? val - prev : NaN;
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
}
export async function pollMetrics() {
    try {
        const r = await reqRaw('/metrics', 'GET');
        if (!r.ok) {
            if (state.downSince === 0) {
                state.downNote = 'HTTP ' + r.status;
            }
            state.downSince = state.downSince === 0 ? Date.now() : state.downSince;
            el('stat_fail').style.display = 'block';
            el('stat_fail').textContent =
                'metrics endpoint down or rejecting: HTTP ' + r.status + ' (last good data kept below)';
            showPollStatus();
            updateHeaderIdentity();
            logLine('metrics HTTP ' + r.status);
            return { ok: false, status: r.status };
        }
        const now = Date.now();
        const cur = parseMetrics(await r.text());
        const dt = state.lastTs > 0 ? Math.max((now - state.lastTs) / 1000, 0.001) : 0;
        const names = Object.keys(cur);
        let activity = 0;
        for (const name of names) {
            const val = cur[name];
            const prev = state.lastMetrics !== null && state.lastMetrics[name] !== undefined ? state.lastMetrics[name] : NaN;
            const delta = Number.isFinite(prev) ? val - prev : NaN;
            if (Number.isFinite(delta)) {
                activity += Math.abs(delta);
            }
        }
        state.lastMetricsPrev = state.lastMetrics;
        state.lastMetricsDt = dt;
        renderMetricsTable(cur, state.lastMetrics, dt);
        state.lastOkAt = now;
        state.downSince = 0;
        el('stat_fail').style.display = 'none';
        state.lastMetrics = cur;
        state.lastTs = now;
        state.lastIdle = names.length > 0 && activity === 0;
        showPollStatus();
        updateHeaderIdentity();
        if (names.length === 0) {
            logLine('metrics: 0 series parsed');
        }
        return { ok: true, status: r.status };
    }
    catch (e) {
        if (state.downSince === 0) {
            state.downNote = String(e);
        }
        state.downSince = state.downSince === 0 ? Date.now() : state.downSince;
        showPollStatus();
        updateHeaderIdentity();
        el('stat_fail').style.display = 'block';
        el('stat_fail').textContent =
            'metrics endpoint unreachable: ' + String(e) + ' (last good data kept below)';
        logLine('metrics: ' + String(e));
        return { ok: false, status: 0 };
    }
}
export async function loadStatus(opts) {
    const skipFallback = !!(opts && opts.skipCudaVramFallback === true);
    try {
        const st = await reqJson('/v1/status', 'GET');
        dispatch(Actions.SET_STATUS, st);
        const smFromStatus = Number(st.sm_count !== undefined ? st.sm_count : st.gpu_sm_count);
        if (Number.isFinite(smFromStatus) && smFromStatus > 0) {
            dispatch(Actions.SET_SM_INFO, { smCount: smFromStatus, smPhaseMode: typeof st.sm_phase_mode === 'string' ? st.sm_phase_mode : undefined });
        }
        if (st.epoch !== undefined) {
            el('epoch').textContent = String(st.epoch);
        }
        if (st.served_name) {
            state.servedModelName = String(st.served_name);
        }
        el('status_json').textContent = JSON.stringify(st, null, 2);
        updateHeaderIdentity();
        if (!skipFallback && (state.lastNvml === null || !state.lastNvml.available)) {
            await loadCudaVramFallback();
            updateSiliconStrip(state.lastNvml);
        }
        return { ok: true, status: 200 };
    }
    catch (e) {
        el('status_json').textContent = 'unavailable (' + String(e) + ')';
        const status = (e && Number.isFinite(e.status)) ? e.status : 0;
        return { ok: false, status };
    }
}
export async function loadModels() {
    try {
        const data = await reqJson('/v1/models', 'GET');
        el('models_json').textContent = JSON.stringify(data, null, 2);
    }
    catch (e) {
        el('models_json').textContent = 'unavailable (' + String(e) + ')';
    }
}
export async function loadDebugInspector() {
    const out = document.getElementById('debug_inspector_out');
    if (out === null) {
        return;
    }
    out.textContent = 'fetching ' + state.activeDebugEndpoint + '…';
    try {
        const r = await reqRaw(state.activeDebugEndpoint, 'GET');
        const txt = await r.text();
        if (!r.ok) {
            out.textContent = state.activeDebugEndpoint + ' -> HTTP ' + String(r.status) + '\n' + txt.slice(0, 600);
            return;
        }
        try {
            out.textContent = JSON.stringify(JSON.parse(txt), null, 2);
        }
        catch (_e) {
            out.textContent = txt;
        }
    }
    catch (e) {
        out.textContent = state.activeDebugEndpoint + ' unavailable (' + String(e) + ')';
    }
}
export async function resetKernelCoverage() {
    const btn = document.getElementById('debug_reset_cov');
    if (btn !== null) {
        btn.disabled = true;
    }
    try {
        const r = await reqRaw('/debug/kernel-coverage/reset', 'POST');
        const txt = await r.text();
        logLine('kernel-coverage reset -> HTTP ' + String(r.status) + ' ' + txt.slice(0, 120));
        if (state.activeDebugEndpoint === '/debug/kernel-coverage') {
            await loadDebugInspector();
        }
    }
    catch (e) {
        logLine('kernel-coverage reset failed: ' + String(e));
    }
    finally {
        if (btn !== null) {
            btn.disabled = false;
        }
    }
}
// ---------- benchmark, stage profiler & quick live bench ----------
export function addBenchRow(tb, k, v) {
    const tr = document.createElement('tr');
    const c1 = document.createElement('td');
    c1.textContent = k;
    const c2 = document.createElement('td');
    c2.textContent = v;
    tr.appendChild(c1);
    tr.appendChild(c2);
    tb.appendChild(tr);
}
export function renderStageProfiler(b) {
    var _a, _b;
    const box = el('stage_bars');
    const stateEl = el('stage_state');
    const btn = el('toggle_profile_stages');
    const enabled = Boolean(b.stage_profiling_enabled || b.profile_stages);
    state.currentProfileStages = enabled;
    stateEl.textContent = enabled ? 'profiling ON' : 'profiling OFF';
    btn.textContent = enabled ? 'Disable Profiling' : 'Enable Profiling';
    box.textContent = '';
    if (!enabled || b.stages === undefined) {
        const msg = document.createElement('div');
        msg.className = 'meta';
        msg.textContent = 'Stage profiling is disabled. Click "Enable Profiling" to measure per-stage GPU latency across all 10 stages.';
        box.appendChild(msg);
        return;
    }
    let totalMs = 0;
    for (const [key] of STAGE_DEFS) {
        totalMs += (_a = b.stages[key]) !== null && _a !== void 0 ? _a : 0;
    }
    for (const [key, label, color] of STAGE_DEFS) {
        const ms = (_b = b.stages[key]) !== null && _b !== void 0 ? _b : 0;
        const pct = totalMs > 1e-6 ? (ms / totalMs) * 100 : 0;
        const row = document.createElement('div');
        row.className = 'stage-row';
        const lbl = document.createElement('span');
        lbl.className = 'stage-lbl';
        lbl.textContent = label;
        lbl.title = key;
        const track = document.createElement('div');
        track.className = 'stage-track';
        const fill = document.createElement('div');
        fill.className = 'stage-fill';
        fill.style.width = clampPct(pct).toFixed(1) + '%';
        fill.style.background = color;
        track.appendChild(fill);
        const val = document.createElement('span');
        val.className = 'stage-val';
        val.textContent = ms.toFixed(2) + ' ms (' + pct.toFixed(0) + '%)';
        row.appendChild(lbl);
        row.appendChild(track);
        row.appendChild(val);
        box.appendChild(row);
    }
    const totRow = document.createElement('div');
    totRow.className = 'stage-total';
    const t1 = document.createElement('span');
    t1.textContent = 'Total Profiled Step';
    const t2 = document.createElement('span');
    t2.textContent = totalMs.toFixed(3) + ' ms';
    totRow.appendChild(t1);
    totRow.appendChild(t2);
    box.appendChild(totRow);
}
export async function loadBenchmark() {
    var _a, _b, _c, _f, _g, _h, _j, _k, _l, _m, _o, _p, _q, _r, _s, _t, _u, _w, _x, _y, _z, _0, _1, _2, _3;
    const box = el('bench_body');
    const meta = el('bench_meta');
    try {
        const b = await reqJson('/admin/benchmark', 'GET');
        state.lastBench = b;
        benchInitialAttempted = true;
        const alarmEl = document.getElementById('wiring_alarm_banner');
        if (alarmEl) {
            const alarms = Array.isArray(b.wiring_alarms) ? b.wiring_alarms : [];
            if (((_a = b.wiring_alarms_total) !== null && _a !== void 0 ? _a : alarms.length) > 0 && alarms.length > 0) {
                alarmEl.style.display = 'block';
                alarmEl.textContent = 'WIRING / LIVENESS ALARM (' + String(alarms.length) + '):\n'
                    + alarms.map((a) => '[' + a.severity + '][' + a.subsystem + '] ' + a.code + ': ' + a.message).join('\n');
            }
            else {
                alarmEl.style.display = 'none';
                alarmEl.textContent = '';
            }
        }
        meta.textContent = 'epoch ' + String((_b = b.epoch) !== null && _b !== void 0 ? _b : '–')
            + ' · photon=' + String((_c = b.photon_enabled) !== null && _c !== void 0 ? _c : false)
            + ' · ev_draft=' + String((_f = b.ev_draft_enabled) !== null && _f !== void 0 ? _f : false)
            + ' · draft=' + String((_g = b.draft_tokens) !== null && _g !== void 0 ? _g : 0)
            + ' · kv=' + String((_h = b.total_kv_tokens) !== null && _h !== void 0 ? _h : 0);
        box.textContent = '';
        const tbl = document.createElement('table');
        const tb = document.createElement('tbody');
        addBenchRow(tb, 'Last prefill', ((_j = b.last_prefill_tps) !== null && _j !== void 0 ? _j : 0).toFixed(2) + ' tok/s ('
            + String((_k = b.last_prefill_tokens) !== null && _k !== void 0 ? _k : 0) + ' tok / ' + ((_l = b.last_prefill_ms) !== null && _l !== void 0 ? _l : 0).toFixed(2) + ' ms)');
        addBenchRow(tb, 'Last decode', ((_m = b.last_decode_tps) !== null && _m !== void 0 ? _m : 0).toFixed(2) + ' tok/s ('
            + String((_o = b.last_decode_tokens) !== null && _o !== void 0 ? _o : 0) + ' tok / ' + ((_p = b.last_decode_ms) !== null && _p !== void 0 ? _p : 0).toFixed(2) + ' ms)');
        addBenchRow(tb, 'Last / avg TTFT', ((_q = b.last_ttft_ms) !== null && _q !== void 0 ? _q : 0).toFixed(2) + ' ms / '
            + ((_r = b.avg_ttft_ms) !== null && _r !== void 0 ? _r : 0).toFixed(2) + ' ms (' + String((_s = b.requests_total) !== null && _s !== void 0 ? _s : 0) + ' reqs)');
        addBenchRow(tb, 'Radix prefix cache', String((_t = b.radix_prefix_hits) !== null && _t !== void 0 ? _t : 0) + ' hits · '
            + String((_u = b.radix_prefix_tokens) !== null && _u !== void 0 ? _u : 0) + ' toks · ' + String((_w = b.radix_cached_pages) !== null && _w !== void 0 ? _w : 0) + ' pages');
        addBenchRow(tb, 'KV budget / Totals', String((_x = b.total_kv_tokens) !== null && _x !== void 0 ? _x : 0) + ' kv_toks · '
            + String((_y = b.prompt_tokens_total) !== null && _y !== void 0 ? _y : 0) + ' in / ' + String((_z = b.completion_tokens_total) !== null && _z !== void 0 ? _z : 0) + ' out');
        if (((_0 = b.tpl_ff_chunks) !== null && _0 !== void 0 ? _0 : 0) > 0 || ((_1 = b.tpl_ff_tokens) !== null && _1 !== void 0 ? _1 : 0) > 0) {
            addBenchRow(tb, 'Template fast-fwd', String((_2 = b.tpl_ff_chunks) !== null && _2 !== void 0 ? _2 : 0) + ' chunks · '
                + String((_3 = b.tpl_ff_tokens) !== null && _3 !== void 0 ? _3 : 0) + ' toks');
        }
        tbl.appendChild(tb);
        box.appendChild(tbl);
        renderStageProfiler(b);
    }
    catch (e) {
        meta.textContent = 'unavailable';
        box.textContent = 'benchmark fetch failed: ' + String(e);
        el('stage_bars').textContent = 'stage profiler unavailable';
    }
}
// ---------- Overview: Active Slots & Recent Requests (/v1/telemetry) ----------
let telemetryEverLoggedMissing = false;
export function phaseBadgeClass(phase) {
    const p = phase.toLowerCase();
    if (p.indexOf('prefill') >= 0) {
        return 'phase-badge phase-prefill';
    }
    if (p.indexOf('decode') >= 0) {
        return 'phase-badge phase-decode';
    }
    return 'phase-badge phase-other';
}
export function renderTelemetrySlots(slots) {
    var _a, _b, _c, _f, _g, _h, _j;
    const box = document.getElementById('telemetry_slots');
    if (box === null) {
        return;
    }
    box.textContent = '';
    if (slots.length === 0) {
        const empty = document.createElement('span');
        empty.className = 'meta';
        empty.textContent = 'No active slots';
        box.appendChild(empty);
        return;
    }
    const tbl = document.createElement('table');
    const thead = document.createElement('thead');
    const htr = document.createElement('tr');
    for (const col of ['job', 'phase', 'seq_len']) {
        const th = document.createElement('th');
        th.textContent = col;
        htr.appendChild(th);
    }
    thead.appendChild(htr);
    tbl.appendChild(thead);
    const tbody = document.createElement('tbody');
    for (const s of slots) {
        const tr = document.createElement('tr');
        const cId = document.createElement('td');
        cId.textContent = String((_b = (_a = s.job_id) !== null && _a !== void 0 ? _a : s.id) !== null && _b !== void 0 ? _b : '–');
        const cPhase = document.createElement('td');
        const ph = String((_f = (_c = s.phase) !== null && _c !== void 0 ? _c : s.state) !== null && _f !== void 0 ? _f : 'active');
        const badge = document.createElement('span');
        badge.className = phaseBadgeClass(ph);
        badge.textContent = ph;
        cPhase.appendChild(badge);
        const cSeq = document.createElement('td');
        const seqVal = (_g = s.seq_len) !== null && _g !== void 0 ? _g : (((_h = s.prompt_tokens) !== null && _h !== void 0 ? _h : 0) + ((_j = s.completion_tokens) !== null && _j !== void 0 ? _j : 0));
        cSeq.textContent = String(seqVal);
        tr.appendChild(cId);
        tr.appendChild(cPhase);
        tr.appendChild(cSeq);
        tbody.appendChild(tr);
    }
    tbl.appendChild(tbody);
    box.appendChild(tbl);
}
export function renderTelemetryRecent(recent) {
    var _a, _b, _c, _f, _g, _h, _j, _k;
    const box = document.getElementById('telemetry_recent');
    if (box === null) {
        return;
    }
    box.textContent = '';
    if (recent.length === 0) {
        const empty = document.createElement('span');
        empty.className = 'meta';
        empty.textContent = 'No recent completed requests';
        box.appendChild(empty);
        return;
    }
    const tbl = document.createElement('table');
    const thead = document.createElement('thead');
    const htr = document.createElement('tr');
    for (const col of ['model', 'in / out', 'tok/s', 'latency', 'finish']) {
        const th = document.createElement('th');
        th.textContent = col;
        htr.appendChild(th);
    }
    thead.appendChild(htr);
    tbl.appendChild(thead);
    const tbody = document.createElement('tbody');
    const slice = recent.slice(0, 12);
    for (const r of slice) {
        const tr = document.createElement('tr');
        const cModel = document.createElement('td');
        cModel.textContent = String((_a = r.model) !== null && _a !== void 0 ? _a : state.servedModelName);
        const cTok = document.createElement('td');
        cTok.textContent = String((_b = r.prompt_tokens) !== null && _b !== void 0 ? _b : 0) + ' / ' + String((_c = r.completion_tokens) !== null && _c !== void 0 ? _c : 0);
        const cTps = document.createElement('td');
        const tps = (_g = (_f = r.decode_tps) !== null && _f !== void 0 ? _f : r.tok_per_sec) !== null && _g !== void 0 ? _g : r.tps;
        cTps.textContent = typeof tps === 'number' && Number.isFinite(tps) ? tps.toFixed(1) : '–';
        const cLat = document.createElement('td');
        const lat = (_j = (_h = r.latency_ms) !== null && _h !== void 0 ? _h : r.total_ms) !== null && _j !== void 0 ? _j : (r.duration_ms !== undefined && r.duration_ms !== null ? r.duration_ms : r.ttft_ms);
        cLat.textContent = typeof lat === 'number' && Number.isFinite(lat) ? lat.toFixed(0) + ' ms' : '–';
        const cFin = document.createElement('td');
        cFin.textContent = String((_k = r.finish_reason) !== null && _k !== void 0 ? _k : '–');
        tr.appendChild(cModel);
        tr.appendChild(cTok);
        tr.appendChild(cTps);
        tr.appendChild(cLat);
        tr.appendChild(cFin);
        tbody.appendChild(tr);
    }
    tbl.appendChild(tbody);
    box.appendChild(tbl);
}
export function parseCudaVramFromHealth(data) {
    if (data === null || typeof data !== 'object') {
        return null;
    }
    const hw = data.hardware !== null && typeof data.hardware === 'object' ? data.hardware : data;
    const total = hw.gpu_vram_total_bytes;
    const free = hw.gpu_vram_free_bytes;
    if (typeof total !== 'number' || typeof free !== 'number' || !Number.isFinite(total) || total <= 0 || !Number.isFinite(free) || free < 0 || free > total) {
        return null;
    }
    return { usedBytes: total - free, totalBytes: total, freeBytes: free, source: 'health' };
}
export function parseCudaVramFromVram(data) {
    if (data === null || typeof data !== 'object' || data.vram_measured !== true) {
        return null;
    }
    const totalMb = data.vram_total_mb;
    const usedMb = data.vram_used_mb;
    if (typeof totalMb !== 'number' || typeof usedMb !== 'number' || !Number.isFinite(totalMb) || totalMb <= 0 || !Number.isFinite(usedMb) || usedMb < 0 || usedMb > totalMb) {
        return null;
    }
    const mib = 1024 * 1024;
    return {
        usedBytes: usedMb * mib,
        totalBytes: totalMb * mib,
        freeBytes: (totalMb - usedMb) * mib,
        source: 'vram',
    };
}
export function parseCudaVramFromTelemetry(data) {
    if (data === null || typeof data !== 'object') {
        return null;
    }
    const nv = (data.nvml !== null && typeof data.nvml === 'object')
        ? data.nvml
        : ((data.silicon !== null && typeof data.silicon === 'object') ? data.silicon : null);
    const sources = nv !== null ? [nv, data] : [data];
    for (const src of sources) {
        const used = src.cuda_vram_used_bytes;
        const total = src.cuda_vram_total_bytes;
        if (typeof used === 'number' && typeof total === 'number'
            && Number.isFinite(total) && total > 0
            && Number.isFinite(used) && used >= 0 && used <= total) {
            return { usedBytes: used, totalBytes: total, freeBytes: total - used, source: 'telemetry' };
        }
    }
    return null;
}
let cudaVramFallbackInFlight = null;
let cachedHealthAt = 0;
let cachedHealthVram = null;
let benchInitialAttempted = false;
let benchLastAttemptAt = 0;
export async function loadCudaVramFallback(opts) {
    if (cudaVramFallbackInFlight !== null) {
        return cudaVramFallbackInFlight;
    }
    const skipTelemetry = !!(opts && opts.skipTelemetry === true);
    cudaVramFallbackInFlight = (async () => {
        if (!skipTelemetry) {
            try {
                const rt = await reqRaw('/v1/telemetry', 'GET');
                if (rt.ok) {
                    const tData = JSON.parse(await rt.text());
                    const parsedTel = parseCudaVramFromTelemetry(tData);
                    if (parsedTel !== null) {
                        dispatch(Actions.SET_CUDA_VRAM, parsedTel);
                        return parsedTel;
                    }
                }
            }
            catch (_e) { /* fall through to cached /health or /v1/vram */ }
        }
        const now = Date.now();
        if (cachedHealthAt > 0 && (now - cachedHealthAt) < 10000) {
            if (cachedHealthVram !== null) {
                dispatch(Actions.SET_CUDA_VRAM, cachedHealthVram);
                return cachedHealthVram;
            }
        }
        else {
            try {
                const rh = await reqRaw('/health', 'GET');
                if (rh.ok) {
                    const hData = JSON.parse(await rh.text());
                    esvRecordHealthMeta(hData);
                    const parsed = parseCudaVramFromHealth(hData);
                    if (parsed !== null) {
                        cachedHealthAt = Date.now();
                        cachedHealthVram = parsed;
                        dispatch(Actions.SET_CUDA_VRAM, parsed);
                        return parsed;
                    }
                }
            }
            catch (_e) { /* fall through to /v1/vram */ }
        }
        try {
            const rv = await reqRaw('/v1/vram', 'GET');
            if (rv.ok) {
                const parsed = parseCudaVramFromVram(JSON.parse(await rv.text()));
                if (parsed !== null) {
                    dispatch(Actions.SET_CUDA_VRAM, parsed);
                    return parsed;
                }
            }
        }
        catch (_e) { /* unavailable */ }
        dispatch(Actions.SET_CUDA_VRAM, null);
        return null;
    })();
    try {
        return await cudaVramFallbackInFlight;
    }
    finally {
        cudaVramFallbackInFlight = null;
    }
}
export async function loadSmCountFallback() {
    try {
        const r = await reqRaw('/debug/kernel-coverage', 'GET');
        if (r.ok) {
            const data = JSON.parse(await r.text());
            const sc = Number(data !== null && typeof data === 'object' ? data.sm_count : NaN);
            if (Number.isFinite(sc) && sc > 0) {
                dispatch(Actions.SET_SM_INFO, { smCount: sc });
                return Math.floor(sc);
            }
        }
    }
    catch (_e) { /* unavailable */ }
    return 0;
}
export function formatNvmlGatedReason(reason) {
    const r = typeof reason === 'string' ? reason.trim() : '';
    if (r === 'desktop_safe') {
        return 'Desktop-safe (ESV_ENABLE_NVML=1)';
    }
    if (r === 'disabled_by_env') {
        return 'Disabled by env';
    }
    if (r === 'nvml_unavailable' || r === 'unavailable') {
        return 'NVML unavailable';
    }
    if (r.length > 0) {
        return 'NVML gated (' + r.slice(0, 48) + ')';
    }
    return 'NVML unavailable';
}
export function updateSiliconStrip(nvml) {
    var _a, _b, _c, _f, _g, _h, _j;
    const modeEl = document.getElementById('nvml_mode');
    const tempEl = document.getElementById('nvml_temp');
    const powEl = document.getElementById('nvml_power');
    const clkEl = document.getElementById('nvml_clock');
    const gpuEl = document.getElementById('nvml_gpu_util');
    const memEl = document.getElementById('nvml_mem_util');
    if (modeEl === null || tempEl === null || powEl === null || clkEl === null || gpuEl === null || memEl === null) {
        return;
    }
    if (nvml === null || nvml === undefined || !nvml.available) {
        const reasonTxt = formatNvmlGatedReason(nvml !== null && nvml !== undefined ? nvml.gated_reason : '');
        tempEl.textContent = 'N/A';
        powEl.textContent = 'N/A';
        clkEl.textContent = 'N/A';
        gpuEl.textContent = 'N/A';
        if (state.lastCudaVram !== null && state.lastCudaVram.totalBytes > 0) {
            const pct = clampPct((state.lastCudaVram.usedBytes / state.lastCudaVram.totalBytes) * 100);
            const usedGiB = (state.lastCudaVram.usedBytes / (1024 * 1024 * 1024)).toFixed(1);
            const totalGiB = (state.lastCudaVram.totalBytes / (1024 * 1024 * 1024)).toFixed(1);
            modeEl.textContent = 'CUDA VRAM';
            modeEl.title = reasonTxt;
            modeEl.className = 'pill status-online';
            memEl.textContent = pct.toFixed(1) + '% (' + usedGiB + ' / ' + totalGiB + ' GiB)';
        }
        else {
            modeEl.textContent = reasonTxt;
            modeEl.title = reasonTxt;
            modeEl.className = 'pill status-idle';
            memEl.textContent = 'N/A';
        }
        return;
    }
    modeEl.textContent = 'NVML LIVE';
    modeEl.title = 'Live NVML hardware sensors';
    modeEl.className = 'pill status-online';
    tempEl.textContent = String((_a = nvml.temp_c) !== null && _a !== void 0 ? _a : 0) + ' °C';
    const pW = ((_b = nvml.power_w) !== null && _b !== void 0 ? _b : 0).toFixed(1);
    const pLim = ((_c = nvml.power_limit_w) !== null && _c !== void 0 ? _c : 0) > 0 ? ' / ' + ((_f = nvml.power_limit_w) !== null && _f !== void 0 ? _f : 0).toFixed(0) + ' W' : ' W';
    powEl.textContent = pW + pLim;
    clkEl.textContent = String((_g = nvml.sm_clock_mhz) !== null && _g !== void 0 ? _g : 0) + ' MHz';
    gpuEl.textContent = String((_h = nvml.gpu_util_pct) !== null && _h !== void 0 ? _h : 0) + '%';
    memEl.textContent = String((_j = nvml.mem_util_pct) !== null && _j !== void 0 ? _j : 0) + '%';
}
export function renderSmPhaseGrid(preJobs, decJobs, gpuUtilPct) {
    const grid = document.getElementById('sm_phase_grid');
    const meta = document.getElementById('sm_phase_meta');
    if (grid === null) {
        return;
    }
    const totalCells = (typeof state.smCount === 'number' && Number.isFinite(state.smCount) && state.smCount > 0)
        ? Math.floor(state.smCount)
        : 0;
    if (totalCells === 0) {
        grid.textContent = '';
        if (meta !== null) {
            meta.textContent = 'SM count unavailable';
        }
        return;
    }
    if (grid.children.length !== totalCells) {
        grid.textContent = '';
        for (let i = 0; i < totalCells; i++) {
            const cell = document.createElement('div');
            cell.className = 'sm-cell';
            cell.title = 'SM ' + String(i) + ' (aggregate utilization view)';
            grid.appendChild(cell);
        }
    }
    const totalJobs = Math.max(0, preJobs) + Math.max(0, decJobs);
    const utilKnown = typeof gpuUtilPct === 'number' && Number.isFinite(gpuUtilPct);
    let activeCells = 0;
    if (utilKnown && gpuUtilPct > 0) {
        activeCells = Math.min(totalCells, Math.max(totalJobs > 0 ? 1 : 0, Math.round((gpuUtilPct / 100) * totalCells)));
    }
    else if (totalJobs > 0) {
        activeCells = Math.min(totalCells, Math.max(1, Math.round((totalJobs / Math.max(1, totalJobs + 1)) * totalCells * 0.25)));
    }
    const preCells = totalJobs > 0 ? Math.round((preJobs / totalJobs) * activeCells) : 0;
    const decCells = Math.max(0, activeCells - preCells);
    for (let i = 0; i < totalCells; i++) {
        const cell = grid.children[i];
        if (i < preCells) {
            cell.className = 'sm-cell sm-prefill';
        }
        else if (i < preCells + decCells) {
            cell.className = 'sm-cell sm-decode';
        }
        else {
            cell.className = 'sm-cell';
        }
    }
    if (meta !== null) {
        if (activeCells === 0) {
            meta.textContent = utilKnown
                ? 'idle · ' + String(totalCells) + ' SMs (0% util)'
                : 'idle · ' + String(totalCells) + ' SMs · util N/A';
        }
        else {
            meta.textContent = String(preCells) + ' prefill · ' + String(decCells) + ' decode · ' + String(totalCells - activeCells) + ' idle (' + String(totalCells) + ' SMs)';
        }
    }
}
export async function loadExpertHeat() {
    var _a, _b;
    const body = document.getElementById('expert_heat_body');
    const meta = document.getElementById('expert_heat_meta');
    const panel = body !== null ? body.closest('.ov-expert') : null;
    if (body === null || meta === null) {
        return;
    }
    try {
        const r = await reqRaw('/api/expert-heat', 'GET');
        if (!r.ok) {
            if (panel !== null) {
                panel.classList.add('is-idle');
            }
            meta.textContent = 'not active (HTTP ' + String(r.status) + ')';
            body.innerHTML = '<span class="meta">MoE expert heat telemetry unavailable on this build.</span>';
            return;
        }
        const data = JSON.parse(await r.text());
        const routes = (_a = data.total_routes) !== null && _a !== void 0 ? _a : 0;
        const top = Array.isArray(data.top_experts) ? data.top_experts.slice(0, 8) : [];
        meta.textContent = fmtCompact(routes) + ' routes · ' + String((_b = data.num_experts) !== null && _b !== void 0 ? _b : 0) + ' experts';
        if (top.length === 0) {
            if (panel !== null) {
                panel.classList.add('is-idle');
            }
            body.innerHTML = '<span class="meta">No MoE routing samples recorded yet.</span>';
            return;
        }
        if (panel !== null) {
            panel.classList.remove('is-idle');
        }
        const maxShare = Math.max(1, ...top.map((e) => e.share_pct));
        body.textContent = '';
        for (const e of top) {
            const row = document.createElement('div');
            row.className = 'expert-row';
            const lbl = document.createElement('span');
            lbl.textContent = 'E#' + String(e.expert_id);
            const track = document.createElement('div');
            track.className = 'expert-track';
            const fill = document.createElement('div');
            fill.className = 'expert-fill';
            fill.style.width = clampPct((e.share_pct / maxShare) * 100).toFixed(1) + '%';
            track.appendChild(fill);
            const val = document.createElement('span');
            val.style.textAlign = 'right';
            val.textContent = e.share_pct.toFixed(1) + '% (' + fmtCompact(e.hits) + ')';
            row.appendChild(lbl);
            row.appendChild(track);
            row.appendChild(val);
            body.appendChild(row);
        }
    }
    catch (_e) {
        if (panel !== null) {
            panel.classList.add('is-idle');
        }
        meta.textContent = 'unavailable';
    }
}
export function loadBenchDvr() {
    try {
        const raw = localStorage.getItem(BENCH_DVR_KEY);
        if (raw !== null) {
            const parsed = JSON.parse(raw);
            if (Array.isArray(parsed)) {
                state.benchDvrHistory = parsed.slice(-BENCH_DVR_MAX);
            }
        }
    }
    catch (_e) {
        state.benchDvrHistory = [];
    }
    renderBenchDvr();
}
export function saveBenchDvr() {
    try {
        localStorage.setItem(BENCH_DVR_KEY, JSON.stringify(state.benchDvrHistory.slice(-BENCH_DVR_MAX)));
    }
    catch (_e) { /* ignore */ }
}
export function recordBenchDvr(wallMs) {
    var _a, _b, _c, _f, _g;
    const b = state.lastBench !== null && state.lastBench !== void 0 ? state.lastBench : {};
    const m = state.lastMetrics !== null && state.lastMetrics !== void 0 ? state.lastMetrics : {};
    const entry = {
        id: 'run_' + String(Date.now()),
        ts: Date.now(),
        label: '#' + String(state.benchDvrHistory.length + 1) + ' (' + new Date().toISOString().slice(11, 19) + ')',
        decode_tps: (_b = (_a = b.last_decode_tps) !== null && _a !== void 0 ? _a : m['es_tok_per_sec']) !== null && _b !== void 0 ? _b : 0,
        ttft_ms: (_f = (_c = b.last_ttft_ms) !== null && _c !== void 0 ? _c : m['es_ttft_ms']) !== null && _f !== void 0 ? _f : 0,
        prefill_tps: (_g = b.last_prefill_tps) !== null && _g !== void 0 ? _g : 0,
        wall_ms: wallMs,
    };
    state.benchDvrHistory.push(entry);
    if (state.benchDvrHistory.length > BENCH_DVR_MAX) {
        state.benchDvrHistory.shift();
    }
    saveBenchDvr();
    renderBenchDvr();
}
export function renderBenchDvr() {
    const selA = document.getElementById('dvr_run_a');
    const selB = document.getElementById('dvr_run_b');
    const out = document.getElementById('dvr_diff_out');
    if (selA === null || selB === null || out === null) {
        return;
    }
    const prevA = selA.value;
    const prevB = selB.value;
    selA.textContent = '';
    selB.textContent = '';
    if (state.benchDvrHistory.length === 0) {
        out.innerHTML = '<span class="meta">Run Quick Live Bench to record DVR history (ring of 16).</span>';
        return;
    }
    for (let i = 0; i < state.benchDvrHistory.length; i++) {
        const e = state.benchDvrHistory[i];
        const oa = document.createElement('option');
        oa.value = String(i);
        oa.textContent = e.label + ' · ' + e.decode_tps.toFixed(1) + ' tok/s';
        selA.appendChild(oa);
        const ob = document.createElement('option');
        ob.value = String(i);
        ob.textContent = e.label + ' · ' + e.decode_tps.toFixed(1) + ' tok/s';
        selB.appendChild(ob);
    }
    const idxB = state.benchDvrHistory.length - 1;
    const idxA = Math.max(0, state.benchDvrHistory.length - 2);
    selA.value = prevA !== '' && Number(prevA) < state.benchDvrHistory.length ? prevA : String(idxA);
    selB.value = prevB !== '' && Number(prevB) < state.benchDvrHistory.length ? prevB : String(idxB);
    renderBenchDvrDiff();
}
export function renderBenchDvrDiff() {
    var _a, _b;
    const selA = document.getElementById('dvr_run_a');
    const selB = document.getElementById('dvr_run_b');
    const out = document.getElementById('dvr_diff_out');
    if (selA === null || selB === null || out === null || state.benchDvrHistory.length === 0) {
        return;
    }
    const a = (_a = state.benchDvrHistory[Number(selA.value)]) !== null && _a !== void 0 ? _a : state.benchDvrHistory[0];
    const b = (_b = state.benchDvrHistory[Number(selB.value)]) !== null && _b !== void 0 ? _b : state.benchDvrHistory[state.benchDvrHistory.length - 1];
    const dDec = b.decode_tps - a.decode_tps;
    const dTtft = b.ttft_ms - a.ttft_ms;
    const dPre = b.prefill_tps - a.prefill_tps;
    const fmtSigned = (v, unit, higherBetter) => {
        const sign = v >= 0 ? '+' : '';
        const cls = (higherBetter ? v >= 0 : v <= 0) ? 'diff-pos' : 'diff-neg';
        return '<span class="' + cls + '">' + sign + v.toFixed(1) + ' ' + unit + '</span>';
    };
    out.innerHTML =
        '<span>Δ tok/s: ' + fmtSigned(dDec, 'tok/s', true) + '</span>'
            + '<span>Δ TTFT: ' + fmtSigned(dTtft, 'ms', false) + '</span>'
            + '<span>Δ prefill: ' + fmtSigned(dPre, 'tok/s', true) + '</span>';
}
export async function loadTelemetry() {
    var _a, _b;
    const stateEl = document.getElementById('telemetry_state');
    const slotsBox = document.getElementById('telemetry_slots');
    const recentBox = document.getElementById('telemetry_recent');
    if (stateEl === null || slotsBox === null || recentBox === null) {
        return;
    }
    try {
        const r = await reqRaw('/v1/telemetry', 'GET');
        if (!r.ok) {
            dispatch(Actions.SET_NVML, null);
            await loadCudaVramFallback({ skipTelemetry: true });
            if (state.smCount <= 0) {
                void loadSmCountFallback();
            }
            updateSiliconStrip(null);
            stateEl.textContent = r.status === 404 || r.status === 405
                ? 'not active on this build (HTTP ' + r.status + ')'
                : 'HTTP ' + r.status;
            slotsBox.innerHTML = '<span class="meta">/v1/telemetry not enabled on this engine build.</span>';
            recentBox.innerHTML = '<span class="meta">Upgrade engine or check /admin/benchmark above.</span>';
            if (!telemetryEverLoggedMissing) {
                telemetryEverLoggedMissing = true;
                logLine('/v1/telemetry returned HTTP ' + r.status + ' (gracefully degraded)');
            }
            return;
        }
        const data = JSON.parse(await r.text());
        const nvmlVal = (_b = (_a = data.nvml) !== null && _a !== void 0 ? _a : data.silicon) !== null && _b !== void 0 ? _b : null;
        dispatch(Actions.SET_NVML, nvmlVal);
        const smFromTel = Number(data.sm_count !== undefined ? data.sm_count : (data.gpu_health !== null && typeof data.gpu_health === 'object' ? data.gpu_health.sm_count : NaN));
        if (Number.isFinite(smFromTel) && smFromTel > 0) {
            dispatch(Actions.SET_SM_INFO, { smCount: smFromTel, smPhaseMode: typeof data.sm_phase_mode === 'string' ? data.sm_phase_mode : undefined });
        }
        else if (state.smCount <= 0) {
            void loadSmCountFallback();
        }
        const vramFromTel = parseCudaVramFromTelemetry(data);
        if (vramFromTel !== null) {
            dispatch(Actions.SET_CUDA_VRAM, vramFromTel);
        }
        else if (state.lastNvml === null || !state.lastNvml.available) {
            await loadCudaVramFallback({ skipTelemetry: true });
        }
        updateSiliconStrip(state.lastNvml);
        const slots = Array.isArray(data.active_slots)
            ? data.active_slots
            : (Array.isArray(data.slots)
                ? data.slots
                : (Array.isArray(data.active_jobs) ? data.active_jobs : []));
        const recent = Array.isArray(data.recent_requests)
            ? data.recent_requests
            : (Array.isArray(data.recent)
                ? data.recent
                : (Array.isArray(data.requests) ? data.requests : []));
        stateEl.textContent = String(slots.length) + ' active · ' + String(recent.length) + ' recent';
        renderTelemetrySlots(slots);
        renderTelemetryRecent(recent);
    }
    catch (_e) {
        dispatch(Actions.SET_NVML, null);
        await loadCudaVramFallback({ skipTelemetry: true });
        updateSiliconStrip(null);
        stateEl.textContent = 'unavailable';
        slotsBox.innerHTML = '<span class="meta">/v1/telemetry unreachable.</span>';
        recentBox.innerHTML = '<span class="meta">Will retry on next poll.</span>';
    }
}
// ---------- Overview: One-Click Coding Agent Connect ----------
export function shellQuote(v) {
    return "'" + String(v).replace(/'/g, "'\\''") + "'";
}
export function buildConnectSnippet(agent, unmask) {
    const origin = window.location.origin;
    const model = (state.lastStatus !== null && state.lastStatus.served_name) ? String(state.lastStatus.served_name) : state.servedModelName;
    const rawKey = apiKey();
    const key = rawKey.length > 0 ? ((unmask || state.connectRevealKey) ? rawKey : '********') : 'esv-local';
    if (agent === 'codex') {
        return 'export OPENAI_BASE_URL=' + shellQuote(origin + '/v1') + '\n'
            + 'export OPENAI_API_KEY=' + shellQuote(key) + '\n'
            + 'codex --model ' + shellQuote(model);
    }
    if (agent === 'opencode') {
        const cfg = {
            provider: {
                esv: {
                    npm: '@ai-sdk/openai-compatible',
                    name: 'Engine-Synthesis V',
                    options: {
                        baseURL: origin + '/v1',
                        apiKey: key,
                    },
                    models: {
                        [model]: {
                            name: model,
                        },
                    },
                },
            },
        };
        return JSON.stringify(cfg, null, 2);
    }
    if (agent === 'cline') {
        return 'API Provider: OpenAI Compatible\n'
            + 'Base URL:     ' + origin + '/v1\n'
            + 'API Key:      ' + key + '\n'
            + 'Model ID:     ' + model;
    }
    // default: claude
    return 'export ANTHROPIC_BASE_URL=' + shellQuote(origin) + '\n'
        + 'export ANTHROPIC_API_KEY=' + shellQuote(key) + '\n'
        + 'export ANTHROPIC_MODEL=' + shellQuote(model) + '\n'
        + 'claude --model ' + shellQuote(model);
}
export function renderConnectPanel() {
    const pre = document.getElementById('connect_snippet');
    const target = document.getElementById('connect_target');
    if (pre === null) {
        return;
    }
    const model = (state.lastStatus !== null && state.lastStatus.served_name) ? String(state.lastStatus.served_name) : state.servedModelName;
    if (target !== null) {
        const rawTarget = window.location.origin + ' · ' + model;
        target.textContent = esvFormatLeafPath(rawTarget);
        target.title = rawTarget;
    }
    pre.textContent = buildConnectSnippet(state.activeConnectAgent);
}
export async function pollAll() {
    var _a, _b, _c, _f, _g, _h, _j, _k, _l, _m;
    if (document.hidden || state.pollInFlight) {
        return;
    }
    state.pollInFlight = true;
    try {
        const activePanel = document.querySelector('.tab-panel.active');
        const activeId = activePanel ? activePanel.id : 'tab-overview';
        let metricsRes = { ok: false, status: 0 };
        let statusRes = { ok: false, status: 0 };
        const fetches = [
            pollMetrics().then((res) => { metricsRes = res && typeof res === 'object' ? res : { ok: res === true, status: 0 }; }),
            loadStatus({ skipCudaVramFallback: true }).then((res) => { statusRes = res && typeof res === 'object' ? res : { ok: res === true, status: 0 }; }),
        ];
        if (activeId === 'tab-overview' || (!benchInitialAttempted && (Date.now() - benchLastAttemptAt) >= 30000)) {
            benchLastAttemptAt = Date.now();
            fetches.push(loadBenchmark(), loadTelemetry(), loadExpertHeat());
        }
        await Promise.all(fetches);
        // Do not back off healthy /v1/status and /v1/telemetry polls on /metrics auth-only (401/403) failures.
        const metricsAuthOnly = !metricsRes.ok && (metricsRes.status === 401 || metricsRes.status === 403);
        if (statusRes.ok && (metricsRes.ok || metricsAuthOnly)) {
            esvRecordPollSuccess();
        }
        else {
            esvRecordPollError(state.POLL_MS);
        }
        const m = state.lastMetrics !== null && state.lastMetrics !== void 0 ? state.lastMetrics : {};
        const st = state.lastStatus !== null && state.lastStatus !== void 0 ? state.lastStatus : {};
        const b = state.lastBench !== null && state.lastBench !== void 0 ? state.lastBench : {};
        const decTps = (_b = (_a = b.last_decode_tps) !== null && _a !== void 0 ? _a : m['es_tok_per_sec']) !== null && _b !== void 0 ? _b : 0;
        const activeJobs = (_f = (_c = st.active_jobs) !== null && _c !== void 0 ? _c : m['es_active_jobs']) !== null && _f !== void 0 ? _f : 0;
        const kvUsed = (_h = (_g = st.kv_pages_used) !== null && _g !== void 0 ? _g : m['es_xpool_pages']) !== null && _h !== void 0 ? _h : 0;
        const kvTotal = (_j = st.kv_pages_total) !== null && _j !== void 0 ? _j : 0;
        const kvPct = kvTotal > 0 ? clampPct((kvUsed / kvTotal) * 100) : 0;
        const pfxHits = (_l = (_k = b.radix_prefix_hits) !== null && _k !== void 0 ? _k : m['es_radix_prefix_hits']) !== null && _l !== void 0 ? _l : 0;
        const itlMs = decTps > 0.01 ? (1000.0 / decTps) : ((_m = m['es_itl_ms']) !== null && _m !== void 0 ? _m : 0);
        pushSpark(sparkDecode, decTps);
        pushSpark(sparkSlots, activeJobs);
        pushSpark(sparkKvPct, kvPct);
        pushSpark(sparkPfxHits, pfxHits);
        pushSpark(sparkItl, itlMs);
        updateOverview();
    }
    finally {
        state.pollInFlight = false;
    }
}
export function reschedule() {
    esvStopSseStream();
    const sel = el('interval').value;
    state.paused = sel === 'off';
    if (!state.paused) {
        state.POLL_MS = Number(sel);
        esvSseState.attempts = 0;
        esvSseState.usingFallback = false;
        if (!document.hidden) {
            void esvConnectSseStream();
        }
    }
    esvSyncFallbackPoller();
    showPollStatus();
}
export async function runQuickBench() {
    const btn = el('run_bench');
    btn.disabled = true;
    btn.textContent = 'Running…';
    const t0 = Date.now();
    try {
        const payload = {
            model: state.servedModelName,
            max_tokens: 32,
            temperature: 0.0,
            stream: false,
            messages: [{ role: 'user', content: 'Summarize paged KV caching in one concise sentence.' }],
        };
        await reqJson('/v1/chat/completions', 'POST', JSON.stringify(payload));
        const wallMs = Date.now() - t0;
        logLine('quick live bench finished in ' + String(wallMs) + ' ms');
        await pollAll();
        recordBenchDvr(wallMs);
    }
    catch (e) {
        logLine('quick live bench failed: ' + String(e));
    }
    finally {
        btn.disabled = false;
        btn.textContent = 'Quick Live Bench';
    }
}
