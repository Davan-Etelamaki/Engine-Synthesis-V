import { clampPct, el, fmtBytesExact, fmtCompact, fmtCtx, LAYOUT_MODE_STORAGE_KEY, SPARK_MAX_SAMPLES } from '../core/api-sse.js';
import { Actions, dispatch, state } from '../store/state.js';
import { updateContextFillBar } from './chat.js';
import { renderConnectPanel, renderSmPhaseGrid } from './metrics-telemetry.js';
import { traceTmReschedulePoll } from './trace-treemap.js';

// ---------- module state ----------
export const sparkDecode = [];
export const sparkSlots = [];
export const sparkKvPct = [];
export const sparkPfxHits = [];
export const sparkItl = [];
export function pushSpark(arr, val) {
    arr.push(Number.isFinite(val) ? val : 0);
    if (arr.length > SPARK_MAX_SAMPLES) {
        arr.shift();
    }
}
// ---------- navigation tabs & layout mode ----------
export function readLayoutMode() {
    try {
        const raw = localStorage.getItem(LAYOUT_MODE_STORAGE_KEY);
        if (raw === 'edge' || raw === 'standard' || raw === 'auto') {
            return raw;
        }
    }
    catch (_e) {
        // storage blocked (private mode / sandbox)
    }
    return 'auto';
}
export function esvEnsureOverlayRoot() {
    let root = document.getElementById('esv_overlay_root');
    if (!root) {
        root = document.createElement('div');
        root.id = 'esv_overlay_root';
        root.setAttribute('aria-live', 'polite');
        document.body.appendChild(root);
    }
    return root;
}
export function esvPortalOverlay(node) {
    if (!node || !node.parentNode)
        return node;
    const root = esvEnsureOverlayRoot();
    if (node.parentNode !== root)
        root.appendChild(node);
    return node;
}
export function esvMountAllOverlaysToRoot() {
    const ids = [
        'img_lightbox',
        'img_pose_modal',
        'img_ab_modal',
        'img_shortcuts_modal',
        'img_ac_popup',
        'img_layer_modal',
        'img_ref_preview_modal',
        'img_agent_preview_overlay',
        'trace_tm_tooltip',
    ];
    for (let i = 0; i < ids.length; i++) {
        const elNode = document.getElementById(ids[i]);
        if (elNode)
            esvPortalOverlay(elNode);
    }
}
const EDGE_AUTO_MQ = '(min-width: 1920px) and (max-height: 920px), (min-width: 1800px) and (max-height: 820px), (min-width: 1800px) and (min-aspect-ratio: 24/10), (min-width: 1800px) and (min-aspect-ratio: 21/9)';
let edgeAutoMqBound = false;
export function syncEdgeAutoAttr() {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
        return;
    }
    const mq = window.matchMedia(EDGE_AUTO_MQ);
    if (mq.matches) {
        document.documentElement.setAttribute('data-edge-auto', '1');
    }
    else {
        document.documentElement.removeAttribute('data-edge-auto');
    }
    if (!edgeAutoMqBound && typeof mq.addEventListener === 'function') {
        edgeAutoMqBound = true;
        mq.addEventListener('change', (ev) => {
            if (ev.matches) {
                document.documentElement.setAttribute('data-edge-auto', '1');
            }
            else {
                document.documentElement.removeAttribute('data-edge-auto');
            }
        });
    }
}
export function applyLayoutMode(mode, persist) {
    syncEdgeAutoAttr();
    document.body.classList.toggle('layout-edge', mode === 'edge');
    document.body.classList.toggle('layout-standard', mode === 'standard');
    dispatch(Actions.SET_LAYOUT_MODE, mode);
    const btn = document.getElementById('layout_mode_btn');
    if (btn !== null) {
        const label = mode === 'edge' ? 'Layout: Cockpit'
            : mode === 'standard' ? 'Layout: Standard'
                : 'Layout: Auto';
        btn.textContent = label;
        btn.dataset['layoutMode'] = mode;
        btn.classList.toggle('primary', mode === 'edge');
    }
    if (persist) {
        try {
            localStorage.setItem(LAYOUT_MODE_STORAGE_KEY, mode);
        }
        catch (_e) {
            // storage blocked
        }
    }
}
export function nextLayoutMode(cur) {
    if (cur === 'auto') {
        return 'edge';
    }
    if (cur === 'edge') {
        return 'standard';
    }
    return 'auto';
}
export function switchTab(tabName) {
    const valid = ['overview', 'chat', 'image', 'settings', 'metrics', 'cluster'];
    const target = valid.indexOf(tabName) >= 0 ? tabName : 'overview';
    dispatch(Actions.SET_ACTIVE_TAB, target);
    document.querySelectorAll('.tab-btn').forEach((btn) => {
        const isAct = btn.dataset['tab'] === target;
        btn.classList.toggle('active', isAct);
        btn.setAttribute('aria-selected', isAct ? 'true' : 'false');
    });
    document.querySelectorAll('.tab-panel').forEach((panel) => {
        panel.classList.toggle('active', panel.id === 'tab-' + target);
    });
    if (typeof traceTmReschedulePoll === 'function') {
        traceTmReschedulePoll();
    }
    try {
        sessionStorage.setItem('esv_tab', target);
    }
    catch (_e) { /* ignore */ }
}
// ---------- header status & identity ----------
export function updateHeaderIdentity() {
    var _a, _b;
    const parts = [];
    const model = (state.lastStatus !== null && state.lastStatus.served_name) ? String(state.lastStatus.served_name) : state.servedModelName;
    parts.push(model);
    if (state.lastStatus !== null && state.lastStatus.cache_mode) {
        parts.push(String(state.lastStatus.cache_mode));
    }
    const maxSeq = state.lastStatus !== null && typeof state.lastStatus.max_seq_len === 'number'
        ? state.lastStatus.max_seq_len
        : Number((_a = state.loadedVals['max_seq_len']) !== null && _a !== void 0 ? _a : 0);
    const ctxStr = fmtCtx(maxSeq);
    if (ctxStr.length > 0) {
        parts.push(ctxStr);
    }
    const who = el('who');
    who.textContent = parts.join(' · ');
    who.title = parts.join(' · ') + ' @ ' + location.host;
    const pill = el('status_pill');
    const stText = el('status_text');
    const activeJobs = state.lastStatus !== null && typeof state.lastStatus.active_jobs === 'number'
        ? state.lastStatus.active_jobs
        : (state.lastMetrics !== null ? ((_b = state.lastMetrics['es_active_jobs']) !== null && _b !== void 0 ? _b : 0) : 0);
    if (state.downSince > 0) {
        pill.className = 'pill status-down';
        stText.textContent = 'DOWN';
    }
    else if (state.lastOkAt === 0 && state.lastStatus === null) {
        pill.className = 'pill';
        stText.textContent = 'CONNECTING';
    }
    else if (activeJobs > 0) {
        pill.className = 'pill status-active';
        stText.textContent = 'ACTIVE (' + String(activeJobs) + ')';
    }
    else if (state.lastIdle) {
        pill.className = 'pill status-idle';
        stText.textContent = 'IDLE';
    }
    else {
        pill.className = 'pill status-online';
        stText.textContent = 'ONLINE';
    }
    const chatInfo = document.getElementById('chat_model_info');
    if (chatInfo !== null) {
        chatInfo.textContent = 'model: ' + model + ' · /v1/chat/completions (SSE)';
    }
    renderConnectPanel();
    updateContextFillBar();
}
// ---------- SVG sparklines ----------
export function renderSparkline(svgId, valId, minId, maxId, data, color, unitSuffix, decimals) {
    const svg = document.getElementById(svgId);
    if (svg === null) {
        return;
    }
    const cur = data.length > 0 ? data[data.length - 1] : 0;
    let minV = cur;
    let maxV = cur;
    for (const v of data) {
        if (v < minV)
            minV = v;
        if (v > maxV)
            maxV = v;
    }
    el(valId).textContent = cur.toFixed(decimals) + unitSuffix;
    el(minId).textContent = 'min ' + minV.toFixed(decimals) + unitSuffix;
    el(maxId).textContent = 'max ' + maxV.toFixed(decimals) + unitSuffix;
    const w = 240;
    const h = 54;
    const padY = 5;
    const span = maxV - minV;
    const pts = [];
    const n = data.length;
    if (n === 0) {
        svg.innerHTML = '';
        return;
    }
    for (let i = 0; i < n; i++) {
        const x = n === 1 ? w : (i / (n - 1)) * w;
        const norm = span > 1e-9 ? (data[i] - minV) / span : (data[i] > 0 ? 0.5 : 0.05);
        const y = h - padY - norm * (h - padY * 2);
        pts.push(x.toFixed(1) + ',' + y.toFixed(1));
    }
    const polyPts = pts.join(' ');
    const areaPath = 'M 0,' + h + ' L ' + pts.join(' L ') + ' L ' + w + ',' + h + ' Z';
    const gradId = svgId + '_g';
    svg.innerHTML =
        '<defs><linearGradient id="' + gradId + '" x1="0" y1="0" x2="0" y2="1">'
            + '<stop offset="0%" stop-color="' + color + '" stop-opacity="0.32"/>'
            + '<stop offset="100%" stop-color="' + color + '" stop-opacity="0.02"/>'
            + '</linearGradient></defs>'
            + '<line x1="0" y1="' + (h / 2) + '" x2="' + w + '" y2="' + (h / 2) + '" stroke="#232f44" stroke-dasharray="3,3" stroke-width="1"/>'
            + '<path d="' + areaPath + '" fill="url(#' + gradId + ')"/>'
            + '<polyline points="' + polyPts + '" fill="none" stroke="' + color + '" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"/>';
}
// ---------- Overview KPIs & 3-Tier Memory Hierarchy ----------
export function updateOverview() {
    var _a, _b, _c, _f, _g, _h, _j, _k, _l, _m, _o, _p, _q, _r, _s, _t, _u, _w, _x, _y, _z, _0, _1, _2, _3, _4, _5, _6, _7, _8, _9, _10, _11, _12, _13, _14, _15, _16, _17, _18, _19, _20, _21, _22, _23, _24, _25, _26, _27, _28, _29, _30, _31, _32, _33, _34, _35, _36, _37, _38, _39, _40;
    const m = state.lastMetrics !== null && state.lastMetrics !== void 0 ? state.lastMetrics : {};
    const st = state.lastStatus !== null && state.lastStatus !== void 0 ? state.lastStatus : {};
    const b = state.lastBench !== null && state.lastBench !== void 0 ? state.lastBench : {};
    // 1. Decode throughput
    const decLast = (_b = (_a = b.last_decode_tps) !== null && _a !== void 0 ? _a : m['es_tok_per_sec']) !== null && _b !== void 0 ? _b : 0;
    const decAvg = (_f = (_c = b.avg_decode_tps) !== null && _c !== void 0 ? _c : m['es_tok_per_sec']) !== null && _f !== void 0 ? _f : 0;
    el('kpi_dec_last').textContent = decLast.toFixed(1);
    el('kpi_dec_avg').textContent = decAvg.toFixed(1);
    // 2. Prefill throughput & Queue Drain ETA
    const preLast = (_g = b.last_prefill_tps) !== null && _g !== void 0 ? _g : 0;
    el('kpi_pre_last').textContent = preLast.toFixed(1);
    el('kpi_pre_detail').textContent =
        String((_h = b.last_prefill_tokens) !== null && _h !== void 0 ? _h : 0) + ' tok / ' + ((_j = b.last_prefill_ms) !== null && _j !== void 0 ? _j : 0).toFixed(1) + ' ms';
    const preJobsNow = (_l = (_k = st.prefill_jobs) !== null && _k !== void 0 ? _k : m['es_prefill_jobs']) !== null && _l !== void 0 ? _l : 0;
    const etaBadge = document.getElementById('kpi_pre_eta');
    if (etaBadge !== null) {
        if (preJobsNow > 0) {
            const estMs = ((_m = b.last_prefill_ms) !== null && _m !== void 0 ? _m : 0) > 0
                ? preJobsNow * ((_o = b.last_prefill_ms) !== null && _o !== void 0 ? _o : 0)
                : (preJobsNow * ((_p = b.last_prefill_tokens) !== null && _p !== void 0 ? _p : 1024) / Math.max(preLast, 250)) * 1000;
            const etaSec = estMs / 1000;
            etaBadge.textContent = 'ETA ' + etaSec.toFixed(1) + 's (' + String(preJobsNow) + 'q)';
            etaBadge.className = etaSec > 5 ? 'fault-badge fault-bad' : 'fault-badge fault-ok';
        }
        else {
            etaBadge.textContent = 'queue idle';
            etaBadge.className = 'fault-badge fault-ok';
        }
    }
    // 3. Latency / TTFT
    const ttftLast = (_r = (_q = b.last_ttft_ms) !== null && _q !== void 0 ? _q : m['es_ttft_ms']) !== null && _r !== void 0 ? _r : 0;
    const ttftAvg = (_t = (_s = b.avg_ttft_ms) !== null && _s !== void 0 ? _s : m['es_ttft_ms']) !== null && _t !== void 0 ? _t : 0;
    const reqs = (_w = (_u = b.requests_total) !== null && _u !== void 0 ? _u : st.requests_total) !== null && _w !== void 0 ? _w : 0;
    el('kpi_ttft_last').textContent = ttftLast.toFixed(1);
    el('kpi_ttft_avg').textContent = ttftAvg.toFixed(1);
    el('kpi_reqs').textContent = fmtCompact(reqs);
    // 4. Concurrency & Slots
    const activeJobs = (_y = (_x = st.active_jobs) !== null && _x !== void 0 ? _x : m['es_active_jobs']) !== null && _y !== void 0 ? _y : 0;
    const maxBatch = (_z = st.max_batch_size) !== null && _z !== void 0 ? _z : Number((_0 = state.loadedVals['max_batch_size']) !== null && _0 !== void 0 ? _0 : 0);
    const preJobs = (_2 = (_1 = st.prefill_jobs) !== null && _1 !== void 0 ? _1 : m['es_prefill_jobs']) !== null && _2 !== void 0 ? _2 : 0;
    const decJobs = (_4 = (_3 = st.decode_jobs) !== null && _3 !== void 0 ? _3 : m['es_decode_jobs']) !== null && _4 !== void 0 ? _4 : 0;
    el('kpi_slots').textContent = String(activeJobs) + ' / ' + (maxBatch > 0 ? String(maxBatch) : '–');
    el('kpi_slot_detail').textContent = String(preJobs) + ' prefill · ' + String(decJobs) + ' decode';
    // 5. 3-Tier Prefix Cache
    const pfxHits = (_6 = (_5 = b.radix_prefix_hits) !== null && _5 !== void 0 ? _5 : m['es_radix_prefix_hits']) !== null && _6 !== void 0 ? _6 : 0;
    const pfxToks = (_8 = (_7 = b.radix_prefix_tokens) !== null && _7 !== void 0 ? _7 : m['es_radix_prefix_tokens']) !== null && _8 !== void 0 ? _8 : 0;
    const ramHits = (_11 = (_10 = (_9 = st.prefix_ram_hits) !== null && _9 !== void 0 ? _9 : b.prefix_ram_hits) !== null && _10 !== void 0 ? _10 : (m['es_prefix_ram_hits_total'] !== undefined ? m['es_prefix_ram_hits_total'] : m['es_prefix_ram_hits'])) !== null && _11 !== void 0 ? _11 : 0;
    const diskHits = (_14 = (_13 = (_12 = st.prefix_disk_hits) !== null && _12 !== void 0 ? _12 : b.prefix_disk_hits) !== null && _13 !== void 0 ? _13 : (m['es_prefix_disk_hits_total'] !== undefined ? m['es_prefix_disk_hits_total'] : m['es_prefix_disk_hits'])) !== null && _14 !== void 0 ? _14 : 0;
    el('kpi_pfx_hits').textContent = fmtCompact(pfxHits);
    el('kpi_pfx_detail').textContent =
        fmtCompact(pfxToks) + ' toks · RAM ' + fmtCompact(ramHits) + ' · NVMe ' + fmtCompact(diskHits);
    // 6. Speculative Accept Rate, K/α breakdown & Faulted Jobs
    const accRateRaw = (_16 = (_15 = m['es_draft_accept_rate']) !== null && _15 !== void 0 ? _15 : m['es_draft_acc_rate']) !== null && _16 !== void 0 ? _16 : 0;
    const accPct = accRateRaw <= 1.0 ? accRateRaw * 100.0 : accRateRaw;
    const specAlpha = accRateRaw <= 1.0 ? accRateRaw : accRateRaw / 100.0;
    const specK = (_17 = b.draft_tokens) !== null && _17 !== void 0 ? _17 : Number((_18 = state.loadedVals['draft_tokens']) !== null && _18 !== void 0 ? _18 : 0);
    el('kpi_draft_acc').textContent = accPct.toFixed(1);
    const specKaEl = document.getElementById('kpi_spec_ka');
    if (specKaEl !== null) {
        specKaEl.textContent = 'K=' + String(specK) + ' · α=' + specAlpha.toFixed(2);
    }
    const faults = (_19 = m['es_faulted_jobs_total']) !== null && _19 !== void 0 ? _19 : 0;
    const faultBadge = el('kpi_faults');
    faultBadge.textContent = String(faults);
    faultBadge.className = faults > 0 ? 'fault-badge fault-bad' : 'fault-badge fault-ok';
    // 3-Tier Memory Hierarchy
    el('mem_cache_mode').textContent =
        (st.cache_mode ? 'mode: ' + String(st.cache_mode) : '')
            + (st.page_size ? ' · page=' + String(st.page_size) + ' tok' : '');
    // L1 VRAM KV Pool
    const kvUsed = (_21 = (_20 = st.kv_pages_used) !== null && _20 !== void 0 ? _20 : m['es_xpool_pages']) !== null && _21 !== void 0 ? _21 : 0;
    const kvTotal = (_22 = st.kv_pages_total) !== null && _22 !== void 0 ? _22 : 0;
    const kvFree = (_23 = st.kv_pages_free) !== null && _23 !== void 0 ? _23 : Math.max(0, kvTotal - kvUsed);
    const radixCached = (_26 = (_25 = (_24 = st.radix_cached_pages) !== null && _24 !== void 0 ? _24 : b.radix_cached_pages) !== null && _25 !== void 0 ? _25 : m['es_radix_cached_pages']) !== null && _26 !== void 0 ? _26 : 0;
    const l1Pct = kvTotal > 0 ? clampPct((kvUsed / kvTotal) * 100) : 0;
    el('tier_l1_pct').textContent = kvTotal > 0 ? l1Pct.toFixed(1) + '%' : String(kvUsed) + ' pages';
    el('tier_l1_bar').style.width = l1Pct.toFixed(1) + '%';
    el('tier_l1_pages').textContent = String(kvUsed) + ' / ' + String(kvTotal) + ' pages';
    el('tier_l1_detail').textContent = String(radixCached) + ' radix cached · ' + String(kvFree) + ' free';
    // L2 System RAM Cache
    const ramPages = (_29 = (_28 = (_27 = st.prefix_ram_pages) !== null && _27 !== void 0 ? _27 : b.prefix_ram_pages) !== null && _28 !== void 0 ? _28 : m['es_prefix_ram_pages']) !== null && _29 !== void 0 ? _29 : 0;
    const rawSysKvMb = (_30 = st.sysmem_kv_mb) !== null && _30 !== void 0 ? _30 : (state.loadedVals['sysmem_kv_mb'] !== undefined ? Number(state.loadedVals['sysmem_kv_mb']) : null);
    const rawSysRecMb = (_32 = st.sysmem_recurrent_mb) !== null && _32 !== void 0 ? _32 : (state.loadedVals['sysmem_recurrent_mb'] !== undefined ? Number(state.loadedVals['sysmem_recurrent_mb']) : null);
    const sysKvMb = rawSysKvMb !== null && Number.isFinite(Number(rawSysKvMb)) ? Number(rawSysKvMb) : null;
    const sysRecMb = rawSysRecMb !== null && Number.isFinite(Number(rawSysRecMb)) ? Number(rawSysRecMb) : null;
    const l2Pct = kvTotal > 0 && ramPages > 0 ? clampPct((ramPages / kvTotal) * 100) : 0;
    el('tier_l2_pct').textContent = String(ramPages) + ' pages';
    el('tier_l2_bar').style.width = l2Pct.toFixed(1) + '%';
    el('tier_l2_budget').textContent = 'KV ' + (sysKvMb !== null ? String(sysKvMb) + ' MiB' : 'n/a') + ' · GDN ' + (sysRecMb !== null ? String(sysRecMb) + ' MiB' : 'n/a');
    el('tier_l2_hits').textContent = fmtCompact(ramHits) + ' hits';
    // L3 NVMe DiskTier
    const diskPages = (_36 = (_35 = (_34 = st.prefix_disk_pages) !== null && _34 !== void 0 ? _34 : b.prefix_disk_pages) !== null && _35 !== void 0 ? _35 : m['es_prefix_disk_pages']) !== null && _36 !== void 0 ? _36 : 0;
    const rawDiskBytes = (_38 = (_37 = st.disk_tier_bytes) !== null && _37 !== void 0 ? _37 : b.disk_tier_bytes) !== null && _38 !== void 0 ? _38 : m['es_disk_tier_bytes'];
    const diskBytesKnown = rawDiskBytes !== null && rawDiskBytes !== undefined && Number.isFinite(Number(rawDiskBytes)) && Number(rawDiskBytes) >= 0;
    const diskBytes = diskBytesKnown ? Number(rawDiskBytes) : 0;
    const diskMbUsed = diskBytes / (1024 * 1024);
    const rawDiskBudgetMb = (_39 = st.disk_cache_mb) !== null && _39 !== void 0 ? _39 : (state.loadedVals['disk_cache_mb'] !== undefined ? Number(state.loadedVals['disk_cache_mb']) : null);
    const diskBudgetMb = rawDiskBudgetMb !== null && Number.isFinite(Number(rawDiskBudgetMb)) ? Number(rawDiskBudgetMb) : null;
    const l3Pct = diskBudgetMb !== null && diskBudgetMb > 0 && diskBytesKnown ? clampPct((diskMbUsed / diskBudgetMb) * 100) : 0;
    el('tier_l3_pct').textContent = diskBudgetMb !== null && diskBudgetMb > 0 && diskBytesKnown ? l3Pct.toFixed(1) + '%' : fmtBytesExact(diskBytesKnown ? diskBytes : null);
    el('tier_l3_bar').style.width = l3Pct.toFixed(1) + '%';
    el('tier_l3_budget').textContent =
        fmtBytesExact(diskBytesKnown ? diskBytes : null) + ' / ' + (diskBudgetMb !== null ? String(diskBudgetMb) + ' MiB' : 'n/a') + ' · ' + String(diskPages) + ' pages';
    el('tier_l3_hits').textContent = fmtCompact(diskHits) + ' hits';
    // Honest 4-line KV byte accounting: hot/working/resident_index/host/disk/evicted/dropped/encrypted (n/a when absent)
    const rawVramKvBytes = st.kv_vram_bytes !== undefined ? st.kv_vram_bytes : m['es_kv_vram_bytes'];
    const rawResIdxBytes = st.radix_index_bytes !== undefined ? st.radix_index_bytes : m['es_radix_index_bytes'];
    const rawDroppedTok = st.dropped_tokens !== undefined ? st.dropped_tokens : (b.dropped_tokens !== undefined ? b.dropped_tokens : m['es_kv_dropped_tokens_total']);
    const rawEvictedPages = st.evicted_pages !== undefined
        ? st.evicted_pages
        : (m['es_kv_evictions_total'] !== undefined ? m['es_kv_evictions_total'] : m['es_xpool_evictions_total']);
    const rawEnc = st.kv_encrypted !== undefined ? st.kv_encrypted : (st.disk_encrypted !== undefined ? st.disk_encrypted : (m['es_disk_tier_encrypted'] !== undefined ? m['es_disk_tier_encrypted'] : m['es_kv_encrypted']));
    const encTxt = rawEnc === undefined || rawEnc === null ? 'n/a' : ((rawEnc === true || rawEnc === 1 || rawEnc === 'true') ? 'yes' : 'no');
    const acct1 = document.getElementById('tier_acct_l1');
    const acct2 = document.getElementById('tier_acct_l2');
    const acct3 = document.getElementById('tier_acct_l3');
    const acct4 = document.getElementById('tier_acct_l4');
    if (acct1 !== null) {
        acct1.textContent = 'hot: ' + fmtBytesExact(rawVramKvBytes) + ' · working: ' + String(kvUsed) + '/' + (kvTotal > 0 ? String(kvTotal) : 'n/a') + 'p (' + String(kvFree) + ' free)';
    }
    if (acct2 !== null) {
        acct2.textContent = 'resident_index: ' + String(radixCached) + 'p (' + fmtBytesExact(rawResIdxBytes) + ') · host: ' + String(ramPages) + 'p (KV ' + (sysKvMb !== null ? String(sysKvMb) : 'n/a') + ' / GDN ' + (sysRecMb !== null ? String(sysRecMb) : 'n/a') + ' MiB)';
    }
    if (acct3 !== null) {
        acct3.textContent = 'disk: ' + fmtBytesExact(diskBytesKnown ? diskBytes : null) + ' / ' + (diskBudgetMb !== null ? String(diskBudgetMb) + ' MiB' : 'n/a') + ' (' + String(diskPages) + 'p)';
    }
    if (acct4 !== null) {
        const hasEvicted = rawEvictedPages !== null && rawEvictedPages !== undefined && Number.isFinite(Number(rawEvictedPages));
        const hasDropped = rawDroppedTok !== null && rawDroppedTok !== undefined && Number.isFinite(Number(rawDroppedTok));
        const parts = [];
        if (hasEvicted) {
            parts.push('evicted: ' + String(rawEvictedPages) + 'p');
        }
        if (hasDropped && (!hasEvicted || Number(rawDroppedTok) > 0)) {
            parts.push('dropped: ' + String(rawDroppedTok) + ' tok');
        }
        const evictTxt = parts.length > 0 ? parts.join(' · ') : 'dropped: n/a';
        acct4.textContent = evictTxt + ' · encrypted: ' + encTxt;
    }
    // Render sparklines
    renderSparkline('sp_dec_svg', 'sp_dec_val', 'sp_dec_min', 'sp_dec_max', sparkDecode, '#38bdf8', '', 1);
    renderSparkline('sp_slot_svg', 'sp_slot_val', 'sp_slot_min', 'sp_slot_max', sparkSlots, '#10b981', '', 0);
    renderSparkline('sp_kv_svg', 'sp_kv_val', 'sp_kv_min', 'sp_kv_max', sparkKvPct, '#a78bfa', '%', 1);
    renderSparkline('sp_pfx_svg', 'sp_pfx_val', 'sp_pfx_min', 'sp_pfx_max', sparkPfxHits, '#f59e0b', '', 0);
    renderSparkline('sp_itl_svg', 'sp_itl_val', 'sp_itl_min', 'sp_itl_max', sparkItl, '#f43f5e', ' ms', 1);
    renderSmPhaseGrid(preJobs, decJobs, state.lastNvml === null || state.lastNvml === void 0 ? void 0 : state.lastNvml.gpu_util_pct);
}
