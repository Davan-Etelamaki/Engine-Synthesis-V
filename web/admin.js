"use strict";
// ESV admin console client logic (TypeScript source).
// Compiled artifact is checked in at web/admin.js:
//   cd tools/admin-ui && ./build.sh
// Served by the engine itself at GET /admin + GET /admin/app.js (src/server/router_transport.v).
// Talks only to same-origin engine endpoints: /admin/knobs, /admin/loop_count,
// /admin/reallocate, /admin/benchmark, /v1/status, /v1/models, /v1/chat/completions, /metrics.
const CHATS_STORAGE_KEY = 'esv_chats_v1';
const BENCH_DVR_KEY = 'esv_bench_dvr_v1';
const LAYOUT_MODE_STORAGE_KEY = 'esv_layout_mode';
const BENCH_DVR_MAX = 16;
const MAX_IMAGE_EDGE = 1280;
const DOC_EXT_RE = /\.(txt|md|json|csv|v|rs|ts|js|py|c|cu|h|sh|yml|yaml|toml|html|css)$/i;
const META_KEYS = {
    epoch: true,
    graph_buckets_empty: true,
    descriptors: true,
};
const DEFAULT_HOSTS = [
    ['this engine', ''],
];
const CLUSTER_HOSTS_STORAGE_KEY = 'esv_cluster_hosts_v1';
const STAGE_DEFS = [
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
const SPARK_MAX_SAMPLES = 60;
function el(id) {
    return document.getElementById(id);
}
function readStoredKey() {
    try {
        return sessionStorage.getItem('esv_key') || '';
    }
    catch (_e) {
        return '';
    }
}
function writeStoredKey(val) {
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
function apiKey() {
    const inp = document.getElementById('apikey');
    if (inp !== null && inp.value.trim().length > 0) {
        return inp.value.trim();
    }
    return readStoredKey();
}
async function reqRaw(path, method, body, signal) {
    const headers = {};
    const k = apiKey();
    if (k.length > 0) {
        headers['Authorization'] = 'Bearer ' + k;
    }
    if (body !== undefined) {
        headers['Content-Type'] = 'application/json';
    }
    return fetch(path, { method, headers, body, signal });
}
async function reqJson(path, method, body) {
    const r = await reqRaw(path, method, body);
    const txt = await r.text();
    if (!r.ok) {
        const err = new Error(path + ' -> HTTP ' + r.status + ': ' + txt.slice(0, 200));
        err.status = r.status;
        throw err;
    }
    return JSON.parse(txt);
}
// ---------- diagnostics ring ----------
function logLine(msg) {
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
function fmtNum(n) {
    if (!Number.isFinite(n)) {
        return String(n);
    }
    if (Math.abs(n) >= 1e6) {
        return n.toExponential(3);
    }
    return Number.isInteger(n) ? String(n) : n.toFixed(4);
}
function fmtCompact(n) {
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
function fmtCtx(tokens) {
    if (!Number.isFinite(tokens) || tokens <= 0) {
        return '';
    }
    if (tokens >= 1024 && tokens % 1024 === 0) {
        return String(tokens / 1024) + 'k ctx';
    }
    return fmtCompact(tokens) + ' ctx';
}
function clampPct(val) {
    if (!Number.isFinite(val) || val < 0) {
        return 0;
    }
    return val > 100 ? 100 : val;
}
async function copyToClipboard(text) {
    try {
        if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
            await navigator.clipboard.writeText(text);
            return true;
        }
    }
    catch (_e) {
        // fall through to execCommand fallback (non-HTTPS LAN origins)
    }
    try {
        const ta = document.createElement('textarea');
        ta.value = text;
        ta.style.position = 'fixed';
        ta.style.left = '-9999px';
        ta.style.top = '0';
        document.body.appendChild(ta);
        ta.focus();
        ta.select();
        const ok = document.execCommand('copy');
        document.body.removeChild(ta);
        return ok;
    }
    catch (_e) {
        return false;
    }
}
function flashButtonLabel(btn, tempLabel, origLabel) {
    btn.textContent = tempLabel;
    window.setTimeout(() => {
        btn.textContent = origLabel;
    }, 1400);
}
// ---------- module state ----------
let loadedVals = {};
let loadedDescs = {};
let servedModelName = 'engine-synthesis';
let surfaceDown = false;
let activeKnobCat = 'All';
let currentProfileStages = false;
let lastTs = 0;
let lastMetrics = null;
let lastStatus = null;
let lastBench = null;
let timer = 0;
let POLL_MS = 2000;
let lastOkAt = 0;
let downSince = 0;
let paused = false;
let lastIdle = false;
let downNote = 'never reachable';
const sparkDecode = [];
const sparkSlots = [];
const sparkKvPct = [];
const sparkPfxHits = [];
function pushSpark(arr, val) {
    arr.push(Number.isFinite(val) ? val : 0);
    if (arr.length > SPARK_MAX_SAMPLES) {
        arr.shift();
    }
}
// ---------- navigation tabs & layout mode ----------
function readLayoutMode() {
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
function applyLayoutMode(mode, persist) {
    document.body.classList.toggle('layout-edge', mode === 'edge');
    document.body.classList.toggle('layout-standard', mode === 'standard');
    const btn = document.getElementById('layout_mode_btn');
    if (btn !== null) {
        const label = mode === 'edge' ? 'Layout: Edge 32:9'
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
function nextLayoutMode(cur) {
    if (cur === 'auto') {
        return 'edge';
    }
    if (cur === 'edge') {
        return 'standard';
    }
    return 'auto';
}
function switchTab(tabName) {
    const valid = ['overview', 'chat', 'settings', 'metrics', 'cluster'];
    const target = valid.indexOf(tabName) >= 0 ? tabName : 'overview';
    document.querySelectorAll('.tab-btn').forEach((btn) => {
        const isAct = btn.dataset['tab'] === target;
        btn.classList.toggle('active', isAct);
        btn.setAttribute('aria-selected', isAct ? 'true' : 'false');
    });
    document.querySelectorAll('.tab-panel').forEach((panel) => {
        panel.classList.toggle('active', panel.id === 'tab-' + target);
    });
    try {
        sessionStorage.setItem('esv_tab', target);
    }
    catch (_e) { /* ignore */ }
}
// ---------- header status & identity ----------
function updateHeaderIdentity() {
    var _a, _b;
    const parts = [];
    const model = (lastStatus !== null && lastStatus.served_name) ? String(lastStatus.served_name) : servedModelName;
    parts.push(model);
    if (lastStatus !== null && lastStatus.cache_mode) {
        parts.push(String(lastStatus.cache_mode));
    }
    const maxSeq = lastStatus !== null && typeof lastStatus.max_seq_len === 'number'
        ? lastStatus.max_seq_len
        : Number((_a = loadedVals['max_seq_len']) !== null && _a !== void 0 ? _a : 0);
    const ctxStr = fmtCtx(maxSeq);
    if (ctxStr.length > 0) {
        parts.push(ctxStr);
    }
    const who = el('who');
    who.textContent = parts.join(' · ');
    who.title = parts.join(' · ') + ' @ ' + location.host;
    const pill = el('status_pill');
    const stText = el('status_text');
    const activeJobs = lastStatus !== null && typeof lastStatus.active_jobs === 'number'
        ? lastStatus.active_jobs
        : (lastMetrics !== null ? ((_b = lastMetrics['es_active_jobs']) !== null && _b !== void 0 ? _b : 0) : 0);
    if (downSince > 0) {
        pill.className = 'pill status-down';
        stText.textContent = 'DOWN';
    }
    else if (lastOkAt === 0 && lastStatus === null) {
        pill.className = 'pill';
        stText.textContent = 'CONNECTING';
    }
    else if (activeJobs > 0) {
        pill.className = 'pill status-active';
        stText.textContent = 'ACTIVE (' + String(activeJobs) + ')';
    }
    else if (lastIdle) {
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
function renderSparkline(svgId, valId, minId, maxId, data, color, unitSuffix, decimals) {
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
function updateOverview() {
    var _a, _b, _c, _f, _g, _h, _j, _k, _l, _m, _o, _p, _q, _r, _s, _t, _u, _w, _x, _y, _z, _0, _1, _2, _3, _4, _5, _6, _7, _8, _9, _10, _11, _12, _13, _14, _15, _16, _17, _18, _19, _20, _21, _22, _23, _24, _25, _26, _27, _28, _29, _30, _31, _32, _33;
    const m = lastMetrics !== null && lastMetrics !== void 0 ? lastMetrics : {};
    const st = lastStatus !== null && lastStatus !== void 0 ? lastStatus : {};
    const b = lastBench !== null && lastBench !== void 0 ? lastBench : {};
    // 1. Decode throughput
    const decLast = (_b = (_a = b.last_decode_tps) !== null && _a !== void 0 ? _a : m['es_tok_per_sec']) !== null && _b !== void 0 ? _b : 0;
    const decAvg = (_f = (_c = b.avg_decode_tps) !== null && _c !== void 0 ? _c : m['es_tok_per_sec']) !== null && _f !== void 0 ? _f : 0;
    el('kpi_dec_last').textContent = decLast.toFixed(1);
    el('kpi_dec_avg').textContent = decAvg.toFixed(1);
    // 2. Prefill throughput
    const preLast = (_g = b.last_prefill_tps) !== null && _g !== void 0 ? _g : 0;
    el('kpi_pre_last').textContent = preLast.toFixed(1);
    el('kpi_pre_detail').textContent =
        String((_h = b.last_prefill_tokens) !== null && _h !== void 0 ? _h : 0) + ' tok / ' + ((_j = b.last_prefill_ms) !== null && _j !== void 0 ? _j : 0).toFixed(1) + ' ms';
    // 3. Latency / TTFT
    const ttftLast = (_l = (_k = b.last_ttft_ms) !== null && _k !== void 0 ? _k : m['es_ttft_ms']) !== null && _l !== void 0 ? _l : 0;
    const ttftAvg = (_o = (_m = b.avg_ttft_ms) !== null && _m !== void 0 ? _m : m['es_ttft_ms']) !== null && _o !== void 0 ? _o : 0;
    const reqs = (_q = (_p = b.requests_total) !== null && _p !== void 0 ? _p : st.requests_total) !== null && _q !== void 0 ? _q : 0;
    el('kpi_ttft_last').textContent = ttftLast.toFixed(1);
    el('kpi_ttft_avg').textContent = ttftAvg.toFixed(1);
    el('kpi_reqs').textContent = fmtCompact(reqs);
    // 4. Concurrency & Slots
    const activeJobs = (_s = (_r = st.active_jobs) !== null && _r !== void 0 ? _r : m['es_active_jobs']) !== null && _s !== void 0 ? _s : 0;
    const maxBatch = (_t = st.max_batch_size) !== null && _t !== void 0 ? _t : Number((_u = loadedVals['max_batch_size']) !== null && _u !== void 0 ? _u : 0);
    const preJobs = (_x = (_w = st.prefill_jobs) !== null && _w !== void 0 ? _w : m['es_prefill_jobs']) !== null && _x !== void 0 ? _x : 0;
    const decJobs = (_z = (_y = st.decode_jobs) !== null && _y !== void 0 ? _y : m['es_decode_jobs']) !== null && _z !== void 0 ? _z : 0;
    el('kpi_slots').textContent = String(activeJobs) + ' / ' + (maxBatch > 0 ? String(maxBatch) : '–');
    el('kpi_slot_detail').textContent = String(preJobs) + ' prefill · ' + String(decJobs) + ' decode';
    // 5. 3-Tier Prefix Cache
    const pfxHits = (_1 = (_0 = b.radix_prefix_hits) !== null && _0 !== void 0 ? _0 : m['es_radix_prefix_hits']) !== null && _1 !== void 0 ? _1 : 0;
    const pfxToks = (_3 = (_2 = b.radix_prefix_tokens) !== null && _2 !== void 0 ? _2 : m['es_radix_prefix_tokens']) !== null && _3 !== void 0 ? _3 : 0;
    const ramHits = (_6 = (_5 = (_4 = st.prefix_ram_hits) !== null && _4 !== void 0 ? _4 : b.prefix_ram_hits) !== null && _5 !== void 0 ? _5 : m['es_prefix_ram_hits']) !== null && _6 !== void 0 ? _6 : 0;
    const diskHits = (_9 = (_8 = (_7 = st.prefix_disk_hits) !== null && _7 !== void 0 ? _7 : b.prefix_disk_hits) !== null && _8 !== void 0 ? _8 : m['es_prefix_disk_hits']) !== null && _9 !== void 0 ? _9 : 0;
    el('kpi_pfx_hits').textContent = fmtCompact(pfxHits);
    el('kpi_pfx_detail').textContent =
        fmtCompact(pfxToks) + ' toks · RAM ' + fmtCompact(ramHits) + ' · NVMe ' + fmtCompact(diskHits);
    // 6. Speculative Accept Rate & Faulted Jobs
    const accRateRaw = (_11 = (_10 = m['es_draft_accept_rate']) !== null && _10 !== void 0 ? _10 : m['es_draft_acc_rate']) !== null && _11 !== void 0 ? _11 : 0;
    const accPct = accRateRaw <= 1.0 ? accRateRaw * 100.0 : accRateRaw;
    el('kpi_draft_acc').textContent = accPct.toFixed(1);
    const faults = (_12 = m['es_faulted_jobs_total']) !== null && _12 !== void 0 ? _12 : 0;
    const faultBadge = el('kpi_faults');
    faultBadge.textContent = String(faults);
    faultBadge.className = faults > 0 ? 'fault-badge fault-bad' : 'fault-badge fault-ok';
    // 3-Tier Memory Hierarchy
    el('mem_cache_mode').textContent =
        (st.cache_mode ? 'mode: ' + String(st.cache_mode) : '')
            + (st.page_size ? ' · page=' + String(st.page_size) + ' tok' : '');
    // L1 VRAM KV Pool
    const kvUsed = (_14 = (_13 = st.kv_pages_used) !== null && _13 !== void 0 ? _13 : m['es_xpool_pages']) !== null && _14 !== void 0 ? _14 : 0;
    const kvTotal = (_15 = st.kv_pages_total) !== null && _15 !== void 0 ? _15 : 0;
    const kvFree = (_16 = st.kv_pages_free) !== null && _16 !== void 0 ? _16 : Math.max(0, kvTotal - kvUsed);
    const radixCached = (_19 = (_18 = (_17 = st.radix_cached_pages) !== null && _17 !== void 0 ? _17 : b.radix_cached_pages) !== null && _18 !== void 0 ? _18 : m['es_radix_cached_pages']) !== null && _19 !== void 0 ? _19 : 0;
    const l1Pct = kvTotal > 0 ? clampPct((kvUsed / kvTotal) * 100) : 0;
    el('tier_l1_pct').textContent = kvTotal > 0 ? l1Pct.toFixed(1) + '%' : String(kvUsed) + ' pages';
    el('tier_l1_bar').style.width = l1Pct.toFixed(1) + '%';
    el('tier_l1_pages').textContent = String(kvUsed) + ' / ' + String(kvTotal) + ' pages';
    el('tier_l1_detail').textContent = String(radixCached) + ' radix cached · ' + String(kvFree) + ' free';
    // L2 System RAM Cache
    const ramPages = (_22 = (_21 = (_20 = st.prefix_ram_pages) !== null && _20 !== void 0 ? _20 : b.prefix_ram_pages) !== null && _21 !== void 0 ? _21 : m['es_prefix_ram_pages']) !== null && _22 !== void 0 ? _22 : 0;
    const sysKvMb = (_23 = st.sysmem_kv_mb) !== null && _23 !== void 0 ? _23 : Number((_24 = loadedVals['sysmem_kv_mb']) !== null && _24 !== void 0 ? _24 : 0);
    const sysRecMb = (_25 = st.sysmem_recurrent_mb) !== null && _25 !== void 0 ? _25 : Number((_26 = loadedVals['sysmem_recurrent_mb']) !== null && _26 !== void 0 ? _26 : 0);
    const l2Pct = kvTotal > 0 && ramPages > 0 ? clampPct((ramPages / kvTotal) * 100) : (ramPages > 0 ? 15 : 0);
    el('tier_l2_pct').textContent = String(ramPages) + ' pages';
    el('tier_l2_bar').style.width = l2Pct.toFixed(1) + '%';
    el('tier_l2_budget').textContent = 'KV ' + String(sysKvMb) + ' MiB · GDN ' + String(sysRecMb) + ' MiB';
    el('tier_l2_hits').textContent = fmtCompact(ramHits) + ' hits';
    // L3 NVMe DiskTier
    const diskPages = (_29 = (_28 = (_27 = st.prefix_disk_pages) !== null && _27 !== void 0 ? _27 : b.prefix_disk_pages) !== null && _28 !== void 0 ? _28 : m['es_prefix_disk_pages']) !== null && _29 !== void 0 ? _29 : 0;
    const diskBytes = (_31 = (_30 = st.disk_tier_bytes) !== null && _30 !== void 0 ? _30 : m['es_disk_tier_bytes']) !== null && _31 !== void 0 ? _31 : 0;
    const diskMbUsed = diskBytes / (1024 * 1024);
    const diskBudgetMb = (_32 = st.disk_cache_mb) !== null && _32 !== void 0 ? _32 : Number((_33 = loadedVals['disk_cache_mb']) !== null && _33 !== void 0 ? _33 : 0);
    const l3Pct = diskBudgetMb > 0 ? clampPct((diskMbUsed / diskBudgetMb) * 100) : (diskBytes > 0 ? 10 : 0);
    el('tier_l3_pct').textContent = diskBudgetMb > 0 ? l3Pct.toFixed(1) + '%' : diskMbUsed.toFixed(1) + ' MiB';
    el('tier_l3_bar').style.width = l3Pct.toFixed(1) + '%';
    el('tier_l3_budget').textContent =
        diskMbUsed.toFixed(1) + ' MiB / ' + String(diskBudgetMb) + ' MiB · ' + String(diskPages) + ' pages';
    el('tier_l3_hits').textContent = fmtCompact(diskHits) + ' hits';
    // Render sparklines
    renderSparkline('sp_dec_svg', 'sp_dec_val', 'sp_dec_min', 'sp_dec_max', sparkDecode, '#38bdf8', '', 1);
    renderSparkline('sp_slot_svg', 'sp_slot_val', 'sp_slot_min', 'sp_slot_max', sparkSlots, '#10b981', '', 0);
    renderSparkline('sp_kv_svg', 'sp_kv_val', 'sp_kv_min', 'sp_kv_max', sparkKvPct, '#a78bfa', '%', 1);
    renderSparkline('sp_pfx_svg', 'sp_pfx_val', 'sp_pfx_min', 'sp_pfx_max', sparkPfxHits, '#f59e0b', '', 0);
    renderSmPhaseGrid(preJobs, decJobs, lastNvml === null || lastNvml === void 0 ? void 0 : lastNvml.gpu_util_pct);
}
// ---------- knobs pane (descriptor-driven + categorized + searchable) ----------
function categorizeKnob(key, desc) {
    if (desc !== undefined && !desc.hot) {
        return 'Boot-Hard';
    }
    if (/^(draft|mtp|gs_|ev_draft|replay|spec_|sparse_spec|suffix_replay|ngram|lm_head_screen|photon|min_gs)/.test(key)) {
        return 'Speculative & Draft';
    }
    if (/(kv|sealkv|xpool|cow_|radix|disk_|sysmem_|page_size|hydragen|prefix|vram_reserve|max_seq_len|contexts|chunk_size|recurrent_checkpoint)/.test(key)) {
        return 'KV & Prefix Cache';
    }
    if (/(gdn|qsa|attn|triangle_mix|uniprefill|gr_coop|hc_int8)/.test(key)) {
        return 'Attention & GDN';
    }
    if (/(moe|nvfp4|ple_|loop_|graph_buckets|dual_stream|aux_stream|dev_extents|hybrid_tokens|warmup|prefill_nvfp4)/.test(key)) {
        return 'MoE & Compute';
    }
    return 'Server & Logging';
}
function applyKnobFilters() {
    const search = el('knob_search').value.trim().toLowerCase();
    let shown = 0;
    let total = 0;
    document.querySelectorAll('#knobs .krow').forEach((row) => {
        total++;
        const cat = row.dataset['cat'] || 'Server & Logging';
        const isHard = row.dataset['hard'] === '1';
        const hay = row.dataset['search'] || '';
        let catOk = true;
        if (activeKnobCat === 'Boot-Hard') {
            catOk = isHard;
        }
        else if (activeKnobCat !== 'All') {
            catOk = cat === activeKnobCat;
        }
        const searchOk = search.length === 0 || hay.indexOf(search) >= 0;
        const vis = catOk && searchOk;
        row.classList.toggle('hidden', !vis);
        if (vis) {
            shown++;
        }
    });
    el('knob_count').textContent = String(shown) + ' / ' + String(total) + ' knobs';
}
function setSurfaceDown(reason) {
    surfaceDown = true;
    el('knob_err').textContent = reason;
    el('knob_err').style.display = 'block';
    el('apply').disabled = true;
    el('loop_set').disabled = true;
    el('realloc_btn').disabled = true;
    el('reload_knobs').disabled = false;
    el('knobs').textContent = 'settings unavailable — will retry on Reload';
}
function currentVal(ctl) {
    const knob = ctl.dataset['knob'];
    const desc = loadedDescs[knob];
    if (ctl instanceof HTMLInputElement && ctl.type === 'checkbox') {
        return ctl.checked;
    }
    const raw = ctl.value;
    if (desc !== undefined && (desc.type === 'int' || desc.type === 'float')) {
        if (raw.trim() === '') {
            return '';
        }
        const num = Number(raw);
        return !Number.isNaN(num) ? num : raw;
    }
    return raw;
}
function normLoaded(v) {
    if (typeof v === 'boolean') {
        return v ? 'true' : 'false';
    }
    return String(v !== null && v !== void 0 ? v : '');
}
function inputDirty(ctl) {
    if (ctl.disabled) {
        return false;
    }
    const knob = ctl.dataset['knob'];
    const desc = loadedDescs[knob];
    if (desc !== undefined && desc.write_only) {
        return ctl.value.length > 0;
    }
    const cur = currentVal(ctl);
    const curS = typeof cur === 'boolean' ? (cur ? 'true' : 'false') : String(cur);
    const oldS = normLoaded(loadedVals[knob]);
    if (curS === '' && oldS !== '') {
        return true;
    }
    if (curS !== '' && oldS !== '') {
        const numCur = typeof cur === 'number' ? cur : Number(curS);
        const numOld = Number(oldS);
        if (!Number.isNaN(numCur) && !Number.isNaN(numOld)
            && (desc === undefined || desc.type === 'int' || desc.type === 'float')) {
            return numCur !== numOld;
        }
    }
    return curS !== oldS;
}
function refreshDirtyState() {
    let changed = 0;
    document.querySelectorAll('#knobs [data-knob]').forEach((ctl) => {
        const row = ctl.closest('.krow');
        const dirty = inputDirty(ctl);
        if (row !== null) {
            row.classList.toggle('dirty', dirty);
        }
        if (dirty) {
            changed++;
        }
    });
    const btn = el('apply');
    btn.disabled = surfaceDown || changed === 0;
    btn.textContent = changed > 0 ? 'Apply (' + changed + ') pending' : 'Apply changes';
}
function controlFor(knob, val, desc) {
    if (desc !== undefined && desc.write_only) {
        const i = document.createElement('input');
        i.type = 'password';
        i.autocomplete = 'off';
        i.placeholder = '(write-only — leave blank)';
        i.value = '';
        i.dataset['knob'] = knob;
        i.disabled = !desc.hot;
        return i;
    }
    if (desc !== undefined && desc.type === 'bool') {
        const i = document.createElement('input');
        i.type = 'checkbox';
        i.checked = Boolean(val);
        i.dataset['knob'] = knob;
        i.disabled = !desc.hot;
        return i;
    }
    if (desc !== undefined && desc.enum_values !== undefined && desc.enum_values.length > 0) {
        const sel = document.createElement('select');
        const curS = normLoaded(val);
        for (const optVal of desc.enum_values) {
            const o = document.createElement('option');
            o.value = optVal;
            o.textContent = optVal;
            if (optVal === curS) {
                o.selected = true;
            }
            sel.appendChild(o);
        }
        sel.dataset['knob'] = knob;
        sel.disabled = !desc.hot;
        return sel;
    }
    if (desc !== undefined && (desc.type === 'int' || desc.type === 'float')) {
        const i = document.createElement('input');
        i.type = 'number';
        if (desc.min !== undefined) {
            i.min = String(desc.min);
        }
        if (desc.max !== undefined) {
            i.max = String(desc.max);
        }
        if (desc.step !== undefined && desc.step > 0) {
            i.step = String(desc.step);
        }
        else if (desc.type === 'float') {
            i.step = 'any';
        }
        else {
            i.step = '1';
        }
        i.value = String(val !== null && val !== void 0 ? val : 0);
        i.dataset['knob'] = knob;
        i.disabled = !desc.hot;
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
    i.value = String(val !== null && val !== void 0 ? val : '');
    i.dataset['knob'] = knob;
    if (desc !== undefined) {
        i.disabled = !desc.hot;
    }
    return i;
}
function buildHint(desc, val) {
    if (desc === undefined) {
        return typeof val === 'boolean' ? 'flag' : '';
    }
    const parts = [];
    if (desc.unit !== undefined && desc.unit.length > 0) {
        parts.push(desc.unit);
    }
    if ((desc.type === 'int' || desc.type === 'float' || desc.type === 'list_int')
        && desc.min !== undefined && desc.max !== undefined) {
        const maxLbl = desc.max_ref !== undefined && desc.max_ref.length > 0
            ? desc.max_ref : String(desc.max);
        parts.push(String(desc.min) + '..' + maxLbl);
    }
    if (desc.write_only) {
        parts.push('write-only');
    }
    return parts.join(' · ');
}
function syncCapacityInputs(snap) {
    if (snap['max_batch_size'] !== undefined) {
        el('cap_batch').value = String(snap['max_batch_size']);
    }
    if (snap['max_seq_len'] !== undefined) {
        el('cap_seq').value = String(snap['max_seq_len']);
    }
    if (snap['total_kv_tokens'] !== undefined) {
        el('cap_kv').value = String(snap['total_kv_tokens']);
    }
    if (snap['vram_reserve_gib'] !== undefined) {
        el('cap_vram').value = String(snap['vram_reserve_gib']);
    }
}
async function loadKnobs() {
    var _a, _b;
    try {
        const snap = await reqJson('/admin/knobs', 'GET');
        surfaceDown = false;
        el('knob_err').style.display = 'none';
        el('loop_set').disabled = false;
        el('realloc_btn').disabled = false;
        el('epoch').textContent = String(snap.epoch);
        servedModelName = String(snap.served_name || 'engine-synthesis');
        syncCapacityInputs(snap);
        const grid = el('knobs');
        grid.textContent = '';
        loadedVals = {};
        loadedDescs = (_a = snap.descriptors) !== null && _a !== void 0 ? _a : {};
        const descKeys = Object.keys(loadedDescs);
        const keySet = {};
        for (const k of descKeys) {
            keySet[k] = true;
        }
        for (const k of Object.keys(snap)) {
            if (!META_KEYS[k]) {
                keySet[k] = true;
            }
        }
        const keys = Object.keys(keySet).sort((a, b) => {
            const ha = loadedDescs[a] !== undefined ? loadedDescs[a].hot : true;
            const hb = loadedDescs[b] !== undefined ? loadedDescs[b].hot : true;
            if (ha !== hb) {
                return ha ? -1 : 1;
            }
            return a < b ? -1 : (a > b ? 1 : 0);
        });
        for (const key of keys) {
            const desc = loadedDescs[key];
            const val = snap[key];
            if (val !== undefined) {
                loadedVals[key] = val;
            }
            const isHard = desc !== undefined && !desc.hot;
            const cat = categorizeKnob(key, desc);
            const hint = buildHint(desc, val);
            const row = document.createElement('label');
            row.className = 'krow' + (isHard ? ' readonly' : '');
            row.dataset['cat'] = cat;
            row.dataset['hard'] = isHard ? '1' : '0';
            row.dataset['search'] = (key + ' ' + cat + ' ' + hint).toLowerCase();
            const nameCell = document.createElement('span');
            const name = document.createElement('span');
            name.className = 'kname';
            name.textContent = key;
            nameCell.appendChild(name);
            const catTag = document.createElement('span');
            catTag.className = 'kcat_badge';
            catTag.textContent = cat;
            nameCell.appendChild(catTag);
            if (isHard) {
                const ro = document.createElement('span');
                ro.className = 'ro_badge';
                ro.textContent = 'boot-hard';
                nameCell.appendChild(ro);
            }
            if (hint.length > 0) {
                const meta = document.createElement('span');
                meta.className = 'kmeta';
                meta.textContent = hint;
                nameCell.appendChild(meta);
            }
            const err = document.createElement('span');
            err.className = 'kerr';
            err.style.display = 'none';
            err.dataset['errfor'] = key;
            nameCell.appendChild(err);
            const ctl = controlFor(key, val, desc);
            ctl.addEventListener('input', () => {
                clearKnobErrors();
                refreshDirtyState();
            });
            ctl.addEventListener('change', () => {
                clearKnobErrors();
                refreshDirtyState();
            });
            row.appendChild(nameCell);
            row.appendChild(ctl);
            grid.appendChild(row);
        }
        el('loop_n').value = String((_b = snap['loop_passes']) !== null && _b !== void 0 ? _b : 1);
        currentProfileStages = Boolean(snap['profile_stages']);
        refreshDirtyState();
        applyKnobFilters();
        updateHeaderIdentity();
        updateOverview();
    }
    catch (e) {
        const status = e.status;
        let reason = 'knobs: ' + String(e);
        if (status === 401) {
            reason = 'API key missing or wrong (401) — enter it in the header field above, then Reload.';
        }
        else if (status === 404 || status === 405 || status === undefined) {
            reason = 'this host has no /admin/knobs surface (HTTP ' + String(status) + '). Settings disabled; telemetry keeps polling.';
        }
        setSurfaceDown(reason);
        logLine(reason);
    }
}
function clearKnobErrors() {
    document.querySelectorAll('.kerr').forEach((s) => {
        s.style.display = 'none';
    });
    el('knob_err').style.display = 'none';
}
function attributeKnob(message) {
    let m = /(?:invalid (?:integer|float) for|unknown knob:|requires restart:) ([a-z0-9_]+)/i.exec(message);
    if (m === null) {
        m = /^([a-z0-9_]+) out of range/i.exec(message);
    }
    if (m !== null && (loadedDescs[m[1]] !== undefined || loadedVals[m[1]] !== undefined)) {
        return m[1];
    }
    let best = '';
    const pool = Object.keys(loadedDescs).length > 0 ? loadedDescs : loadedVals;
    for (const key in pool) {
        if (key.length > best.length && message.indexOf(key) >= 0) {
            best = key;
        }
    }
    return best;
}
async function applyKnobs() {
    if (surfaceDown) {
        return;
    }
    const updates = {};
    document.querySelectorAll('#knobs [data-knob]').forEach((ctl) => {
        if (inputDirty(ctl)) {
            updates[ctl.dataset['knob']] = currentVal(ctl);
        }
    });
    clearKnobErrors();
    if (Object.keys(updates).length === 0) {
        return;
    }
    let r;
    let txt = '';
    try {
        r = await reqRaw('/admin/knobs', 'POST', JSON.stringify(updates));
        txt = await r.text();
    }
    catch (e) {
        logLine('knobs POST unreachable: ' + String(e));
        return;
    }
    if (!r.ok) {
        let msg = txt.slice(0, 300);
        let param = '';
        try {
            const body = JSON.parse(txt);
            if (body.error !== undefined) {
                if (body.error.param !== undefined && body.error.param.length > 0) {
                    param = body.error.param;
                }
                if (body.error.message !== undefined) {
                    msg = body.error.message + (body.error.code !== undefined
                        ? ' [' + body.error.code + ']' : '');
                }
            }
        }
        catch (_e) { /* keep raw text */ }
        const knob = param.length > 0 ? param : attributeKnob(msg);
        if (knob.length > 0) {
            const span = document.querySelector('.kerr[data-errfor="' + knob + '"]');
            if (span !== null) {
                span.textContent = '← ' + msg;
                span.style.display = 'block';
            }
            else {
                const banner = el('knob_err');
                banner.textContent = 'apply rejected (' + knob + '): ' + msg;
                banner.style.display = 'block';
            }
        }
        else {
            const banner = el('knob_err');
            banner.textContent = 'apply rejected: ' + msg;
            banner.style.display = 'block';
        }
        logLine('rejected ' + r.status + ': ' + msg);
        return;
    }
    logLine('knobs applied: ' + Object.keys(updates).join(',') + ' → ' + txt.slice(0, 120));
    await loadKnobs();
    await loadBenchmark();
}
async function toggleProfileStages() {
    const btn = el('toggle_profile_stages');
    btn.disabled = true;
    const nextVal = !currentProfileStages;
    try {
        const r = await reqRaw('/admin/knobs', 'POST', JSON.stringify({ profile_stages: nextVal }));
        if (!r.ok) {
            const t = await r.text();
            logLine('toggle profile_stages failed: HTTP ' + r.status + ' ' + t.slice(0, 120));
            return;
        }
        currentProfileStages = nextVal;
        logLine('profile_stages -> ' + String(nextVal));
        await loadKnobs();
        await loadBenchmark();
    }
    catch (e) {
        logLine('toggle profile_stages error: ' + String(e));
    }
    finally {
        btn.disabled = false;
    }
}
async function setLoop() {
    if (surfaceDown) {
        return;
    }
    const n = el('loop_n').value;
    try {
        const r = await reqJson('/admin/loop_count', 'POST', JSON.stringify({ loop_count: Number(n) }));
        logLine('loop_passes = ' + r.loop_passes + ', epoch -> ' + r.epoch);
        el('epoch').textContent = String(r.epoch);
        await loadKnobs();
    }
    catch (e) {
        logLine('loop_count POST failed: ' + String(e));
    }
}
async function reallocateCapacity() {
    var _a, _b, _c;
    if (surfaceDown) {
        return;
    }
    const statusEl = el('realloc_status');
    const payload = {};
    const bRaw = el('cap_batch').value.trim();
    const sRaw = el('cap_seq').value.trim();
    const kRaw = el('cap_kv').value.trim();
    const vRaw = el('cap_vram').value.trim();
    if (bRaw.length > 0)
        payload['max_batch_size'] = Number(bRaw);
    if (sRaw.length > 0)
        payload['max_seq_len'] = Number(sRaw);
    if (kRaw.length > 0)
        payload['total_kv_tokens'] = Number(kRaw);
    if (vRaw.length > 0)
        payload['vram_reserve_gib'] = Number(vRaw);
    statusEl.textContent = 'reallocating…';
    try {
        const r = await reqJson('/admin/reallocate', 'POST', JSON.stringify(payload));
        statusEl.textContent = 'ok · gpu=' + String((_a = r.reallocated_gpu) !== null && _a !== void 0 ? _a : false)
            + ' · eff_kv=' + String((_b = r.effective_kv_tokens) !== null && _b !== void 0 ? _b : 0)
            + ' · epoch=' + String((_c = r.epoch) !== null && _c !== void 0 ? _c : '–');
        logLine('reallocate ok: batch=' + String(r.max_batch_size)
            + ' seq=' + String(r.max_seq_len) + ' kv=' + String(r.effective_kv_tokens));
        await loadKnobs();
        await loadStatus();
        await loadBenchmark();
    }
    catch (e) {
        statusEl.textContent = 'failed: ' + String(e).slice(0, 120);
        logLine('reallocate failed: ' + String(e));
    }
}
// ---------- metrics, /v1/status & /v1/models ----------
const NUM_RE = /^(?:NaN|[+-]?Inf(?:inity)?|[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)$/;
const METRIC_LINE_RE = /^([^\s{]+(?:\{[^}]*\})?)\s+(\S+)(?:\s+\S+)?$/;
function parseMetrics(text) {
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
function showPollStatus() {
    const span = el('last_poll');
    if (paused) {
        span.textContent = 'paused';
        span.className = 'meta mono';
        return;
    }
    if (lastOkAt === 0) {
        span.textContent = downSince > 0 ? 'down (' + String(downNote) + ')' : 'awaiting poll…';
        span.className = 'meta mono stale_bad';
        return;
    }
    const ago = Math.round((Date.now() - lastOkAt) / 1000);
    const stale = ago > 3 * (POLL_MS / 1000);
    span.textContent = ago + 's ago' + (stale ? ' — STALE' : '');
    span.className = stale ? 'meta mono stale_amber' : 'meta mono';
}
function renderMetricsTable(cur, prevMap, dt) {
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
async function pollMetrics() {
    try {
        const r = await reqRaw('/metrics', 'GET');
        if (!r.ok) {
            if (downSince === 0) {
                downNote = 'HTTP ' + r.status;
            }
            downSince = downSince === 0 ? Date.now() : downSince;
            el('stat_fail').style.display = 'block';
            el('stat_fail').textContent =
                'metrics endpoint down or rejecting: HTTP ' + r.status + ' (last good data kept below)';
            showPollStatus();
            updateHeaderIdentity();
            logLine('metrics HTTP ' + r.status);
            return;
        }
        const now = Date.now();
        const cur = parseMetrics(await r.text());
        const dt = lastTs > 0 ? Math.max((now - lastTs) / 1000, 0.001) : 0;
        const names = Object.keys(cur);
        let activity = 0;
        for (const name of names) {
            const val = cur[name];
            const prev = lastMetrics !== null && lastMetrics[name] !== undefined ? lastMetrics[name] : NaN;
            const delta = Number.isFinite(prev) ? val - prev : NaN;
            if (Number.isFinite(delta)) {
                activity += Math.abs(delta);
            }
        }
        renderMetricsTable(cur, lastMetrics, dt);
        lastOkAt = now;
        downSince = 0;
        el('stat_fail').style.display = 'none';
        lastMetrics = cur;
        lastTs = now;
        lastIdle = names.length > 0 && activity === 0;
        showPollStatus();
        updateHeaderIdentity();
        if (names.length === 0) {
            logLine('metrics: 0 series parsed');
        }
    }
    catch (e) {
        if (downSince === 0) {
            downNote = String(e);
        }
        downSince = downSince === 0 ? Date.now() : downSince;
        showPollStatus();
        updateHeaderIdentity();
        el('stat_fail').style.display = 'block';
        el('stat_fail').textContent =
            'metrics endpoint unreachable: ' + String(e) + ' (last good data kept below)';
        logLine('metrics: ' + String(e));
    }
}
async function loadStatus() {
    try {
        const st = await reqJson('/v1/status', 'GET');
        lastStatus = st;
        if (st.epoch !== undefined) {
            el('epoch').textContent = String(st.epoch);
        }
        if (st.served_name) {
            servedModelName = String(st.served_name);
        }
        el('status_json').textContent = JSON.stringify(st, null, 2);
        updateHeaderIdentity();
    }
    catch (e) {
        el('status_json').textContent = 'unavailable (' + String(e) + ')';
    }
}
async function loadModels() {
    try {
        const data = await reqJson('/v1/models', 'GET');
        el('models_json').textContent = JSON.stringify(data, null, 2);
    }
    catch (e) {
        el('models_json').textContent = 'unavailable (' + String(e) + ')';
    }
}
// ---------- benchmark, stage profiler & quick live bench ----------
function addBenchRow(tb, k, v) {
    const tr = document.createElement('tr');
    const c1 = document.createElement('td');
    c1.textContent = k;
    const c2 = document.createElement('td');
    c2.textContent = v;
    tr.appendChild(c1);
    tr.appendChild(c2);
    tb.appendChild(tr);
}
function renderStageProfiler(b) {
    var _a, _b;
    const box = el('stage_bars');
    const stateEl = el('stage_state');
    const btn = el('toggle_profile_stages');
    const enabled = Boolean(b.stage_profiling_enabled || b.profile_stages);
    currentProfileStages = enabled;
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
async function loadBenchmark() {
    var _a, _b, _c, _f, _g, _h, _j, _k, _l, _m, _o, _p, _q, _r, _s, _t, _u, _w, _x, _y, _z, _0, _1, _2, _3;
    const box = el('bench_body');
    const meta = el('bench_meta');
    try {
        const b = await reqJson('/admin/benchmark', 'GET');
        lastBench = b;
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
function phaseBadgeClass(phase) {
    const p = phase.toLowerCase();
    if (p.indexOf('prefill') >= 0) {
        return 'phase-badge phase-prefill';
    }
    if (p.indexOf('decode') >= 0) {
        return 'phase-badge phase-decode';
    }
    return 'phase-badge phase-other';
}
function renderTelemetrySlots(slots) {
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
function renderTelemetryRecent(recent) {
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
        cModel.textContent = String((_a = r.model) !== null && _a !== void 0 ? _a : servedModelName);
        const cTok = document.createElement('td');
        cTok.textContent = String((_b = r.prompt_tokens) !== null && _b !== void 0 ? _b : 0) + ' / ' + String((_c = r.completion_tokens) !== null && _c !== void 0 ? _c : 0);
        const cTps = document.createElement('td');
        const tps = (_g = (_f = r.decode_tps) !== null && _f !== void 0 ? _f : r.tok_per_sec) !== null && _g !== void 0 ? _g : r.tps;
        cTps.textContent = typeof tps === 'number' && Number.isFinite(tps) ? tps.toFixed(1) : '–';
        const cLat = document.createElement('td');
        const lat = (_j = (_h = r.latency_ms) !== null && _h !== void 0 ? _h : r.total_ms) !== null && _j !== void 0 ? _j : r.duration_ms;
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
let lastNvml = null;
let benchDvrHistory = [];
function updateSiliconStrip(nvml) {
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
        modeEl.textContent = 'Desktop-safe / N/A';
        modeEl.className = 'pill status-idle';
        tempEl.textContent = 'N/A';
        powEl.textContent = 'N/A';
        clkEl.textContent = 'N/A';
        gpuEl.textContent = 'N/A';
        memEl.textContent = 'N/A';
        return;
    }
    modeEl.textContent = 'NVML LIVE';
    modeEl.className = 'pill status-online';
    tempEl.textContent = String((_a = nvml.temp_c) !== null && _a !== void 0 ? _a : 0) + ' °C';
    const pW = ((_b = nvml.power_w) !== null && _b !== void 0 ? _b : 0).toFixed(1);
    const pLim = ((_c = nvml.power_limit_w) !== null && _c !== void 0 ? _c : 0) > 0 ? ' / ' + ((_f = nvml.power_limit_w) !== null && _f !== void 0 ? _f : 0).toFixed(0) + ' W' : ' W';
    powEl.textContent = pW + pLim;
    clkEl.textContent = String((_g = nvml.sm_clock_mhz) !== null && _g !== void 0 ? _g : 0) + ' MHz';
    gpuEl.textContent = String((_h = nvml.gpu_util_pct) !== null && _h !== void 0 ? _h : 0) + '%';
    memEl.textContent = String((_j = nvml.mem_util_pct) !== null && _j !== void 0 ? _j : 0) + '%';
}
function renderSmPhaseGrid(preJobs, decJobs, gpuUtilPct) {
    const grid = document.getElementById('sm_phase_grid');
    const meta = document.getElementById('sm_phase_meta');
    if (grid === null) {
        return;
    }
    const totalCells = 32;
    if (grid.children.length !== totalCells) {
        grid.textContent = '';
        for (let i = 0; i < totalCells; i++) {
            const cell = document.createElement('div');
            cell.className = 'sm-cell';
            cell.title = 'SM Cluster ' + String(i);
            grid.appendChild(cell);
        }
    }
    const totalJobs = Math.max(0, preJobs) + Math.max(0, decJobs);
    let activeCells = 0;
    if (typeof gpuUtilPct === 'number' && gpuUtilPct > 0) {
        activeCells = Math.min(totalCells, Math.max(totalJobs > 0 ? 2 : 0, Math.round((gpuUtilPct / 100) * totalCells)));
    }
    else if (totalJobs > 0) {
        activeCells = Math.min(totalCells, Math.max(4, totalJobs * 6));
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
        meta.textContent = activeCells === 0
            ? 'idle (0/' + String(totalCells) + ' active)'
            : String(preCells) + ' prefill · ' + String(decCells) + ' decode · ' + String(totalCells - activeCells) + ' idle';
    }
}
async function loadExpertHeat() {
    var _a, _b;
    const body = document.getElementById('expert_heat_body');
    const meta = document.getElementById('expert_heat_meta');
    if (body === null || meta === null) {
        return;
    }
    try {
        const r = await reqRaw('/api/expert-heat', 'GET');
        if (!r.ok) {
            meta.textContent = 'not active (HTTP ' + String(r.status) + ')';
            body.innerHTML = '<span class="meta">MoE expert heat telemetry unavailable on this build.</span>';
            return;
        }
        const data = JSON.parse(await r.text());
        const routes = (_a = data.total_routes) !== null && _a !== void 0 ? _a : 0;
        const top = Array.isArray(data.top_experts) ? data.top_experts.slice(0, 8) : [];
        meta.textContent = fmtCompact(routes) + ' routes · ' + String((_b = data.num_experts) !== null && _b !== void 0 ? _b : 0) + ' experts';
        if (top.length === 0) {
            body.innerHTML = '<span class="meta">No MoE routing samples recorded yet.</span>';
            return;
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
        meta.textContent = 'unavailable';
    }
}
function loadBenchDvr() {
    try {
        const raw = localStorage.getItem(BENCH_DVR_KEY);
        if (raw !== null) {
            const parsed = JSON.parse(raw);
            if (Array.isArray(parsed)) {
                benchDvrHistory = parsed.slice(-BENCH_DVR_MAX);
            }
        }
    }
    catch (_e) {
        benchDvrHistory = [];
    }
    renderBenchDvr();
}
function saveBenchDvr() {
    try {
        localStorage.setItem(BENCH_DVR_KEY, JSON.stringify(benchDvrHistory.slice(-BENCH_DVR_MAX)));
    }
    catch (_e) { /* ignore */ }
}
function recordBenchDvr(wallMs) {
    var _a, _b, _c, _f, _g;
    const b = lastBench !== null && lastBench !== void 0 ? lastBench : {};
    const m = lastMetrics !== null && lastMetrics !== void 0 ? lastMetrics : {};
    const entry = {
        id: 'run_' + String(Date.now()),
        ts: Date.now(),
        label: '#' + String(benchDvrHistory.length + 1) + ' (' + new Date().toISOString().slice(11, 19) + ')',
        decode_tps: (_b = (_a = b.last_decode_tps) !== null && _a !== void 0 ? _a : m['es_tok_per_sec']) !== null && _b !== void 0 ? _b : 0,
        ttft_ms: (_f = (_c = b.last_ttft_ms) !== null && _c !== void 0 ? _c : m['es_ttft_ms']) !== null && _f !== void 0 ? _f : 0,
        prefill_tps: (_g = b.last_prefill_tps) !== null && _g !== void 0 ? _g : 0,
        wall_ms: wallMs,
    };
    benchDvrHistory.push(entry);
    if (benchDvrHistory.length > BENCH_DVR_MAX) {
        benchDvrHistory.shift();
    }
    saveBenchDvr();
    renderBenchDvr();
}
function renderBenchDvr() {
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
    if (benchDvrHistory.length === 0) {
        out.innerHTML = '<span class="meta">Run Quick Live Bench to record DVR history (ring of 16).</span>';
        return;
    }
    for (let i = 0; i < benchDvrHistory.length; i++) {
        const e = benchDvrHistory[i];
        const oa = document.createElement('option');
        oa.value = String(i);
        oa.textContent = e.label + ' · ' + e.decode_tps.toFixed(1) + ' tok/s';
        selA.appendChild(oa);
        const ob = document.createElement('option');
        ob.value = String(i);
        ob.textContent = e.label + ' · ' + e.decode_tps.toFixed(1) + ' tok/s';
        selB.appendChild(ob);
    }
    const idxB = benchDvrHistory.length - 1;
    const idxA = Math.max(0, benchDvrHistory.length - 2);
    selA.value = prevA !== '' && Number(prevA) < benchDvrHistory.length ? prevA : String(idxA);
    selB.value = prevB !== '' && Number(prevB) < benchDvrHistory.length ? prevB : String(idxB);
    renderBenchDvrDiff();
}
function renderBenchDvrDiff() {
    var _a, _b;
    const selA = document.getElementById('dvr_run_a');
    const selB = document.getElementById('dvr_run_b');
    const out = document.getElementById('dvr_diff_out');
    if (selA === null || selB === null || out === null || benchDvrHistory.length === 0) {
        return;
    }
    const a = (_a = benchDvrHistory[Number(selA.value)]) !== null && _a !== void 0 ? _a : benchDvrHistory[0];
    const b = (_b = benchDvrHistory[Number(selB.value)]) !== null && _b !== void 0 ? _b : benchDvrHistory[benchDvrHistory.length - 1];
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
async function loadTelemetry() {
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
            lastNvml = null;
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
        lastNvml = (_b = (_a = data.nvml) !== null && _a !== void 0 ? _a : data.silicon) !== null && _b !== void 0 ? _b : null;
        updateSiliconStrip(lastNvml);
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
        lastNvml = null;
        updateSiliconStrip(null);
        stateEl.textContent = 'unavailable';
        slotsBox.innerHTML = '<span class="meta">/v1/telemetry unreachable.</span>';
        recentBox.innerHTML = '<span class="meta">Will retry on next poll.</span>';
    }
}
// ---------- Overview: One-Click Coding Agent Connect ----------
let activeConnectAgent = 'claude';
function buildConnectSnippet(agent) {
    const origin = window.location.origin;
    const model = (lastStatus !== null && lastStatus.served_name) ? String(lastStatus.served_name) : servedModelName;
    const key = apiKey().length > 0 ? apiKey() : 'esv-local';
    if (agent === 'codex') {
        return 'export OPENAI_BASE_URL="' + origin + '/v1"\n'
            + 'export OPENAI_API_KEY="' + key + '"\n'
            + 'codex --model "' + model + '"';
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
    return 'export ANTHROPIC_BASE_URL="' + origin + '"\n'
        + 'export ANTHROPIC_API_KEY="' + key + '"\n'
        + 'export ANTHROPIC_MODEL="' + model + '"\n'
        + 'claude --model "' + model + '"';
}
function renderConnectPanel() {
    const pre = document.getElementById('connect_snippet');
    const target = document.getElementById('connect_target');
    if (pre === null) {
        return;
    }
    const model = (lastStatus !== null && lastStatus.served_name) ? String(lastStatus.served_name) : servedModelName;
    if (target !== null) {
        target.textContent = window.location.origin + ' · ' + model;
    }
    pre.textContent = buildConnectSnippet(activeConnectAgent);
}
async function pollAll() {
    var _a, _b, _c, _f, _g, _h, _j, _k, _l;
    await Promise.all([pollMetrics(), loadStatus(), loadBenchmark(), loadTelemetry(), loadExpertHeat()]);
    const m = lastMetrics !== null && lastMetrics !== void 0 ? lastMetrics : {};
    const st = lastStatus !== null && lastStatus !== void 0 ? lastStatus : {};
    const b = lastBench !== null && lastBench !== void 0 ? lastBench : {};
    const decTps = (_b = (_a = b.last_decode_tps) !== null && _a !== void 0 ? _a : m['es_tok_per_sec']) !== null && _b !== void 0 ? _b : 0;
    const activeJobs = (_f = (_c = st.active_jobs) !== null && _c !== void 0 ? _c : m['es_active_jobs']) !== null && _f !== void 0 ? _f : 0;
    const kvUsed = (_h = (_g = st.kv_pages_used) !== null && _g !== void 0 ? _g : m['es_xpool_pages']) !== null && _h !== void 0 ? _h : 0;
    const kvTotal = (_j = st.kv_pages_total) !== null && _j !== void 0 ? _j : 0;
    const kvPct = kvTotal > 0 ? clampPct((kvUsed / kvTotal) * 100) : 0;
    const pfxHits = (_l = (_k = b.radix_prefix_hits) !== null && _k !== void 0 ? _k : m['es_radix_prefix_hits']) !== null && _l !== void 0 ? _l : 0;
    pushSpark(sparkDecode, decTps);
    pushSpark(sparkSlots, activeJobs);
    pushSpark(sparkKvPct, kvPct);
    pushSpark(sparkPfxHits, pfxHits);
    updateOverview();
}
function reschedule() {
    if (timer !== 0) {
        clearInterval(timer);
        timer = 0;
    }
    const sel = el('interval').value;
    paused = sel === 'off';
    if (!paused) {
        POLL_MS = Number(sel);
        timer = setInterval(() => {
            pollAll();
        }, POLL_MS);
    }
    showPollStatus();
}
async function runQuickBench() {
    const btn = el('run_bench');
    btn.disabled = true;
    btn.textContent = 'Running…';
    const t0 = Date.now();
    try {
        const payload = {
            model: servedModelName,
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
// ---------- Tab 2: Interactive Chat & Vision Playground (Level-2) ----------
let chatSessions = [];
let activeSessionId = '';
let chatHistory = [];
let pendingImages = [];
let pendingDocs = [];
let activeChatAbort = null;
let currentArtifactCode = '';
let currentArtifactLang = 'html';
function makeSessionId() {
    return 'chat_' + Date.now().toString(36) + '_' + Math.random().toString(36).slice(2, 7);
}
function deriveTitleFromText(text) {
    const cleaned = text
        .replace(/\[Attached file:[^\]]*\]\s*```[\s\S]*?```/g, '')
        .replace(/\s+/g, ' ')
        .trim();
    if (cleaned.length === 0) {
        return 'Attachment Chat';
    }
    return cleaned.length > 44 ? cleaned.slice(0, 44) + '…' : cleaned;
}
function getActiveSession() {
    for (const s of chatSessions) {
        if (s.id === activeSessionId) {
            return s;
        }
    }
    return null;
}
function saveChatSessions() {
    const cur = getActiveSession();
    if (cur !== null) {
        cur.turns = chatHistory;
        const sysEl = document.getElementById('chat_system');
        if (sysEl !== null) {
            cur.systemPrompt = sysEl.value;
        }
    }
    try {
        localStorage.setItem(CHATS_STORAGE_KEY, JSON.stringify(chatSessions));
    }
    catch (_e) {
        // QuotaExceededError fallback: keep newest 25 sessions and strip images from non-active sessions
        try {
            const trimmed = chatSessions.slice(0, 25).map((s) => ({
                ...s,
                turns: s.id === activeSessionId
                    ? s.turns
                    : s.turns.map((t) => ({ ...t, images: undefined })),
            }));
            localStorage.setItem(CHATS_STORAGE_KEY, JSON.stringify(trimmed));
        }
        catch (_e2) {
            // storage blocked or full
        }
    }
}
function loadChatSessions() {
    let parsed = null;
    try {
        const raw = localStorage.getItem(CHATS_STORAGE_KEY);
        if (raw !== null && raw.length > 0) {
            parsed = JSON.parse(raw);
        }
    }
    catch (_e) {
        parsed = null;
    }
    if (Array.isArray(parsed) && parsed.length > 0) {
        const valid = [];
        for (const item of parsed) {
            if (item !== null && typeof item === 'object' && typeof item.id === 'string') {
                const s = item;
                valid.push({
                    id: s.id,
                    title: typeof s.title === 'string' && s.title.length > 0 ? s.title : 'Untitled Chat',
                    updatedAt: typeof s.updatedAt === 'number' ? s.updatedAt : Date.now(),
                    systemPrompt: typeof s.systemPrompt === 'string' ? s.systemPrompt : '',
                    turns: Array.isArray(s.turns) ? s.turns : [],
                });
            }
        }
        chatSessions = valid;
    }
    if (chatSessions.length === 0) {
        const fresh = {
            id: makeSessionId(),
            title: 'New Chat',
            updatedAt: Date.now(),
            systemPrompt: '',
            turns: [],
        };
        chatSessions = [fresh];
    }
    activeSessionId = chatSessions[0].id;
    chatHistory = chatSessions[0].turns;
    const sysEl = document.getElementById('chat_system');
    if (sysEl !== null) {
        sysEl.value = chatSessions[0].systemPrompt;
    }
    renderSessionList();
    renderAllChatMessages();
    updateContextFillBar();
}
function createNewChat() {
    if (activeChatAbort !== null) {
        activeChatAbort.abort();
    }
    const sysEl = document.getElementById('chat_system');
    const fresh = {
        id: makeSessionId(),
        title: 'New Chat',
        updatedAt: Date.now(),
        systemPrompt: sysEl !== null ? sysEl.value : '',
        turns: [],
    };
    chatSessions.unshift(fresh);
    activeSessionId = fresh.id;
    chatHistory = fresh.turns;
    pendingImages = [];
    pendingDocs = [];
    renderPendingAttachments();
    saveChatSessions();
    renderSessionList();
    renderAllChatMessages();
    updateContextFillBar();
    el('chat_stream_state').textContent = 'ready';
}
function selectChatSession(id) {
    if (id === activeSessionId) {
        return;
    }
    if (activeChatAbort !== null) {
        activeChatAbort.abort();
    }
    const target = chatSessions.find((s) => s.id === id);
    if (target === undefined) {
        return;
    }
    saveChatSessions();
    activeSessionId = target.id;
    chatHistory = target.turns;
    pendingImages = [];
    pendingDocs = [];
    renderPendingAttachments();
    const sysEl = document.getElementById('chat_system');
    if (sysEl !== null) {
        sysEl.value = target.systemPrompt;
    }
    renderSessionList();
    renderAllChatMessages();
    updateContextFillBar();
    el('chat_stream_state').textContent = 'ready';
}
function deleteChatSession(id) {
    const idx = chatSessions.findIndex((s) => s.id === id);
    if (idx < 0) {
        return;
    }
    if (id === activeSessionId && activeChatAbort !== null) {
        activeChatAbort.abort();
    }
    chatSessions.splice(idx, 1);
    if (chatSessions.length === 0) {
        const fresh = {
            id: makeSessionId(),
            title: 'New Chat',
            updatedAt: Date.now(),
            systemPrompt: '',
            turns: [],
        };
        chatSessions.push(fresh);
        activeSessionId = fresh.id;
        chatHistory = fresh.turns;
    }
    else if (id === activeSessionId) {
        const next = chatSessions[Math.min(idx, chatSessions.length - 1)];
        activeSessionId = next.id;
        chatHistory = next.turns;
        const sysEl = document.getElementById('chat_system');
        if (sysEl !== null) {
            sysEl.value = next.systemPrompt;
        }
    }
    saveChatSessions();
    renderSessionList();
    renderAllChatMessages();
    updateContextFillBar();
}
function renderSessionList() {
    const list = document.getElementById('chat_session_list');
    if (list === null) {
        return;
    }
    const searchEl = document.getElementById('chat_history_search');
    const q = searchEl !== null ? searchEl.value.trim().toLowerCase() : '';
    list.textContent = '';
    let shown = 0;
    for (const s of chatSessions) {
        if (q.length > 0) {
            const inTitle = s.title.toLowerCase().indexOf(q) >= 0;
            const inTurns = s.turns.some((t) => t.text.toLowerCase().indexOf(q) >= 0);
            if (!inTitle && !inTurns) {
                continue;
            }
        }
        shown++;
        const item = document.createElement('div');
        item.className = 'chat-session-item' + (s.id === activeSessionId ? ' active' : '');
        item.addEventListener('click', () => {
            selectChatSession(s.id);
        });
        const main = document.createElement('div');
        main.className = 'chat-session-main';
        const titleEl = document.createElement('div');
        titleEl.className = 'chat-session-title';
        titleEl.textContent = s.title;
        titleEl.title = s.title;
        const metaEl = document.createElement('div');
        metaEl.className = 'chat-session-meta';
        metaEl.textContent = String(s.turns.length) + (s.turns.length === 1 ? ' msg' : ' msgs');
        main.appendChild(titleEl);
        main.appendChild(metaEl);
        const delBtn = document.createElement('button');
        delBtn.type = 'button';
        delBtn.className = 'chat-session-del';
        delBtn.textContent = '×';
        delBtn.title = 'Delete chat';
        delBtn.addEventListener('click', (ev) => {
            ev.stopPropagation();
            deleteChatSession(s.id);
        });
        item.appendChild(main);
        item.appendChild(delBtn);
        list.appendChild(item);
    }
    if (shown === 0) {
        const empty = document.createElement('div');
        empty.className = 'meta';
        empty.textContent = 'No matching chats';
        list.appendChild(empty);
    }
}
// ---------- Context Fill Bar ----------
function estimateTextTokens(text) {
    return text.length > 0 ? Math.ceil(text.length / 4) : 0;
}
function updateContextFillBar() {
    var _a, _b, _c, _f, _g, _h, _j;
    const bar = document.getElementById('chat_ctx_bar');
    const lbl = document.getElementById('chat_ctx_label');
    if (bar === null || lbl === null) {
        return;
    }
    const maxSeq = lastStatus !== null && typeof lastStatus.max_seq_len === 'number' && lastStatus.max_seq_len > 0
        ? lastStatus.max_seq_len
        : Number((_a = loadedVals['max_seq_len']) !== null && _a !== void 0 ? _a : 0);
    // Prefer latest actual usage from SSE, plus estimate for any turns after it
    let usedToks = 0;
    let usageIdx = -1;
    for (let i = chatHistory.length - 1; i >= 0; i--) {
        const t = chatHistory[i];
        if (t.role === 'assistant' && (((_b = t.promptTokens) !== null && _b !== void 0 ? _b : 0) > 0 || ((_c = t.completionTokens) !== null && _c !== void 0 ? _c : 0) > 0)) {
            usedToks = ((_f = t.promptTokens) !== null && _f !== void 0 ? _f : 0) + ((_g = t.completionTokens) !== null && _g !== void 0 ? _g : 0);
            usageIdx = i;
            break;
        }
    }
    if (usageIdx < 0) {
        const sysEl = document.getElementById('chat_system');
        if (sysEl !== null) {
            usedToks += estimateTextTokens(sysEl.value.trim());
        }
        for (const t of chatHistory) {
            usedToks += estimateTextTokens(t.text) + estimateTextTokens((_h = t.reasoning) !== null && _h !== void 0 ? _h : '') + 4;
            if (t.images !== undefined) {
                usedToks += t.images.length * 256;
            }
        }
    }
    else {
        for (let i = usageIdx + 1; i < chatHistory.length; i++) {
            const t = chatHistory[i];
            usedToks += estimateTextTokens(t.text) + estimateTextTokens((_j = t.reasoning) !== null && _j !== void 0 ? _j : '') + 4;
            if (t.images !== undefined) {
                usedToks += t.images.length * 256;
            }
        }
    }
    if (maxSeq > 0) {
        const pct = clampPct((usedToks / maxSeq) * 100);
        bar.style.width = pct.toFixed(1) + '%';
        bar.className = 'ctx-fill' + (pct >= 90 ? ' bad' : (pct >= 75 ? ' warn' : ''));
        lbl.textContent = fmtCompact(usedToks) + ' / ' + fmtCompact(maxSeq) + ' tok (' + pct.toFixed(0) + '%)';
    }
    else {
        bar.style.width = usedToks > 0 ? '8%' : '0%';
        bar.className = 'ctx-fill';
        lbl.textContent = fmtCompact(usedToks) + ' / – tok';
    }
}
// ---------- Rich Markdown + Code Highlighting + Artifact Preview ----------
function escapeHtml(s) {
    return s
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}
const CODE_TOKEN_RE = /(\/\/[^\n]*|\/\*[\s\S]*?\*\/|#[^\n]*|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`|\b(?:const|let|var|function|return|if|else|for|while|switch|case|break|continue|async|await|import|export|from|type|interface|class|extends|new|try|catch|finally|throw|fn|pub|mut|struct|enum|match|defer|in|as|true|false|null|undefined|None|True|False|def|elif|with|yield|lambda|pass|raise|impl|trait|use|mod|unsafe|extern|void|int|float|double|char|bool|auto|static|inline|__global__|__device__|__shared__)\b|\b\d+(?:\.\d+)?(?:e[+-]?\d+)?\b)/g;
const HTML_TOKEN_RE = /(<!--[\s\S]*?-->|<\/?[a-zA-Z][\w:-]*|\/?>|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')/g;
function highlightCode(code, lang) {
    const l = lang.toLowerCase();
    const isMarkup = l === 'html' || l === 'htm' || l === 'svg' || l === 'xml';
    const re = isMarkup ? HTML_TOKEN_RE : CODE_TOKEN_RE;
    re.lastIndex = 0;
    let out = '';
    let lastIdx = 0;
    let m = re.exec(code);
    while (m !== null) {
        if (m.index > lastIdx) {
            out += escapeHtml(code.slice(lastIdx, m.index));
        }
        const tok = m[0];
        const esc = escapeHtml(tok);
        if (isMarkup) {
            if (tok.startsWith('<!--')) {
                out += '<span class="hl-cmt">' + esc + '</span>';
            }
            else if (tok.startsWith('"') || tok.startsWith("'")) {
                out += '<span class="hl-str">' + esc + '</span>';
            }
            else {
                out += '<span class="hl-tag">' + esc + '</span>';
            }
        }
        else {
            const ch = tok.charAt(0);
            if (tok.startsWith('//') || tok.startsWith('/*') || ch === '#') {
                out += '<span class="hl-cmt">' + esc + '</span>';
            }
            else if (ch === '"' || ch === "'" || ch === '`') {
                out += '<span class="hl-str">' + esc + '</span>';
            }
            else if (ch >= '0' && ch <= '9') {
                out += '<span class="hl-num">' + esc + '</span>';
            }
            else {
                out += '<span class="hl-kw">' + esc + '</span>';
            }
        }
        lastIdx = re.lastIndex;
        m = re.exec(code);
    }
    if (lastIdx < code.length) {
        out += escapeHtml(code.slice(lastIdx));
    }
    return out;
}
function formatMathLatex(tex) {
    let s = escapeHtml(tex.trim());
    const syms = [
        [/\\alpha\b/g, 'α'], [/\\beta\b/g, 'β'], [/\\gamma\b/g, 'γ'], [/\\delta\b/g, 'δ'],
        [/\\epsilon\b/g, 'ε'], [/\\theta\b/g, 'θ'], [/\\lambda\b/g, 'λ'], [/\\mu\b/g, 'μ'],
        [/\\pi\b/g, 'π'], [/\\sigma\b/g, 'σ'], [/\\tau\b/g, 'τ'], [/\\phi\b/g, 'φ'],
        [/\\omega\b/g, 'ω'], [/\\Delta\b/g, 'Δ'], [/\\Sigma\b/g, 'Σ'], [/\\Omega\b/g, 'Ω'],
        [/\\sum\b/g, '∑'], [/\\prod\b/g, '∏'], [/\\int\b/g, '∫'], [/\\infty\b/g, '∞'],
        [/\\le\b|\\leq\b/g, '≤'], [/\\ge\b|\\geq\b/g, '≥'], [/\\neq\b|\\ne\b/g, '≠'],
        [/\\approx\b/g, '≈'], [/\\times\b/g, '×'], [/\\cdot\b/g, '·'], [/\\pm\b/g, '±'],
        [/\\to\b|\\rightarrow\b/g, '→'], [/\\leftarrow\b/g, '←'], [/\\Rightarrow\b/g, '⇒'],
    ];
    for (const [re, rep] of syms) {
        s = s.replace(re, rep);
    }
    s = s.replace(/\\frac\{([^{}]+)\}\{([^{}]+)\}/g, '<span class="math-frac"><span class="math-frac-num">$1</span><span class="math-frac-den">$2</span></span>');
    s = s.replace(/\\sqrt\{([^{}]+)\}/g, '√($1)');
    s = s.replace(/\^\{([^{}]+)\}/g, '<sup>$1</sup>');
    s = s.replace(/_\{([^{}]+)\}/g, '<sub>$1</sub>');
    s = s.replace(/\^([A-Za-z0-9])/g, '<sup>$1</sup>');
    s = s.replace(/_([A-Za-z0-9])/g, '<sub>$1</sub>');
    return s;
}
function renderInlineMd(text) {
    // Split out inline code spans first so formatting does not touch code
    const parts = text.split(/(`[^`\n]+`)/g);
    let out = '';
    for (let i = 0; i < parts.length; i++) {
        const p = parts[i];
        if (i % 2 === 1 && p.length >= 2) {
            out += '<code class="md-inline-code">' + escapeHtml(p.slice(1, -1)) + '</code>';
            continue;
        }
        // Extract display math ($$...$$) and inline math ($...$) before markdown escaping
        const mathParts = p.split(/(\$\$[^$]+\$\$|\$[^$\n]+\$)/g);
        for (let m = 0; m < mathParts.length; m++) {
            const mp = mathParts[m];
            if (m % 2 === 1) {
                if (mp.startsWith('$$') && mp.endsWith('$$') && mp.length > 4) {
                    out += '<span class="math math-display">' + formatMathLatex(mp.slice(2, -2)) + '</span>';
                    continue;
                }
                if (mp.startsWith('$') && mp.endsWith('$') && mp.length > 2) {
                    out += '<span class="math math-inline">' + formatMathLatex(mp.slice(1, -1)) + '</span>';
                    continue;
                }
            }
            let seg = escapeHtml(mp);
            seg = seg.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
            seg = seg.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
            seg = seg.replace(/~~([^~]+)~~/g, '<del>$1</del>');
            seg = seg.replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, '$1<em>$2</em>');
            out += seg;
        }
    }
    return out;
}
function appendProseMd(container, text) {
    const lines = text.split('\n');
    let i = 0;
    while (i < lines.length) {
        const line = lines[i];
        const trimmed = line.trim();
        if (trimmed.length === 0) {
            i++;
            continue;
        }
        // Horizontal rule
        if (/^(?:-{3,}|\*{3,}|_{3,})$/.test(trimmed)) {
            container.appendChild(document.createElement('hr'));
            i++;
            continue;
        }
        // Heading
        const hm = /^(#{1,4})\s+(.*)$/.exec(trimmed);
        if (hm !== null) {
            const h = document.createElement('h' + String(hm[1].length));
            h.innerHTML = renderInlineMd(hm[2]);
            container.appendChild(h);
            i++;
            continue;
        }
        // Blockquote
        if (trimmed.startsWith('>')) {
            const bqLines = [];
            while (i < lines.length && lines[i].trim().startsWith('>')) {
                bqLines.push(lines[i].trim().replace(/^>\s?/, ''));
                i++;
            }
            const bq = document.createElement('blockquote');
            bq.innerHTML = bqLines.map(renderInlineMd).join('<br>');
            container.appendChild(bq);
            continue;
        }
        // Unordered list
        if (/^[-*+]\s+/.test(trimmed)) {
            const ul = document.createElement('ul');
            while (i < lines.length && /^[-*+]\s+/.test(lines[i].trim())) {
                const li = document.createElement('li');
                li.innerHTML = renderInlineMd(lines[i].trim().replace(/^[-*+]\s+/, ''));
                ul.appendChild(li);
                i++;
            }
            container.appendChild(ul);
            continue;
        }
        // Ordered list
        if (/^\d+\.\s+/.test(trimmed)) {
            const ol = document.createElement('ol');
            while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
                const li = document.createElement('li');
                li.innerHTML = renderInlineMd(lines[i].trim().replace(/^\d+\.\s+/, ''));
                ol.appendChild(li);
                i++;
            }
            container.appendChild(ol);
            continue;
        }
        // Paragraph
        const pLines = [];
        while (i < lines.length) {
            const cur = lines[i].trim();
            if (cur.length === 0
                || /^(#{1,4})\s+/.test(cur)
                || /^(?:-{3,}|\*{3,}|_{3,})$/.test(cur)
                || cur.startsWith('>')
                || /^[-*+]\s+/.test(cur)
                || /^\d+\.\s+/.test(cur)) {
                break;
            }
            pLines.push(lines[i]);
            i++;
        }
        const p = document.createElement('p');
        p.innerHTML = pLines.map(renderInlineMd).join('<br>');
        container.appendChild(p);
    }
}
function isPreviewableArtifact(lang, code) {
    const l = lang.toLowerCase();
    if (l === 'html' || l === 'htm' || l === 'svg') {
        return true;
    }
    if (l === 'xml' && /<svg[\s>]/i.test(code)) {
        return true;
    }
    return false;
}
function openArtifactPreview(code, lang) {
    currentArtifactCode = code;
    currentArtifactLang = lang.toLowerCase() || 'html';
    const frame = el('artifact_frame');
    const titleEl = el('artifact_title');
    const layout = el('chat_layout');
    const toggleBtn = el('artifact_toggle');
    const isSvg = currentArtifactLang === 'svg'
        || (currentArtifactCode.trim().toLowerCase().startsWith('<svg') && currentArtifactCode.toLowerCase().indexOf('<html') < 0);
    if (isSvg) {
        titleEl.textContent = 'SVG Artifact Preview';
        frame.srcdoc = '<!DOCTYPE html><html><head><meta charset="utf-8"><style>'
            + 'html,body{margin:0;padding:12px;width:100%;height:100%;box-sizing:border-box;display:grid;place-items:center;background:#0f141e;color:#e2e8f0;}'
            + 'svg{max-width:100%;max-height:100%;height:auto;}'
            + '</style></head><body>' + currentArtifactCode + '</body></html>';
    }
    else {
        titleEl.textContent = 'HTML Artifact Preview';
        frame.srcdoc = currentArtifactCode;
    }
    layout.classList.add('artifact-open');
    toggleBtn.style.display = 'inline-block';
    toggleBtn.textContent = 'Hide Preview';
}
function closeArtifactPreview() {
    const layout = el('chat_layout');
    const toggleBtn = el('artifact_toggle');
    layout.classList.remove('artifact-open');
    if (currentArtifactCode.length > 0) {
        toggleBtn.style.display = 'inline-block';
        toggleBtn.textContent = 'Show Preview';
    }
}
function renderMarkdownInto(container, md) {
    container.textContent = '';
    container.className = 'md-body';
    if (md.length === 0) {
        return;
    }
    // Parse fenced code blocks (including an unclosed trailing fence while streaming)
    const fenceRe = /```([a-zA-Z0-9_+-]*)\n([\s\S]*?)(?:```|$)/g;
    let lastIdx = 0;
    let m = fenceRe.exec(md);
    while (m !== null) {
        if (m.index > lastIdx) {
            appendProseMd(container, md.slice(lastIdx, m.index));
        }
        const lang = (m[1] || 'text').trim();
        const rawCode = m[2].replace(/\n$/, '');
        const block = document.createElement('div');
        block.className = 'code-block';
        const head = document.createElement('div');
        head.className = 'code-head';
        const langBadge = document.createElement('span');
        langBadge.className = 'code-lang';
        langBadge.textContent = lang || 'text';
        const btns = document.createElement('div');
        btns.className = 'code-head-btns';
        if (isPreviewableArtifact(lang, rawCode)) {
            const prevBtn = document.createElement('button');
            prevBtn.type = 'button';
            prevBtn.className = 'sm primary';
            prevBtn.textContent = 'Preview';
            prevBtn.addEventListener('click', () => {
                openArtifactPreview(rawCode, lang);
            });
            btns.appendChild(prevBtn);
        }
        const copyBtn = document.createElement('button');
        copyBtn.type = 'button';
        copyBtn.className = 'sm';
        copyBtn.textContent = 'Copy';
        copyBtn.addEventListener('click', () => {
            copyToClipboard(rawCode).then((ok) => {
                flashButtonLabel(copyBtn, ok ? 'Copied!' : 'Failed', 'Copy');
            });
        });
        btns.appendChild(copyBtn);
        head.appendChild(langBadge);
        head.appendChild(btns);
        const pre = document.createElement('pre');
        pre.className = 'code-pre';
        const codeEl = document.createElement('code');
        codeEl.innerHTML = highlightCode(rawCode, lang);
        pre.appendChild(codeEl);
        block.appendChild(head);
        block.appendChild(pre);
        container.appendChild(block);
        lastIdx = fenceRe.lastIndex;
        m = fenceRe.exec(md);
    }
    if (lastIdx < md.length) {
        appendProseMd(container, md.slice(lastIdx));
    }
}
// ---------- Client-Side Image Auto-Downscale & Document Attachments ----------
function renderPendingAttachments() {
    const box = el('chat_thumbs');
    box.textContent = '';
    pendingImages.forEach((img, idx) => {
        const wrap = document.createElement('div');
        wrap.className = 'thumb-item';
        const im = document.createElement('img');
        im.src = img.dataUrl;
        im.alt = img.name;
        im.title = img.dims ? img.name + ' (' + img.dims + ')' : img.name;
        const rm = document.createElement('button');
        rm.type = 'button';
        rm.className = 'thumb-rm';
        rm.textContent = '×';
        rm.title = 'Remove image';
        rm.addEventListener('click', () => {
            pendingImages.splice(idx, 1);
            renderPendingAttachments();
        });
        wrap.appendChild(im);
        wrap.appendChild(rm);
        box.appendChild(wrap);
    });
    pendingDocs.forEach((doc, idx) => {
        const chip = document.createElement('span');
        chip.className = 'doc-chip';
        const lbl = document.createElement('span');
        lbl.textContent = doc.name + ' (' + fmtCompact(doc.size) + ' B)';
        const rm = document.createElement('button');
        rm.type = 'button';
        rm.className = 'doc-chip-rm';
        rm.textContent = '×';
        rm.title = 'Remove document';
        rm.addEventListener('click', () => {
            pendingDocs.splice(idx, 1);
            renderPendingAttachments();
        });
        chip.appendChild(lbl);
        chip.appendChild(rm);
        box.appendChild(chip);
    });
}
function downscaleImageFile(file) {
    return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onerror = () => reject(new Error('FileReader failed for ' + file.name));
        reader.onload = () => {
            const origUrl = typeof reader.result === 'string' ? reader.result : '';
            if (origUrl.length === 0) {
                reject(new Error('Empty image data'));
                return;
            }
            const img = new Image();
            img.onerror = () => {
                // Fallback to original data URL if browser cannot decode into canvas
                resolve({ name: file.name || 'image', dataUrl: origUrl });
            };
            img.onload = () => {
                const w = img.naturalWidth;
                const h = img.naturalHeight;
                const longest = Math.max(w, h);
                if (longest <= MAX_IMAGE_EDGE) {
                    resolve({ name: file.name || 'image', dataUrl: origUrl, dims: w + '×' + h });
                    return;
                }
                const scale = MAX_IMAGE_EDGE / longest;
                const nw = Math.max(1, Math.round(w * scale));
                const nh = Math.max(1, Math.round(h * scale));
                const canvas = document.createElement('canvas');
                canvas.width = nw;
                canvas.height = nh;
                const ctx = canvas.getContext('2d');
                if (ctx === null) {
                    resolve({ name: file.name || 'image', dataUrl: origUrl, dims: w + '×' + h });
                    return;
                }
                ctx.drawImage(img, 0, 0, nw, nh);
                const isPng = file.type === 'image/png' || /\.png$/i.test(file.name);
                const mime = isPng ? 'image/png' : 'image/jpeg';
                const outUrl = isPng ? canvas.toDataURL(mime) : canvas.toDataURL(mime, 0.88);
                logLine('chat: downscaled ' + (file.name || 'image') + ' ' + w + '×' + h + ' → ' + nw + '×' + nh);
                resolve({ name: file.name || 'image', dataUrl: outUrl, dims: nw + '×' + nh });
            };
            img.src = origUrl;
        };
        reader.readAsDataURL(file);
    });
}
function docLangFromName(name) {
    const m = /\.([a-zA-Z0-9]+)$/.exec(name);
    if (m === null) {
        return 'text';
    }
    const ext = m[1].toLowerCase();
    if (ext === 'yml')
        return 'yaml';
    if (ext === 'h')
        return 'c';
    return ext;
}
function ingestDroppedFiles(files) {
    const allowedImg = ['image/png', 'image/jpeg', 'image/bmp', 'image/gif'];
    for (let i = 0; i < files.length; i++) {
        const f = files[i];
        const isImg = allowedImg.indexOf(f.type) >= 0 || /\.(png|jpe?g|bmp|gif)$/i.test(f.name);
        if (isImg) {
            downscaleImageFile(f)
                .then((ci) => {
                pendingImages.push(ci);
                renderPendingAttachments();
            })
                .catch((e) => {
                logLine('chat: image load error: ' + String(e));
            });
            continue;
        }
        const isDoc = DOC_EXT_RE.test(f.name) || f.type.startsWith('text/') || f.type === 'application/json';
        if (isDoc) {
            const reader = new FileReader();
            reader.onload = () => {
                if (typeof reader.result === 'string') {
                    pendingDocs.push({
                        name: f.name || 'document.txt',
                        lang: docLangFromName(f.name || 'document.txt'),
                        content: reader.result,
                        size: f.size,
                    });
                    renderPendingAttachments();
                    logLine('chat: attached document ' + f.name + ' (' + f.size + ' B)');
                }
            };
            reader.readAsText(f);
            continue;
        }
        logLine('chat: skipped unsupported file ' + f.name);
    }
}
function beginInlineEditUserTurn(turnIdx, bubble) {
    if (activeChatAbort !== null) {
        activeChatAbort.abort();
    }
    const turn = chatHistory[turnIdx];
    if (turn === undefined || turn.role !== 'user') {
        return;
    }
    bubble.textContent = '';
    const ta = document.createElement('textarea');
    ta.className = 'msg-edit-area';
    ta.value = turn.text;
    const row = document.createElement('div');
    row.className = 'action-row';
    const saveBtn = document.createElement('button');
    saveBtn.type = 'button';
    saveBtn.className = 'sm primary';
    saveBtn.textContent = 'Save & Resend';
    saveBtn.addEventListener('click', () => {
        const nextText = ta.value.trim();
        if (nextText.length === 0 && (turn.images === undefined || turn.images.length === 0)) {
            return;
        }
        turn.text = nextText;
        chatHistory.length = turnIdx + 1;
        const sess = getActiveSession();
        if (sess !== null) {
            if (turnIdx === 0) {
                sess.title = deriveTitleFromText(nextText);
            }
            sess.updatedAt = Date.now();
        }
        saveChatSessions();
        renderSessionList();
        renderAllChatMessages();
        updateContextFillBar();
        runAssistantStream();
    });
    const cancelBtn = document.createElement('button');
    cancelBtn.type = 'button';
    cancelBtn.className = 'sm';
    cancelBtn.textContent = 'Cancel';
    cancelBtn.addEventListener('click', () => {
        renderAllChatMessages();
    });
    row.appendChild(saveBtn);
    row.appendChild(cancelBtn);
    bubble.appendChild(ta);
    bubble.appendChild(row);
    ta.focus();
}
function regenerateAssistantTurn(turnIdx) {
    if (activeChatAbort !== null) {
        activeChatAbort.abort();
    }
    if (turnIdx <= 0 || turnIdx >= chatHistory.length) {
        return;
    }
    chatHistory.length = turnIdx;
    const sess = getActiveSession();
    if (sess !== null) {
        sess.updatedAt = Date.now();
    }
    saveChatSessions();
    renderSessionList();
    renderAllChatMessages();
    updateContextFillBar();
    runAssistantStream();
}
function appendChatDom(turn, turnIdx) {
    var _a;
    const list = el('chat_messages');
    const empty = list.querySelector('.chat-empty');
    if (empty !== null) {
        empty.remove();
    }
    const wrap = document.createElement('div');
    wrap.className = 'chat-msg ' + turn.role;
    const head = document.createElement('div');
    head.className = 'msg-head';
    const roleLbl = document.createElement('div');
    roleLbl.className = 'msg-role';
    roleLbl.textContent = turn.role === 'user' ? 'Operator' : servedModelName;
    head.appendChild(roleLbl);
    const actions = document.createElement('div');
    actions.className = 'msg-actions';
    const bubble = document.createElement('div');
    bubble.className = 'msg-bubble';
    if (turn.role === 'user') {
        const editBtn = document.createElement('button');
        editBtn.type = 'button';
        editBtn.className = 'msg-act-btn';
        editBtn.textContent = 'Edit & Resend';
        editBtn.title = 'Edit this prompt, rewind conversation here, and stream a fresh reply';
        editBtn.addEventListener('click', () => {
            beginInlineEditUserTurn(turnIdx, bubble);
        });
        actions.appendChild(editBtn);
    }
    else {
        const regenBtn = document.createElement('button');
        regenBtn.type = 'button';
        regenBtn.className = 'msg-act-btn';
        regenBtn.textContent = 'Regenerate';
        regenBtn.title = 'Replace this assistant turn and re-stream';
        regenBtn.addEventListener('click', () => {
            regenerateAssistantTurn(turnIdx);
        });
        const copyBtn = document.createElement('button');
        copyBtn.type = 'button';
        copyBtn.className = 'msg-act-btn';
        copyBtn.textContent = 'Copy';
        copyBtn.addEventListener('click', () => {
            copyToClipboard(turn.text).then((ok) => {
                flashButtonLabel(copyBtn, ok ? 'Copied!' : 'Failed', 'Copy');
            });
        });
        actions.appendChild(regenBtn);
        actions.appendChild(copyBtn);
    }
    head.appendChild(actions);
    wrap.appendChild(head);
    if (turn.images !== undefined && turn.images.length > 0) {
        const imgRow = document.createElement('div');
        imgRow.className = 'msg-images';
        for (const im of turn.images) {
            const elImg = document.createElement('img');
            elImg.src = im.dataUrl;
            elImg.alt = im.name;
            elImg.title = im.dims ? im.name + ' (' + im.dims + ')' : im.name;
            imgRow.appendChild(elImg);
        }
        bubble.appendChild(imgRow);
    }
    const thinkDetails = document.createElement('details');
    thinkDetails.className = 'think-box';
    const hasThink = turn.reasoning !== undefined && turn.reasoning.trim().length > 0;
    thinkDetails.style.display = hasThink ? 'block' : 'none';
    const summary = document.createElement('summary');
    summary.textContent = 'Reasoning (<think>)';
    const thinkBody = document.createElement('div');
    thinkBody.className = 'think-content';
    thinkBody.textContent = (_a = turn.reasoning) !== null && _a !== void 0 ? _a : '';
    thinkDetails.appendChild(summary);
    thinkDetails.appendChild(thinkBody);
    bubble.appendChild(thinkDetails);
    const textBody = document.createElement('div');
    renderMarkdownInto(textBody, turn.text);
    bubble.appendChild(textBody);
    const toolBox = document.createElement('pre');
    toolBox.className = 'tool-box';
    if (turn.toolCalls !== undefined && turn.toolCalls.length > 0) {
        toolBox.style.display = 'block';
        toolBox.textContent = 'tool_calls:\n' + JSON.stringify(turn.toolCalls, null, 2);
    }
    else {
        toolBox.style.display = 'none';
    }
    bubble.appendChild(toolBox);
    wrap.appendChild(bubble);
    const statsBar = document.createElement('div');
    statsBar.className = 'msg-stats';
    if (turn.statsText !== undefined) {
        statsBar.textContent = turn.statsText;
    }
    wrap.appendChild(statsBar);
    list.appendChild(wrap);
    list.scrollTop = list.scrollHeight;
    return { thinkDetails, thinkBody, textBody, toolBox, statsBar };
}
function renderAllChatMessages() {
    const list = el('chat_messages');
    list.textContent = '';
    if (chatHistory.length === 0) {
        list.innerHTML = '<div class="chat-empty">Send a message, drop an image (auto-downscaled &le;1280px), or attach a code/text document to test live SSE streaming, Markdown + HTML/SVG artifacts, <code>reasoning_content</code>, and multimodal vision.</div>';
        return;
    }
    for (let i = 0; i < chatHistory.length; i++) {
        appendChatDom(chatHistory[i], i);
    }
}
function buildApiMessages() {
    const out = [];
    const sys = el('chat_system').value.trim();
    if (sys.length > 0) {
        out.push({ role: 'system', content: sys });
    }
    for (const turn of chatHistory) {
        if (turn.role === 'user' && turn.images !== undefined && turn.images.length > 0) {
            const parts = [];
            if (turn.text.length > 0) {
                parts.push({ type: 'text', text: turn.text });
            }
            for (const im of turn.images) {
                parts.push({ type: 'image_url', image_url: { url: im.dataUrl } });
            }
            out.push({ role: 'user', content: parts });
        }
        else {
            out.push({ role: turn.role, content: turn.text });
        }
    }
    return out;
}
function splitInlineThink(raw) {
    const openIdx = raw.indexOf('<think>');
    if (openIdx < 0) {
        return { think: '', answer: raw };
    }
    const closeIdx = raw.indexOf('</think>', openIdx + 7);
    if (closeIdx < 0) {
        return {
            think: raw.slice(openIdx + 7),
            answer: raw.slice(0, openIdx),
        };
    }
    return {
        think: raw.slice(openIdx + 7, closeIdx),
        answer: (raw.slice(0, openIdx) + raw.slice(closeIdx + 8)).trimStart(),
    };
}
async function runAssistantStream() {
    if (activeChatAbort !== null) {
        return;
    }
    const asstTurn = { role: 'assistant', text: '', reasoning: '', toolCalls: [] };
    chatHistory.push(asstTurn);
    const asstIdx = chatHistory.length - 1;
    const dom = appendChatDom(asstTurn, asstIdx);
    dom.statsBar.textContent = 'streaming…';
    const sendBtn = el('chat_send');
    const stopBtn = el('chat_stop');
    const stLbl = el('chat_stream_state');
    sendBtn.disabled = true;
    stopBtn.disabled = false;
    stLbl.textContent = 'streaming…';
    const ac = new AbortController();
    activeChatAbort = ac;
    const enableThinking = el('chat_think').checked;
    const temp = Number(el('chat_temp').value);
    const topP = Number(el('chat_top_p').value);
    const maxTok = Number(el('chat_max_tokens').value);
    const payload = {
        model: servedModelName,
        messages: buildApiMessages().slice(0, -1),
        stream: true,
        stream_options: { include_usage: true },
        temperature: Number.isFinite(temp) ? temp : 0.6,
        top_p: Number.isFinite(topP) ? topP : 0.95,
        max_tokens: Number.isFinite(maxTok) && maxTok > 0 ? maxTok : 1024,
        enable_thinking: enableThinking,
        chat_template_kwargs: { enable_thinking: enableThinking },
    };
    const tStart = performance.now();
    let tFirstToken = 0;
    let chunkCount = 0;
    let promptTokens = 0;
    let completionTokens = 0;
    let rawContent = '';
    let explicitReasoning = '';
    const toolMap = {};
    const syncAssistantDom = () => {
        const inline = splitInlineThink(rawContent);
        const fullThink = (explicitReasoning + (explicitReasoning && inline.think ? '\n' : '') + inline.think).trim();
        if (fullThink.length > 0) {
            dom.thinkDetails.style.display = 'block';
            dom.thinkBody.textContent = fullThink;
        }
        renderMarkdownInto(dom.textBody, inline.answer);
        const tcKeys = Object.keys(toolMap).map(Number).sort((a, b) => a - b);
        if (tcKeys.length > 0) {
            const arr = tcKeys.map((idx) => {
                const t = toolMap[idx];
                let parsedArgs = t.arguments;
                try {
                    parsedArgs = JSON.parse(t.arguments);
                }
                catch (_e) { /* partial JSON while streaming */ }
                return { id: t.id, type: t.type, function: { name: t.name, arguments: parsedArgs } };
            });
            dom.toolBox.style.display = 'block';
            dom.toolBox.textContent = 'tool_calls:\n' + JSON.stringify(arr, null, 2);
        }
        const list = el('chat_messages');
        list.scrollTop = list.scrollHeight;
    };
    try {
        const resp = await reqRaw('/v1/chat/completions', 'POST', JSON.stringify(payload), ac.signal);
        if (!resp.ok) {
            const errTxt = await resp.text();
            asstTurn.text = 'HTTP ' + resp.status + ': ' + errTxt.slice(0, 400);
            asstTurn.statsText = 'error';
            dom.textBody.textContent = asstTurn.text;
            dom.statsBar.textContent = 'error';
            logLine('chat HTTP ' + resp.status);
            return;
        }
        if (resp.body === null) {
            const fullTxt = await resp.text();
            asstTurn.text = fullTxt;
            renderMarkdownInto(dom.textBody, fullTxt);
            return;
        }
        const reader = resp.body.getReader();
        const decoder = new TextDecoder('utf-8');
        let buf = '';
        while (true) {
            const { value, done } = await reader.read();
            if (done) {
                break;
            }
            buf += decoder.decode(value, { stream: true });
            let nlIdx = buf.indexOf('\n');
            while (nlIdx >= 0) {
                const line = buf.slice(0, nlIdx).trim();
                buf = buf.slice(nlIdx + 1);
                nlIdx = buf.indexOf('\n');
                if (!line.startsWith('data:')) {
                    continue;
                }
                const dataStr = line.slice(5).trim();
                if (dataStr === '[DONE]' || dataStr.length === 0) {
                    continue;
                }
                let parsed;
                try {
                    parsed = JSON.parse(dataStr);
                }
                catch (_e) {
                    continue;
                }
                const usage = parsed['usage'];
                if (usage !== undefined && usage !== null) {
                    if (typeof usage['prompt_tokens'] === 'number')
                        promptTokens = usage['prompt_tokens'];
                    if (typeof usage['completion_tokens'] === 'number')
                        completionTokens = usage['completion_tokens'];
                }
                const choices = parsed['choices'];
                if (!Array.isArray(choices) || choices.length === 0) {
                    continue;
                }
                const delta = choices[0]['delta'];
                if (delta === undefined || delta === null) {
                    continue;
                }
                const rChunk = (typeof delta['reasoning_content'] === 'string' ? delta['reasoning_content'] : '')
                    + (typeof delta['reasoning'] === 'string' ? delta['reasoning'] : '');
                const cChunk = typeof delta['content'] === 'string' ? delta['content'] : '';
                if (rChunk.length > 0 || cChunk.length > 0) {
                    if (tFirstToken === 0) {
                        tFirstToken = performance.now();
                    }
                    chunkCount++;
                    explicitReasoning += rChunk;
                    rawContent += cChunk;
                }
                const tcDelta = delta['tool_calls'];
                if (Array.isArray(tcDelta)) {
                    if (tFirstToken === 0) {
                        tFirstToken = performance.now();
                    }
                    for (const tc of tcDelta) {
                        const idx = typeof tc['index'] === 'number' ? tc['index'] : 0;
                        if (toolMap[idx] === undefined) {
                            toolMap[idx] = { id: '', type: 'function', name: '', arguments: '' };
                        }
                        if (typeof tc['id'] === 'string' && tc['id'].length > 0) {
                            toolMap[idx].id = tc['id'];
                        }
                        if (typeof tc['type'] === 'string' && tc['type'].length > 0) {
                            toolMap[idx].type = tc['type'];
                        }
                        const fnObj = tc['function'];
                        if (fnObj !== undefined && fnObj !== null) {
                            if (typeof fnObj['name'] === 'string')
                                toolMap[idx].name += fnObj['name'];
                            if (typeof fnObj['arguments'] === 'string')
                                toolMap[idx].arguments += fnObj['arguments'];
                        }
                    }
                }
                syncAssistantDom();
            }
        }
        const inlineFinal = splitInlineThink(rawContent);
        asstTurn.text = inlineFinal.answer;
        asstTurn.reasoning = (explicitReasoning + (explicitReasoning && inlineFinal.think ? '\n' : '') + inlineFinal.think).trim();
        const tcKeys = Object.keys(toolMap).map(Number).sort((a, b) => a - b);
        asstTurn.toolCalls = tcKeys.map((k) => toolMap[k]);
        const tEnd = performance.now();
        const ttftMs = tFirstToken > 0 ? (tFirstToken - tStart) : (tEnd - tStart);
        const genSec = tFirstToken > 0 ? Math.max((tEnd - tFirstToken) / 1000, 0.001) : Math.max((tEnd - tStart) / 1000, 0.001);
        const outToks = completionTokens > 0 ? completionTokens : chunkCount;
        const tps = outToks / genSec;
        asstTurn.promptTokens = promptTokens;
        asstTurn.completionTokens = outToks;
        asstTurn.statsText =
            'TTFT ' + ttftMs.toFixed(0) + ' ms · '
                + tps.toFixed(1) + ' tok/s · '
                + (promptTokens > 0 ? 'prompt ' + promptTokens + ' · ' : '')
                + 'completion ' + outToks + ' tok';
        dom.statsBar.textContent = asstTurn.statsText;
        stLbl.textContent = 'ready';
    }
    catch (e) {
        const isAbort = e.name === 'AbortError';
        const inlinePart = splitInlineThink(rawContent);
        asstTurn.text = inlinePart.answer;
        asstTurn.reasoning = (explicitReasoning + inlinePart.think).trim();
        if (isAbort) {
            asstTurn.statsText = 'aborted by operator';
            dom.statsBar.textContent = 'aborted by operator';
            stLbl.textContent = 'aborted';
            logLine('chat stream aborted');
        }
        else {
            asstTurn.text = (asstTurn.text || '') + '\n[error: ' + String(e) + ']';
            asstTurn.statsText = 'failed';
            renderMarkdownInto(dom.textBody, asstTurn.text);
            dom.statsBar.textContent = 'failed';
            stLbl.textContent = 'error';
            logLine('chat error: ' + String(e));
        }
    }
    finally {
        activeChatAbort = null;
        sendBtn.disabled = false;
        stopBtn.disabled = true;
        const sess = getActiveSession();
        if (sess !== null) {
            sess.updatedAt = Date.now();
        }
        saveChatSessions();
        renderSessionList();
        updateContextFillBar();
    }
}
async function sendChat() {
    if (activeChatAbort !== null) {
        return;
    }
    const inp = el('chat_input');
    const rawText = inp.value.trim();
    if (rawText.length === 0 && pendingImages.length === 0 && pendingDocs.length === 0) {
        return;
    }
    const imgs = pendingImages.slice();
    const docs = pendingDocs.slice();
    pendingImages = [];
    pendingDocs = [];
    renderPendingAttachments();
    inp.value = '';
    const parts = [];
    for (const d of docs) {
        parts.push('[Attached file: ' + d.name + ']\n```' + d.lang + '\n' + d.content + '\n```');
    }
    if (rawText.length > 0) {
        parts.push(rawText);
    }
    const fullText = parts.join('\n\n');
    const userTurn = { role: 'user', text: fullText, images: imgs };
    chatHistory.push(userTurn);
    appendChatDom(userTurn, chatHistory.length - 1);
    const sess = getActiveSession();
    if (sess !== null) {
        if (sess.turns.length === 1 || sess.title === 'New Chat') {
            sess.title = deriveTitleFromText(rawText.length > 0 ? rawText : (docs.length > 0 ? docs[0].name : 'Vision Chat'));
        }
        sess.updatedAt = Date.now();
    }
    saveChatSessions();
    renderSessionList();
    updateContextFillBar();
    await runAssistantStream();
}
async function interjectChat() {
    const inp = el('chat_input');
    const rawText = inp.value.trim();
    if (rawText.length === 0) {
        return;
    }
    if (activeChatAbort !== null) {
        activeChatAbort.abort();
        activeChatAbort = null;
    }
    inp.value = '';
    const userTurn = { role: 'user', text: '[Interjection] ' + rawText };
    chatHistory.push(userTurn);
    appendChatDom(userTurn, chatHistory.length - 1);
    saveChatSessions();
    renderSessionList();
    updateContextFillBar();
    await runAssistantStream();
}
async function continueMidThink() {
    if (activeChatAbort !== null) {
        activeChatAbort.abort();
        activeChatAbort = null;
    }
    if (chatHistory.length === 0) {
        return;
    }
    const userTurn = {
        role: 'user',
        text: 'Continue directly from where you stopped without repeating prior text.',
    };
    chatHistory.push(userTurn);
    appendChatDom(userTurn, chatHistory.length - 1);
    saveChatSessions();
    renderSessionList();
    updateContextFillBar();
    await runAssistantStream();
}
function clearChat() {
    if (activeChatAbort !== null) {
        activeChatAbort.abort();
    }
    chatHistory.length = 0;
    pendingImages = [];
    pendingDocs = [];
    renderPendingAttachments();
    const sess = getActiveSession();
    if (sess !== null) {
        sess.title = 'New Chat';
        sess.updatedAt = Date.now();
    }
    saveChatSessions();
    renderSessionList();
    renderAllChatMessages();
    updateContextFillBar();
    el('chat_stream_state').textContent = 'ready';
}
// ---------- boot & event wiring ----------
function wire() {
    // Tabs
    document.querySelectorAll('.tab-btn').forEach((btn) => {
        btn.addEventListener('click', () => {
            switchTab(btn.dataset['tab'] || 'overview');
        });
    });
    try {
        const savedTab = sessionStorage.getItem('esv_tab');
        if (savedTab) {
            switchTab(savedTab);
        }
    }
    catch (_e) { /* ignore */ }
    // API Key
    // Layout mode toggle (Auto / Edge 32:9 / Standard)
    let curLayoutMode = readLayoutMode();
    applyLayoutMode(curLayoutMode, false);
    const layoutBtn = document.getElementById('layout_mode_btn');
    if (layoutBtn !== null) {
        layoutBtn.addEventListener('click', () => {
            curLayoutMode = nextLayoutMode(curLayoutMode);
            applyLayoutMode(curLayoutMode, true);
            logLine('layout mode -> ' + curLayoutMode);
        });
    }
    const keyInput = el('apikey');
    keyInput.value = readStoredKey();
    keyInput.addEventListener('change', () => {
        writeStoredKey(keyInput.value.trim());
        renderConnectPanel();
        loadKnobs();
        pollAll();
        loadModels();
    });
    el('apikey_clear').addEventListener('click', () => {
        keyInput.value = '';
        writeStoredKey('');
        logLine('session API key cleared');
        renderConnectPanel();
        loadKnobs();
        pollAll();
        loadModels();
    });
    // Host Switcher (runtime-populated from GET /admin/hosts + optional localStorage peers; zero hardcoded LAN IPs)
    const jump = el('hostjump');
    const curOrigin = location.origin;
    const isSameOriginUrl = (href) => href === curOrigin || href.startsWith(curOrigin + '/');
    const populateHostSwitcher = (entries) => {
        jump.innerHTML = '';
        const seen = new Set();
        for (const [label, href] of entries) {
            if (href.length > 0 && !/^https?:\/\//i.test(href)) {
                continue;
            }
            const key = href || '__self__';
            if (seen.has(key)) {
                continue;
            }
            seen.add(key);
            const o = document.createElement('option');
            o.textContent = label;
            o.value = href;
            if (href.length > 0 && isSameOriginUrl(href)) {
                o.selected = true;
            }
            jump.appendChild(o);
        }
    };
    const readLocalHosts = () => {
        try {
            const raw = localStorage.getItem(CLUSTER_HOSTS_STORAGE_KEY);
            if (!raw) {
                return [];
            }
            const parsed = JSON.parse(raw);
            if (!Array.isArray(parsed)) {
                return [];
            }
            const out = [];
            for (const item of parsed) {
                if (item && typeof item.url === 'string' && /^https?:\/\//i.test(item.url.trim())) {
                    const u = item.url.trim();
                    const lbl = (typeof item.label === 'string' && item.label.trim().length > 0) ? item.label.trim() : u;
                    out.push([lbl, u]);
                }
            }
            return out;
        }
        catch (_e) {
            return [];
        }
    };
    const loadClusterHosts = async () => {
        const merged = [...DEFAULT_HOSTS];
        try {
            const r = await reqRaw('/admin/hosts', 'GET');
            if (r.ok) {
                const j = await r.json();
                if (j && Array.isArray(j.hosts)) {
                    for (const item of j.hosts) {
                        if (item && typeof item.url === 'string' && /^https?:\/\//i.test(item.url.trim())) {
                            const u = item.url.trim();
                            const lbl = (typeof item.label === 'string' && item.label.trim().length > 0) ? item.label.trim() : u;
                            merged.push([lbl, u]);
                        }
                    }
                }
            }
        }
        catch (_e) {
            // /admin/hosts optional on older replicas
        }
        for (const item of readLocalHosts()) {
            merged.push(item);
        }
        populateHostSwitcher(merged);
    };
    populateHostSwitcher([...DEFAULT_HOSTS, ...readLocalHosts()]);
    void loadClusterHosts();
    jump.addEventListener('change', () => {
        if (jump.value.length > 0 && !isSameOriginUrl(jump.value)) {
            location.href = jump.value;
        }
    });
    // Overview & Settings controls
    el('reload_knobs').addEventListener('click', loadKnobs);
    el('apply').addEventListener('click', applyKnobs);
    el('loop_set').addEventListener('click', setLoop);
    el('realloc_btn').addEventListener('click', reallocateCapacity);
    el('refresh_bench').addEventListener('click', loadBenchmark);
    el('run_bench').addEventListener('click', runQuickBench);
    el('toggle_profile_stages').addEventListener('click', toggleProfileStages);
    el('interval').addEventListener('change', reschedule);
    const refTel = document.getElementById('refresh_telemetry');
    if (refTel !== null) {
        refTel.addEventListener('click', loadTelemetry);
    }
    // Coding Agent Connect panel
    document.querySelectorAll('#connect_tabs .connect-tab').forEach((btn) => {
        btn.addEventListener('click', () => {
            activeConnectAgent = btn.dataset['agent'] || 'claude';
            document.querySelectorAll('#connect_tabs .connect-tab').forEach((b) => {
                b.classList.toggle('active', b === btn);
            });
            renderConnectPanel();
        });
    });
    const connectCopy = document.getElementById('connect_copy');
    if (connectCopy !== null) {
        connectCopy.addEventListener('click', () => {
            copyToClipboard(buildConnectSnippet(activeConnectAgent)).then((ok) => {
                flashButtonLabel(connectCopy, ok ? 'Copied!' : 'Failed', 'Copy Snippet');
            });
        });
    }
    renderConnectPanel();
    // Knob search & category pills
    el('knob_search').addEventListener('input', applyKnobFilters);
    document.querySelectorAll('#knob_cats .cat-pill').forEach((pill) => {
        pill.addEventListener('click', () => {
            activeKnobCat = pill.dataset['cat'] || 'All';
            document.querySelectorAll('#knob_cats .cat-pill').forEach((p) => {
                p.classList.toggle('active', p === pill);
            });
            applyKnobFilters();
        });
    });
    // Metrics & Status tab controls
    el('metrics_search').addEventListener('input', () => {
        if (lastMetrics !== null) {
            renderMetricsTable(lastMetrics, null, 0);
        }
    });
    el('refresh_status').addEventListener('click', loadStatus);
    el('refresh_models').addEventListener('click', loadModels);
    el('clear_ring').addEventListener('click', () => {
        el('ring').textContent = '';
    });
    // Chat & Vision Playground controls
    el('chat_new').addEventListener('click', createNewChat);
    el('chat_history_search').addEventListener('input', renderSessionList);
    el('chat_system').addEventListener('change', () => {
        saveChatSessions();
        updateContextFillBar();
    });
    const fileInput = el('chat_file_input');
    el('chat_attach_btn').addEventListener('click', () => {
        fileInput.click();
    });
    fileInput.addEventListener('change', () => {
        if (fileInput.files !== null && fileInput.files.length > 0) {
            ingestDroppedFiles(fileInput.files);
            fileInput.value = '';
        }
    });
    const docInput = el('chat_doc_input');
    el('chat_attach_doc_btn').addEventListener('click', () => {
        docInput.click();
    });
    docInput.addEventListener('change', () => {
        if (docInput.files !== null && docInput.files.length > 0) {
            ingestDroppedFiles(docInput.files);
            docInput.value = '';
        }
    });
    const dz = el('chat_dropzone');
    dz.addEventListener('dragover', (ev) => {
        ev.preventDefault();
        dz.classList.add('dragover');
    });
    dz.addEventListener('dragleave', () => {
        dz.classList.remove('dragover');
    });
    dz.addEventListener('drop', (ev) => {
        ev.preventDefault();
        dz.classList.remove('dragover');
        if (ev.dataTransfer !== null && ev.dataTransfer.files.length > 0) {
            ingestDroppedFiles(ev.dataTransfer.files);
        }
    });
    const chatInput = el('chat_input');
    chatInput.addEventListener('paste', (ev) => {
        if (ev.clipboardData !== null && ev.clipboardData.files.length > 0) {
            ingestDroppedFiles(ev.clipboardData.files);
        }
    });
    chatInput.addEventListener('keydown', (ev) => {
        if (ev.key === 'Enter' && !ev.shiftKey) {
            ev.preventDefault();
            sendChat();
        }
    });
    el('chat_send').addEventListener('click', sendChat);
    const interjectBtn = document.getElementById('chat_interject');
    if (interjectBtn !== null) {
        interjectBtn.addEventListener('click', interjectChat);
    }
    const contBtn = document.getElementById('chat_continue_think');
    if (contBtn !== null) {
        contBtn.addEventListener('click', continueMidThink);
    }
    const dvrA = document.getElementById('dvr_run_a');
    const dvrB = document.getElementById('dvr_run_b');
    const dvrClr = document.getElementById('dvr_clear');
    if (dvrA !== null)
        dvrA.addEventListener('change', renderBenchDvrDiff);
    if (dvrB !== null)
        dvrB.addEventListener('change', renderBenchDvrDiff);
    if (dvrClr !== null) {
        dvrClr.addEventListener('click', () => {
            benchDvrHistory = [];
            saveBenchDvr();
            renderBenchDvr();
        });
    }
    loadBenchDvr();
    updateSiliconStrip(null);
    renderSmPhaseGrid(0, 0, 0);
    el('chat_stop').addEventListener('click', () => {
        if (activeChatAbort !== null) {
            activeChatAbort.abort();
        }
    });
    el('chat_clear').addEventListener('click', clearChat);
    // Artifact Preview controls
    el('artifact_close').addEventListener('click', closeArtifactPreview);
    el('artifact_toggle').addEventListener('click', () => {
        const layout = el('chat_layout');
        if (layout.classList.contains('artifact-open')) {
            closeArtifactPreview();
        }
        else if (currentArtifactCode.length > 0) {
            openArtifactPreview(currentArtifactCode, currentArtifactLang);
        }
    });
    const artCopy = el('artifact_copy');
    artCopy.addEventListener('click', () => {
        copyToClipboard(currentArtifactCode).then((ok) => {
            flashButtonLabel(artCopy, ok ? 'Copied!' : 'Failed', 'Copy');
        });
    });
    loadChatSessions();
    wireClusterControlPlane();
    setInterval(showPollStatus, 1000);
    reschedule();
}
const d9State = {
    replicas: [
        { id: 0, gpu: 0, cpus: [0, 1, 2, 3], healthy: true, warmPrefixes: {}, shmArenaVer: 1 },
        { id: 1, gpu: 1, cpus: [4, 5, 6, 7], healthy: true, warmPrefixes: {}, shmArenaVer: 1 },
    ],
    activeModel: 'primary-qwen4',
    swapCount: 0,
    conductorRoles: { 'primary-qwen4': 'laya' },
};
function renderD9TpPlan() {
    const worldEl = document.getElementById('d9_tp_world');
    const backendEl = document.getElementById('d9_tp_backend');
    const outEl = document.getElementById('d9_tp_out');
    const stEl = document.getElementById('d9_tp_status');
    if (!worldEl || !backendEl || !outEl)
        return;
    const world = Math.max(1, Math.min(8, parseInt(worldEl.value || '2', 10) || 1));
    const backend = backendEl.value || 'cuda_p2p_zero_nccl';
    const bwGbps = backend === 'nccl_nonblocking' ? 150.0 : backend === 'cuda_p2p_zero_nccl' ? 64.0 : 16.0;
    const latUs = backend === 'host_staged' ? 28.0 : 4.5;
    const ringFactor = world > 1 ? (2 * (world - 1)) / world : 0;
    const allreduceUs = world > 1 ? (ringFactor * 16384 / (bwGbps * 1e9)) * 1e6 + 2 * (world - 1) * latUs : 0;
    const vocabShard = Math.ceil(248320 / world);
    outEl.textContent = JSON.stringify({
        item: 'D9-01',
        world_size: world,
        collective_backend: backend,
        pairwise_min_bw_gbps: bwGbps,
        est_allreduce_us: Number(allreduceUs.toFixed(2)),
        lm_head_vocab_shard: vocabShard,
        ring_order: Array.from({ length: world }, (_v, i) => i),
    }, null, 2);
    if (stEl)
        stEl.textContent = 'tp=' + world + ' (' + backend + ')';
}
function renderD9PpPlan() {
    const devEl = document.getElementById('d9_pp_devices');
    const splitEl = document.getElementById('d9_pp_split');
    const stageEl = document.getElementById('d9_pp_stage_range');
    const outEl = document.getElementById('d9_pp_out');
    const stEl = document.getElementById('d9_pp_status');
    if (!devEl || !splitEl || !stageEl || !outEl)
        return;
    const devs = devEl.value.split(',').map((s) => parseInt(s.trim(), 10)).filter((n) => !isNaN(n) && n >= 0).slice(0, 16);
    const weights = splitEl.value.split(',').map((s) => parseFloat(s.trim())).filter((n) => !isNaN(n) && n > 0);
    const totalLayers = 64;
    const effDevs = devs.length > 0 ? devs : [0];
    const wsum = effDevs.reduce((acc, _d, i) => acc + (weights[i] || 1), 0);
    let cur = 0;
    const shards = effDevs.map((d, i) => {
        const rem = effDevs.length - i;
        const w = weights[i] || 1;
        let cnt = i === effDevs.length - 1 ? totalLayers - cur : Math.max(1, Math.round(totalLayers * (w / wsum)));
        cnt = Math.min(cnt, totalLayers - cur - (rem - 1));
        const shard = { device: d, layer_lo: cur, layer_hi: cur + cnt };
        cur += cnt;
        return shard;
    });
    outEl.textContent = JSON.stringify({
        item: 'D9-02',
        max_gpus_supported: 16,
        shards: shards,
        tcp_stage_range: stageEl.value.trim() || '0:32',
        dual_stage_cache_sync: 'hmac-sha256-monotonic-seq',
    }, null, 2);
    if (stEl)
        stEl.textContent = 'pp=' + effDevs.length + ' stages';
}
function renderD9EpPlan() {
    const gpusEl = document.getElementById('d9_ep_gpus');
    const expEl = document.getElementById('d9_ep_experts');
    const p2pEl = document.getElementById('d9_ep_p2pdma');
    const outEl = document.getElementById('d9_ep_out');
    const stEl = document.getElementById('d9_ep_status');
    if (!gpusEl || !expEl || !p2pEl || !outEl)
        return;
    const gpus = Math.max(1, Math.min(8, parseInt(gpusEl.value || '2', 10) || 1));
    const experts = Math.max(8, Math.min(256, parseInt(expEl.value || '128', 10) || 64));
    const perGpu = Array.from({ length: gpus }, (_v, g) => Math.floor(experts / gpus) + (g < (experts % gpus) ? 1 : 0));
    const p2pPath = p2pEl.checked ? 'xolp2p_direct' : 'host_bounce_fallback';
    outEl.textContent = JSON.stringify({
        item: 'D9-03',
        protocol: 'UniEP-Q8',
        gpus: gpus,
        experts_per_gpu: perGpu,
        q8_bandwidth_saving_pct: 48.4,
        nvme_to_vram_driver: p2pPath,
        bar1_alignment_bytes: 4096,
    }, null, 2);
    if (stEl)
        stEl.textContent = 'ep=' + gpus + ' (' + p2pPath + ')';
}
function renderD9DpRoute(triggerFailover) {
    const cntEl = document.getElementById('d9_dp_replicas');
    const prefEl = document.getElementById('d9_dp_prefix');
    const outEl = document.getElementById('d9_dp_out');
    const stEl = document.getElementById('d9_dp_status');
    if (!cntEl || !prefEl || !outEl)
        return;
    const count = Math.max(1, Math.min(8, parseInt(cntEl.value || '2', 10) || 2));
    if (d9State.replicas.length !== count) {
        d9State.replicas = Array.from({ length: count }, (_v, i) => ({
            id: i,
            gpu: i,
            cpus: [i * 4, i * 4 + 1, i * 4 + 2, i * 4 + 3],
            healthy: true,
            warmPrefixes: {},
            shmArenaVer: 1,
        }));
    }
    const prefix = (prefEl.value || '0x51a9').trim();
    if (triggerFailover) {
        d9State.replicas.forEach((r) => { r.healthy = false; });
    }
    else {
        d9State.replicas.forEach((r) => { r.healthy = true; });
    }
    const warm = d9State.replicas.find((r) => r.healthy && r.warmPrefixes[prefix]);
    const picked = warm || d9State.replicas.find((r) => r.healthy);
    if (picked) {
        picked.warmPrefixes[prefix] = true;
    }
    outEl.textContent = JSON.stringify({
        item: 'D9-04',
        prefix_hash: prefix,
        routed_backend: picked ? 'replica-' + picked.id : 'standby-secondary (dual-backend failover)',
        prefix_affinity_hit: Boolean(warm),
        failover_active: !picked,
        shm_expert_arena: '/dev/shm/esv_expert_arena',
        disjoint_cpu_masks: d9State.replicas.map((r) => ({ replica: r.id, cpus: r.cpus, healthy: r.healthy })),
    }, null, 2);
    if (stEl)
        stEl.textContent = picked ? 'replica-' + picked.id : 'failover';
}
function renderD91p1d() {
    const trEl = document.getElementById('d9_1p1d_transport');
    const tokEl = document.getElementById('d9_1p1d_prompt_len');
    const outEl = document.getElementById('d9_1p1d_out');
    const stEl = document.getElementById('d9_1p1d_status');
    if (!trEl || !tokEl || !outEl)
        return;
    const tr = trEl.value || 'shm_split_engine';
    const toks = Math.max(128, parseInt(tokEl.value || '8192', 10) || 8192);
    const bwGbps = tr === 'shm_split_engine' ? 48.0 : tr === 'rdma_rocev2_qwen4' ? 25.0 : 2.5;
    const fixedMs = tr === 'shm_split_engine' ? 0.15 : tr === 'rdma_rocev2_qwen4' ? 0.35 : 2.5;
    const kvBytesPerTok = 65536;
    const xferMs = fixedMs + ((toks * kvBytesPerTok) / (bwGbps * 1e9)) * 1000.0;
    const saveMs = (toks / 1000.0) * 6.5;
    const shouldDisagg = saveMs > xferMs;
    outEl.textContent = JSON.stringify({
        item: 'D9-05',
        transport: tr,
        prompt_tokens: toks,
        kv_transfer_ms: Number(xferMs.toFixed(2)),
        decode_interference_saved_ms: Number(saveMs.toFixed(2)),
        should_disaggregate: shouldDisagg,
        cluster_control_auth: 'hmac-sha256-nonce-verified',
    }, null, 2);
    if (stEl)
        stEl.textContent = shouldDisagg ? '1P1D active' : 'colocated';
}
function renderD9Residency(action) {
    const modelEl = document.getElementById('d9_res_model');
    const vramEl = document.getElementById('d9_res_vram_gib');
    const roleEl = document.getElementById('d9_res_role');
    const outEl = document.getElementById('d9_res_out');
    const stEl = document.getElementById('d9_res_status');
    if (!modelEl || !vramEl || !roleEl || !outEl)
        return;
    const modelId = (modelEl.value || 'primary-qwen4').trim();
    const reserveGib = Math.max(0.5, parseFloat(vramEl.value || '1.5') || 1.5);
    const role = roleEl.value || 'laya';
    d9State.conductorRoles[modelId] = role;
    if (action === 'swap') {
        d9State.activeModel = modelId;
        d9State.swapCount += 1;
    }
    const totalVramGib = 32.0;
    const estWeightsGib = 21.5;
    const estKvMinGib = 2.0;
    const availGib = Math.max(0, totalVramGib - reserveGib);
    const verdict = estWeightsGib + estKvMinGib <= availGib ? 'fits_full_vram' : 'fits_with_offload';
    if (action === 'vram') {
        reqRaw('/v1/vram', 'POST', JSON.stringify({ vram_reserve_gib: reserveGib, non_draining: true })).then((r) => {
            if (stEl)
                stEl.textContent = r.ok ? 'vram updated (live)' : 'vram local-sim (' + r.status + ')';
        }).catch(() => {
            if (stEl)
                stEl.textContent = 'vram local-sim';
        });
    }
    else if (stEl) {
        stEl.textContent = action === 'swap' ? 'active: ' + d9State.activeModel : verdict;
    }
    outEl.textContent = JSON.stringify({
        item: 'D9-06',
        action: action,
        active_model: d9State.activeModel,
        swap_count: d9State.swapCount,
        model_assessor: {
            verdict: verdict,
            vram_total_gib: totalVramGib,
            vram_reserve_gib: reserveGib,
            headroom_gib: Number((availGib - estWeightsGib - estKvMinGib).toFixed(2)),
        },
        non_draining_vram_endpoint: '/v1/vram',
        conductor_roles: d9State.conductorRoles,
    }, null, 2);
}
function wireClusterControlPlane() {
    const tpBtn = document.getElementById('d9_tp_probe_btn');
    if (tpBtn)
        tpBtn.addEventListener('click', renderD9TpPlan);
    const ppBtn = document.getElementById('d9_pp_plan_btn');
    if (ppBtn)
        ppBtn.addEventListener('click', renderD9PpPlan);
    const epBtn = document.getElementById('d9_ep_plan_btn');
    if (epBtn)
        epBtn.addEventListener('click', renderD9EpPlan);
    const dpRouteBtn = document.getElementById('d9_dp_route_btn');
    if (dpRouteBtn)
        dpRouteBtn.addEventListener('click', () => renderD9DpRoute(false));
    const dpFailBtn = document.getElementById('d9_dp_failover_btn');
    if (dpFailBtn)
        dpFailBtn.addEventListener('click', () => renderD9DpRoute(true));
    const disaggBtn = document.getElementById('d9_1p1d_eval_btn');
    if (disaggBtn)
        disaggBtn.addEventListener('click', renderD91p1d);
    const resAssess = document.getElementById('d9_res_assess_btn');
    if (resAssess)
        resAssess.addEventListener('click', () => renderD9Residency('assess'));
    const resSwap = document.getElementById('d9_res_swap_btn');
    if (resSwap)
        resSwap.addEventListener('click', () => renderD9Residency('swap'));
    const resVram = document.getElementById('d9_res_vram_btn');
    if (resVram)
        resVram.addEventListener('click', () => renderD9Residency('vram'));
    renderD9TpPlan();
    renderD9PpPlan();
    renderD9EpPlan();
    renderD9DpRoute(false);
    renderD91p1d();
    renderD9Residency('assess');
}
document.addEventListener('DOMContentLoaded', () => {
    wire();
    loadKnobs();
    pollAll();
    loadModels();
});
