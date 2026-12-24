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
async function reqJson(path, method, body, signal) {
    const r = await reqRaw(path, method, body, signal);
    const txt = await r.text();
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
let bootDefaultVals = {};
let loadedDescs = {};
let servedModelName = 'engine-synthesis';
let surfaceDown = false;
let activeKnobCat = 'All';
let currentProfileStages = false;
let activeDebugEndpoint = '/debug/traces/recent';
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
const sparkItl = [];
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
    const valid = ['overview', 'chat', 'image', 'settings', 'metrics', 'cluster'];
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
    var _a, _b, _c, _f, _g, _h, _j, _k, _l, _m, _o, _p, _q, _r, _s, _t, _u, _w, _x, _y, _z, _0, _1, _2, _3, _4, _5, _6, _7, _8, _9, _10, _11, _12, _13, _14, _15, _16, _17, _18, _19, _20, _21, _22, _23, _24, _25, _26, _27, _28, _29, _30, _31, _32, _33, _34, _35, _36, _37, _38, _39, _40;
    const m = lastMetrics !== null && lastMetrics !== void 0 ? lastMetrics : {};
    const st = lastStatus !== null && lastStatus !== void 0 ? lastStatus : {};
    const b = lastBench !== null && lastBench !== void 0 ? lastBench : {};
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
    const maxBatch = (_z = st.max_batch_size) !== null && _z !== void 0 ? _z : Number((_0 = loadedVals['max_batch_size']) !== null && _0 !== void 0 ? _0 : 0);
    const preJobs = (_2 = (_1 = st.prefill_jobs) !== null && _1 !== void 0 ? _1 : m['es_prefill_jobs']) !== null && _2 !== void 0 ? _2 : 0;
    const decJobs = (_4 = (_3 = st.decode_jobs) !== null && _3 !== void 0 ? _3 : m['es_decode_jobs']) !== null && _4 !== void 0 ? _4 : 0;
    el('kpi_slots').textContent = String(activeJobs) + ' / ' + (maxBatch > 0 ? String(maxBatch) : '–');
    el('kpi_slot_detail').textContent = String(preJobs) + ' prefill · ' + String(decJobs) + ' decode';
    // 5. 3-Tier Prefix Cache
    const pfxHits = (_6 = (_5 = b.radix_prefix_hits) !== null && _5 !== void 0 ? _5 : m['es_radix_prefix_hits']) !== null && _6 !== void 0 ? _6 : 0;
    const pfxToks = (_8 = (_7 = b.radix_prefix_tokens) !== null && _7 !== void 0 ? _7 : m['es_radix_prefix_tokens']) !== null && _8 !== void 0 ? _8 : 0;
    const ramHits = (_11 = (_10 = (_9 = st.prefix_ram_hits) !== null && _9 !== void 0 ? _9 : b.prefix_ram_hits) !== null && _10 !== void 0 ? _10 : m['es_prefix_ram_hits']) !== null && _11 !== void 0 ? _11 : 0;
    const diskHits = (_14 = (_13 = (_12 = st.prefix_disk_hits) !== null && _12 !== void 0 ? _12 : b.prefix_disk_hits) !== null && _13 !== void 0 ? _13 : m['es_prefix_disk_hits']) !== null && _14 !== void 0 ? _14 : 0;
    el('kpi_pfx_hits').textContent = fmtCompact(pfxHits);
    el('kpi_pfx_detail').textContent =
        fmtCompact(pfxToks) + ' toks · RAM ' + fmtCompact(ramHits) + ' · NVMe ' + fmtCompact(diskHits);
    // 6. Speculative Accept Rate, K/α breakdown & Faulted Jobs
    const accRateRaw = (_16 = (_15 = m['es_draft_accept_rate']) !== null && _15 !== void 0 ? _15 : m['es_draft_acc_rate']) !== null && _16 !== void 0 ? _16 : 0;
    const accPct = accRateRaw <= 1.0 ? accRateRaw * 100.0 : accRateRaw;
    const specAlpha = accRateRaw <= 1.0 ? accRateRaw : accRateRaw / 100.0;
    const specK = (_17 = b.draft_tokens) !== null && _17 !== void 0 ? _17 : Number((_18 = loadedVals['draft_tokens']) !== null && _18 !== void 0 ? _18 : 0);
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
    const sysKvMb = (_30 = st.sysmem_kv_mb) !== null && _30 !== void 0 ? _30 : Number((_31 = loadedVals['sysmem_kv_mb']) !== null && _31 !== void 0 ? _31 : 0);
    const sysRecMb = (_32 = st.sysmem_recurrent_mb) !== null && _32 !== void 0 ? _32 : Number((_33 = loadedVals['sysmem_recurrent_mb']) !== null && _33 !== void 0 ? _33 : 0);
    const l2Pct = kvTotal > 0 && ramPages > 0 ? clampPct((ramPages / kvTotal) * 100) : (ramPages > 0 ? 15 : 0);
    el('tier_l2_pct').textContent = String(ramPages) + ' pages';
    el('tier_l2_bar').style.width = l2Pct.toFixed(1) + '%';
    el('tier_l2_budget').textContent = 'KV ' + String(sysKvMb) + ' MiB · GDN ' + String(sysRecMb) + ' MiB';
    el('tier_l2_hits').textContent = fmtCompact(ramHits) + ' hits';
    // L3 NVMe DiskTier
    const diskPages = (_36 = (_35 = (_34 = st.prefix_disk_pages) !== null && _34 !== void 0 ? _34 : b.prefix_disk_pages) !== null && _35 !== void 0 ? _35 : m['es_prefix_disk_pages']) !== null && _36 !== void 0 ? _36 : 0;
    const diskBytes = (_38 = (_37 = st.disk_tier_bytes) !== null && _37 !== void 0 ? _37 : m['es_disk_tier_bytes']) !== null && _38 !== void 0 ? _38 : 0;
    const diskMbUsed = diskBytes / (1024 * 1024);
    const diskBudgetMb = (_39 = st.disk_cache_mb) !== null && _39 !== void 0 ? _39 : Number((_40 = loadedVals['disk_cache_mb']) !== null && _40 !== void 0 ? _40 : 0);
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
    renderSparkline('sp_itl_svg', 'sp_itl_val', 'sp_itl_min', 'sp_itl_max', sparkItl, '#f43f5e', ' ms', 1);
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
        if (activeKnobCat === 'Modified Only') {
            catOk = row.classList.contains('dirty');
        }
        else if (activeKnobCat === 'Boot-Hard') {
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
    const diffs = [];
    document.querySelectorAll('#knobs [data-knob]').forEach((ctl) => {
        const row = ctl.closest('.krow');
        const dirty = inputDirty(ctl);
        if (row !== null) {
            row.classList.toggle('dirty', dirty);
        }
        if (dirty) {
            changed++;
            const knob = ctl.dataset['knob'];
            const desc = loadedDescs[knob];
            const oldS = desc !== undefined && desc.write_only ? '(hidden)' : normLoaded(loadedVals[knob]);
            const newVal = currentVal(ctl);
            const newS = desc !== undefined && desc.write_only
                ? '(updated)'
                : (typeof newVal === 'boolean' ? (newVal ? 'true' : 'false') : String(newVal));
            diffs.push(knob + ': ' + oldS + ' → ' + newS);
        }
    });
    const btn = el('apply');
    btn.disabled = surfaceDown || changed === 0;
    btn.textContent = changed > 0 ? 'Apply (' + changed + ') pending' : 'Apply changes';
    const modPill = document.getElementById('cat_pill_modified');
    if (modPill !== null) {
        modPill.textContent = 'Modified Only (' + String(changed) + ')';
    }
    const diffBox = document.getElementById('knob_diff_preview');
    if (diffBox !== null) {
        if (diffs.length > 0) {
            diffBox.style.display = 'block';
            diffBox.textContent = 'Pending Diff Preview (' + String(diffs.length) + '):\n' + diffs.join('\n');
        }
        else {
            diffBox.style.display = 'none';
            diffBox.textContent = '';
        }
    }
    if (activeKnobCat === 'Modified Only') {
        applyKnobFilters();
    }
}
function resetToBootDefaults() {
    if (surfaceDown) {
        return;
    }
    let touched = 0;
    document.querySelectorAll('#knobs [data-knob]').forEach((ctl) => {
        if (ctl.disabled) {
            return;
        }
        const knob = ctl.dataset['knob'];
        const desc = loadedDescs[knob];
        if (desc !== undefined && desc.write_only) {
            if (ctl.value.length > 0) {
                ctl.value = '';
                touched++;
            }
            return;
        }
        const target = bootDefaultVals[knob] !== undefined ? bootDefaultVals[knob] : loadedVals[knob];
        if (target === undefined) {
            return;
        }
        if (ctl instanceof HTMLInputElement && ctl.type === 'checkbox') {
            ctl.checked = Boolean(target);
        }
        else {
            ctl.value = normLoaded(target);
        }
        touched++;
    });
    clearKnobErrors();
    refreshDirtyState();
    applyKnobFilters();
    logLine('reset ' + String(touched) + ' controls to boot defaults (click Apply to commit changes)');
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
                if (bootDefaultVals[key] === undefined) {
                    bootDefaultVals[key] = val;
                }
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
    const staleBanner = document.getElementById('stale_alarm_banner');
    if (document.hidden) {
        span.textContent = 'paused (hidden)';
        span.className = 'meta mono';
        if (staleBanner !== null) {
            staleBanner.style.display = 'none';
        }
        return;
    }
    if (paused) {
        span.textContent = 'paused';
        span.className = 'meta mono';
        if (staleBanner !== null) {
            staleBanner.style.display = 'none';
        }
        return;
    }
    if (lastOkAt === 0) {
        span.textContent = downSince > 0 ? 'down (' + String(downNote) + ')' : 'awaiting poll…';
        span.className = 'meta mono stale_bad';
        if (staleBanner !== null && downSince > 0 && (Date.now() - downSince) > 5000) {
            staleBanner.style.display = 'block';
            staleBanner.textContent = 'STALE SERVER ALARM: engine unreachable for >5s (' + String(downNote) + ')';
        }
        return;
    }
    const ageMs = Date.now() - lastOkAt;
    const ago = Math.round(ageMs / 1000);
    const stale = ageMs > 5000 || ago > 3 * (POLL_MS / 1000);
    span.textContent = ago + 's ago' + (stale ? ' — STALE' : '');
    span.className = stale ? 'meta mono stale_amber' : 'meta mono';
    if (staleBanner !== null) {
        if (ageMs > 5000) {
            staleBanner.style.display = 'block';
            staleBanner.textContent = 'STALE SERVER ALARM: last successful telemetry poll was ' + String(ago) + 's ago (>5s). Server may be stalled or overloaded.';
        }
        else {
            staleBanner.style.display = 'none';
        }
    }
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
async function loadDebugInspector() {
    const out = document.getElementById('debug_inspector_out');
    if (out === null) {
        return;
    }
    out.textContent = 'fetching ' + activeDebugEndpoint + '…';
    try {
        const r = await reqRaw(activeDebugEndpoint, 'GET');
        const txt = await r.text();
        if (!r.ok) {
            out.textContent = activeDebugEndpoint + ' -> HTTP ' + String(r.status) + '\n' + txt.slice(0, 600);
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
        out.textContent = activeDebugEndpoint + ' unavailable (' + String(e) + ')';
    }
}
async function resetKernelCoverage() {
    const btn = document.getElementById('debug_reset_cov');
    if (btn !== null) {
        btn.disabled = true;
    }
    try {
        const r = await reqRaw('/debug/kernel-coverage/reset', 'POST');
        const txt = await r.text();
        logLine('kernel-coverage reset -> HTTP ' + String(r.status) + ' ' + txt.slice(0, 120));
        if (activeDebugEndpoint === '/debug/kernel-coverage') {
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
    var _a, _b, _c, _f, _g, _h, _j, _k, _l, _m;
    if (document.hidden) {
        return;
    }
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
    const itlMs = decTps > 0.01 ? (1000.0 / decTps) : ((_m = m['es_itl_ms']) !== null && _m !== void 0 ? _m : 0);
    pushSpark(sparkDecode, decTps);
    pushSpark(sparkSlots, activeJobs);
    pushSpark(sparkKvPct, kvPct);
    pushSpark(sparkPfxHits, pfxHits);
    pushSpark(sparkItl, itlMs);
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
    frame.setAttribute('sandbox', '');
    const isSvg = currentArtifactLang === 'svg'
        || (/^(?:\uFEFF|\s|<!--[\s\S]*?-->|<\?[\s\S]*?\?>|<!DOCTYPE[^>]*>)*<svg[\s>]/i.test(currentArtifactCode) && currentArtifactCode.toLowerCase().indexOf('<html') < 0);
    if (isSvg) {
        titleEl.textContent = 'SVG Artifact Preview';
        const sanitized = imgStudioSanitizeSvg(currentArtifactCode);
        if (!sanitized.ok) {
            const safeErr = String(sanitized.error || 'SVG rejected by sanitizer')
                .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
            frame.srcdoc = '<!DOCTYPE html><html><head><meta charset="utf-8"><style>'
                + 'html,body{margin:0;padding:12px;background:#0f141e;color:#f87171;font-family:monospace;font-size:13px;}'
                + '</style></head><body>SVG preview blocked: ' + safeErr + '</body></html>';
        }
        else {
            frame.srcdoc = '<!DOCTYPE html><html><head><meta charset="utf-8"><style>'
                + 'html,body{margin:0;padding:12px;width:100%;height:100%;box-sizing:border-box;display:grid;place-items:center;background:#0f141e;color:#e2e8f0;}'
                + 'svg{max-width:100%;max-height:100%;height:auto;}'
                + '</style></head><body>' + sanitized.svg + '</body></html>';
        }
    }
    else {
        titleEl.textContent = 'HTML Artifact Preview';
        frame.srcdoc = '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'; img-src data:;">' + currentArtifactCode;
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
    var _a, _b;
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
    const decodeModeEl = document.getElementById('chat_decode_mode');
    const reasoningEffortEl = document.getElementById('chat_reasoning_effort');
    const decodeMode = decodeModeEl !== null ? decodeModeEl.value : 'default';
    const reasoningEffort = reasoningEffortEl !== null ? reasoningEffortEl.value : 'low';
    const effectiveThinking = enableThinking && reasoningEffort !== 'off';
    const payload = {
        model: servedModelName,
        messages: buildApiMessages().slice(0, -1),
        stream: true,
        stream_options: { include_usage: true },
        temperature: Number.isFinite(temp) ? temp : 0.6,
        top_p: Number.isFinite(topP) ? topP : 0.95,
        max_tokens: Number.isFinite(maxTok) && maxTok > 0 ? maxTok : 1024,
        enable_thinking: effectiveThinking,
        reasoning_effort: reasoningEffort,
        chat_template_kwargs: { enable_thinking: effectiveThinking },
    };
    if (decodeMode !== 'default') {
        payload['decode_mode'] = decodeMode;
    }
    const tStart = performance.now();
    let tFirstToken = 0;
    let chunkCount = 0;
    let promptTokens = 0;
    let completionTokens = 0;
    let streamSpecAlpha = -1;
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
        let curEvent = 'message';
        let curData = [];
        const formatChatSseError = (parsed, rawStr) => {
            if (parsed && typeof parsed === 'object') {
                const errObj = parsed['error'];
                if (errObj && typeof errObj === 'object') {
                    const code = typeof errObj['code'] === 'string'
                        ? errObj['code']
                        : (typeof errObj['type'] === 'string' ? errObj['type'] : '');
                    const msg = typeof errObj['message'] === 'string' ? errObj['message'] : '';
                    return (code ? '[' + code + '] ' : '') + (msg || 'Stream error');
                }
                if (typeof errObj === 'string' && errObj.length > 0) {
                    return errObj;
                }
                if (typeof parsed['message'] === 'string' && parsed['message'].length > 0) {
                    const code = typeof parsed['code'] === 'string' ? parsed['code'] : '';
                    return (code ? '[' + code + '] ' : '') + parsed['message'];
                }
            }
            return rawStr ? rawStr.slice(0, 200) : 'Stream error';
        };
        const dispatchChatSseEvent = () => {
            if (curData.length === 0) {
                curEvent = 'message';
                return;
            }
            const dataStr = curData.join('\n').trim();
            const evt = curEvent;
            curEvent = 'message';
            curData = [];
            if (dataStr === '[DONE]' || dataStr.length === 0) {
                if (evt === 'error') {
                    throw new Error('Stream error');
                }
                return;
            }
            let parsed;
            try {
                parsed = JSON.parse(dataStr);
            }
            catch (_e) {
                if (evt === 'error') {
                    throw new Error(dataStr.slice(0, 200) || 'Malformed SSE error event');
                }
                return;
            }
            if (evt === 'error' || (parsed && (parsed['type'] === 'error' || (parsed['error'] !== undefined && parsed['error'] !== null)))) {
                throw new Error(formatChatSseError(parsed, dataStr));
            }
            const usage = parsed['usage'];
            if (usage !== undefined && usage !== null) {
                if (typeof usage['prompt_tokens'] === 'number')
                    promptTokens = usage['prompt_tokens'];
                if (typeof usage['completion_tokens'] === 'number')
                    completionTokens = usage['completion_tokens'];
                if (typeof usage['spec_accept_rate'] === 'number') {
                    streamSpecAlpha = usage['spec_accept_rate'];
                }
                else if (typeof usage['draft_accept_rate'] === 'number') {
                    streamSpecAlpha = usage['draft_accept_rate'];
                }
            }
            const choices = parsed['choices'];
            if (!Array.isArray(choices) || choices.length === 0) {
                return;
            }
            const delta = choices[0]['delta'];
            if (delta === undefined || delta === null) {
                return;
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
        };
        const processChatSseLine = (rawLine) => {
            const line = rawLine.endsWith('\r') ? rawLine.slice(0, -1) : rawLine;
            if (line === '') {
                dispatchChatSseEvent();
            }
            else if (line.startsWith(':')) {
                // SSE comment heartbeat
            }
            else if (line.startsWith('event:')) {
                curEvent = line.slice(6).trim() || 'message';
            }
            else if (line.startsWith('data:')) {
                const v = line.slice(5);
                curData.push(v.startsWith(' ') ? v.slice(1) : v);
            }
        };
        while (true) {
            const { value, done } = await reader.read();
            if (done) {
                break;
            }
            buf += decoder.decode(value, { stream: true });
            let nlIdx = buf.indexOf('\n');
            while (nlIdx >= 0) {
                const rawLine = buf.slice(0, nlIdx);
                buf = buf.slice(nlIdx + 1);
                nlIdx = buf.indexOf('\n');
                processChatSseLine(rawLine);
            }
        }
        buf += decoder.decode();
        if (buf.length > 0) {
            processChatSseLine(buf);
        }
        if (curData.length > 0) {
            dispatchChatSseEvent();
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
        const rawAlpha = streamSpecAlpha >= 0
            ? streamSpecAlpha
            : (lastMetrics !== null ? ((_b = (_a = lastMetrics['es_draft_accept_rate']) !== null && _a !== void 0 ? _a : lastMetrics['es_draft_acc_rate']) !== null && _b !== void 0 ? _b : -1) : -1);
        const alphaNorm = rawAlpha >= 0 ? (rawAlpha <= 1.0 ? rawAlpha : rawAlpha / 100.0) : -1;
        const alphaStr = alphaNorm >= 0 ? 'spec α ' + alphaNorm.toFixed(2) : 'spec α N/A';
        asstTurn.promptTokens = promptTokens;
        asstTurn.completionTokens = outToks;
        asstTurn.statsText =
            'TTFT ' + ttftMs.toFixed(0) + ' ms · '
                + tps.toFixed(1) + ' tok/s · '
                + alphaStr + ' · '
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
    const resetBootBtn = document.getElementById('reset_boot_defaults');
    if (resetBootBtn !== null) {
        resetBootBtn.addEventListener('click', resetToBootDefaults);
    }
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
    document.querySelectorAll('#debug_tabs .connect-tab').forEach((btn) => {
        btn.addEventListener('click', () => {
            activeDebugEndpoint = btn.dataset['debug'] || '/debug/traces/recent';
            document.querySelectorAll('#debug_tabs .connect-tab').forEach((b) => {
                b.classList.toggle('active', b === btn);
            });
            void loadDebugInspector();
        });
    });
    const dbgRef = document.getElementById('debug_refresh');
    if (dbgRef !== null) {
        dbgRef.addEventListener('click', () => {
            void loadDebugInspector();
        });
    }
    const dbgReset = document.getElementById('debug_reset_cov');
    if (dbgReset !== null) {
        dbgReset.addEventListener('click', () => {
            void resetKernelCoverage();
        });
    }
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
    document.addEventListener('visibilitychange', () => {
        if (document.hidden) {
            showPollStatus();
        }
        else {
            if (!paused) {
                void pollAll();
            }
            showPollStatus();
        }
    });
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
// ---------- stateless Image Studio ----------
const IMG_STUDIO_MAX_UNDO = 25;
const IMG_STUDIO_MAX_UNDO_BYTES = 128 * 1024 * 1024;
let imgStudioNextShortLayerId = 0;
let imgStudioSelection = { active: false, coverage: 0, bbox: null, maskB64: '' };
let imgStudioAutoSelectionApplied = false;
let imgStudioPcTool = 'mask';
let imgStudioPcSelImg = null;
let imgStudioPcSelImgSrc = '';
let imgStudioPcCropRect = null;
let imgStudioPcPerspCorners = [[0, 0], [1, 0], [1, 1], [0, 1]];
let imgStudioPcLassoPts = [];
let imgStudioPcCloneSrc = null;
function imgStudioPcToolCursor(tool) {
    if (tool === 'pc_clone' || tool === 'pc_heal')
        return 'copy';
    if (tool === 'pc_text')
        return 'text';
    if (tool === 'pc_perspective' || tool === 'pc_liquify' || tool === 'pc_transform')
        return 'move';
    if (tool && tool !== 'mask')
        return 'crosshair';
    return '';
}
function imgStudioSyncCanvasCursor() {
    const canvas = document.getElementById('img_canvas');
    if (!canvas)
        return;
    if (typeof imgStudioPanning !== 'undefined' && imgStudioPanning)
        canvas.style.cursor = 'grabbing';
    else if (typeof imgStudioSpaceHeld !== 'undefined' && imgStudioSpaceHeld)
        canvas.style.cursor = 'grab';
    else
        canvas.style.cursor = imgStudioPcToolCursor(imgStudioPcTool);
}
function imgStudioRenderSelectionOverlay(previewFn) {
    const shapeOverlay = document.getElementById('img_shape_overlay');
    if (!shapeOverlay)
        return;
    const sCtx = shapeOverlay.getContext('2d');
    if (!sCtx)
        return;
    const ow = shapeOverlay.width || 512;
    const oh = shapeOverlay.height || 512;
    sCtx.clearRect(0, 0, ow, oh);
    const sel = imgStudioSelection;
    if (sel && sel.active) {
        if (sel.maskB64) {
            const wantSrc = sel.maskB64.startsWith('data:') ? sel.maskB64 : ('data:image/png;base64,' + sel.maskB64);
            if (imgStudioPcSelImg && imgStudioPcSelImgSrc === wantSrc && imgStudioPcSelImg.complete && imgStudioPcSelImg.naturalWidth > 0) {
                sCtx.save();
                sCtx.globalAlpha = 0.24;
                sCtx.drawImage(imgStudioPcSelImg, 0, 0, ow, oh);
                sCtx.restore();
            }
            else if (typeof Image !== 'undefined' && imgStudioPcSelImgSrc !== wantSrc) {
                imgStudioPcSelImgSrc = wantSrc;
                const im = new Image();
                im.onload = () => {
                    if (imgStudioPcSelImgSrc === wantSrc) {
                        imgStudioPcSelImg = im;
                        imgStudioRenderSelectionOverlay();
                    }
                };
                im.src = wantSrc;
            }
        }
        if (Array.isArray(sel.bbox) && sel.bbox.length === 4) {
            const bx = Number(sel.bbox[0] || 0);
            const by = Number(sel.bbox[1] || 0);
            const bw = Number(sel.bbox[2] || 0);
            const bh = Number(sel.bbox[3] || 0);
            const isNorm = bx <= 1 && by <= 1 && bw <= 1 && bh <= 1;
            const x = isNorm ? bx * ow : bx;
            const y = isNorm ? by * oh : by;
            const w = Math.max(1, isNorm ? bw * ow : bw);
            const h = Math.max(1, isNorm ? bh * oh : bh);
            sCtx.save();
            sCtx.strokeStyle = 'rgba(56, 189, 248, 0.95)';
            sCtx.lineWidth = Math.max(1.5, Math.min(ow, oh) / 360);
            if (typeof sCtx.setLineDash === 'function')
                sCtx.setLineDash([6, 4]);
            sCtx.strokeRect(x, y, w, h);
            sCtx.restore();
        }
    }
    if (typeof previewFn === 'function')
        previewFn(sCtx, ow, oh);
}
const IMG_STUDIO_MAX_GALLERY = 24;
const IMG_STUDIO_ASSIST_MAX_B64_BYTES = 6 * 1024 * 1024;
const IMG_STUDIO_ALLOWED_MIMES = ['image/png', 'image/jpeg', 'image/webp', 'image/bmp', 'image/x-ms-bmp'];
const IMG_STUDIO_PREPROCESSORS = [
    'none', 'canny', 'scribble', 'sketch', 'softedge', 'lineart', 'tile',
    'invert', 'threshold', 'mlsd', 'normal', 'depth', 'openpose', 'seg',
    'palette', 'patch_shuffle', 'xdog',
];
const IMG_STUDIO_PREPROC_LABELS = {
    xdog: 'XDoG (Sketch Contours)',
};
const IMG_STUDIO_CHILD_ADJS = [
    { key: 'exposure', label: 'Exposure', min: -2, max: 2, step: 0.05, def: 0 },
    { key: 'levels', label: 'Levels', min: -1, max: 1, step: 0.05, def: 0 },
    { key: 'clarity', label: 'Clarity', min: -1, max: 1, step: 0.05, def: 0 },
    { key: 'dehaze', label: 'Dehaze', min: -1, max: 1, step: 0.05, def: 0 },
    { key: 'grain', label: 'Grain', min: 0, max: 1, step: 0.05, def: 0 },
];
function imgStudioPreprocDisplayLabel(pName) {
    const k = String(pName || '').trim().toLowerCase();
    return IMG_STUDIO_PREPROC_LABELS[k] || String(pName || '');
}
let imgStudioLoras = [];
let imgStudioCns = [];
let imgStudioCnUnits = [];
let imgStudioNextCnId = 1;
let imgStudioPreprocessorsList = IMG_STUDIO_PREPROCESSORS.slice();
let imgStudioPreprocessorsMeta = {};
const IMG_STUDIO_NEURAL_PREPROCS = ['depth', 'normal', 'openpose', 'seg'];
let imgStudioAssets = { models: [], loras: [], embeddings: [], controlnets: [], active_model: '', active_arch: '', resident_bytes: 0, budget_bytes: 0, free_disk_bytes: 0, dirs: {} };
let imgStudioAssetTab = 'model';
let imgStudioUploadAbort = null;
let imgStudioUploadCancelMeta = null;
let imgStudioDroppedFile = null;
let imgStudioCanvasMode = 'sketch';
let imgStudioTool = 'draw';
let imgStudioDrawing = false;
let imgStudioLastPt = null;
let imgStudioShapeStart = null;
let imgStudioMaskBuf = null;
let imgStudioMaskCtx = null;
let imgStudioUndoStack = [];
let imgStudioRedoStack = [];
const IMG_STUDIO_MAX_SNAPSHOTS = 12;
let imgStudioSnapshots = new Map();
let imgStudioUserEditedSinceAgent = false;
let imgStudioAgentApplyingAction = false;
let imgStudioMaskDirty = true;
let imgStudioMaskHasContentCache = false;
let imgStudioTokenSeq = 0;
let imgStudioCatalogSeq = 0;
let imgStudioAssistSeq = 0;
const imgStudioActiveAbortControllers = new Set();
let imgStudioAiEditAbortController = null;
function imgStudioBeginAbortableOp() {
    if (typeof AbortController === 'undefined')
        return null;
    const ac = new AbortController();
    imgStudioActiveAbortControllers.add(ac);
    return ac;
}
function imgStudioEndAbortableOp(ac) {
    if (ac)
        imgStudioActiveAbortControllers.delete(ac);
}
function imgStudioAbortActiveOps() {
    imgStudioActiveAbortControllers.forEach((ac) => {
        try { ac.abort(); } catch (_e) { }
    });
    imgStudioActiveAbortControllers.clear();
    if (imgStudioAiEditAbortController) {
        try { imgStudioAiEditAbortController.abort(); } catch (_e) { }
    }
}
let imgStudioCanvasLoadSeq = 0;
let imgStudioManualEditRev = 0;
let imgStudioCanvasRev = 0;
let imgStudioCnThumbCache = { rev: -1, uri: '' };
let imgStudioModalPrevFocus = null;
let imgStudioActiveModal = null;
let imgStudioActiveModalClose = null;
let imgStudioInitialPresetDone = false;
let imgStudioGallery = [];
let imgStudioSelectedGalleryIdx = -1;
let imgStudioLastSeed = null;
let imgStudioSeedLocked = false;
let imgStudioAdjPickerOpenLayerId = '';
let imgStudioLastOutputUri = '';
let imgStudioLastOutputB64 = '';
let imgStudioLastOutputMime = 'image/png';
let imgStudioLastParams = null;
let imgStudioGenerating = false;
let imgStudioGenerate = null;
let imgStudioGenStartMs = 0;
let imgStudioElapsedTimer = null;
let imgStudioLoadingResidency = false;
let imgStudioWorkflow = 'txt2img';
let imgStudioCanvasExpandedInTxt2Img = false;
let imgStudioCanvasZoom = 'fit';
let imgStudioUserEditedStrength = false;
let imgStudioUserEditedFeather = false;
let imgStudioUserEditedDims = false;
let imgStudioUserEditedSteps = false;
let imgStudioUserEditedCfg = false;
let imgStudioUserEditedSampler = false;
let imgStudioUserEditedScheduler = false;
let imgStudioUserEditedNegPrompt = false;
let imgStudioUserEditedClipSkip = false;
let imgStudioUserEditedGuidanceMode = false;
function imgStudioResetUserEditedFlags() {
    imgStudioUserEditedStrength = false;
    imgStudioUserEditedFeather = false;
    imgStudioUserEditedDims = false;
    imgStudioUserEditedSteps = false;
    imgStudioUserEditedCfg = false;
    imgStudioUserEditedSampler = false;
    imgStudioUserEditedScheduler = false;
    imgStudioUserEditedNegPrompt = false;
    imgStudioUserEditedClipSkip = false;
    imgStudioUserEditedGuidanceMode = false;
}
let imgStudioOutpaintApplied = false;
let imgStudioAutoMaskApplied = false;
let imgStudioMaskRawScratch = null;
let imgStudioMaskRingScratch = null;
let imgStudioMaskOverlayRaf = 0;
let imgStudioBeforeCompareActive = false;
let imgStudioSetCanvasMode = null;
let imgStudioLastGenError = false;
let imgStudioSourceAlphaMask = null;
let imgStudioSourceAlphaW = 0;
let imgStudioSourceAlphaH = 0;
let imgStudioMaskOpacity = 0.55;
let imgStudioAssistStatus = { configured: false, model: '', supports_vision: false };
let imgStudioAssistPrevPrompt = '';
let imgStudioAssistLastPlan = null;
let imgStudioBatchCancelled = false;
let imgStudioBatchLabel = '';
let imgStudioCompareMode = 'off';
let imgStudioCompareSplit = 50;
let imgStudioGridRunning = false;
let imgStudioGridCancel = false;
let imgStudioGridSelected = null;
let imgStudioPngInfo = null;
// Wave C Pro Studio state
const IMG_STUDIO_RECIPES_KEY = 'esv_studio_recipes_v1';
const IMG_STUDIO_IDB_NAME = 'esv_studio_gallery_v1';
const IMG_STUDIO_IDB_STORE = 'entries';
const IMG_STUDIO_ZONE_COLORS = ['#38bdf8', '#f59e0b', '#10b981', '#a78bfa', '#f43f5e', '#2dd4bf'];
const IMG_STUDIO_AC_TAGS = [
    { val: '85mm lens', cat: 'lens' },
    { val: '35mm film grain', cat: 'lens' },
    { val: '50mm prime', cat: 'lens' },
    { val: 'wide angle lens', cat: 'lens' },
    { val: 'macro lens', cat: 'lens' },
    { val: 'shallow depth of field', cat: 'camera' },
    { val: 'low angle shot', cat: 'camera' },
    { val: 'overhead flat lay', cat: 'camera' },
    { val: 'dutch angle', cat: 'camera' },
    { val: 'golden hour lighting', cat: 'light' },
    { val: 'rim lighting', cat: 'light' },
    { val: 'volumetric light', cat: 'light' },
    { val: 'soft diffused studio light', cat: 'light' },
    { val: 'dramatic chiaroscuro', cat: 'light' },
    { val: 'neon backlight', cat: 'light' },
    { val: 'high contrast monochrome', cat: 'style' },
    { val: 'sharp focus', cat: 'detail' },
    { val: 'intricate fine texture', cat: 'detail' },
    { val: 'balanced rule of thirds', cat: 'comp' },
    { val: 'cinematic color grading', cat: 'color' },
];
let imgStudioViewZoom = 1.0;
let imgStudioViewPanX = 0;
let imgStudioViewPanY = 0;
let imgStudioSpaceHeld = false;
let imgStudioPanning = false;
let imgStudioPanStart = null;
let imgStudioLayers = [];
let imgStudioActiveLayerId = '';
let imgStudioNextLayerId = 1;
let imgStudioLassoPts = [];
let imgStudioLassoHoverPt = null;
let imgStudioZones = [];
let imgStudioNextZoneId = 1;
let imgStudioZoneDrawing = false;
let imgStudioZoneStart = null;
let imgStudioGridCellsData = [];
let imgStudioGallerySearch = '';
let imgStudioGalleryFavOnly = false;
let imgStudioGalleryPersist = false;
let imgStudioIdbHandle = null;
let imgStudioRecipes = [];
let imgStudioTokenTimer = null;
let imgStudioAcMatches = [];
let imgStudioAcIndex = -1;
let imgStudioAcTarget = null;
let imgStudioAcRange = null;
let imgStudioBatchQueue = [];
let imgStudioBatchQueueRunning = false;
let imgStudioBatchQueueCancel = false;
let imgStudioPosePeople = [];
let imgStudioPoseActivePerson = 0;
let imgStudioPoseDragIdx = -1;
let imgStudioPoseTargetUnitId = null;
let imgStudioPoseW = 512;
let imgStudioPoseH = 512;
function imgStudioRecommendedPreset(modelName, arch) {
    const nameL = String(modelName || '').toLowerCase();
    let archL = String(arch || '').trim().toLowerCase();
    const hasKw = (kws) => kws.some((k) => nameL.includes(k));
    if (!archL || archL === 'unknown') {
        if (hasKw(['sdxl']))
            archL = 'sdxl';
        else if (hasKw(['sd15', 'sd1.5', 'sd-1.5', 'sd_15']))
            archL = 'sd15';
        else if (hasKw(['sd35', 'sd3.5', 'sd-3.5', 'sd_35']))
            archL = 'sd35';
        else if (hasKw(['flux3', 'klein']))
            archL = 'flux3_klein';
        else if (hasKw(['flux']))
            archL = 'flux1';
        else if (hasKw(['qwen_image_v1', 'qwen-image-v1']))
            archL = 'qwen_image_v1';
        else if (hasKw(['qwen']))
            archL = 'qwen_image_21';
    }
    if (archL === 'qwen_image_21' || archL === 'qwen_image_v1') {
        if (hasKw(['turbo', 'lightning']))
            return { width: 1024, height: 1024, steps: 8, cfg: 1.0, sampler: 'euler', scheduler: 'flow_match_turbo' };
        return { width: 1024, height: 1024, steps: 28, cfg: 4.0, sampler: 'euler', scheduler: 'flow_match' };
    }
    if (archL === 'sd15') {
        if (hasKw(['hyper', 'lightning', 'turbo', 'lcm']))
            return { width: 512, height: 512, steps: 8, cfg: 2.0, sampler: 'dpmpp_2m', scheduler: 'karras' };
        return { width: 512, height: 512, steps: 20, cfg: 7.0, sampler: 'dpmpp_2m', scheduler: 'karras' };
    }
    if (archL === 'sdxl') {
        if (hasKw(['lightning', 'turbo', 'hyper', 'lcm']))
            return { width: 1024, height: 1024, steps: 6, cfg: 2.0, sampler: 'dpmpp_2m', scheduler: 'karras' };
        return { width: 1024, height: 1024, steps: 25, cfg: 7.0, sampler: 'dpmpp_2m', scheduler: 'karras' };
    }
    if (archL === 'flux1') {
        if (hasKw(['schnell', 'turbo']))
            return { width: 1024, height: 1024, steps: 4, cfg: 1.0, sampler: 'euler', scheduler: 'flow_match' };
        return { width: 1024, height: 1024, steps: 20, cfg: 3.5, sampler: 'euler', scheduler: 'flow_match' };
    }
    if (archL === 'flux3_klein') {
        return { width: 1024, height: 1024, steps: 4, cfg: 1.0, sampler: 'euler', scheduler: 'flow_map_klein' };
    }
    if (archL === 'sd35') {
        if (hasKw(['turbo']))
            return { width: 1024, height: 1024, steps: 4, cfg: 1.0, sampler: 'euler', scheduler: 'flow_match' };
        return { width: 1024, height: 1024, steps: 28, cfg: 4.5, sampler: 'euler', scheduler: 'flow_match' };
    }
    return { width: 1024, height: 1024, steps: 8, cfg: 1.0, sampler: 'euler', scheduler: 'flow_match_turbo' };
}
function imgStudioNormArch(raw, nameFallback) {
    const a = String(raw || '').trim().toLowerCase();
    if (a && a !== 'unknown') {
        if (a === 'sd15' || a === 'sd1.5' || a === 'sd-1.5' || a === 'sd_15')
            return 'sd15';
        if (a === 'sdxl')
            return 'sdxl';
        if (a === 'qwen_image_21' || a === 'qwen21' || a === 'qwen_21' || a === 'qwen2.1')
            return 'qwen_image_21';
        if (a === 'qwen_image_v1' || a === 'qwenv1' || a === 'qwen_v1')
            return 'qwen_image_v1';
        if (a === 'flux3_klein' || a === 'flux3' || a === 'klein')
            return 'flux3_klein';
        if (a === 'flux1' || a === 'flux')
            return 'flux1';
        if (a === 'sd35' || a === 'sd3.5' || a === 'sd-3.5' || a === 'sd_35')
            return 'sd35';
        return a;
    }
    const n = String(nameFallback || '').toLowerCase();
    if (!n)
        return 'unknown';
    if (n.includes('sdxl'))
        return 'sdxl';
    if (n.includes('sd15') || n.includes('sd1.5') || n.includes('sd-1.5') || n.includes('sd_15'))
        return 'sd15';
    if (n.includes('sd35') || n.includes('sd3.5') || n.includes('sd-3.5') || n.includes('sd_35'))
        return 'sd35';
    if (n.includes('flux3') || n.includes('klein'))
        return 'flux3_klein';
    if (n.includes('flux'))
        return 'flux1';
    if (n.includes('qwen_image_v1') || n.includes('qwen-image-v1'))
        return 'qwen_image_v1';
    if (n.includes('qwen'))
        return 'qwen_image_21';
    return 'unknown';
}
function imgStudioArchLabel(raw, nameFallback) {
    const k = imgStudioNormArch(raw, nameFallback);
    if (k === 'sd15')
        return 'SD 1.5';
    if (k === 'sdxl')
        return 'SDXL';
    if (k === 'qwen_image_21')
        return 'Qwen 2.1';
    if (k === 'qwen_image_v1')
        return 'Qwen v1';
    if (k === 'flux1')
        return 'FLUX 1';
    if (k === 'flux3_klein')
        return 'FLUX 3';
    if (k === 'sd35')
        return 'SD 3.5';
    return k && k !== 'unknown' ? k : 'Unknown';
}
function imgStudioMkArchPill(arch, nameFallback) {
    const norm = imgStudioNormArch(arch, nameFallback);
    const span = document.createElement('span');
    span.className = 'img-studio-arch arch-' + norm.replace(/[^a-z0-9_]/g, '');
    span.textContent = imgStudioArchLabel(arch, nameFallback);
    return span;
}
function imgStudioSnapToStride(val, stride) {
    const s = Math.max(1, imgStudioIntOr(stride, 16));
    const snapped = Math.round(val / s) * s;
    return Math.min(4096, Math.max(64, snapped));
}
function imgStudioRecommendedForModel(modelName, arch) {
    const allModels = (imgStudioAssets && imgStudioAssets.models) ? imgStudioAssets.models : [];
    const found = allModels.find((m) => m.name === modelName) || null;
    const rawArch = arch || (found && found.arch) || '';
    const normArch = imgStudioNormArch(rawArch, modelName);
    const fb = imgStudioRecommendedPreset(modelName, rawArch || normArch);
    const srv = (found && found.recommended && typeof found.recommended === 'object') ? found.recommended : null;
    const isSd15 = normArch === 'sd15';
    const isSdxl = normArch === 'sdxl';
    const isFlux3 = normArch === 'flux3_klein';
    const defaultScheds = isSd15 || isSdxl
        ? ['karras', 'ddim']
        : isFlux3
            ? ['flow_map_klein', 'flow_match']
            : ['flow_match', 'flow_match_turbo'];
    const basePx = (srv && imgStudioIntOr(srv.native_base_px, 0) > 0)
        ? imgStudioIntOr(srv.native_base_px, 1024)
        : (isSd15 ? 512 : 1024);
    const maxRecPx = (srv && imgStudioIntOr(srv.max_recommended_px, 0) > 0)
        ? imgStudioIntOr(srv.max_recommended_px, basePx)
        : (isSd15 ? 768 : 1536);
    const stridePx = (srv && imgStudioIntOr(srv.stride_px, 0) > 0)
        ? imgStudioIntOr(srv.stride_px, 16)
        : ((isSd15 || isSdxl) ? 64 : 16);
    const validScheds = (srv && Array.isArray(srv.valid_schedulers) && srv.valid_schedulers.length > 0)
        ? srv.valid_schedulers.map((x) => String(x))
        : defaultScheds;
    const cfgVal = (srv && srv.cfg_scale !== undefined && srv.cfg_scale !== null)
        ? imgStudioNumOr(srv.cfg_scale, fb.cfg)
        : fb.cfg;
    return {
        width: (srv && imgStudioIntOr(srv.width, 0) > 0) ? imgStudioIntOr(srv.width, fb.width) : fb.width,
        height: (srv && imgStudioIntOr(srv.height, 0) > 0) ? imgStudioIntOr(srv.height, fb.height) : fb.height,
        steps: (srv && imgStudioIntOr(srv.steps, 0) > 0) ? imgStudioIntOr(srv.steps, fb.steps) : fb.steps,
        cfg_scale: cfgVal,
        cfg: cfgVal,
        sampler: (srv && srv.sampler) ? String(srv.sampler) : fb.sampler,
        scheduler: (srv && srv.scheduler) ? String(srv.scheduler) : fb.scheduler,
        is_distilled: (srv && srv.is_distilled !== undefined) ? !!srv.is_distilled : (cfgVal <= 2.0),
        native_base_px: basePx,
        max_recommended_px: maxRecPx,
        stride_px: stridePx,
        valid_schedulers: validScheds,
        supports_clip_skip: (srv && srv.supports_clip_skip !== undefined) ? !!srv.supports_clip_skip : (isSd15 || isSdxl),
    };
}
function imgStudioBaseResForArch(arch) {
    const info = imgStudioActiveModelInfo();
    if (!arch || imgStudioNormArch(arch) === info.arch) {
        return imgStudioRecommendedForModel(info.name, info.rawArch || info.arch).native_base_px;
    }
    return imgStudioNormArch(arch) === 'sd15' ? 512 : 1024;
}
function imgStudioArDims(ar, arch) {
    const is512 = imgStudioBaseResForArch(arch) <= 512;
    const table512 = {
        '1:1': [512, 512],
        '4:3': [640, 480],
        '3:4': [480, 640],
        '16:9': [704, 384],
        '9:16': [384, 704],
    };
    const table1024 = {
        '1:1': [1024, 1024],
        '4:3': [1152, 864],
        '3:4': [864, 1152],
        '16:9': [1344, 768],
        '9:16': [768, 1344],
    };
    const pair = (is512 ? table512 : table1024)[ar] || (is512 ? [512, 512] : [1024, 1024]);
    return { width: pair[0], height: pair[1] };
}
function imgStudioActiveModelInfo() {
    const modelSel = document.getElementById('img_model');
    const selectedName = modelSel ? modelSel.value : '';
    const allModels = (imgStudioAssets && imgStudioAssets.models) ? imgStudioAssets.models : [];
    const found = allModels.find((m) => m.name === selectedName) || null;
    const selOpt = modelSel && modelSel.selectedOptions && modelSel.selectedOptions[0];
    const rawArch = (found && found.arch) || (selOpt && selOpt.dataset && selOpt.dataset.arch) || (selectedName === imgStudioAssets.active_model ? imgStudioAssets.active_arch : '') || '';
    const normArch = imgStudioNormArch(rawArch, selectedName);
    return {
        name: selectedName,
        rawArch: rawArch,
        arch: normArch,
        loaded: found ? !!found.loaded : (selectedName && selectedName === imgStudioAssets.active_model),
        supports_rgba: found ? !!found.supports_rgba : false,
        recommended: found && found.recommended ? found.recommended : null,
    };
}
function imgStudioIsAllowedMime(raw) {
    const m = String(raw || '').trim().toLowerCase();
    return IMG_STUDIO_ALLOWED_MIMES.includes(m);
}
function imgStudioSafeDataUrl(raw) {
    const s = String(raw || '').trim();
    if (!s)
        return '';
    const m = /^data:(image\/(?:png|jpeg|webp|bmp|x-ms-bmp));base64,/i.exec(s);
    if (m)
        return s;
    if (s.startsWith('data:'))
        return '';
    return 'data:image/png;base64,' + s;
}
function imgStudioMimeToExt(mime, fallbackFmt) {
    const m = String(mime || '').trim().toLowerCase();
    if (m === 'image/jpeg')
        return 'jpg';
    if (m === 'image/webp')
        return 'webp';
    if (m === 'image/bmp' || m === 'image/x-ms-bmp')
        return 'bmp';
    if (m === 'image/png')
        return 'png';
    return imgStudioSafeFmt(fallbackFmt);
}
function imgStudioChunkSizeForArch(arch) {
    const a = String(arch || '').trim().toLowerCase();
    return ['flux1', 'flux2', 'flux3_klein', 'sd35', 'qwen_image_21', 'qwen_image_v1'].includes(a) ? 512 : 75;
}
function imgStudioRefreshPromptMeta() {
    imgStudioUpdateWildcardPreview();
    imgStudioScheduleTokenCount();
}
function imgStudioPostprocPayload(imageB64) {
    return {
        image_b64: imageB64,
        resampler: (document.getElementById('img_pp_resampler') || {}).value || 'lanczos3',
        scale: imgStudioNumOr((document.getElementById('img_pp_scale') || {}).value, 1),
        auto_levels: !!(document.getElementById('img_pp_auto_levels') || {}).checked,
        gamma: imgStudioNumOr((document.getElementById('img_pp_gamma') || {}).value, 1.0),
        sharpen_amount: imgStudioNumOr((document.getElementById('img_pp_sharpen') || {}).value, 0),
        cutout_bg: !!(document.getElementById('img_pp_cutout') || {}).checked,
    };
}
async function imgStudioPrepareAssistImageB64(dataUrl) {
    const s = String(dataUrl || '');
    if (!s || s.length <= IMG_STUDIO_ASSIST_MAX_B64_BYTES)
        return s;
    const im = new Image();
    await new Promise((res, rej) => { im.onload = res; im.onerror = () => rej(new Error('failed to decode image for downscale')); im.src = s; });
    const iw = im.naturalWidth || im.width || 512;
    const ih = im.naturalHeight || im.height || 512;
    let maxSide = Math.min(1536, Math.max(iw, ih));
    let quality = 0.88;
    for (let attempt = 0; attempt < 5; attempt++) {
        const sc = Math.min(1, maxSide / Math.max(iw, ih));
        const cw = Math.max(64, Math.round(iw * sc));
        const ch = Math.max(64, Math.round(ih * sc));
        const c = document.createElement('canvas');
        c.width = cw;
        c.height = ch;
        const cx = c.getContext('2d');
        if (!cx)
            throw new Error('canvas context unavailable for downscale');
        cx.fillStyle = '#ffffff';
        cx.fillRect(0, 0, cw, ch);
        cx.drawImage(im, 0, 0, cw, ch);
        const out = c.toDataURL('image/jpeg', quality);
        if (out.length <= IMG_STUDIO_ASSIST_MAX_B64_BYTES)
            return out;
        maxSide = Math.max(512, Math.round(maxSide * 0.78));
        quality = Math.max(0.6, quality - 0.08);
    }
    throw new Error('image exceeds 6 MiB Prompt Assist limit after downscaling');
}
function imgStudioModalFocusable(modal) {
    if (!modal)
        return [];
    return Array.from(modal.querySelectorAll('button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])')).filter((el) => el.offsetParent !== null);
}
function imgStudioOpenModal(modal, openClass, focusEl, closeFn) {
    if (!modal)
        return;
    if (!imgStudioActiveModal)
        imgStudioModalPrevFocus = document.activeElement;
    imgStudioActiveModal = modal;
    imgStudioActiveModalClose = typeof closeFn === 'function' ? closeFn : null;
    modal.classList.add(openClass);
    const target = focusEl || imgStudioModalFocusable(modal)[0];
    if (target && typeof target.focus === 'function')
        target.focus();
}
function imgStudioCloseModal(modal, openClass) {
    if (!modal)
        return;
    const wasOpen = modal.classList.contains(openClass);
    modal.classList.remove(openClass);
    if (imgStudioActiveModal === modal) {
        imgStudioActiveModal = null;
        imgStudioActiveModalClose = null;
    }
    if (wasOpen && imgStudioModalPrevFocus && typeof imgStudioModalPrevFocus.focus === 'function') {
        const prev = imgStudioModalPrevFocus;
        imgStudioModalPrevFocus = null;
        try { prev.focus(); } catch (_e) { }
    }
}
function imgStudioMaskHasContent() {
    if (!imgStudioMaskDirty)
        return imgStudioMaskHasContentCache;
    imgStudioMaskDirty = false;
    const baseMaskLayer = imgStudioLayers.find((l) => l.isBaseMask);
    const checkBuf = (buf) => {
        if (!buf)
            return false;
        const c = buf.getContext('2d');
        if (!c)
            return false;
        const data = c.getImageData(0, 0, buf.width, buf.height).data;
        for (let i = 3; i < data.length; i += 4) {
            if (data[i] > 8)
                return true;
        }
        return false;
    };
    let found = !!(imgStudioMaskBuf && imgStudioMaskCtx && (!baseMaskLayer || baseMaskLayer.visible) && checkBuf(imgStudioMaskBuf));
    if (!found) {
        for (const l of imgStudioLayers) {
            if (!l.isBaseMask && l.type === 'mask' && l.visible && l.canvas && checkBuf(l.canvas)) {
                found = true;
                break;
            }
        }
    }
    if (!found && imgStudioSelection && imgStudioSelection.active && imgStudioSelection.maskB64) {
        found = true;
    }
    imgStudioMaskHasContentCache = found;
    return found;
}
function imgStudioHasManualMask() {
    const baseMaskLayer = imgStudioLayers.find((l) => l.isBaseMask);
    const checkBuf = (buf) => {
        if (!buf)
            return false;
        const c = buf.getContext('2d');
        if (!c)
            return false;
        const data = c.getImageData(0, 0, buf.width, buf.height).data;
        for (let i = 3; i < data.length; i += 4) {
            if (data[i] > 8)
                return true;
        }
        return false;
    };
    if (!imgStudioAutoMaskApplied && imgStudioMaskBuf && imgStudioMaskCtx && (!baseMaskLayer || baseMaskLayer.visible) && checkBuf(imgStudioMaskBuf))
        return true;
    for (const l of imgStudioLayers) {
        if (!l.isBaseMask && l.type === 'mask' && l.visible && l.canvas && checkBuf(l.canvas))
            return true;
    }
    if (!imgStudioAutoSelectionApplied && imgStudioSelection && imgStudioSelection.active && imgStudioSelection.maskB64)
        return true;
    return false;
}
function imgStudioMaskTouchesEdge() {
    if (imgStudioOutpaintApplied)
        return true;
    if (!imgStudioMaskBuf || !imgStudioMaskCtx)
        return false;
    const w = imgStudioMaskBuf.width;
    const h = imgStudioMaskBuf.height;
    if (w <= 0 || h <= 0)
        return false;
    try {
        const d = imgStudioMaskCtx.getImageData(0, 0, w, h).data;
        const isOn = (x, y) => {
            const idx = (y * w + x) * 4;
            return d[idx + 3] > 16 && (d[idx] > 16 || d[idx + 1] > 16 || d[idx + 2] > 16);
        };
        const stepX = Math.max(1, Math.floor(w / 128));
        const stepY = Math.max(1, Math.floor(h / 128));
        for (let x = 0; x < w; x += stepX) {
            if (isOn(x, 0) || isOn(x, h - 1))
                return true;
        }
        for (let y = 0; y < h; y += stepY) {
            if (isOn(0, y) || isOn(w - 1, y))
                return true;
        }
    }
    catch (_e) { }
    return false;
}
function imgStudioRecommendInpaintMode() {
    if (!imgStudioMaskHasContent())
        return { mode: '', fill: 'original', cls: '' };
    if (imgStudioOutpaintApplied || imgStudioMaskTouchesEdge())
        return { mode: 'Expand', fill: 'fill_blur', cls: 'is-expand' };
    const stEl = document.getElementById('img_edit_strength');
    const strength = imgStudioNumOr(stEl ? stEl.value : '0.75', 0.75);
    if (strength < 0.75)
        return { mode: 'Refine', fill: 'original', cls: 'is-refine' };
    return { mode: 'Fill', fill: 'fill_blur', cls: 'is-fill' };
}
function imgStudioResolveInpaintFill(rawFill) {
    const f = String(rawFill || 'original').trim().toLowerCase();
    if (f === 'auto')
        return imgStudioRecommendInpaintMode().fill;
    return rawFill || 'original';
}
function imgStudioUpdateInpaintModeBadge() {
    const badge = document.getElementById('img_inpaint_mode_badge');
    if (!badge)
        return;
    const rec = imgStudioRecommendInpaintMode();
    badge.classList.remove('active', 'is-expand', 'is-refine', 'is-fill');
    if (!rec.mode) {
        badge.textContent = '';
        return;
    }
    badge.textContent = rec.mode;
    badge.classList.add('active', rec.cls);
}
function imgStudioUpdateMaskBadge() {
    const b = document.getElementById('img_mask_state_badge');
    if (!b)
        return;
    const has = imgStudioMaskHasContent();
    b.textContent = has ? (imgStudioOutpaintApplied ? 'outpaint' : 'masked') : 'empty';
    b.classList.toggle('active', has);
    imgStudioUpdateInpaintModeBadge();
}
function imgStudioGcd(a, b) {
    let x = Math.abs(Math.round(a));
    let y = Math.abs(Math.round(b));
    while (y) {
        const t = y;
        y = x % y;
        x = t;
    }
    return x || 1;
}
function imgStudioFormatAspect(w, h) {
    if (w <= 0 || h <= 0)
        return '—';
    const g = imgStudioGcd(w, h);
    const rw = Math.round(w / g);
    const rh = Math.round(h / g);
    if (rw <= 21 && rh <= 21)
        return rw + ':' + rh;
    return (w / h).toFixed(2) + ':1';
}
function imgStudioUpdateStageTargetRes() {
    const el = document.getElementById('img_stage_target_res');
    if (!el)
        return;
    const wEl = document.getElementById('img_width');
    const hEl = document.getElementById('img_height');
    const scEl = document.getElementById('img_stage_scale');
    const w = wEl ? imgStudioIntOr(wEl.value, 1024) : 1024;
    const h = hEl ? imgStudioIntOr(hEl.value, 1024) : 1024;
    const sc = scEl ? imgStudioNumOr(scEl.value, 1.5) : 1.5;
    const info = imgStudioActiveModelInfo();
    const rec = imgStudioRecommendedForModel(info.name, info.rawArch || info.arch);
    const tw = imgStudioSnapToStride(w * sc, rec.stride_px);
    const th = imgStudioSnapToStride(h * sc, rec.stride_px);
    el.textContent = w + '×' + h + ' → ' + tw + '×' + th + ' (' + sc.toFixed(2).replace(/\.00$/, '') + '×)';
}
function imgStudioUpdateDimsAndTips() {
    const info = imgStudioActiveModelInfo();
    const rec = imgStudioRecommendedForModel(info.name, info.rawArch || info.arch);
    const wEl = document.getElementById('img_width');
    const hEl = document.getElementById('img_height');
    const w = wEl ? imgStudioIntOr(wEl.value, rec.width) : rec.width;
    const h = hEl ? imgStudioIntOr(hEl.value, rec.height) : rec.height;
    const chip = document.getElementById('img_dims_info_chip');
    if (chip) {
        const mp = ((w * h) / 1000000).toFixed(2);
        chip.textContent = w + '×' + h + ' · ' + imgStudioFormatAspect(w, h) + ' · ' + mp + ' MP';
    }
    const tip = document.getElementById('img_highres_tip');
    if (tip) {
        if (Math.max(w, h) > rec.max_recommended_px) {
            tip.textContent = 'High-res tip: ' + Math.max(w, h) + 'px exceeds ' + imgStudioArchLabel(info.arch, info.name) + ' recommended max (' + rec.max_recommended_px + 'px). Consider lowering base size and enabling Hires Refine.';
            tip.classList.add('visible');
        }
        else {
            tip.textContent = '';
            tip.classList.remove('visible');
        }
    }
    const cfgEl = document.getElementById('img_cfg');
    const cfg = cfgEl ? imgStudioNumOr(cfgEl.value, 1.0) : 1.0;
    const negPill = document.getElementById('img_neg_inactive_pill');
    const guidPill = document.getElementById('img_guidance_inactive_pill');
    if (negPill)
        negPill.classList.toggle('visible', cfg <= 1.0);
    if (guidPill)
        guidPill.classList.toggle('visible', cfg <= 1.0);
    const negEl = document.getElementById('img_neg_prompt');
    const negField = negEl ? negEl.closest('.img-studio-neg-field') : null;
    if (negField)
        negField.classList.toggle('img-neg-dim', cfg <= 1.0);
    imgStudioUpdateStageTargetRes();
    imgStudioUpdateGenSettingsSummary();
}
function imgStudioUpdateGenSettingsSummary() {
    const el = document.getElementById('img_gen_settings_summary');
    if (!el)
        return;
    const stepsEl = document.getElementById('img_steps');
    const cfgEl = document.getElementById('img_cfg');
    const samplerEl = document.getElementById('img_sampler');
    const steps = stepsEl ? imgStudioIntOr(stepsEl.value, 8) : 8;
    const cfgRaw = cfgEl ? imgStudioNumOr(cfgEl.value, 1.0) : 1.0;
    const cfgTxt = Number.isInteger(cfgRaw) ? cfgRaw.toFixed(1) : String(cfgRaw);
    let samplerTxt = 'Euler';
    if (samplerEl && samplerEl.selectedOptions && samplerEl.selectedOptions.length > 0) {
        samplerTxt = (samplerEl.selectedOptions[0].textContent || samplerEl.value || 'Euler').trim();
    }
    el.textContent = steps + ' steps · CFG ' + cfgTxt + ' · ' + samplerTxt;
}
function imgStudioUpdateSchedulerOptions() {
    const sel = document.getElementById('img_scheduler');
    if (!sel)
        return;
    const info = imgStudioActiveModelInfo();
    const rec = imgStudioRecommendedForModel(info.name, info.rawArch || info.arch);
    const valid = rec.valid_schedulers || [];
    Array.from(sel.options).forEach((opt) => {
        const ok = valid.length === 0 || valid.includes(opt.value);
        opt.disabled = !ok;
    });
    if (valid.length > 0 && !valid.includes(sel.value)) {
        sel.value = valid.includes(rec.scheduler) ? rec.scheduler : valid[0];
    }
}
function imgStudioUpdateCtaLabel() {
    const genBtn = document.getElementById('img_gen_btn');
    if (!genBtn)
        return;
    const enabledCns = imgStudioCnUnits.filter((u) => u.enabled && u.model).length;
    const cnSuffix = enabledCns > 0 ? (' + ' + enabledCns + ' ControlNet' + (enabledCns === 1 ? '' : 's')) : '';
    if (imgStudioWorkflow === 'img2img') {
        genBtn.textContent = 'Edit Image' + cnSuffix;
    }
    else if (imgStudioWorkflow === 'inpaint') {
        if (imgStudioOutpaintApplied)
            genBtn.textContent = 'Outpaint Canvas' + cnSuffix;
        else if (imgStudioMaskHasContent())
            genBtn.textContent = 'Inpaint Masked Region' + cnSuffix;
        else
            genBtn.textContent = 'Inpaint / Edit Image' + cnSuffix;
    }
    else {
        genBtn.textContent = 'Generate' + cnSuffix;
    }
}
function imgStudioSetWorkflow(wf) {
    const allowed = ['txt2img', 'img2img', 'inpaint', 'grid', 'batch', 'pnginfo', 'assets'];
    imgStudioWorkflow = allowed.includes(wf) ? wf : 'txt2img';
    const tab = document.getElementById('tab-image');
    if (tab) {
        allowed.forEach((k) => tab.classList.remove('img-wf-' + k));
        tab.classList.add('img-wf-' + imgStudioWorkflow);
    }
    document.querySelectorAll('.img-studio-wf-tab').forEach((btn) => {
        const active = btn.getAttribute('data-img-workflow') === imgStudioWorkflow;
        btn.classList.toggle('active', active);
        btn.setAttribute('aria-selected', active ? 'true' : 'false');
    });
    const canvasPanel = document.getElementById('img_canvas_panel');
    const toggleBtn = document.getElementById('img_canvas_toggle_btn');
    const canvasCollapsedInTxt = imgStudioWorkflow === 'txt2img' && !imgStudioCanvasExpandedInTxt2Img && imgStudioCnUnits.length === 0;
    if (tab) {
        tab.classList.toggle('img-txt2img-canvas-open', imgStudioWorkflow === 'txt2img' && !canvasCollapsedInTxt);
    }
    if (canvasPanel) {
        if (canvasCollapsedInTxt) {
            canvasPanel.classList.add('img-canvas-collapsed');
            if (toggleBtn)
                toggleBtn.textContent = 'Show Canvas';
        }
        else {
            canvasPanel.classList.remove('img-canvas-collapsed');
            if (toggleBtn)
                toggleBtn.textContent = 'Hide Canvas';
        }
    }
    if (imgStudioWorkflow === 'inpaint') {
        const modeMask = document.getElementById('img_mode_mask');
        if (modeMask)
            modeMask.click();
    }
    else if (imgStudioWorkflow === 'img2img') {
        const modeSketch = document.getElementById('img_mode_sketch');
        if (modeSketch)
            modeSketch.click();
    }
    const genDrawer = document.getElementById('img_drawer_gen_settings');
    if (genDrawer && (imgStudioWorkflow === 'img2img' || imgStudioWorkflow === 'inpaint')) {
        genDrawer.open = true;
    }
    const isTxt2Img = imgStudioWorkflow === 'txt2img';
    const sbChk = document.getElementById('img_soft_blend');
    const sbNote = document.getElementById('img_soft_blend_note');
    if (sbChk) {
        sbChk.disabled = isTxt2Img;
        if (isTxt2Img)
            sbChk.checked = false;
    }
    if (sbNote)
        sbNote.textContent = isTxt2Img ? '(img2img / inpaint only)' : '';
    const tuIds = ['img_tiled_enable', 'img_tiled_scale', 'img_tiled_tile_size', 'img_tiled_overlap', 'img_tiled_denoise'];
    tuIds.forEach((id) => {
        const el = document.getElementById(id);
        if (el) {
            el.disabled = isTxt2Img;
            if (isTxt2Img && id === 'img_tiled_enable')
                el.checked = false;
        }
    });
    const tuNote = document.getElementById('img_tiled_note');
    if (tuNote)
        tuNote.textContent = isTxt2Img ? '(img2img / inpaint only)' : '';
    const editBtn = document.getElementById('img_edit_btn');
    if (editBtn)
        editBtn.style.display = isTxt2Img ? '' : 'none';
    if (typeof imgStudioUpdateTiledBadge === 'function')
        imgStudioUpdateTiledBadge();
    imgStudioUpdateCtaLabel();
}
function imgStudioSyncArPills() {
    const wEl = document.getElementById('img_width');
    const hEl = document.getElementById('img_height');
    const w = wEl ? imgStudioIntOr(wEl.value, 0) : 0;
    const h = hEl ? imgStudioIntOr(hEl.value, 0) : 0;
    const ratio = (w > 0 && h > 0) ? (w / h) : 0;
    const targets = { '1:1': 1, '4:3': 4 / 3, '3:4': 3 / 4, '16:9': 16 / 9, '9:16': 9 / 16 };
    let matched = '';
    if (ratio > 0) {
        Object.keys(targets).forEach((k) => {
            if (!matched && Math.abs(ratio - targets[k]) < 0.08)
                matched = k;
        });
    }
    document.querySelectorAll('#img_ar_pills [data-ar]').forEach((btn) => {
        if (btn.getAttribute('data-ar') === matched)
            btn.classList.add('active');
        else
            btn.classList.remove('active');
    });
    imgStudioUpdateDimsAndTips();
}
function imgStudioSyncSliderPair(rangeId, numId, clampRange) {
    const r = document.getElementById(rangeId);
    const n = document.getElementById(numId);
    if (!r || !n)
        return;
    const val = parseFloat(n.value);
    if (!Number.isFinite(val))
        return;
    const min = parseFloat(r.min);
    const max = parseFloat(r.max);
    r.value = String(clampRange ? Math.min(max, Math.max(min, val)) : val);
}
function imgStudioUpdateTopBarAndCaps() {
    const info = imgStudioActiveModelInfo();
    const rec = imgStudioRecommendedForModel(info.name, info.rawArch || info.arch);
    const archBadge = document.getElementById('img_arch_badge');
    if (archBadge) {
        archBadge.className = 'img-studio-arch arch-' + info.arch.replace(/[^a-z0-9_]/g, '');
        archBadge.textContent = info.name ? imgStudioArchLabel(info.arch, info.name) : 'No Model';
    }
    const baseLabel = document.getElementById('img_ar_base_label');
    if (baseLabel) {
        baseLabel.textContent = rec.native_base_px + 'px base · stride ' + rec.stride_px;
    }
    const presetPill = document.getElementById('img_preset_pill');
    if (presetPill) {
        if (info.name) {
            presetPill.textContent = 'Preset: ' + imgStudioArchLabel(info.arch, info.name) + ' · ' + rec.width + '×' + rec.height + ' · ' + rec.steps + 's · CFG ' + rec.cfg_scale;
        }
        else {
            presetPill.textContent = 'Preset: —';
        }
    }
    imgStudioUpdateGenSettingsSummary();
    const resBadge = document.getElementById('img_residency_badge');
    if (resBadge) {
        if (imgStudioLoadingResidency) {
            resBadge.className = 'pill img-studio-badge-loading';
            resBadge.textContent = 'Loading...';
        }
        else if (imgStudioAssets.active_model) {
            resBadge.className = 'pill img-studio-badge-loaded';
            resBadge.textContent = 'Loaded';
            resBadge.title = imgStudioAssets.active_model + (imgStudioAssets.active_arch ? ' (' + imgStudioAssets.active_arch + ')' : '');
        }
        else {
            resBadge.className = 'pill img-studio-badge-unloaded';
            resBadge.textContent = 'Unloaded';
            resBadge.title = 'No diffusion model currently loaded in VRAM';
        }
    }
    const vramTxt = 'VRAM: ' + imgStudioFormatBytes(imgStudioAssets.resident_bytes || 0) + ' / ' + imgStudioFormatBytes(imgStudioAssets.budget_bytes || 0);
    const diskTxt = 'Disk: ' + imgStudioFormatBytes(imgStudioAssets.free_disk_bytes || 0);
    const topVram = document.getElementById('img_top_vram');
    if (topVram)
        topVram.textContent = vramTxt;
    const topDisk = document.getElementById('img_top_disk');
    if (topDisk)
        topDisk.textContent = diskTxt;
    const rgbaWrap = document.getElementById('img_rgba_wrap');
    const rgbaChk = document.getElementById('img_transparent');
    const rgbaNote = document.getElementById('img_rgba_note');
    const fmtSel = document.getElementById('img_format');
    const fmtVal = fmtSel ? String(fmtSel.value || 'png').toLowerCase() : 'png';
    if (rgbaChk) {
        const modelRgba = info.name ? info.supports_rgba : false;
        const allowRgba = modelRgba && fmtVal !== 'jpeg';
        rgbaChk.disabled = !allowRgba;
        if (!allowRgba)
            rgbaChk.checked = false;
        if (rgbaWrap) {
            rgbaWrap.classList.toggle('disabled', !allowRgba);
        }
        if (rgbaNote) {
            rgbaNote.textContent = !info.name ? 'Select a model' : (!modelRgba ? 'Unsupported by model' : (fmtVal === 'jpeg' ? 'Disabled for JPEG output' : 'Supported (PNG/WebP)'));
        }
    }
    const clipInput = document.getElementById('img_clip_skip');
    const clipWrap = document.getElementById('img_clip_skip_wrap');
    if (clipInput) {
        clipInput.disabled = !rec.supports_clip_skip;
        if (!rec.supports_clip_skip)
            clipInput.value = '0';
        clipInput.title = rec.supports_clip_skip ? 'CLIP layers to skip' : 'Not supported by ' + imgStudioArchLabel(info.arch, info.name);
    }
    if (clipWrap)
        clipWrap.style.opacity = rec.supports_clip_skip ? '1' : '0.45';
    imgStudioUpdateSchedulerOptions();
    imgStudioSyncArPills();
    imgStudioUpdateCtaLabel();
}
function applyImgStudioPreset(modelName, arch, preserveAspect, forceDims) {
    const p = imgStudioRecommendedForModel(modelName, arch);
    const setVal = (id, v) => {
        const el = document.getElementById(id);
        if (el)
            el.value = String(v);
    };
    if (forceDims || !imgStudioUserEditedDims) {
        let nextW = p.width;
        let nextH = p.height;
        const isEditWf = imgStudioWorkflow === 'img2img' || imgStudioWorkflow === 'inpaint';
        const canvasEl = document.getElementById('img_canvas');
        const keepCanvasAspect = !forceDims && isEditWf && canvasEl && canvasEl.width > 0 && canvasEl.height > 0
            && (typeof imgStudioCanvasHasContent === 'function' ? imgStudioCanvasHasContent() : true);
        if (keepCanvasAspect || preserveAspect) {
            let ratio = 1;
            if (keepCanvasAspect) {
                ratio = canvasEl.width / canvasEl.height;
            }
            else {
                const wEl = document.getElementById('img_width');
                const hEl = document.getElementById('img_height');
                const oldW = wEl ? imgStudioIntOr(wEl.value, p.width) : p.width;
                const oldH = hEl ? imgStudioIntOr(hEl.value, p.height) : p.height;
                ratio = (oldW > 0 && oldH > 0) ? (oldW / oldH) : 1;
            }
            if (Math.abs(ratio - 1) > 0.04) {
                const area = p.native_base_px * p.native_base_px;
                nextW = imgStudioSnapToStride(Math.sqrt(area * ratio), p.stride_px);
                nextH = imgStudioSnapToStride(Math.sqrt(area / ratio), p.stride_px);
            }
        }
        setVal('img_width', nextW);
        setVal('img_height', nextH);
    }
    if (forceDims || !imgStudioUserEditedSteps)
        setVal('img_steps', p.steps);
    if (forceDims || !imgStudioUserEditedCfg)
        setVal('img_cfg', p.cfg_scale);
    if (forceDims || !imgStudioUserEditedSampler)
        setVal('img_sampler', p.sampler);
    if (forceDims || !imgStudioUserEditedScheduler)
        setVal('img_scheduler', p.scheduler);
    imgStudioSyncSliderPair('img_steps_range', 'img_steps', true);
    imgStudioSyncSliderPair('img_cfg_range', 'img_cfg', true);
    imgStudioUpdateTopBarAndCaps();
}
function imgStudioMatchCanvasSize(opts) {
    const o = opts && typeof opts === 'object' ? opts : {};
    const markEdited = o.markEdited !== undefined ? !!o.markEdited : true;
    const silent = !!o.silent;
    const canvas = document.getElementById('img_canvas');
    if (!canvas || canvas.width <= 0 || canvas.height <= 0)
        return;
    const info = imgStudioActiveModelInfo();
    const rec = imgStudioRecommendedForModel(info.name, info.rawArch || info.arch);
    const ratio = canvas.width / canvas.height;
    const area = rec.native_base_px * rec.native_base_px;
    const w = imgStudioSnapToStride(Math.sqrt(area * ratio), rec.stride_px);
    const h = imgStudioSnapToStride(Math.sqrt(area / ratio), rec.stride_px);
    const wEl = document.getElementById('img_width');
    const hEl = document.getElementById('img_height');
    if (wEl)
        wEl.value = String(w);
    if (hEl)
        hEl.value = String(h);
    if (markEdited)
        imgStudioUserEditedDims = true;
    imgStudioSyncArPills();
    if (!silent)
        imgStudioSetStatus('matched canvas size: ' + w + '×' + h, undefined, false);
}
function imgStudioFillSelect(id, items, emptyLabel, valueKey, labelKey) {
    const sel = document.getElementById(id);
    if (!sel)
        return;
    const prev = sel.value;
    sel.innerHTML = '';
    if (!items || items.length === 0) {
        const opt = document.createElement('option');
        opt.value = '';
        opt.textContent = emptyLabel;
        sel.appendChild(opt);
        return;
    }
    items.forEach((it) => {
        const opt = document.createElement('option');
        opt.value = String(it[valueKey] || '');
        opt.textContent = String(it[labelKey] || it[valueKey] || '');
        if (it && it.arch)
            opt.dataset.arch = String(it.arch);
        sel.appendChild(opt);
    });
    if (prev && Array.from(sel.options).some((o) => o.value === prev)) {
        sel.value = prev;
    }
}
function imgStudioNumOr(raw, fb) {
    const n = parseFloat(raw);
    return Number.isFinite(n) ? n : fb;
}
function imgStudioIntOr(raw, fb) {
    const n = parseInt(raw, 10);
    return Number.isFinite(n) ? n : fb;
}
function imgStudioFormatModelLabel(m) {
    if (!m || !m.name)
        return '';
    const tags = [];
    if (m.arch && m.arch !== 'unknown')
        tags.push(imgStudioArchLabel(m.arch, m.name));
    if (m.supports_rgba)
        tags.push('RGBA');
    if (m.loaded)
        tags.push('● Loaded');
    return tags.length > 0 ? m.name + '  —  ' + tags.join(' · ') : m.name;
}
function imgStudioShowMeta(obj) {
    const meta = document.getElementById('img_meta_out');
    if (meta) {
        meta.textContent = typeof obj === 'string' ? obj : JSON.stringify(obj, null, 2);
    }
}
function imgStudioParseError(raw) {
    const s = String(raw || '').trim();
    const bracketMatch = s.match(/\[([a-zA-Z0-9_.-]+)\]\s*([\s\S]*)/);
    if (bracketMatch) {
        return { code: bracketMatch[1], message: bracketMatch[2].trim() || s };
    }
    try {
        const j = JSON.parse(s);
        if (j && j.error && typeof j.error.message === 'string') {
            return { code: j.error.code || '', message: j.error.message };
        }
    }
    catch (_e) { }
    return { code: '', message: s || 'Unknown error' };
}
function imgStudioShowError(raw) {
    const banner = document.getElementById('img_error_banner');
    const codeEl = document.getElementById('img_error_code');
    const msgEl = document.getElementById('img_error_msg');
    if (!banner || !msgEl)
        return;
    if (!raw) {
        banner.classList.remove('visible');
        if (codeEl) {
            codeEl.style.display = 'none';
            codeEl.textContent = '';
        }
        msgEl.textContent = '';
        return;
    }
    const parsed = imgStudioParseError(raw);
    if (codeEl) {
        if (parsed.code) {
            codeEl.textContent = parsed.code;
            codeEl.style.display = 'inline-block';
        }
        else {
            codeEl.style.display = 'none';
            codeEl.textContent = '';
        }
    }
    msgEl.textContent = parsed.message;
    banner.classList.add('visible');
}
function imgStudioSyncRowSelects(hostId, role, items, emptyLabel) {
    const list = (items && items.length) ? items : [{ name: '', label: emptyLabel }];
    document.querySelectorAll('#' + hostId + ' select[data-role="' + role + '"]').forEach((sel) => {
        const prev = sel.value;
        sel.innerHTML = '';
        list.forEach((it) => {
            const o = document.createElement('option');
            o.value = it.name || '';
            o.textContent = it.label || it.name || emptyLabel;
            sel.appendChild(o);
        });
        if (prev && Array.from(sel.options).some((o) => o.value === prev)) {
            sel.value = prev;
        }
    });
}
function imgStudioSetStatus(msg, badge, isError) {
    const st = document.getElementById('img_status_txt');
    if (st) {
        st.textContent = msg;
        st.style.color = isError ? 'var(--bad)' : '';
    }
    if (badge !== undefined) {
        const b = document.getElementById('img_residency_badge');
        if (b) {
            const bl = String(badge || '').toLowerCase();
            if (bl.includes('loading')) {
                b.className = 'pill img-studio-badge-loading';
                b.textContent = 'Loading...';
            }
            else if (bl === 'inactive' || bl === 'error') {
                b.className = 'pill img-studio-badge-error';
                b.textContent = badge;
            }
            else if (bl === 'unloaded' || !bl) {
                b.className = 'pill img-studio-badge-unloaded';
                b.textContent = 'Unloaded';
            }
            else {
                b.className = 'pill img-studio-badge-loaded';
                b.textContent = 'Loaded';
                b.title = badge;
            }
        }
    }
}
function imgStudioUpdateLoraCount() {
    const badge = document.getElementById('img_lora_count');
    if (!badge)
        return;
    const rows = document.querySelectorAll('#img_lora_rows .img-studio-lora-row');
    const active = Array.from(rows).filter((row) => {
        const chk = row.querySelector('[data-role="lora-enabled"]');
        const sel = row.querySelector('[data-role="lora-name"]');
        return (!chk || chk.checked) && sel && sel.value;
    }).length;
    badge.textContent = String(rows.length);
    if (active > 0)
        badge.classList.add('active');
    else
        badge.classList.remove('active');
}
function imgStudioUpdateStageBadge() {
    const badge = document.getElementById('img_stage_badge');
    const chk = document.getElementById('img_stage_enable');
    if (!badge || !chk)
        return;
    badge.textContent = chk.checked ? 'on' : 'off';
    if (chk.checked)
        badge.classList.add('active');
    else
        badge.classList.remove('active');
}
function imgStudioAddLoraRow(initialName) {
    const host = document.getElementById('img_lora_rows');
    if (!host)
        return;
    const row = document.createElement('div');
    row.className = 'img-studio-lora-row';
    const en = document.createElement('input');
    en.type = 'checkbox';
    en.checked = true;
    en.title = 'Enable / disable LoRA';
    en.dataset['role'] = 'lora-enabled';
    const sel = document.createElement('select');
    sel.dataset['role'] = 'lora-name';
    sel.style.minWidth = '0';
    sel.style.width = '100%';
    (imgStudioLoras.length ? imgStudioLoras : [{ name: '' }]).forEach((l) => {
        const o = document.createElement('option');
        o.value = l.name;
        o.textContent = l.name || '(no LoRAs)';
        sel.appendChild(o);
    });
    if (initialName && Array.from(sel.options).some((o) => o.value === initialName)) {
        sel.value = initialName;
    }
    const rm = document.createElement('button');
    rm.type = 'button';
    rm.className = 'sm';
    rm.textContent = '×';
    rm.title = 'Remove LoRA';
    rm.addEventListener('click', () => {
        row.remove();
        imgStudioUpdateLoraCount();
    });
    const ctrls = document.createElement('div');
    ctrls.className = 'img-studio-lora-controls';
    const wLbl = document.createElement('span');
    wLbl.textContent = 'Wt';
    const wSlider = document.createElement('input');
    wSlider.type = 'range';
    wSlider.min = '-1.0';
    wSlider.max = '2.0';
    wSlider.step = '0.05';
    wSlider.value = '1.0';
    const w = document.createElement('input');
    w.type = 'number';
    w.min = '-1.0';
    w.max = '2.0';
    w.step = '0.05';
    w.value = '1.0';
    w.style.width = '54px';
    w.dataset['role'] = 'lora-weight';
    wSlider.addEventListener('input', () => { w.value = wSlider.value; });
    w.addEventListener('input', () => {
        const v = imgStudioNumOr(w.value, 1.0);
        wSlider.value = String(Math.min(2.0, Math.max(-1.0, v)));
    });
    const s0Lbl = document.createElement('span');
    s0Lbl.textContent = 'From';
    const s0 = document.createElement('input');
    s0.type = 'number';
    s0.step = '0.05';
    s0.min = '0';
    s0.max = '1';
    s0.value = '0.0';
    s0.style.width = '48px';
    s0.dataset['role'] = 'lora-start';
    const s1Lbl = document.createElement('span');
    s1Lbl.textContent = 'To';
    const s1 = document.createElement('input');
    s1.type = 'number';
    s1.step = '0.05';
    s1.min = '0';
    s1.max = '1';
    s1.value = '1.0';
    s1.style.width = '48px';
    s1.dataset['role'] = 'lora-end';
    en.addEventListener('change', () => {
        row.style.opacity = en.checked ? '1' : '0.55';
        imgStudioUpdateLoraCount();
    });
    sel.addEventListener('change', imgStudioUpdateLoraCount);
    ctrls.append(wLbl, wSlider, w, s0Lbl, s0, s1Lbl, s1);
    row.append(en, sel, rm, ctrls);
    host.appendChild(row);
    imgStudioUpdateLoraCount();
}
function imgStudioRenderEmbeddingPills() {
    const host = document.getElementById('img_emb_pills');
    if (!host)
        return;
    host.innerHTML = '';
    const list = (imgStudioAssets && Array.isArray(imgStudioAssets.embeddings)) ? imgStudioAssets.embeddings : [];
    if (list.length === 0) {
        const span = document.createElement('span');
        span.className = 'meta';
        span.textContent = 'No embeddings installed';
        host.appendChild(span);
        return;
    }
    list.slice(0, 16).forEach((e) => {
        const trig = e.trigger || e.name || '';
        if (!trig)
            return;
        const b = document.createElement('button');
        b.type = 'button';
        b.className = 'img-studio-mini-pill';
        b.textContent = '<' + trig + '>';
        b.title = 'Insert ' + (e.name || trig) + ' into prompt';
        b.addEventListener('click', () => imgStudioInsertEmbeddingTrigger(trig));
        host.appendChild(b);
    });
}
function imgStudioCnByName(name) {
    return imgStudioCns.find((c) => c.name === name) || null;
}
function imgStudioCnIsCompat(cnArch, activeModelArch) {
    const ca = imgStudioNormArch(cnArch);
    const ma = imgStudioNormArch(activeModelArch);
    if (!ca || ca === 'unknown' || !ma || ma === 'unknown')
        return 'unknown';
    return ca === ma ? 'compatible' : 'incompatible';
}
function imgStudioBuildCnSelectOptions(sel, selectedVal, activeModelArch) {
    sel.innerHTML = '';
    if (!imgStudioCns || imgStudioCns.length === 0) {
        const opt = document.createElement('option');
        opt.value = '';
        opt.textContent = '(no controlnets installed)';
        sel.appendChild(opt);
        return;
    }
    const blank = document.createElement('option');
    blank.value = '';
    blank.textContent = '(select ControlNet)';
    sel.appendChild(blank);
    const compat = [];
    const others = [];
    imgStudioCns.forEach((c) => {
        const cArch = imgStudioNormArch(c.arch, c.name);
        if (imgStudioCnIsCompat(cArch, activeModelArch) === 'compatible')
            compat.push(c);
        else
            others.push(c);
    });
    const activeLabel = imgStudioArchLabel(activeModelArch);
    if (compat.length > 0) {
        const og = document.createElement('optgroup');
        og.label = 'Compatible (' + activeLabel + ')';
        compat.forEach((c) => {
            const o = document.createElement('option');
            o.value = c.name;
            const uTag = imgStudioIsUniversalCn(c.name) ? ' · Union (multi-mode)' : '';
            o.textContent = c.name + uTag + (c.cached ? ' ●' : '');
            og.appendChild(o);
        });
        sel.appendChild(og);
    }
    if (others.length > 0) {
        const og = document.createElement('optgroup');
        og.label = compat.length > 0 ? 'Other Architectures' : 'Available ControlNets';
        others.forEach((c) => {
            const o = document.createElement('option');
            o.value = c.name;
            const cArch = imgStudioNormArch(c.arch, c.name);
            const tag = cArch !== 'unknown' ? '[' + imgStudioArchLabel(cArch) + '] ' : '';
            const uTag = imgStudioIsUniversalCn(c.name) ? ' · Union (multi-mode)' : '';
            o.textContent = tag + c.name + uTag + (c.cached ? ' ●' : '');
            og.appendChild(o);
        });
        sel.appendChild(og);
    }
    if (selectedVal && Array.from(sel.options).some((o) => o.value === selectedVal)) {
        sel.value = selectedVal;
    }
}
function imgStudioReadImageFileAsDataUrl(file, cb, onErr) {
    const hasBmpExt = !!(file && !file.type && /\.bmp$/i.test(String(file.name || '')));
    if (!file || (!imgStudioIsAllowedMime(file.type) && !hasBmpExt)) {
        imgStudioSetStatus('unsupported image type (use PNG, JPEG, WebP, or BMP)', undefined, true);
        if (typeof onErr === 'function')
            onErr();
        return;
    }
    const rd = new FileReader();
    rd.onload = () => {
        let res = String(rd.result || '');
        if (hasBmpExt && /^data:(?:application\/octet-stream)?;base64,/i.test(res))
            res = 'data:image/bmp;base64,' + res.replace(/^data:(?:application\/octet-stream)?;base64,/i, '');
        if (/^data:image\/(?:png|jpeg|webp|bmp|x-ms-bmp);base64,/i.test(res))
            cb(res);
        else {
            imgStudioSetStatus('invalid image data URL (use PNG, JPEG, WebP, or BMP)', undefined, true);
            if (typeof onErr === 'function')
                onErr();
        }
    };
    rd.onerror = () => {
        imgStudioSetStatus('failed to read image file', undefined, true);
        if (typeof onErr === 'function')
            onErr();
    };
    rd.readAsDataURL(file);
}
function imgStudioPreprocIsReady(pre) {
    const p = String(pre || '').trim().toLowerCase();
    if (!p || p === 'none')
        return true;
    const meta = imgStudioPreprocessorsMeta && imgStudioPreprocessorsMeta[p];
    if (meta) {
        if (meta.needs_neural_weights && meta.ready !== true)
            return false;
        if (meta.ready === false)
            return false;
        return true;
    }
    if (IMG_STUDIO_NEURAL_PREPROCS.includes(p))
        return false;
    return true;
}
function imgStudioIsUniversalCn(cnName) {
    const s = String(cnName || '').trim().toLowerCase();
    return !!s && /(?:^|[^a-z0-9])(?:union|fun|promax)(?:$|[^a-z0-9])/i.test(s);
}
function imgStudioReadyPreprocModes() {
    const base = ['canny', 'softedge', 'lineart', 'tile', 'scribble', 'mlsd'];
    const ready = base.filter((p) => imgStudioPreprocIsReady(p));
    const unavailable = [];
    IMG_STUDIO_NEURAL_PREPROCS.forEach((p) => {
        if (imgStudioPreprocIsReady(p))
            ready.push(p);
        else
            unavailable.push(p);
    });
    return { ready: ready, unavailable: unavailable };
}
function imgStudioCnImpliedPreproc(cnName) {
    const s = String(cnName || '').trim().toLowerCase();
    if (!s || imgStudioIsUniversalCn(s))
        return '';
    if (s.includes('depth'))
        return 'depth';
    if (s.includes('openpose') || s.includes('pose'))
        return 'openpose';
    if (s.includes('seg'))
        return 'seg';
    if (s.includes('normal'))
        return 'normal';
    return '';
}
function imgStudioReadyCompatCnNames(activeArch) {
    return imgStudioCns.filter((c) => {
        if (imgStudioCnIsCompat(imgStudioNormArch(c.arch, c.name), activeArch) !== 'compatible')
            return false;
        const implied = imgStudioCnImpliedPreproc(c.name);
        if (implied && !imgStudioPreprocIsReady(implied))
            return false;
        return true;
    }).map((c) => c.name);
}
function imgStudioPickBestCnForPreproc(preproc, activeArch) {
    if (!imgStudioCns || imgStudioCns.length === 0)
        return '';
    const kwMap = {
        canny: ['canny', 'edge'],
        depth: ['depth'],
        openpose: ['pose', 'openpose'],
        lineart: ['lineart', 'line', 'sketch'],
        sketch: ['sketch', 'scribble', 'lineart', 'line'],
        scribble: ['scribble', 'sketch'],
        softedge: ['softedge', 'hed', 'pidi', 'edge'],
        mlsd: ['mlsd'],
        inpaint: ['inpaint'],
        tile: ['tile'],
        invert: ['invert'],
        threshold: ['threshold', 'binary'],
        seg: ['seg'],
        normal: ['normal'],
    };
    const kws = kwMap[String(preproc || '').toLowerCase()] || [String(preproc || '').toLowerCase()].filter(Boolean);
    const compat = imgStudioCns.filter((c) => {
        if (imgStudioCnIsCompat(imgStudioNormArch(c.arch, c.name), activeArch) !== 'compatible')
            return false;
        const implied = imgStudioCnImpliedPreproc(c.name);
        if (implied && !imgStudioPreprocIsReady(implied))
            return false;
        return true;
    });
    if (compat.length === 0)
        return '';
    const kwMatch = compat.find((c) => kws.some((k) => String(c.name || '').toLowerCase().includes(k)));
    if (kwMatch)
        return kwMatch.name;
    const universalMatch = compat.find((c) => imgStudioIsUniversalCn(c.name));
    if (universalMatch)
        return universalMatch.name;
    return '';
}
function imgStudioReconcileCnUnitsForArch(activeArch) {
    const info = imgStudioActiveModelInfo();
    const targetArch = imgStudioNormArch(activeArch !== undefined ? activeArch : info.arch);
    let swapped = 0;
    let disabled = 0;
    imgStudioCnUnits.forEach((u) => {
        if (!u.enabled)
            return;
        const entry = u.model ? imgStudioCnByName(u.model) : null;
        const entryArch = entry ? imgStudioNormArch(entry.arch, entry.name) : imgStudioNormArch('', u.model);
        const compat = imgStudioCnIsCompat(entryArch, targetArch);
        const needsReconcile = !u.model
            || compat === 'incompatible'
            || (!entry && targetArch && targetArch !== 'unknown' && compat !== 'compatible');
        if (!needsReconcile)
            return;
        const best = imgStudioPickBestCnForPreproc(u.preprocessor, targetArch);
        if (best) {
            if (best !== u.model) {
                u.model = best;
                swapped++;
            }
        }
        else {
            u.enabled = false;
            disabled++;
        }
    });
    const changed = swapped + disabled;
    if (typeof imgStudioRenderCnUnits === 'function')
        imgStudioRenderCnUnits();
    if (typeof imgStudioUpdateCnCount === 'function')
        imgStudioUpdateCnCount();
    if (changed > 0 && typeof imgStudioSetStatus === 'function') {
        const parts = [];
        if (swapped > 0)
            parts.push('swapped ' + swapped);
        if (disabled > 0)
            parts.push('disabled ' + disabled);
        imgStudioSetStatus('ControlNet arch mismatch: ' + parts.join(', ') + ' unit' + (changed === 1 ? '' : 's') + ' for ' + imgStudioArchLabel(targetArch, info.name), undefined, false);
    }
    return changed;
}
function imgStudioAutoMatchControlNets() {
    const info = imgStudioActiveModelInfo();
    let changed = 0;
    imgStudioCnUnits.forEach((u) => {
        const cnObj = imgStudioCnByName(u.model);
        const cnArch = cnObj ? imgStudioNormArch(cnObj.arch, cnObj.name) : 'unknown';
        if (!u.model || imgStudioCnIsCompat(cnArch, info.arch) === 'incompatible') {
            const best = imgStudioPickBestCnForPreproc(u.preprocessor, info.arch);
            if (best && best !== u.model) {
                u.model = best;
                changed++;
            }
        }
    });
    imgStudioRenderCnUnits();
    imgStudioSetStatus(changed > 0 ? ('auto-matched ' + changed + ' ControlNet' + (changed === 1 ? '' : 's') + ' to ' + imgStudioArchLabel(info.arch, info.name)) : 'no compatible ControlNet swap needed', undefined, false);
}
function imgStudioUpdateCnCount() {
    const badge = document.getElementById('img_cn_count');
    const empty = document.getElementById('img_cn_empty');
    const autoBtn = document.getElementById('img_cn_automatch_btn');
    const info = imgStudioActiveModelInfo();
    if (badge) {
        const enabledCount = imgStudioCnUnits.filter((u) => u.enabled && u.model).length;
        badge.textContent = String(imgStudioCnUnits.length);
        badge.classList.toggle('active', enabledCount > 0);
    }
    if (empty) {
        empty.style.display = imgStudioCnUnits.length === 0 ? 'flex' : 'none';
    }
    if (autoBtn) {
        const hasIncompat = imgStudioCnUnits.some((u) => {
            if (!u.model)
                return false;
            const c = imgStudioCnByName(u.model);
            return c && imgStudioCnIsCompat(c.arch, info.arch) === 'incompatible';
        });
        autoBtn.style.display = hasIncompat ? 'inline-flex' : 'none';
        autoBtn.textContent = 'Auto-Match ControlNets to ' + imgStudioArchLabel(info.arch, info.name);
    }
    imgStudioUpdateCtaLabel();
}
function imgStudioSanitizeRefName(raw) {
    return String(raw || '').trim().replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 48);
}
function imgStudioNormRefRegion(raw) {
    if (!raw || typeof raw !== 'object')
        return null;
    let x1;
    let y1;
    let x2;
    let y2;
    if (Array.isArray(raw)) {
        if (raw.length < 4)
            return null;
        x1 = Number(raw[0]);
        y1 = Number(raw[1]);
        x2 = Number(raw[2]);
        y2 = Number(raw[3]);
    }
    else if (raw.x1 !== undefined || raw.y1 !== undefined || raw.x2 !== undefined || raw.y2 !== undefined) {
        x1 = Number(raw.x1);
        y1 = Number(raw.y1);
        x2 = Number(raw.x2);
        y2 = Number(raw.y2);
    }
    else if (raw.x !== undefined && raw.y !== undefined && raw.w !== undefined && raw.h !== undefined) {
        const rx = Number(raw.x);
        const ry = Number(raw.y);
        const rw = Number(raw.w);
        const rh = Number(raw.h);
        if (!Number.isFinite(rx) || !Number.isFinite(ry) || !Number.isFinite(rw) || !Number.isFinite(rh) || rw <= 0 || rh <= 0)
            return null;
        x1 = rx;
        y1 = ry;
        x2 = rx + rw;
        y2 = ry + rh;
    }
    else {
        return null;
    }
    if (!Number.isFinite(x1) || !Number.isFinite(y1) || !Number.isFinite(x2) || !Number.isFinite(y2))
        return null;
    // Reject pixel-scale or out-of-range coords instead of clamping them into [0,1].
    if (x1 < 0 || x1 > 1 || y1 < 0 || y1 > 1 || x2 < 0 || x2 > 1 || y2 < 0 || y2 > 1)
        return null;
    const nx1 = Math.min(x1, x2);
    const ny1 = Math.min(y1, y2);
    const nx2 = Math.max(x1, x2);
    const ny2 = Math.max(y1, y2);
    if (nx2 <= nx1 || ny2 <= ny1)
        return null;
    return { x1: nx1, y1: ny1, x2: nx2, y2: ny2 };
}
function imgStudioNormCnSource(raw) {
    const s = String(raw || '').trim();
    const low = s.toLowerCase();
    if (low === 'original' || low === 'latest' || low === 'custom' || low === 'auto')
        return low;
    if (/^[a-zA-Z0-9_-]{1,48}$/.test(s))
        return s;
    return 'auto';
}
function imgStudioNormCnControlMode(raw) {
    const k = String(raw || '').trim().toLowerCase().replace(/[\s-]+/g, '_');
    if (k === 'controlnet' || k === 'control_priority')
        return 'control_priority';
    if (k === 'prompt' || k === 'prompt_priority')
        return 'prompt_priority';
    return 'balanced';
}
function imgStudioAddCnUnit(opts) {
    const o = opts || {};
    const info = imgStudioActiveModelInfo();
    const preproc = o.preprocessor || 'canny';
    let defaultModel = o.model || '';
    if (!defaultModel && imgStudioCns.length > 0) {
        defaultModel = imgStudioPickBestCnForPreproc(preproc, info.arch);
    }
    const unit = {
        id: imgStudioNextCnId++,
        enabled: o.enabled !== undefined ? !!o.enabled : true,
        model: defaultModel,
        preprocessor: preproc,
        preprocessor_low: Number.isFinite(o.preprocessor_low) ? o.preprocessor_low : 100,
        preprocessor_high: Number.isFinite(o.preprocessor_high) ? o.preprocessor_high : 200,
        threshold: Number.isFinite(o.threshold) ? o.threshold : 128,
        pixel_perfect: !!o.pixel_perfect,
        invert: !!o.invert,
        weight: Number.isFinite(o.weight) ? o.weight : 0.8,
        guidance_start: Number.isFinite(o.guidance_start) ? o.guidance_start : 0.0,
        guidance_end: Number.isFinite(o.guidance_end) ? o.guidance_end : 1.0,
        control_mode: imgStudioNormCnControlMode(o.control_mode),
        resize_mode: o.resize_mode || 'crop',
        source: imgStudioNormCnSource(o.source),
        image_b64: o.image_b64 || '',
        preview_b64: o.preview_b64 || '',
        preview_mime: o.preview_mime || 'image/png',
    };
    imgStudioCnUnits.push(unit);
    imgStudioRenderCnUnits();
    return unit;
}
function imgStudioRenderCnUnits() {
    const host = document.getElementById('img_cn_rows');
    if (!host)
        return;
    const activeModel = imgStudioActiveModelInfo();
    host.innerHTML = '';
    imgStudioCnUnits.forEach((u, idx) => {
        const cnObj = imgStudioCnByName(u.model);
        const cnArch = cnObj ? imgStudioNormArch(cnObj.arch, cnObj.name) : 'unknown';
        const compat = u.model ? imgStudioCnIsCompat(cnArch, activeModel.arch) : 'unknown';
        const card = document.createElement('div');
        card.className = 'img-studio-cn-card' + (u.enabled ? '' : ' disabled') + (compat === 'incompatible' ? ' incompatible' : '');
        card.dataset['unitId'] = String(u.id);
        card.addEventListener('dragover', (ev) => {
            ev.preventDefault();
            card.classList.add('drag-over');
        });
        card.addEventListener('dragleave', () => card.classList.remove('drag-over'));
        card.addEventListener('drop', (ev) => {
            ev.preventDefault();
            card.classList.remove('drag-over');
            const f = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];
            if (f) {
                imgStudioReadImageFileAsDataUrl(f, (dataUrl) => {
                    u.image_b64 = dataUrl;
                    u.source = 'custom';
                    u.preview_b64 = '';
                    imgStudioRenderCnUnits();
                });
            }
        });
        // Header
        const head = document.createElement('div');
        head.className = 'img-studio-cn-head';
        const enChk = document.createElement('input');
        enChk.type = 'checkbox';
        enChk.checked = !!u.enabled;
        enChk.title = 'Enable or disable this ControlNet unit';
        enChk.addEventListener('change', () => {
            u.enabled = enChk.checked;
            card.classList.toggle('disabled', !u.enabled);
            imgStudioUpdateCnCount();
        });
        const numLbl = document.createElement('span');
        numLbl.className = 'img-studio-cn-unit-num';
        numLbl.textContent = 'Unit #' + (idx + 1);
        head.append(enChk, numLbl);
        if (u.model && cnArch !== 'unknown') {
            head.appendChild(imgStudioMkArchPill(cnArch));
        }
        const isUnionCn = imgStudioIsUniversalCn(u.model);
        if (isUnionCn) {
            const uBadge = document.createElement('span');
            uBadge.className = 'img-studio-cn-union-badge';
            uBadge.textContent = 'Union (multi-mode)';
            uBadge.title = 'Universal multi-mode ControlNet supporting all ready preprocessors';
            head.appendChild(uBadge);
        }
        const upBtn = imgStudioMkBtn('↑', 'sm', () => {
            if (idx <= 0)
                return;
            const tmp = imgStudioCnUnits[idx - 1];
            imgStudioCnUnits[idx - 1] = imgStudioCnUnits[idx];
            imgStudioCnUnits[idx] = tmp;
            imgStudioRenderCnUnits();
        });
        upBtn.disabled = idx === 0;
        upBtn.title = 'Move unit up';
        const dnBtn = imgStudioMkBtn('↓', 'sm', () => {
            if (idx >= imgStudioCnUnits.length - 1)
                return;
            const tmp = imgStudioCnUnits[idx + 1];
            imgStudioCnUnits[idx + 1] = imgStudioCnUnits[idx];
            imgStudioCnUnits[idx] = tmp;
            imgStudioRenderCnUnits();
        });
        dnBtn.disabled = idx === imgStudioCnUnits.length - 1;
        dnBtn.title = 'Move unit down';
        const dupBtn = imgStudioMkBtn('Dup', 'sm', () => {
            const clone = { ...u, id: imgStudioNextCnId++ };
            imgStudioCnUnits.splice(idx + 1, 0, clone);
            imgStudioRenderCnUnits();
        });
        dupBtn.title = 'Duplicate ControlNet unit';
        const rmBtn = document.createElement('button');
        rmBtn.type = 'button';
        rmBtn.className = 'sm';
        rmBtn.textContent = 'Remove';
        rmBtn.addEventListener('click', () => {
            imgStudioCnUnits = imgStudioCnUnits.filter((x) => x.id !== u.id);
            imgStudioRenderCnUnits();
        });
        head.append(upBtn, dnBtn, dupBtn, rmBtn);
        card.appendChild(head);
        // Arch-aware ControlNet model select
        const modelSel = document.createElement('select');
        modelSel.style.width = '100%';
        imgStudioBuildCnSelectOptions(modelSel, u.model, activeModel.arch);
        modelSel.addEventListener('change', () => {
            u.model = modelSel.value;
            imgStudioRenderCnUnits();
        });
        card.appendChild(modelSel);
        if (isUnionCn) {
            const modes = imgStudioReadyPreprocModes();
            const uHint = document.createElement('div');
            uHint.className = 'img-studio-cn-union-hint';
            const unavailTxt = modes.unavailable.length > 0 ? (' · unavailable: ' + modes.unavailable.join(', ')) : '';
            uHint.textContent = 'Union (multi-mode) — supports ready preprocessors: ' + modes.ready.join(', ') + unavailTxt;
            card.appendChild(uHint);
        }
        // Compatibility warning banner
        if (compat === 'incompatible') {
            const warn = document.createElement('div');
            warn.className = 'img-studio-cn-warn';
            warn.textContent = 'Incompatible with active model arch: ControlNet is ' + imgStudioArchLabel(cnArch) + ', active model is ' + imgStudioArchLabel(activeModel.arch) + '.';
            card.appendChild(warn);
        }
        // Per-unit source image row
        const srcRow = document.createElement('div');
        srcRow.className = 'img-studio-cn-src-row';
        if (u.image_b64) {
            const th = document.createElement('img');
            th.className = 'img-studio-cn-thumb';
            th.alt = 'Unit ' + (idx + 1) + ' source';
            th.src = imgStudioSafeDataUrl(u.image_b64);
            srcRow.appendChild(th);
        }
        else {
            const th = document.createElement('div');
            th.className = 'img-studio-cn-thumb-empty';
            th.textContent = 'canvas';
            th.title = 'Uses main canvas unless a unit image is uploaded or dropped here';
            srcRow.appendChild(th);
        }
        const srcBtns = document.createElement('div');
        srcBtns.className = 'action-row';
        srcBtns.style.cssText = 'flex-wrap:wrap; gap:4px; flex:1;';
        const upLbl = document.createElement('label');
        upLbl.className = 'img-studio-file-btn';
        upLbl.style.cssText = 'cursor:pointer; padding:3px 8px; border:1px solid var(--border); border-radius:var(--radius-sm); background:var(--surface-2); font-size:11px; color:var(--fg);';
        upLbl.textContent = 'Upload';
        const upInp = document.createElement('input');
        upInp.type = 'file';
        upInp.accept = 'image/*';
        upInp.addEventListener('change', () => {
            const f = upInp.files && upInp.files[0];
            if (f) {
                imgStudioReadImageFileAsDataUrl(f, (dataUrl) => {
                    u.image_b64 = dataUrl;
                    u.source = 'custom';
                    u.preview_b64 = '';
                    imgStudioRenderCnUnits();
                });
            }
        });
        upLbl.appendChild(upInp);
        const useCanvasBtn = imgStudioMkBtn('Use Canvas', 'sm', () => {
            u.image_b64 = imgStudioCanvasB64();
            u.preview_b64 = '';
            imgStudioRenderCnUnits();
        });
        const useOutBtn = imgStudioMkBtn('Use Output', 'sm', () => {
            if (!imgStudioLastOutputUri) {
                imgStudioSetStatus('no output image yet', undefined, false);
                return;
            }
            u.image_b64 = imgStudioLastOutputUri;
            u.preview_b64 = '';
            imgStudioRenderCnUnits();
        });
        useOutBtn.disabled = !imgStudioLastOutputUri;
        const clrSrcBtn = imgStudioMkBtn('Clear', 'sm', () => {
            u.image_b64 = '';
            if (u.source === 'custom')
                u.source = 'auto';
            u.preview_b64 = '';
            imgStudioRenderCnUnits();
        });
        clrSrcBtn.disabled = !u.image_b64;
        srcBtns.append(upLbl, useCanvasBtn, useOutBtn, clrSrcBtn);
        srcRow.appendChild(srcBtns);
        card.appendChild(srcRow);
        const srcModeWrap = document.createElement('label');
        srcModeWrap.className = 'img-studio-field';
        srcModeWrap.textContent = 'Input Source';
        const srcModeSel = document.createElement('select');
        [['auto', 'Auto'], ['original', 'Original Source'], ['latest', 'Latest Output'], ['custom', 'Custom Upload']].forEach(([val, lbl]) => {
            const o = document.createElement('option');
            o.value = val;
            o.textContent = lbl;
            srcModeSel.appendChild(o);
        });
        const savedRefsForCn = (typeof imgStudioAiEditChat !== 'undefined' && Array.isArray(imgStudioAiEditChat.namedRefs))
            ? imgStudioAiEditChat.namedRefs
            : [];
        savedRefsForCn.forEach((nr) => {
            if (!nr || !nr.name)
                return;
            const o = document.createElement('option');
            o.value = nr.name;
            o.textContent = 'Ref: ' + nr.name;
            srcModeSel.appendChild(o);
        });
        const curSrc = imgStudioNormCnSource(u.source);
        if (curSrc && !Array.from(srcModeSel.options).some((o) => o.value === curSrc)) {
            const o = document.createElement('option');
            o.value = curSrc;
            o.textContent = 'Ref: ' + curSrc;
            srcModeSel.appendChild(o);
        }
        srcModeSel.value = curSrc;
        srcModeSel.addEventListener('change', () => { u.source = imgStudioNormCnSource(srcModeSel.value); });
        srcModeWrap.appendChild(srcModeSel);
        card.appendChild(srcModeWrap);
        // Preprocessor & Preview Map row
        const preRow = document.createElement('div');
        preRow.className = 'action-row';
        preRow.style.cssText = 'flex-wrap:wrap; gap:6px; align-items:center;';
        const preLbl = document.createElement('label');
        preLbl.className = 'ctrl-group';
        preLbl.style.cssText = 'flex:1; min-width:130px;';
        preLbl.textContent = 'Preproc ';
        const preSel = document.createElement('select');
        preSel.style.flex = '1';
        imgStudioPreprocessorsList.forEach((pName) => {
            const o = document.createElement('option');
            const isReady = imgStudioPreprocIsReady(pName);
            const dispLabel = imgStudioPreprocDisplayLabel(pName);
            o.value = pName;
            o.textContent = isReady ? dispLabel : (dispLabel + ' (unavailable — missing weights)');
            if (!isReady && pName !== u.preprocessor)
                o.disabled = true;
            preSel.appendChild(o);
        });
        preSel.value = imgStudioPreprocessorsList.includes(u.preprocessor) ? u.preprocessor : 'none';
        preLbl.appendChild(preSel);
        const pvBtn = imgStudioMkBtn('Preview Map', 'sm', async () => {
            const srcB64 = u.image_b64 || imgStudioCanvasB64();
            if (!srcB64) {
                imgStudioShowError('No source image available for ControlNet Unit #' + (idx + 1));
                return;
            }
            pvBtn.disabled = true;
            pvBtn.textContent = 'Running...';
            imgStudioShowError('');
            try {
                const body = { image_b64: srcB64, preprocessor: u.preprocessor };
                if (u.preprocessor === 'canny') {
                    const lo = Math.round(u.preprocessor_low);
                    const hi = Math.round(u.preprocessor_high);
                    body.low_threshold = lo;
                    body.high_threshold = hi;
                    body.low_thresh = Number((lo / 255).toFixed(4));
                    body.high_thresh = Number((hi / 255).toFixed(4));
                }
                else if (u.preprocessor === 'threshold') {
                    body.threshold = Math.round(Number.isFinite(u.threshold) ? u.threshold : 128);
                }
                const pvAbort = imgStudioBeginAbortableOp();
                try {
                    const r = await reqJson('/v1/image/preprocess', 'POST', JSON.stringify(body), pvAbort ? pvAbort.signal : undefined);
                    if (r && r.image_b64) {
                        u.preview_b64 = r.image_b64;
                        u.preview_mime = imgStudioSafeMime(r.mime_type, 'image/png');
                        imgStudioSetStatus('unit #' + (idx + 1) + ' map ready', undefined, false);
                        imgStudioRenderCnUnits();
                    }
                }
                finally {
                    imgStudioEndAbortableOp(pvAbort);
                }
            }
            catch (e) {
                if (e && e.name === 'AbortError') {
                    imgStudioSetStatus('cancelled', undefined, false);
                }
                else {
                    const msg = e && e.message ? e.message : String(e);
                    imgStudioSetStatus('preproc err', undefined, true);
                    imgStudioShowError(msg);
                }
            }
            finally {
                pvBtn.disabled = false;
                pvBtn.textContent = 'Preview Map';
            }
        });
        const poseBtn = imgStudioMkBtn('Pose', 'sm', () => imgStudioOpenPoseEditor(u.id));
        poseBtn.title = 'Open 18-keypoint Skeleton Pose Editor for this unit';
        preRow.append(preLbl, pvBtn, poseBtn);
        card.appendChild(preRow);
        // Conditional Canny sliders
        const cannyBox = document.createElement('div');
        cannyBox.className = 'img-studio-cn-sliders';
        cannyBox.style.display = u.preprocessor === 'canny' ? 'flex' : 'none';
        const mkRangeLine = (labelText, min, max, step, val, fmtFn, onChange) => {
            const line = document.createElement('div');
            line.className = 'img-studio-cn-slider-line';
            const l = document.createElement('span');
            l.style.textAlign = 'left';
            l.style.color = 'var(--dim)';
            l.textContent = labelText;
            const rng = document.createElement('input');
            rng.type = 'range';
            rng.min = String(min);
            rng.max = String(max);
            rng.step = String(step);
            rng.value = String(val);
            const ro = document.createElement('span');
            ro.textContent = fmtFn(val);
            rng.addEventListener('input', () => {
                const nv = parseFloat(rng.value);
                ro.textContent = fmtFn(nv);
                onChange(nv);
            });
            line.append(l, rng, ro);
            return line;
        };
        cannyBox.appendChild(mkRangeLine('Low', 0, 255, 1, u.preprocessor_low, (v) => String(Math.round(v)), (v) => { u.preprocessor_low = Math.round(v); }));
        cannyBox.appendChild(mkRangeLine('High', 0, 255, 1, u.preprocessor_high, (v) => String(Math.round(v)), (v) => { u.preprocessor_high = Math.round(v); }));
        card.appendChild(cannyBox);
        const threshBox = document.createElement('div');
        threshBox.className = 'img-studio-cn-sliders';
        threshBox.style.display = u.preprocessor === 'threshold' ? 'flex' : 'none';
        threshBox.appendChild(mkRangeLine('Thresh', 0, 255, 1, Number.isFinite(u.threshold) ? u.threshold : 128, (v) => String(Math.round(v)), (v) => { u.threshold = Math.round(v); }));
        card.appendChild(threshBox);
        const ppLbl = document.createElement('label');
        ppLbl.className = 'ctrl-group';
        ppLbl.style.fontSize = '11px';
        const ppChk = document.createElement('input');
        ppChk.type = 'checkbox';
        ppChk.checked = !!u.pixel_perfect;
        ppChk.addEventListener('change', () => { u.pixel_perfect = ppChk.checked; });
        ppLbl.append(ppChk, document.createTextNode(' Pixel Perfect'));
        card.appendChild(ppLbl);
        preSel.addEventListener('change', () => {
            u.preprocessor = preSel.value;
            cannyBox.style.display = u.preprocessor === 'canny' ? 'flex' : 'none';
            threshBox.style.display = u.preprocessor === 'threshold' ? 'flex' : 'none';
        });
        // Side-by-side Source | Control Map preview
        if (u.preview_b64) {
            const cmp = document.createElement('div');
            cmp.className = 'img-studio-cn-compare';
            const figSrc = document.createElement('figure');
            const imgSrc = document.createElement('img');
            const srcData = u.image_b64 ? imgStudioSafeDataUrl(u.image_b64) : (imgStudioCnThumbCache.rev === imgStudioCanvasRev && imgStudioCnThumbCache.uri ? imgStudioCnThumbCache.uri : (imgStudioCnThumbCache = { rev: imgStudioCanvasRev, uri: imgStudioCanvasB64() }).uri);
            imgSrc.src = srcData;
            imgSrc.alt = 'ControlNet source';
            const capSrc = document.createElement('figcaption');
            capSrc.textContent = 'Source';
            figSrc.append(imgSrc, capSrc);
            const figMap = document.createElement('figure');
            const imgMap = document.createElement('img');
            imgMap.src = 'data:' + imgStudioSafeMime(u.preview_mime, 'image/png') + ';base64,' + u.preview_b64;
            imgMap.alt = 'ControlNet map';
            const capMap = document.createElement('figcaption');
            capMap.textContent = 'Control Map (' + u.preprocessor + ')';
            figMap.append(imgMap, capMap);
            cmp.append(figSrc, figMap);
            card.appendChild(cmp);
            const sendMapBtn = imgStudioMkBtn('Send Map → Canvas', 'sm', () => {
                const uri = 'data:' + imgStudioSafeMime(u.preview_mime, 'image/png') + ';base64,' + u.preview_b64;
                imgStudioLoadDataUrlOntoCanvas(uri);
                imgStudioSetStatus('sent control map to canvas', undefined, false);
            });
            card.appendChild(sendMapBtn);
        }
        // Weight, Start, End sliders
        const sliders = document.createElement('div');
        sliders.className = 'img-studio-cn-sliders';
        sliders.appendChild(mkRangeLine('Weight', 0, 2, 0.05, u.weight, (v) => v.toFixed(2), (v) => { u.weight = v; }));
        sliders.appendChild(mkRangeLine('Start', 0, 1, 0.05, u.guidance_start, (v) => v.toFixed(2), (v) => { u.guidance_start = v; }));
        sliders.appendChild(mkRangeLine('End', 0, 1, 0.05, u.guidance_end, (v) => v.toFixed(2), (v) => { u.guidance_end = v; }));
        card.appendChild(sliders);
        // Control Mode & Resize Mode selects
        const modeGrid = document.createElement('div');
        modeGrid.className = 'img-studio-row-2';
        const cmWrap = document.createElement('label');
        cmWrap.className = 'img-studio-field';
        cmWrap.textContent = 'Control Mode';
        const cmSel = document.createElement('select');
        [['balanced', 'Balanced'], ['prompt_priority', 'Prompt Priority'], ['control_priority', 'Control Priority']].forEach(([val, lbl]) => {
            const o = document.createElement('option');
            o.value = val;
            o.textContent = lbl;
            cmSel.appendChild(o);
        });
        cmSel.value = u.control_mode || 'balanced';
        cmSel.addEventListener('change', () => { u.control_mode = cmSel.value; });
        cmWrap.appendChild(cmSel);
        const rmWrap = document.createElement('label');
        rmWrap.className = 'img-studio-field';
        rmWrap.textContent = 'Resize Mode';
        const rmSel = document.createElement('select');
        [['crop', 'Crop & Resize'], ['just_resize', 'Just Resize'], ['fill', 'Resize & Fill']].forEach(([val, lbl]) => {
            const o = document.createElement('option');
            o.value = val;
            o.textContent = lbl;
            rmSel.appendChild(o);
        });
        rmSel.value = u.resize_mode || 'crop';
        rmSel.addEventListener('change', () => { u.resize_mode = rmSel.value; });
        rmWrap.appendChild(rmSel);
        modeGrid.append(cmWrap, rmWrap);
        card.appendChild(modeGrid);
        host.appendChild(card);
    });
    imgStudioUpdateCnCount();
}
function imgStudioAddCnRow() {
    return imgStudioAddCnUnit({});
}
function imgStudioCollectLoras() {
    const out = [];
    document.querySelectorAll('#img_lora_rows .img-studio-lora-row').forEach((row) => {
        const en = row.querySelector('[data-role="lora-enabled"]');
        if (en && !en.checked)
            return;
        const n = row.querySelector('[data-role="lora-name"]');
        const w = row.querySelector('[data-role="lora-weight"]');
        const s0 = row.querySelector('[data-role="lora-start"]');
        const s1 = row.querySelector('[data-role="lora-end"]');
        if (n && n.value) {
            out.push({
                name: n.value,
                weight: imgStudioNumOr(w ? w.value : '1.0', 1.0),
                start_step: imgStudioNumOr(s0 ? s0.value : '0.0', 0.0),
                end_step: imgStudioNumOr(s1 ? s1.value : '1.0', 1.0),
            });
        }
    });
    return out;
}
function imgStudioCanvasHasContent() {
    const c = document.getElementById('img_canvas');
    if (!c || c.width <= 0 || c.height <= 0)
        return false;
    const hasNonTransparent = (cv) => {
        if (!cv || cv.width <= 0 || cv.height <= 0)
            return false;
        const cx = cv.getContext('2d');
        if (!cx)
            return false;
        const data = cx.getImageData(0, 0, cv.width, cv.height).data;
        for (let i = 3; i < data.length; i += 4) {
            if (data[i] > 8)
                return true;
        }
        return false;
    };
    const extraRaster = imgStudioLayers.filter((l) => !l.isBase && (l.type === 'raster' || l.type === 'control') && l.visible && l.canvas);
    for (let i = 0; i < extraRaster.length; i++) {
        if (hasNonTransparent(extraRaster[i].canvas))
            return true;
    }
    const baseLayer = imgStudioLayers.find((l) => l.isBase);
    if (baseLayer && !baseLayer.visible)
        return false;
    if (imgStudioSourceAlphaMask && imgStudioSourceAlphaW === c.width && imgStudioSourceAlphaH === c.height)
        return true;
    const ctx = c.getContext('2d');
    if (!ctx)
        return false;
    const data = ctx.getImageData(0, 0, c.width, c.height).data;
    for (let i = 0; i < data.length; i += 4) {
        if (data[i + 3] > 8 && (data[i] < 252 || data[i + 1] < 252 || data[i + 2] < 252))
            return true;
    }
    return false;
}
function imgStudioCanvasB64() {
    const c = document.getElementById('img_canvas');
    if (!c)
        return '';
    const extraVisible = imgStudioLayers.filter((l) => !l.isBase && l.type !== 'mask' && l.visible && (l.canvas || l.type === 'adjustment' || l.layerOp));
    if (extraVisible.length === 0) {
        const baseLayer = imgStudioLayers.find((l) => l.isBase);
        if (baseLayer && !baseLayer.visible) {
            const blank = document.createElement('canvas');
            blank.width = c.width;
            blank.height = c.height;
            const bctx = blank.getContext('2d');
            if (bctx)
                bctx.clearRect(0, 0, blank.width, blank.height);
            return blank.toDataURL('image/png');
        }
        return c.toDataURL('image/png');
    }
    const flat = document.createElement('canvas');
    flat.width = c.width;
    flat.height = c.height;
    const fctx = flat.getContext('2d');
    if (!fctx)
        return c.toDataURL('image/png');
    imgStudioDrawStackToCtx(fctx, c, flat.width, flat.height);
    return flat.toDataURL('image/png');
}
function imgStudioRenderMaskOverlayNow() {
    const overlay = document.getElementById('img_mask_canvas');
    if (!overlay || !imgStudioMaskBuf)
        return;
    const octx = overlay.getContext('2d');
    if (!octx)
        return;
    octx.clearRect(0, 0, overlay.width, overlay.height);
    if (imgStudioBeforeCompareActive) {
        imgStudioUpdateMaskBadge();
        imgStudioUpdateCtaLabel();
        return;
    }
    const baseMaskLayer = imgStudioLayers.find((l) => l.isBaseMask);
    const extraMasks = imgStudioLayers.filter((l) => !l.isBaseMask && l.type === 'mask' && l.visible && l.canvas);
    if (!imgStudioMaskRawScratch)
        imgStudioMaskRawScratch = document.createElement('canvas');
    if (imgStudioMaskRawScratch.width !== overlay.width || imgStudioMaskRawScratch.height !== overlay.height) {
        imgStudioMaskRawScratch.width = overlay.width;
        imgStudioMaskRawScratch.height = overlay.height;
    }
    const rawMask = imgStudioMaskRawScratch;
    const rctx = rawMask.getContext('2d');
    if (rctx) {
        rctx.save();
        rctx.setTransform(1, 0, 0, 1, 0, 0);
        rctx.globalCompositeOperation = 'source-over';
        rctx.globalAlpha = 1.0;
        rctx.filter = 'none';
        rctx.clearRect(0, 0, rawMask.width, rawMask.height);
        const fEl = document.getElementById('img_mask_feather');
        const eEl = document.getElementById('img_mask_expand');
        const fPx = fEl ? Math.max(0, Math.min(64, parseFloat(fEl.value) || 0)) : 0;
        const ePx = eEl ? Math.max(-32, Math.min(32, parseFloat(eEl.value) || 0)) : 0;
        if (fPx > 0)
            rctx.filter = 'blur(' + (fPx * 0.5).toFixed(1) + 'px)';
        const morphDrawToRaw = (src, alpha) => {
            if (ePx === 0) {
                rctx.globalAlpha = alpha;
                rctx.drawImage(src, 0, 0);
                return;
            }
            const mw = rawMask.width;
            const mh = rawMask.height;
            const rad = Math.abs(Math.round(ePx));
            const grow = ePx > 0;
            const sCvs = document.createElement('canvas');
            sCvs.width = mw;
            sCvs.height = mh;
            const sCtx = sCvs.getContext('2d');
            if (!sCtx) {
                rctx.globalAlpha = alpha;
                rctx.drawImage(src, 0, 0);
                return;
            }
            sCtx.drawImage(src, 0, 0, mw, mh);
            const srcImg = sCtx.getImageData(0, 0, mw, mh);
            const sd = srcImg.data;
            const tmp = new Uint8Array(mw * mh);
            for (let y = 0; y < mh; y++) {
                const row = y * mw;
                for (let x = 0; x < mw; x++) {
                    let acc = grow ? 0 : 255;
                    const x0 = Math.max(0, x - rad);
                    const x1 = Math.min(mw - 1, x + rad);
                    for (let nx = x0; nx <= x1; nx++) {
                        const a = sd[(row + nx) * 4 + 3];
                        if (grow ? (a > acc) : (a < acc))
                            acc = a;
                    }
                    tmp[row + x] = acc;
                }
            }
            const outImg = sCtx.createImageData(mw, mh);
            const od = outImg.data;
            for (let x = 0; x < mw; x++) {
                for (let y = 0; y < mh; y++) {
                    let acc = grow ? 0 : 255;
                    const y0 = Math.max(0, y - rad);
                    const y1 = Math.min(mh - 1, y + rad);
                    for (let ny = y0; ny <= y1; ny++) {
                        const a = tmp[ny * mw + x];
                        if (grow ? (a > acc) : (a < acc))
                            acc = a;
                    }
                    if (acc > 0) {
                        const oi = (y * mw + x) * 4;
                        od[oi] = 255;
                        od[oi + 1] = 0;
                        od[oi + 2] = 0;
                        od[oi + 3] = acc;
                    }
                }
            }
            sCtx.putImageData(outImg, 0, 0);
            rctx.globalAlpha = alpha;
            rctx.drawImage(sCvs, 0, 0);
        };
        if (!baseMaskLayer || baseMaskLayer.visible) {
            morphDrawToRaw(imgStudioMaskBuf, baseMaskLayer ? Math.max(0, Math.min(1, baseMaskLayer.opacity)) : 1.0);
        }
        extraMasks.forEach((ml) => {
            morphDrawToRaw(ml.canvas, Math.max(0, Math.min(1, ml.opacity)));
        });
        rctx.filter = 'none';
        rctx.restore();
        octx.save();
        octx.drawImage(rawMask, 0, 0);
        octx.globalAlpha = 1.0;
        octx.globalCompositeOperation = 'source-in';
        octx.fillStyle = 'rgba(244, 63, 94, ' + imgStudioMaskOpacity.toFixed(2) + ')';
        octx.fillRect(0, 0, overlay.width, overlay.height);
        octx.restore();
        // Crisp outline around mask edges so AI/harmonize masks stand out visibly on any background.
        if (overlay.width > 2 && overlay.height > 2) {
            if (!imgStudioMaskRingScratch)
                imgStudioMaskRingScratch = document.createElement('canvas');
            if (imgStudioMaskRingScratch.width !== overlay.width || imgStudioMaskRingScratch.height !== overlay.height) {
                imgStudioMaskRingScratch.width = overlay.width;
                imgStudioMaskRingScratch.height = overlay.height;
            }
            const ring = imgStudioMaskRingScratch;
            const gctx = ring.getContext('2d');
            if (gctx) {
                gctx.save();
                gctx.setTransform(1, 0, 0, 1, 0, 0);
                gctx.globalCompositeOperation = 'source-over';
                gctx.globalAlpha = 1.0;
                gctx.clearRect(0, 0, ring.width, ring.height);
                gctx.drawImage(rawMask, -2, 0);
                gctx.drawImage(rawMask, 2, 0);
                gctx.drawImage(rawMask, 0, -2);
                gctx.drawImage(rawMask, 0, 2);
                gctx.globalCompositeOperation = 'destination-out';
                gctx.drawImage(rawMask, 0, 0);
                gctx.globalCompositeOperation = 'source-in';
                gctx.fillStyle = 'rgba(255, 228, 230, 0.95)';
                gctx.fillRect(0, 0, ring.width, ring.height);
                gctx.restore();
                octx.save();
                octx.drawImage(ring, 0, 0);
                octx.restore();
            }
        }
    }
    imgStudioUpdateMaskBadge();
    imgStudioUpdateCtaLabel();
}
function imgStudioRenderMaskOverlay(immediate) {
    if (immediate || typeof requestAnimationFrame !== 'function') {
        if (imgStudioMaskOverlayRaf && typeof cancelAnimationFrame === 'function') {
            cancelAnimationFrame(imgStudioMaskOverlayRaf);
            imgStudioMaskOverlayRaf = 0;
        }
        imgStudioRenderMaskOverlayNow();
        return;
    }
    if (imgStudioMaskOverlayRaf)
        return;
    imgStudioMaskOverlayRaf = requestAnimationFrame(() => {
        imgStudioMaskOverlayRaf = 0;
        imgStudioRenderMaskOverlayNow();
    });
}
function imgStudioSyncCanvasDimsUI() {
    const canvas = document.getElementById('img_canvas');
    const stage = document.getElementById('img_canvas_stage');
    const layersPreview = document.getElementById('img_layers_preview');
    const shapeOverlay = document.getElementById('img_shape_overlay');
    const maskOverlay = document.getElementById('img_mask_canvas');
    const zonesOverlay = document.getElementById('img_zones_overlay');
    const chip = document.getElementById('img_canvas_dims_chip');
    if (!canvas)
        return;
    [layersPreview, shapeOverlay, maskOverlay, zonesOverlay].forEach((ov) => {
        if (ov && (ov.width !== canvas.width || ov.height !== canvas.height)) {
            ov.width = canvas.width;
            ov.height = canvas.height;
        }
    });
    if (chip)
        chip.textContent = canvas.width + '×' + canvas.height;
    if (stage) {
        stage.style.aspectRatio = canvas.width + ' / ' + canvas.height;
        stage.classList.remove('zoom-50', 'zoom-100');
        if (imgStudioCanvasZoom === '50') {
            stage.classList.add('zoom-50');
            stage.style.width = Math.round(canvas.width * 0.5) + 'px';
            stage.style.maxWidth = 'none';
            stage.style.maxHeight = 'none';
        }
        else if (imgStudioCanvasZoom === '100') {
            stage.classList.add('zoom-100');
            stage.style.width = canvas.width + 'px';
            stage.style.maxWidth = 'none';
            stage.style.maxHeight = 'none';
        }
        else {
            stage.style.width = 'auto';
            stage.style.height = 'auto';
            stage.style.maxWidth = '100%';
            stage.style.maxHeight = '70vh';
        }
    }
    imgStudioApplyViewTransform();
    imgStudioCompositeLayersPreview();
    imgStudioRenderZonesOverlay();
}
function cropOrScaleCanvas(src, w, h, cropRect) {
    const out = document.createElement('canvas');
    out.width = w;
    out.height = h;
    const octx = out.getContext('2d');
    if (octx && src && src.width > 0 && src.height > 0) {
        if (cropRect && Number(cropRect.w) > 0 && Number(cropRect.h) > 0) {
            const sx = Math.max(0, Math.round(Number(cropRect.x || 0) * src.width));
            const sy = Math.max(0, Math.round(Number(cropRect.y || 0) * src.height));
            const sw = Math.max(1, Math.min(src.width - sx, Math.round(Number(cropRect.w) * src.width)));
            const sh = Math.max(1, Math.min(src.height - sy, Math.round(Number(cropRect.h) * src.height)));
            octx.drawImage(src, sx, sy, sw, sh, 0, 0, w, h);
        }
        else {
            octx.drawImage(src, 0, 0, w, h);
        }
    }
    return out;
}
function imgStudioResizeCanvasBuffers(w, h, cropRect, padOffset, opts) {
    const canvas = document.getElementById('img_canvas');
    if (!canvas)
        return;
    if (!imgStudioMaskBuf) {
        imgStudioMaskBuf = document.createElement('canvas');
        imgStudioMaskCtx = imgStudioMaskBuf.getContext('2d');
    }
    const hasCrop = !!(cropRect && Number(cropRect.w) > 0 && Number(cropRect.h) > 0);
    const hasPad = !!(padOffset && Number.isFinite(Number(padOffset.x)) && Number.isFinite(Number(padOffset.y)));
    const padX = hasPad ? Math.round(Number(padOffset.x)) : 0;
    const padY = hasPad ? Math.round(Number(padOffset.y)) : 0;
    const clearMask = !!(opts && opts.clearMask);
    const padCopy = (src, tw, th, ox, oy) => {
        const tmp = document.createElement('canvas');
        tmp.width = src.width;
        tmp.height = src.height;
        const tctx = tmp.getContext('2d');
        if (tctx)
            tctx.drawImage(src, 0, 0);
        src.width = tw;
        src.height = th;
        const nctx = src.getContext('2d');
        if (nctx) {
            nctx.clearRect(0, 0, tw, th);
            nctx.drawImage(tmp, ox, oy);
        }
    };
    let prevCanvas = null;
    if (canvas.width > 0 && canvas.height > 0) {
        if (hasPad) {
            prevCanvas = document.createElement('canvas');
            prevCanvas.width = canvas.width;
            prevCanvas.height = canvas.height;
            const pctx = prevCanvas.getContext('2d');
            if (pctx)
                pctx.drawImage(canvas, 0, 0);
        }
        else {
            prevCanvas = cropOrScaleCanvas(canvas, w, h, cropRect);
        }
    }
    canvas.width = w;
    canvas.height = h;
    if (clearMask) {
        imgStudioMaskBuf.width = w;
        imgStudioMaskBuf.height = h;
        imgStudioMaskCtx = imgStudioMaskBuf.getContext('2d');
        if (imgStudioMaskCtx) {
            imgStudioMaskCtx.clearRect(0, 0, w, h);
            imgStudioMaskCtx.lineCap = 'round';
            imgStudioMaskCtx.lineJoin = 'round';
        }
    }
    else if (hasPad) {
        padCopy(imgStudioMaskBuf, w, h, padX, padY);
        imgStudioMaskCtx = imgStudioMaskBuf.getContext('2d');
        if (imgStudioMaskCtx) {
            imgStudioMaskCtx.lineCap = 'round';
            imgStudioMaskCtx.lineJoin = 'round';
        }
    }
    else {
        let prevMask = null;
        if (imgStudioMaskBuf.width > 0 && imgStudioMaskBuf.height > 0 && (imgStudioMaskBuf.width !== w || imgStudioMaskBuf.height !== h || hasCrop)) {
            prevMask = cropOrScaleCanvas(imgStudioMaskBuf, w, h, cropRect);
        }
        imgStudioMaskBuf.width = w;
        imgStudioMaskBuf.height = h;
        if (imgStudioMaskCtx) {
            if (prevMask) {
                imgStudioMaskCtx.clearRect(0, 0, w, h);
                imgStudioMaskCtx.drawImage(prevMask, 0, 0, w, h);
            }
            imgStudioMaskCtx.lineCap = 'round';
            imgStudioMaskCtx.lineJoin = 'round';
        }
    }
    const ctx = canvas.getContext('2d');
    if (ctx) {
        if (prevCanvas) {
            ctx.clearRect(0, 0, w, h);
            if (hasPad)
                ctx.drawImage(prevCanvas, padX, padY);
            else
                ctx.drawImage(prevCanvas, 0, 0, w, h);
        }
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
    }
    imgStudioLayers.forEach((l) => {
        if (!l.isBase && !l.isBaseMask && l.canvas && (l.canvas.width !== w || l.canvas.height !== h || hasCrop || hasPad)) {
            if (hasPad) {
                padCopy(l.canvas, w, h, padX, padY);
            }
            else {
                const scaled = cropOrScaleCanvas(l.canvas, w, h, cropRect);
                l.canvas.width = w;
                l.canvas.height = h;
                const nc = l.canvas.getContext('2d');
                if (nc) {
                    nc.clearRect(0, 0, w, h);
                    nc.drawImage(scaled, 0, 0, w, h);
                }
            }
        }
    });
    imgStudioCanvasRev++;
    imgStudioMaskDirty = !clearMask;
    imgStudioSyncCanvasDimsUI();
}
function imgStudioExportMaskB64() {
    const selFallback = () => {
        if (imgStudioSelection && imgStudioSelection.active && imgStudioSelection.maskB64) {
            const raw = String(imgStudioSelection.maskB64);
            return raw.startsWith('data:') ? raw : ('data:image/png;base64,' + raw);
        }
        return '';
    };
    if (!imgStudioMaskBuf || !imgStudioMaskCtx)
        return selFallback();
    const extraMasks = imgStudioLayers.filter((l) => !l.isBaseMask && l.type === 'mask' && l.visible && l.canvas);
    if (imgStudioAutoSelectionApplied && extraMasks.length === 0 && imgStudioSelection && imgStudioSelection.active && imgStudioSelection.maskB64)
        return selFallback();
    const hasBaseMask = imgStudioMaskHasContent();
    if (!hasBaseMask && extraMasks.length === 0)
        return '';
    const w = imgStudioMaskBuf.width;
    const h = imgStudioMaskBuf.height;
    const out = document.createElement('canvas');
    out.width = w;
    out.height = h;
    const ctx = out.getContext('2d');
    if (!ctx)
        return selFallback();
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, w, h);
    const tmp = document.createElement('canvas');
    tmp.width = w;
    tmp.height = h;
    const tctx = tmp.getContext('2d');
    if (!tctx)
        return selFallback();
    const baseMaskLayer = imgStudioLayers.find((l) => l.isBaseMask);
    if (!baseMaskLayer || baseMaskLayer.visible) {
        tctx.save();
        tctx.globalAlpha = Math.max(0, Math.min(1, baseMaskLayer ? baseMaskLayer.opacity : 1));
        tctx.drawImage(imgStudioMaskBuf, 0, 0);
        tctx.restore();
    }
    extraMasks.forEach((ml) => {
        tctx.save();
        tctx.globalAlpha = Math.max(0, Math.min(1, ml.opacity));
        tctx.drawImage(ml.canvas, 0, 0);
        tctx.restore();
    });
    const td = tctx.getImageData(0, 0, w, h).data;
    const outImg = ctx.createImageData(w, h);
    const od = outImg.data;
    let any = false;
    for (let i = 0; i < td.length; i += 4) {
        const a = td[i + 3];
        if (a > 0) {
            if (a > 8)
                any = true;
            od[i] = a;
            od[i + 1] = a;
            od[i + 2] = a;
            od[i + 3] = 255;
        }
        else {
            od[i] = 0;
            od[i + 1] = 0;
            od[i + 2] = 0;
            od[i + 3] = 255;
        }
    }
    if (!any)
        return selFallback();
    ctx.putImageData(outImg, 0, 0);
    return out.toDataURL('image/png');
}
function imgStudioTraceRoundedMaskRect(ctx, x, y, w, h, r) {
    if (typeof ctx.roundRect === 'function') {
        ctx.beginPath();
        ctx.roundRect(x, y, w, h, r);
        return;
    }
    const rad = Math.max(0, Math.min(r, w / 2, h / 2));
    ctx.beginPath();
    ctx.moveTo(x + rad, y);
    ctx.lineTo(x + w - rad, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + rad);
    ctx.lineTo(x + w, y + h - rad);
    ctx.quadraticCurveTo(x + w, y + h, x + w - rad, y + h);
    ctx.lineTo(x + rad, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - rad);
    ctx.lineTo(x, y + rad);
    ctx.quadraticCurveTo(x, y, x + rad, y);
    ctx.closePath();
}
function imgStudioApplyRegionsToMask(regions, opts) {
    const canvas = document.getElementById('img_canvas');
    if (!canvas || !Array.isArray(regions) || regions.length === 0)
        return 0;
    const iw = canvas.width;
    const ih = canvas.height;
    if (!iw || !ih)
        return 0;
    if (!imgStudioMaskBuf) {
        imgStudioMaskBuf = document.createElement('canvas');
        imgStudioMaskCtx = imgStudioMaskBuf.getContext('2d');
    }
    if (imgStudioMaskBuf.width !== iw || imgStudioMaskBuf.height !== ih) {
        imgStudioMaskBuf.width = iw;
        imgStudioMaskBuf.height = ih;
        if (imgStudioMaskCtx) {
            imgStudioMaskCtx.lineCap = 'round';
            imgStudioMaskCtx.lineJoin = 'round';
        }
    }
    if (!imgStudioMaskCtx)
        return 0;
    const o = opts && typeof opts === 'object' ? opts : {};
    const useEllipse = o.shape === 'ellipse';
    const clamp01 = (v) => Math.max(0, Math.min(1, Number(v)));
    imgStudioMaskCtx.clearRect(0, 0, iw, ih);
    let applied = 0;
    regions.forEach((rg) => {
        if (!rg || typeof rg !== 'object')
            return;
        const rx1 = Number(rg.x1);
        const ry1 = Number(rg.y1);
        const rx2 = Number(rg.x2);
        const ry2 = Number(rg.y2);
        if (!Number.isFinite(rx1) || !Number.isFinite(ry1) || !Number.isFinite(rx2) || !Number.isFinite(ry2))
            return;
        const nx1 = clamp01(Math.min(rx1, rx2));
        const ny1 = clamp01(Math.min(ry1, ry2));
        const nx2 = clamp01(Math.max(rx1, rx2));
        const ny2 = clamp01(Math.max(ry1, ry2));
        const rw = (nx2 - nx1) * iw;
        const rh = (ny2 - ny1) * ih;
        if (rw <= 1 || rh <= 1)
            return;
        const x = nx1 * iw;
        const y = ny1 * ih;
        const pad = o.serverFeatherActive
            ? 0
            : (Number.isFinite(Number(o.featherPx))
                ? Math.max(0, Math.min(32, Number(o.featherPx)))
                : Math.min(18, Math.max(4, Math.min(rw, rh) * 0.08)));
        const drawShape = (sx, sy, sw, sh) => {
            if (useEllipse && typeof imgStudioMaskCtx.ellipse === 'function') {
                imgStudioMaskCtx.beginPath();
                imgStudioMaskCtx.ellipse(sx + sw / 2, sy + sh / 2, sw / 2, sh / 2, 0, 0, Math.PI * 2);
            }
            else {
                imgStudioTraceRoundedMaskRect(imgStudioMaskCtx, sx, sy, sw, sh, Math.min(sw, sh) * 0.28);
            }
        };
        imgStudioMaskCtx.save();
        imgStudioMaskCtx.fillStyle = '#ffffff';
        if (pad > 0) {
            for (let step = 3; step >= 1; step--) {
                const ex = pad * (step / 3);
                const px = Math.max(0, x - ex);
                const py = Math.max(0, y - ex);
                const pw = Math.min(iw, x + rw + ex) - px;
                const ph = Math.min(ih, y + rh + ex) - py;
                imgStudioMaskCtx.globalAlpha = 0.24 / step;
                drawShape(px, py, pw, ph);
                imgStudioMaskCtx.fill();
            }
        }
        imgStudioMaskCtx.globalAlpha = 1.0;
        drawShape(x, y, rw, rh);
        imgStudioMaskCtx.fill();
        imgStudioMaskCtx.restore();
        applied++;
    });
    if (applied === 0)
        return 0;
    const baseMaskLayer = imgStudioLayers.find((l) => l.isBaseMask);
    if (baseMaskLayer)
        baseMaskLayer.visible = true;
    imgStudioOutpaintApplied = false;
    imgStudioAutoMaskApplied = true;
    imgStudioSelection = { active: false, coverage: 0, bbox: null, maskB64: '' };
    imgStudioPcSelImg = null;
    imgStudioPcSelImgSrc = '';
    imgStudioAutoSelectionApplied = false;
    imgStudioMaskDirty = true;
    if (typeof imgStudioRenderSelectionOverlay === 'function')
        imgStudioRenderSelectionOverlay();
    imgStudioRenderMaskOverlay();
    imgStudioCanvasExpandedInTxt2Img = true;
    const canvasPanel = document.getElementById('img_canvas_panel');
    if (canvasPanel)
        canvasPanel.classList.remove('img-canvas-collapsed');
    const toggleBtn = document.getElementById('img_canvas_toggle_btn');
    if (toggleBtn)
        toggleBtn.textContent = 'Hide Canvas';
    const tab = document.getElementById('tab-image');
    if (tab && imgStudioWorkflow === 'txt2img')
        tab.classList.add('img-txt2img-canvas-open');
    return applied;
}
function imgStudioSnapshotBytes(snap) {
    if (!snap)
        return 0;
    let total = 0;
    if (snap.base && snap.base.data)
        total += snap.base.data.byteLength;
    if (snap.mask && snap.mask.data)
        total += snap.mask.data.byteLength;
    if (Array.isArray(snap.extraLayers)) {
        snap.extraLayers.forEach((el) => {
            if (el && el.data && el.data.data)
                total += el.data.data.byteLength;
        });
    }
    return total;
}
function imgStudioTrimUndoStack(stack) {
    while (stack.length > IMG_STUDIO_MAX_UNDO)
        stack.shift();
    let bytes = stack.reduce((sum, s) => sum + imgStudioSnapshotBytes(s), 0);
    while (stack.length > 1 && bytes > IMG_STUDIO_MAX_UNDO_BYTES) {
        const dropped = stack.shift();
        bytes -= imgStudioSnapshotBytes(dropped);
    }
}
function imgStudioCaptureCanvasSnapshot() {
    const canvas = document.getElementById('img_canvas');
    if (!canvas)
        return null;
    const ctx = canvas.getContext('2d');
    if (!ctx)
        return null;
    const base = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const mask = imgStudioMaskCtx ? imgStudioMaskCtx.getImageData(0, 0, imgStudioMaskBuf.width, imgStudioMaskBuf.height) : null;
    const extraLayers = imgStudioLayers.filter((l) => !l.isBase && !l.isBaseMask).map((l) => {
        const lc = l.canvas ? l.canvas.getContext('2d') : null;
        return {
            id: l.id,
            shortId: l.shortId || '',
            name: l.name,
            type: l.type,
            kind: l.kind || l.type,
            visible: !!l.visible,
            opacity: l.opacity,
            blend: l.blend,
            clip: !!l.clip,
            styles: Array.isArray(l.styles) ? l.styles.map((s) => (s && typeof s === 'object' ? { ...s } : s)) : [],
            aiGenerated: !!l.aiGenerated,
            maskSummary: l.maskSummary || '',
            transformSummary: l.transformSummary || '',
            colorSummary: l.colorSummary || '',
            layerOp: l.layerOp ? JSON.parse(JSON.stringify(l.layerOp)) : null,
            adjustments: Array.isArray(l.adjustments) ? l.adjustments.map((a) => ({ type: String(a.type || ''), enabled: a.enabled !== false, value: Number(a.value || 0) })) : [],
            hasCanvas: !!l.canvas,
            w: l.canvas ? l.canvas.width : canvas.width,
            h: l.canvas ? l.canvas.height : canvas.height,
            data: (l.canvas && lc) ? lc.getImageData(0, 0, l.canvas.width, l.canvas.height) : null,
        };
    });
    const baseMeta = imgStudioLayers.filter((l) => l.isBase || l.isBaseMask).map((l) => ({
        id: l.id,
        shortId: l.shortId || '',
        visible: !!l.visible,
        opacity: l.opacity,
        blend: l.blend,
        clip: !!l.clip,
        styles: Array.isArray(l.styles) ? l.styles.map((s) => (s && typeof s === 'object' ? { ...s } : s)) : [],
    }));
    const layerOrder = imgStudioLayers.map((l) => l.id);
    const selSnap = imgStudioSelection ? {
        active: !!imgStudioSelection.active,
        coverage: Number(imgStudioSelection.coverage || 0),
        bbox: Array.isArray(imgStudioSelection.bbox) ? imgStudioSelection.bbox.slice() : null,
        maskB64: String(imgStudioSelection.maskB64 || ''),
    } : { active: false, coverage: 0, bbox: null, maskB64: '' };
    return {
        w: canvas.width,
        h: canvas.height,
        base: base,
        mask: mask,
        baseMeta: baseMeta,
        extraLayers: extraLayers,
        layerOrder: layerOrder,
        selection: selSnap,
        activeLayerId: imgStudioActiveLayerId,
        outpaint: imgStudioOutpaintApplied,
        autoMaskApplied: !!imgStudioAutoMaskApplied,
        autoSelectionApplied: !!imgStudioAutoSelectionApplied,
        sourceAlphaMask: imgStudioSourceAlphaMask ? imgStudioSourceAlphaMask.slice() : null,
        sourceAlphaW: imgStudioSourceAlphaW || 0,
        sourceAlphaH: imgStudioSourceAlphaH || 0,
    };
}
function imgStudioRestoreCanvasSnapshot(snap) {
    const canvas = document.getElementById('img_canvas');
    if (!canvas || !snap)
        return;
    if (snap.w && snap.h && (canvas.width !== snap.w || canvas.height !== snap.h)) {
        imgStudioResizeCanvasBuffers(snap.w, snap.h);
    }
    if (snap.w && snap.h) {
        const wEl = document.getElementById('img_width');
        const hEl = document.getElementById('img_height');
        if (wEl)
            wEl.value = String(snap.w);
        if (hEl)
            hEl.value = String(snap.h);
        if (typeof imgStudioSyncArPills === 'function')
            imgStudioSyncArPills();
    }
    const ctx = canvas.getContext('2d');
    if (ctx && snap.base)
        ctx.putImageData(snap.base, 0, 0);
    if (imgStudioMaskCtx && snap.mask) {
        imgStudioMaskCtx.putImageData(snap.mask, 0, 0);
    }
    if (Array.isArray(snap.extraLayers)) {
        const keptBase = imgStudioLayers.filter((l) => l.isBase || l.isBaseMask);
        if (Array.isArray(snap.baseMeta)) {
            snap.baseMeta.forEach((bm) => {
                const target = keptBase.find((l) => l.id === bm.id);
                if (target) {
                    if (bm.shortId) target.shortId = bm.shortId;
                    target.visible = !!bm.visible;
                    target.opacity = bm.opacity;
                    target.blend = bm.blend;
                    target.clip = !!bm.clip;
                    target.styles = Array.isArray(bm.styles) ? bm.styles.map((s) => (s && typeof s === 'object' ? { ...s } : s)) : [];
                }
            });
        }
        const restored = snap.extraLayers.map((el) => {
            let buf = null;
            if (el.hasCanvas !== false && el.data) {
                buf = document.createElement('canvas');
                buf.width = el.w || canvas.width;
                buf.height = el.h || canvas.height;
                const lc = buf.getContext('2d');
                if (lc)
                    lc.putImageData(el.data, 0, 0);
            }
            return {
                id: el.id,
                shortId: el.shortId || '',
                name: el.name,
                type: el.type,
                kind: el.kind || el.type,
                visible: !!el.visible,
                opacity: el.opacity,
                blend: el.blend,
                clip: !!el.clip,
                styles: Array.isArray(el.styles) ? el.styles.map((s) => (s && typeof s === 'object' ? { ...s } : s)) : [],
                aiGenerated: !!el.aiGenerated,
                maskSummary: el.maskSummary || '',
                transformSummary: el.transformSummary || '',
                colorSummary: el.colorSummary || '',
                layerOp: el.layerOp ? JSON.parse(JSON.stringify(el.layerOp)) : null,
                adjustments: Array.isArray(el.adjustments) ? el.adjustments.map((a) => ({ type: String(a.type || ''), enabled: a.enabled !== false, value: Number(a.value || 0) })) : [],
                isBase: false,
                isBaseMask: false,
                canvas: buf,
            };
        });
        if (Array.isArray(snap.layerOrder) && snap.layerOrder.length > 0) {
            const byId = new Map();
            keptBase.forEach((l) => byId.set(l.id, l));
            restored.forEach((l) => byId.set(l.id, l));
            const ordered = [];
            const seen = new Set();
            snap.layerOrder.forEach((id) => {
                if (byId.has(id) && !seen.has(id)) {
                    ordered.push(byId.get(id));
                    seen.add(id);
                }
            });
            keptBase.concat(restored).forEach((l) => {
                if (!seen.has(l.id)) {
                    ordered.push(l);
                    seen.add(l.id);
                }
            });
            imgStudioLayers = ordered;
        }
        else {
            imgStudioLayers = keptBase.concat(restored);
        }
        if (snap.activeLayerId && imgStudioLayers.some((l) => l.id === snap.activeLayerId))
            imgStudioActiveLayerId = snap.activeLayerId;
        else if (!imgStudioLayers.some((l) => l.id === imgStudioActiveLayerId))
            imgStudioActiveLayerId = 'layer_base';
        if (snap.selection && typeof snap.selection === 'object') {
            imgStudioSelection = {
                active: !!snap.selection.active,
                coverage: Number(snap.selection.coverage || 0),
                bbox: Array.isArray(snap.selection.bbox) ? snap.selection.bbox.slice() : null,
                maskB64: String(snap.selection.maskB64 || ''),
            };
            if (typeof imgStudioRenderSelectionOverlay === 'function')
                imgStudioRenderSelectionOverlay();
        }
        imgStudioRenderLayersList();
    }
    imgStudioCanvasRev++;
    imgStudioMaskDirty = true;
    imgStudioOutpaintApplied = !!snap.outpaint;
    imgStudioAutoMaskApplied = !!snap.autoMaskApplied;
    imgStudioAutoSelectionApplied = !!snap.autoSelectionApplied;
    imgStudioSourceAlphaMask = snap.sourceAlphaMask ? snap.sourceAlphaMask.slice() : null;
    imgStudioSourceAlphaW = snap.sourceAlphaW || 0;
    imgStudioSourceAlphaH = snap.sourceAlphaH || 0;
    imgStudioCompositeLayersPreview();
    imgStudioRenderMaskOverlay();
}
function imgStudioSyncUndoButtons() {
    ['img_canvas_undo', 'img_undo_btn'].forEach((id) => {
        const b = document.getElementById(id);
        if (b)
            b.disabled = imgStudioUndoStack.length === 0;
    });
    ['img_canvas_redo', 'img_redo_btn'].forEach((id) => {
        const b = document.getElementById(id);
        if (b)
            b.disabled = imgStudioRedoStack.length === 0;
    });
}
function imgStudioPerformUndo() {
    if (imgStudioUndoStack.length === 0)
        return false;
    const cur = imgStudioCaptureCanvasSnapshot();
    if (cur) {
        imgStudioRedoStack.push(cur);
        imgStudioTrimUndoStack(imgStudioRedoStack);
    }
    const prev = imgStudioUndoStack.pop();
    imgStudioRestoreCanvasSnapshot(prev);
    imgStudioSyncUndoButtons();
    return true;
}
function imgStudioPerformRedo() {
    if (imgStudioRedoStack.length === 0)
        return false;
    const cur = imgStudioCaptureCanvasSnapshot();
    if (cur) {
        imgStudioUndoStack.push(cur);
        imgStudioTrimUndoStack(imgStudioUndoStack);
    }
    const next = imgStudioRedoStack.pop();
    imgStudioRestoreCanvasSnapshot(next);
    imgStudioSyncUndoButtons();
    return true;
}
function imgStudioPushUndo(opts) {
    const snap = imgStudioCaptureCanvasSnapshot();
    if (!snap)
        return;
    imgStudioUndoStack.push(snap);
    imgStudioTrimUndoStack(imgStudioUndoStack);
    imgStudioRedoStack = [];
    const fromAgent = !!(imgStudioAgentApplyingAction || (opts && (opts.fromAgent || opts.fromAiEdit)));
    if (!fromAgent)
        imgStudioUserEditedSinceAgent = true;
    imgStudioSyncUndoButtons();
}
function imgStudioLoadDataUrlOntoCanvas(dataUrl, opts) {
    const canvas = document.getElementById('img_canvas');
    if (!canvas || !dataUrl) {
        if (opts && typeof opts.onError === 'function')
            opts.onError('canvas or image data unavailable');
        return;
    }
    const loadSeq = ++imgStudioCanvasLoadSeq;
    const im = new Image();
    im.onerror = () => {
        if (loadSeq !== imgStudioCanvasLoadSeq) {
            if (opts && typeof opts.onError === 'function')
                opts.onError('image load superseded');
            return;
        }
        imgStudioSetStatus('failed to load image onto canvas', undefined, true);
        if (opts && typeof opts.onError === 'function')
            opts.onError('failed to load image onto canvas');
    };
    im.onload = () => {
        if (loadSeq !== imgStudioCanvasLoadSeq) {
            if (opts && typeof opts.onError === 'function')
                opts.onError('image load superseded');
            return;
        }
        if (!(opts && opts.skipUndo))
            imgStudioPushUndo();
        const maxSide = 1536;
        let nw = im.naturalWidth || im.width || 512;
        let nh = im.naturalHeight || im.height || 512;
        if (Math.max(nw, nh) > maxSide) {
            const sc = maxSide / Math.max(nw, nh);
            nw = Math.max(64, Math.round(nw * sc));
            nh = Math.max(64, Math.round(nh * sc));
        }
        imgStudioResizeCanvasBuffers(nw, nh, opts && opts.cropRect ? opts.cropRect : null);
        if (opts && opts.exactDims === true) {
            const wEl = document.getElementById('img_width');
            const hEl = document.getElementById('img_height');
            if (wEl)
                wEl.value = String(nw);
            if (hEl)
                hEl.value = String(nh);
            if (typeof imgStudioSyncArPills === 'function')
                imgStudioSyncArPills();
        }
        else {
            const shouldSyncDims = (opts && opts.syncDims === true) || (!(opts && (opts.preserveAiEditChat || opts.preserveDims)) && !imgStudioUserEditedDims);
            if (shouldSyncDims && typeof imgStudioMatchCanvasSize === 'function') {
                imgStudioMatchCanvasSize({ silent: true, markEdited: false });
            }
        }
        if (imgStudioWorkflow === 'txt2img' && !imgStudioCanvasExpandedInTxt2Img) {
            imgStudioCanvasExpandedInTxt2Img = true;
            imgStudioSetWorkflow(imgStudioWorkflow);
        }
        // Capture transparent alpha map before white composite
        const probe = document.createElement('canvas');
        probe.width = nw;
        probe.height = nh;
        const pctx = probe.getContext('2d');
        if (pctx) {
            pctx.drawImage(im, 0, 0, nw, nh);
            const px = pctx.getImageData(0, 0, nw, nh).data;
            let hasAlpha = false;
            for (let i = 3; i < px.length; i += 4) {
                if (px[i] < 245) {
                    hasAlpha = true;
                    break;
                }
            }
            if (hasAlpha) {
                imgStudioSourceAlphaMask = new Uint8Array(nw * nh);
                imgStudioSourceAlphaW = nw;
                imgStudioSourceAlphaH = nh;
                for (let i = 0; i < nw * nh; i++) {
                    imgStudioSourceAlphaMask[i] = px[i * 4 + 3] < 245 ? 255 : 0;
                }
            }
            else {
                imgStudioSourceAlphaMask = null;
                imgStudioSourceAlphaW = 0;
                imgStudioSourceAlphaH = 0;
            }
        }
        const ctx = canvas.getContext('2d');
        if (ctx) {
            ctx.clearRect(0, 0, nw, nh);
            ctx.drawImage(im, 0, 0, nw, nh);
        }
        imgStudioOutpaintApplied = false;
        imgStudioAutoMaskApplied = false;
        imgStudioCanvasRev++;
        imgStudioMaskDirty = true;
        if (imgStudioMaskCtx) {
            if (!(opts && opts.preserveMask))
                imgStudioMaskCtx.clearRect(0, 0, nw, nh);
            imgStudioRenderMaskOverlay();
        }
        imgStudioUpdateCompareView();
        if (!(opts && opts.preserveAiEditChat)) {
            if (typeof imgStudioResetAiEditChat === 'function')
                imgStudioResetAiEditChat();
            if (typeof imgStudioAgentState === 'object' && imgStudioAgentState)
                imgStudioAgentState.originalImageB64 = '';
        }
        if (opts && typeof opts.onLoaded === 'function')
            opts.onLoaded(nw, nh);
    };
    im.src = dataUrl;
}
function imgStudioCollectCns(overrideImgB64, origImgB64) {
    const activeInfo = imgStudioActiveModelInfo();
    const out = [];
    imgStudioCnUnits.forEach((u) => {
        if (!u.enabled || !u.model)
            return;
        const cnObj = imgStudioCnByName(u.model);
        const cnArch = cnObj ? imgStudioNormArch(cnObj.arch, cnObj.name) : imgStudioNormArch('', u.model);
        if (imgStudioCnIsCompat(cnArch, activeInfo.arch) === 'incompatible')
            return;
        const srcMode = imgStudioNormCnSource(u.source);
        let unitImg = '';
        if (srcMode === 'custom')
            unitImg = u.image_b64 || origImgB64 || overrideImgB64 || imgStudioCanvasB64();
        else if (srcMode === 'original')
            unitImg = origImgB64 || imgStudioCanvasB64();
        else if (srcMode === 'latest')
            unitImg = overrideImgB64 || imgStudioLastOutputUri || imgStudioCanvasB64();
        else if (srcMode !== 'auto') {
            const refKey = imgStudioSanitizeRefName(srcMode);
            const refEntry = (refKey && typeof imgStudioGetNamedRefsMap === 'function') ? imgStudioGetNamedRefsMap()[refKey] : null;
            unitImg = (refEntry && (refEntry.uri || refEntry.fullUri)) || u.image_b64 || origImgB64 || overrideImgB64 || imgStudioCanvasB64();
        }
        else
            unitImg = u.image_b64 || overrideImgB64 || imgStudioCanvasB64();
        if (!unitImg)
            return;
        const lo = Math.round(u.preprocessor_low);
        const hi = Math.round(u.preprocessor_high);
        out.push({
            model: u.model,
            enabled: true,
            preprocessor: u.preprocessor || 'none',
            weight: Number(u.weight),
            guidance_start: Number(u.guidance_start),
            guidance_end: Number(u.guidance_end),
            control_mode: imgStudioNormCnControlMode(u.control_mode),
            resize_mode: u.resize_mode || 'crop',
            source: srcMode,
            preprocessor_low: lo,
            preprocessor_high: hi,
            threshold: Math.round(Number.isFinite(u.threshold) ? Math.max(0, Math.min(255, u.threshold)) : 128),
            low_thresh: Number((lo / 255).toFixed(4)),
            high_thresh: Number((hi / 255).toFixed(4)),
            pixel_perfect: !!u.pixel_perfect,
            image_b64: unitImg,
        });
    });
    return out;
}
function imgStudioActiveControlNetsPayload() {
    return imgStudioCnUnits
        .filter((u) => u && u.enabled && u.model)
        .map((u) => ({
            model: u.model,
            preprocessor: u.preprocessor || 'none',
            weight: Number(u.weight),
            source: imgStudioNormCnSource(u.source),
        }));
}
function imgStudioFormatBytes(n) {
    const v = Number(n);
    if (!Number.isFinite(v) || v < 0)
        return '-';
    if (v >= 1073741824)
        return (v / 1073741824).toFixed(2) + ' GiB';
    if (v >= 1048576)
        return (v / 1048576).toFixed(2) + ' MiB';
    if (v >= 1024)
        return (v / 1024).toFixed(1) + ' KiB';
    return Math.round(v) + ' B';
}
function imgStudioSetMgmtError(msg) {
    const elErr = document.getElementById('img_mgmt_error');
    if (!elErr)
        return;
    if (msg && String(msg).length > 0) {
        elErr.textContent = String(msg);
        elErr.style.display = 'block';
    }
    else {
        elErr.textContent = '';
        elErr.style.display = 'none';
    }
}
function imgStudioSetMgmtStatus(msg) {
    const elSt = document.getElementById('img_mgmt_status');
    if (!elSt)
        return;
    if (msg && String(msg).length > 0) {
        elSt.textContent = String(msg);
        elSt.style.display = 'block';
    }
    else {
        elSt.textContent = '';
        elSt.style.display = 'none';
    }
}
function imgStudioAddLoraRowWithName(name) {
    imgStudioAddLoraRow(name);
    const drawer = document.getElementById('img_drawer_lora');
    if (drawer)
        drawer.open = true;
}
function imgStudioAddCnRowWithName(name) {
    const unit = imgStudioAddCnUnit({ model: name });
    const card = document.querySelector('#img_cn_rows [data-unit-id="' + unit.id + '"]');
    if (card && typeof card.scrollIntoView === 'function') {
        card.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
}
function imgStudioInsertEmbeddingTrigger(trigger) {
    const p = document.getElementById('img_prompt');
    if (p && trigger) {
        p.value = (p.value ? p.value.trimEnd() + ' ' : '') + '<' + trigger + '>';
        imgStudioRefreshPromptMeta();
        p.focus();
    }
}
function imgStudioMkBtn(label, cls, onClick) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = cls;
    b.textContent = label;
    b.addEventListener('click', onClick);
    return b;
}
function imgStudioMkTd(text, cls) {
    const td = document.createElement('td');
    if (cls)
        td.className = cls;
    if (text !== undefined)
        td.textContent = String(text);
    return td;
}
async function imgStudioDeleteAsset(kind, name) {
    if (!name)
        return;
    if (typeof window !== 'undefined' && typeof window.confirm === 'function') {
        if (!window.confirm('Delete ' + kind + ' "' + name + '" from disk?'))
            return;
    }
    imgStudioSetMgmtError('');
    imgStudioSetMgmtStatus('deleting ' + kind + ' ' + name + '...');
    try {
        const url = '/v1/image/assets?kind=' + encodeURIComponent(kind) + '&name=' + encodeURIComponent(name);
        const r = await reqJson(url, 'DELETE');
        await imgStudioLoadCatalogs();
        const extra = r && r.unloaded_active ? ' (unloaded active model first)' : '';
        imgStudioSetMgmtStatus('deleted ' + kind + ' ' + (r && r.name ? r.name : name) + extra);
        imgStudioShowMeta({ action: 'delete_asset', result: r });
    }
    catch (e) {
        const msg = e && e.message ? e.message : String(e);
        imgStudioSetMgmtStatus('');
        imgStudioSetMgmtError(msg);
        imgStudioShowMeta({ action: 'delete_asset', kind: kind, name: name, error: msg });
    }
}
async function imgStudioLoadModelByName(name) {
    if (!name)
        return;
    const loadBtn = document.getElementById('img_load_btn');
    const unloadBtn = document.getElementById('img_unload_btn');
    if (loadBtn)
        loadBtn.disabled = true;
    if (unloadBtn)
        unloadBtn.disabled = true;
    imgStudioSetMgmtError('');
    imgStudioShowError('');
    imgStudioLoadingResidency = true;
    imgStudioUpdateTopBarAndCaps();
    imgStudioSetStatus('loading...', 'Loading...', false);
    try {
        const r = await reqJson('/v1/image/models/load', 'POST', JSON.stringify({ model: name }));
        imgStudioLoadingResidency = false;
        const activeName = (r && (r.active_model || r.name)) ? String(r.active_model || r.name) : name;
        const activeArch = (r && r.arch) ? String(r.arch) : '';
        if (imgStudioAssets && typeof imgStudioAssets === 'object') {
            imgStudioAssets.active_model = activeName;
            if (activeArch)
                imgStudioAssets.active_arch = activeArch;
            if (Array.isArray(imgStudioAssets.models)) {
                imgStudioAssets.models.forEach((m) => {
                    if (m)
                        m.loaded = (m.name === activeName);
                });
            }
        }
        imgStudioUpdateTopBarAndCaps();
        await imgStudioLoadCatalogs();
        imgStudioSetStatus('loaded (reused ' + (r.reused_components || 0) + ')', activeName + (activeArch ? (' (' + activeArch + ')') : ''), false);
        imgStudioSetMgmtStatus('loaded ' + activeName);
        imgStudioShowMeta({ action: 'load', status: r });
    }
    catch (e) {
        imgStudioLoadingResidency = false;
        imgStudioUpdateTopBarAndCaps();
        const msg = e && e.message ? e.message : String(e);
        imgStudioSetStatus('load err', undefined, true);
        imgStudioShowError(msg);
        imgStudioSetMgmtError(msg);
        imgStudioShowMeta({ action: 'load', model: name, error: msg });
    }
    finally {
        if (loadBtn)
            loadBtn.disabled = false;
        if (unloadBtn)
            unloadBtn.disabled = false;
    }
}
async function imgStudioUnloadModelByName(name) {
    const loadBtn = document.getElementById('img_load_btn');
    const unloadBtn = document.getElementById('img_unload_btn');
    if (loadBtn)
        loadBtn.disabled = true;
    if (unloadBtn)
        unloadBtn.disabled = true;
    imgStudioSetMgmtError('');
    imgStudioShowError('');
    try {
        const body = name ? JSON.stringify({ model: name }) : '{}';
        const r = await reqJson('/v1/image/models/unload', 'POST', body);
        if (imgStudioAssets && typeof imgStudioAssets === 'object') {
            imgStudioAssets.active_model = '';
            imgStudioAssets.active_arch = '';
            if (Array.isArray(imgStudioAssets.models)) {
                imgStudioAssets.models.forEach((m) => {
                    if (m)
                        m.loaded = false;
                });
            }
        }
        imgStudioUpdateTopBarAndCaps();
        await imgStudioLoadCatalogs();
        imgStudioSetStatus('unloaded', 'Unloaded', false);
        imgStudioSetMgmtStatus('unloaded ' + (name || 'active model'));
        imgStudioShowMeta({ action: 'unload', status: r });
    }
    catch (e) {
        const msg = e && e.message ? e.message : String(e);
        imgStudioSetStatus('unload err', undefined, true);
        imgStudioShowError(msg);
        imgStudioSetMgmtError(msg);
        imgStudioShowMeta({ action: 'unload', model: name, error: msg });
    }
    finally {
        if (loadBtn)
            loadBtn.disabled = false;
        if (unloadBtn)
            unloadBtn.disabled = false;
    }
}
function imgStudioRenderAssetsTable() {
    const thead = document.getElementById('img_mgmt_thead');
    const tbody = document.getElementById('img_mgmt_tbody');
    if (!thead || !tbody)
        return;
    const setCount = (id, n) => { const c = document.getElementById(id); if (c)
        c.textContent = String(n); };
    setCount('img_cnt_model', (imgStudioAssets.models || []).length);
    setCount('img_cnt_lora', (imgStudioAssets.loras || []).length);
    setCount('img_cnt_embedding', (imgStudioAssets.embeddings || []).length);
    setCount('img_cnt_controlnet', (imgStudioAssets.controlnets || []).length);
    const diskEl = document.getElementById('img_mgmt_disk');
    if (diskEl)
        diskEl.textContent = 'Free disk: ' + imgStudioFormatBytes(imgStudioAssets.free_disk_bytes || 0);
    const vramEl = document.getElementById('img_mgmt_vram');
    if (vramEl) {
        vramEl.textContent = 'VRAM: ' + imgStudioFormatBytes(imgStudioAssets.resident_bytes || 0) + ' / ' + imgStudioFormatBytes(imgStudioAssets.budget_bytes || 0);
    }
    document.querySelectorAll('[data-asset-tab]').forEach((btn) => {
        if (btn.getAttribute('data-asset-tab') === imgStudioAssetTab)
            btn.classList.add('primary');
        else
            btn.classList.remove('primary');
    });
    thead.innerHTML = '';
    tbody.innerHTML = '';
    const hdrRow = document.createElement('tr');
    const cols = imgStudioAssetTab === 'model'
        ? ['Name', 'Arch', 'Size', 'Status', 'Actions']
        : imgStudioAssetTab === 'controlnet'
            ? ['Name', 'Arch', 'Size', 'Status', 'Actions']
            : imgStudioAssetTab === 'embedding'
                ? ['Trigger', 'Name', 'Size', 'Tokens', 'Actions']
                : ['Name', 'Size', 'Status', 'Actions'];
    cols.forEach((c) => {
        const th = document.createElement('th');
        th.textContent = c;
        th.style.textAlign = 'left';
        hdrRow.appendChild(th);
    });
    thead.appendChild(hdrRow);
    const addEmpty = (msg) => {
        const tr = document.createElement('tr');
        const td = imgStudioMkTd(msg, 'meta');
        td.colSpan = cols.length;
        td.style.padding = '12px 6px';
        tr.appendChild(td);
        tbody.appendChild(tr);
    };
    if (imgStudioAssetTab === 'model') {
        const rows = imgStudioAssets.models || [];
        if (rows.length === 0) {
            addEmpty('No models installed.');
            return;
        }
        rows.forEach((m) => {
            const tr = document.createElement('tr');
            tr.appendChild(imgStudioMkTd(m.name));
            const archTd = document.createElement('td');
            archTd.appendChild(imgStudioMkArchPill(m.arch, m.name));
            tr.appendChild(archTd);
            tr.appendChild(imgStudioMkTd(imgStudioFormatBytes(m.size_bytes), 'mono'));
            const stTd = document.createElement('td');
            const badge = document.createElement('span');
            badge.className = 'pill ' + (m.loaded ? 'status-online' : 'img-studio-badge-unloaded');
            badge.textContent = m.loaded ? 'Loaded' : 'Idle';
            stTd.appendChild(badge);
            tr.appendChild(stTd);
            const act = document.createElement('td');
            act.style.cssText = 'display:flex; gap:6px; flex-wrap:wrap;';
            if (m.loaded) {
                act.appendChild(imgStudioMkBtn('Unload', 'sm', () => imgStudioUnloadModelByName(m.name)));
            }
            else {
                act.appendChild(imgStudioMkBtn('Load', 'sm primary', () => imgStudioLoadModelByName(m.name)));
            }
            act.appendChild(imgStudioMkBtn('Delete', 'sm', () => imgStudioDeleteAsset('model', m.name)));
            tr.appendChild(act);
            tbody.appendChild(tr);
        });
    }
    else if (imgStudioAssetTab === 'lora') {
        const rows = imgStudioAssets.loras || [];
        if (rows.length === 0) {
            addEmpty('No LoRAs installed.');
            return;
        }
        rows.forEach((l) => {
            const tr = document.createElement('tr');
            tr.appendChild(imgStudioMkTd(l.name));
            tr.appendChild(imgStudioMkTd(imgStudioFormatBytes(l.size_bytes), 'mono'));
            const stTd = document.createElement('td');
            const badge = document.createElement('span');
            badge.className = 'pill ' + (l.cached ? 'status-online' : 'img-studio-badge-unloaded');
            badge.textContent = l.cached ? 'Cached' : 'Disk';
            stTd.appendChild(badge);
            tr.appendChild(stTd);
            const act = document.createElement('td');
            act.style.cssText = 'display:flex; gap:6px; flex-wrap:wrap;';
            act.appendChild(imgStudioMkBtn('Add to Run', 'sm primary', () => imgStudioAddLoraRowWithName(l.name)));
            act.appendChild(imgStudioMkBtn('Delete', 'sm', () => imgStudioDeleteAsset('lora', l.name)));
            tr.appendChild(act);
            tbody.appendChild(tr);
        });
    }
    else if (imgStudioAssetTab === 'embedding') {
        const rows = imgStudioAssets.embeddings || [];
        if (rows.length === 0) {
            addEmpty('No embeddings installed.');
            return;
        }
        rows.forEach((e) => {
            const trig = e.trigger || e.name || '';
            const tr = document.createElement('tr');
            tr.appendChild(imgStudioMkTd('<' + trig + '>', 'mono'));
            tr.appendChild(imgStudioMkTd(e.name));
            tr.appendChild(imgStudioMkTd(imgStudioFormatBytes(e.size_bytes), 'mono'));
            tr.appendChild(imgStudioMkTd(e.num_tokens || 0, 'mono'));
            const act = document.createElement('td');
            act.style.cssText = 'display:flex; gap:6px; flex-wrap:wrap;';
            act.appendChild(imgStudioMkBtn('Insert Trigger', 'sm primary', () => imgStudioInsertEmbeddingTrigger(trig)));
            act.appendChild(imgStudioMkBtn('Delete', 'sm', () => imgStudioDeleteAsset('embedding', e.name)));
            tr.appendChild(act);
            tbody.appendChild(tr);
        });
    }
    else {
        const rows = imgStudioAssets.controlnets || [];
        if (rows.length === 0) {
            addEmpty('No ControlNets installed.');
            return;
        }
        rows.forEach((c) => {
            const tr = document.createElement('tr');
            tr.appendChild(imgStudioMkTd(c.name));
            const archTd = document.createElement('td');
            archTd.appendChild(imgStudioMkArchPill(c.arch));
            tr.appendChild(archTd);
            tr.appendChild(imgStudioMkTd(imgStudioFormatBytes(c.size_bytes), 'mono'));
            const stTd = document.createElement('td');
            const badge = document.createElement('span');
            badge.className = 'pill ' + (c.cached ? 'status-online' : 'img-studio-badge-unloaded');
            badge.textContent = c.cached ? 'Cached' : 'Disk';
            stTd.appendChild(badge);
            tr.appendChild(stTd);
            const act = document.createElement('td');
            act.style.cssText = 'display:flex; gap:6px; flex-wrap:wrap;';
            act.appendChild(imgStudioMkBtn('Add to Run', 'sm primary', () => imgStudioAddCnRowWithName(c.name)));
            act.appendChild(imgStudioMkBtn('Delete', 'sm', () => imgStudioDeleteAsset('controlnet', c.name)));
            tr.appendChild(act);
            tbody.appendChild(tr);
        });
    }
}
async function imgStudioUploadChunked(kind, file) {
    if (!file) {
        imgStudioSetMgmtError('Select or drop a file to upload.');
        return;
    }
    if (file.size <= 0) {
        imgStudioSetMgmtError('Selected file is empty (0 bytes).');
        return;
    }
    const lowerName = String(file.name || '').toLowerCase();
    const okExt = lowerName.endsWith('.safetensors') || lowerName.endsWith('.pt') || lowerName.endsWith('.bin') || lowerName.endsWith('.json');
    if (!okExt) {
        imgStudioSetMgmtError('Disallowed file extension for "' + file.name + '". Allowed: .safetensors, .pt, .bin, .json');
        return;
    }
    const chunkSize = 4 * 1024 * 1024;
    const totalBytes = file.size;
    const progWrap = document.getElementById('img_upload_progress_wrap');
    const progBar = document.getElementById('img_upload_progress_bar');
    const progTxt = document.getElementById('img_upload_progress_txt');
    const cancelBtn = document.getElementById('img_upload_cancel_btn');
    const startBtn = document.getElementById('img_upload_start_btn');
    const ctrl = new AbortController();
    const uploadId = (window.crypto && window.crypto.getRandomValues)
        ? Array.from(window.crypto.getRandomValues(new Uint8Array(12))).map((b) => b.toString(16).padStart(2, '0')).join('')
        : (Date.now().toString(16) + Math.floor(Math.random() * 0xffffffff).toString(16));
    imgStudioUploadAbort = ctrl;
    imgStudioUploadCancelMeta = { kind: kind, filename: file.name, uploadId: uploadId };
    imgStudioSetMgmtError('');
    imgStudioSetMgmtStatus('uploading ' + file.name + '...');
    if (progWrap)
        progWrap.style.display = 'block';
    if (progBar)
        progBar.style.width = '0%';
    if (progTxt)
        progTxt.textContent = '0% (0 / ' + imgStudioFormatBytes(totalBytes) + ')';
    if (cancelBtn)
        cancelBtn.style.display = 'inline-block';
    if (startBtn)
        startBtn.disabled = true;
    const tStart = performance.now();
    try {
        let offset = 0;
        let lastResp = null;
        while (offset < totalBytes) {
            const end = Math.min(offset + chunkSize, totalBytes);
            const isLast = end >= totalBytes ? 1 : 0;
            const slice = file.slice(offset, end);
            const url = '/v1/image/assets/upload?kind=' + encodeURIComponent(kind)
                + '&filename=' + encodeURIComponent(file.name)
                + '&upload_id=' + encodeURIComponent(uploadId)
                + '&offset=' + offset
                + '&total_bytes=' + totalBytes
                + '&is_last=' + isLast;
            const headers = { 'Content-Type': 'application/octet-stream', 'X-Upload-Id': uploadId };
            const k = apiKey();
            if (k.length > 0)
                headers['Authorization'] = 'Bearer ' + k;
            const r = await fetch(url, { method: 'POST', headers: headers, body: slice, signal: ctrl.signal });
            const txt = await r.text();
            if (!r.ok) {
                let detail = txt;
                try {
                    const j = JSON.parse(txt);
                    if (j && j.error && typeof j.error.message === 'string') {
                        detail = (j.error.code ? '[' + j.error.code + '] ' : '') + j.error.message;
                    }
                }
                catch (_e) { }
                throw new Error(url + ' -> HTTP ' + r.status + ': ' + detail);
            }
            lastResp = JSON.parse(txt);
            offset = end;
            const elapsedSec = Math.max((performance.now() - tStart) / 1000.0, 0.001);
            const mbps = (offset / 1048576.0) / elapsedSec;
            const pct = Math.min(100, Math.round((offset / totalBytes) * 100));
            if (progBar)
                progBar.style.width = pct + '%';
            if (progTxt)
                progTxt.textContent = pct + '% (' + imgStudioFormatBytes(offset) + ' / ' + imgStudioFormatBytes(totalBytes) + ', ' + mbps.toFixed(2) + ' MB/s)';
        }
        imgStudioDroppedFile = null;
        const fInput = document.getElementById('img_upload_file');
        if (fInput)
            fInput.value = '';
        await imgStudioLoadCatalogs();
        const archSuffix = lastResp && lastResp.arch ? ' [' + lastResp.arch + ']' : '';
        imgStudioSetMgmtStatus('uploaded ' + file.name + archSuffix + ' (' + imgStudioFormatBytes(totalBytes) + ')');
        imgStudioShowMeta({ action: 'upload_asset', result: lastResp });
    }
    catch (e) {
        if (e && e.name === 'AbortError') {
            if (imgStudioUploadCancelMeta) {
                const cm = imgStudioUploadCancelMeta;
                const cancelUrl = '/v1/image/assets/upload?kind=' + encodeURIComponent(cm.kind)
                    + '&filename=' + encodeURIComponent(cm.filename)
                    + '&upload_id=' + encodeURIComponent(cm.uploadId);
                const cHdr = { 'X-Upload-Id': cm.uploadId };
                const ck = apiKey();
                if (ck.length > 0)
                    cHdr['Authorization'] = 'Bearer ' + ck;
                fetch(cancelUrl, { method: 'DELETE', headers: cHdr }).catch(() => { });
            }
            imgStudioSetMgmtStatus('upload cancelled');
            imgStudioSetMgmtError('Upload cancelled by user.');
        }
        else {
            const msg = e && e.message ? e.message : String(e);
            imgStudioSetMgmtStatus('');
            imgStudioSetMgmtError(msg);
            imgStudioShowMeta({ action: 'upload_asset', kind: kind, filename: file.name, error: msg });
        }
    }
    finally {
        imgStudioUploadAbort = null;
        imgStudioUploadCancelMeta = null;
        if (cancelBtn)
            cancelBtn.style.display = 'none';
        if (startBtn)
            startBtn.disabled = false;
    }
}
async function imgStudioLoadCatalogs() {
    const seq = ++imgStudioCatalogSeq;
    try {
        const [aRes, pRes] = await Promise.all([
            reqJson('/v1/image/assets', 'GET'),
            reqJson('/v1/image/preprocessors', 'GET'),
        ]);
        if (seq !== imgStudioCatalogSeq)
            return;
        const modelSel = document.getElementById('img_model');
        const prevVal = modelSel ? String(modelSel.value || '') : '';
        imgStudioAssets = aRes || { models: [], loras: [], embeddings: [], controlnets: [], active_model: '', active_arch: '', resident_bytes: 0, budget_bytes: 0, free_disk_bytes: 0, dirs: {} };
        const models = ((imgStudioAssets.models) ? imgStudioAssets.models : []).map((m) => ({
            ...m,
            label: imgStudioFormatModelLabel(m),
        }));
        const loadedModel = (imgStudioAssets.active_model && String(imgStudioAssets.active_model).trim())
            || (((models.find((m) => m && m.loaded) || {}).name) || '');
        imgStudioFillSelect('img_model', models, '(no models)', 'name', 'label');
        if (modelSel && models.length > 0) {
            const hasPrev = !!prevVal && models.some((m) => m && m.name === prevVal);
            const hasLoaded = !!loadedModel && models.some((m) => m && m.name === loadedModel);
            let nextVal = prevVal;
            if (!imgStudioInitialPresetDone || !prevVal || !hasPrev) {
                nextVal = hasLoaded ? loadedModel : models[0].name;
            }
            const changed = nextVal !== prevVal;
            modelSel.value = nextVal;
            if (!imgStudioInitialPresetDone || changed) {
                const selOpt = modelSel.selectedOptions && modelSel.selectedOptions[0];
                const found = models.find((m) => m.name === modelSel.value);
                const arch = (selOpt && selOpt.dataset && selOpt.dataset.arch) || (found && found.arch) || '';
                applyImgStudioPreset(modelSel.value, arch, false);
                imgStudioInitialPresetDone = true;
                const infoNow = imgStudioActiveModelInfo();
                if (typeof imgStudioReconcileCnUnitsForArch === 'function')
                    imgStudioReconcileCnUnitsForArch(infoNow.arch);
            }
        }
        imgStudioLoras = (imgStudioAssets.loras) ? imgStudioAssets.loras : [];
        imgStudioSyncRowSelects('img_lora_rows', 'lora-name', imgStudioLoras, '(no LoRAs)');
        imgStudioUpdateLoraCount();
        const embs = ((imgStudioAssets.embeddings) ? imgStudioAssets.embeddings : []).map((e) => ({
            ...e,
            value: e.trigger || e.name || '',
        }));
        imgStudioFillSelect('img_emb_select', embs, '(none)', 'value', 'name');
        imgStudioRenderEmbeddingPills();
        imgStudioCns = (imgStudioAssets.controlnets) ? imgStudioAssets.controlnets : [];
        const preps = (pRes && pRes.preprocessors) ? pRes.preprocessors : [];
        if (preps.length > 0) {
            imgStudioPreprocessorsList = preps.map((p) => p.name).filter(Boolean);
            const nextMeta = {};
            preps.forEach((p) => {
                if (!p || !p.name)
                    return;
                const k = String(p.name).trim().toLowerCase();
                nextMeta[k] = {
                    needs_neural_weights: !!p.needs_neural_weights,
                    ready: p.ready === true ? true : (p.ready === false ? false : undefined),
                };
            });
            imgStudioPreprocessorsMeta = nextMeta;
            const prepsLabeled = preps.map((p) => ({
                ...p,
                label: imgStudioPreprocDisplayLabel(p.name),
            }));
            imgStudioFillSelect('img_preproc', prepsLabeled, 'none', 'name', 'label');
        }
        imgStudioRenderCnUnits();
        imgStudioRenderAssetsTable();
        imgStudioUpdateTopBarAndCaps();
        const active = (imgStudioAssets.active_model) ? imgStudioAssets.active_model + ' (' + (imgStudioAssets.active_arch || '') + ')' : 'Unloaded';
        imgStudioSetStatus('ready', active, false);
    }
    catch (e) {
        const msg = e && e.message ? e.message : String(e);
        imgStudioSetStatus('image engine inactive', 'inactive', true);
        imgStudioSetMgmtError(msg);
        imgStudioShowMeta({ error: msg, action: 'catalogs' });
    }
}
function imgStudioBuildPayload(isEdit, opts) {
    const val = (id, fb) => { const e = document.getElementById(id); return e ? e.value : fb; };
    const chk = (id) => { const e = document.getElementById(id); return !!(e && e.checked); };
    const overrideImgB64 = (opts && typeof opts.imageOverrideB64 === 'string' && opts.imageOverrideB64)
        ? opts.imageOverrideB64
        : '';
    const originalImgB64 = (opts && typeof opts.originalImageB64 === 'string' && opts.originalImageB64)
        ? opts.originalImageB64
        : '';
    const info = imgStudioActiveModelInfo();
    const rec = imgStudioRecommendedForModel(info.name, info.rawArch || info.arch);
    const w = imgStudioIntOr(val('img_width', String(rec.width)), rec.width);
    const h = imgStudioIntOr(val('img_height', String(rec.height)), rec.height);
    const steps = imgStudioIntOr(val('img_steps', '8'), 8);
    const cfg = imgStudioNumOr(val('img_cfg', '1.0'), 1.0);
    const fmt = val('img_format', 'png');
    const loras = imgStudioCollectLoras();
    const controlnets = imgStudioCollectCns(overrideImgB64, originalImgB64);
    const payload = {
        model: val('img_model', ''),
        prompt: val('img_prompt', ''),
        negative_prompt: val('img_neg_prompt', ''),
        width: w,
        height: h,
        steps: steps,
        cfg_scale: cfg,
        sampler: val('img_sampler', 'euler'),
        scheduler: val('img_scheduler', 'flow_match_turbo'),
        seed: imgStudioIntOr(val('img_seed', '-1'), -1),
        output_format: fmt,
        background: (info.supports_rgba && fmt !== 'jpeg' && chk('img_transparent')) ? 'transparent' : 'opaque',
        response_format: 'b64_json',
        clip_skip: imgStudioIntOr(val('img_clip_skip', '0'), 0),
        rescale_phi: imgStudioNumOr(val('img_rescale_phi', '0'), 0),
        guidance_mode: val('img_guidance_mode', 'cfg'),
        cache_mode: val('img_cache_mode', 'none'),
        attn_backend: val('img_attn_backend', 'fa2'),
        loras: loras,
        controlnets: controlnets,
    };
    const t2iName = val('img_t2i_adapter', '').trim();
    if (t2iName) {
        payload.t2i_adapters = [{ name: t2iName, scale: imgStudioNumOr(val('img_t2i_scale', '1.0'), 1.0) }];
    }
    const ipName = val('img_ip_adapter', '').trim();
    if (ipName) {
        payload.ip_adapters = [{ name: ipName, scale: imgStudioNumOr(val('img_ip_scale', '1.0'), 1.0) }];
    }
    const clName = val('img_control_lora', '').trim();
    if (clName) {
        payload.control_lora = [{ name: clName, scale: imgStudioNumOr(val('img_clora_scale', '1.0'), 1.0) }];
    }
    const varStrength = imgStudioNumOr(val('img_var_strength', '0'), 0);
    if (varStrength > 0) {
        payload.variation_seed = imgStudioIntOr(val('img_var_seed', '-1'), -1);
        payload.variation_strength = varStrength;
    }
    const mimicScale = imgStudioNumOr(val('img_mimic_scale', '0'), 0);
    if (mimicScale > 0) {
        payload.mimic_scale = mimicScale;
        payload.percentile = imgStudioNumOr(val('img_clamp_percentile', '0.99'), 0.99);
    }
    if (chk('img_spec_enable')) {
        payload.spectral_balance = {
            b1: imgStudioNumOr(val('img_spec_b1', '1.2'), 1.2),
            b2: imgStudioNumOr(val('img_spec_b2', '1.4'), 1.4),
            s1: imgStudioNumOr(val('img_spec_s1', '0.9'), 0.9),
            s2: imgStudioNumOr(val('img_spec_s2', '0.2'), 0.2),
        };
    }
    if (isEdit) {
        payload.strength = imgStudioNumOr(val('img_edit_strength', '0.75'), 0.75);
        payload.resize_mode = val('img_edit_resize_mode', 'pad') || 'pad';
    }
    if (isEdit && typeof imgStudioExtraRefsPayload === 'function') {
        const refImgs = imgStudioExtraRefsPayload();
        if (refImgs.length > 0)
            payload.reference_images_b64 = refImgs;
    }
    if (isEdit && chk('img_soft_blend'))
        payload.soft_blend = true;
    const blurContrast = imgStudioNumOr(val('img_blur_contrast_scale', '0'), 0);
    if (blurContrast > 0)
        payload.blur_contrast_scale = blurContrast;
    const tomeRatio = imgStudioNumOr(val('img_token_merge_ratio', '0'), 0);
    if (tomeRatio > 0)
        payload.token_merge_ratio = tomeRatio;
    const colorMatch = val('img_color_match', 'none');
    if (colorMatch && colorMatch !== 'none')
        payload.color_match = colorMatch;
    if (isEdit && chk('img_tiled_enable')) {
        payload.tiled_upscale = {
            scale: imgStudioNumOr(val('img_tiled_scale', '2.0'), 2.0),
            tile_size: imgStudioIntOr(val('img_tiled_tile_size', '768'), 768),
            overlap: imgStudioIntOr(val('img_tiled_overlap', '96'), 96),
            denoise: imgStudioNumOr(val('img_tiled_denoise', '0.35'), 0.35),
        };
    }
    if (imgStudioZones.length > 0) {
        payload.regional_zones = imgStudioZones.map((z) => ({
            x1: Number(z.x1.toFixed(4)),
            y1: Number(z.y1.toFixed(4)),
            x2: Number(z.x2.toFixed(4)),
            y2: Number(z.y2.toFixed(4)),
            prompt: z.prompt || '',
            weight: imgStudioNumOr(z.weight, 1.0),
            feather: imgStudioNumOr(z.feather, 0.05),
        }));
    }
    if (chk('img_stage_enable')) {
        const sc = imgStudioNumOr(val('img_stage_scale', '1.5'), 1.5);
        const editStrength = imgStudioNumOr(val('img_edit_strength', '0.75'), 0.75);
        payload.stages = [
            { kind: isEdit ? 'img2img' : 'txt2img', width: w, height: h, steps: steps, cfg_scale: cfg, denoise: isEdit ? editStrength : 1.0, sampler: payload.sampler, scheduler: payload.scheduler, upscale_factor: 1.0 },
            { kind: val('img_stage_kind', 'hires_refine'), width: Math.round(w * sc / 16) * 16, height: Math.round(h * sc / 16) * 16, steps: imgStudioIntOr(val('img_stage_steps', '6'), 6), cfg_scale: cfg, denoise: imgStudioNumOr(val('img_stage_denoise', '0.45'), 0.45), sampler: payload.sampler, scheduler: payload.scheduler, upscale_factor: sc },
        ];
    }
    return payload;
}
function imgStudioSafeMime(raw, fallback) {
    const m = String(raw || '').trim().toLowerCase();
    if (m === 'image/x-ms-bmp')
        return 'image/bmp';
    return (m === 'image/png' || m === 'image/jpeg' || m === 'image/webp' || m === 'image/bmp') ? m : fallback;
}
function imgStudioSafeFmt(raw) {
    const f = String(raw || '').trim().toLowerCase();
    return (f === 'png' || f === 'jpg' || f === 'jpeg' || f === 'webp') ? f : 'png';
}
function imgStudioSyncOutputButtons() {
    const hasOut = !!imgStudioLastOutputUri;
    const sendBtn = document.getElementById('img_out_send_canvas_btn');
    const cnBtn = document.getElementById('img_out_use_cn_btn');
    const seedBtn = document.getElementById('img_out_copy_seed_btn');
    const paramsBtn = document.getElementById('img_out_copy_params_btn');
    const lastSeedBtn = document.getElementById('img_seed_last_btn');
    const useOutCanvasBtn = document.getElementById('img_canvas_use_out_btn');
    const upscaleBtn = document.getElementById('img_out_upscale_btn');
    const refineBtn = document.getElementById('img_out_refine_btn');
    const ppRunBtn = document.getElementById('img_pp_run_btn');
    const favBtn = document.getElementById('img_gallery_fav_btn');
    const tagsInput = document.getElementById('img_gallery_tags_input');
    const abBtn = document.getElementById('img_gallery_ab_btn');
    const zipBtn = document.getElementById('img_gallery_zip_btn');
    if (sendBtn)
        sendBtn.disabled = !hasOut;
    if (cnBtn)
        cnBtn.disabled = !hasOut;
    if (upscaleBtn)
        upscaleBtn.disabled = !hasOut || imgStudioGenerating;
    if (refineBtn)
        refineBtn.disabled = !hasOut || imgStudioGenerating;
    if (ppRunBtn)
        ppRunBtn.disabled = !hasOut || imgStudioGenerating;
    if (favBtn) {
        const sel = imgStudioSelectedGalleryIdx >= 0 ? imgStudioGallery[imgStudioSelectedGalleryIdx] : null;
        favBtn.disabled = !sel;
        favBtn.textContent = (sel && sel.favorite) ? '★' : '☆';
    }
    if (tagsInput) {
        const sel = imgStudioSelectedGalleryIdx >= 0 ? imgStudioGallery[imgStudioSelectedGalleryIdx] : null;
        tagsInput.disabled = !sel;
        if (document.activeElement !== tagsInput)
            tagsInput.value = (sel && Array.isArray(sel.tags)) ? sel.tags.join(', ') : '';
    }
    if (abBtn)
        abBtn.disabled = imgStudioGallery.length < 2;
    if (zipBtn)
        zipBtn.disabled = imgStudioGallery.length === 0;
    if (seedBtn)
        seedBtn.disabled = imgStudioLastSeed === null;
    if (paramsBtn)
        paramsBtn.disabled = !imgStudioLastParams;
    if (lastSeedBtn)
        lastSeedBtn.disabled = imgStudioLastSeed === null;
    if (useOutCanvasBtn)
        useOutCanvasBtn.disabled = !hasOut;
}
function imgStudioUpdateCompareView() {
    const outImg = document.getElementById('img_output');
    const wrap = document.getElementById('img_compare_wrap');
    const cmpBefore = document.getElementById('img_compare_before');
    const cmpAfter = document.getElementById('img_compare_after');
    const tagBefore = document.getElementById('img_compare_tag_before');
    const handle = document.getElementById('img_compare_handle');
    if (!wrap || !outImg)
        return;
    if (!imgStudioLastOutputUri || imgStudioCompareMode === 'off') {
        wrap.classList.remove('active');
        outImg.style.display = imgStudioLastOutputUri ? 'block' : 'none';
        return;
    }
    let beforeSrc = '';
    let label = 'Before';
    if (imgStudioCompareMode === 'canvas') {
        beforeSrc = imgStudioCanvasB64();
        label = 'Canvas';
    }
    else if (imgStudioCompareMode === 'control') {
        const cnWithMap = imgStudioCnUnits.find((u) => u.enabled && u.preview_b64);
        if (cnWithMap) {
            beforeSrc = 'data:' + imgStudioSafeMime(cnWithMap.preview_mime, 'image/png') + ';base64,' + cnWithMap.preview_b64;
            label = 'Map (' + cnWithMap.preprocessor + ')';
        }
        else {
            const pv = document.getElementById('img_control_preview');
            const pvSrc = pv ? pv.getAttribute('src') : '';
            if (pv && pvSrc && pv.style.display !== 'none') {
                beforeSrc = pvSrc;
                label = 'Control Map';
            }
        }
    }
    if (!beforeSrc) {
        wrap.classList.remove('active');
        outImg.style.display = 'block';
        return;
    }
    if (cmpBefore)
        cmpBefore.src = beforeSrc;
    if (cmpAfter)
        cmpAfter.src = imgStudioLastOutputUri;
    if (tagBefore)
        tagBefore.textContent = label;
    wrap.style.setProperty('--split', imgStudioCompareSplit + '%');
    if (handle)
        handle.setAttribute('aria-valuenow', String(Math.round(imgStudioCompareSplit)));
    outImg.style.display = 'none';
    wrap.classList.add('active');
}
function imgStudioDisplayEntry(entry) {
    if (!entry)
        return;
    imgStudioLastOutputUri = entry.uri;
    imgStudioLastOutputB64 = entry.b64;
    imgStudioLastOutputMime = entry.mime;
    imgStudioLastSeed = entry.seed;
    imgStudioLastParams = entry.params;
    const outImg = document.getElementById('img_output');
    const empty = document.getElementById('img_output_empty');
    const dl = document.getElementById('img_download_link');
    const dimsMeta = document.getElementById('img_out_dims_meta');
    const meta = document.getElementById('img_meta_out');
    if (outImg) {
        outImg.src = entry.uri;
        outImg.style.display = 'block';
    }
    if (empty)
        empty.style.display = 'none';
    if (dl) {
        dl.href = entry.uri;
        dl.download = 'esv_' + (entry.seed !== null && entry.seed !== undefined ? entry.seed : 0) + '.' + entry.fmt;
        dl.style.display = 'inline-block';
    }
    if (dimsMeta) {
        const parts = [];
        if (entry.meta && entry.meta.width && entry.meta.height)
            parts.push(entry.meta.width + '×' + entry.meta.height);
        if (entry.meta && entry.meta.duration_ms !== undefined)
            parts.push((entry.meta.duration_ms / 1000).toFixed(2) + 's');
        if (entry.seed !== null && entry.seed !== undefined)
            parts.push('seed ' + entry.seed);
        dimsMeta.textContent = parts.length > 0 ? parts.join(' · ') : '—';
    }
    if (meta)
        meta.textContent = JSON.stringify(entry.meta, null, 2);
    imgStudioUpdateCompareView();
    imgStudioSyncOutputButtons();
}
function imgStudioRenderGallery() {
    const strip = document.getElementById('img_gallery_strip');
    const countEl = document.getElementById('img_gallery_count');
    const clrBtn = document.getElementById('img_gallery_clear_btn');
    const q = String(imgStudioGallerySearch || '').trim().toLowerCase();
    const visibleItems = imgStudioGallery.map((entry, idx) => ({ entry: entry, idx: idx })).filter(({ entry }) => {
        if (imgStudioGalleryFavOnly && !entry.favorite)
            return false;
        if (!q)
            return true;
        const hay = [
            entry.meta && entry.meta.model || '',
            entry.params && entry.params.prompt || '',
            entry.seed !== null && entry.seed !== undefined ? String(entry.seed) : '',
            Array.isArray(entry.tags) ? entry.tags.join(' ') : '',
        ].join(' ').toLowerCase();
        return hay.includes(q);
    });
    if (countEl)
        countEl.textContent = (q || imgStudioGalleryFavOnly ? (visibleItems.length + '/') : '') + imgStudioGallery.length + ' / ' + IMG_STUDIO_MAX_GALLERY;
    if (clrBtn)
        clrBtn.disabled = imgStudioGallery.length === 0;
    if (!strip)
        return;
    strip.innerHTML = '';
    if (visibleItems.length === 0) {
        const span = document.createElement('span');
        span.className = 'meta';
        span.style.gridColumn = '1 / -1';
        span.textContent = imgStudioGallery.length === 0
            ? (imgStudioGalleryPersist ? 'Session memory pin enabled (in-memory only, clears on reload).' : 'Stateless RAM-only history — clears on page reload.')
            : 'No gallery items match the current filter.';
        strip.appendChild(span);
        return;
    }
    visibleItems.forEach(({ entry, idx }) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'img-studio-gallery-item' + (idx === imgStudioSelectedGalleryIdx ? ' active' : '');
        const tagTxt = Array.isArray(entry.tags) && entry.tags.length > 0 ? (' [' + entry.tags.join(', ') + ']') : '';
        btn.title = (entry.meta && entry.meta.model ? entry.meta.model + ' · ' : '') + 'seed ' + (entry.seed !== null ? entry.seed : '?') + tagTxt;
        const im = document.createElement('img');
        im.src = entry.uri;
        im.alt = 'Session image ' + (idx + 1);
        btn.appendChild(im);
        if (entry.favorite) {
            const st = document.createElement('span');
            st.className = 'img-studio-gallery-star';
            st.textContent = '★';
            btn.appendChild(st);
        }
        btn.addEventListener('click', () => {
            imgStudioSelectedGalleryIdx = idx;
            imgStudioDisplayEntry(entry);
            imgStudioRenderGallery();
        });
        strip.appendChild(btn);
    });
}
function imgStudioRenderResult(res, fmt, reqParams) {
    const item0 = (res && res.data && res.data.length > 0) ? res.data[0] : null;
    const outW = (item0 && Number.isFinite(Number(item0.width)) && Number(item0.width) > 0) ? Number(item0.width) : ((res && Number.isFinite(Number(res.width)) && Number(res.width) > 0) ? Number(res.width) : (reqParams ? reqParams.width : undefined));
    const outH = (item0 && Number.isFinite(Number(item0.height)) && Number(item0.height) > 0) ? Number(item0.height) : ((res && Number.isFinite(Number(res.height)) && Number(res.height) > 0) ? Number(res.height) : (reqParams ? reqParams.height : undefined));
    const metaObj = {
        model: res ? res.model : undefined,
        arch: res ? res.arch : undefined,
        seed: res ? res.seed : undefined,
        steps: res ? res.steps_completed : undefined,
        width: outW,
        height: outH,
        duration_ms: res ? res.duration_ms : undefined,
        stateless: res ? res.stateless : true,
    };
    if (res && res.data && res.data.length > 0) {
        const item = res.data[0];
        const safeFmt = imgStudioSafeFmt(fmt);
        const fallbackMime = safeFmt === 'jpg' ? 'image/jpeg' : ('image/' + safeFmt);
        const mime = imgStudioSafeMime(item.mime_type, fallbackMime);
        const uri = 'data:' + mime + ';base64,' + item.b64_json;
        const seedVal = (item.seed !== undefined && item.seed !== null) ? item.seed : (res.seed !== undefined ? res.seed : null);
        if (seedVal !== null)
            metaObj.seed = seedVal;
        const safeParams = reqParams ? { ...reqParams } : null;
        if (safeParams) {
            delete safeParams.image_b64;
            delete safeParams.mask_b64;
            if (Array.isArray(safeParams.controlnets)) {
                safeParams.controlnets = safeParams.controlnets.map((c) => {
                    const copy = { ...c };
                    copy.image_b64 = copy.image_b64 ? '<omitted>' : '';
                    return copy;
                });
            }
        }
        const entry = {
            id: Date.now() + '_' + Math.random().toString(36).slice(2, 8),
            uri: uri,
            b64: item.b64_json,
            mime: mime,
            fmt: safeFmt,
            seed: seedVal,
            meta: metaObj,
            params: safeParams,
            favorite: false,
            tags: [],
            created_at: Date.now(),
        };
        imgStudioGallery.unshift(entry);
        if (imgStudioGallery.length > IMG_STUDIO_MAX_GALLERY)
            imgStudioGallery.length = IMG_STUDIO_MAX_GALLERY;
        if (imgStudioGalleryPersist)
            imgStudioIdbSaveEntry(entry);
        imgStudioSelectedGalleryIdx = 0;
        imgStudioDisplayEntry(entry);
        imgStudioRenderGallery();
        imgStudioRenderCnUnits();
    }
    else {
        imgStudioShowMeta(metaObj);
    }
}
function imgStudioCopyText(txt, statusLabel) {
    if (!txt)
        return;
    if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
        navigator.clipboard.writeText(txt).then(() => {
            imgStudioSetStatus(statusLabel || 'copied', undefined, false);
        }).catch(() => {
            imgStudioSetStatus('copy failed', undefined, true);
        });
    }
    else {
        imgStudioSetStatus('clipboard unavailable', undefined, true);
    }
}
function imgStudioOpenLightbox() {
    const lb = document.getElementById('img_lightbox');
    const lbImg = document.getElementById('img_lightbox_img');
    const lbMeta = document.getElementById('img_lightbox_meta');
    if (!lb || !lbImg || !imgStudioLastOutputUri)
        return;
    lbImg.src = imgStudioLastOutputUri;
    if (lbMeta) {
        const parts = [];
        if (imgStudioLastParams && imgStudioLastParams.model)
            parts.push(imgStudioLastParams.model);
        if (imgStudioLastParams && imgStudioLastParams.width && imgStudioLastParams.height)
            parts.push(imgStudioLastParams.width + '×' + imgStudioLastParams.height);
        if (imgStudioLastSeed !== null)
            parts.push('seed ' + imgStudioLastSeed);
        lbMeta.textContent = parts.join(' · ');
    }
    imgStudioOpenModal(lb, 'open', document.getElementById('img_lightbox_close'), imgStudioCloseLightbox);
}
function imgStudioCloseLightbox() {
    const lb = document.getElementById('img_lightbox');
    imgStudioCloseModal(lb, 'open');
}
function imgStudioSetBusy(busy, label) {
    imgStudioGenerating = !!busy;
    const genBtn = document.getElementById('img_gen_btn');
    const editBtn = document.getElementById('img_edit_btn');
    const loading = document.getElementById('img_out_loading');
    const loadingTxt = document.getElementById('img_out_loading_txt');
    const livePv = document.getElementById('img_live_preview');
    if (genBtn)
        genBtn.disabled = !!busy;
    if (editBtn)
        editBtn.disabled = !!busy;
    const aiEditBtn = document.getElementById('img_ai_edit_run_btn');
    if (aiEditBtn)
        aiEditBtn.disabled = !!busy;
    if (loading) {
        loading.classList.toggle('active', !!busy);
        if (!busy)
            loading.classList.remove('has-preview');
    }
    if (!busy && livePv) {
        livePv.classList.remove('active');
        livePv.removeAttribute('src');
    }
    if (loadingTxt && label)
        loadingTxt.textContent = label;
    imgStudioSyncOutputButtons();
}
// ---------- Prompt Productivity & Assist ----------
function imgStudioExpandWildcards(text, seedVal) {
    let s = String(text || '');
    let state = (imgStudioIntOr(seedVal, 0) >>> 0) || 1;
    const nextRand = () => {
        state = (state + 0x6D2B79F5) >>> 0;
        let t = Math.imul(state ^ (state >>> 15), 1 | state);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    const re = /\{([^{}]+)\}/;
    let guard = 0;
    while (re.test(s) && guard < 32) {
        s = s.replace(re, (_m, inner) => {
            const opts = String(inner).split('|');
            if (opts.length <= 1)
                return opts[0] || '';
            const idx = Math.floor(nextRand() * opts.length);
            return opts[idx] !== undefined ? opts[idx] : opts[0];
        });
        guard++;
    }
    return s;
}
function imgStudioAdjustEmphasis(ta, delta) {
    if (!ta)
        return;
    const val = ta.value;
    let start = ta.selectionStart;
    let end = ta.selectionEnd;
    if (start === end) {
        let l = start;
        let r = end;
        while (l > 0 && !/[\s,]/.test(val[l - 1]))
            l--;
        while (r < val.length && !/[\s,]/.test(val[r]))
            r++;
        start = l;
        end = r;
    }
    const sel = val.slice(start, end);
    if (!sel.trim())
        return;
    const trimmed = sel.trim();
    const lead = sel.slice(0, sel.indexOf(trimmed));
    const trail = sel.slice(sel.indexOf(trimmed) + trimmed.length);
    let replacement = '';
    const m = trimmed.match(/^\((.+):([0-9]+(?:\.[0-9]+)?)\)$/);
    if (m) {
        const inner = m[1];
        const nextW = Math.round((parseFloat(m[2]) + delta) * 10) / 10;
        const clamped = Math.max(0.1, Math.min(2.0, nextW));
        replacement = Math.abs(clamped - 1.0) < 0.001 ? inner : ('(' + inner + ':' + clamped.toFixed(1) + ')');
    }
    else {
        const nextW = Math.round((1.0 + delta) * 10) / 10;
        replacement = '(' + trimmed + ':' + Math.max(0.1, Math.min(2.0, nextW)).toFixed(1) + ')';
    }
    ta.value = val.slice(0, start) + lead + replacement + trail + val.slice(end);
    const ns = start + lead.length;
    ta.selectionStart = ns;
    ta.selectionEnd = ns + replacement.length;
}
async function imgStudioCheckPromptAssistStatus() {
    const chip = document.getElementById('img_assist_status_chip');
    try {
        const st = await reqJson('/v1/image/prompt-assist/status', 'GET');
        imgStudioAssistStatus = {
            configured: !!(st && st.configured),
            model: (st && st.model) ? String(st.model) : '',
            supports_vision: !!(st && st.supports_vision),
        };
    }
    catch (_e) {
        imgStudioAssistStatus = { configured: false, model: '', supports_vision: false };
    }
    if (chip) {
        if (imgStudioAssistStatus.configured) {
            chip.className = 'img-studio-assist-chip online';
            chip.textContent = 'Assistant: ' + (imgStudioAssistStatus.model || 'ready') + (imgStudioAssistStatus.supports_vision ? ' · vision' : '');
        }
        else {
            chip.className = 'img-studio-assist-chip';
            chip.textContent = 'Assistant: unconfigured';
        }
    }
}
function imgStudioRenderAssistVariations(variations) {
    const box = document.getElementById('img_assist_variations');
    if (!box)
        return;
    box.innerHTML = '';
    if (!Array.isArray(variations) || variations.length === 0) {
        box.style.display = 'none';
        return;
    }
    variations.slice(0, 3).forEach((v, idx) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'img-studio-var-chip';
        btn.textContent = 'Var ' + (idx + 1) + ': ' + String(v);
        btn.addEventListener('click', () => {
            const ta = document.getElementById('img_prompt');
            if (ta) {
                imgStudioAssistPrevPrompt = ta.value;
                ta.value = String(v);
                imgStudioRefreshPromptMeta();
                const uBtn = document.getElementById('img_assist_undo_btn');
                if (uBtn)
                    uBtn.style.display = 'inline-flex';
            }
            box.style.display = 'none';
            imgStudioSetStatus('applied variation #' + (idx + 1), undefined, false);
        });
        box.appendChild(btn);
    });
    box.style.display = 'flex';
}
function imgStudioApplyEditPlan() {
    const plan = imgStudioAssistLastPlan;
    if (!plan)
        return;
    const setNum = (id, rangeId, val) => {
        const el = document.getElementById(id);
        if (el && Number.isFinite(Number(val))) {
            el.value = String(val);
            if (rangeId)
                imgStudioSyncSliderPair(rangeId, id, true);
        }
    };
    if (plan.prompt) {
        const ta = document.getElementById('img_prompt');
        if (ta) {
            imgStudioAssistPrevPrompt = ta.value;
            ta.value = String(plan.prompt);
            imgStudioRefreshPromptMeta();
            const uBtn = document.getElementById('img_assist_undo_btn');
            if (uBtn)
                uBtn.style.display = 'inline-flex';
        }
    }
    if (plan.negative_prompt && !imgStudioUserEditedNegPrompt) {
        const nta = document.getElementById('img_neg_prompt');
        if (nta)
            nta.value = String(plan.negative_prompt);
    }
    const info = imgStudioActiveModelInfo();
    const rec = imgStudioRecommendedForModel(info.name, info.rawArch || info.arch);
    const sp = plan.suggested_params && typeof plan.suggested_params === 'object' ? plan.suggested_params : {};
    if (sp.strength !== undefined && !imgStudioUserEditedStrength) {
        setNum('img_edit_strength', 'img_strength_range', sp.strength);
    }
    let appliedCfg = sp.cfg_scale;
    let appliedSteps = sp.steps;
    if (rec.is_distilled && info.arch === 'qwen_image_21') {
        if (!imgStudioUserEditedCfg)
            appliedCfg = 1.0;
    }
    else if (!rec.is_distilled && (info.arch === 'sd15' || info.arch === 'sdxl')) {
        if (appliedCfg === undefined || appliedCfg === null || !Number.isFinite(Number(appliedCfg)) || Number(appliedCfg) < 3.0)
            appliedCfg = rec.cfg_scale;
        if (appliedSteps === undefined || appliedSteps === null || !Number.isFinite(Number(appliedSteps)) || Number(appliedSteps) < 12)
            appliedSteps = rec.steps;
    }
    if (!imgStudioUserEditedCfg && appliedCfg !== undefined && appliedCfg !== null && Number.isFinite(Number(appliedCfg)))
        setNum('img_cfg', 'img_cfg_range', appliedCfg);
    if (!imgStudioUserEditedSteps && appliedSteps !== undefined && appliedSteps !== null && Number.isFinite(Number(appliedSteps)))
        setNum('img_steps', 'img_steps_range', appliedSteps);
    let appliedClipSkip = null;
    if (!imgStudioUserEditedClipSkip && rec.supports_clip_skip && sp.clip_skip !== undefined && sp.clip_skip !== null && Number.isFinite(Number(sp.clip_skip))) {
        const clipEl = document.getElementById('img_clip_skip');
        if (clipEl) {
            const clampedClip = Math.max(0, Math.min(12, Math.round(Number(sp.clip_skip))));
            clipEl.value = String(clampedClip);
            appliedClipSkip = clampedClip;
        }
    }
    if (typeof imgStudioUpdateSchedulerOptions === 'function')
        imgStudioUpdateSchedulerOptions();
    const validScheds = Array.isArray(rec.valid_schedulers)
        ? rec.valid_schedulers.map((x) => String(x).trim().toLowerCase())
        : [];
    const selectMatchOpt = (selId, rawVal, allowDisabled, allowedVals) => {
        const sel = document.getElementById(selId);
        if (!sel || !rawVal)
            return false;
        const rawLow = String(rawVal).trim().toLowerCase();
        const target = rawLow.replace(/[\s-]+/g, '_');
        const hit = Array.from(sel.options).find((o) => {
            if (!allowDisabled && o.disabled)
                return false;
            const ov = String(o.value || '').trim().toLowerCase();
            if (Array.isArray(allowedVals) && allowedVals.length > 0 && !allowedVals.includes(ov))
                return false;
            return ov === target || ov === rawLow;
        });
        if (hit) {
            sel.value = hit.value;
            return true;
        }
        return false;
    };
    const normGuidanceMode = (raw) => {
        const k = String(raw || '').trim().toLowerCase().replace(/[\s-]+/g, '_');
        if (k === 'standard' || k === 'cfg_rescale')
            return 'cfg';
        if (k === 'cfg_zero' || k === 'cfg-zero-star')
            return 'cfg_zero_star';
        return k;
    };
    let appliedGuidanceMode = '';
    if (!imgStudioUserEditedGuidanceMode && sp.guidance_mode && selectMatchOpt('img_guidance_mode', normGuidanceMode(sp.guidance_mode), false, null)) {
        const gmEl = document.getElementById('img_guidance_mode');
        appliedGuidanceMode = gmEl ? String(gmEl.value || '') : '';
    }
    if (!imgStudioUserEditedSampler && sp.sampler)
        selectMatchOpt('img_sampler', sp.sampler, true, null);
    const schedSel = document.getElementById('img_scheduler');
    if (!imgStudioUserEditedScheduler) {
        const matchedSched = sp.scheduler ? selectMatchOpt('img_scheduler', sp.scheduler, false, validScheds) : false;
        if (schedSel && !matchedSched) {
            if (!selectMatchOpt('img_scheduler', rec.scheduler, false, validScheds)) {
                const firstValid = Array.from(schedSel.options).find((o) => {
                    if (o.disabled)
                        return false;
                    const ov = String(o.value || '').trim().toLowerCase();
                    return validScheds.length === 0 || validScheds.includes(ov);
                });
                if (firstValid)
                    schedSel.value = firstValid.value;
            }
        }
    }
    const userHasManualMask = imgStudioHasManualMask();
    const editModeLow = String(plan.edit_mode || '').trim().toLowerCase();
    const mp = plan.mask_params && typeof plan.mask_params === 'object' ? plan.mask_params : null;
    if (mp) {
        if (!imgStudioUserEditedFeather && mp.feather !== undefined && mp.feather !== null && Number.isFinite(Number(mp.feather))) {
            const fv = Math.max(0, Math.min(32, Math.round(Number(mp.feather))));
            const mf = document.getElementById('img_mask_feather');
            const mfv = document.getElementById('img_mask_feather_val');
            if (mf)
                mf.value = String(fv);
            if (mfv)
                mfv.textContent = fv + 'px';
        }
        if (mp.expand !== undefined && mp.expand !== null && Number.isFinite(Number(mp.expand))) {
            const ev = Math.max(-32, Math.min(32, Math.round(Number(mp.expand))));
            const me = document.getElementById('img_mask_expand');
            const mev = document.getElementById('img_mask_expand_val');
            if (me)
                me.value = String(ev);
            if (mev)
                mev.textContent = ev + 'px';
        }
        if (!userHasManualMask && mp.invert_mask !== undefined) {
            const mi = document.getElementById('img_mask_invert_server');
            if (mi)
                mi.checked = !!mp.invert_mask;
        }
        else if (!userHasManualMask && mp.invert_mask === undefined && (editModeLow === 'inpaint' || editModeLow === 'img2img')) {
            const mi = document.getElementById('img_mask_invert_server');
            if (mi)
                mi.checked = false;
        }
        if (mp.inpaint_fill) {
            const fillKey = String(mp.inpaint_fill).trim().toLowerCase().replace(/[\s-]+/g, '_');
            const normFill = (fillKey === 'fill' || fillKey === 'blur')
                ? 'fill_blur'
                : (fillKey === 'noise' ? 'latent_noise' : fillKey);
            selectMatchOpt('img_inpaint_fill', normFill, false, null);
        }
        else if (!userHasManualMask && editModeLow === 'inpaint') {
            selectMatchOpt('img_inpaint_fill', 'original', false, null);
        }
        if (mp.inpaint_full_res !== undefined) {
            const fr = document.getElementById('img_inpaint_full_res');
            if (fr)
                fr.value = mp.inpaint_full_res ? '1' : '0';
        }
        else if (!userHasManualMask && editModeLow === 'inpaint') {
            const fr = document.getElementById('img_inpaint_full_res');
            if (fr)
                fr.value = '0';
        }
        if (mp.inpaint_full_res_padding !== undefined && mp.inpaint_full_res_padding !== null && Number.isFinite(Number(mp.inpaint_full_res_padding))) {
            const pv = Math.max(0, Math.min(256, Math.round(Number(mp.inpaint_full_res_padding))));
            const padEl = document.getElementById('img_inpaint_padding');
            if (padEl)
                padEl.value = String(pv);
        }
    }
    else if (!userHasManualMask && editModeLow === 'inpaint') {
        const mi = document.getElementById('img_mask_invert_server');
        if (mi)
            mi.checked = false;
        selectMatchOpt('img_inpaint_fill', 'original', false, null);
        const fr = document.getElementById('img_inpaint_full_res');
        if (fr)
            fr.value = '0';
    }
    else if (!userHasManualMask && editModeLow === 'img2img') {
        const mi = document.getElementById('img_mask_invert_server');
        if (mi)
            mi.checked = false;
    }
    let aiMaskRegionCount = 0;
    let maskCanvasMissingWarn = false;
    const rawPlanRegions = Array.isArray(plan.regions) ? plan.regions : [];
    const localizedPlanRegions = rawPlanRegions.filter((rg) => {
        const nr = imgStudioNormRefRegion(rg);
        return nr ? ((nr.x2 - nr.x1) * (nr.y2 - nr.y1) < 0.95) : false;
    });
    const rawPlanMaskShapes = Array.isArray(plan.mask_shapes) ? plan.mask_shapes : [];
    const planMaskShapes = rawPlanMaskShapes.filter((sh) => {
        if (!sh || typeof sh !== 'object')
            return false;
        const st = String(sh.type || sh.shape || 'rect').trim().toLowerCase();
        const num = (v, fb) => Number.isFinite(Number(v)) ? Number(v) : fb;
        if (st === 'ellipse' || st === 'circle') {
            const rx = Math.max(0, Math.min(0.5, sh.rx !== undefined ? num(sh.rx, num(sh.r, 0.25)) : (num(sh.w, 0.5) / 2)));
            const ry = Math.max(0, Math.min(0.5, sh.ry !== undefined ? num(sh.ry, num(sh.r, 0.25)) : (num(sh.h, 0.5) / 2)));
            if (rx <= 0 || ry <= 0)
                return false;
            if ((Math.PI * rx * ry) >= 0.70 || (2 * rx) * (2 * ry) >= 0.90)
                return false;
        }
        else if (st === 'polygon' && Array.isArray(sh.points) && sh.points.length >= 3) {
            let sum = 0;
            for (let i = 0; i < sh.points.length; i++) {
                const p0 = sh.points[i];
                const p1 = sh.points[(i + 1) % sh.points.length];
                const x0 = Array.isArray(p0) ? num(p0[0], 0) : num(p0 && p0.x, 0);
                const y0 = Array.isArray(p0) ? num(p0[1], 0) : num(p0 && p0.y, 0);
                const x1 = Array.isArray(p1) ? num(p1[0], 0) : num(p1 && p1.x, 0);
                const y1 = Array.isArray(p1) ? num(p1[1], 0) : num(p1 && p1.y, 0);
                sum += x0 * y1 - x1 * y0;
            }
            if (Math.abs(sum) * 0.5 >= 0.85)
                return false;
        }
        else if ((st === 'rect' || st === 'round_rect') && localizedPlanRegions.length > 0) {
            const x1 = (sh.x1 !== undefined && sh.x2 !== undefined) ? num(sh.x1, 0) : num(sh.x, 0);
            const y1 = (sh.x1 !== undefined && sh.x2 !== undefined) ? num(sh.y1, 0) : num(sh.y, 0);
            const x2 = (sh.x1 !== undefined && sh.x2 !== undefined) ? num(sh.x2, 1) : (x1 + num(sh.w, num(sh.width, 1)));
            const y2 = (sh.x1 !== undefined && sh.x2 !== undefined) ? num(sh.y2, 1) : (y1 + num(sh.h, num(sh.height, 1)));
            if (Math.abs(x2 - x1) * Math.abs(y2 - y1) >= 0.95)
                return false;
        }
        return true;
    });
    const planRegions = (localizedPlanRegions.length > 0 || rawPlanMaskShapes.length > 0)
        ? localizedPlanRegions
        : rawPlanRegions;
    if (!userHasManualMask && (planRegions.length > 0 || planMaskShapes.length > 0)) {
        const mainCanvas = document.getElementById('img_canvas');
        if (!mainCanvas || mainCanvas.width <= 0 || mainCanvas.height <= 0) {
            maskCanvasMissingWarn = true;
        }
        else {
            const mfEl = document.getElementById('img_mask_feather');
            const serverFeatherVal = mfEl
                ? imgStudioIntOr(mfEl.value, 0)
                : ((mp && mp.feather !== undefined && Number.isFinite(Number(mp.feather))) ? Math.round(Number(mp.feather)) : 0);
            const featherOpt = (mp && mp.feather !== undefined && Number.isFinite(Number(mp.feather))) ? Number(mp.feather) : undefined;
            const applyOpts = { serverFeatherActive: serverFeatherVal > 0 };
            if (featherOpt !== undefined)
                applyOpts.featherPx = featherOpt;
            if (planMaskShapes.length > 0 && typeof imgStudioApplyMaskShapesToMask === 'function') {
                // Keep invert: false here because #img_mask_invert_server handles server-side inversion.
                aiMaskRegionCount += imgStudioApplyMaskShapesToMask(planMaskShapes, {
                    ...applyOpts,
                    append: false,
                    invert: false,
                });
            }
            if (aiMaskRegionCount === 0 && planRegions.length > 0)
                aiMaskRegionCount += imgStudioApplyRegionsToMask(planRegions, applyOpts);
            if (aiMaskRegionCount > 0) {
                imgStudioSetWorkflow('inpaint');
            }
        }
    }
    else if (!userHasManualMask && imgStudioAutoMaskApplied && planRegions.length === 0 && planMaskShapes.length === 0 && editModeLow === 'img2img') {
        if (imgStudioMaskCtx && imgStudioMaskBuf)
            imgStudioMaskCtx.clearRect(0, 0, imgStudioMaskBuf.width, imgStudioMaskBuf.height);
        imgStudioAutoMaskApplied = false;
        imgStudioMaskDirty = true;
        if (!(mp && mp.invert_mask !== undefined)) {
            const mi = document.getElementById('img_mask_invert_server');
            if (mi)
                mi.checked = false;
        }
        imgStudioRenderMaskOverlay();
        imgStudioSetWorkflow('img2img');
    }
    else if (!userHasManualMask && imgStudioAutoMaskApplied && (editModeLow === 'inpaint' || editModeLow === 'composite')) {
        imgStudioSetWorkflow('inpaint');
    }
    imgStudioReconcileCnUnitsForArch(info.arch);
    let skippedIncompatCn = false;
    const appliedCnPres = [];
    const rawCnList = Array.isArray(plan.suggested_controlnets)
        ? plan.suggested_controlnets
        : (plan.suggested_controlnet && typeof plan.suggested_controlnet === 'object' ? [plan.suggested_controlnet] : []);
    let disabledAnyCn = false;
    imgStudioCnUnits.forEach((u) => {
        if (u.auto_planned && u.enabled) {
            u.enabled = false;
            disabledAnyCn = true;
        }
    });
    if (rawCnList.length === 0) {
        if (disabledAnyCn) {
            imgStudioRenderCnUnits();
            imgStudioUpdateCnCount();
        }
    }
    else {
        const usedUnits = new Set();
        rawCnList.forEach((sc) => {
            if (!sc || typeof sc !== 'object')
                return;
            let pre = String(sc.preprocessor || '').trim().toLowerCase();
            if (pre === 'none') {
                imgStudioCnUnits.forEach((u) => {
                    if (u.auto_planned && u.enabled) {
                        u.enabled = false;
                        disabledAnyCn = true;
                    }
                });
                return;
            }
            if (!pre || appliedCnPres.length >= 2)
                return;
            let modelName = '';
            if (!imgStudioPreprocIsReady(pre)) {
                skippedIncompatCn = true;
                return;
            }
            if (appliedCnPres.includes(pre))
                return;
            if (sc.model) {
                const scEntry = imgStudioCnByName(sc.model);
                const scArch = scEntry ? imgStudioNormArch(scEntry.arch, scEntry.name) : 'unknown';
                if (scEntry && imgStudioCnIsCompat(scArch, info.arch) === 'compatible') {
                    modelName = scEntry.name;
                }
            }
            if (!modelName) {
                modelName = imgStudioPickBestCnForPreproc(pre, info.arch);
            }
            const implied = imgStudioCnImpliedPreproc(modelName);
            if (implied && !imgStudioPreprocIsReady(implied)) {
                modelName = imgStudioPickBestCnForPreproc(pre, info.arch);
                const retryImplied = imgStudioCnImpliedPreproc(modelName);
                if (retryImplied && !imgStudioPreprocIsReady(retryImplied))
                    modelName = '';
            }
            const existing = imgStudioCnUnits.find((u) => u.preprocessor === pre && !usedUnits.has(u));
            if (modelName) {
                const weight = Number.isFinite(Number(sc.weight)) ? Math.max(0, Math.min(2, Number(sc.weight))) : 0.8;
                const gStart = Number.isFinite(Number(sc.guidance_start)) ? Math.max(0, Math.min(1, Number(sc.guidance_start))) : 0.0;
                const gEnd = Number.isFinite(Number(sc.guidance_end)) ? Math.max(0, Math.min(1, Number(sc.guidance_end))) : 1.0;
                const cMode = imgStudioNormCnControlMode(sc.control_mode);
                const cSource = imgStudioNormCnSource(sc.source);
                if (existing) {
                    const sourceChanged = imgStudioNormCnSource(existing.source) !== cSource;
                    existing.enabled = true;
                    existing.model = modelName;
                    existing.weight = weight;
                    existing.guidance_start = gStart;
                    existing.guidance_end = gEnd;
                    existing.control_mode = cMode;
                    existing.source = cSource;
                    if (existing.auto_planned || sourceChanged) {
                        existing.image_b64 = '';
                        existing.preview_b64 = '';
                    }
                    usedUnits.add(existing);
                }
                else {
                    const created = imgStudioAddCnUnit({
                        model: modelName,
                        preprocessor: pre,
                        weight: weight,
                        guidance_start: gStart,
                        guidance_end: gEnd,
                        control_mode: cMode,
                        source: cSource,
                        image_b64: '',
                    });
                    if (created) {
                        created.auto_planned = true;
                        created.image_b64 = '';
                        usedUnits.add(created);
                    }
                }
                appliedCnPres.push(pre);
            }
            else {
                skippedIncompatCn = true;
                if (existing && existing.enabled)
                    existing.enabled = false;
            }
        });
        imgStudioRenderCnUnits();
        imgStudioUpdateCnCount();
    }
    const appliedLoras = [];
    const suggestedLoras = Array.isArray(plan.suggested_loras) ? plan.suggested_loras : [];
    const loraHost = document.getElementById('img_lora_rows');
    if (loraHost) {
        let loraChanged = false;
        Array.from(loraHost.querySelectorAll('.img-studio-lora-row')).forEach((row) => {
            if (row.dataset && row.dataset['autoPlanned'] === '1') {
                const en = row.querySelector('[data-role="lora-enabled"]');
                if (en && en.checked) {
                    en.checked = false;
                    row.style.opacity = '0.55';
                    loraChanged = true;
                }
            }
        });
        if (suggestedLoras.length > 0) {
            const installedSet = new Set((Array.isArray(imgStudioLoras) ? imgStudioLoras : [])
                .map((l) => (l && l.name ? String(l.name) : ''))
                .filter(Boolean));
            const seenLoraNames = new Set();
            suggestedLoras.forEach((sl) => {
                if (!sl || typeof sl !== 'object')
                    return;
                const lName = String(sl.name || '').trim();
                if (!lName || seenLoraNames.has(lName) || !installedSet.has(lName))
                    return;
                seenLoraNames.add(lName);
                const hasW = sl.weight !== undefined && sl.weight !== null && String(sl.weight).trim() !== '';
                const rawW = hasW ? Number(sl.weight) : NaN;
                const w = Number.isFinite(rawW) ? Math.max(0, Math.min(2, rawW)) : 0.7;
                const rowsNow = Array.from(loraHost.querySelectorAll('.img-studio-lora-row'));
                let targetRow = rowsNow.find((row) => {
                    const sel = row.querySelector('[data-role="lora-name"]');
                    return sel && sel.value === lName;
                });
                if (!targetRow) {
                    imgStudioAddLoraRow(lName);
                    const rowsAfter = Array.from(loraHost.querySelectorAll('.img-studio-lora-row'));
                    targetRow = rowsAfter[rowsAfter.length - 1];
                    if (targetRow && targetRow.dataset)
                        targetRow.dataset['autoPlanned'] = '1';
                }
                if (targetRow) {
                    const en = targetRow.querySelector('[data-role="lora-enabled"]');
                    if (en) {
                        en.checked = true;
                        targetRow.style.opacity = '1';
                    }
                    const wInp = targetRow.querySelector('[data-role="lora-weight"]');
                    if (wInp) {
                        wInp.value = String(w);
                        wInp.dispatchEvent(new Event('input'));
                    }
                    appliedLoras.push(lName);
                    loraChanged = true;
                }
            });
        }
        if (loraChanged)
            imgStudioUpdateLoraCount();
    }
    imgStudioUpdateGenSettingsSummary();
    imgStudioUpdateDimsAndTips();
    imgStudioUpdateCtaLabel();
    const archLbl = imgStudioArchLabel(info.arch, info.name);
    const stepsEl = document.getElementById('img_steps');
    const cfgEl = document.getElementById('img_cfg');
    const strEl = document.getElementById('img_edit_strength');
    const invEl = document.getElementById('img_mask_invert_server');
    const isInv = !!(invEl && invEl.checked);
    const summaryParts = [];
    const finalSteps = (stepsEl && stepsEl.value !== '')
        ? imgStudioIntOr(stepsEl.value, rec.steps)
        : (Number.isFinite(Number(appliedSteps)) ? Math.round(Number(appliedSteps)) : rec.steps);
    if (Number.isFinite(finalSteps) && finalSteps > 0)
        summaryParts.push(finalSteps + ' steps');
    const finalCfg = (cfgEl && cfgEl.value !== '')
        ? imgStudioNumOr(cfgEl.value, rec.cfg_scale)
        : (Number.isFinite(Number(appliedCfg)) ? Number(appliedCfg) : rec.cfg_scale);
    if (Number.isFinite(finalCfg))
        summaryParts.push('CFG ' + (Number.isInteger(finalCfg) ? String(finalCfg) : finalCfg.toFixed(1).replace(/\.0$/, '')));
    if (strEl && strEl.value !== '' && Number.isFinite(Number(strEl.value)))
        summaryParts.push('str ' + Number(strEl.value).toFixed(2));
    else if (sp.strength !== undefined && Number.isFinite(Number(sp.strength)))
        summaryParts.push('str ' + Number(sp.strength).toFixed(2));
    if (appliedClipSkip !== null && appliedClipSkip > 0)
        summaryParts.push('clip ' + appliedClipSkip);
    if (appliedGuidanceMode && appliedGuidanceMode !== 'cfg')
        summaryParts.push(appliedGuidanceMode);
    if (aiMaskRegionCount > 0)
        summaryParts.push('AI mask (' + aiMaskRegionCount + ' region' + (aiMaskRegionCount === 1 ? '' : 's') + (isInv ? ', inv' : '') + ')');
    else if (userHasManualMask)
        summaryParts.push('manual mask' + (isInv ? ' (inv)' : ''));
    if (appliedCnPres.length > 0)
        summaryParts.push('CN ' + appliedCnPres.join('+'));
    else if (skippedIncompatCn)
        summaryParts.push('CN skipped');
    if (appliedLoras.length > 0)
        summaryParts.push('LoRA ' + appliedLoras.join('+'));
    if (maskCanvasMissingWarn)
        summaryParts.push('mask skipped (canvas 0×0)');
    const aiStatusEl = document.getElementById('img_ai_edit_status');
    const wfLabel = imgStudioWorkflow === 'inpaint' ? 'inpaint' : 'edit';
    if (aiStatusEl) {
        aiStatusEl.textContent = archLbl + ' ' + wfLabel + (summaryParts.length ? (': ' + summaryParts.join(' · ')) : '');
        aiStatusEl.style.color = maskCanvasMissingWarn ? '#fca5a5' : '';
    }
    const card = document.getElementById('img_assist_plan_card');
    if (card)
        card.classList.remove('visible');
    if (maskCanvasMissingWarn)
        imgStudioSetStatus('Cannot apply AI mask: canvas is 0×0', undefined, true);
    else
        imgStudioSetStatus(skippedIncompatCn ? 'applied edit plan (skipped incompatible ControlNet)' : 'applied edit plan', undefined, false);
}
function imgStudioFormatPassHistory(entries, maxBytes) {
    const limit = (Number.isFinite(Number(maxBytes)) && Number(maxBytes) > 0) ? Math.floor(Number(maxBytes)) : 1800;
    if (!Array.isArray(entries) || entries.length === 0)
        return '';
    const enc = (typeof TextEncoder !== 'undefined') ? new TextEncoder() : null;
    const utf8Len = (s) => {
        if (enc)
            return enc.encode(s).length;
        let n = 0;
        for (let i = 0; i < s.length; i++) {
            const c = s.charCodeAt(i);
            if (c < 0x80)
                n += 1;
            else if (c < 0x800)
                n += 2;
            else if (c >= 0xd800 && c <= 0xdbff && i + 1 < s.length) {
                n += 4;
                i++;
            }
            else
                n += 3;
        }
        return n;
    };
    const truncateUtf8 = (s, maxB) => {
        if (utf8Len(s) <= maxB)
            return s;
        const suffix = '...';
        if (maxB < utf8Len(suffix)) {
            let out = '';
            let used = 0;
            for (const ch of s) {
                const b = utf8Len(ch);
                if (used + b > maxB)
                    break;
                out += ch;
                used += b;
            }
            return out;
        }
        const target = maxB - utf8Len(suffix);
        let out = '';
        let used = 0;
        for (const ch of s) {
            const b = utf8Len(ch);
            if (used + b > target)
                break;
            out += ch;
            used += b;
        }
        return out + suffix;
    };
    const parts = entries.map((e, idx) => {
        if (!e || typeof e !== 'object')
            return '';
        const pNum = Number.isFinite(Number(e.pass)) ? Math.round(Number(e.pass)) : (idx + 1);
        let rawText = String(e.summary || e.prompt || '').replace(/\s+/g, ' ').trim();
        if (rawText.length > 400) {
            let capped = '';
            for (const ch of rawText) {
                if (capped.length + ch.length > 397)
                    break;
                capped += ch;
            }
            rawText = capped + '...';
        }
        return rawText ? ('Pass ' + pNum + ': ' + rawText) : ('Pass ' + pNum);
    }).filter(Boolean);
    if (parts.length === 0)
        return '';
    const sep = ' | ';
    const full = parts.join(sep);
    if (utf8Len(full) <= limit)
        return full;
    const kept = [];
    let usedBytes = 0;
    const sepBytes = utf8Len(sep);
    for (let i = parts.length - 1; i >= 0; i--) {
        const p = parts[i];
        const addBytes = utf8Len(p) + (kept.length > 0 ? sepBytes : 0);
        if (usedBytes + addBytes > limit)
            break;
        kept.unshift(p);
        usedBytes += addBytes;
    }
    if (kept.length > 0)
        return kept.join(sep);
    return truncateUtf8(parts[parts.length - 1], limit);
}
let imgStudioExtraRefs = [];
let imgStudioNextExtraRefId = 1;
const IMG_STUDIO_MAX_EXTRA_REFS = 4;
const IMG_STUDIO_MAX_NAMED_REFS = 12;
let imgStudioAiEditChat = {
    active: false,
    round: 0,
    originalInstruction: '',
    originalPrompt: '',
    originalSourceUri: '',
    originalSourceManualRev: 0,
    latestOutputUri: '',
    composedPreviewUri: '',
    lastComposeMeta: null,
    iterations: [],
    namedRefs: [],
    workflowPlan: [],
    currentStepIndex: 0,
    pendingPlan: null,
    turns: [],
};
function imgStudioNormWorkflowPlan(raw) {
    if (!Array.isArray(raw))
        return [];
    const allowedStatus = ['pending', 'active', 'done', 'skipped', 'failed'];
    return raw.slice(0, 12).map((s, idx) => {
        if (!s || typeof s !== 'object')
            return null;
        const stLow = String(s.status || 'pending').trim().toLowerCase();
        return {
            step: (Number.isFinite(Number(s.step)) && Number(s.step) > 0) ? Math.round(Number(s.step)) : (idx + 1),
            title: String(s.title || ('Step ' + (idx + 1))).trim().slice(0, 120),
            goal: String(s.goal || '').trim().slice(0, 240),
            edit_mode: String(s.edit_mode || '').trim().toLowerCase().slice(0, 32),
            base_image: String(s.base_image || '').trim().slice(0, 48),
            save_as: String(s.save_as || '').trim().slice(0, 48),
            status: allowedStatus.includes(stLow) ? stLow : 'pending',
        };
    }).filter(Boolean);
}
function imgStudioApplyWorkflowPlanFromRes(res) {
    if (!res || !Array.isArray(res.workflow_plan))
        return false;
    imgStudioAiEditChat.workflowPlan = imgStudioNormWorkflowPlan(res.workflow_plan);
    const activeIdx = imgStudioAiEditChat.workflowPlan.findIndex((s) => s.status === 'active');
    if (activeIdx >= 0) {
        imgStudioAiEditChat.currentStepIndex = activeIdx;
    }
    else if (Number.isFinite(Number(res.current_step_index)) && Number(res.current_step_index) >= 0) {
        imgStudioAiEditChat.currentStepIndex = Math.min(Math.max(0, imgStudioAiEditChat.workflowPlan.length - 1), Math.round(Number(res.current_step_index)));
    }
    else {
        const pendIdx = imgStudioAiEditChat.workflowPlan.findIndex((s) => s.status === 'pending');
        imgStudioAiEditChat.currentStepIndex = pendIdx >= 0 ? pendIdx : Math.max(0, imgStudioAiEditChat.workflowPlan.length - 1);
    }
    imgStudioRenderWorkflowPlan();
    return true;
}
function imgStudioSaveWorkflowStepRef(uri, passIdx) {
    if (!uri || !Array.isArray(imgStudioAiEditChat.workflowPlan))
        return false;
    const idx = Number.isFinite(Number(imgStudioAiEditChat.currentStepIndex))
        ? Math.round(Number(imgStudioAiEditChat.currentStepIndex))
        : -1;
    const step = (idx >= 0 && idx < imgStudioAiEditChat.workflowPlan.length)
        ? imgStudioAiEditChat.workflowPlan[idx]
        : imgStudioAiEditChat.workflowPlan.find((s) => s && s.status === 'active');
    if (!step || !step.save_as)
        return false;
    const nm = imgStudioSanitizeRefName(step.save_as);
    if (!nm)
        return false;
    const saved = imgStudioUpsertNamedRef({
        name: nm,
        uri: uri,
        fullUri: uri,
        region: null,
        note: step.title ? ('Step ' + step.step + ': ' + step.title) : ('Step ' + step.step),
        pass: Number.isFinite(Number(passIdx)) ? Math.round(Number(passIdx)) : 0,
        userAttached: false,
    });
    if (saved) {
        imgStudioRenderAiEditRefs();
        if (typeof imgStudioRenderCnUnits === 'function')
            imgStudioRenderCnUnits();
        return true;
    }
    return false;
}
function imgStudioAdvanceWorkflowStep() {
    const steps = Array.isArray(imgStudioAiEditChat.workflowPlan) ? imgStudioAiEditChat.workflowPlan : [];
    if (steps.length === 0)
        return false;
    let curIdx = Number.isFinite(Number(imgStudioAiEditChat.currentStepIndex))
        ? Math.round(Number(imgStudioAiEditChat.currentStepIndex))
        : -1;
    if (curIdx < 0 || curIdx >= steps.length)
        curIdx = steps.findIndex((s) => s && s.status === 'active');
    if (curIdx < 0 || curIdx >= steps.length)
        return false;
    steps[curIdx].status = 'done';
    let nextIdx = -1;
    for (let i = curIdx + 1; i < steps.length; i++) {
        if (steps[i] && steps[i].status === 'pending') {
            nextIdx = i;
            break;
        }
    }
    if (nextIdx < 0)
        nextIdx = steps.findIndex((s) => s && s.status === 'pending');
    if (nextIdx >= 0) {
        steps[nextIdx].status = 'active';
        imgStudioAiEditChat.currentStepIndex = nextIdx;
    }
    imgStudioRenderWorkflowPlan();
    return true;
}
function imgStudioRenderWorkflowPlan() {
    const host = document.getElementById('img_ai_edit_workflow_plan');
    if (!host)
        return;
    host.innerHTML = '';
    const steps = Array.isArray(imgStudioAiEditChat.workflowPlan) ? imgStudioAiEditChat.workflowPlan : [];
    if (steps.length === 0)
        return;
    const head = document.createElement('div');
    head.className = 'img-studio-wf-plan-head';
    const doneCnt = steps.filter((s) => s.status === 'done' || s.status === 'skipped').length;
    head.textContent = 'Workflow Plan (' + doneCnt + '/' + steps.length + ')';
    host.appendChild(head);
    steps.forEach((s) => {
        const row = document.createElement('div');
        row.className = 'img-studio-wf-step ' + s.status;
        const dot = document.createElement('span');
        dot.className = 'img-studio-wf-dot';
        dot.title = s.status;
        const body = document.createElement('div');
        body.className = 'img-studio-wf-step-body';
        const title = document.createElement('div');
        title.className = 'img-studio-wf-step-title';
        title.textContent = s.step + '. ' + s.title;
        body.appendChild(title);
        if (s.goal) {
            const goal = document.createElement('div');
            goal.className = 'img-studio-wf-step-goal';
            goal.textContent = s.goal;
            body.appendChild(goal);
        }
        const tags = [];
        tags.push(s.status);
        if (s.edit_mode)
            tags.push(s.edit_mode);
        if (s.base_image)
            tags.push('base:' + s.base_image);
        if (s.save_as)
            tags.push('save:' + s.save_as);
        const tagRow = document.createElement('div');
        tagRow.className = 'img-studio-wf-step-tags';
        tags.forEach((tg) => {
            const sp = document.createElement('span');
            sp.className = 'img-studio-wf-tag';
            sp.textContent = tg;
            tagRow.appendChild(sp);
        });
        body.appendChild(tagRow);
        row.append(dot, body);
        host.appendChild(row);
    });
}
function imgStudioFormatWorkflowPlanSummary(steps) {
    if (!Array.isArray(steps) || steps.length === 0)
        return '';
    return steps.map((s) => s.step + '. ' + s.title + (s.goal ? (' — ' + s.goal) : '')).join('\n');
}
function imgStudioExtraRefsPayload() {
    return imgStudioExtraRefs
        .filter((r) => r && typeof r.dataUrl === 'string' && r.dataUrl)
        .slice(0, IMG_STUDIO_MAX_EXTRA_REFS)
        .map((r) => r.dataUrl);
}
function imgStudioSyncExtraNamedRefs() {
    if (!Array.isArray(imgStudioAiEditChat.namedRefs))
        imgStudioAiEditChat.namedRefs = [];
    const kept = imgStudioAiEditChat.namedRefs.filter((r) => r && !r.userAttached);
    const mirrored = imgStudioExtraRefs
        .filter((r) => r && typeof r.dataUrl === 'string' && r.dataUrl)
        .slice(0, IMG_STUDIO_MAX_EXTRA_REFS)
        .map((r, idx) => ({
            name: 'ref_' + (idx + 1),
            uri: r.dataUrl,
            fullUri: r.dataUrl,
            region: null,
            note: r.name ? String(r.name) : ('User reference #' + (idx + 1)),
            pass: 0,
            userAttached: true,
        }));
    const combined = kept.concat(mirrored);
    const evictedCount = combined.length > IMG_STUDIO_MAX_NAMED_REFS ? (combined.length - IMG_STUDIO_MAX_NAMED_REFS) : 0;
    if (evictedCount > 0) {
        const evictedNames = combined.slice(0, evictedCount).map((r) => (r && r.name) ? r.name : '?').join(', ');
        if (typeof imgStudioSetStatus === 'function')
            imgStudioSetStatus('named ref limit (' + IMG_STUDIO_MAX_NAMED_REFS + '): evicted ' + evictedNames, undefined, true);
    }
    imgStudioAiEditChat.namedRefs = combined.slice(-IMG_STUDIO_MAX_NAMED_REFS);
}
function imgStudioGetNamedRefsMap() {
    imgStudioSyncExtraNamedRefs();
    const map = {};
    imgStudioAiEditChat.namedRefs.forEach((nr) => {
        if (nr && nr.name)
            map[nr.name] = nr;
    });
    return map;
}
function imgStudioUpsertNamedRef(entry) {
    if (!entry || typeof entry !== 'object')
        return null;
    const name = imgStudioSanitizeRefName(entry.name);
    if (!name || (!entry.uri && !entry.fullUri))
        return null;
    if (!Array.isArray(imgStudioAiEditChat.namedRefs))
        imgStudioAiEditChat.namedRefs = [];
    const normEntry = {
        name: name,
        uri: String(entry.uri || entry.fullUri || ''),
        fullUri: String(entry.fullUri || entry.uri || ''),
        region: imgStudioNormRefRegion(entry.region),
        note: entry.note ? String(entry.note).slice(0, 200) : '',
        pass: Number.isFinite(Number(entry.pass)) ? Math.round(Number(entry.pass)) : 0,
        userAttached: !!entry.userAttached,
    };
    const idx = imgStudioAiEditChat.namedRefs.findIndex((x) => x && x.name === name);
    if (idx >= 0) {
        imgStudioAiEditChat.namedRefs[idx] = normEntry;
    }
    else {
        if (imgStudioAiEditChat.namedRefs.length >= IMG_STUDIO_MAX_NAMED_REFS) {
            const evictIdx = imgStudioAiEditChat.namedRefs.findIndex((x) => x && !x.userAttached);
            if (evictIdx >= 0)
                imgStudioAiEditChat.namedRefs.splice(evictIdx, 1);
            else
                return null;
        }
        imgStudioAiEditChat.namedRefs.push(normEntry);
    }
    return normEntry;
}
function imgStudioNamedRefsPayload(extraCount) {
    imgStudioSyncExtraNamedRefs();
    const usedExtra = Number.isFinite(Number(extraCount)) ? Math.max(0, Math.round(Number(extraCount))) : 0;
    let imgBudget = Math.max(0, IMG_STUDIO_MAX_EXTRA_REFS - usedExtra);
    return imgStudioAiEditChat.namedRefs.slice(0, IMG_STUDIO_MAX_NAMED_REFS).map((nr) => {
        const item = { name: nr.name, note: nr.note || '' };
        const hasFullUri = !!nr.fullUri;
        if (nr.region && (hasFullUri || !nr.uri))
            item.region = nr.region;
        if (!nr.userAttached && imgBudget > 0 && (nr.fullUri || nr.uri)) {
            item.image_b64 = nr.fullUri || nr.uri;
            imgBudget--;
        }
        return item;
    });
}
function imgStudioLoadImageEl(dataUrl, timeoutMs) {
    const limitMs = (Number.isFinite(Number(timeoutMs)) && Number(timeoutMs) > 0) ? Number(timeoutMs) : 10000;
    return new Promise((resolve, reject) => {
        const im = new Image();
        let settled = false;
        const timer = setTimeout(() => {
            if (settled)
                return;
            settled = true;
            im.onload = null;
            im.onerror = null;
            reject(new Error('timed out loading reference image'));
        }, limitMs);
        im.onload = () => {
            if (settled)
                return;
            settled = true;
            clearTimeout(timer);
            resolve(im);
        };
        im.onerror = () => {
            if (settled)
                return;
            settled = true;
            clearTimeout(timer);
            reject(new Error('failed to load reference image'));
        };
        im.src = dataUrl;
    });
}
async function imgStudioCropRegionDataUrl(dataUrl, region) {
    const reg = imgStudioNormRefRegion(region);
    if (!dataUrl || !reg)
        return String(dataUrl || '');
    const im = await imgStudioLoadImageEl(dataUrl);
    const iw = im.naturalWidth || im.width || 0;
    const ih = im.naturalHeight || im.height || 0;
    if (iw <= 0 || ih <= 0)
        return String(dataUrl || '');
    const sx = Math.max(0, Math.min(iw - 1, Math.round(reg.x1 * iw)));
    const sy = Math.max(0, Math.min(ih - 1, Math.round(reg.y1 * ih)));
    const sw = Math.max(1, Math.min(iw - sx, Math.round((reg.x2 - reg.x1) * iw)));
    const sh = Math.max(1, Math.min(ih - sy, Math.round((reg.y2 - reg.y1) * ih)));
    const c = document.createElement('canvas');
    c.width = sw;
    c.height = sh;
    const ctx = c.getContext('2d');
    if (!ctx)
        return String(dataUrl || '');
    ctx.drawImage(im, sx, sy, sw, sh, 0, 0, sw, sh);
    return c.toDataURL('image/png');
}
function imgStudioFormatRegionTag(reg) {
    if (!reg)
        return '';
    return '[' + reg.x1.toFixed(2) + ',' + reg.y1.toFixed(2) + ',' + reg.x2.toFixed(2) + ',' + reg.y2.toFixed(2) + ']';
}
const IMG_STUDIO_BLEND_MODES = {
    normal: 'source-over',
    dissolve: 'source-over',
    darken: 'darken',
    multiply: 'multiply',
    'color-burn': 'color-burn',
    'linear-burn': 'color-burn',
    'darker-color': 'darken',
    lighten: 'lighten',
    screen: 'screen',
    'color-dodge': 'color-dodge',
    'linear-dodge': 'lighter',
    'lighter-color': 'lighten',
    overlay: 'overlay',
    'soft-light': 'soft-light',
    'hard-light': 'hard-light',
    'vivid-light': 'hard-light',
    'linear-light': 'hard-light',
    'pin-light': 'overlay',
    'hard-mix': 'hard-light',
    difference: 'difference',
    exclusion: 'exclusion',
    subtract: 'difference',
    divide: 'color-dodge',
    hue: 'hue',
    saturation: 'saturation',
    color: 'color',
    luminosity: 'luminosity',
};
const IMG_STUDIO_BLEND_KEYS = Object.keys(IMG_STUDIO_BLEND_MODES);
const IMG_STUDIO_SVG_MAX_BYTES = 32768;
const IMG_STUDIO_SVG_ALLOWED_TAGS = new Set([
    'svg', 'g', 'defs', 'path', 'rect', 'circle', 'ellipse', 'line',
    'polyline', 'polygon', 'text', 'tspan', 'lineargradient', 'radialgradient',
    'stop', 'clippath', 'mask', 'pattern', 'title', 'desc',
]);
const IMG_STUDIO_SVG_FORBIDDEN_SUBSTRINGS = [
    '<script', '<foreignobject', '<iframe', '<object', '<embed', '<link',
    '<meta', '<style', '<base', '<form', '<input', '<audio', '<video',
    '<animate', '<set', '<image', '&#',
    '<!doctype', '<!entity', '<?', 'javascript:', 'vbscript:',
    'data:', 'http://', 'https://', 'file://',
    'ftp://', '//', '@import', 'expression(', 'xml:base',
];
function imgStudioCanvasBlendOp(raw) {
    const k = String(raw || 'normal').trim().toLowerCase().replace(/_/g, '-');
    return Object.prototype.hasOwnProperty.call(IMG_STUDIO_BLEND_MODES, k) ? IMG_STUDIO_BLEND_MODES[k] : 'source-over';
}
function imgStudioNormBlendKey(raw) {
    const k = String(raw || 'normal').trim().toLowerCase().replace(/_/g, '-');
    return Object.prototype.hasOwnProperty.call(IMG_STUDIO_BLEND_MODES, k) ? k : 'normal';
}
function imgStudioSanitizeSvg(rawSvg) {
    if (typeof rawSvg !== 'string')
        return { ok: false, error: 'SVG markup must be a string', svg: '' };
    const trimmed = rawSvg.trim();
    if (!trimmed)
        return { ok: false, error: 'SVG markup is empty', svg: '' };
    const byteLen = (typeof TextEncoder !== 'undefined')
        ? new TextEncoder().encode(trimmed).length
        : trimmed.length;
    if (byteLen > IMG_STUDIO_SVG_MAX_BYTES)
        return { ok: false, error: 'SVG exceeds ' + IMG_STUDIO_SVG_MAX_BYTES + ' byte limit', svg: '' };
    const low = trimmed.toLowerCase();
    if (!low.startsWith('<svg') || !low.endsWith('</svg>'))
        return { ok: false, error: 'SVG markup must start with <svg and end with </svg>', svg: '' };
    // Allow exact standard SVG/XLink XML namespace declarations before scanning for external URLs.
    const lowForScan = low.replace(/xmlns(?::xlink)?\s*=\s*(?:"http:\/\/www\.w3\.org\/(?:2000\/svg|1999\/xlink)"|'http:\/\/www\.w3\.org\/(?:2000\/svg|1999\/xlink)')/g, '');
    for (let i = 0; i < IMG_STUDIO_SVG_FORBIDDEN_SUBSTRINGS.length; i++) {
        const bad = IMG_STUDIO_SVG_FORBIDDEN_SUBSTRINGS[i];
        if (lowForScan.includes(bad))
            return { ok: false, error: 'SVG contains forbidden token: ' + bad, svg: '' };
    }
    if (typeof DOMParser === 'undefined' || typeof XMLSerializer === 'undefined')
        return { ok: false, error: 'SVG parser unavailable in this environment', svg: '' };
    let doc;
    try {
        doc = new DOMParser().parseFromString(trimmed, 'image/svg+xml');
    }
    catch (e) {
        return { ok: false, error: 'SVG parse failed: ' + (e && e.message ? e.message : String(e)), svg: '' };
    }
    if (!doc || !doc.documentElement || String(doc.documentElement.tagName || '').toLowerCase() !== 'svg')
        return { ok: false, error: 'SVG root element must be <svg>', svg: '' };
    if (typeof doc.querySelector === 'function' && doc.querySelector('parsererror'))
        return { ok: false, error: 'SVG XML syntax error', svg: '' };
    const checkNode = (node) => {
        if (!node)
            return null;
        if (node.nodeType === 1) {
            const tag = String(node.tagName || '').toLowerCase();
            if (!IMG_STUDIO_SVG_ALLOWED_TAGS.has(tag))
                return 'Disallowed SVG element: <' + tag + '>';
            const attrs = node.attributes ? Array.from(node.attributes) : [];
            for (let i = 0; i < attrs.length; i++) {
                const aName = String(attrs[i].name || '').toLowerCase();
                const aVal = String(attrs[i].value || '').trim();
                const aValLow = aVal.toLowerCase();
                if (aName === 'xml:base')
                    return 'Disallowed attribute rejected: ' + aName;
                if (aVal.includes('\\'))
                    return 'CSS backslash escape rejected in attribute ' + aName;
                if (aName.startsWith('on'))
                    return 'Event handler attribute rejected: ' + aName;
                if ((aName === 'href' || aName === 'xlink:href') && !aVal.startsWith('#'))
                    return 'External href rejected: ' + aName + '=' + aVal;
                if (aValLow.includes('url(')) {
                    const urlMatches = aVal.match(/url\s*\([^)]*\)/gi) || [];
                    for (let j = 0; j < urlMatches.length; j++) {
                        const inner = urlMatches[j].replace(/^url\s*\(\s*['"]?|['"]?\s*\)$/gi, '').trim();
                        if (!inner.startsWith('#'))
                            return 'Non-local url() rejected: ' + urlMatches[j];
                    }
                }
                if (aName === 'xmlns' && aVal === 'http://www.w3.org/2000/svg')
                    continue;
                if (aName === 'xmlns:xlink' && aVal === 'http://www.w3.org/1999/xlink')
                    continue;
                if (aValLow.includes('javascript:') || aValLow.includes('vbscript:') || aValLow.includes('http://') || aValLow.includes('https://') || aValLow.includes('data:'))
                    return 'Disallowed URI in attribute ' + aName;
            }
            const kids = node.childNodes ? Array.from(node.childNodes) : [];
            for (let i = 0; i < kids.length; i++) {
                const err = checkNode(kids[i]);
                if (err)
                    return err;
            }
        }
        return null;
    };
    const treeErr = checkNode(doc.documentElement);
    if (treeErr)
        return { ok: false, error: treeErr, svg: '' };
    const rootEl = doc.documentElement;
    const hasAttr = (el, name) => {
        if (typeof el.getAttribute === 'function')
            return !!el.getAttribute(name);
        return Array.isArray(el.attributes) && el.attributes.some((a) => String(a.name || '').toLowerCase() === name.toLowerCase());
    };
    const setAttr = (el, name, val) => {
        if (typeof el.setAttribute === 'function') {
            el.setAttribute(name, val);
            return;
        }
        if (Array.isArray(el.attributes))
            el.attributes.push({ name: name, value: val });
    };
    const getAttr = (el, name) => {
        if (typeof el.getAttribute === 'function')
            return el.getAttribute(name) || '';
        const found = Array.isArray(el.attributes) ? el.attributes.find((a) => String(a.name || '').toLowerCase() === name.toLowerCase()) : null;
        return found ? String(found.value || '') : '';
    };
    if (!hasAttr(rootEl, 'xmlns'))
        setAttr(rootEl, 'xmlns', 'http://www.w3.org/2000/svg');
    const needW = !hasAttr(rootEl, 'width');
    const needH = !hasAttr(rootEl, 'height');
    if (needW || needH) {
        const vb = getAttr(rootEl, 'viewBox').trim();
        if (vb) {
            const parts = vb.split(/[\s,]+/).map(Number);
            if (parts.length === 4 && parts.every(Number.isFinite) && parts[2] > 0 && parts[3] > 0) {
                if (needW)
                    setAttr(rootEl, 'width', String(parts[2]));
                if (needH)
                    setAttr(rootEl, 'height', String(parts[3]));
            }
        }
    }
    const safeSvg = new XMLSerializer().serializeToString(rootEl);
    return { ok: true, error: '', svg: safeSvg };
}
async function imgStudioRenderSvgToImage(safeSvg) {
    if (typeof Blob === 'undefined' || typeof URL === 'undefined' || typeof URL.createObjectURL !== 'function')
        throw new Error('Blob URL API unavailable for SVG rendering');
    const blob = new Blob([safeSvg], { type: 'image/svg+xml' });
    const url = URL.createObjectURL(blob);
    try {
        return await imgStudioLoadImageEl(url);
    }
    finally {
        if (typeof URL.revokeObjectURL === 'function')
            URL.revokeObjectURL(url);
    }
}
function imgStudioIsNonFullCrop(reg) {
    if (!reg)
        return false;
    const rw = reg.x2 - reg.x1;
    const rh = reg.y2 - reg.y1;
    if (!Number.isFinite(rw) || !Number.isFinite(rh) || rw <= 1e-4 || rh <= 1e-4)
        return false;
    return !(reg.x1 <= 1e-4 && reg.y1 <= 1e-4 && reg.x2 >= 1 - 1e-4 && reg.y2 >= 1 - 1e-4);
}
function imgStudioRemapMaskShapesToCrop(shapes, srcReg) {
    if (!Array.isArray(shapes) || shapes.length === 0 || !imgStudioIsNonFullCrop(srcReg))
        return shapes;
    const rw = srcReg.x2 - srcReg.x1;
    const rh = srcReg.y2 - srcReg.y1;
    const mx = (v) => (Number(v) - srcReg.x1) / rw;
    const my = (v) => (Number(v) - srcReg.y1) / rh;
    return shapes.map((sh) => {
        if (!sh || typeof sh !== 'object')
            return sh;
        const t = String(sh.type || sh.shape || 'rect').trim().toLowerCase();
        const out = { ...sh };
        if (t === 'rect' || t === 'round_rect' || t === 'box') {
            if (sh.x1 !== undefined && sh.x2 !== undefined) {
                out.x1 = mx(sh.x1);
                out.y1 = my(sh.y1);
                out.x2 = mx(sh.x2);
                out.y2 = my(sh.y2);
            }
            else {
                if (sh.x !== undefined) out.x = mx(sh.x);
                if (sh.y !== undefined) out.y = my(sh.y);
                if (sh.w !== undefined) out.w = Number(sh.w) / rw;
                if (sh.width !== undefined) out.width = Number(sh.width) / rw;
                if (sh.h !== undefined) out.h = Number(sh.h) / rh;
                if (sh.height !== undefined) out.height = Number(sh.height) / rh;
            }
            const rawRad = sh.r !== undefined ? sh.r : sh.radius;
            if (rawRad !== undefined && Number.isFinite(Number(rawRad))) {
                out.radius = Number(rawRad) / Math.min(rw, rh);
                delete out.r;
            }
        }
        else if (t === 'ellipse' || t === 'circle') {
            if (sh.cx !== undefined || sh.cy !== undefined) {
                out.cx = mx(sh.cx !== undefined ? sh.cx : 0.5);
                out.cy = my(sh.cy !== undefined ? sh.cy : 0.5);
                const baseRx = sh.rx !== undefined ? Number(sh.rx) : Number(sh.r !== undefined ? sh.r : 0.25);
                const baseRy = sh.ry !== undefined ? Number(sh.ry) : Number(sh.r !== undefined ? sh.r : 0.25);
                out.rx = baseRx / rw;
                out.ry = baseRy / rh;
                delete out.r;
            }
            if (sh.x !== undefined) out.x = mx(sh.x);
            if (sh.y !== undefined) out.y = my(sh.y);
            if (sh.w !== undefined) out.w = Number(sh.w) / rw;
            if (sh.h !== undefined) out.h = Number(sh.h) / rh;
        }
        else if (t === 'polygon' || t === 'polyline' || t === 'poly') {
            if (Array.isArray(sh.points)) {
                out.points = sh.points.map((pt) => (Array.isArray(pt)
                    ? [mx(pt[0]), my(pt[1])]
                    : (pt && typeof pt === 'object' ? { ...pt, x: mx(pt.x), y: my(pt.y) } : pt)));
            }
        }
        else if (t === 'line') {
            out.x1 = mx(sh.x1);
            out.y1 = my(sh.y1);
            out.x2 = mx(sh.x2);
            out.y2 = my(sh.y2);
        }
        else if (t === 'path' && sh.d) {
            out._cropRegion = { x1: srcReg.x1, y1: srcReg.y1, x2: srcReg.x2, y2: srcReg.y2 };
        }
        return out;
    });
}
function imgStudioTraceMaskShape(ctx, shape, w, h) {
    if (!ctx || !shape || typeof shape !== 'object' || w <= 0 || h <= 0)
        return false;
    const t = String(shape.type || shape.shape || 'rect').trim().toLowerCase();
    const num = (v, fb) => Number.isFinite(Number(v)) ? Number(v) : fb;
    if (t === 'rect' || t === 'round_rect') {
        let x1 = 0, y1 = 0, x2 = 1, y2 = 1;
        if (shape.x1 !== undefined && shape.x2 !== undefined) {
            x1 = num(shape.x1, 0);
            y1 = num(shape.y1, 0);
            x2 = num(shape.x2, 1);
            y2 = num(shape.y2, 1);
        }
        else {
            x1 = num(shape.x, 0);
            y1 = num(shape.y, 0);
            x2 = x1 + num(shape.w, num(shape.width, 1));
            y2 = y1 + num(shape.h, num(shape.height, 1));
        }
        const px = Math.min(x1, x2) * w;
        const py = Math.min(y1, y2) * h;
        const pw = Math.abs(x2 - x1) * w;
        const ph = Math.abs(y2 - y1) * h;
        if (pw <= 0.5 || ph <= 0.5)
            return false;
        if (t === 'round_rect') {
            const rawRad = shape.r !== undefined ? shape.r : shape.radius;
            const rad = Math.max(0, Math.min(Math.min(pw, ph) / 2, num(rawRad, 0.08) * Math.min(w, h)));
            imgStudioTraceRoundedMaskRect(ctx, px, py, pw, ph, rad);
        }
        else {
            ctx.beginPath();
            ctx.rect(px, py, pw, ph);
        }
        return true;
    }
    if (t === 'ellipse' || t === 'circle') {
        const cx = (shape.cx !== undefined ? num(shape.cx, 0.5) : (num(shape.x, 0) + num(shape.w, 1) / 2)) * w;
        const cy = (shape.cy !== undefined ? num(shape.cy, 0.5) : (num(shape.y, 0) + num(shape.h, 1) / 2)) * h;
        const rx = (shape.rx !== undefined ? num(shape.rx, num(shape.r, 0.25)) : (num(shape.w, 0.5) / 2)) * w;
        const ry = (shape.ry !== undefined ? num(shape.ry, num(shape.r, 0.25)) : (num(shape.h, 0.5) / 2)) * h;
        if (rx <= 0.5 || ry <= 0.5)
            return false;
        ctx.beginPath();
        if (typeof ctx.ellipse === 'function')
            ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
        else if (typeof ctx.arc === 'function')
            ctx.arc(cx, cy, Math.min(rx, ry), 0, Math.PI * 2);
        else
            ctx.rect(cx - rx, cy - ry, rx * 2, ry * 2);
        return true;
    }
    if (t === 'polygon' || t === 'polyline') {
        const pts = Array.isArray(shape.points) ? shape.points : [];
        if (pts.length < 2)
            return false;
        ctx.beginPath();
        pts.forEach((pt, idx) => {
            const px = (Array.isArray(pt) ? num(pt[0], 0) : num(pt && pt.x, 0)) * w;
            const py = (Array.isArray(pt) ? num(pt[1], 0) : num(pt && pt.y, 0)) * h;
            if (idx === 0)
                ctx.moveTo(px, py);
            else
                ctx.lineTo(px, py);
        });
        if (t === 'polygon')
            ctx.closePath();
        return true;
    }
    if (t === 'line') {
        ctx.beginPath();
        ctx.moveTo(num(shape.x1, 0) * w, num(shape.y1, 0) * h);
        ctx.lineTo(num(shape.x2, 1) * w, num(shape.y2, 1) * h);
        return true;
    }
    if (t === 'path' && shape.d && typeof Path2D !== 'undefined') {
        const p2d = new Path2D(String(shape.d));
        ctx.save();
        if (shape._cropRegion && imgStudioIsNonFullCrop(shape._cropRegion)) {
            const cr = shape._cropRegion;
            ctx.scale(w / (cr.x2 - cr.x1), h / (cr.y2 - cr.y1));
            ctx.translate(-cr.x1, -cr.y1);
        }
        else {
            ctx.scale(w, h);
        }
        if (shape.mode === 'stroke')
            ctx.stroke(p2d);
        else
            ctx.fill(p2d);
        ctx.restore();
        return 'drawn';
    }
    return false;
}
function imgStudioApplyMaskShapesToMask(shapes, opts) {
    if (!Array.isArray(shapes) || shapes.length === 0)
        return 0;
    const canvas = document.getElementById('img_canvas');
    const iw = (canvas && canvas.width > 0) ? canvas.width : (imgStudioMaskBuf ? imgStudioMaskBuf.width : 0);
    const ih = (canvas && canvas.height > 0) ? canvas.height : (imgStudioMaskBuf ? imgStudioMaskBuf.height : 0);
    if (iw <= 0 || ih <= 0)
        return 0;
    if (!imgStudioMaskBuf) {
        imgStudioMaskBuf = document.createElement('canvas');
        imgStudioMaskCtx = imgStudioMaskBuf.getContext('2d');
    }
    if (imgStudioMaskBuf.width !== iw || imgStudioMaskBuf.height !== ih) {
        imgStudioMaskBuf.width = iw;
        imgStudioMaskBuf.height = ih;
    }
    if (!imgStudioMaskCtx)
        return 0;
    const o = opts && typeof opts === 'object' ? opts : {};
    const tmp = document.createElement('canvas');
    tmp.width = iw;
    tmp.height = ih;
    const tctx = tmp.getContext('2d');
    if (!tctx)
        return 0;
    const featherPx = Math.max(0, Math.min(64, Number.isFinite(Number(o.featherPx)) ? Number(o.featherPx) : 0));
    if (featherPx > 0 && !o.serverFeatherActive && typeof tctx.filter === 'string') {
        tctx.filter = 'blur(' + featherPx.toFixed(1) + 'px)';
    }
    tctx.fillStyle = '#ffffff';
    tctx.strokeStyle = '#ffffff';
    let count = 0;
    shapes.forEach((sh) => {
        const res = imgStudioTraceMaskShape(tctx, sh, iw, ih);
        if (res === true) {
            const mode = sh && sh.mode ? String(sh.mode).toLowerCase() : 'fill';
            if (mode === 'stroke' || (sh && String(sh.type || '').toLowerCase() === 'line')) {
                tctx.lineWidth = Math.max(1, Number(sh.stroke_width || 4));
                tctx.stroke();
            }
            else {
                tctx.fill();
            }
            count++;
        }
        else if (res === 'drawn') {
            count++;
        }
    });
    if (count === 0)
        return 0;
    if (!o.append) {
        imgStudioMaskCtx.clearRect(0, 0, iw, ih);
        imgStudioSelection = { active: false, coverage: 0, bbox: null, maskB64: '' };
        imgStudioPcSelImg = null;
        imgStudioPcSelImgSrc = '';
        imgStudioAutoSelectionApplied = false;
        if (typeof imgStudioRenderSelectionOverlay === 'function')
            imgStudioRenderSelectionOverlay();
    }
    imgStudioMaskCtx.save();
    if (o.invert) {
        imgStudioMaskCtx.fillStyle = '#ffffff';
        imgStudioMaskCtx.fillRect(0, 0, iw, ih);
        imgStudioMaskCtx.globalCompositeOperation = 'destination-out';
        imgStudioMaskCtx.drawImage(tmp, 0, 0);
    }
    else {
        imgStudioMaskCtx.globalCompositeOperation = 'source-over';
        imgStudioMaskCtx.drawImage(tmp, 0, 0);
    }
    imgStudioMaskCtx.restore();
    const baseMaskLayer = Array.isArray(imgStudioLayers) ? imgStudioLayers.find((l) => l && l.isBaseMask) : null;
    if (baseMaskLayer)
        baseMaskLayer.visible = true;
    imgStudioOutpaintApplied = false;
    imgStudioAutoMaskApplied = true;
    imgStudioMaskDirty = true;
    imgStudioRenderMaskOverlay();
    return count;
}
function imgStudioReadLayerColorCfg(op) {
    if (!op || typeof op !== 'object')
        return {};
    if (op.adjust && typeof op.adjust === 'object')
        return op.adjust;
    if (op.adjustments && typeof op.adjustments === 'object')
        return op.adjustments;
    if (op.color && typeof op.color === 'object')
        return op.color;
    return op;
}
function imgStudioBuildColorFilter(colorCfg) {
    if (!colorCfg || typeof colorCfg !== 'object')
        return 'none';
    const parts = [];
    const n = (v, fb) => Number.isFinite(Number(v)) ? Number(v) : fb;
    // Canonical signed -1..1 delta convention: 0 = neutral (100%), +0.25 = 125%, -0.30 = 70%.
    const br = n(colorCfg.brightness, 0);
    const co = n(colorCfg.contrast, 0);
    const sa = n(colorCfg.saturation !== undefined ? colorCfg.saturation : colorCfg.saturate, 0);
    const hu = n(colorCfg.hue_deg !== undefined ? colorCfg.hue_deg : colorCfg.hue, 0);
    const bl = n(colorCfg.blur_px !== undefined ? colorCfg.blur_px : colorCfg.blur, 0);
    const gs = n(colorCfg.grayscale, 0);
    const iv = n(colorCfg.invert_colors !== undefined ? colorCfg.invert_colors : colorCfg.invert, 0);
    const toPct = (delta) => Math.max(0, Math.min(300, Math.round((1 + delta) * 100)));
    if (Math.abs(br) > 0.001)
        parts.push('brightness(' + toPct(br) + '%)');
    if (Math.abs(co) > 0.001)
        parts.push('contrast(' + toPct(co) + '%)');
    if (Math.abs(sa) > 0.001)
        parts.push('saturate(' + toPct(sa) + '%)');
    if (Math.abs(hu) > 0.01)
        parts.push('hue-rotate(' + hu.toFixed(1) + 'deg)');
    if (bl > 0.01)
        parts.push('blur(' + Math.min(64, bl).toFixed(1) + 'px)');
    if (gs > 0.001)
        parts.push('grayscale(' + Math.max(0, Math.min(1, gs)).toFixed(3) + ')');
    if (iv > 0.001)
        parts.push('invert(' + Math.max(0, Math.min(1, iv)).toFixed(3) + ')');
    return parts.length > 0 ? parts.join(' ') : 'none';
}
function imgStudioAutoCutoutBgCanvas(ctx, w, h, tolerance) {
    if (!ctx || typeof ctx.getImageData !== 'function' || typeof ctx.putImageData !== 'function' || w <= 0 || h <= 0)
        return false;
    const tol = Number.isFinite(Number(tolerance)) && Number(tolerance) > 0 ? Number(tolerance) : 38;
    const ramp = 14;
    const outer = tol + ramp;
    const img = ctx.getImageData(0, 0, w, h);
    if (!img || !img.data || img.data.length < w * h * 4)
        return false;
    const d = img.data;
    const rs = [];
    const gs = [];
    const bs = [];
    const addSample = (x, y) => {
        const idx = (y * w + x) * 4;
        if (d[idx + 3] < 16)
            return;
        rs.push(d[idx]);
        gs.push(d[idx + 1]);
        bs.push(d[idx + 2]);
    };
    const stepX = Math.max(1, Math.floor(w / 16));
    const stepY = Math.max(1, Math.floor(h / 16));
    addSample(0, 0);
    addSample(w - 1, 0);
    addSample(0, h - 1);
    addSample(w - 1, h - 1);
    for (let x = 0; x < w; x += stepX) {
        addSample(x, 0);
        addSample(x, h - 1);
    }
    for (let y = 0; y < h; y += stepY) {
        addSample(0, y);
        addSample(w - 1, y);
    }
    if (rs.length === 0)
        return false;
    const med = (arr) => {
        const s = arr.slice().sort((a, b) => a - b);
        return s[Math.floor(s.length / 2)];
    };
    const bgR = med(rs);
    const bgG = med(gs);
    const bgB = med(bs);
    const total = w * h;
    const visited = new Uint8Array(total);
    const queue = new Int32Array(total);
    let qHead = 0;
    let qTail = 0;
    const distAt = (p) => {
        const idx = p * 4;
        const dr = d[idx] - bgR;
        const dg = d[idx + 1] - bgG;
        const db = d[idx + 2] - bgB;
        return Math.sqrt(dr * dr + dg * dg + db * db);
    };
    const trySeed = (x, y) => {
        const p = y * w + x;
        if (visited[p])
            return;
        visited[p] = 1;
        const idx = p * 4;
        if (d[idx + 3] === 0) {
            queue[qTail++] = p;
            return;
        }
        const dist = distAt(p);
        if (dist <= tol) {
            d[idx + 3] = 0;
            queue[qTail++] = p;
        }
        else if (dist < outer) {
            d[idx + 3] = Math.min(d[idx + 3], Math.round(d[idx + 3] * ((dist - tol) / ramp)));
        }
    };
    for (let x = 0; x < w; x++) {
        trySeed(x, 0);
        if (h > 1)
            trySeed(x, h - 1);
    }
    for (let y = 1; y < h - 1; y++) {
        trySeed(0, y);
        if (w > 1)
            trySeed(w - 1, y);
    }
    while (qHead < qTail) {
        const p = queue[qHead++];
        const x = p % w;
        const y = (p - x) / w;
        if (x > 0) trySeed(x - 1, y);
        if (x + 1 < w) trySeed(x + 1, y);
        if (y > 0) trySeed(x, y - 1);
        if (y + 1 < h) trySeed(x, y + 1);
    }
    ctx.putImageData(img, 0, 0);
    return true;
}
function imgStudioApplyExposureGamma(ctx, w, h, exposure, gamma) {
    const exp = Number.isFinite(Number(exposure)) ? Number(exposure) : 0;
    const gam = Number.isFinite(Number(gamma)) && Number(gamma) > 0.01 ? Number(gamma) : 1;
    if (Math.abs(exp) <= 0.001 && Math.abs(gam - 1) <= 0.001)
        return;
    if (!ctx || typeof ctx.getImageData !== 'function' || typeof ctx.putImageData !== 'function' || w <= 0 || h <= 0)
        return;
    const img = ctx.getImageData(0, 0, w, h);
    if (!img || !img.data)
        return;
    const d = img.data;
    const expMul = Math.pow(2, exp);
    const invGam = 1 / gam;
    for (let i = 0; i < d.length; i += 4) {
        if (d[i + 3] === 0)
            continue;
        for (let c = 0; c < 3; c++) {
            let v = (d[i + c] / 255) * expMul;
            if (v <= 0)
                v = 0;
            else if (v >= 1)
                v = 1;
            if (Math.abs(invGam - 1) > 0.001)
                v = Math.pow(v, invGam);
            d[i + c] = Math.max(0, Math.min(255, Math.round(v * 255)));
        }
    }
    ctx.putImageData(img, 0, 0);
}
function imgStudioApplyMaskToLayerCanvas(layerCtx, w, h, maskShapes, maskFeather, maskInvert, cutoutBg) {
    if (!layerCtx || w <= 0 || h <= 0 || !Array.isArray(maskShapes) || maskShapes.length === 0)
        return false;
    const mCanvas = document.createElement('canvas');
    mCanvas.width = w;
    mCanvas.height = h;
    const mctx = mCanvas.getContext('2d');
    if (!mctx)
        return false;
    const feather = Math.max(0, Math.min(64, Number.isFinite(Number(maskFeather)) ? Number(maskFeather) : 0));
    if (feather > 0 && typeof mctx.filter === 'string')
        mctx.filter = 'blur(' + feather.toFixed(1) + 'px)';
    mctx.fillStyle = '#ffffff';
    mctx.strokeStyle = '#ffffff';
    let drawn = 0;
    maskShapes.forEach((sh) => {
        const res = imgStudioTraceMaskShape(mctx, sh, w, h);
        if (res === true) {
            if (sh && (String(sh.mode || '').toLowerCase() === 'stroke' || String(sh.type || '').toLowerCase() === 'line')) {
                mctx.lineWidth = Math.max(1, Number(sh.stroke_width || 4));
                mctx.stroke();
            }
            else {
                mctx.fill();
            }
            drawn++;
        }
        else if (res === 'drawn') {
            drawn++;
        }
    });
    if (drawn === 0)
        return false;
    layerCtx.save();
    layerCtx.globalCompositeOperation = maskInvert ? 'destination-out' : 'destination-in';
    layerCtx.drawImage(mCanvas, 0, 0);
    if (cutoutBg && typeof cutoutBg === 'string' && cutoutBg !== 'transparent') {
        layerCtx.globalCompositeOperation = 'destination-over';
        layerCtx.fillStyle = cutoutBg;
        layerCtx.fillRect(0, 0, w, h);
    }
    layerCtx.restore();
    return true;
}
function imgStudioSummarizeLayerOp(op) {
    const o = op && typeof op === 'object' ? op : {};
    const t = o.transform && typeof o.transform === 'object' ? o.transform : o;
    const c = imgStudioReadLayerColorCfg(o);
    const maskShapes = Array.isArray(o.mask_shapes) ? o.mask_shapes : [];
    const maskParts = [];
    if (o.cutout_bg === true)
        maskParts.push('cutout');
    if (maskShapes.length > 0)
        maskParts.push(maskShapes.length + ' shape' + (maskShapes.length > 1 ? 's' : ''));
    if (o.mask_invert)
        maskParts.push('inv');
    const tfParts = [];
    if (Number(t.rotate_deg))
        tfParts.push('rot ' + Math.round(Number(t.rotate_deg)) + '°');
    if (Number(t.skew_x_deg) || Number(t.skew_y_deg))
        tfParts.push('skew');
    if (t.flip_h)
        tfParts.push('flipH');
    if (t.flip_v)
        tfParts.push('flipV');
    if ((t.scale_x !== undefined && Math.abs(Number(t.scale_x) - 1) > 0.01) || (t.scale_y !== undefined && Math.abs(Number(t.scale_y) - 1) > 0.01))
        tfParts.push('scale');
    const colorParts = [];
    if (Number(c.exposure))
        colorParts.push('exp ' + (Number(c.exposure) > 0 ? '+' : '') + Number(c.exposure).toFixed(1));
    if (c.gamma !== undefined && Math.abs(Number(c.gamma) - 1) > 0.01)
        colorParts.push('gam ' + Number(c.gamma).toFixed(2));
    if (Number(c.hue_deg !== undefined ? c.hue_deg : c.hue))
        colorParts.push('hue ' + Math.round(Number(c.hue_deg !== undefined ? c.hue_deg : c.hue)) + '°');
    if (c.brightness !== undefined && Math.abs(Number(c.brightness)) > 0.01)
        colorParts.push('br ' + (Number(c.brightness) > 0 ? '+' : '') + Number(c.brightness).toFixed(2));
    if (c.contrast !== undefined && Math.abs(Number(c.contrast)) > 0.01)
        colorParts.push('co ' + (Number(c.contrast) > 0 ? '+' : '') + Number(c.contrast).toFixed(2));
    if ((c.saturation !== undefined ? Number(c.saturation) : (c.saturate !== undefined ? Number(c.saturate) : 0)) && Math.abs(Number(c.saturation !== undefined ? c.saturation : c.saturate)) > 0.01) {
        const sv = Number(c.saturation !== undefined ? c.saturation : c.saturate);
        colorParts.push('sat ' + (sv > 0 ? '+' : '') + sv.toFixed(2));
    }
    const blv = Number(c.blur_px !== undefined ? c.blur_px : (c.blur || 0));
    if (blv > 0.01)
        colorParts.push('blur ' + blv.toFixed(1) + 'px');
    const gsv = Number(c.grayscale || 0);
    if (gsv > 0.01)
        colorParts.push('gray ' + Math.round(Math.min(1, gsv) * 100) + '%');
    const ivv = Number(c.invert_colors !== undefined ? c.invert_colors : (c.invert || 0));
    if (ivv > 0.01)
        colorParts.push('inv ' + Math.round(Math.min(1, ivv) * 100) + '%');
    return {
        maskSummary: maskParts.join(' '),
        transformSummary: tfParts.join(' '),
        colorSummary: colorParts.join(' '),
    };
}
function imgStudioRenderLayerOpToCtx(outCtx, op, bw, bh, srcImOrCanvas, safeSvgImg) {
    if (!outCtx || !op || typeof op !== 'object' || bw <= 0 || bh <= 0)
        return null;
    const kind = String(op.kind || (op.ref ? 'ref' : 'vector')).trim().toLowerCase();
    const opacity = Math.max(0, Math.min(1, Number.isFinite(Number(op.opacity)) ? Number(op.opacity) : 1.0));
    const blendKey = imgStudioNormBlendKey(op.blend_mode || op.blend || 'normal');
    const blendOp = imgStudioCanvasBlendOp(blendKey);
    const dstReg = imgStudioNormRefRegion(op.dst_region) || { x1: 0, y1: 0, x2: 1, y2: 1 };
    const dx = Math.max(0, Math.round(dstReg.x1 * bw));
    const dy = Math.max(0, Math.round(dstReg.y1 * bh));
    const dw = Math.max(1, Math.min(bw - dx, Math.round((dstReg.x2 - dstReg.x1) * bw)));
    const dh = Math.max(1, Math.min(bh - dy, Math.round((dstReg.y2 - dstReg.y1) * bh)));
    const tf = op.transform && typeof op.transform === 'object' ? op.transform : op;
    const col = imgStudioReadLayerColorCfg(op);
    const colorFilter = imgStudioBuildColorFilter(col);
    const exposure = Number.isFinite(Number(col.exposure)) ? Number(col.exposure) : 0;
    const gamma = Number.isFinite(Number(col.gamma)) && Number(col.gamma) > 0.01 ? Number(col.gamma) : 1;
    const maskShapes = Array.isArray(op.mask_shapes) ? op.mask_shapes : [];
    const maskFeather = Number.isFinite(Number(op.mask_feather)) ? Number(op.mask_feather) : 0;
    const maskInvert = !!op.mask_invert;
    const layerCanvas = document.createElement('canvas');
    layerCanvas.width = bw;
    layerCanvas.height = bh;
    const lctx = layerCanvas.getContext('2d');
    if (!lctx)
        return null;
    if (kind === 'adjustment') {
        const snap = document.createElement('canvas');
        snap.width = bw;
        snap.height = bh;
        const sctx = snap.getContext('2d');
        if (!sctx)
            return null;
        if (colorFilter !== 'none' && typeof sctx.filter === 'string')
            sctx.filter = colorFilter;
        sctx.drawImage(outCtx.canvas || srcImOrCanvas, 0, 0, bw, bh);
        if (typeof sctx.filter === 'string')
            sctx.filter = 'none';
        imgStudioApplyExposureGamma(sctx, bw, bh, exposure, gamma);
        if (maskShapes.length > 0) {
            imgStudioApplyMaskToLayerCanvas(sctx, bw, bh, maskShapes, maskFeather, maskInvert, null);
            lctx.drawImage(snap, 0, 0, bw, bh);
        }
        else {
            lctx.drawImage(snap, dx, dy, dw, dh, dx, dy, dw, dh);
        }
        outCtx.save();
        outCtx.globalAlpha = opacity;
        outCtx.globalCompositeOperation = blendOp;
        outCtx.drawImage(layerCanvas, 0, 0, bw, bh);
        outCtx.restore();
        return layerCanvas;
    }
    const content = document.createElement('canvas');
    content.width = dw;
    content.height = dh;
    const cctx = content.getContext('2d');
    if (!cctx)
        return null;
    if (colorFilter !== 'none' && typeof cctx.filter === 'string')
        cctx.filter = colorFilter;
    if ((kind === 'ref' || kind === 'image') && srcImOrCanvas) {
        const sw = srcImOrCanvas.naturalWidth || srcImOrCanvas.width || dw;
        const sh = srcImOrCanvas.naturalHeight || srcImOrCanvas.height || dh;
        const fitScale = Math.min(dw / Math.max(1, sw), dh / Math.max(1, sh));
        const rw = Math.max(1, Math.min(dw, Math.round(sw * fitScale)));
        const rh = Math.max(1, Math.min(dh, Math.round(sh * fitScale)));
        const rx = Math.round((dw - rw) / 2);
        const ry = Math.round((dh - rh) / 2);
        cctx.drawImage(srcImOrCanvas, rx, ry, rw, rh);
        if (typeof cctx.filter === 'string')
            cctx.filter = 'none';
        imgStudioApplyExposureGamma(cctx, dw, dh, exposure, gamma);
        if (maskShapes.length > 0) {
            imgStudioApplyMaskToLayerCanvas(cctx, dw, dh, maskShapes, maskFeather, maskInvert, typeof op.cutout_bg === 'string' ? op.cutout_bg : null);
        }
        else if (op.cutout_bg === true) {
            imgStudioAutoCutoutBgCanvas(cctx, dw, dh, op.cutout_tolerance);
        }
        else {
            const feather = Math.max(0, Math.min(64, Number.isFinite(Number(op.feather)) ? Math.round(Number(op.feather)) : 16));
            if (feather > 0) {
                const touchL = dstReg.x1 <= 0.001 && rx <= 1;
                const touchT = dstReg.y1 <= 0.001 && ry <= 1;
                const touchR = dstReg.x2 >= 0.999 && (rx + rw) >= (dw - 1);
                const touchB = dstReg.y2 >= 0.999 && (ry + rh) >= (dh - 1);
                const mask = document.createElement('canvas');
                mask.width = dw;
                mask.height = dh;
                const mctx = mask.getContext('2d');
                if (mctx) {
                    const steps = 4;
                    const rad = Math.min(rw, rh) * 0.16;
                    const edgeBleed = Math.ceil(rad + feather + 2);
                    mctx.fillStyle = '#ffffff';
                    for (let s = 0; s < steps; s++) {
                        const inset = (feather * s) / steps;
                        const mx = rx + (touchL ? -edgeBleed : inset);
                        const my = ry + (touchT ? -edgeBleed : inset);
                        const mw = rw + (touchL ? edgeBleed : -inset) + (touchR ? edgeBleed : -inset);
                        const mh = rh + (touchT ? edgeBleed : -inset) + (touchB ? edgeBleed : -inset);
                        if (mw <= 1 || mh <= 1)
                            break;
                        mctx.globalAlpha = (s + 1) / steps;
                        imgStudioTraceRoundedMaskRect(mctx, mx, my, mw, mh, Math.max(0, rad - inset * 0.5));
                        mctx.fill();
                    }
                    cctx.globalCompositeOperation = 'destination-in';
                    cctx.drawImage(mask, 0, 0, dw, dh);
                    cctx.globalCompositeOperation = 'source-over';
                }
            }
        }
    }
    else if ((kind === 'vector' || kind === 'text') && Array.isArray(op.shapes)) {
        op.shapes.forEach((sh) => {
            if (!sh || typeof sh !== 'object')
                return;
            const st = String(sh.type || sh.shape || 'rect').trim().toLowerCase();
            cctx.save();
            if (sh.opacity !== undefined && Number.isFinite(Number(sh.opacity)))
                cctx.globalAlpha = Math.max(0, Math.min(1, Number(sh.opacity)));
            if (st === 'text') {
                const fs = Math.max(6, Math.min(256, Number(sh.font_size || 28)));
                const ff = String(sh.font_family || 'sans-serif');
                cctx.font = fs + 'px ' + ff;
                cctx.fillStyle = String(sh.fill || '#ffffff');
                cctx.textBaseline = 'top';
                const rawX = sh.x1 !== undefined ? sh.x1 : sh.x;
                const rawY = sh.y1 !== undefined ? sh.y1 : sh.y;
                const tx = (Number.isFinite(Number(rawX)) ? Number(rawX) : 0.1) * dw;
                const ty = (Number.isFinite(Number(rawY)) ? Number(rawY) : 0.1) * dh;
                cctx.fillText(String(sh.text || ''), tx, ty);
                if (sh.stroke) {
                    cctx.strokeStyle = String(sh.stroke);
                    cctx.lineWidth = Math.max(0.5, Number(sh.stroke_width || 1));
                    cctx.strokeText(String(sh.text || ''), tx, ty);
                }
            }
            else {
                const traced = imgStudioTraceMaskShape(cctx, sh, dw, dh);
                if (traced === true) {
                    if (sh.fill && st !== 'line' && st !== 'polyline') {
                        cctx.fillStyle = String(sh.fill);
                        cctx.fill();
                    }
                    if (sh.stroke || st === 'line' || st === 'polyline') {
                        cctx.strokeStyle = String(sh.stroke || sh.fill || '#ffffff');
                        cctx.lineWidth = Math.max(0.5, Number(sh.stroke_width || 2));
                        cctx.stroke();
                    }
                }
            }
            cctx.restore();
        });
        if (maskShapes.length > 0)
            imgStudioApplyMaskToLayerCanvas(cctx, dw, dh, maskShapes, maskFeather, maskInvert, null);
    }
    else if (kind === 'svg' && safeSvgImg) {
        const sw = safeSvgImg.naturalWidth || safeSvgImg.width || dw;
        const sh = safeSvgImg.naturalHeight || safeSvgImg.height || dh;
        const fitScale = Math.min(dw / Math.max(1, sw), dh / Math.max(1, sh));
        const rw = Math.max(1, Math.min(dw, Math.round(sw * fitScale)));
        const rh = Math.max(1, Math.min(dh, Math.round(sh * fitScale)));
        cctx.drawImage(safeSvgImg, Math.round((dw - rw) / 2), Math.round((dh - rh) / 2), rw, rh);
        if (maskShapes.length > 0)
            imgStudioApplyMaskToLayerCanvas(cctx, dw, dh, maskShapes, maskFeather, maskInvert, null);
    }
    else {
        return null;
    }
    const ax = Number.isFinite(Number(tf.anchor_x)) ? Number(tf.anchor_x) : 0.5;
    const ay = Number.isFinite(Number(tf.anchor_y)) ? Number(tf.anchor_y) : 0.5;
    const ox = Number.isFinite(Number(tf.offset_x)) ? Number(tf.offset_x) : 0;
    const oy = Number.isFinite(Number(tf.offset_y)) ? Number(tf.offset_y) : 0;
    const rotRad = (Number.isFinite(Number(tf.rotate_deg)) ? Number(tf.rotate_deg) : 0) * (Math.PI / 180);
    const skewX = Math.tan((Number.isFinite(Number(tf.skew_x_deg)) ? Number(tf.skew_x_deg) : 0) * (Math.PI / 180));
    const skewY = Math.tan((Number.isFinite(Number(tf.skew_y_deg)) ? Number(tf.skew_y_deg) : 0) * (Math.PI / 180));
    const sx = (tf.flip_h ? -1 : 1) * (Number.isFinite(Number(tf.scale_x)) && Number(tf.scale_x) !== 0 ? Number(tf.scale_x) : 1);
    const sy = (tf.flip_v ? -1 : 1) * (Number.isFinite(Number(tf.scale_y)) && Number(tf.scale_y) !== 0 ? Number(tf.scale_y) : 1);
    const px = dx + dw * ax;
    const py = dy + dh * ay;
    lctx.save();
    lctx.translate(px + ox * bw, py + oy * bh);
    if (Math.abs(rotRad) > 1e-6)
        lctx.rotate(rotRad);
    if (Math.abs(skewX) > 1e-6 || Math.abs(skewY) > 1e-6)
        lctx.transform(1, skewY, skewX, 1, 0, 0);
    if (sx !== 1 || sy !== 1)
        lctx.scale(sx, sy);
    lctx.drawImage(content, -dw * ax, -dh * ay, dw, dh);
    lctx.restore();
    outCtx.save();
    outCtx.globalAlpha = opacity;
    outCtx.globalCompositeOperation = blendOp;
    outCtx.drawImage(layerCanvas, 0, 0, bw, bh);
    outCtx.restore();
    return layerCanvas;
}
function imgStudioDrawStackToCtx(ctx, baseCanvas, w, h) {
    if (!ctx || !baseCanvas || w <= 0 || h <= 0)
        return;
    ctx.clearRect(0, 0, w, h);
    let prevAlphaSrc = null;
    imgStudioLayers.forEach((l) => {
        if (!l || !l.visible || l.type === 'mask')
            return;
        if (l.type === 'adjustment') {
            imgStudioRenderLayerOpToCtx(ctx, l.layerOp || { kind: 'adjustment', opacity: l.opacity, blend_mode: l.blend }, w, h, ctx.canvas, null);
            return;
        }
        const rawSrc = l.isBase ? baseCanvas : l.canvas;
        if (!rawSrc)
            return;
        const src = imgStudioHasActiveChildAdjs(l)
            ? imgStudioApplyChildAdjustmentsToCanvas(rawSrc, w, h, l.adjustments)
            : rawSrc;
        const opCfg = l.layerOp;
        const cCfg = imgStudioReadLayerColorCfg(opCfg);
        const hasLiveTf = opCfg && (Number(opCfg.rotate_deg) || Number(opCfg.skew_x_deg) || Number(opCfg.skew_y_deg) || opCfg.flip_h || opCfg.flip_v
            || (opCfg.scale_x !== undefined && Math.abs(Number(opCfg.scale_x) - 1) > 0.005)
            || (opCfg.scale_y !== undefined && Math.abs(Number(opCfg.scale_y) - 1) > 0.005)
            || Number(cCfg.brightness || 0)
            || Number(cCfg.contrast || 0)
            || Number(cCfg.saturation !== undefined ? cCfg.saturation : (cCfg.saturate || 0))
            || Number(cCfg.hue_deg !== undefined ? cCfg.hue_deg : (cCfg.hue || 0))
            || Number(cCfg.exposure || 0)
            || Number(cCfg.blur_px !== undefined ? cCfg.blur_px : (cCfg.blur || 0))
            || Number(cCfg.grayscale || 0)
            || Number(cCfg.invert_colors !== undefined ? cCfg.invert_colors : (cCfg.invert || 0))
            || (cCfg.gamma !== undefined && Math.abs(Number(cCfg.gamma) - 1) > 0.005));
        const useClip = !!(l.clip && prevAlphaSrc);
        if (useClip) {
            const clipScratch = document.createElement('canvas');
            clipScratch.width = w;
            clipScratch.height = h;
            const cctx = clipScratch.getContext('2d');
            if (cctx) {
                if (hasLiveTf) {
                    const liveOp = {
                        ...opCfg,
                        kind: 'ref',
                        dst_region: { x1: 0, y1: 0, x2: 1, y2: 1 },
                        mask_shapes: [],
                        feather: 0,
                        opacity: 1,
                        blend_mode: 'normal',
                    };
                    imgStudioRenderLayerOpToCtx(cctx, liveOp, w, h, src, null);
                }
                else {
                    cctx.drawImage(src, 0, 0, w, h);
                }
                cctx.globalCompositeOperation = 'destination-in';
                cctx.drawImage(prevAlphaSrc, 0, 0, w, h);
                ctx.save();
                ctx.globalAlpha = Math.max(0, Math.min(1, l.opacity));
                ctx.globalCompositeOperation = imgStudioCanvasBlendOp(l.blend);
                ctx.drawImage(clipScratch, 0, 0, w, h);
                ctx.restore();
                return;
            }
        }
        if (hasLiveTf) {
            const liveOp = {
                ...opCfg,
                kind: 'ref',
                dst_region: { x1: 0, y1: 0, x2: 1, y2: 1 },
                mask_shapes: [],
                feather: 0,
                opacity: l.opacity,
                blend_mode: l.blend,
            };
            const rendered = imgStudioRenderLayerOpToCtx(ctx, liveOp, w, h, src, null);
            prevAlphaSrc = rendered || src;
            return;
        }
        ctx.save();
        ctx.globalAlpha = Math.max(0, Math.min(1, l.opacity));
        ctx.globalCompositeOperation = imgStudioCanvasBlendOp(l.blend);
        ctx.drawImage(src, 0, 0, w, h);
        ctx.restore();
        prevAlphaSrc = src;
    });
}
function imgStudioFlattenLayersToCanvas() {
    const base = document.getElementById('img_canvas');
    if (!base)
        return false;
    const flat = document.createElement('canvas');
    flat.width = base.width;
    flat.height = base.height;
    const fctx = flat.getContext('2d');
    if (!fctx)
        return false;
    imgStudioPushUndo();
    imgStudioDrawStackToCtx(fctx, base, base.width, base.height);
    const bctx = base.getContext('2d');
    if (!bctx)
        return false;
    bctx.clearRect(0, 0, base.width, base.height);
    bctx.drawImage(flat, 0, 0);
    const baseLayer = imgStudioLayers.find((l) => l && l.isBase)
        || { id: 'layer_base', name: 'Background', type: 'raster', visible: true, opacity: 1.0, blend: 'normal', isBase: true, isBaseMask: false, canvas: null };
    baseLayer.visible = true;
    baseLayer.opacity = 1.0;
    baseLayer.blend = 'normal';
    const maskLayer = imgStudioLayers.find((l) => l && l.isBaseMask)
        || { id: 'layer_mask', name: 'Inpaint Mask', type: 'mask', visible: true, opacity: 1.0, blend: 'normal', isBase: false, isBaseMask: true, canvas: null };
    imgStudioLayers = [baseLayer, maskLayer];
    imgStudioActiveLayerId = baseLayer.id;
    imgStudioCanvasRev++;
    imgStudioCompositeLayersPreview();
    imgStudioRenderLayersList();
    imgStudioRenderMaskOverlay();
    imgStudioSetStatus('flattened layers onto base canvas', undefined, false);
    return true;
}
function imgStudioEnsureLayerShortIds() {
    if (!Array.isArray(imgStudioLayers))
        return;
    const used = new Set();
    let maxIdx = -1;
    imgStudioLayers.forEach((l) => {
        if (!l)
            return;
        if (typeof l.shortId === 'string' && /^L\d+$/.test(l.shortId) && !used.has(l.shortId)) {
            used.add(l.shortId);
            maxIdx = Math.max(maxIdx, parseInt(l.shortId.slice(1), 10));
        }
        else {
            l.shortId = '';
        }
    });
    if (imgStudioNextShortLayerId <= maxIdx)
        imgStudioNextShortLayerId = maxIdx + 1;
    imgStudioLayers.forEach((l) => {
        if (!l || l.shortId)
            return;
        while (used.has('L' + imgStudioNextShortLayerId))
            imgStudioNextShortLayerId++;
        l.shortId = 'L' + (imgStudioNextShortLayerId++);
        used.add(l.shortId);
    });
}
function imgStudioResolveLayerByIdOrName(ref, lastLayerId) {
    imgStudioEnsureLayerShortIds();
    if (!Array.isArray(imgStudioLayers))
        return null;
    const raw = String(ref || '').trim();
    if (!raw)
        return null;
    const resolved = raw === '$last' ? String(lastLayerId || '').trim() : raw;
    if (!resolved)
        return null;
    const exactIdMatch = imgStudioLayers.find((l) => l && (l.id === resolved || l.shortId === resolved || l.agentLayerId === resolved));
    if (exactIdMatch)
        return exactIdMatch;
    const resLow = resolved.toLowerCase();
    if (resLow === 'l0' || resLow === 'base' || resLow === 'original' || resLow === 'layer_base') {
        return imgStudioLayers.find((l) => l && (l.isBase || l.id === 'layer_base')) || imgStudioLayers[0] || null;
    }
    const ciIdMatch = imgStudioLayers.find((l) => l && ((l.id && String(l.id).toLowerCase() === resLow) || (l.shortId && String(l.shortId).toLowerCase() === resLow) || (l.agentLayerId && String(l.agentLayerId).toLowerCase() === resLow)));
    if (ciIdMatch)
        return ciIdMatch;
    const nameMatches = imgStudioLayers.filter((l) => l && l.name !== undefined && l.name !== null && String(l.name).trim().toLowerCase() === resLow);
    if (nameMatches.length === 1)
        return nameMatches[0];
    return null;
}
function imgStudioFindLayerById(idOrShort, lastLayerId) {
    imgStudioEnsureLayerShortIds();
    if (!Array.isArray(imgStudioLayers))
        return null;
    const raw = String(idOrShort || '').trim();
    if (!raw)
        return null;
    const resolved = raw === '$last' ? String(lastLayerId || '').trim() : raw;
    if (!resolved)
        return null;
    const resLow = resolved.toLowerCase();
    if (resLow === 'l0' || resLow === 'base' || resLow === 'original' || resLow === 'layer_base') {
        return imgStudioLayers.find((l) => l && (l.isBase || l.id === 'layer_base')) || imgStudioLayers[0] || null;
    }
    return imgStudioLayers.find((l) => l && ((l.shortId && String(l.shortId).toLowerCase() === resLow) || (l.id && String(l.id).toLowerCase() === resLow) || (l.agentLayerId && String(l.agentLayerId).toLowerCase() === resLow))) || null;
}
function imgStudioBuildLayerStackSummary(turn) {
    imgStudioEnsureLayerShortIds();
    const canvas = document.getElementById('img_canvas');
    const w = (canvas && canvas.width > 0) ? canvas.width : 0;
    const h = (canvas && canvas.height > 0) ? canvas.height : 0;
    const sel = imgStudioSelection || { active: false, coverage: 0, bbox: null };
    let normSelBbox = null;
    if (Array.isArray(sel.bbox) && sel.bbox.length >= 4) {
        const bx = Number(sel.bbox[0]);
        const by = Number(sel.bbox[1]);
        const bwOrX2 = Number(sel.bbox[2]);
        const bhOrY2 = Number(sel.bbox[3]);
        if (Number.isFinite(bx) && Number.isFinite(by) && Number.isFinite(bwOrX2) && Number.isFinite(bhOrY2)) {
            if (w > 0 && h > 0 && (bx > 1 || by > 1 || bwOrX2 > 1 || bhOrY2 > 1)) {
                const clamp01 = (v) => Math.max(0, Math.min(1, v));
                normSelBbox = [
                    Number(clamp01(bx / w).toFixed(4)),
                    Number(clamp01(by / h).toFixed(4)),
                    Number(clamp01((bx + bwOrX2) / w).toFixed(4)),
                    Number(clamp01((by + bhOrY2) / h).toFixed(4)),
                ];
            }
            else {
                normSelBbox = [bx, by, bwOrX2, bhOrY2];
            }
        }
    }
    return {
        canvas: { w: w, h: h, turn: Number.isFinite(Number(turn)) ? Math.round(Number(turn)) : 0 },
        selection: {
            active: !!sel.active,
            coverage: Number.isFinite(Number(sel.coverage)) ? Number(Number(sel.coverage).toFixed(4)) : 0,
            bbox: normSelBbox,
        },
        layers: imgStudioLayers.map((l) => ({
            id: l.shortId || l.id,
            kind: l.kind || l.type || 'raster',
            name: String(l.name || ''),
            vis: l.visible !== false,
            opac: Number.isFinite(Number(l.opacity)) ? Number(Number(l.opacity).toFixed(3)) : 1,
            blend: imgStudioNormBlendKey(l.blend),
            clip: !!l.clip,
            mask: !!(l.isBaseMask || l.maskSummary || (l.layerOp && Array.isArray(l.layerOp.mask_shapes) && l.layerOp.mask_shapes.length > 0)),
            styles: Array.isArray(l.styles)
                ? l.styles.map((s) => (typeof s === 'string' ? s : String((s && (s.kind || s.type)) || 'style')))
                : [],
            bbox: (l.layerOp && l.layerOp.dst_region)
                ? [l.layerOp.dst_region.x1, l.layerOp.dst_region.y1, l.layerOp.dst_region.x2, l.layerOp.dst_region.y2]
                : (w > 0 && h > 0 ? [0, 0, 1, 1] : null),
        })),
    };
}
const IMG_STUDIO_SERVER_EXEC_OPS = new Set([
    'tone.levels', 'tone.curves', 'tone.balance', 'tone.white_balance',
    'tone.hsl', 'tone.shadow_highlight', 'tone.colorize', 'tone.gradient_map',
    'tone.quantize', 'tone.desaturate', 'tone.auto_balance', 'tone.scan_cleanup',
    'fx.sharpen', 'fx.blur', 'fx.vignette', 'fx.grain', 'fx.pixelate',
    'style.set',
    'sel.shape', 'sel.wand', 'sel.color_range', 'sel.subject', 'sel.modify', 'sel.bool',
    'xform.perspective', 'xform.liquify',
    'draw.fill', 'draw.clone', 'draw.heal', 'draw.dodge_burn',
    'comp.clarity', 'comp.dehaze', 'comp.flatten_shadows', 'comp.adaptive_threshold',
    'comp.freq_color_lock', 'comp.refine_mask', 'comp.over_linear', 'comp.pyramid_blend',
    'comp.gradient_clone',
]);
function imgStudioIsServerPixelOp(opName) {
    const k = String(opName || '').trim().toLowerCase();
    return IMG_STUDIO_SERVER_EXEC_OPS.has(k)
        || k.startsWith('tone.')
        || k.startsWith('fx.')
        || k.startsWith('sel.')
        || k.startsWith('comp.');
}
function imgStudioFlattenPoints(pts) {
    if (!Array.isArray(pts) || pts.length === 0)
        return pts;
    const needsFlatten = pts.some((p) => Array.isArray(p) || (p && typeof p === 'object'));
    if (!needsFlatten)
        return pts;
    const flat = [];
    for (let i = 0; i < pts.length; i++) {
        const p = pts[i];
        if (Array.isArray(p)) {
            for (let j = 0; j < p.length; j++) {
                const v = Number(p[j]);
                if (Number.isFinite(v))
                    flat.push(v);
            }
        }
        else if (p && typeof p === 'object' && p.x !== undefined && p.y !== undefined) {
            const vx = Number(p.x);
            const vy = Number(p.y);
            if (Number.isFinite(vx) && Number.isFinite(vy))
                flat.push(vx, vy);
        }
        else {
            const v = Number(p);
            if (Number.isFinite(v))
                flat.push(v);
        }
    }
    return flat;
}
function imgStudioShouldRouteToServer(opName, op) {
    const k = String(opName || '').trim().toLowerCase();
    if (imgStudioIsServerPixelOp(k))
        return true;
    if (!op || typeof op !== 'object')
        return false;
    if (k === 'draw.stroke')
        return Array.isArray(op.color) || (Array.isArray(op.points) && op.points.length > 0 && typeof op.points[0] === 'number');
    if (k === 'draw.gradient')
        return Array.isArray(op.color) || Array.isArray(op.color2);
    if (k === 'xform.crop')
        return !!(op.params && typeof op.params === 'object');
    if (k === 'xform.basic') {
        const p = op.params && typeof op.params === 'object' ? op.params : null;
        if (!p)
            return false;
        const hasSkew = (Number(p.skew_x || 0) !== 0) || (Number(p.skew_y || 0) !== 0);
        return !hasSkew;
    }
    return false;
}
async function imgStudioExecuteEditorOps(ops, opts) {
    const o = opts && typeof opts === 'object' ? opts : {};
    const out = { ok: true, appliedOps: [], skippedOps: [], lastLayerId: '', workingUri: String(o.targetUri || ''), serverUsed: false, error: '' };
    if (!Array.isArray(ops) || ops.length === 0)
        return out;
    if (typeof imgStudioEnsureLayers === 'function')
        imgStudioEnsureLayers();
    imgStudioEnsureLayerShortIds();
    const fromAgentOp = !!(o.fromAgent || o.fromAiEdit);
    if (!o.skipUndo && typeof imgStudioPushUndo === 'function')
        imgStudioPushUndo({ fromAgent: fromAgentOp });
    if (fromAgentOp)
        imgStudioUserEditedSinceAgent = false;
    const base = document.getElementById('img_canvas');
    const bw = (base && base.width > 0) ? base.width : 512;
    const bh = (base && base.height > 0) ? base.height : 512;
    let lastId = imgStudioLayers.length > 0 ? (imgStudioLayers[imgStudioLayers.length - 1].shortId || '') : '';
    const serverBatch = [];
    let clientMutated = false;
    let dirtySinceServer = false;
    const resolveTarget = (raw) => {
        const refStr = String(raw || '').trim();
        if (refStr)
            return imgStudioResolveLayerByIdOrName(refStr, lastId);
        const active = imgStudioLayers.find((l) => l && l.id === imgStudioActiveLayerId);
        if (active)
            return active;
        return imgStudioLayers.find((l) => l && l.isBase) || imgStudioLayers[0] || null;
    };
    const ensureLayerCanvas = (layer) => {
        if (!layer)
            return null;
        if (layer.isBase && base)
            return base;
        if (!layer.canvas) {
            const c = document.createElement('canvas');
            c.width = bw;
            c.height = bh;
            layer.canvas = c;
        }
        return layer.canvas;
    };
    const flushServerBatch = async () => {
        if (serverBatch.length === 0)
            return false;
        const batch = serverBatch.splice(0, serverBatch.length);
        const srcUri = (dirtySinceServer && typeof imgStudioCanvasB64 === 'function')
            ? (imgStudioCanvasB64() || out.workingUri)
            : (out.workingUri || (typeof imgStudioCanvasB64 === 'function' ? imgStudioCanvasB64() : ''));
        if (srcUri && typeof reqJson === 'function') {
            const opAbort = (typeof imgStudioBeginAbortableOp === 'function') ? imgStudioBeginAbortableOp() : null;
            try {
                const resp = await reqJson('/v1/image/ops', 'POST', JSON.stringify({
                    image_b64: srcUri,
                    ops: batch,
                    selection_b64: (imgStudioSelection && imgStudioSelection.maskB64) ? imgStudioSelection.maskB64 : '',
                    layer_stack: imgStudioBuildLayerStackSummary(o.turn || 0),
                    selection: imgStudioSelection,
                }), opAbort ? opAbort.signal : undefined);
                const outB64 = (resp && resp.image_b64) || (resp && resp.data && resp.data[0] && resp.data[0].b64_json) || '';
                const hasNonSelOp = batch.some((bOp) => !String(bOp.op || bOp.type || '').trim().toLowerCase().startsWith('sel.'));
                const dimChanged = !!(resp && Number(resp.width) > 0 && Number(resp.height) > 0 && base && (Number(resp.width) !== base.width || Number(resp.height) !== base.height));
                const cropOp = batch.find((bOp) => String(bOp.op || bOp.type || '').trim().toLowerCase() === 'xform.crop') || null;
                const cropRectArg = (cropOp && cropOp.params && Number(cropOp.params.w) > 0 && Number(cropOp.params.h) > 0) ? cropOp.params : null;
                const hasSelOp = batch.some((bOp) => String(bOp.op || bOp.type || '').trim().toLowerCase().startsWith('sel.'));
                if (resp && (resp.selection_active !== undefined || resp.selection_b64 !== undefined)) {
                    imgStudioSelection = {
                        active: !!resp.selection_active,
                        coverage: Number(resp.selection_coverage || 0),
                        bbox: Array.isArray(resp.selection_bbox) ? resp.selection_bbox : null,
                        maskB64: String(resp.selection_b64 || ''),
                    };
                    imgStudioAutoSelectionApplied = !!(o.fromAiEdit && imgStudioSelection.active);
                    if (o.fromAiEdit && hasSelOp && imgStudioSelection.active && imgStudioSelection.maskB64) {
                        if (imgStudioMaskCtx && imgStudioMaskBuf)
                            imgStudioMaskCtx.clearRect(0, 0, imgStudioMaskBuf.width, imgStudioMaskBuf.height);
                        imgStudioAutoMaskApplied = true;
                        if (typeof imgStudioRenderMaskOverlay === 'function')
                            imgStudioRenderMaskOverlay();
                    }
                    imgStudioMaskDirty = true;
                    if (!imgStudioSelection.active) {
                        imgStudioPcSelImg = null;
                        imgStudioPcSelImgSrc = '';
                    }
                    if (typeof imgStudioRenderSelectionOverlay === 'function')
                        imgStudioRenderSelectionOverlay();
                }
                else if (resp && resp.selection && typeof resp.selection === 'object') {
                    imgStudioSelection = {
                        active: !!resp.selection.active,
                        coverage: Number(resp.selection.coverage || 0),
                        bbox: Array.isArray(resp.selection.bbox) ? resp.selection.bbox : null,
                        maskB64: String(resp.selection.maskB64 || resp.selection.selection_b64 || ''),
                    };
                    imgStudioAutoSelectionApplied = !!(o.fromAiEdit && imgStudioSelection.active);
                    if (o.fromAiEdit && hasSelOp && imgStudioSelection.active && imgStudioSelection.maskB64) {
                        if (imgStudioMaskCtx && imgStudioMaskBuf)
                            imgStudioMaskCtx.clearRect(0, 0, imgStudioMaskBuf.width, imgStudioMaskBuf.height);
                        imgStudioAutoMaskApplied = true;
                        if (typeof imgStudioRenderMaskOverlay === 'function')
                            imgStudioRenderMaskOverlay();
                    }
                    imgStudioMaskDirty = true;
                    if (typeof imgStudioRenderSelectionOverlay === 'function')
                        imgStudioRenderSelectionOverlay();
                }
                if (outB64) {
                    const nextUri = outB64.startsWith('data:') ? outB64 : ('data:' + imgStudioSafeMime(resp.mime_type, 'image/png') + ';base64,' + outB64);
                    out.workingUri = nextUri;
                    out.serverUsed = true;
                    dirtySinceServer = false;
                    batch.forEach((bOp) => {
                        const nm = String(bOp.op || bOp.type || '').toLowerCase();
                        out.appliedOps.push(nm);
                    });
                    if ((hasNonSelOp || dimChanged) && typeof imgStudioLoadDataUrlOntoCanvas === 'function' && (!o.fromAiEdit || o.commitToCanvas)) {
                        if (Array.isArray(imgStudioLayers)) {
                            imgStudioLayers = imgStudioLayers.filter((l) => !l || l.isBase || l.isBaseMask || l.type === 'mask' || l.visible === false);
                            if (!imgStudioLayers.some((l) => l && l.id === imgStudioActiveLayerId))
                                imgStudioActiveLayerId = 'layer_base';
                        }
                        await new Promise((resolve) => {
                            imgStudioLoadDataUrlOntoCanvas(nextUri, { preserveAiEditChat: true, preserveDims: !dimChanged, syncDims: dimChanged, cropRect: cropRectArg, preserveMask: !!cropRectArg, exactDims: !!cropRectArg, skipUndo: true, onLoaded: () => resolve(true), onError: () => resolve(false) });
                        });
                    }
                    if (!o.fromAiEdit && hasNonSelOp)
                        imgStudioManualEditRev++;
                }
                else if (hasNonSelOp) {
                    out.ok = false;
                    out.error = 'Server returned no image data';
                    out.skippedOps.push(out.error);
                }
                else if (dirtySinceServer && srcUri) {
                    out.workingUri = srcUri;
                }
            }
            catch (e) {
                if (e && e.name === 'AbortError') {
                    out.ok = false;
                    out.error = 'cancelled';
                    return true;
                }
                const httpStatus = (e && typeof e.status === 'number') ? e.status : 0;
                const errMsg = String((e && typeof e.message === 'string' && e.message) ? e.message : (e || 'Server op request failed')).slice(0, 400);
                // Fail closed on HTTP 4xx/5xx validation/execution errors and unless offline fallback is explicitly opted in.
                if (httpStatus >= 400 || !o.allowLocalFallback) {
                    out.ok = false;
                    out.error = errMsg;
                    batch.forEach((bOp) => {
                        const nm = String(bOp.op || bOp.type || 'op').toLowerCase();
                        out.skippedOps.push(nm + ': ' + (httpStatus >= 400 ? ('HTTP ' + httpStatus + ' ') : '') + errMsg);
                    });
                    if (typeof imgStudioSetStatus === 'function')
                        imgStudioSetStatus('Server op failed: ' + errMsg, undefined, true);
                    return true;
                }
                // Explicit offline-only fallback when /v1/image/ops is unreachable and opts.allowLocalFallback === true.
                let fallbackMutated = false;
                batch.forEach((bOp) => {
                    const nm = String(bOp.op || bOp.type || '').toLowerCase();
                    if (nm === 'style.set') {
                        const tgt = resolveTarget(bOp.layer || bOp.target);
                        if (tgt) {
                            tgt.styles = Array.isArray(tgt.styles) ? tgt.styles : [];
                            tgt.styles.push(String(bOp.style || bOp.kind || 'shadow'));
                            out.appliedOps.push('style.set(local)');
                        }
                    }
                    else if (nm === 'sel.subject' && base) {
                        const bctx = base.getContext('2d');
                        if (bctx && imgStudioAutoCutoutBgCanvas(bctx, base.width, base.height, bOp.tolerance)) {
                            fallbackMutated = true;
                            out.appliedOps.push('sel.subject(local)');
                        }
                        else {
                            out.skippedOps.push('sel.subject: /v1/image/ops unavailable');
                        }
                    }
                    else if (nm === 'tone.exposure' || nm === 'tone.gamma') {
                        const bctx = base ? base.getContext('2d') : null;
                        if (bctx) {
                            imgStudioApplyExposureGamma(bctx, base.width, base.height, Number(bOp.exposure || 0), Number(bOp.gamma || 1));
                            fallbackMutated = true;
                            out.appliedOps.push(nm + '(local)');
                        }
                        else {
                            out.skippedOps.push(nm + ': /v1/image/ops unavailable');
                        }
                    }
                    else if (nm === 'tone.levels') {
                        out.skippedOps.push('tone.levels: /v1/image/ops unavailable (no local levels fallback)');
                    }
                    else {
                        out.skippedOps.push(nm + ': /v1/image/ops unavailable');
                    }
                });
                if (fallbackMutated && typeof imgStudioCanvasB64 === 'function') {
                    out.workingUri = imgStudioCanvasB64() || out.workingUri;
                    dirtySinceServer = false;
                }
            }
            finally {
                if (typeof imgStudioEndAbortableOp === 'function')
                    imgStudioEndAbortableOp(opAbort);
            }
        }
        else {
            batch.forEach((bOp) => out.skippedOps.push(String(bOp.op || bOp.type || 'op') + ': no image/API available'));
        }
        return false;
    };
    for (let i = 0; i < ops.length; i++) {
        const rawOp = ops[i];
        if (!rawOp || typeof rawOp !== 'object') {
            out.skippedOps.push('editor_op #' + (i + 1) + ': invalid object');
            continue;
        }
        const opName = String(rawOp.op || rawOp.type || rawOp.kind || '').trim().toLowerCase();
        const op = (rawOp.args && typeof rawOp.args === 'object' && !Array.isArray(rawOp.args))
            ? { ...rawOp.args, ...rawOp }
            : { ...rawOp };
        delete op.args;
        if (op.layer === '$last')
            op.layer = lastId;
        if (op.target === '$last')
            op.target = lastId;
        if (!op.layer && op.target)
            op.layer = op.target;
        if (Array.isArray(op.points))
            op.points = imgStudioFlattenPoints(op.points);
        const routeToServer = imgStudioShouldRouteToServer(opName, op);
        if (routeToServer) {
            if (opName === 'xform.crop' && serverBatch.length > 0) {
                const aborted = await flushServerBatch();
                if (aborted)
                    return out;
            }
            serverBatch.push(op);
            if (opName === 'xform.crop') {
                const aborted = await flushServerBatch();
                if (aborted)
                    return out;
            }
            continue;
        }
        if (serverBatch.length > 0) {
            const aborted = await flushServerBatch();
            if (aborted)
                return out;
        }
        const prevAppliedCount = out.appliedOps.length;
        if (opName === 'stack.create') {
            const lKind = String(op.kind || op.layer_type || 'raster').trim().toLowerCase();
            const c = (lKind === 'adjustment') ? null : document.createElement('canvas');
            if (c) {
                c.width = bw;
                c.height = bh;
            }
            const shortId = 'L' + (imgStudioNextShortLayerId++);
            const newLayer = {
                id: 'layer_' + (imgStudioNextLayerId++),
                shortId: shortId,
                name: String(op.name || (lKind + ' ' + shortId)),
                type: (lKind === 'vector' || lKind === 'text') ? 'vector' : (lKind === 'svg' ? 'svg' : (lKind === 'adjustment' ? 'adjustment' : (lKind === 'mask' ? 'mask' : (lKind === 'control' ? 'control' : 'raster')))),
                kind: lKind,
                visible: op.vis !== undefined ? !!op.vis : (op.visible !== false),
                opacity: Number.isFinite(Number(op.opac !== undefined ? op.opac : op.opacity)) ? Math.max(0, Math.min(1, Number(op.opac !== undefined ? op.opac : op.opacity))) : 1.0,
                blend: imgStudioNormBlendKey(op.blend || op.blend_mode || 'normal'),
                clip: !!op.clip,
                styles: Array.isArray(op.styles) ? op.styles.slice() : [],
                aiGenerated: !!o.fromAiEdit,
                isBase: false,
                isBaseMask: false,
                canvas: c,
                layerOp: op.layerOp || null,
            };
            if (Number.isFinite(Number(op.index))) {
                const pos = Math.max(0, Math.min(imgStudioLayers.length, Math.round(Number(op.index))));
                imgStudioLayers.splice(pos, 0, newLayer);
            }
            else {
                imgStudioLayers.push(newLayer);
            }
            imgStudioActiveLayerId = newLayer.id;
            lastId = newLayer.shortId;
            clientMutated = true;
            out.appliedOps.push('stack.create(' + newLayer.shortId + ')');
        }
        else if (opName === 'stack.update') {
            const tgt = resolveTarget(op.layer || op.target || op.id);
            if (!tgt) {
                out.skippedOps.push('stack.update: target not found');
                continue;
            }
            if (op.name !== undefined) tgt.name = String(op.name);
            if (op.vis !== undefined) tgt.visible = !!op.vis;
            if (op.visible !== undefined) tgt.visible = !!op.visible;
            if (op.opac !== undefined && Number.isFinite(Number(op.opac))) tgt.opacity = Math.max(0, Math.min(1, Number(op.opac)));
            if (op.opacity !== undefined && Number.isFinite(Number(op.opacity))) tgt.opacity = Math.max(0, Math.min(1, Number(op.opacity)));
            if (op.blend !== undefined || op.blend_mode !== undefined) tgt.blend = imgStudioNormBlendKey(op.blend !== undefined ? op.blend : op.blend_mode);
            if (op.clip !== undefined) tgt.clip = !!op.clip;
            if (Array.isArray(op.styles)) tgt.styles = op.styles.slice();
            if (op.layerOp && typeof op.layerOp === 'object') tgt.layerOp = { ...(tgt.layerOp || {}), ...op.layerOp };
            lastId = tgt.shortId || tgt.id;
            clientMutated = true;
            out.appliedOps.push('stack.update(' + lastId + ')');
        }
        else if (opName === 'stack.delete') {
            const tgt = imgStudioResolveLayerByIdOrName(op.layer || op.target || op.id, lastId);
            if (!tgt || tgt.isBase || tgt.isBaseMask) {
                out.skippedOps.push('stack.delete: protected or missing layer');
                continue;
            }
            imgStudioLayers = imgStudioLayers.filter((l) => l && l.id !== tgt.id);
            if (imgStudioActiveLayerId === tgt.id)
                imgStudioActiveLayerId = 'layer_base';
            lastId = imgStudioLayers.length > 0 ? (imgStudioLayers[imgStudioLayers.length - 1].shortId || '') : '';
            clientMutated = true;
            out.appliedOps.push('stack.delete(' + (tgt.shortId || tgt.id) + ')');
        }
        else if (opName === 'stack.reorder') {
            const tgt = imgStudioResolveLayerByIdOrName(op.layer || op.target || op.id, lastId);
            const curIdx = tgt ? imgStudioLayers.indexOf(tgt) : -1;
            if (curIdx < 0) {
                out.skippedOps.push('stack.reorder: layer not found');
                continue;
            }
            let nextIdx = curIdx;
            if (Number.isFinite(Number(op.to_index)))
                nextIdx = Math.max(0, Math.min(imgStudioLayers.length - 1, Math.round(Number(op.to_index))));
            else if (String(op.direction || '').toLowerCase() === 'up')
                nextIdx = Math.min(imgStudioLayers.length - 1, curIdx + 1);
            else if (String(op.direction || '').toLowerCase() === 'down')
                nextIdx = Math.max(0, curIdx - 1);
            if (nextIdx !== curIdx) {
                imgStudioLayers.splice(curIdx, 1);
                imgStudioLayers.splice(nextIdx, 0, tgt);
            }
            lastId = tgt.shortId || tgt.id;
            clientMutated = true;
            out.appliedOps.push('stack.reorder(' + lastId + '->' + nextIdx + ')');
        }
        else if (opName === 'stack.duplicate') {
            const tgt = resolveTarget(op.layer || op.target || op.id);
            if (!tgt) {
                out.skippedOps.push('stack.duplicate: layer not found');
                continue;
            }
            const srcC = tgt.isBase ? base : tgt.canvas;
            let cloneC = null;
            if (srcC) {
                cloneC = document.createElement('canvas');
                cloneC.width = srcC.width || bw;
                cloneC.height = srcC.height || bh;
                const cc = cloneC.getContext('2d');
                if (cc)
                    cc.drawImage(srcC, 0, 0);
            }
            const shortId = 'L' + (imgStudioNextShortLayerId++);
            const dup = {
                ...tgt,
                id: 'layer_' + (imgStudioNextLayerId++),
                shortId: shortId,
                name: String(op.name || (tgt.name + ' Copy')),
                isBase: false,
                isBaseMask: false,
                canvas: cloneC,
                styles: Array.isArray(tgt.styles) ? tgt.styles.map((s) => (s && typeof s === 'object' ? { ...s } : s)) : [],
                layerOp: tgt.layerOp ? JSON.parse(JSON.stringify(tgt.layerOp)) : null,
            };
            const pos = imgStudioLayers.indexOf(tgt);
            imgStudioLayers.splice(pos >= 0 ? pos + 1 : imgStudioLayers.length, 0, dup);
            imgStudioActiveLayerId = dup.id;
            lastId = dup.shortId;
            clientMutated = true;
            out.appliedOps.push('stack.duplicate(' + dup.shortId + ')');
        }
        else if (opName === 'stack.merge') {
            const tgt = resolveTarget(op.layer || op.target || op.id);
            const curIdx = tgt ? imgStudioLayers.indexOf(tgt) : -1;
            let belowIdx = curIdx - 1;
            while (belowIdx >= 0 && imgStudioLayers[belowIdx] && imgStudioLayers[belowIdx].isBaseMask)
                belowIdx--;
            const below = belowIdx >= 0 ? imgStudioLayers[belowIdx] : null;
            if (!tgt || !below || tgt.isBase || tgt.isBaseMask) {
                out.skippedOps.push('stack.merge: cannot merge target');
                continue;
            }
            const dstC = ensureLayerCanvas(below);
            const srcC = tgt.canvas;
            if (dstC && srcC) {
                const dctx = dstC.getContext('2d');
                if (dctx) {
                    dctx.save();
                    dctx.globalAlpha = Math.max(0, Math.min(1, tgt.opacity));
                    dctx.globalCompositeOperation = imgStudioCanvasBlendOp(tgt.blend);
                    dctx.drawImage(srcC, 0, 0, dstC.width, dstC.height);
                    dctx.restore();
                }
            }
            imgStudioLayers.splice(curIdx, 1);
            imgStudioActiveLayerId = below.id;
            lastId = below.shortId || below.id;
            clientMutated = true;
            out.appliedOps.push('stack.merge(' + lastId + ')');
        }
        else if (opName === 'stack.align') {
            const rawRef = String(op.layer || op.target || op.id || '').trim();
            let tgt = rawRef ? imgStudioResolveLayerByIdOrName(rawRef, lastId) : null;
            if (!tgt && !rawRef) {
                tgt = imgStudioLayers.find((l) => l && l.id === imgStudioActiveLayerId && !l.isBase && !l.isBaseMask) || null;
            }
            if (!tgt) {
                out.skippedOps.push('stack.align: target not found');
                continue;
            }
            const c = tgt.isBase ? base : tgt.canvas;
            const ctx = c ? c.getContext('2d') : null;
            if (!c || !ctx || c.width <= 0 || c.height <= 0) {
                out.skippedOps.push('stack.align: canvas unavailable');
                continue;
            }
            const ap = (op.params && typeof op.params === 'object') ? op.params : op;
            const rawH = String((op.h !== undefined ? op.h : (ap.h !== undefined ? ap.h : (op.horizontal !== undefined ? op.horizontal : ap.horizontal))) || '').trim().toLowerCase();
            const rawV = String((op.v !== undefined ? op.v : (ap.v !== undefined ? ap.v : (op.vertical !== undefined ? op.vertical : ap.vertical))) || '').trim().toLowerCase();
            const hAlign = (rawH === 'left' || rawH === 'center' || rawH === 'right') ? rawH : '';
            const vAlign = (rawV === 'top' || rawV === 'middle' || rawV === 'center' || rawV === 'bottom') ? (rawV === 'center' ? 'middle' : rawV) : '';
            if (!hAlign && !vAlign) {
                out.skippedOps.push('stack.align: missing h/v alignment');
                continue;
            }
            const cw = c.width;
            const ch = c.height;
            const rawMargin = op.margin !== undefined ? Number(op.margin) : (ap.margin !== undefined ? Number(ap.margin) : 0);
            const marginVal = (Number.isFinite(rawMargin) && rawMargin > 0) ? rawMargin : 0;
            const marginX = marginVal > 1 ? Math.min(Math.floor(cw * 0.4), Math.round(marginVal)) : Math.round(Math.min(0.4, marginVal) * cw);
            const marginY = marginVal > 1 ? Math.min(Math.floor(ch * 0.4), Math.round(marginVal)) : Math.round(Math.min(0.4, marginVal) * ch);
            const imgData = ctx.getImageData(0, 0, cw, ch);
            const px = imgData.data;
            let minX = cw;
            let minY = ch;
            let maxX = -1;
            let maxY = -1;
            for (let py = 0; py < ch; py++) {
                const rowOff = py * cw * 4;
                for (let pxIdx = 0; pxIdx < cw; pxIdx++) {
                    if (px[rowOff + pxIdx * 4 + 3] > 8) {
                        if (pxIdx < minX) minX = pxIdx;
                        if (pxIdx > maxX) maxX = pxIdx;
                        if (py < minY) minY = py;
                        if (py > maxY) maxY = py;
                    }
                }
            }
            if (maxX < minX || maxY < minY) {
                out.skippedOps.push('stack.align: layer is empty');
                continue;
            }
            const boxW = maxX - minX + 1;
            const boxH = maxY - minY + 1;
            let dstX = minX;
            let dstY = minY;
            if (hAlign === 'left')
                dstX = marginX;
            else if (hAlign === 'center')
                dstX = Math.round((cw - boxW) / 2);
            else if (hAlign === 'right')
                dstX = cw - marginX - boxW;
            if (vAlign === 'top')
                dstY = marginY;
            else if (vAlign === 'middle')
                dstY = Math.round((ch - boxH) / 2);
            else if (vAlign === 'bottom')
                dstY = ch - marginY - boxH;
            const dx = Math.round(dstX - minX);
            const dy = Math.round(dstY - minY);
            if (dx !== 0 || dy !== 0) {
                const tmp = document.createElement('canvas');
                tmp.width = cw;
                tmp.height = ch;
                const tc = tmp.getContext('2d');
                if (tc) {
                    tc.drawImage(c, 0, 0);
                    ctx.clearRect(0, 0, cw, ch);
                    ctx.drawImage(tmp, dx, dy);
                }
                if (tgt.layerOp && tgt.layerOp.dst_region) {
                    const clamp01 = (v) => Math.max(0, Math.min(1, v));
                    tgt.layerOp.dst_region = {
                        x1: clamp01((minX + dx) / cw),
                        y1: clamp01((minY + dy) / ch),
                        x2: clamp01((maxX + 1 + dx) / cw),
                        y2: clamp01((maxY + 1 + dy) / ch),
                    };
                }
            }
            lastId = tgt.shortId || tgt.id;
            clientMutated = true;
            out.appliedOps.push('stack.align(' + lastId + (hAlign ? ':' + hAlign : '') + (vAlign ? ':' + vAlign : '') + ')');
        }
        else if (opName === 'stack.clip_mask') {
            const tgt = resolveTarget(op.layer || op.target || op.id);
            if (!tgt || tgt.isBase || tgt.isBaseMask) {
                out.skippedOps.push('stack.clip_mask: invalid target');
                continue;
            }
            const clipVal = op.clip !== undefined ? op.clip : op.on;
            tgt.clip = clipVal !== undefined ? !!clipVal : !tgt.clip;
            lastId = tgt.shortId || tgt.id;
            clientMutated = true;
            out.appliedOps.push('stack.clip_mask(' + lastId + '=' + tgt.clip + ')');
        }
        else if (opName === 'stack.mask_attach') {
            const tgt = resolveTarget(op.layer || op.target || op.id);
            if (!tgt) {
                out.skippedOps.push('stack.mask_attach: target not found');
                continue;
            }
            tgt.layerOp = tgt.layerOp || {};
            if (Array.isArray(op.mask_shapes))
                tgt.layerOp.mask_shapes = op.mask_shapes.slice();
            if (op.region)
                tgt.layerOp.dst_region = imgStudioNormRefRegion(op.region) || tgt.layerOp.dst_region;
            const sums = imgStudioSummarizeLayerOp(tgt.layerOp);
            tgt.maskSummary = sums.maskSummary || 'attached';
            lastId = tgt.shortId || tgt.id;
            clientMutated = true;
            out.appliedOps.push('stack.mask_attach(' + lastId + ')');
        }
        else if (opName === 'style.clear') {
            const tgt = resolveTarget(op.layer || op.target || op.id);
            if (!tgt) {
                out.skippedOps.push('style.clear: target not found');
                continue;
            }
            tgt.styles = [];
            lastId = tgt.shortId || tgt.id;
            clientMutated = true;
            out.appliedOps.push('style.clear(' + lastId + ')');
        }
        else if (opName === 'draw.text') {
            const tgt = resolveTarget(op.layer || op.target || op.id);
            const c = ensureLayerCanvas(tgt);
            const ctx = c ? c.getContext('2d') : null;
            if (!ctx) {
                out.skippedOps.push('draw.text: canvas unavailable');
                continue;
            }
            const cw = c.width || bw;
            const ch = c.height || bh;
            const fs = Math.max(8, Math.min(256, Number(op.font_size || 32)));
            const ff = String(op.font_family || 'sans-serif');
            const x = (Number.isFinite(Number(op.x)) ? Number(op.x) : 0.1) * cw;
            const y = (Number.isFinite(Number(op.y)) ? Number(op.y) : 0.1) * ch;
            const maxW = Number.isFinite(Number(op.max_width)) ? Number(op.max_width) * cw : (cw - x - 16);
            const words = String(op.text || '').split(/\s+/);
            const lines = [];
            let curLine = '';
            ctx.save();
            ctx.font = fs + 'px ' + ff;
            ctx.textBaseline = 'top';
            words.forEach((word) => {
                const probe = curLine ? (curLine + ' ' + word) : word;
                if (maxW > 0 && curLine && typeof ctx.measureText === 'function' && ctx.measureText(probe).width > maxW) {
                    lines.push(curLine);
                    curLine = word;
                }
                else {
                    curLine = probe;
                }
            });
            if (curLine) lines.push(curLine);
            if (op.shadow_blur) {
                ctx.shadowColor = String(op.shadow_color || 'rgba(0,0,0,0.65)');
                ctx.shadowBlur = Math.max(0, Number(op.shadow_blur));
                ctx.shadowOffsetX = Number(op.shadow_dx || 0);
                ctx.shadowOffsetY = Number(op.shadow_dy || 3);
            }
            const lh = Math.round(fs * Number(op.line_height || 1.25));
            lines.forEach((ln, li) => {
                if (op.stroke) {
                    ctx.strokeStyle = String(op.stroke);
                    ctx.lineWidth = Math.max(1, Number(op.stroke_width || 2));
                    ctx.strokeText(ln, x, y + li * lh);
                }
                ctx.fillStyle = String(op.fill || '#ffffff');
                ctx.fillText(ln, x, y + li * lh);
            });
            ctx.restore();
            lastId = tgt.shortId || tgt.id;
            clientMutated = true;
            out.appliedOps.push('draw.text(' + lastId + ')');
        }
        else if (opName === 'draw.gradient' && !imgStudioShouldRouteToServer(opName, op)) {
            const tgt = resolveTarget(op.layer || op.target || op.id);
            const c = ensureLayerCanvas(tgt);
            const ctx = c ? c.getContext('2d') : null;
            if (!ctx) {
                out.skippedOps.push('draw.gradient: canvas unavailable');
                continue;
            }
            const cw = c.width || bw;
            const ch = c.height || bh;
            const isRadial = String(op.gradient_type || '').toLowerCase() === 'radial';
            const grad = isRadial && typeof ctx.createRadialGradient === 'function'
                ? ctx.createRadialGradient(cw / 2, ch / 2, 0, cw / 2, ch / 2, Math.max(cw, ch) * 0.6)
                : (typeof ctx.createLinearGradient === 'function'
                    ? ctx.createLinearGradient(0, 0, op.horizontal ? cw : 0, op.horizontal ? 0 : ch)
                    : null);
            if (grad) {
                const stops = Array.isArray(op.stops) && op.stops.length > 0
                    ? op.stops
                    : [{ pos: 0, color: String(op.from || 'rgba(0,0,0,0)') }, { pos: 1, color: String(op.to || 'rgba(0,0,0,0.65)') }];
                stops.forEach((st) => grad.addColorStop(Math.max(0, Math.min(1, Number(st.pos || 0))), String(st.color || '#000')));
                ctx.save();
                ctx.globalAlpha = Number.isFinite(Number(op.opacity)) ? Math.max(0, Math.min(1, Number(op.opacity))) : 1;
                ctx.fillStyle = grad;
                ctx.fillRect(0, 0, cw, ch);
                ctx.restore();
            }
            lastId = tgt.shortId || tgt.id;
            clientMutated = true;
            out.appliedOps.push('draw.gradient(' + lastId + ')');
        }
        else if ((opName === 'draw.stroke' && !imgStudioShouldRouteToServer(opName, op)) || opName === 'vector') {
            const tgt = resolveTarget(op.layer || op.target || op.id);
            const c = ensureLayerCanvas(tgt);
            const ctx = c ? c.getContext('2d') : null;
            if (!ctx) {
                out.skippedOps.push(opName + ': canvas unavailable');
                continue;
            }
            const shapes = Array.isArray(op.shapes) ? op.shapes : (Array.isArray(op.points) ? [{ type: 'polyline', points: op.points, stroke: op.stroke || op.color || '#38bdf8', stroke_width: op.stroke_width || 4 }] : []);
            imgStudioRenderLayerOpToCtx(ctx, { ...op, kind: 'vector', shapes: shapes }, c.width || bw, c.height || bh, null, null);
            lastId = tgt.shortId || tgt.id;
            clientMutated = true;
            out.appliedOps.push(opName + '(' + lastId + ')');
        }
        else if (opName === 'svg') {
            const san = imgStudioSanitizeSvg(op.svg || op.svg_markup || '');
            if (!san.ok) {
                out.skippedOps.push('svg: ' + san.error);
                continue;
            }
            const tgt = resolveTarget(op.layer || op.target || op.id);
            const c = ensureLayerCanvas(tgt);
            const ctx = c ? c.getContext('2d') : null;
            if (!ctx) {
                out.skippedOps.push('svg: canvas unavailable');
                continue;
            }
            const svgImg = await imgStudioRenderSvgToImage(san.svg);
            imgStudioRenderLayerOpToCtx(ctx, { ...op, kind: 'svg', svg: san.svg }, c.width || bw, c.height || bh, null, svgImg);
            lastId = tgt.shortId || tgt.id;
            clientMutated = true;
            out.appliedOps.push('svg(' + lastId + ')');
        }
        else if (opName === 'xform.crop' && !imgStudioShouldRouteToServer(opName, op)) {
            let reg = imgStudioNormRefRegion(op.region || op.dst_region);
            if (!reg && op.params && typeof op.params === 'object') {
                const p = op.params;
                const px = Number(p.x);
                const py = Number(p.y);
                const pw = Number(p.w);
                const ph = Number(p.h);
                if (Number.isFinite(px) && Number.isFinite(py) && Number.isFinite(pw) && Number.isFinite(ph) && pw > 0 && ph > 0)
                    reg = imgStudioNormRefRegion([px, py, px + pw, py + ph]);
            }
            if (!reg || !base) {
                out.skippedOps.push('xform.crop: invalid region');
                continue;
            }
            const sx = Math.round(reg.x1 * base.width);
            const sy = Math.round(reg.y1 * base.height);
            const sw = Math.max(16, Math.round((reg.x2 - reg.x1) * base.width));
            const sh = Math.max(16, Math.round((reg.y2 - reg.y1) * base.height));
            const tmp = document.createElement('canvas');
            tmp.width = sw;
            tmp.height = sh;
            const tc = tmp.getContext('2d');
            if (tc) {
                tc.drawImage(base, sx, sy, sw, sh, 0, 0, sw, sh);
                imgStudioResizeCanvasBuffers(sw, sh, { x: reg.x1, y: reg.y1, w: reg.x2 - reg.x1, h: reg.y2 - reg.y1 });
                const wEl = document.getElementById('img_width');
                const hEl = document.getElementById('img_height');
                if (wEl)
                    wEl.value = String(sw);
                if (hEl)
                    hEl.value = String(sh);
                if (typeof imgStudioSyncArPills === 'function')
                    imgStudioSyncArPills();
                const bc = base.getContext('2d');
                if (bc) {
                    bc.clearRect(0, 0, sw, sh);
                    bc.drawImage(tmp, 0, 0);
                }
            }
            clientMutated = true;
            out.appliedOps.push('xform.crop(' + sw + 'x' + sh + ')');
        }
        else if (opName === 'xform.basic' && !imgStudioShouldRouteToServer(opName, op)) {
            const tgt = resolveTarget(op.layer || op.target || op.id);
            const c = ensureLayerCanvas(tgt);
            const ctx = c ? c.getContext('2d') : null;
            if (!ctx) {
                out.skippedOps.push('xform.basic: canvas unavailable');
                continue;
            }
            const tmp = document.createElement('canvas');
            tmp.width = c.width;
            tmp.height = c.height;
            const tc = tmp.getContext('2d');
            if (tc) tc.drawImage(c, 0, 0);
            const p = op.params && typeof op.params === 'object' ? op.params : op;
            const mode = String(op.mode || op.action || '').toLowerCase();
            const flipH = mode === 'flip_h' || Number(p.flip_h || 0) !== 0;
            const flipV = mode === 'flip_v' || Number(p.flip_v || 0) !== 0;
            const deg = mode === 'rot_cw' ? 90 : (mode === 'rot_ccw' ? -90 : Number(p.rotate_deg || 0));
            const sx = Number.isFinite(Number(p.scale_x !== undefined ? p.scale_x : p.scale)) ? Number(p.scale_x !== undefined ? p.scale_x : p.scale) : 1;
            const sy = Number.isFinite(Number(p.scale_y !== undefined ? p.scale_y : p.scale)) ? Number(p.scale_y !== undefined ? p.scale_y : p.scale) : 1;
            const skX = Math.tan((Number(p.skew_x || 0)) * Math.PI / 180);
            const skY = Math.tan((Number(p.skew_y || 0)) * Math.PI / 180);
            ctx.save();
            ctx.clearRect(0, 0, c.width, c.height);
            ctx.translate(c.width / 2, c.height / 2);
            if (deg) ctx.rotate(deg * Math.PI / 180);
            if (skX || skY) ctx.transform(1, skY, skX, 1, 0, 0);
            ctx.scale(flipH ? -sx : sx, flipV ? -sy : sy);
            ctx.translate(-c.width / 2, -c.height / 2);
            ctx.drawImage(tmp, 0, 0);
            ctx.restore();
            const affectsAll = op.layer === 'all' || op.target === 'all';
            if (tgt && (tgt.isBase || affectsAll) && imgStudioMaskCtx && imgStudioMaskBuf) {
                const mTmp = document.createElement('canvas');
                mTmp.width = imgStudioMaskBuf.width;
                mTmp.height = imgStudioMaskBuf.height;
                const mtc = mTmp.getContext('2d');
                if (mtc) {
                    mtc.drawImage(imgStudioMaskBuf, 0, 0);
                    imgStudioMaskCtx.save();
                    imgStudioMaskCtx.clearRect(0, 0, imgStudioMaskBuf.width, imgStudioMaskBuf.height);
                    imgStudioMaskCtx.translate(imgStudioMaskBuf.width / 2, imgStudioMaskBuf.height / 2);
                    if (deg) imgStudioMaskCtx.rotate(deg * Math.PI / 180);
                    if (skX || skY) imgStudioMaskCtx.transform(1, skY, skX, 1, 0, 0);
                    imgStudioMaskCtx.scale(flipH ? -sx : sx, flipV ? -sy : sy);
                    imgStudioMaskCtx.translate(-imgStudioMaskBuf.width / 2, -imgStudioMaskBuf.height / 2);
                    imgStudioMaskCtx.drawImage(mTmp, 0, 0);
                    imgStudioMaskCtx.restore();
                    imgStudioMaskDirty = true;
                    if (typeof imgStudioRenderMaskOverlay === 'function')
                        imgStudioRenderMaskOverlay();
                }
            }
            lastId = tgt.shortId || tgt.id;
            clientMutated = true;
            out.appliedOps.push('xform.basic(' + (mode || 'affine') + ')');
        }
        else {
            out.skippedOps.push('unknown editor_op "' + (opName || '(empty)') + '"');
        }
        if (out.appliedOps.length > prevAppliedCount && clientMutated)
            dirtySinceServer = true;
    }
    if (serverBatch.length > 0) {
        const aborted = await flushServerBatch();
        if (aborted)
            return out;
    }
    if (dirtySinceServer && typeof imgStudioCanvasB64 === 'function')
        out.workingUri = imgStudioCanvasB64() || out.workingUri;
    if (!o.fromAiEdit && clientMutated)
        imgStudioManualEditRev++;
    out.lastLayerId = lastId;
    imgStudioCanvasRev++;
    if (typeof imgStudioCompositeLayersPreview === 'function')
        imgStudioCompositeLayersPreview();
    if (typeof imgStudioRenderLayersList === 'function')
        imgStudioRenderLayersList();
    if (typeof imgStudioRenderMaskOverlay === 'function')
        imgStudioRenderMaskOverlay();
    if (typeof imgStudioSyncUndoButtons === 'function')
        imgStudioSyncUndoButtons();
    return out;
}
async function imgStudioComposeReferenceCanvas(baseUri, ops, namedRefsMap, extraLayers) {
    const emptyRes = {
        dataUrl: String(baseUri || ''),
        protectedRegions: [],
        harmonizeRegions: [],
        appliedOps: [],
        skippedOps: [],
        createdLayers: [],
    };
    const merged = [];
    if (Array.isArray(ops))
        ops.forEach((o, i) => merged.push({ op: o, idx: i, z: Number.isFinite(Number(o && o.z_index)) ? Number(o.z_index) : i }));
    if (Array.isArray(extraLayers))
        extraLayers.forEach((o, i) => merged.push({ op: o, idx: merged.length + i, z: Number.isFinite(Number(o && o.z_index)) ? Number(o.z_index) : (merged.length + i) }));
    if (!baseUri || merged.length === 0)
        return emptyRes;
    merged.sort((a, b) => (a.z !== b.z) ? (a.z - b.z) : (a.idx - b.idx));
    const baseIm = await imgStudioLoadImageEl(baseUri);
    const bw = baseIm.naturalWidth || baseIm.width || 0;
    const bh = baseIm.naturalHeight || baseIm.height || 0;
    if (bw <= 0 || bh <= 0) {
        emptyRes.skippedOps.push('base image has 0x0 dimensions');
        return emptyRes;
    }
    const out = document.createElement('canvas');
    out.width = bw;
    out.height = bh;
    const ctx = out.getContext('2d');
    if (!ctx) {
        emptyRes.skippedOps.push('2d canvas context unavailable');
        return emptyRes;
    }
    ctx.drawImage(baseIm, 0, 0, bw, bh);
    const refs = (namedRefsMap && typeof namedRefsMap === 'object') ? namedRefsMap : {};
    const protectedRegions = [];
    const harmonizeRegions = [];
    const appliedOps = [];
    const skippedOps = [];
    const createdLayers = [];
    const limited = merged.slice(0, 12);
    if (merged.length > 12)
        skippedOps.push((merged.length - 12) + ' extra layer(s) exceeded max 12');
    for (let idx = 0; idx < limited.length; idx++) {
        const op = limited[idx].op;
        const tag = 'op #' + (idx + 1);
        if (!op || typeof op !== 'object') {
            skippedOps.push(tag + ': invalid op object');
            continue;
        }
        const kind = String(op.kind || (op.ref ? 'ref' : (op.svg ? 'svg' : (Array.isArray(op.shapes) ? 'vector' : 'ref')))).trim().toLowerCase();
        let srcIm = null;
        let safeSvgImg = null;
        let srcReg = null;
        let refEntry = null;
        let rawRef = String(op.ref || '').trim();
        const hasDstRegInput = op.dst_region !== undefined && op.dst_region !== null;
        const explicitDstReg = hasDstRegInput ? imgStudioNormRefRegion(op.dst_region) : null;
        if (hasDstRegInput && !explicitDstReg) {
            skippedOps.push(tag + ' (' + (rawRef || kind) + '): invalid dst_region (must be normalized 0..1)');
            continue;
        }
        let maskCropReg = null;
        if (kind === 'ref' || kind === 'image') {
            const refLow = rawRef.toLowerCase();
            let srcUri = '';
            const isBaseAlias = refLow === 'original' || refLow === 'latest' || refLow === 'input' || refLow === 'current' || refLow === 'base' || refLow === 'l0' || refLow === 'layer_base';
            if (refLow === 'original')
                srcUri = refs.__original || baseUri;
            else if (refLow === 'latest' || refLow === 'input' || refLow === 'current' || refLow === 'base' || refLow === 'l0' || refLow === 'layer_base')
                srcUri = refs.__latest || baseUri;
            else if (rawRef) {
                refEntry = refs[imgStudioSanitizeRefName(rawRef)] || null;
                if (refEntry) {
                    srcUri = refEntry.fullUri || refEntry.uri || '';
                }
                else if (/^l\d+$/.test(refLow) && typeof imgStudioFindLayerById === 'function') {
                    const matchedLayer = imgStudioFindLayerById(rawRef, '');
                    if (matchedLayer) {
                        if (matchedLayer.isBase || matchedLayer.id === 'layer_base')
                            srcUri = refs.__latest || baseUri;
                        else if (matchedLayer.canvas && typeof matchedLayer.canvas.toDataURL === 'function')
                            srcUri = matchedLayer.canvas.toDataURL('image/png');
                    }
                }
            }
            if (!srcUri) {
                skippedOps.push(tag + ': unknown ref "' + (rawRef || '(empty)') + '"');
                continue;
            }
            const hasSrcRegInput = op.src_region !== undefined && op.src_region !== null;
            srcReg = hasSrcRegInput ? imgStudioNormRefRegion(op.src_region) : null;
            if (hasSrcRegInput && !srcReg) {
                skippedOps.push(tag + ' (' + rawRef + '): invalid src_region (must be normalized 0..1)');
                continue;
            }
            const storedReg = (refEntry && refEntry.region) ? imgStudioNormRefRegion(refEntry.region) : null;
            // Default base-image alias ops with a non-full dst_region and no src_region to extract that exact region in place.
            if (!srcReg && !storedReg && isBaseAlias && imgStudioIsNonFullCrop(explicitDstReg)) {
                srcReg = explicitDstReg;
            }
            const hasMaskShapes = Array.isArray(op.mask_shapes) && op.mask_shapes.length > 0;
            if (!srcReg && !explicitDstReg && !storedReg && !hasMaskShapes && refEntry && refEntry.userAttached) {
                skippedOps.push(tag + ' (' + rawRef + '): missing src_region/dst_region (refused full-canvas overwrite)');
                continue;
            }
            let drawUri = srcUri;
            if (srcReg) {
                drawUri = await imgStudioCropRegionDataUrl(srcUri, srcReg);
                maskCropReg = srcReg;
            }
            else if (refEntry && refEntry.uri) {
                drawUri = refEntry.uri;
                if (storedReg && refEntry.fullUri && refEntry.uri !== refEntry.fullUri)
                    maskCropReg = storedReg;
            }
            srcIm = await imgStudioLoadImageEl(drawUri);
        }
        else if (kind === 'svg') {
            const san = imgStudioSanitizeSvg(op.svg || op.svg_markup || '');
            if (!san.ok) {
                skippedOps.push(tag + ' (svg): ' + san.error);
                continue;
            }
            safeSvgImg = await imgStudioRenderSvgToImage(san.svg);
            if (!rawRef)
                rawRef = 'svg';
        }
        else if (kind === 'vector' || kind === 'text') {
            if (!Array.isArray(op.shapes) || op.shapes.length === 0) {
                skippedOps.push(tag + ' (' + kind + '): missing shapes[]');
                continue;
            }
            if (!rawRef)
                rawRef = kind;
        }
        else if (kind === 'adjustment') {
            if (!rawRef)
                rawRef = 'adjust';
        }
        else {
            skippedOps.push(tag + ': unsupported layer kind "' + kind + '"');
            continue;
        }
        const storedReg = (refEntry && refEntry.region) ? imgStudioNormRefRegion(refEntry.region) : null;
        const dstReg = explicitDstReg || srcReg || storedReg || { x1: 0, y1: 0, x2: 1, y2: 1 };
        // Remap full-image [0..1] mask_shapes into crop-local [0..1] space without mutating op.mask_shapes.
        const renderMaskShapes = (maskCropReg && Array.isArray(op.mask_shapes) && op.mask_shapes.length > 0)
            ? imgStudioRemapMaskShapesToCrop(op.mask_shapes, maskCropReg)
            : op.mask_shapes;
        const normOp = { ...op, kind: kind, dst_region: dstReg, mask_shapes: renderMaskShapes };
        const layerCanvas = imgStudioRenderLayerOpToCtx(ctx, normOp, bw, bh, srcIm, safeSvgImg);
        if (!layerCanvas) {
            skippedOps.push(tag + ' (' + (rawRef || kind) + '): render failed');
            continue;
        }
        const blendKey = imgStudioNormBlendKey(op.blend_mode || op.blend || 'normal');
        const opacity = Math.max(0, Math.min(1, Number.isFinite(Number(op.opacity)) ? Number(op.opacity) : 1.0));
        const isProtected = op.protect === true;
        if (kind !== 'adjustment') {
            if (isProtected)
                protectedRegions.push(dstReg);
            else
                harmonizeRegions.push(dstReg);
        }
        const sums = imgStudioSummarizeLayerOp(op);
        const layerEntry = {
            id: 'layer_ai_' + (imgStudioNextLayerId++),
            name: String(op.name || (kind === 'ref' ? ('AI Ref: ' + rawRef) : ('AI ' + kind + ' #' + (idx + 1)))),
            type: kind === 'vector' || kind === 'text' ? 'vector' : (kind === 'svg' ? 'svg' : (kind === 'adjustment' ? 'adjustment' : 'raster')),
            kind: kind,
            visible: op.visible !== false,
            opacity: opacity,
            blend: blendKey,
            isBase: false,
            isBaseMask: false,
            aiGenerated: true,
            canvas: layerCanvas,
            maskSummary: sums.maskSummary,
            transformSummary: sums.transformSummary,
            colorSummary: sums.colorSummary,
            layerOp: normOp,
        };
        createdLayers.push(layerEntry);
        appliedOps.push({
            ref: rawRef || kind,
            kind: kind,
            src_region: srcReg,
            dst_region: dstReg,
            mask_shapes: Array.isArray(op.mask_shapes) ? op.mask_shapes : null,
            cutout_bg: op.cutout_bg === true,
            blend_mode: blendKey,
            protect: isProtected,
            opacity: opacity,
            feather: Number.isFinite(Number(op.feather)) ? Math.round(Number(op.feather)) : 16,
        });
    }
    if (createdLayers.length > 0 && Array.isArray(imgStudioLayers)) {
        if (typeof imgStudioEnsureLayers === 'function')
            imgStudioEnsureLayers();
        imgStudioLayers = imgStudioLayers.filter((l) => !(l && l.aiGenerated));
        createdLayers.forEach((l) => imgStudioLayers.push(l));
        const layersDrawer = document.getElementById('img_drawer_layers');
        if (layersDrawer)
            layersDrawer.open = true;
        if (typeof imgStudioCompositeLayersPreview === 'function')
            imgStudioCompositeLayersPreview();
        if (typeof imgStudioRenderLayersList === 'function')
            imgStudioRenderLayersList();
    }
    return {
        dataUrl: appliedOps.length > 0 ? out.toDataURL('image/png') : String(baseUri || ''),
        protectedRegions: protectedRegions,
        harmonizeRegions: harmonizeRegions,
        appliedOps: appliedOps,
        skippedOps: skippedOps,
        createdLayers: createdLayers,
    };
}
function imgStudioUnionHarmonizeMaskRegions(harmonizeRegions) {
    if (!Array.isArray(harmonizeRegions) || harmonizeRegions.length === 0)
        return 0;
    const canvas = document.getElementById('img_canvas');
    const iw = (canvas && canvas.width > 0) ? canvas.width : (imgStudioMaskBuf ? imgStudioMaskBuf.width : 0);
    const ih = (canvas && canvas.height > 0) ? canvas.height : (imgStudioMaskBuf ? imgStudioMaskBuf.height : 0);
    if (iw <= 0 || ih <= 0)
        return 0;
    if (!imgStudioMaskBuf) {
        imgStudioMaskBuf = document.createElement('canvas');
        imgStudioMaskCtx = imgStudioMaskBuf.getContext('2d');
    }
    if (imgStudioMaskBuf.width !== iw || imgStudioMaskBuf.height !== ih) {
        imgStudioMaskBuf.width = iw;
        imgStudioMaskBuf.height = ih;
        if (imgStudioMaskCtx) {
            imgStudioMaskCtx.lineCap = 'round';
            imgStudioMaskCtx.lineJoin = 'round';
        }
    }
    if (!imgStudioMaskCtx)
        return 0;
    const mfEl = document.getElementById('img_mask_feather');
    const serverFeatherVal = mfEl ? imgStudioIntOr(mfEl.value, 0) : 0;
    let count = 0;
    imgStudioMaskCtx.save();
    imgStudioMaskCtx.globalCompositeOperation = 'source-over';
    imgStudioMaskCtx.fillStyle = '#ffffff';
    harmonizeRegions.forEach((raw) => {
        const reg = imgStudioNormRefRegion(raw);
        if (!reg)
            return;
        const x = Math.max(0, reg.x1 * iw);
        const y = Math.max(0, reg.y1 * ih);
        const w = Math.max(1, Math.min(iw - x, (reg.x2 - reg.x1) * iw));
        const h = Math.max(1, Math.min(ih - y, (reg.y2 - reg.y1) * ih));
        if (serverFeatherVal <= 0) {
            const pad = Math.min(18, Math.max(4, Math.min(w, h) * 0.08));
            for (let step = 3; step >= 1; step--) {
                const ex = pad * (step / 3);
                const px = Math.max(0, x - ex);
                const py = Math.max(0, y - ex);
                const pw = Math.min(iw, x + w + ex) - px;
                const ph = Math.min(ih, y + h + ex) - py;
                imgStudioMaskCtx.globalAlpha = 0.24 / step;
                imgStudioTraceRoundedMaskRect(imgStudioMaskCtx, px, py, pw, ph, Math.min(pw, ph) * 0.18);
                imgStudioMaskCtx.fill();
            }
        }
        imgStudioMaskCtx.globalAlpha = 1.0;
        imgStudioTraceRoundedMaskRect(imgStudioMaskCtx, x, y, w, h, Math.min(w, h) * 0.18);
        imgStudioMaskCtx.fill();
        count++;
    });
    imgStudioMaskCtx.restore();
    if (count > 0) {
        const baseMaskLayer = Array.isArray(imgStudioLayers) ? imgStudioLayers.find((l) => l && l.isBaseMask) : null;
        if (baseMaskLayer)
            baseMaskLayer.visible = true;
        imgStudioAutoMaskApplied = true;
        imgStudioMaskDirty = true;
        imgStudioRenderMaskOverlay();
    }
    return count;
}
function imgStudioSubtractProtectedMaskRegions(protectedRegions) {
    if (!Array.isArray(protectedRegions) || protectedRegions.length === 0)
        return 0;
    if (!imgStudioMaskCtx || !imgStudioMaskBuf || imgStudioMaskBuf.width <= 0 || imgStudioMaskBuf.height <= 0)
        return 0;
    const mw = imgStudioMaskBuf.width;
    const mh = imgStudioMaskBuf.height;
    let count = 0;
    imgStudioMaskCtx.save();
    imgStudioMaskCtx.globalCompositeOperation = 'destination-out';
    imgStudioMaskCtx.fillStyle = '#ffffff';
    protectedRegions.forEach((raw) => {
        const reg = imgStudioNormRefRegion(raw);
        if (!reg)
            return;
        const x = Math.max(0, Math.round(reg.x1 * mw));
        const y = Math.max(0, Math.round(reg.y1 * mh));
        const w = Math.max(1, Math.min(mw - x, Math.round((reg.x2 - reg.x1) * mw)));
        const h = Math.max(1, Math.min(mh - y, Math.round((reg.y2 - reg.y1) * mh)));
        imgStudioMaskCtx.fillRect(x, y, w, h);
        count++;
    });
    imgStudioMaskCtx.restore();
    if (count > 0) {
        imgStudioMaskDirty = true;
        imgStudioRenderMaskOverlay();
    }
    return count;
}
function imgStudioRecordAiEditIteration(uri, roundNum, passNum) {
    if (!uri)
        return;
    if (!Array.isArray(imgStudioAiEditChat.iterations))
        imgStudioAiEditChat.iterations = [];
    const last = imgStudioAiEditChat.iterations[imgStudioAiEditChat.iterations.length - 1];
    if (last && last.uri === uri)
        return;
    imgStudioAiEditChat.iterations.push({
        uri: uri,
        round: roundNum,
        pass: passNum,
        label: 'R' + roundNum + 'P' + passNum,
    });
    if (imgStudioAiEditChat.iterations.length > 8)
        imgStudioAiEditChat.iterations = imgStudioAiEditChat.iterations.slice(-8);
}
function imgStudioDrawRefMaskOverlay(ovCanvas, region, maskShapes) {
    if (!ovCanvas)
        return;
    const w = ovCanvas.width || 48;
    const h = ovCanvas.height || 48;
    const ctx = ovCanvas.getContext('2d');
    if (!ctx)
        return;
    ctx.clearRect(0, 0, w, h);
    const hasShapes = Array.isArray(maskShapes) && maskShapes.length > 0;
    const reg = region ? imgStudioNormRefRegion(region) : null;
    if (!hasShapes && !reg)
        return;
    // Dim masked-out area, then punch out the kept cutout region/shapes cleanly.
    ctx.save();
    ctx.fillStyle = 'rgba(2, 6, 23, 0.62)';
    ctx.fillRect(0, 0, w, h);
    ctx.globalCompositeOperation = 'destination-out';
    ctx.fillStyle = '#ffffff';
    if (hasShapes) {
        maskShapes.forEach((sh) => {
            if (imgStudioTraceMaskShape(ctx, sh, w, h) === true)
                ctx.fill();
        });
    }
    else if (reg) {
        ctx.fillRect(reg.x1 * w, reg.y1 * h, Math.max(1, (reg.x2 - reg.x1) * w), Math.max(1, (reg.y2 - reg.y1) * h));
    }
    ctx.restore();
    // Draw bright cyan outline around the kept cutout / selected region.
    ctx.save();
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.95)';
    ctx.lineWidth = Math.max(1.25, Math.min(3, w / 48));
    if (hasShapes) {
        maskShapes.forEach((sh) => {
            if (imgStudioTraceMaskShape(ctx, sh, w, h) === true)
                ctx.stroke();
        });
    }
    else if (reg) {
        ctx.strokeRect(reg.x1 * w + 0.5, reg.y1 * h + 0.5, Math.max(1, (reg.x2 - reg.x1) * w - 1), Math.max(1, (reg.y2 - reg.y1) * h - 1));
    }
    ctx.restore();
}
function imgStudioOpenRefPreviewModal(name, srcUri, region, maskShapes, metaText) {
    const modal = document.getElementById('img_ref_preview_modal');
    if (!modal) {
        const outImg = document.getElementById('img_output');
        if (outImg) {
            outImg.src = srcUri;
            outImg.style.display = 'block';
        }
        return;
    }
    const title = document.getElementById('img_ref_preview_title');
    const meta = document.getElementById('img_ref_preview_meta');
    const img = document.getElementById('img_ref_preview_img');
    const ov = document.getElementById('img_ref_preview_mask_canvas');
    if (title)
        title.textContent = name || 'Reference Preview';
    if (meta)
        meta.textContent = metaText || '';
    if (img) {
        img.onload = () => {
            if (ov) {
                ov.width = img.naturalWidth || 320;
                ov.height = img.naturalHeight || 320;
                imgStudioDrawRefMaskOverlay(ov, region, maskShapes);
            }
        };
        img.src = imgStudioSafeDataUrl(srcUri);
    }
    modal.classList.add('open');
}
function imgStudioFindComposeMaskForRef(refName) {
    const cm = imgStudioAiEditChat && imgStudioAiEditChat.lastComposeMeta;
    const ops = (cm && Array.isArray(cm.appliedOps)) ? cm.appliedOps : [];
    const target = String(refName || '').trim().toLowerCase();
    for (let i = ops.length - 1; i >= 0; i--) {
        const op = ops[i];
        if (op && String(op.ref || '').trim().toLowerCase() === target) {
            if ((Array.isArray(op.mask_shapes) && op.mask_shapes.length > 0) || op.src_region || op.cutout_bg === true)
                return { src_region: op.src_region || null, mask_shapes: op.mask_shapes || null, cutout_bg: op.cutout_bg === true };
        }
    }
    return null;
}
function imgStudioRenderAiEditRefs() {
    imgStudioSyncExtraNamedRefs();
    const listEl = document.getElementById('img_ai_edit_refs_list');
    const hintEl = document.getElementById('img_ai_edit_refs_hint');
    const savedRefs = imgStudioAiEditChat.namedRefs.filter((nr) => nr && !nr.userAttached);
    if (hintEl) {
        const parts = [];
        if (imgStudioExtraRefs.length > 0)
            parts.push(imgStudioExtraRefs.length + '/' + IMG_STUDIO_MAX_EXTRA_REFS + ' uploads');
        if (savedRefs.length > 0)
            parts.push(savedRefs.length + ' saved');
        hintEl.textContent = parts.join(' · ');
    }
    if (!listEl)
        return;
    listEl.innerHTML = '';
    if (imgStudioAiEditChat.originalSourceUri) {
        const chip = document.createElement('div');
        chip.className = 'img-studio-ai-ref-chip orig';
        chip.title = 'Session original source image';
        const img = document.createElement('img');
        img.className = 'img-studio-ai-ref-thumb';
        img.alt = 'Original source';
        img.src = imgStudioSafeDataUrl(imgStudioAiEditChat.originalSourceUri);
        const lbl = document.createElement('span');
        lbl.className = 'img-studio-ai-ref-lbl';
        lbl.textContent = 'Original';
        chip.append(img, lbl);
        listEl.appendChild(chip);
    }
    if (imgStudioAiEditChat.composedPreviewUri) {
        const chip = document.createElement('div');
        chip.className = 'img-studio-ai-ref-chip composed';
        chip.title = 'Click to preview the latest composed reference canvas';
        const img = document.createElement('img');
        img.className = 'img-studio-ai-ref-thumb';
        img.alt = 'Composed canvas';
        img.src = imgStudioSafeDataUrl(imgStudioAiEditChat.composedPreviewUri);
        const lbl = document.createElement('span');
        lbl.className = 'img-studio-ai-ref-lbl';
        lbl.textContent = 'Composed';
        chip.append(img, lbl);
        chip.addEventListener('click', () => {
            const outImg = document.getElementById('img_output');
            if (outImg) {
                outImg.src = imgStudioAiEditChat.composedPreviewUri;
                outImg.style.display = 'block';
            }
            imgStudioSetStatus('previewing composed reference canvas', undefined, false);
        });
        listEl.appendChild(chip);
    }
    const iters = Array.isArray(imgStudioAiEditChat.iterations) ? imgStudioAiEditChat.iterations : [];
    iters.forEach((it) => {
        if (!it || !it.uri)
            return;
        const chip = document.createElement('div');
        chip.className = 'img-studio-ai-ref-chip iter' + (it.uri === imgStudioAiEditChat.latestOutputUri ? ' active' : '');
        chip.title = 'Click to use ' + it.label + ' as active output base for follow-up';
        const img = document.createElement('img');
        img.className = 'img-studio-ai-ref-thumb';
        img.alt = it.label;
        img.src = imgStudioSafeDataUrl(it.uri);
        const lbl = document.createElement('span');
        lbl.className = 'img-studio-ai-ref-lbl';
        lbl.textContent = it.label;
        const saveBtn = document.createElement('button');
        saveBtn.type = 'button';
        saveBtn.className = 'img-studio-ai-ref-save';
        saveBtn.textContent = 'Save';
        saveBtn.title = 'Save ' + it.label + ' as a named reference';
        saveBtn.addEventListener('click', (ev) => {
            ev.stopPropagation();
            const defName = 'iter_' + String(it.label || 'out').toLowerCase();
            const raw = (typeof window !== 'undefined' && typeof window.prompt === 'function')
                ? window.prompt('Reference name (letters, numbers, _, -):', defName)
                : defName;
            if (raw === null)
                return;
            const clean = imgStudioSanitizeRefName(raw) || defName;
            imgStudioUpsertNamedRef({ name: clean, uri: it.uri, fullUri: it.uri, region: null, note: 'Saved from ' + it.label, pass: it.pass || 0, userAttached: false });
            imgStudioRenderAiEditRefs();
            if (typeof imgStudioRenderCnUnits === 'function')
                imgStudioRenderCnUnits();
            imgStudioSetStatus('saved ref "' + clean + '"', undefined, false);
        });
        chip.addEventListener('click', () => {
            imgStudioAiEditChat.latestOutputUri = it.uri;
            const outImg = document.getElementById('img_output');
            if (outImg) {
                outImg.src = it.uri;
                outImg.style.display = 'block';
            }
            imgStudioRenderAiEditRefs();
            imgStudioRenderAiEditChat();
            imgStudioSetStatus('selected ' + it.label + ' as follow-up base', undefined, false);
        });
        chip.append(img, lbl, saveBtn);
        listEl.appendChild(chip);
    });
    savedRefs.forEach((nr) => {
        const chip = document.createElement('div');
        const opMask = imgStudioFindComposeMaskForRef(nr.name);
        const effRegion = (opMask && opMask.src_region) || nr.region || null;
        const effShapes = (opMask && opMask.mask_shapes) || null;
        const hasOverlay = !!(effRegion || (Array.isArray(effShapes) && effShapes.length > 0));
        chip.className = 'img-studio-ai-ref-chip saved' + (hasOverlay ? ' masked' : '');
        chip.title = (nr.note ? (nr.name + ' — ' + nr.note) : nr.name) + ' (click to preview)';
        const thumbWrap = document.createElement('span');
        thumbWrap.className = 'img-studio-ai-ref-thumb-wrap';
        const img = document.createElement('img');
        img.className = 'img-studio-ai-ref-thumb';
        img.alt = nr.name;
        img.src = imgStudioSafeDataUrl(nr.uri || nr.fullUri);
        thumbWrap.appendChild(img);
        if (hasOverlay) {
            const ov = document.createElement('canvas');
            ov.className = 'img-studio-ai-ref-mask-ov';
            ov.width = 48;
            ov.height = 48;
            imgStudioDrawRefMaskOverlay(ov, effRegion, effShapes);
            thumbWrap.appendChild(ov);
        }
        const lbl = document.createElement('span');
        lbl.className = 'img-studio-ai-ref-lbl';
        lbl.textContent = nr.name;
        chip.append(thumbWrap, lbl);
        if ((Array.isArray(effShapes) && effShapes.length > 0) || (opMask && opMask.cutout_bg === true)) {
            const bdg = document.createElement('span');
            bdg.className = 'img-studio-ai-ref-badge';
            bdg.textContent = 'Cutout';
            chip.appendChild(bdg);
        }
        else if (effRegion) {
            const bdg = document.createElement('span');
            bdg.className = 'img-studio-ai-ref-badge';
            bdg.textContent = 'Masked';
            chip.appendChild(bdg);
        }
        const rm = document.createElement('button');
        rm.type = 'button';
        rm.className = 'img-studio-ai-ref-rm';
        rm.textContent = '×';
        rm.title = 'Remove named reference';
        rm.addEventListener('click', (ev) => {
            ev.stopPropagation();
            imgStudioAiEditChat.namedRefs = imgStudioAiEditChat.namedRefs.filter((x) => !(x && x.name === nr.name && !x.userAttached));
            imgStudioRenderAiEditRefs();
            if (typeof imgStudioRenderCnUnits === 'function')
                imgStudioRenderCnUnits();
        });
        chip.addEventListener('click', () => {
            const previewUri = (hasOverlay && nr.fullUri) ? nr.fullUri : (nr.uri || nr.fullUri);
            if (hasOverlay) {
                const desc = (Array.isArray(effShapes) && effShapes.length > 0 ? (effShapes.length + ' cutout shape(s)') : ('Region ' + imgStudioFormatRegionTag(effRegion)));
                imgStudioOpenRefPreviewModal(nr.name, previewUri, effRegion, effShapes, nr.note ? (nr.note + ' · ' + desc) : desc);
            }
            else {
                const outImg = document.getElementById('img_output');
                if (outImg) {
                    outImg.src = previewUri;
                    outImg.style.display = 'block';
                }
            }
            imgStudioSetStatus('previewing ref "' + nr.name + '"', undefined, false);
        });
        chip.appendChild(rm);
        listEl.appendChild(chip);
    });
    imgStudioExtraRefs.slice(0, IMG_STUDIO_MAX_EXTRA_REFS).forEach((r, idx) => {
        const refId = 'ref_' + (idx + 1);
        const opMask = imgStudioFindComposeMaskForRef(refId);
        const effRegion = (opMask && opMask.src_region) || null;
        const effShapes = (opMask && opMask.mask_shapes) || null;
        const hasOverlay = !!(effRegion || (Array.isArray(effShapes) && effShapes.length > 0));
        const chip = document.createElement('div');
        chip.className = 'img-studio-ai-ref-chip' + (hasOverlay ? ' masked' : '');
        chip.title = refId + (r.name ? (': ' + r.name) : '') + (hasOverlay ? ' (click to preview mask)' : '');
        const thumbWrap = document.createElement('span');
        thumbWrap.className = 'img-studio-ai-ref-thumb-wrap';
        const img = document.createElement('img');
        img.className = 'img-studio-ai-ref-thumb';
        img.alt = r.name || refId;
        img.src = imgStudioSafeDataUrl(r.dataUrl);
        thumbWrap.appendChild(img);
        if (hasOverlay) {
            const ov = document.createElement('canvas');
            ov.className = 'img-studio-ai-ref-mask-ov';
            ov.width = 48;
            ov.height = 48;
            imgStudioDrawRefMaskOverlay(ov, effRegion, effShapes);
            thumbWrap.appendChild(ov);
        }
        const lbl = document.createElement('span');
        lbl.className = 'img-studio-ai-ref-lbl';
        lbl.textContent = refId;
        chip.append(thumbWrap, lbl);
        if (hasOverlay || (opMask && opMask.cutout_bg === true)) {
            const bdg = document.createElement('span');
            bdg.className = 'img-studio-ai-ref-badge';
            bdg.textContent = ((Array.isArray(effShapes) && effShapes.length > 0) || (opMask && opMask.cutout_bg === true)) ? 'Cutout' : 'Masked';
            chip.appendChild(bdg);
        }
        chip.addEventListener('click', () => {
            if (hasOverlay) {
                const desc = (Array.isArray(effShapes) && effShapes.length > 0 ? (effShapes.length + ' cutout shape(s)') : ('Region ' + imgStudioFormatRegionTag(effRegion)));
                imgStudioOpenRefPreviewModal(refId + (r.name ? (' · ' + r.name) : ''), r.dataUrl, effRegion, effShapes, desc);
            }
        });
        const rm = document.createElement('button');
        rm.type = 'button';
        rm.className = 'img-studio-ai-ref-rm';
        rm.textContent = '×';
        rm.title = 'Remove reference';
        rm.addEventListener('click', (ev) => {
            ev.stopPropagation();
            imgStudioExtraRefs = imgStudioExtraRefs.filter((x) => x.id !== r.id);
            imgStudioRenderAiEditRefs();
            if (typeof imgStudioRenderCnUnits === 'function')
                imgStudioRenderCnUnits();
        });
        chip.appendChild(rm);
        listEl.appendChild(chip);
    });
}
function imgStudioAddExtraRefFiles(fileList) {
    const files = Array.from(fileList || []);
    const remaining = IMG_STUDIO_MAX_EXTRA_REFS - imgStudioExtraRefs.length;
    if (remaining <= 0) {
        imgStudioSetStatus('max ' + IMG_STUDIO_MAX_EXTRA_REFS + ' reference images reached', undefined, true);
        return;
    }
    const batch = files.slice(0, remaining);
    if (files.length > remaining)
        imgStudioSetStatus('attached first ' + remaining + ' reference(s) (max ' + IMG_STUDIO_MAX_EXTRA_REFS + ')', undefined, false);
    batch.forEach((f) => {
        imgStudioReadImageFileAsDataUrl(f, (dataUrl) => {
            if (imgStudioExtraRefs.length >= IMG_STUDIO_MAX_EXTRA_REFS)
                return;
            imgStudioExtraRefs.push({
                id: imgStudioNextExtraRefId++,
                name: String(f.name || ('Ref ' + imgStudioNextExtraRefId)),
                dataUrl: dataUrl,
            });
            imgStudioRenderAiEditRefs();
            if (typeof imgStudioRenderCnUnits === 'function')
                imgStudioRenderCnUnits();
        });
    });
}
function imgStudioAiEditChatHistoryPayload(turns) {
    const src = Array.isArray(turns) ? turns : [];
    return src.slice(-32)
        .filter((t) => t && (t.role === 'user' || t.role === 'assistant') && typeof t.text === 'string' && t.text.trim())
        .map((t) => ({ role: t.role, text: t.text.trim() }));
}
function imgStudioRenderAiEditChat() {
    const logEl = document.getElementById('img_ai_edit_chat_log');
    if (logEl) {
        logEl.innerHTML = '';
        imgStudioAiEditChat.turns.forEach((t) => {
            if (!t || !t.text)
                return;
            const role = t.role === 'user' ? 'user' : 'assistant';
            const msg = document.createElement('div');
            msg.className = 'img-studio-ai-chat-msg ' + role;
            const head = document.createElement('div');
            head.className = 'img-studio-ai-chat-head';
            const who = document.createElement('span');
            who.textContent = role === 'user' ? 'You' : 'AI Edit';
            head.appendChild(who);
            if (t.meta) {
                const meta = document.createElement('span');
                meta.textContent = String(t.meta);
                head.appendChild(meta);
            }
            const body = document.createElement('div');
            body.className = 'img-studio-ai-chat-body';
            body.textContent = String(t.text);
            msg.appendChild(head);
            msg.appendChild(body);
            logEl.appendChild(msg);
        });
        logEl.scrollTop = logEl.scrollHeight;
    }
    const badge = document.getElementById('img_ai_edit_round_badge');
    const resetBtn = document.getElementById('img_ai_edit_chat_reset_btn');
    const restoreOrigBtn = document.getElementById('img_ai_edit_restore_orig_btn');
    const runBtn = document.getElementById('img_ai_edit_run_btn');
    if (badge) {
        if (imgStudioAiEditChat.active && imgStudioAiEditChat.round > 0) {
            badge.textContent = 'Round ' + imgStudioAiEditChat.round;
            badge.style.display = 'inline-flex';
        }
        else {
            badge.textContent = '';
            badge.style.display = 'none';
        }
    }
    const savedRefsNow = Array.isArray(imgStudioAiEditChat.namedRefs)
        ? imgStudioAiEditChat.namedRefs.filter((nr) => nr && !nr.userAttached)
        : [];
    const aiLayersNow = Array.isArray(imgStudioLayers)
        ? imgStudioLayers.filter((l) => l && l.aiGenerated)
        : [];
    if (restoreOrigBtn) {
        restoreOrigBtn.style.display = imgStudioAiEditChat.originalSourceUri ? 'inline-flex' : 'none';
    }
    if (resetBtn) {
        const hasAnyAiState = imgStudioAiEditChat.active
            || imgStudioAiEditChat.turns.length > 0
            || (Array.isArray(imgStudioAiEditChat.workflowPlan) && imgStudioAiEditChat.workflowPlan.length > 0)
            || savedRefsNow.length > 0
            || imgStudioAutoMaskApplied
            || aiLayersNow.length > 0;
        resetBtn.style.display = hasAnyAiState ? 'inline-flex' : 'none';
    }
    if (runBtn) {
        if (imgStudioAiEditChat.pendingPlan)
            runBtn.textContent = 'Run Planned Workflow';
        else if (imgStudioAiEditChat.active && imgStudioAiEditChat.latestOutputUri)
            runBtn.textContent = 'Send Follow-up';
        else
            runBtn.textContent = 'AI Edit';
    }
}
function imgStudioResetAiEditChat() {
    imgStudioAiEditChat = {
        active: false,
        round: 0,
        originalInstruction: '',
        originalPrompt: '',
        originalSourceUri: '',
        originalSourceManualRev: 0,
        latestOutputUri: '',
        composedPreviewUri: '',
        lastComposeMeta: null,
        iterations: [],
        namedRefs: [],
        workflowPlan: [],
        currentStepIndex: 0,
        pendingPlan: null,
        turns: [],
    };
    imgStudioResetUserEditedFlags();
    imgStudioSyncExtraNamedRefs();
    imgStudioRenderWorkflowPlan();
    imgStudioRenderAiEditRefs();
    imgStudioRenderAiEditChat();
    if (typeof imgStudioRenderCnUnits === 'function')
        imgStudioRenderCnUnits();
}
// ---------- Agentic Image Edit Chat (POST /v1/image/agent/edit + /commit) ----------
const IMG_STUDIO_AGENT_MAX_REFS = 8;
let imgStudioAgentErrSeq = 0;
const imgStudioAgentState = {
    sessionId: '',
    originalGoal: '',
    originalImageB64: '',
    chatHistory: [],
    turnTextBuf: new Map(),
    running: false,
    runSeq: 0,
    maxTurns: 0,
    staged: [],
    attachments: [],
    attachEpoch: 0,
    attachInFlight: 0,
    toolCards: new Map(),
    turnMsgEls: new Map(),
    turnThinkEls: new Map(),
    pendingAskEl: null,
    activeAbort: null,
};
const IMG_STUDIO_AGENT_CTX_KEY = 'esv_img_agent_ctx_v1';
const IMG_STUDIO_AGENT_SKILLS_KEY = 'esv_img_agent_skills_v1';
const imgStudioAgentSkillsCache = {
    base: [],
    server: [],
    loaded: false,
};
function imgStudioAgentNormalizeSkill(raw) {
    if (!raw || typeof raw !== 'object')
        return null;
    const id = String(raw.id || '').trim().slice(0, 128);
    if (!id)
        return null;
    const title = String(raw.title || id).trim().slice(0, 200);
    const summary = String(raw.summary || '').trim().slice(0, 500);
    const body = String(raw.body || '').trim().slice(0, 16000);
    let tags = [];
    if (Array.isArray(raw.tags)) {
        tags = raw.tags.map((t) => String(t || '').trim()).filter((t) => t.length > 0).slice(0, 20);
    }
    else if (typeof raw.tags === 'string' && raw.tags.trim()) {
        tags = raw.tags.split(',').map((t) => t.trim()).filter((t) => t.length > 0).slice(0, 20);
    }
    return { id, title, summary, body, tags };
}
function imgStudioAgentLoadSessionSkills() {
    try {
        if (typeof window === 'undefined' || !window.sessionStorage)
            return [];
        const raw = window.sessionStorage.getItem(IMG_STUDIO_AGENT_SKILLS_KEY);
        if (!raw)
            return [];
        const parsed = JSON.parse(raw);
        if (!Array.isArray(parsed))
            return [];
        return parsed.map(imgStudioAgentNormalizeSkill).filter((s) => s !== null);
    }
    catch (_e) {
        return [];
    }
}
function imgStudioAgentSaveSessionSkills(list) {
    try {
        if (typeof window === 'undefined' || !window.sessionStorage)
            return;
        const norm = Array.isArray(list) ? list.map(imgStudioAgentNormalizeSkill).filter((s) => s !== null) : [];
        if (norm.length === 0)
            window.sessionStorage.removeItem(IMG_STUDIO_AGENT_SKILLS_KEY);
        else
            window.sessionStorage.setItem(IMG_STUDIO_AGENT_SKILLS_KEY, JSON.stringify(norm));
    }
    catch (_e) { }
}
function imgStudioAgentUpsertSessionSkill(raw) {
    const skill = imgStudioAgentNormalizeSkill(raw);
    if (!skill)
        return null;
    const list = imgStudioAgentLoadSessionSkills();
    const idx = list.findIndex((s) => s.id === skill.id);
    if (idx >= 0)
        list[idx] = skill;
    else
        list.push(skill);
    imgStudioAgentSaveSessionSkills(list);
    return skill;
}
function imgStudioAgentDeleteSessionSkill(skillId) {
    const targetId = String(skillId || '').trim();
    if (!targetId)
        return false;
    const list = imgStudioAgentLoadSessionSkills();
    const next = list.filter((s) => s.id !== targetId);
    if (next.length === list.length)
        return false;
    imgStudioAgentSaveSessionSkills(next);
    return true;
}
function imgStudioAgentSetSkillsStatus(text, isErr) {
    const el = document.getElementById('img_agent_skills_status');
    if (!el)
        return;
    el.textContent = text ? String(text) : '';
    el.classList.toggle('err', !!isErr);
}
function imgStudioAgentClearSkillForm() {
    const idEl = document.getElementById('img_skill_id');
    const titleEl = document.getElementById('img_skill_title');
    const sumEl = document.getElementById('img_skill_summary');
    const bodyEl = document.getElementById('img_skill_body');
    const scopeEl = document.getElementById('img_skill_scope');
    if (idEl) idEl.value = '';
    if (titleEl) titleEl.value = '';
    if (sumEl) sumEl.value = '';
    if (bodyEl) bodyEl.value = '';
    if (scopeEl) scopeEl.value = 'session';
}
function imgStudioAgentFillSkillForm(skill, scope) {
    const panel = document.getElementById('img_agent_skills_panel');
    if (panel) panel.open = true;
    const idEl = document.getElementById('img_skill_id');
    const titleEl = document.getElementById('img_skill_title');
    const sumEl = document.getElementById('img_skill_summary');
    const bodyEl = document.getElementById('img_skill_body');
    const scopeEl = document.getElementById('img_skill_scope');
    if (idEl) idEl.value = skill.id || '';
    if (titleEl) titleEl.value = skill.title || '';
    if (sumEl) sumEl.value = skill.summary || '';
    if (bodyEl) bodyEl.value = skill.body || '';
    if (scopeEl) scopeEl.value = (scope === 'server') ? 'server' : 'session';
    if (titleEl) titleEl.focus();
}
function imgStudioAgentRenderSkillsList() {
    const listEl = document.getElementById('img_agent_skills_list');
    const countEl = document.getElementById('img_agent_skills_count');
    const baseSkills = Array.isArray(imgStudioAgentSkillsCache.base) ? imgStudioAgentSkillsCache.base : [];
    const serverSkills = Array.isArray(imgStudioAgentSkillsCache.server) ? imgStudioAgentSkillsCache.server : [];
    const sessionSkills = imgStudioAgentLoadSessionSkills();
    const total = baseSkills.length + serverSkills.length + sessionSkills.length;
    if (countEl)
        countEl.textContent = String(total);
    if (!listEl)
        return;
    while (listEl.firstChild)
        listEl.removeChild(listEl.firstChild);
    const appendGroup = (items, scope, badgeLabel) => {
        for (let i = 0; i < items.length; i++) {
            const s = items[i];
            if (!s)
                continue;
            const row = document.createElement('div');
            row.className = 'img-agent-skill-item';
            row.setAttribute('role', 'listitem');
            const info = document.createElement('div');
            info.className = 'img-agent-skill-info';
            const head = document.createElement('div');
            head.className = 'img-agent-skill-head';
            const badge = document.createElement('span');
            badge.className = 'img-agent-skill-badge ' + scope;
            badge.textContent = badgeLabel;
            const title = document.createElement('span');
            title.className = 'img-agent-skill-title';
            title.textContent = s.title || s.id;
            const idSpan = document.createElement('span');
            idSpan.className = 'img-agent-skill-id';
            idSpan.textContent = s.id;
            head.appendChild(badge);
            head.appendChild(title);
            head.appendChild(idSpan);
            info.appendChild(head);
            if (s.summary) {
                const desc = document.createElement('div');
                desc.className = 'img-agent-skill-desc';
                desc.textContent = s.summary;
                desc.title = s.summary;
                info.appendChild(desc);
            }
            row.appendChild(info);
            if (scope === 'server' || scope === 'session') {
                const acts = document.createElement('div');
                acts.className = 'img-agent-skill-actions';
                const editBtn = document.createElement('button');
                editBtn.type = 'button';
                editBtn.className = 'sm';
                editBtn.textContent = 'Edit';
                editBtn.addEventListener('click', () => imgStudioAgentFillSkillForm(s, scope));
                const delBtn = document.createElement('button');
                delBtn.type = 'button';
                delBtn.className = 'sm';
                delBtn.textContent = 'Delete';
                delBtn.addEventListener('click', () => {
                    if (scope === 'server') {
                        imgStudioAgentDeleteServerSkill(s.id);
                    }
                    else {
                        imgStudioAgentDeleteSessionSkill(s.id);
                        imgStudioAgentRenderSkillsList();
                        imgStudioAgentSetSkillsStatus('Deleted session skill: ' + s.id, false);
                    }
                });
                acts.appendChild(editBtn);
                acts.appendChild(delBtn);
                row.appendChild(acts);
            }
            listEl.appendChild(row);
        }
    };
    appendGroup(baseSkills, 'base', 'Base');
    appendGroup(serverSkills, 'server', 'Server');
    appendGroup(sessionSkills, 'session', 'Session');
    if (total === 0) {
        const empty = document.createElement('div');
        empty.className = 'meta';
        empty.textContent = 'No skills loaded yet.';
        listEl.appendChild(empty);
    }
}
async function imgStudioAgentFetchSkills() {
    imgStudioAgentSetSkillsStatus('Loading skills…', false);
    try {
        const data = await reqJson('/v1/image/agent/skills', 'GET');
        let baseArr = [];
        let srvArr = [];
        if (data && Array.isArray(data.skills)) {
            for (const sk of data.skills) {
                if (!sk || typeof sk !== 'object')
                    continue;
                if (sk.source === 'base')
                    baseArr.push(sk);
                else if (sk.source === 'server')
                    srvArr.push(sk);
            }
        }
        else {
            baseArr = (data && Array.isArray(data.base_skills)) ? data.base_skills : [];
            srvArr = (data && Array.isArray(data.server_skills)) ? data.server_skills : [];
        }
        imgStudioAgentSkillsCache.base = baseArr.map(imgStudioAgentNormalizeSkill).filter((s) => s !== null);
        imgStudioAgentSkillsCache.server = srvArr.map(imgStudioAgentNormalizeSkill).filter((s) => s !== null);
        imgStudioAgentSkillsCache.loaded = true;
        imgStudioAgentRenderSkillsList();
        imgStudioAgentSetSkillsStatus('', false);
    }
    catch (e) {
        const msg = e && e.message ? e.message : String(e);
        imgStudioAgentSetSkillsStatus(msg, true);
        imgStudioAgentRenderSkillsList();
    }
}
async function imgStudioAgentDeleteServerSkill(skillId) {
    const id = String(skillId || '').trim();
    if (!id)
        return;
    imgStudioAgentSetSkillsStatus('Deleting server skill…', false);
    try {
        const resp = await reqRaw('/v1/image/agent/skills/' + encodeURIComponent(id), 'DELETE');
        if (!resp.ok) {
            const txt = await resp.text();
            throw new Error('/v1/image/agent/skills/' + id + ' -> HTTP ' + resp.status + ': ' + txt.slice(0, 300));
        }
        await imgStudioAgentFetchSkills();
        imgStudioAgentSetSkillsStatus('Deleted server skill: ' + id, false);
    }
    catch (e) {
        const msg = e && e.message ? e.message : String(e);
        imgStudioAgentSetSkillsStatus(msg, true);
    }
}
async function imgStudioAgentSaveSkillFromForm() {
    const idEl = document.getElementById('img_skill_id');
    const titleEl = document.getElementById('img_skill_title');
    const sumEl = document.getElementById('img_skill_summary');
    const bodyEl = document.getElementById('img_skill_body');
    const scopeEl = document.getElementById('img_skill_scope');
    const id = idEl ? String(idEl.value || '').trim() : '';
    const title = titleEl ? String(titleEl.value || '').trim() : '';
    const summary = sumEl ? String(sumEl.value || '').trim() : '';
    const body = bodyEl ? String(bodyEl.value || '').trim() : '';
    const scope = (scopeEl && scopeEl.value === 'server') ? 'server' : 'session';
    if (!id) {
        imgStudioAgentSetSkillsStatus('Skill ID is required', true);
        if (idEl) idEl.focus();
        return;
    }
    const payload = { id, title: title || id, summary, body, tags: [] };
    if (scope === 'server') {
        imgStudioAgentSetSkillsStatus('Saving server skill…', false);
        try {
            await reqJson('/v1/image/agent/skills', 'POST', JSON.stringify(payload));
            imgStudioAgentClearSkillForm();
            await imgStudioAgentFetchSkills();
            imgStudioAgentSetSkillsStatus('Saved server skill: ' + id, false);
        }
        catch (e) {
            const msg = e && e.message ? e.message : String(e);
            imgStudioAgentSetSkillsStatus(msg, true);
        }
    }
    else {
        imgStudioAgentUpsertSessionSkill(payload);
        imgStudioAgentClearSkillForm();
        imgStudioAgentRenderSkillsList();
        imgStudioAgentSetSkillsStatus('Saved session skill: ' + id, false);
    }
}
function imgStudioAgentLoadCtx() {
    // Chat history and originalGoal are strictly in-memory; purge any stale persisted key on load.
    try {
        if (typeof window !== 'undefined' && window.sessionStorage)
            window.sessionStorage.removeItem(IMG_STUDIO_AGENT_CTX_KEY);
    }
    catch (_e) { }
}
function imgStudioAgentRecordHistory(role, text) {
    const clean = String(text || '').trim().slice(0, 2000);
    if (!clean)
        return;
    const normRole = role === 'assistant' ? 'assistant' : 'user';
    if (!Array.isArray(imgStudioAgentState.chatHistory))
        imgStudioAgentState.chatHistory = [];
    const hist = imgStudioAgentState.chatHistory;
    if (hist.length > 0 && hist[hist.length - 1].role === normRole) {
        hist[hist.length - 1].content = (hist[hist.length - 1].content + '\n\n' + clean).slice(0, 2000);
    }
    else {
        hist.push({ role: normRole, content: clean });
    }
    if (hist.length > 20)
        imgStudioAgentState.chatHistory = hist.slice(-20);
}
function imgStudioAgentFlushTurnText() {
    const keys = Array.from(imgStudioAgentState.turnTextBuf.keys()).sort((a, b) => Number(a) - Number(b));
    const parts = [];
    for (const k of keys) {
        const txt = imgStudioAgentState.turnTextBuf.get(k);
        if (typeof txt === 'string' && txt.trim())
            parts.push(txt.trim());
    }
    imgStudioAgentState.turnTextBuf.clear();
    if (parts.length > 0)
        imgStudioAgentRecordHistory('assistant', parts.join('\n\n'));
}
function imgStudioAgentDataUri(raw) {
    return imgStudioSafeDataUrl(raw);
}
function imgStudioAgentSetStatus(text, isErr) {
    const elStatus = document.getElementById('img_agent_status');
    if (!elStatus)
        return;
    elStatus.textContent = text ? String(text) : 'Ready';
    elStatus.style.color = isErr ? '#fca5a5' : '';
}
function imgStudioAgentAutoApplyEnabled() {
    const chk = document.getElementById('img_agent_auto_apply');
    return chk ? !!chk.checked : true;
}
function imgStudioAgentResizeComposer() {
    const compEl = document.getElementById('img_agent_composer_input');
    if (!compEl)
        return;
    const prevH = compEl.style.height;
    compEl.style.height = 'auto';
    const nextH = Math.max(68, Math.min(180, compEl.scrollHeight || 68)) + 'px';
    if (prevH !== nextH)
        compEl.style.height = nextH;
    else
        compEl.style.height = prevH;
}
function imgStudioSetRailTab(which) {
    const mode = which === 'controls' ? 'controls' : 'agent';
    const tab = document.getElementById('tab-image');
    if (tab) {
        tab.classList.toggle('img-rail-agent', mode === 'agent');
        tab.classList.toggle('img-rail-controls', mode === 'controls');
        if (mode === 'controls')
            tab.classList.remove('img-agent-expanded');
    }
    const agentTabBtn = document.getElementById('img_rail_tab_agent');
    const ctrlTabBtn = document.getElementById('img_rail_tab_controls');
    if (agentTabBtn) {
        agentTabBtn.classList.toggle('active', mode === 'agent');
        agentTabBtn.setAttribute('aria-selected', mode === 'agent' ? 'true' : 'false');
    }
    if (ctrlTabBtn) {
        ctrlTabBtn.classList.toggle('active', mode === 'controls');
        ctrlTabBtn.setAttribute('aria-selected', mode === 'controls' ? 'true' : 'false');
    }
    const panel = document.getElementById('img_agent_panel');
    if (panel)
        panel.style.display = mode === 'agent' ? 'flex' : 'none';
}
function imgStudioAgentSetExpanded(expanded) {
    const tab = document.getElementById('tab-image');
    const isExp = !!expanded;
    if (isExp)
        imgStudioSetRailTab('agent');
    if (tab)
        tab.classList.toggle('img-agent-expanded', isExp);
    const label = isExp ? 'Compact' : 'Expand';
    const topLabel = isExp ? 'Compact Chat' : 'Expand Chat';
    const b1 = document.getElementById('img_agent_expand_btn');
    if (b1)
        b1.textContent = label;
    const b2 = document.getElementById('img_agent_layout_toggle_btn');
    if (b2)
        b2.textContent = topLabel;
}
function imgStudioAgentShowPanel(show) {
    imgStudioSetRailTab(show ? 'agent' : 'controls');
}
function imgStudioAgentSyncBadge() {
    const badge = document.getElementById('img_agent_session_badge');
    if (badge) {
        if (imgStudioAgentState.sessionId) {
            badge.textContent = imgStudioAgentState.sessionId.slice(0, 12);
            badge.title = 'Session: ' + imgStudioAgentState.sessionId;
            badge.style.display = 'inline-flex';
        }
        else {
            badge.textContent = '';
            badge.style.display = 'none';
        }
    }
    const revertBtn = document.getElementById('img_agent_revert_all_btn');
    if (revertBtn)
        revertBtn.style.display = imgStudioAgentState.staged.length > 0 ? 'inline-flex' : 'none';
    const isRunning = !!imgStudioAgentState.running;
    const runBtn = document.getElementById('img_agent_chat_run_btn');
    if (runBtn) {
        runBtn.disabled = isRunning;
        runBtn.textContent = isRunning ? 'Agent Running...' : 'Agent Chat (Tools)';
    }
    const sendBtn = document.getElementById('img_agent_send_btn');
    if (sendBtn)
        sendBtn.disabled = isRunning;
    const stopBtn = document.getElementById('img_agent_stop_btn');
    if (stopBtn)
        stopBtn.disabled = !isRunning;
}
function imgStudioAgentClearToolTimers() {
    imgStudioAgentState.toolCards.forEach((rec) => {
        if (rec && rec.timerId) {
            clearInterval(rec.timerId);
            rec.timerId = null;
        }
    });
}
function imgStudioAgentFailRunningTools(reason) {
    const label = reason ? String(reason) : 'interrupted';
    imgStudioAgentState.toolCards.forEach((rec) => {
        if (!rec)
            return;
        if (rec.timerId) {
            clearInterval(rec.timerId);
            rec.timerId = null;
        }
        if (rec.card && rec.card.classList.contains('running')) {
            rec.card.classList.remove('running');
            rec.card.classList.add('err');
            if (rec.icon) {
                rec.icon.innerHTML = '';
                rec.icon.textContent = '✗';
                rec.icon.style.color = '#f87171';
            }
            if (rec.meta)
                rec.meta.textContent = label;
        }
    });
}
function imgStudioAgentStopRun() {
    const curAbort = imgStudioAgentState.activeAbort;
    imgStudioAgentState.runSeq++;
    imgStudioAgentState.activeAbort = null;
    imgStudioAgentState.running = false;
    imgStudioAgentFlushTurnText();
    imgStudioAgentFailRunningTools('stopped');
    if (curAbort) {
        if (imgStudioAiEditAbortController === curAbort)
            imgStudioAiEditAbortController = null;
        try { curAbort.abort(); } catch (_e) { }
        if (typeof imgStudioEndAbortableOp === 'function')
            imgStudioEndAbortableOp(curAbort);
    }
    imgStudioAgentSetStatus('Stopped', false);
    imgStudioAgentSyncBadge();
    const compEl = document.getElementById('img_agent_composer_input');
    if (compEl)
        compEl.focus();
}
function imgStudioAgentScrollLog(force) {
    const logEl = document.getElementById('img_agent_chat_log');
    if (!logEl)
        return;
    const distFromBottom = logEl.scrollHeight - logEl.scrollTop - logEl.clientHeight;
    if (force || distFromBottom <= 64)
        logEl.scrollTop = logEl.scrollHeight;
}
function imgStudioAgentOpenPreview(uri, caption) {
    const safeUri = imgStudioAgentDataUri(uri);
    if (!safeUri)
        return;
    const overlay = document.getElementById('img_agent_preview_overlay');
    const img = document.getElementById('img_agent_preview_img');
    const cap = document.getElementById('img_agent_preview_caption');
    if (img)
        img.src = safeUri;
    if (cap)
        cap.textContent = caption ? String(caption) : 'Preview';
    if (overlay)
        overlay.style.display = 'flex';
}
function imgStudioAgentClosePreview() {
    const overlay = document.getElementById('img_agent_preview_overlay');
    const img = document.getElementById('img_agent_preview_img');
    if (overlay)
        overlay.style.display = 'none';
    if (img)
        img.removeAttribute('src');
}
function imgStudioAgentClearLocalUi(resetSession) {
    if (resetSession) {
        const curAbort = imgStudioAgentState.activeAbort;
        imgStudioAgentState.runSeq++;
        imgStudioAgentState.activeAbort = null;
        imgStudioAgentState.running = false;
        if (curAbort) {
            if (imgStudioAiEditAbortController === curAbort)
                imgStudioAiEditAbortController = null;
            try { curAbort.abort(); } catch (_e) { }
            if (typeof imgStudioEndAbortableOp === 'function')
                imgStudioEndAbortableOp(curAbort);
        }
    }
    imgStudioAgentClosePreview();
    imgStudioAgentClearToolTimers();
    imgStudioAgentState.staged = [];
    imgStudioAgentState.toolCards.clear();
    imgStudioAgentState.turnMsgEls.clear();
    imgStudioAgentState.turnThinkEls.clear();
    imgStudioAgentState.pendingAskEl = null;
    if (typeof window !== 'undefined')
        window._imgStudioAgentApplyQueue = Promise.resolve();
    const stagedList = document.getElementById('img_agent_staged_list');
    if (stagedList)
        stagedList.innerHTML = '';
    if (resetSession) {
        imgStudioAgentState.sessionId = '';
        imgStudioAgentState.originalGoal = '';
        imgStudioAgentState.originalImageB64 = '';
        imgStudioAgentState.chatHistory = [];
        imgStudioAgentState.turnTextBuf.clear();
        imgStudioAgentState.attachEpoch++;
        imgStudioAgentState.attachInFlight = 0;
        try {
            if (typeof window !== 'undefined' && window.sessionStorage)
                window.sessionStorage.removeItem(IMG_STUDIO_AGENT_CTX_KEY);
        }
        catch (_e) { }
        imgStudioAgentState.attachments = [];
        imgStudioAgentRenderAttachments();
        const compEl = document.getElementById('img_agent_composer_input');
        if (compEl) {
            compEl.value = '';
            if (typeof imgStudioAgentResizeComposer === 'function')
                imgStudioAgentResizeComposer();
        }
        const refFileEl = document.getElementById('img_agent_ref_file');
        if (refFileEl)
            refFileEl.value = '';
        const logEl = document.getElementById('img_agent_chat_log');
        if (logEl)
            logEl.innerHTML = '';
        imgStudioAgentSetStatus('Ready', false);
        imgStudioAgentShowPanel(true);
    }
    imgStudioAgentSyncBadge();
}
function imgStudioAgentRenderAttachments() {
    const listEl = document.getElementById('img_agent_attachments_list');
    if (!listEl)
        return;
    listEl.textContent = '';
    const items = Array.isArray(imgStudioAgentState.attachments) ? imgStudioAgentState.attachments : [];
    if (items.length === 0) {
        listEl.style.display = 'none';
        return;
    }
    listEl.style.display = 'flex';
    items.forEach((att, idx) => {
        if (!att)
            return;
        const safeUrl = imgStudioSafeDataUrl(att.dataUrl);
        if (!safeUrl)
            return;
        const chip = document.createElement('div');
        chip.className = 'img-agent-att-chip';
        const img = document.createElement('img');
        img.src = safeUrl;
        img.alt = String(att.name || ('ref_' + (idx + 1)));
        const nameEl = document.createElement('span');
        nameEl.className = 'img-agent-att-name';
        nameEl.textContent = String(att.name || ('ref_' + (idx + 1)));
        nameEl.title = String(att.name || ('ref_' + (idx + 1)));
        const rmBtn = document.createElement('button');
        rmBtn.type = 'button';
        rmBtn.className = 'img-agent-att-rm';
        rmBtn.setAttribute('aria-label', 'Remove attachment ' + nameEl.textContent);
        rmBtn.title = 'Remove';
        rmBtn.textContent = '×';
        rmBtn.addEventListener('click', () => imgStudioAgentRemoveAttachment(idx));
        chip.appendChild(img);
        chip.appendChild(nameEl);
        chip.appendChild(rmBtn);
        listEl.appendChild(chip);
    });
}
function imgStudioAgentRemoveAttachment(idx) {
    if (!Array.isArray(imgStudioAgentState.attachments))
        return;
    if (idx < 0 || idx >= imgStudioAgentState.attachments.length)
        return;
    imgStudioAgentState.attachments.splice(idx, 1);
    imgStudioAgentRenderAttachments();
}
function imgStudioAgentAddAttachments(fileList) {
    const files = Array.from(fileList || []).filter(Boolean);
    if (files.length === 0)
        return;
    const remaining = IMG_STUDIO_AGENT_MAX_REFS - (imgStudioAgentState.attachments.length + imgStudioAgentState.attachInFlight);
    if (remaining <= 0) {
        imgStudioAgentSetStatus('Max ' + IMG_STUDIO_AGENT_MAX_REFS + ' reference images per message', true);
        return;
    }
    const batch = files.slice(0, remaining);
    if (files.length > remaining)
        imgStudioAgentSetStatus('Attached first ' + remaining + ' image(s) (max ' + IMG_STUDIO_AGENT_MAX_REFS + ')', false);
    const myEpoch = imgStudioAgentState.attachEpoch;
    batch.forEach((f) => {
        const hasBmpExt = !!(f && !f.type && /\.bmp$/i.test(String(f.name || '')));
        if (!imgStudioIsAllowedMime(f.type) && !hasBmpExt) {
            imgStudioAgentSetStatus('Unsupported image type (use PNG, JPEG, WebP, or BMP)', true);
            return;
        }
        imgStudioAgentState.attachInFlight++;
        const finish = () => {
            if (imgStudioAgentState.attachEpoch === myEpoch && imgStudioAgentState.attachInFlight > 0)
                imgStudioAgentState.attachInFlight--;
        };
        imgStudioReadImageFileAsDataUrl(f, (dataUrl) => {
            finish();
            if (imgStudioAgentState.attachEpoch !== myEpoch)
                return;
            if (imgStudioAgentState.attachments.length >= IMG_STUDIO_AGENT_MAX_REFS)
                return;
            const safeUrl = imgStudioSafeDataUrl(dataUrl);
            if (!safeUrl) {
                imgStudioAgentSetStatus('Invalid image data URL (use PNG, JPEG, WebP, or BMP)', true);
                return;
            }
            const nextIdx = imgStudioAgentState.attachments.length + 1;
            imgStudioAgentState.attachments.push({
                name: String(f.name || ('ref_' + nextIdx)),
                dataUrl: safeUrl,
            });
            imgStudioAgentRenderAttachments();
            imgStudioAgentSetStatus('Attached ' + imgStudioAgentState.attachments.length + ' reference(s)', false);
        }, finish);
    });
}
function imgStudioAgentAddUserMsg(text, attachments) {
    const logEl = document.getElementById('img_agent_chat_log');
    if (!logEl)
        return;
    const msg = document.createElement('div');
    msg.className = 'img-agent-msg user';
    const head = document.createElement('div');
    head.className = 'img-agent-msg-head';
    head.textContent = 'You';
    const body = document.createElement('div');
    body.textContent = String(text);
    msg.appendChild(head);
    msg.appendChild(body);
    if (Array.isArray(attachments) && attachments.length > 0) {
        const refsWrap = document.createElement('div');
        refsWrap.className = 'img-agent-msg-refs';
        attachments.forEach((att, idx) => {
            const safeUrl = att ? imgStudioSafeDataUrl(att.dataUrl) : '';
            if (!safeUrl)
                return;
            const img = document.createElement('img');
            img.src = safeUrl;
            const label = String(att.name || ('ref_' + (idx + 1)));
            img.alt = label;
            img.title = label;
            refsWrap.appendChild(img);
        });
        if (refsWrap.childNodes.length > 0)
            msg.appendChild(refsWrap);
    }
    logEl.appendChild(msg);
    imgStudioAgentScrollLog(true);
}
function imgStudioAgentGetOrCreateThinking(turnKey) {
    const key = String(turnKey !== undefined && turnKey !== null ? turnKey : '0');
    if (imgStudioAgentState.turnThinkEls.has(key))
        return imgStudioAgentState.turnThinkEls.get(key);
    const logEl = document.getElementById('img_agent_chat_log');
    if (!logEl)
        return null;
    const details = document.createElement('details');
    details.className = 'img-agent-thinking';
    const summary = document.createElement('summary');
    summary.textContent = 'Thinking (turn ' + key + ')';
    const body = document.createElement('div');
    body.className = 'img-agent-thinking-body';
    details.appendChild(summary);
    details.appendChild(body);
    logEl.appendChild(details);
    imgStudioAgentState.turnThinkEls.set(key, body);
    return body;
}
function imgStudioAgentGetOrCreateAssistantMsg(turnKey) {
    const key = String(turnKey !== undefined && turnKey !== null ? turnKey : '0');
    if (imgStudioAgentState.turnMsgEls.has(key))
        return imgStudioAgentState.turnMsgEls.get(key);
    const logEl = document.getElementById('img_agent_chat_log');
    if (!logEl)
        return null;
    const msg = document.createElement('div');
    msg.className = 'img-agent-msg assistant';
    const head = document.createElement('div');
    head.className = 'img-agent-msg-head';
    head.textContent = 'Agent';
    const body = document.createElement('div');
    msg.appendChild(head);
    msg.appendChild(body);
    logEl.appendChild(msg);
    imgStudioAgentState.turnMsgEls.set(key, body);
    return body;
}
function imgStudioAgentHandleToolStart(ev) {
    const logEl = document.getElementById('img_agent_chat_log');
    if (!logEl || !ev)
        return;
    const callId = String(ev.call_id || ('call_' + imgStudioAgentState.toolCards.size));
    const card = document.createElement('div');
    card.className = 'img-agent-tool-card running';
    const icon = document.createElement('span');
    icon.className = 'img-agent-tool-icon';
    const spinner = document.createElement('span');
    spinner.className = 'img-agent-spinner';
    icon.appendChild(spinner);
    const main = document.createElement('div');
    main.className = 'img-agent-tool-main';
    const title = document.createElement('div');
    title.className = 'img-agent-tool-title';
    title.textContent = String(ev.tool || 'tool');
    const meta = document.createElement('div');
    meta.className = 'img-agent-tool-meta';
    const baseSummary = ev.summary ? String(ev.summary) : 'running…';
    const startedAt = Date.now();
    meta.textContent = baseSummary + ' · 0.0s';
    main.appendChild(title);
    main.appendChild(meta);
    card.appendChild(icon);
    card.appendChild(main);
    logEl.appendChild(card);
    const timerId = setInterval(() => {
        if (!card.classList.contains('running')) {
            clearInterval(timerId);
            return;
        }
        const elapsed = ((Date.now() - startedAt) / 1000).toFixed(1);
        meta.textContent = baseSummary + ' · ' + elapsed + 's';
    }, 250);
    const prevRec = imgStudioAgentState.toolCards.get(callId);
    if (prevRec && prevRec.timerId) {
        clearInterval(prevRec.timerId);
        prevRec.timerId = null;
    }
    imgStudioAgentState.toolCards.set(callId, { card, icon, title, meta, timerId, baseSummary });
    imgStudioAgentSetStatus('Running ' + String(ev.tool || 'tool') + '…', false);
    imgStudioAgentScrollLog();
}
function imgStudioAgentHandleToolResult(ev) {
    if (!ev)
        return;
    const callId = String(ev.call_id || '');
    let rec = imgStudioAgentState.toolCards.get(callId);
    if (!rec) {
        imgStudioAgentHandleToolStart({ call_id: callId, tool: ev.tool || 'tool', summary: '' });
        rec = imgStudioAgentState.toolCards.get(callId);
    }
    if (!rec)
        return;
    if (rec.timerId) {
        clearInterval(rec.timerId);
        rec.timerId = null;
    }
    const ok = !!ev.ok;
    rec.card.classList.remove('running');
    rec.card.classList.add(ok ? 'ok' : 'err');
    rec.icon.innerHTML = '';
    rec.icon.textContent = ok ? '✓' : '✗';
    rec.icon.style.color = ok ? '#34d399' : '#f87171';
    const parts = [];
    if (ev.latency_ms !== undefined && Number.isFinite(Number(ev.latency_ms)))
        parts.push(Math.round(Number(ev.latency_ms)) + 'ms');
    if (ev.staged_layer_id)
        parts.push('staged ' + String(ev.staged_layer_id));
    if (!ok && ev.error_code)
        parts.push(String(ev.error_code));
    rec.meta.textContent = parts.join(' · ') || (ok ? 'ok' : 'failed');
    if (!ok && ev.error_detail) {
        const mainEl = rec.card.querySelector('.img-agent-tool-main');
        if (mainEl && !mainEl.querySelector('.img-agent-tool-error')) {
            const errEl = document.createElement('div');
            errEl.className = 'img-agent-tool-error';
            errEl.textContent = String(ev.error_detail);
            mainEl.appendChild(errEl);
        }
    }
    if (ev.thumb_b64) {
        const uri = imgStudioAgentDataUri(ev.thumb_b64);
        if (uri) {
            const existing = rec.card.querySelector('.img-agent-thumb');
            if (!existing) {
                const img = document.createElement('img');
                img.className = 'img-agent-thumb';
                img.alt = String(ev.tool || 'tool') + ' preview';
                img.src = uri;
                img.addEventListener('click', () => {
                    imgStudioAgentOpenPreview(uri, String(ev.tool || 'tool') + (ev.staged_layer_id ? ' (' + String(ev.staged_layer_id) + ')' : ''));
                });
                rec.card.appendChild(img);
            }
        }
    }
    imgStudioAgentScrollLog();
}
function imgStudioAgentRemoveStagedCard(layerId) {
    const id = String(layerId || '');
    imgStudioAgentState.staged = imgStudioAgentState.staged.filter((s) => s && s.layer_id !== id);
    const list = document.getElementById('img_agent_staged_list');
    if (list) {
        Array.from(list.querySelectorAll('.img-agent-staged-card')).forEach((elCard) => {
            if (elCard.dataset && elCard.dataset['layerId'] === id)
                elCard.remove();
        });
    }
    imgStudioAgentSyncBadge();
}
function imgStudioAgentAddStagedCard(ev) {
    const list = document.getElementById('img_agent_staged_list');
    if (!list || !ev || !ev.layer_id)
        return;
    const layerId = String(ev.layer_id);
    imgStudioAgentRemoveStagedCard(layerId);
    const meta = {
        layer_id: layerId,
        parent_id: ev.parent_id ? String(ev.parent_id) : '',
        label: ev.label ? String(ev.label) : layerId,
        kind: ev.kind ? String(ev.kind) : 'image',
        width: Number(ev.width) || 0,
        height: Number(ev.height) || 0,
        thumb_b64: ev.thumb_b64 ? String(ev.thumb_b64) : '',
        png_b64: (ev && typeof ev.png_b64 === 'string') ? ev.png_b64 : '',
        canvas_rev: typeof imgStudioCanvasRev === 'number' ? imgStudioCanvasRev : 0,
    };
    const isInspectOnly = meta.kind === 'mask' || meta.kind === 'preview';
    if (isInspectOnly) {
        const logEl = document.getElementById('img_agent_chat_log');
        const chip = document.createElement('div');
        chip.className = 'img-agent-applied-chip';
        chip.dataset['layerId'] = layerId;
        chip.dataset['kind'] = meta.kind;
        if (meta.thumb_b64) {
            const uri = imgStudioAgentDataUri(meta.thumb_b64);
            if (uri) {
                const img = document.createElement('img');
                img.className = 'img-agent-thumb';
                img.alt = meta.kind + ' ' + meta.label;
                img.src = uri;
                img.title = 'Click to inspect ' + meta.kind;
                img.addEventListener('click', () => {
                    imgStudioAgentOpenPreview(uri, meta.label + ' [' + layerId + '] (' + meta.kind + ')');
                });
                chip.appendChild(img);
            }
        }
        const txt = document.createElement('span');
        txt.textContent = meta.kind.charAt(0).toUpperCase() + meta.kind.slice(1) + ' · ' + meta.label + (meta.width > 0 && meta.height > 0 ? (' (' + meta.width + '×' + meta.height + ')') : '');
        chip.appendChild(txt);
        if (logEl) {
            logEl.appendChild(chip);
            imgStudioAgentScrollLog();
        }
        return;
    }
    if (meta.kind === 'image' && imgStudioAgentAutoApplyEnabled() && imgStudioAgentState.sessionId) {
        const logEl = document.getElementById('img_agent_chat_log');
        const chip = document.createElement('div');
        chip.className = 'img-agent-applied-chip';
        chip.dataset['layerId'] = layerId;
        if (meta.thumb_b64) {
            const uri = imgStudioAgentDataUri(meta.thumb_b64);
            if (uri) {
                const img = document.createElement('img');
                img.className = 'img-agent-thumb';
                img.alt = 'Applied ' + meta.label;
                img.src = uri;
                img.title = 'Click to preview';
                img.addEventListener('click', () => {
                    imgStudioAgentOpenPreview(uri, meta.label + ' [' + layerId + ']');
                });
                chip.appendChild(img);
            }
        }
        const txt = document.createElement('span');
        txt.textContent = 'Applying ' + meta.label + '…';
        chip.appendChild(txt);
        if (logEl) {
            logEl.appendChild(chip);
            imgStudioAgentScrollLog();
        }
        const reqSessionId = imgStudioAgentState.sessionId;
        const reqSeq = imgStudioAgentState.runSeq;
        const queuedCommit = (window._imgStudioAgentApplyQueue || Promise.resolve()).then(() => imgStudioAgentCommit('accept', layerId, meta));
        window._imgStudioAgentApplyQueue = queuedCommit.catch(() => false);
        queuedCommit.then((ok) => {
            if (imgStudioAgentState.sessionId !== reqSessionId || imgStudioAgentState.runSeq !== reqSeq)
                return;
            if (ok !== false)
                txt.textContent = '✓ Applied · ' + meta.label + (meta.width > 0 && meta.height > 0 ? (' (' + meta.width + '×' + meta.height + ')') : '');
            else
                txt.textContent = '✗ Apply failed · ' + meta.label;
        }).catch(() => {
            if (imgStudioAgentState.sessionId !== reqSessionId || imgStudioAgentState.runSeq !== reqSeq)
                return;
            txt.textContent = '✗ Apply failed · ' + meta.label;
        });
        return;
    }
    imgStudioAgentState.staged.push(meta);
    const card = document.createElement('div');
    card.className = 'img-agent-staged-card';
    card.dataset['layerId'] = layerId;
    let previewUri = '';
    if (meta.thumb_b64) {
        const uri = imgStudioAgentDataUri(meta.thumb_b64);
        if (uri) {
            previewUri = uri;
            const img = document.createElement('img');
            img.className = 'img-agent-thumb';
            img.alt = 'Staged ' + meta.label;
            img.src = uri;
            img.title = 'Click to preview without mutating the live canvas';
            img.addEventListener('click', () => {
                imgStudioAgentOpenPreview(uri, meta.label + ' [' + layerId + ']');
            });
            card.appendChild(img);
        }
    }
    const info = document.createElement('div');
    info.className = 'img-agent-staged-info';
    const nameEl = document.createElement('strong');
    nameEl.textContent = meta.label + ' (' + layerId + ')';
    const dimsEl = document.createElement('span');
    dimsEl.className = 'meta mono';
    dimsEl.textContent = (meta.width > 0 && meta.height > 0) ? (meta.width + '×' + meta.height) : 'staged layer';
    info.appendChild(nameEl);
    info.appendChild(dimsEl);
    const actions = document.createElement('div');
    actions.className = 'img-agent-staged-actions';
    if (previewUri) {
        const prevBtn = document.createElement('button');
        prevBtn.type = 'button';
        prevBtn.className = 'sm';
        prevBtn.textContent = 'Preview';
        prevBtn.addEventListener('click', () => {
            imgStudioAgentOpenPreview(previewUri, meta.label + ' [' + layerId + ']');
        });
        actions.appendChild(prevBtn);
    }
    const acceptBtn = document.createElement('button');
    acceptBtn.type = 'button';
    acceptBtn.className = 'sm primary';
    acceptBtn.textContent = 'Accept';
    acceptBtn.addEventListener('click', () => {
        acceptBtn.disabled = true;
        rejectBtn.disabled = true;
        imgStudioAgentCommit('accept', layerId, meta).finally(() => {
            acceptBtn.disabled = false;
            rejectBtn.disabled = false;
        });
    });
    const rejectBtn = document.createElement('button');
    rejectBtn.type = 'button';
    rejectBtn.className = 'sm';
    rejectBtn.textContent = 'Reject';
    rejectBtn.addEventListener('click', () => {
        acceptBtn.disabled = true;
        rejectBtn.disabled = true;
        imgStudioAgentCommit('reject', layerId, meta).finally(() => {
            acceptBtn.disabled = false;
            rejectBtn.disabled = false;
        });
    });
    actions.appendChild(acceptBtn);
    actions.appendChild(rejectBtn);
    card.appendChild(info);
    card.appendChild(actions);
    list.appendChild(card);
    imgStudioAgentSyncBadge();
}
function imgStudioAgentRenderAskUser(ev) {
    const logEl = document.getElementById('img_agent_chat_log');
    if (!logEl || !ev)
        return;
    if (ev.session_id)
        imgStudioAgentState.sessionId = String(ev.session_id);
    if (imgStudioAgentState.pendingAskEl) {
        imgStudioAgentState.pendingAskEl.remove();
        imgStudioAgentState.pendingAskEl = null;
    }
    const card = document.createElement('div');
    card.className = 'img-agent-ask-card';
    const q = document.createElement('div');
    q.textContent = String(ev.question || 'Need your input to continue:');
    card.appendChild(q);
    const submitReply = (replyText) => {
        const clean = String(replyText || '').trim();
        if (!clean)
            return;
        card.remove();
        if (imgStudioAgentState.pendingAskEl === card)
            imgStudioAgentState.pendingAskEl = null;
        imgStudioAgentRun({ userReply: clean });
    };
    if (Array.isArray(ev.options) && ev.options.length > 0) {
        const optsWrap = document.createElement('div');
        optsWrap.className = 'img-agent-ask-options';
        ev.options.forEach((opt) => {
            const label = String(opt || '').trim();
            if (!label)
                return;
            const b = document.createElement('button');
            b.type = 'button';
            b.className = 'sm';
            b.textContent = label;
            b.addEventListener('click', () => submitReply(label));
            optsWrap.appendChild(b);
        });
        card.appendChild(optsWrap);
    }
    if (ev.allow_free_text !== false) {
        const row = document.createElement('div');
        row.className = 'img-agent-ask-reply';
        const inp = document.createElement('input');
        inp.type = 'text';
        inp.placeholder = 'Type reply...';
        const sendBtn = document.createElement('button');
        sendBtn.type = 'button';
        sendBtn.className = 'sm primary';
        sendBtn.textContent = 'Reply';
        sendBtn.addEventListener('click', () => submitReply(inp.value));
        inp.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') {
                e.preventDefault();
                submitReply(inp.value);
            }
        });
        row.appendChild(inp);
        row.appendChild(sendBtn);
        card.appendChild(row);
    }
    logEl.appendChild(card);
    imgStudioAgentState.pendingAskEl = card;
    imgStudioAgentScrollLog();
    imgStudioAgentSyncBadge();
}
function imgStudioAgentAddAcceptedLayer(meta, pngB64, reqSessionId, reqSeq) {
    const kind = (meta && meta.kind) ? String(meta.kind) : 'image';
    if (kind === 'mask' || kind === 'preview') {
        return Promise.resolve(null);
    }
    return new Promise((resolve, reject) => {
        const uri = imgStudioAgentDataUri(pngB64);
        if (!uri) {
            reject(new Error('Commit response missing png_b64'));
            return;
        }
        const img = new Image();
        img.onload = () => {
            if ((reqSessionId !== undefined && imgStudioAgentState.sessionId !== reqSessionId) ||
                (reqSeq !== undefined && imgStudioAgentState.runSeq !== reqSeq)) {
                resolve(null);
                return;
            }
            if (typeof imgStudioPushUndo === 'function')
                imgStudioPushUndo({ fromAgent: true });
            imgStudioUserEditedSinceAgent = false;
            if (typeof imgStudioEnsureLayers === 'function')
                imgStudioEnsureLayers();
            if (typeof imgStudioEnsureLayerShortIds === 'function')
                imgStudioEnsureLayerShortIds();
            const natW = img.naturalWidth || ((meta && meta.width) ? Number(meta.width) : 0);
            const natH = img.naturalHeight || ((meta && meta.height) ? Number(meta.height) : 0);
            const baseCanvas = document.getElementById('img_canvas');
            let w = (baseCanvas && baseCanvas.width > 0) ? baseCanvas.width : (natW || 512);
            let h = (baseCanvas && baseCanvas.height > 0) ? baseCanvas.height : (natH || 512);
            if (natW > 0 && natH > 0 && (natW !== w || natH !== h)) {
                if (typeof imgStudioResizeCanvasBuffers === 'function')
                    imgStudioResizeCanvasBuffers(natW, natH, null, null, { clearMask: true });
                w = natW;
                h = natH;
                const wEl = document.getElementById('img_width');
                const hEl = document.getElementById('img_height');
                if (wEl)
                    wEl.value = String(natW);
                if (hEl)
                    hEl.value = String(natH);
                if (typeof imgStudioSyncArPills === 'function')
                    imgStudioSyncArPills();
            }
            const off = document.createElement('canvas');
            off.width = w;
            off.height = h;
            const ctx = off.getContext('2d');
            if (ctx)
                ctx.drawImage(img, 0, 0, w, h);
            const shortId = 'L' + (imgStudioNextShortLayerId++);
            const label = (meta && meta.label) ? String(meta.label) : ('Agent ' + (meta && meta.layer_id ? String(meta.layer_id) : shortId));
            const newLayer = {
                id: 'layer_' + (imgStudioNextLayerId++),
                shortId: shortId,
                agentLayerId: (meta && meta.layer_id) ? String(meta.layer_id) : '',
                name: label,
                type: 'raster',
                kind: 'raster',
                visible: true,
                opacity: 1.0,
                blend: 'normal',
                clip: false,
                styles: [],
                aiGenerated: true,
                isBase: false,
                isBaseMask: false,
                canvas: off,
                layerOp: null,
            };
            imgStudioLayers.push(newLayer);
            imgStudioActiveLayerId = newLayer.id;
            imgStudioCanvasRev++;
            if (typeof imgStudioCompositeLayersPreview === 'function')
                imgStudioCompositeLayersPreview();
            if (typeof imgStudioRenderLayersList === 'function')
                imgStudioRenderLayersList();
            if (typeof imgStudioDisplayEntry === 'function') {
                const rawB64 = String(pngB64).replace(/^data:image\/[a-z0-9.+-]+;base64,/i, '').trim();
                const outW = img.naturalWidth || w;
                const outH = img.naturalHeight || h;
                const nowMs = Date.now();
                const agentEntry = {
                    id: nowMs + '_agent_' + shortId,
                    created_at: nowMs,
                    uri: uri,
                    b64: rawB64,
                    mime: 'image/png',
                    fmt: 'png',
                    seed: (meta && meta.seed !== undefined && meta.seed !== null) ? meta.seed : imgStudioLastSeed,
                    meta: {
                        mode: 'agent',
                        layer_id: (meta && meta.layer_id) ? String(meta.layer_id) : shortId,
                        label: label,
                        width: outW,
                        height: outH,
                    },
                    params: imgStudioLastParams,
                    favorite: false,
                    tags: ['agent'],
                };
                if (Array.isArray(imgStudioGallery)) {
                    imgStudioGallery.unshift(agentEntry);
                    if (imgStudioGallery.length > IMG_STUDIO_MAX_GALLERY)
                        imgStudioGallery.length = IMG_STUDIO_MAX_GALLERY;
                    if (imgStudioGalleryPersist && typeof imgStudioIdbSaveEntry === 'function')
                        imgStudioIdbSaveEntry(agentEntry);
                    imgStudioSelectedGalleryIdx = 0;
                }
                imgStudioDisplayEntry(agentEntry);
                if (typeof imgStudioRenderGallery === 'function')
                    imgStudioRenderGallery();
            }
            if (typeof imgStudioAiEditChat === 'object' && imgStudioAiEditChat)
                imgStudioAiEditChat.latestOutputUri = uri;
            resolve(newLayer);
        };
        img.onerror = () => reject(new Error('Failed to decode accepted layer PNG'));
        img.src = uri;
    });
}
async function imgStudioAgentCommit(action, layerId, meta) {
    if (!imgStudioAgentState.sessionId) {
        if (action === 'revert')
            imgStudioAgentClearLocalUi(false);
        else if (layerId)
            imgStudioAgentRemoveStagedCard(layerId);
        return;
    }
    const reqSessionId = imgStudioAgentState.sessionId;
    const reqSeq = imgStudioAgentState.runSeq;
    try {
        if (action === 'accept' && meta && meta.png_b64) {
            const added = await imgStudioAgentAddAcceptedLayer(meta, meta.png_b64, reqSessionId, reqSeq);
            if (imgStudioAgentState.sessionId !== reqSessionId || imgStudioAgentState.runSeq !== reqSeq) {
                return false;
            }
            imgStudioAgentRemoveStagedCard(layerId);
            imgStudioAgentSetStatus('accepted ' + String(layerId), false);
            return added !== null || (meta && (meta.kind === 'mask' || meta.kind === 'preview'));
        }
        if (action === 'reject') {
            imgStudioAgentRemoveStagedCard(layerId);
            imgStudioAgentSetStatus('rejected ' + String(layerId), false);
            return true;
        }
        if (action === 'revert') {
            if (typeof imgStudioAgentClosePreview === 'function')
                imgStudioAgentClosePreview();
            imgStudioAgentState.staged = [];
            const list = document.getElementById('img_agent_staged_list');
            if (list)
                list.innerHTML = '';
            imgStudioAgentSetStatus('reverted staged layers', false);
            imgStudioAgentSyncBadge();
            return true;
        }
        const body = {
            session_id: reqSessionId,
            action: String(action),
            layer_id: layerId ? String(layerId) : '',
        };
        const resp = await reqJson('/v1/image/agent/commit', 'POST', JSON.stringify(body));
        if (imgStudioAgentState.sessionId !== reqSessionId || imgStudioAgentState.runSeq !== reqSeq) {
            return false;
        }
        if (action === 'accept') {
            if (!resp || !resp.png_b64) {
                throw new Error('Server did not return png_b64 for accepted layer');
            }
            const added = await imgStudioAgentAddAcceptedLayer(meta, resp.png_b64, reqSessionId, reqSeq);
            if (imgStudioAgentState.sessionId !== reqSessionId || imgStudioAgentState.runSeq !== reqSeq) {
                return false;
            }
            imgStudioAgentRemoveStagedCard(layerId);
            imgStudioAgentSetStatus('accepted ' + String(layerId), false);
            return added !== null || (meta && (meta.kind === 'mask' || meta.kind === 'preview'));
        }
        return true;
    }
    catch (e) {
        if (imgStudioAgentState.sessionId !== reqSessionId || imgStudioAgentState.runSeq !== reqSeq)
            return false;
        const msg = e && e.message ? e.message : String(e);
        imgStudioAgentSetStatus(msg, true);
        return false;
    }
}
function imgStudioAgentHandleUiAction(ev) {
    const action = String((ev && (ev.action || ev.kind || ev.op)) || '').trim().toLowerCase();
    const p = (ev && ev.params && typeof ev.params === 'object') ? ev.params : ((ev && ev.args && typeof ev.args === 'object') ? ev.args : (ev || {}));
    const logEl = document.getElementById('img_agent_chat_log');
    const summaryParts = [];
    const setVal = (id, v, allowEmpty) => {
        const el = document.getElementById(id);
        if (!el || v === undefined || v === null)
            return null;
        if (!allowEmpty && String(v) === '')
            return null;
        let finalVal = String(v);
        if (el.tagName === 'SELECT') {
            const exists = Array.from(el.options).some((o) => o.value === finalVal);
            if (!exists)
                return null;
        }
        else if (el.type === 'number' || el.type === 'range') {
            let n = Number(v);
            if (!Number.isFinite(n))
                return null;
            if (el.min !== '' && Number.isFinite(Number(el.min)))
                n = Math.max(Number(el.min), n);
            if (el.max !== '' && Number.isFinite(Number(el.max)))
                n = Math.min(Number(el.max), n);
            finalVal = String(n);
        }
        el.value = finalVal;
        el.dispatchEvent(new Event('change', { bubbles: true }));
        el.dispatchEvent(new Event('input', { bubbles: true }));
        return finalVal;
    };
    if (action === 'set_params') {
        const wV = setVal('img_width', p.width, false);
        if (wV !== null) summaryParts.push('w=' + wV);
        const hV = setVal('img_height', p.height, false);
        if (hV !== null) summaryParts.push('h=' + hV);
        const stV = setVal('img_steps', p.steps, false);
        if (stV !== null) summaryParts.push('steps=' + stV);
        const cfgV = setVal('img_cfg', p.cfg !== undefined ? p.cfg : p.cfg_scale, false);
        if (cfgV !== null) summaryParts.push('cfg=' + cfgV);
        const seedV = setVal('img_seed', p.seed, false);
        if (seedV !== null) summaryParts.push('seed=' + seedV);
        const rawStr = p.strength !== undefined ? p.strength : p.denoising_strength;
        const strV = setVal('img_edit_strength', rawStr, false);
        if (strV !== null) {
            setVal('img_strength_range', strV, false);
            summaryParts.push('str=' + strV);
        }
        const smpV = setVal('img_sampler', p.sampler !== undefined ? p.sampler : p.sampler_name, false);
        if (smpV !== null) summaryParts.push('sampler=' + smpV);
        const schV = setVal('img_scheduler', p.scheduler, false);
        if (schV !== null) summaryParts.push('sched=' + schV);
        const clipV = setVal('img_clip_skip', p.clip_skip, false);
        if (clipV !== null) summaryParts.push('clip=' + clipV);
        const batchV = setVal('img_batch_count', p.batch_size, false);
        if (batchV !== null) summaryParts.push('batch=' + batchV);
        const mdlV = setVal('img_model', p.active_model !== undefined ? p.active_model : p.model, false);
        if (mdlV !== null) summaryParts.push('model=' + mdlV);
        if (typeof imgStudioSyncArPills === 'function')
            imgStudioSyncArPills();
        if (summaryParts.length === 0)
            summaryParts.push('skipped');
    }
    else if (action === 'set_prompt') {
        if (p.prompt !== undefined && p.prompt !== null && setVal('img_prompt', p.prompt, true) !== null) {
            if (typeof imgStudioRefreshPromptMeta === 'function')
                imgStudioRefreshPromptMeta();
            summaryParts.push(p.prompt === '' ? 'prompt cleared' : 'prompt');
        }
        const negV = p.negative_prompt !== undefined ? p.negative_prompt : p.neg_prompt;
        if (negV !== undefined && negV !== null && setVal('img_neg_prompt', negV, true) !== null) {
            imgStudioUserEditedNegPrompt = true;
            summaryParts.push(negV === '' ? 'negative cleared' : 'negative');
        }
        if (summaryParts.length === 0)
            summaryParts.push('skipped');
    }
    else if (action === 'set_controlnet') {
        if (p.clear && Array.isArray(imgStudioCnUnits)) {
            imgStudioCnUnits = [];
            if (typeof imgStudioRenderCnUnits === 'function') imgStudioRenderCnUnits();
            if (typeof imgStudioUpdateCnCount === 'function') imgStudioUpdateCnCount();
            summaryParts.push('cleared');
        }
        else if (typeof imgStudioAddCnUnit === 'function') {
            const hasWeight = p.weight !== undefined && p.weight !== null && String(p.weight).trim() !== '';
            const weightNum = hasWeight ? Number(p.weight) : 0.75;
            const weight = Number.isFinite(weightNum) ? weightNum : 0.75;
            const gsNum = (p.guidance_start !== undefined && p.guidance_start !== null && String(p.guidance_start).trim() !== '') ? Number(p.guidance_start) : 0.0;
            const geNum = (p.guidance_end !== undefined && p.guidance_end !== null && String(p.guidance_end).trim() !== '') ? Number(p.guidance_end) : 1.0;
            const cnOpts = {
                model: p.model ? String(p.model) : '',
                preprocessor: p.preprocessor ? String(p.preprocessor) : 'canny',
                weight: weight,
                guidance_start: Number.isFinite(gsNum) ? gsNum : 0.0,
                guidance_end: Number.isFinite(geNum) ? geNum : 1.0,
                enabled: p.enabled !== false,
            };
            const hasInvert = typeof p.invert === 'boolean';
            if (hasInvert)
                cnOpts.invert = p.invert;
            const addedUnit = imgStudioAddCnUnit(cnOpts);
            if (hasInvert) {
                const targetUnit = (addedUnit && typeof addedUnit === 'object')
                    ? addedUnit
                    : (Array.isArray(imgStudioCnUnits) && imgStudioCnUnits.length > 0 ? imgStudioCnUnits[imgStudioCnUnits.length - 1] : null);
                if (targetUnit && typeof targetUnit === 'object')
                    targetUnit.invert = p.invert;
            }
            if (typeof imgStudioUpdateCnCount === 'function')
                imgStudioUpdateCnCount();
            summaryParts.push(String(p.preprocessor || p.model || 'unit') + (hasInvert ? (' invert=' + (p.invert ? 'on' : 'off')) : ''));
        }
        else {
            summaryParts.push('unavailable');
        }
    }
    else if (action === 'apply_scan_to_art') {
        const b = document.getElementById('img_scan_to_art_btn');
        if (b) {
            b.click();
            summaryParts.push('preset applied');
            if (p.threshold !== undefined && p.threshold !== null && String(p.threshold).trim() !== '') {
                const tNum = Number(p.threshold);
                if (Number.isFinite(tNum)) {
                    const tVal = Math.round(Math.max(0, Math.min(255, tNum)));
                    const scanCn = Array.isArray(imgStudioCnUnits)
                        ? imgStudioCnUnits.find((u) => u && (u.preprocessor === 'lineart' || u.preprocessor === 'canny' || u.preprocessor === 'scribble' || u.preprocessor === 'threshold'))
                        : null;
                    if (scanCn) {
                        scanCn.threshold = tVal;
                        if (typeof imgStudioRenderCnUnits === 'function')
                            imgStudioRenderCnUnits();
                        summaryParts.push('threshold=' + tVal);
                    }
                    else {
                        summaryParts.push('threshold=' + tVal + ' (no CN unit)');
                    }
                }
            }
            if (p.denoise !== undefined && p.denoise !== null && String(p.denoise).trim() !== '') {
                const dV = setVal('img_edit_strength', p.denoise, false);
                if (dV !== null) {
                    setVal('img_strength_range', dV, false);
                    summaryParts.push('denoise=' + dV);
                }
            }
            if (typeof p.bg_mode === 'string' && p.bg_mode.trim() !== '') {
                summaryParts.push('bg_mode=' + p.bg_mode.trim() + ' (unsupported)');
            }
        }
        else {
            summaryParts.push('unavailable');
        }
    }
    else if (action === 'toggle_compare') {
        const hasMode = typeof p.mode === 'string' && p.mode.trim() !== '';
        const hasBool = (typeof p.active === 'boolean') || (typeof p.enabled === 'boolean');
        let modeMapped = '';
        if (hasMode) {
            const rawMode = p.mode.trim().toLowerCase();
            if (rawMode === 'off' || rawMode === 'none')
                modeMapped = 'off';
            else if (rawMode === 'canvas' || rawMode === 'before' || rawMode === 'side_by_side' || rawMode === 'split' || rawMode === 'slider')
                modeMapped = 'canvas';
            else if (rawMode === 'control' || rawMode === 'control_map' || rawMode === 'controlnet')
                modeMapped = 'control';
            const modeV = modeMapped ? setVal('img_compare_mode', modeMapped, false) : null;
            if (modeV !== null)
                summaryParts.push('mode=' + modeV);
            else
                summaryParts.push('mode=' + rawMode + ' (unsupported)');
        }
        const cmpBtn = document.getElementById('img_canvas_compare_btn');
        if (cmpBtn) {
            if (hasBool || !hasMode) {
                const want = (typeof p.active === 'boolean') ? p.active : (typeof p.enabled === 'boolean' ? p.enabled : !imgStudioBeforeCompareActive);
                if (want !== imgStudioBeforeCompareActive)
                    cmpBtn.click();
                summaryParts.push(want ? 'on' : 'off');
            }
            else if (modeMapped === 'off' && imgStudioBeforeCompareActive) {
                cmpBtn.click();
                summaryParts.push('off');
            }
        }
        else if (!hasMode) {
            summaryParts.push('unavailable');
        }
    }
    else if (action === 'undo') {
        if (imgStudioUserEditedSinceAgent && !p.force) {
            summaryParts.push('refused: user has manual edits since last AI action');
        }
        else if (typeof imgStudioPerformUndo === 'function') {
            const rawSteps = (p.steps !== undefined && p.steps !== null) ? p.steps : ((p.count !== undefined && p.count !== null) ? p.count : 1);
            const stepsNum = Number(rawSteps);
            const steps = (Number.isFinite(stepsNum) && stepsNum >= 1) ? Math.min(20, Math.round(stepsNum)) : 1;
            let applied = 0;
            for (let i = 0; i < steps; i++) {
                if (!imgStudioPerformUndo())
                    break;
                applied++;
            }
            if (applied > 0) {
                imgStudioUserEditedSinceAgent = false;
                if (typeof imgStudioCompositeLayersPreview === 'function')
                    imgStudioCompositeLayersPreview();
                if (typeof imgStudioRenderLayersList === 'function')
                    imgStudioRenderLayersList();
                if (typeof imgStudioSyncUndoButtons === 'function')
                    imgStudioSyncUndoButtons();
                summaryParts.push(applied === 1 ? 'done' : ('undid ' + applied + ' steps'));
            }
            else {
                summaryParts.push('nothing to undo');
            }
        }
        else {
            summaryParts.push('unavailable');
        }
    }
    else if (action === 'redo') {
        if (typeof imgStudioPerformRedo === 'function') {
            const rawSteps = (p.steps !== undefined && p.steps !== null) ? p.steps : ((p.count !== undefined && p.count !== null) ? p.count : 1);
            const stepsNum = Number(rawSteps);
            const steps = (Number.isFinite(stepsNum) && stepsNum >= 1) ? Math.min(20, Math.round(stepsNum)) : 1;
            let applied = 0;
            for (let i = 0; i < steps; i++) {
                if (!imgStudioPerformRedo())
                    break;
                applied++;
            }
            if (applied > 0) {
                if (typeof imgStudioCompositeLayersPreview === 'function')
                    imgStudioCompositeLayersPreview();
                if (typeof imgStudioRenderLayersList === 'function')
                    imgStudioRenderLayersList();
                if (typeof imgStudioSyncUndoButtons === 'function')
                    imgStudioSyncUndoButtons();
                summaryParts.push(applied === 1 ? 'done' : ('redid ' + applied + ' steps'));
            }
            else {
                summaryParts.push('nothing to redo');
            }
        }
        else {
            summaryParts.push('unavailable');
        }
    }
    else if (action === 'flatten') {
        if (typeof imgStudioFlattenLayersToCanvas === 'function') {
            imgStudioAgentApplyingAction = true;
            try {
                imgStudioFlattenLayersToCanvas();
                imgStudioUserEditedSinceAgent = false;
            }
            finally {
                imgStudioAgentApplyingAction = false;
            }
            summaryParts.push('done');
        }
        else {
            summaryParts.push('unavailable');
        }
    }
    else if (action === 'clear_mask') {
        if (imgStudioMaskCtx && imgStudioMaskBuf)
            imgStudioMaskCtx.clearRect(0, 0, imgStudioMaskBuf.width, imgStudioMaskBuf.height);
        imgStudioAutoMaskApplied = false;
        imgStudioAutoSelectionApplied = false;
        imgStudioSelection = { active: false, coverage: 0, bbox: null, maskB64: '' };
        imgStudioMaskDirty = true;
        imgStudioUserEditedSinceAgent = false;
        if (typeof imgStudioRenderMaskOverlay === 'function') imgStudioRenderMaskOverlay();
        if (typeof imgStudioRenderSelectionOverlay === 'function') imgStudioRenderSelectionOverlay();
        if (typeof imgStudioUpdateMaskBadge === 'function') imgStudioUpdateMaskBadge();
        summaryParts.push('cleared');
    }
    else if (action === 'open_export') {
        if (typeof p.format === 'string' && p.format.trim() !== '') {
            const rawFmt = p.format.trim().toLowerCase();
            const normFmt = rawFmt === 'jpg' ? 'jpeg' : rawFmt;
            const fmtV = setVal('img_format', normFmt, false);
            if (fmtV !== null)
                summaryParts.push('format=' + fmtV);
            else
                summaryParts.push('format=' + rawFmt + ' (unsupported)');
        }
        if (p.quality !== undefined && p.quality !== null && String(p.quality).trim() !== '') {
            const qNum = Number(p.quality);
            if (Number.isFinite(qNum) && qNum >= 1 && qNum <= 100) {
                summaryParts.push('quality=' + Math.round(qNum) + ' (no numeric quality control)');
            }
        }
        const dl = document.getElementById('img_download_link');
        const href = dl ? String(dl.getAttribute('href') || '').trim() : '';
        const hasValidHref = !!(href && href !== '#' && !/^javascript:/i.test(href));
        if (dl && hasValidHref) {
            dl.click();
            summaryParts.push('downloaded');
        }
        else {
            summaryParts.push('no output to export');
        }
    }
    else if (action === 'run_layer_ops') {
        const opsArr = Array.isArray(p.ops) ? p.ops : [];
        if (opsArr.length === 0) {
            summaryParts.push('no layer ops');
        }
        else if (typeof imgStudioExecuteEditorOps === 'function') {
            const reqSessionId = imgStudioAgentState.sessionId;
            const reqSeq = imgStudioAgentState.runSeq;
            const prevQueue = (typeof window !== 'undefined' && window._imgStudioAgentApplyQueue) ? window._imgStudioAgentApplyQueue : Promise.resolve();
            const queuedOps = prevQueue.then(() => {
                if (imgStudioAgentState.sessionId !== reqSessionId || imgStudioAgentState.runSeq !== reqSeq)
                    return false;
                return imgStudioExecuteEditorOps(opsArr, { fromAgent: true, fromAiEdit: true, commitToCanvas: true });
            }).then((res) => {
                if (imgStudioAgentState.sessionId !== reqSessionId || imgStudioAgentState.runSeq !== reqSeq || res === false)
                    return res;
                if (res && typeof res === 'object') {
                    const skipped = Array.isArray(res.skippedOps) ? res.skippedOps : [];
                    const applied = Array.isArray(res.appliedOps) ? res.appliedOps : [];
                    if (res.ok === false || res.error) {
                        const msg = res.error ? String(res.error) : ('skipped ' + skipped.length + ' op(s)');
                        imgStudioAgentSetStatus('Layer op failed: ' + msg, true);
                    }
                    else if (skipped.length > 0) {
                        imgStudioAgentSetStatus('Layer op partial: skipped ' + skipped.join('; '), true);
                    }
                    else {
                        imgStudioAgentSetStatus('Applied ' + applied.length + ' layer op(s)', false);
                    }
                }
                return res;
            }).catch((err) => {
                if (imgStudioAgentState.sessionId === reqSessionId && imgStudioAgentState.runSeq === reqSeq) {
                    const msg = err && err.message ? err.message : String(err);
                    imgStudioAgentSetStatus('Layer op failed: ' + msg, true);
                }
                return false;
            });
            if (typeof window !== 'undefined')
                window._imgStudioAgentApplyQueue = queuedOps;
            summaryParts.push('queued ' + opsArr.length + ' layer op(s)');
        }
        else {
            summaryParts.push('layer ops unavailable');
        }
    }
    else if (action === 'snapshot_save') {
        const sanitizeSnapName = (raw, fallback) => {
            const s = String(raw || '').trim().replace(/[^a-zA-Z0-9._-]/g, '_').slice(0, 48);
            return s || fallback;
        };
        const snap = (typeof imgStudioCaptureCanvasSnapshot === 'function') ? imgStudioCaptureCanvasSnapshot() : null;
        if (!snap) {
            summaryParts.push('unavailable');
        }
        else {
            const name = sanitizeSnapName(p.name, 'snap_' + (imgStudioSnapshots.size + 1));
            if (imgStudioSnapshots.has(name))
                imgStudioSnapshots.delete(name);
            while (imgStudioSnapshots.size >= IMG_STUDIO_MAX_SNAPSHOTS) {
                const oldestKey = imgStudioSnapshots.keys().next().value;
                if (oldestKey === undefined)
                    break;
                imgStudioSnapshots.delete(oldestKey);
            }
            imgStudioSnapshots.set(name, snap);
            summaryParts.push('saved:' + name);
        }
    }
    else if (action === 'snapshot_restore') {
        const name = String(p.name || '').trim().replace(/[^a-zA-Z0-9._-]/g, '_').slice(0, 48);
        const snap = name ? imgStudioSnapshots.get(name) : null;
        if (!snap) {
            summaryParts.push('not_found:' + (name || '(empty)'));
        }
        else if (typeof imgStudioRestoreCanvasSnapshot === 'function') {
            if (typeof imgStudioPushUndo === 'function')
                imgStudioPushUndo({ fromAgent: true });
            imgStudioRestoreCanvasSnapshot(snap);
            imgStudioUserEditedSinceAgent = false;
            if (typeof imgStudioCompositeLayersPreview === 'function')
                imgStudioCompositeLayersPreview();
            if (typeof imgStudioRenderLayersList === 'function')
                imgStudioRenderLayersList();
            if (typeof imgStudioSyncUndoButtons === 'function')
                imgStudioSyncUndoButtons();
            summaryParts.push('restored:' + name);
        }
        else {
            summaryParts.push('unavailable');
        }
    }
    else if (action === 'snapshot_list') {
        summaryParts.push('snapshots:' + Array.from(imgStudioSnapshots.keys()).join(','));
    }
    else if (action === 'save_skill') {
        const saved = imgStudioAgentUpsertSessionSkill({
            id: p.id,
            title: p.title,
            summary: p.summary,
            body: p.body,
            tags: p.tags,
        });
        if (saved) {
            imgStudioAgentRenderSkillsList();
            summaryParts.push('saved ' + saved.id);
        }
        else {
            summaryParts.push('missing id');
        }
    }
    else if (action === 'delete_skill') {
        const removed = imgStudioAgentDeleteSessionSkill(p.id);
        imgStudioAgentRenderSkillsList();
        summaryParts.push(removed ? ('deleted ' + String(p.id || '').trim()) : 'not found');
    }
    if (logEl && action) {
        const chip = document.createElement('div');
        chip.className = 'img-agent-ui-action-chip';
        chip.textContent = 'Studio: ' + action + (summaryParts.length > 0 ? ' (' + summaryParts.join(', ') + ')' : '');
        logEl.appendChild(chip);
        imgStudioAgentScrollLog();
    }
}
function imgStudioAgentHandleEvent(eventName, payload) {
    const ev = (payload && typeof payload === 'object') ? payload : {};
    if (eventName === 'session') {
        if (ev.session_id)
            imgStudioAgentState.sessionId = String(ev.session_id);
        if (ev.max_turns !== undefined && ev.max_turns !== null)
            imgStudioAgentState.maxTurns = Number(ev.max_turns) || 0;
        imgStudioAgentSetStatus(ev.status ? String(ev.status) : 'Ready', false);
        imgStudioAgentSyncBadge();
    }
    else if (eventName === 'thinking') {
        const body = imgStudioAgentGetOrCreateThinking(ev.turn);
        if (body && typeof ev.delta === 'string') {
            body.textContent += ev.delta;
            imgStudioAgentSetStatus('Thinking…', false);
            imgStudioAgentScrollLog();
        }
    }
    else if (eventName === 'message') {
        const body = imgStudioAgentGetOrCreateAssistantMsg(ev.turn);
        if (body && typeof ev.delta === 'string') {
            body.textContent += ev.delta;
            const tKey = String(ev.turn !== undefined && ev.turn !== null ? ev.turn : '0');
            imgStudioAgentState.turnTextBuf.set(tKey, (imgStudioAgentState.turnTextBuf.get(tKey) || '') + ev.delta);
            imgStudioAgentScrollLog();
        }
    }
    else if (eventName === 'tool_start') {
        imgStudioAgentHandleToolStart(ev);
    }
    else if (eventName === 'tool_result') {
        imgStudioAgentHandleToolResult(ev);
    }
    else if (eventName === 'ui_action') {
        imgStudioAgentHandleUiAction(ev);
    }
    else if (eventName === 'staged_layer') {
        imgStudioAgentAddStagedCard(ev);
    }
    else if (eventName === 'ask_user') {
        imgStudioAgentFlushTurnText();
        imgStudioAgentSetStatus('Waiting for your reply…', false);
        imgStudioAgentRenderAskUser(ev);
    }
    else if (eventName === 'done') {
        imgStudioAgentFlushTurnText();
        imgStudioAgentClearToolTimers();
        if (ev.session_id)
            imgStudioAgentState.sessionId = String(ev.session_id);
        if (ev.status === 'waiting_user') {
            imgStudioAgentSetStatus('Waiting for your reply…', false);
        }
        else {
            const turnsUsed = ev.turns_used !== undefined ? String(ev.turns_used) : '?';
            const stagedCnt = ev.staged_count !== undefined ? String(ev.staged_count) : String(imgStudioAgentState.staged.length);
            imgStudioAgentSetStatus((ev.status ? String(ev.status) : 'Ready') + ' (' + turnsUsed + ' turns, ' + stagedCnt + ' staged)', false);
        }
        imgStudioAgentSyncBadge();
    }
    else if (eventName === 'error') {
        imgStudioAgentFlushTurnText();
        imgStudioAgentFailRunningTools('interrupted');
        const code = ev.code ? '[' + String(ev.code) + '] ' : '';
        const msg = ev.message ? String(ev.message) : 'agent error';
        imgStudioAgentSetStatus(code + msg, true);
        const body = imgStudioAgentGetOrCreateAssistantMsg('err_' + Date.now() + '_' + (++imgStudioAgentErrSeq));
        if (body)
            body.textContent = code + msg;
        imgStudioAgentScrollLog();
    }
}
async function imgStudioAgentParseSseStream(response, onEvent) {
    if (!response.body || typeof response.body.getReader !== 'function') {
        throw new Error('Streaming SSE body unavailable in this browser');
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let buffer = '';
    let curEvent = 'message';
    let curData = [];
    const dispatch = () => {
        if (curData.length === 0) {
            curEvent = 'message';
            return;
        }
        const raw = curData.join('\n');
        const evt = curEvent;
        curEvent = 'message';
        curData = [];
        let parsed = null;
        try {
            parsed = JSON.parse(raw);
        }
        catch (_e) {
            const snippet = raw.slice(0, 200);
            if (evt === 'done') {
                onEvent('error', { code: 'sse_parse_error', message: 'Malformed done event: ' + snippet, parse_error: true });
                return;
            }
            if (evt === 'error') {
                onEvent('error', { code: 'sse_parse_error', message: snippet || 'Malformed error event', parse_error: true });
                return;
            }
            parsed = { delta: raw, parse_error: true };
        }
        onEvent(evt, parsed);
    };
    const processLine = (rawLine) => {
        const line = rawLine.endsWith('\r') ? rawLine.slice(0, -1) : rawLine;
        if (line === '') {
            dispatch();
        }
        else if (line.startsWith(':')) {
            // SSE comment heartbeat
        }
        else if (line.startsWith('event:')) {
            curEvent = line.slice(6).trim() || 'message';
        }
        else if (line.startsWith('data:')) {
            const v = line.slice(5);
            curData.push(v.startsWith(' ') ? v.slice(1) : v);
        }
    };
    while (true) {
        const step = await reader.read();
        if (step.done)
            break;
        buffer += decoder.decode(step.value, { stream: true });
        let nlIdx = buffer.indexOf('\n');
        while (nlIdx !== -1) {
            const line = buffer.slice(0, nlIdx);
            buffer = buffer.slice(nlIdx + 1);
            processLine(line);
            nlIdx = buffer.indexOf('\n');
        }
    }
    buffer += decoder.decode();
    if (buffer.length > 0) {
        const tailLines = buffer.split('\n');
        for (let i = 0; i < tailLines.length; i++) {
            processLine(tailLines[i]);
        }
    }
    dispatch();
}
function imgStudioAgentLayersMeta() {
    if (!Array.isArray(imgStudioLayers) || imgStudioLayers.length === 0)
        return [];
    if (typeof imgStudioEnsureLayerShortIds === 'function')
        imgStudioEnsureLayerShortIds();
    const canvas = document.getElementById('img_canvas');
    const cw = (canvas && canvas.width > 0) ? Math.round(Number(canvas.width)) : 0;
    const ch = (canvas && canvas.height > 0) ? Math.round(Number(canvas.height)) : 0;
    const normBlend = typeof imgStudioNormBlendKey === 'function' ? imgStudioNormBlendKey : (v) => String(v || 'normal');
    return imgStudioLayers
        .filter((l) => l && typeof l === 'object')
        .slice(0, 64)
        .map((l) => ({
            id: String(l.shortId || l.id || '').slice(0, 64),
            label: String(l.name || l.label || '').slice(0, 128),
            kind: String(l.kind || l.type || 'raster').slice(0, 32),
            visible: l.visible !== false,
            opacity: Number.isFinite(Number(l.opacity)) ? Number(Math.max(0, Math.min(1, Number(l.opacity))).toFixed(3)) : 1,
            blend_mode: normBlend(l.blend || l.blend_mode || 'normal'),
            width: (l.canvas && Number(l.canvas.width) > 0) ? Math.round(Number(l.canvas.width)) : (Number.isFinite(Number(l.width)) && Number(l.width) > 0 ? Math.round(Number(l.width)) : cw),
            height: (l.canvas && Number(l.canvas.height) > 0) ? Math.round(Number(l.canvas.height)) : (Number.isFinite(Number(l.height)) && Number(l.height) > 0 ? Math.round(Number(l.height)) : ch),
            active: (l.id === imgStudioActiveLayerId),
            is_base: Boolean(l.isBase),
            is_base_mask: Boolean(l.isBaseMask),
            clip: Boolean(l.clip),
            has_mask: Boolean(l.maskCanvas || l.maskB64),
            agent_layer_id: l.agentLayerId ? String(l.agentLayerId).slice(0, 64) : '',
        }));
}
async function imgStudioAgentRun(opts) {
    const o = (opts && typeof opts === 'object') ? opts : {};
    const userReply = typeof o.userReply === 'string' ? o.userReply.trim() : '';
    const explicitInstr = typeof o.instruction === 'string' ? o.instruction.trim() : '';
    const compEl = document.getElementById('img_agent_composer_input');
    const instruction = userReply ? '' : (explicitInstr || (compEl ? compEl.value.trim() : ''));
    if (!instruction && !userReply) {
        imgStudioAgentShowPanel(true);
        imgStudioAgentSetStatus('Enter a message first', true);
        if (compEl)
            compEl.focus();
        return;
    }
    if (imgStudioAgentState.running && !userReply) {
        imgStudioAgentSetStatus('Agent running — wait or click Stop before sending', false);
        return;
    }
    const preAwaitSeq = imgStudioAgentState.runSeq;
    imgStudioAgentState.running = true;
    if (typeof window !== 'undefined' && window._imgStudioAgentApplyQueue) {
        try {
            await window._imgStudioAgentApplyQueue;
        }
        catch (_e) { }
    }
    if (imgStudioAgentState.runSeq !== preAwaitSeq)
        return;
    if (imgStudioAgentState.pendingAskEl) {
        if (typeof imgStudioAgentState.pendingAskEl.remove === 'function')
            imgStudioAgentState.pendingAskEl.remove();
        imgStudioAgentState.pendingAskEl = null;
    }
    if (imgStudioAiEditAbortController) {
        try { imgStudioAiEditAbortController.abort(); } catch (_e) { }
    }
    const aiAbort = typeof imgStudioBeginAbortableOp === 'function' ? imgStudioBeginAbortableOp() : (typeof AbortController !== 'undefined' ? new AbortController() : null);
    const mySeq = ++imgStudioAgentState.runSeq;
    imgStudioAiEditAbortController = aiAbort;
    imgStudioAgentState.activeAbort = aiAbort;
    imgStudioAgentState.running = true;
    imgStudioAgentClearToolTimers();
    imgStudioAgentState.toolCards.clear();
    imgStudioAgentState.turnMsgEls.clear();
    imgStudioAgentState.turnThinkEls.clear();
    imgStudioAgentState.turnTextBuf.clear();
    imgStudioAgentShowPanel(true);
    imgStudioAgentSyncBadge();
    const pendingAttachments = (!o.skipAttachments && Array.isArray(imgStudioAgentState.attachments))
        ? imgStudioAgentState.attachments.slice(0, IMG_STUDIO_AGENT_MAX_REFS)
        : [];
    const referenceImagesPayload = pendingAttachments.map((att) => ({
        image_b64: att.dataUrl,
        label: att.name,
    }));
    if (!o.skipAttachments && pendingAttachments.length > 0) {
        imgStudioAgentState.attachments = [];
        imgStudioAgentRenderAttachments();
    }
    if (userReply) {
        imgStudioAgentAddUserMsg(userReply, pendingAttachments);
    }
    else {
        imgStudioAgentAddUserMsg(instruction, pendingAttachments);
        if (compEl && (!explicitInstr || explicitInstr === compEl.value.trim())) {
            compEl.value = '';
            imgStudioAgentResizeComposer();
        }
    }
    imgStudioAgentSetStatus('Thinking…', false);
    const effortEl = document.getElementById('img_agent_reasoning_effort');
    const reasoningEffort = (effortEl && (effortEl.value === 'low' || effortEl.value === 'medium' || effortEl.value === 'high')) ? effortEl.value : 'medium';
    const info = typeof imgStudioActiveModelInfo === 'function' ? imgStudioActiveModelInfo() : { name: '' };
    const hasMask = typeof imgStudioMaskHasContent === 'function' ? imgStudioMaskHasContent() : false;
    const isFollowUp = !!userReply || (!!imgStudioAgentState.sessionId && !o.forceNewSession);
    const priorHistory = Array.isArray(imgStudioAgentState.chatHistory)
        ? imgStudioAgentState.chatHistory.slice(-20)
        : [];
    if (!imgStudioAgentState.originalGoal && !userReply && instruction) {
        imgStudioAgentState.originalGoal = String(instruction).trim().slice(0, 2000);
    }
    imgStudioAgentRecordHistory('user', userReply || instruction);
    const currentCanvasB64 = typeof imgStudioCanvasB64 === 'function' ? imgStudioCanvasB64() : '';
    if (!isFollowUp || !imgStudioAgentState.originalImageB64) {
        imgStudioAgentState.originalImageB64 = currentCanvasB64;
    }
    let currentImgB64 = currentCanvasB64;
    const autoApplyOn = typeof imgStudioAgentAutoApplyEnabled === 'function' ? imgStudioAgentAutoApplyEnabled() : true;
    if (isFollowUp && Array.isArray(imgStudioAgentState.staged) && imgStudioAgentState.staged.length > 0) {
        for (let si = imgStudioAgentState.staged.length - 1; si >= 0; si--) {
            const st = imgStudioAgentState.staged[si];
            if (!st || st.kind !== 'image' || !st.png_b64)
                continue;
            const stagedNewerThanCanvas = typeof st.canvas_rev !== 'number' || typeof imgStudioCanvasRev !== 'number' || st.canvas_rev >= imgStudioCanvasRev;
            if (!autoApplyOn || stagedNewerThanCanvas) {
                const stagedUri = typeof imgStudioAgentDataUri === 'function'
                    ? imgStudioAgentDataUri(st.png_b64)
                    : (st.png_b64.startsWith('data:') ? st.png_b64 : ('data:image/png;base64,' + st.png_b64));
                if (stagedUri) {
                    currentImgB64 = stagedUri;
                    break;
                }
            }
        }
    }
    const originalImgB64 = imgStudioAgentState.originalImageB64 || currentImgB64;
    const body = isFollowUp
        ? {
            session_id: imgStudioAgentState.sessionId,
            instruction: userReply ? '' : instruction,
            user_reply: userReply || instruction,
            image_b64: currentImgB64,
            original_image_b64: originalImgB64,
            mask_b64: hasMask && typeof imgStudioExportMaskB64 === 'function' ? imgStudioExportMaskB64() : '',
            active_model: info && info.name ? String(info.name) : '',
            reasoning_effort: reasoningEffort,
            max_turns: 0,
        }
        : {
            session_id: '',
            instruction: instruction,
            user_reply: '',
            image_b64: currentImgB64,
            original_image_b64: originalImgB64,
            mask_b64: hasMask && typeof imgStudioExportMaskB64 === 'function' ? imgStudioExportMaskB64() : '',
            active_model: info && info.name ? String(info.name) : '',
            reasoning_effort: reasoningEffort,
            max_turns: 0,
        };
    if (imgStudioAgentState.originalGoal)
        body.original_goal = imgStudioAgentState.originalGoal;
    if (priorHistory.length > 0)
        body.chat_history = priorHistory;
    if (referenceImagesPayload.length > 0)
        body.reference_images = referenceImagesPayload;
    const layersMeta = imgStudioAgentLayersMeta();
    if (layersMeta.length > 0)
        body.layers = layersMeta;
    body.undo_depth = Array.isArray(imgStudioUndoStack) ? imgStudioUndoStack.length : 0;
    body.redo_depth = Array.isArray(imgStudioRedoStack) ? imgStudioRedoStack.length : 0;
    body.active_layer_id = imgStudioActiveLayerId || '';
    body.client_skills = imgStudioAgentLoadSessionSkills();
    body.snapshot_names = imgStudioSnapshots instanceof Map ? Array.from(imgStudioSnapshots.keys()) : [];
    try {
        const resp = await reqRaw('/v1/image/agent/edit', 'POST', JSON.stringify(body), aiAbort ? aiAbort.signal : undefined);
        if (mySeq !== imgStudioAgentState.runSeq || imgStudioAgentState.activeAbort !== aiAbort)
            return;
        if (!resp.ok) {
            const txt = await resp.text();
            throw new Error('/v1/image/agent/edit -> HTTP ' + resp.status + ': ' + txt.slice(0, 400));
        }
        let sawTerminalEvent = false;
        await imgStudioAgentParseSseStream(resp, (evName, payload) => {
            if (mySeq !== imgStudioAgentState.runSeq || imgStudioAgentState.activeAbort !== aiAbort)
                return;
            if ((evName === 'done' || evName === 'error') && !(payload && payload.parse_error))
                sawTerminalEvent = true;
            imgStudioAgentHandleEvent(evName, payload);
        });
        if (mySeq !== imgStudioAgentState.runSeq || imgStudioAgentState.activeAbort !== aiAbort)
            return;
        if (!sawTerminalEvent)
            throw new Error('Connection lost (server restarted or crashed mid-run).');
    }
    catch (e) {
        if (mySeq !== imgStudioAgentState.runSeq)
            return;
        imgStudioAgentFlushTurnText();
        if (e && e.name === 'AbortError') {
            imgStudioAgentFailRunningTools('stopped');
            imgStudioAgentSetStatus('Stopped', false);
        }
        else {
            const msg = e && e.message ? e.message : String(e);
            imgStudioAgentFailRunningTools('interrupted');
            imgStudioAgentSetStatus(msg, true);
            const body = imgStudioAgentGetOrCreateAssistantMsg('err_' + Date.now() + '_' + (++imgStudioAgentErrSeq));
            if (body)
                body.textContent = msg;
            imgStudioAgentScrollLog();
        }
    }
    finally {
        if (imgStudioAiEditAbortController === aiAbort)
            imgStudioAiEditAbortController = null;
        if (imgStudioAgentState.activeAbort === aiAbort) {
            imgStudioAgentState.activeAbort = null;
            imgStudioAgentState.running = false;
            imgStudioAgentClearToolTimers();
        }
        if (typeof imgStudioEndAbortableOp === 'function')
            imgStudioEndAbortableOp(aiAbort);
        imgStudioAgentSyncBadge();
    }
}
async function imgStudioClearAiEdits(opts) {
    const o = opts && typeof opts === 'object' ? opts : {};
    const restoreOriginal = o.restoreOriginal !== false;
    const keepChat = !!o.keepChat;
    ++imgStudioAssistSeq;
    imgStudioBatchCancelled = true;
    imgStudioGridCancel = true;
    imgStudioBatchQueueCancel = true;
    const shouldInterrupt = !!(imgStudioGenerating || imgStudioActiveAbortControllers.size > 0);
    imgStudioAbortActiveOps();
    if (shouldInterrupt)
        reqJson('/sdapi/v1/interrupt', 'POST', '{}').catch(() => { });
    if (typeof imgStudioPushUndo === 'function')
        imgStudioPushUndo();
    if (typeof imgStudioSetBusy === 'function')
        imgStudioSetBusy(false);
    const origUri = (imgStudioAiEditChat && imgStudioAiEditChat.originalSourceUri) ? String(imgStudioAiEditChat.originalSourceUri) : '';
    if (restoreOriginal && origUri && typeof imgStudioLoadDataUrlOntoCanvas === 'function') {
        await new Promise((resolve) => {
            imgStudioLoadDataUrlOntoCanvas(origUri, {
                preserveAiEditChat: true,
                syncDims: true,
                skipUndo: true,
                onLoaded: () => resolve(true),
                onError: () => resolve(false),
            });
        });
    }
    if (imgStudioMaskCtx && imgStudioMaskBuf)
        imgStudioMaskCtx.clearRect(0, 0, imgStudioMaskBuf.width, imgStudioMaskBuf.height);
    imgStudioAutoMaskApplied = false;
    imgStudioOutpaintApplied = false;
    imgStudioMaskDirty = true;
    imgStudioSelection = { active: false, coverage: 0, bbox: null, maskB64: '' };
    imgStudioAutoSelectionApplied = false;
    imgStudioPcSelImg = null;
    imgStudioPcSelImgSrc = '';
    imgStudioPcCropRect = null;
    imgStudioPcLassoPts = [];
    const invEl = document.getElementById('img_mask_invert_server');
    if (invEl)
        invEl.checked = false;
    if (typeof imgStudioRenderMaskOverlay === 'function')
        imgStudioRenderMaskOverlay();
    if (typeof imgStudioRenderSelectionOverlay === 'function')
        imgStudioRenderSelectionOverlay();
    if (Array.isArray(imgStudioLayers)) {
        imgStudioLayers = imgStudioLayers.filter((l) => !(l && l.aiGenerated));
        if (!imgStudioLayers.some((l) => l && l.id === imgStudioActiveLayerId))
            imgStudioActiveLayerId = 'layer_base';
        if (typeof imgStudioCompositeLayersPreview === 'function')
            imgStudioCompositeLayersPreview();
        if (typeof imgStudioRenderLayersList === 'function')
            imgStudioRenderLayersList();
    }
    if (Array.isArray(imgStudioCnUnits)) {
        imgStudioCnUnits = imgStudioCnUnits.filter((u) => !(u && u.auto_planned));
        if (typeof imgStudioRenderCnUnits === 'function')
            imgStudioRenderCnUnits();
        if (typeof imgStudioUpdateCnCount === 'function')
            imgStudioUpdateCnCount();
    }
    const loraHost = document.getElementById('img_lora_rows');
    if (loraHost && typeof loraHost.querySelectorAll === 'function') {
        let loraChanged = false;
        Array.from(loraHost.querySelectorAll('.img-studio-lora-row')).forEach((row) => {
            if (row && row.dataset && row.dataset['autoPlanned'] === '1') {
                if (typeof row.remove === 'function')
                    row.remove();
                loraChanged = true;
            }
        });
        if (loraChanged && typeof imgStudioUpdateLoraCount === 'function')
            imgStudioUpdateLoraCount();
    }
    if (!keepChat) {
        imgStudioResetAiEditChat();
        if (typeof imgStudioAgentClearLocalUi === 'function')
            imgStudioAgentClearLocalUi(true);
    }
    else {
        const agentAbort = imgStudioAgentState.activeAbort;
        imgStudioAgentState.runSeq++;
        imgStudioAgentState.activeAbort = null;
        imgStudioAgentState.running = false;
        if (agentAbort) {
            try { agentAbort.abort(); } catch (_e) { }
            if (typeof imgStudioEndAbortableOp === 'function')
                imgStudioEndAbortableOp(agentAbort);
        }
        if (typeof imgStudioAgentFailRunningTools === 'function')
            imgStudioAgentFailRunningTools('stopped');
        if (typeof imgStudioAgentClearToolTimers === 'function')
            imgStudioAgentClearToolTimers();
        imgStudioAgentState.staged = [];
        imgStudioAgentState.originalImageB64 = '';
        const stagedList = document.getElementById('img_agent_staged_list');
        if (stagedList)
            stagedList.innerHTML = '';
        if (imgStudioAgentState.pendingAskEl) {
            if (typeof imgStudioAgentState.pendingAskEl.remove === 'function')
                imgStudioAgentState.pendingAskEl.remove();
            imgStudioAgentState.pendingAskEl = null;
        }
        if (typeof imgStudioAgentSyncBadge === 'function')
            imgStudioAgentSyncBadge();
        if (imgStudioAiEditChat) {
            if (typeof imgStudioAgentClosePreview === 'function')
                imgStudioAgentClosePreview();
            imgStudioAiEditChat.latestOutputUri = origUri || '';
            imgStudioAiEditChat.composedPreviewUri = '';
            imgStudioAiEditChat.lastComposeMeta = null;
            imgStudioAiEditChat.workflowPlan = [];
            imgStudioAiEditChat.currentStepIndex = 0;
            imgStudioAiEditChat.pendingPlan = null;
            if (typeof imgStudioRenderWorkflowPlan === 'function')
                imgStudioRenderWorkflowPlan();
            if (typeof imgStudioRenderAiEditRefs === 'function')
                imgStudioRenderAiEditRefs();
            if (typeof imgStudioRenderAiEditChat === 'function')
                imgStudioRenderAiEditChat();
        }
    }
    if (typeof window !== 'undefined')
        window._imgStudioAgentApplyQueue = Promise.resolve();
    const aiEditInput = document.getElementById('img_ai_edit_input');
    if (aiEditInput)
        aiEditInput.value = '';
    imgStudioAssistLastPlan = null;
    const statusEl = document.getElementById('img_ai_edit_status');
    if (statusEl) {
        statusEl.textContent = keepChat ? 'Restored original image & cleared AI mask/layers' : 'Cleared AI edits';
        statusEl.style.color = '';
    }
    if (typeof imgStudioShowError === 'function')
        imgStudioShowError('');
    if (typeof imgStudioSetWorkflow === 'function') {
        const hasCanvas = typeof imgStudioCanvasHasContent === 'function' ? imgStudioCanvasHasContent() : false;
        imgStudioSetWorkflow(hasCanvas ? 'img2img' : 'txt2img');
    }
}
function imgStudioFormatAiEditTurnSummary(res, fallbackStatus, composeMeta) {
    const lines = [];
    if (res && typeof res === 'object') {
        if (res.notes && String(res.notes).trim())
            lines.push(String(res.notes).trim());
        if (res.remaining_goal && String(res.remaining_goal).trim() && res.satisfied !== true)
            lines.push('Next: ' + String(res.remaining_goal).trim());
        if (res.prompt && String(res.prompt).trim()) {
            const p = String(res.prompt).trim();
            lines.push('Prompt: ' + (p.length > 260 ? (p.slice(0, 257) + '...') : p));
        }
    }
    const cm = (composeMeta && typeof composeMeta === 'object') ? composeMeta : null;
    if (cm) {
        if (cm.baseLabel)
            lines.push('Base: ' + cm.baseLabel);
        if (Array.isArray(cm.savedRefs) && cm.savedRefs.length > 0)
            lines.push('Saved: ' + cm.savedRefs.join(', '));
        if (Array.isArray(cm.appliedOps) && cm.appliedOps.length > 0) {
            const compOnly = cm.appliedOps.filter((op) => op && op.kind !== 'editor_op');
            if (compOnly.length > 0) {
                const opDescs = compOnly.map((op) => {
                    const sTag = op.src_region ? (' ' + imgStudioFormatRegionTag(op.src_region)) : '';
                    const dTag = op.dst_region ? (' -> ' + imgStudioFormatRegionTag(op.dst_region)) : '';
                    return op.ref + sTag + dTag + ' ' + (op.protect ? 'protect' : 'blend');
                });
                lines.push('Composed: ' + opDescs.join('; '));
            }
        }
        if (Array.isArray(cm.editorOps) && cm.editorOps.length > 0)
            lines.push('Tools: ' + cm.editorOps.join(', '));
        if (Array.isArray(cm.skippedOps) && cm.skippedOps.length > 0)
            lines.push('Skipped: ' + cm.skippedOps.join('; '));
    }
    if (lines.length === 0 && fallbackStatus)
        lines.push(String(fallbackStatus));
    return lines.join('\n') || 'Edit pass applied.';
}
async function imgStudioPlanAiEditWorkflowOnly() {
    const instrEl = document.getElementById('img_ai_edit_input');
    const statusEl = document.getElementById('img_ai_edit_status');
    const setInlineStatus = (txt, isErr) => {
        if (statusEl) {
            statusEl.textContent = txt || '';
            statusEl.style.color = isErr ? '#fca5a5' : '';
        }
        if (txt)
            imgStudioSetStatus(txt, undefined, !!isErr);
    };
    if (imgStudioGenerating) {
        setInlineStatus('generation already running', true);
        return;
    }
    const inputText = instrEl ? String(instrEl.value || '').trim() : '';
    const isFollowUp = !!(imgStudioAiEditChat.active && (imgStudioAiEditChat.latestOutputUri || imgStudioAiEditChat.originalSourceUri));
    if (!inputText) {
        setInlineStatus(isFollowUp ? 'Enter revision feedback first' : 'Describe the workflow to plan first', true);
        if (instrEl)
            instrEl.focus();
        return;
    }
    const hasCanvas = imgStudioCanvasHasContent();
    if (!hasCanvas && !imgStudioLastOutputUri && !(isFollowUp && imgStudioAiEditChat.originalSourceUri)) {
        setInlineStatus('Drop or generate an image first', true);
        return;
    }
    const seq = ++imgStudioAssistSeq;
    const assistBtnIds = ['img_assist_enhance_btn', 'img_assist_neg_btn', 'img_assist_vars_btn', 'img_assist_desc_canvas_btn', 'img_assist_desc_out_btn', 'img_assist_plan_btn', 'img_ai_edit_plan_only_btn', 'img_ai_edit_run_btn', 'img_ai_edit_chat_reset_btn'];
    const setAssistDisabled = (dis) => assistBtnIds.forEach((id) => {
        const b = document.getElementById(id);
        if (b)
            b.disabled = dis;
    });
    setAssistDisabled(true);
    imgStudioShowError('');
    try {
        const origPromptEl = document.getElementById('img_prompt');
        const origNegEl = document.getElementById('img_neg_prompt');
        const curPromptVal = origPromptEl ? String(origPromptEl.value || '') : '';
        const curNegVal = origNegEl ? String(origNegEl.value || '') : '';
        let originalImgB64 = '';
        let originalPrompt = curPromptVal;
        let effectiveInstr = inputText;
        let userFeedback = '';
        if (!isFollowUp) {
            const rawImg = hasCanvas ? imgStudioCanvasB64() : imgStudioLastOutputUri;
            originalImgB64 = await imgStudioPrepareAssistImageB64(rawImg);
            if (seq !== imgStudioAssistSeq)
                return;
            const preservedSavedRefs = Array.isArray(imgStudioAiEditChat.namedRefs)
                ? imgStudioAiEditChat.namedRefs.filter((nr) => nr && !nr.userAttached)
                : [];
            imgStudioAiEditChat = {
                active: true,
                round: 1,
                originalInstruction: inputText,
                originalPrompt: originalPrompt,
                originalSourceUri: originalImgB64,
                originalSourceManualRev: imgStudioManualEditRev,
                latestOutputUri: '',
                composedPreviewUri: '',
                lastComposeMeta: null,
                iterations: [],
                namedRefs: preservedSavedRefs,
                workflowPlan: [],
                currentStepIndex: 0,
                pendingPlan: null,
                turns: [{ role: 'user', text: inputText, meta: 'Plan' }],
            };
            imgStudioSyncExtraNamedRefs();
        }
        else {
            originalPrompt = imgStudioAiEditChat.originalPrompt;
            const liveOrig = (imgStudioAiEditChat.originalSourceUri && imgStudioAiEditChat.originalSourceManualRev === imgStudioManualEditRev) ? imgStudioAiEditChat.originalSourceUri : '';
            originalImgB64 = liveOrig || (await imgStudioPrepareAssistImageB64(imgStudioCanvasB64()));
            if (seq !== imgStudioAssistSeq)
                return;
            effectiveInstr = imgStudioAiEditChat.originalInstruction || inputText;
            userFeedback = inputText;
            imgStudioAiEditChat.pendingPlan = null;
            imgStudioAiEditChat.turns.push({ role: 'user', text: inputText, meta: 'Plan revision' });
        }
        imgStudioRenderAiEditRefs();
        imgStudioRenderAiEditChat();
        if (instrEl)
            instrEl.value = '';
        const info = imgStudioActiveModelInfo();
        const rec = imgStudioRecommendedForModel(info.name, info.rawArch || info.arch);
        const compatCns = imgStudioReadyCompatCnNames(info.arch);
        const availLoras = imgStudioLoras.map((l) => (l && l.name ? String(l.name) : '')).filter(Boolean);
        const wEl = document.getElementById('img_width');
        const hEl = document.getElementById('img_height');
        const hasMask = imgStudioMaskHasContent();
        const maskB64 = hasMask ? imgStudioExportMaskB64() : '';
        const extraRefs = imgStudioExtraRefsPayload();
        const namedRefs = imgStudioNamedRefsPayload(extraRefs.length);
        const planPayload = {
            action: 'plan_edit',
            instruction: effectiveInstr,
            chat_history: imgStudioAiEditChatHistoryPayload(imgStudioAiEditChat.turns),
            original_prompt: originalPrompt,
            prompt: originalPrompt,
            negative_prompt: curNegVal,
            image_b64: originalImgB64,
            model: info.name,
            arch: info.rawArch || info.arch,
            has_mask: hasMask,
            available_controlnets: compatCns,
            active_controlnets: imgStudioActiveControlNetsPayload(),
            available_loras: availLoras,
            workflow_plan: imgStudioAiEditChat.workflowPlan,
            layer_stack: imgStudioBuildLayerStackSummary(imgStudioAiEditChat.round || 1),
            width: wEl ? imgStudioIntOr(wEl.value, rec.width) : rec.width,
            height: hEl ? imgStudioIntOr(hEl.value, rec.height) : rec.height,
        };
        if (maskB64)
            planPayload.mask_b64 = maskB64;
        if (extraRefs.length > 0)
            planPayload.reference_images_b64 = extraRefs;
        if (namedRefs.length > 0)
            planPayload.named_references = namedRefs;
        if (userFeedback)
            planPayload.user_feedback = userFeedback;
        setInlineStatus('planning workflow...', false);
        const r = await reqJson('/v1/image/prompt-assist', 'POST', JSON.stringify(planPayload));
        if (seq !== imgStudioAssistSeq)
            return;
        if (!r || r.ok === false) {
            const errMsg = (r && r.notes) ? String(r.notes) : 'assistant returned no workflow plan';
            setInlineStatus(errMsg, true);
            imgStudioAiEditChat.turns.push({ role: 'assistant', text: errMsg, meta: 'Plan error' });
            imgStudioRenderAiEditChat();
            return;
        }
        imgStudioApplyWorkflowPlanFromRes(r);
        imgStudioAiEditChat.pendingPlan = r;
        const planLines = imgStudioFormatWorkflowPlanSummary(imgStudioAiEditChat.workflowPlan);
        const plannedSaveNames = Array.isArray(r.save_references)
            ? r.save_references.slice(0, 4).filter((sr) => sr && sr.name).map((sr) => String(sr.name) + (sr.region ? ' (crop)' : ''))
            : [];
        const plannedCompDescs = Array.isArray(r.composite_ops)
            ? r.composite_ops.slice(0, 8).filter((op) => op && typeof op === 'object').map((op) => {
                const sReg = imgStudioNormRefRegion(op.src_region);
                const dReg = imgStudioNormRefRegion(op.dst_region);
                return String(op.ref || '?')
                    + (sReg ? (' ' + imgStudioFormatRegionTag(sReg)) : '')
                    + (dReg ? (' -> ' + imgStudioFormatRegionTag(dReg)) : '')
                    + ' ' + (op.protect === true ? 'protect' : 'blend');
            })
            : [];
        const summary = [
            r.notes ? String(r.notes).trim() : '',
            planLines ? ('Steps:\n' + planLines) : '',
            r.base_image ? ('Base: ' + String(r.base_image).trim()) : '',
            plannedSaveNames.length > 0 ? ('Save refs: ' + plannedSaveNames.join(', ')) : '',
            plannedCompDescs.length > 0 ? ('Composite ops: ' + plannedCompDescs.join('; ')) : '',
            !planLines && r.prompt ? ('Prompt: ' + String(r.prompt).trim()) : '',
        ].filter(Boolean).join('\n') || 'Workflow plan ready.';
        imgStudioAiEditChat.turns.push({ role: 'assistant', text: summary, meta: 'Plan ready' });
        imgStudioRenderWorkflowPlan();
        imgStudioRenderAiEditChat();
        setInlineStatus('workflow plan ready — review or click Run Planned Workflow', false);
    }
    catch (e) {
        if (seq !== imgStudioAssistSeq)
            return;
        const msg = e && e.message ? e.message : String(e);
        setInlineStatus('workflow planning failed', true);
        imgStudioShowError('Plan Workflow: ' + msg);
    }
    finally {
        if (seq === imgStudioAssistSeq)
            setAssistDisabled(false);
        imgStudioRenderAiEditChat();
    }
}
async function imgStudioRunAutoAiEdit() {
    const instrEl = document.getElementById('img_ai_edit_input');
    const statusEl = document.getElementById('img_ai_edit_status');
    const passesEl = document.getElementById('img_ai_edit_passes');
    const refinePrevEl = document.getElementById('img_ai_edit_refine_prev');
    const refinePrev = refinePrevEl ? !!refinePrevEl.checked : true;
    const rawPasses = passesEl ? imgStudioIntOr(passesEl.value, 8) : 8;
    const maxPasses = Math.max(1, Math.min(50, rawPasses));
    const setInlineStatus = (txt, isErr) => {
        if (statusEl) {
            statusEl.textContent = txt || '';
            statusEl.style.color = isErr ? '#fca5a5' : '';
        }
        if (txt)
            imgStudioSetStatus(txt, undefined, !!isErr);
    };
    if (imgStudioGenerating) {
        setInlineStatus('generation already running', true);
        return;
    }
    const inputText = instrEl ? String(instrEl.value || '').trim() : '';
    const hasPendingPlan = !!imgStudioAiEditChat.pendingPlan;
    const usePendingPlan = hasPendingPlan && !inputText;
    const isFollowUp = !usePendingPlan && !!(imgStudioAiEditChat.active && imgStudioAiEditChat.latestOutputUri);
    if (!inputText && !usePendingPlan) {
        setInlineStatus(isFollowUp ? 'Enter follow-up feedback first' : 'Describe the change first', true);
        if (instrEl)
            instrEl.focus();
        return;
    }
    const hasCanvas = imgStudioCanvasHasContent();
    if (!hasCanvas && !imgStudioLastOutputUri && !((isFollowUp || usePendingPlan) && imgStudioAiEditChat.originalSourceUri)) {
        setInlineStatus('Drop or generate an image first', true);
        return;
    }
    const seq = ++imgStudioAssistSeq;
    const assistBtnIds = ['img_assist_enhance_btn', 'img_assist_neg_btn', 'img_assist_vars_btn', 'img_assist_desc_canvas_btn', 'img_assist_desc_out_btn', 'img_assist_plan_btn', 'img_ai_edit_plan_only_btn', 'img_ai_edit_run_btn', 'img_ai_edit_chat_reset_btn'];
    const setAssistDisabled = (dis) => assistBtnIds.forEach((id) => {
        const b = document.getElementById(id);
        if (b)
            b.disabled = dis;
    });
    const loadUriOntoCanvas = (uri, restoreMask) => new Promise((resolve, reject) => {
        imgStudioLoadDataUrlOntoCanvas(uri, {
            preserveAiEditChat: true,
            onLoaded: () => {
                if (restoreMask && imgStudioMaskCtx && imgStudioMaskBuf) {
                    if (restoreMask.width === imgStudioMaskBuf.width && restoreMask.height === imgStudioMaskBuf.height && restoreMask.data) {
                        imgStudioMaskCtx.putImageData(restoreMask, 0, 0);
                        imgStudioAutoMaskApplied = false;
                        imgStudioMaskDirty = true;
                        imgStudioRenderMaskOverlay();
                    }
                    else if (restoreMask.width > 0 && restoreMask.height > 0) {
                        const off = document.createElement('canvas');
                        off.width = restoreMask.width;
                        off.height = restoreMask.height;
                        const octx = off.getContext('2d');
                        if (octx) {
                            if (restoreMask.data)
                                octx.putImageData(restoreMask, 0, 0);
                            else
                                octx.drawImage(restoreMask, 0, 0, restoreMask.width, restoreMask.height);
                            imgStudioMaskCtx.clearRect(0, 0, imgStudioMaskBuf.width, imgStudioMaskBuf.height);
                            imgStudioMaskCtx.drawImage(off, 0, 0, imgStudioMaskBuf.width, imgStudioMaskBuf.height);
                            imgStudioAutoMaskApplied = false;
                            imgStudioMaskDirty = true;
                            imgStudioRenderMaskOverlay();
                        }
                    }
                }
                resolve(true);
            },
            onError: (msg) => reject(new Error(msg || 'failed to load output onto canvas')),
        });
    });
    const readAssistCtx = () => {
        const info = imgStudioActiveModelInfo();
        const rec = imgStudioRecommendedForModel(info.name, info.rawArch || info.arch);
        const compatCns = imgStudioReadyCompatCnNames(info.arch);
        const availLoras = imgStudioLoras.map((l) => (l && l.name ? String(l.name) : '')).filter(Boolean);
        const wEl = document.getElementById('img_width');
        const hEl = document.getElementById('img_height');
        const width = wEl ? imgStudioIntOr(wEl.value, rec.width) : rec.width;
        const height = hEl ? imgStudioIntOr(hEl.value, rec.height) : rec.height;
        return { info, rec, compatCns, availLoras, width, height };
    };
    const applyPlanAndWorkflow = (plan) => {
        imgStudioAssistLastPlan = plan;
        imgStudioApplyEditPlan();
        const summary = (statusEl && statusEl.textContent) ? statusEl.textContent : '';
        if (imgStudioMaskHasContent()) {
            imgStudioSetWorkflow('inpaint');
        }
        else {
            imgStudioSetWorkflow('img2img');
        }
        imgStudioUpdateCtaLabel();
        return summary;
    };
    const appendAssistantTurn = (res, fallbackText, metaTag, composeMeta) => {
        imgStudioAiEditChat.turns.push({
            role: 'assistant',
            text: imgStudioFormatAiEditTurnSummary(res, fallbackText, composeMeta),
            meta: metaTag || ('Round ' + imgStudioAiEditChat.round),
        });
        imgStudioRenderAiEditChat();
    };
    setAssistDisabled(true);
    imgStudioShowError('');
    imgStudioBatchCancelled = false;
    imgStudioLastGenError = false;
    let roundNum = 1;
    let appendedAssistantTurn = false;
    let aiAbort = null;
    try {
        const origPromptEl = document.getElementById('img_prompt');
        const origNegEl = document.getElementById('img_neg_prompt');
        const curPromptVal = origPromptEl ? String(origPromptEl.value || '') : '';
        const curNegVal = origNegEl ? String(origNegEl.value || '') : '';
        let userHasManualMask = imgStudioMaskHasContent() && !imgStudioAutoMaskApplied;
        let savedManualMask = null;
        if (userHasManualMask && imgStudioMaskCtx && imgStudioMaskBuf) {
            try {
                savedManualMask = imgStudioMaskCtx.getImageData(0, 0, imgStudioMaskBuf.width, imgStudioMaskBuf.height);
            }
            catch (_e) {
                savedManualMask = null;
                if (imgStudioMaskBuf.width > 0 && imgStudioMaskBuf.height > 0) {
                    const off = document.createElement('canvas');
                    off.width = imgStudioMaskBuf.width;
                    off.height = imgStudioMaskBuf.height;
                    const octx = off.getContext('2d');
                    if (octx) {
                        octx.drawImage(imgStudioMaskBuf, 0, 0);
                        savedManualMask = off;
                    }
                }
            }
        }
        let originalPrompt = curPromptVal;
        let originalImgB64 = '';
        let effectiveInstr = inputText;
        let userFeedback = '';
        let pass1WorkingUri = '';
        let pass1WorkingB64 = '';
        let precomputedPass1Plan = null;
        if (usePendingPlan) {
            precomputedPass1Plan = imgStudioAiEditChat.pendingPlan;
            imgStudioAiEditChat.pendingPlan = null;
            roundNum = imgStudioAiEditChat.round || 1;
            originalPrompt = imgStudioAiEditChat.originalPrompt;
            effectiveInstr = imgStudioAiEditChat.originalInstruction || '';
            const liveOrigPlan = (imgStudioAiEditChat.originalSourceUri && imgStudioAiEditChat.originalSourceManualRev === imgStudioManualEditRev) ? imgStudioAiEditChat.originalSourceUri : '';
            originalImgB64 = liveOrigPlan || (await imgStudioPrepareAssistImageB64(imgStudioCanvasB64()));
            if (seq !== imgStudioAssistSeq || imgStudioBatchCancelled) {
                if (imgStudioBatchCancelled && seq === imgStudioAssistSeq)
                    setInlineStatus('AI Edit cancelled (pass 1/' + maxPasses + ')', false);
                return;
            }
        }
        else if (!isFollowUp) {
            if (hasPendingPlan)
                imgStudioAiEditChat.pendingPlan = null;
            const shouldPromoteLastOutput = !hasCanvas && !!imgStudioLastOutputUri;
            let rawImg = '';
            if (shouldPromoteLastOutput) {
                setInlineStatus('loading last output...', false);
                await loadUriOntoCanvas(imgStudioLastOutputUri, userHasManualMask ? savedManualMask : null);
                if (seq !== imgStudioAssistSeq)
                    return;
                rawImg = imgStudioCanvasB64() || imgStudioLastOutputUri;
            }
            else {
                rawImg = imgStudioCanvasB64();
            }
            originalImgB64 = await imgStudioPrepareAssistImageB64(rawImg);
            if (seq !== imgStudioAssistSeq || imgStudioBatchCancelled) {
                if (imgStudioBatchCancelled && seq === imgStudioAssistSeq)
                    setInlineStatus('AI Edit cancelled (pass 1/' + maxPasses + ')', false);
                return;
            }
            if (hasPendingPlan && inputText) {
                roundNum = imgStudioAiEditChat.round || 1;
                originalPrompt = imgStudioAiEditChat.originalPrompt;
                effectiveInstr = imgStudioAiEditChat.originalInstruction || inputText;
                userFeedback = inputText;
                imgStudioAiEditChat.turns.push({ role: 'user', text: inputText, meta: 'Plan revision' });
            }
            else {
                roundNum = 1;
                const preservedSavedRefs = Array.isArray(imgStudioAiEditChat.namedRefs)
                    ? imgStudioAiEditChat.namedRefs.filter((nr) => nr && !nr.userAttached)
                    : [];
                imgStudioAiEditChat = {
                    active: true,
                    round: roundNum,
                    originalInstruction: inputText,
                    originalPrompt: originalPrompt,
                    originalSourceUri: originalImgB64,
                    originalSourceManualRev: imgStudioManualEditRev,
                    latestOutputUri: '',
                    composedPreviewUri: '',
                    lastComposeMeta: null,
                    iterations: [],
                    namedRefs: preservedSavedRefs,
                    workflowPlan: [],
                    currentStepIndex: 0,
                    pendingPlan: null,
                    turns: [{ role: 'user', text: inputText, meta: 'Round ' + roundNum }],
                };
            }
            imgStudioSyncExtraNamedRefs();
        }
        else {
            if (hasPendingPlan)
                imgStudioAiEditChat.pendingPlan = null;
            roundNum = imgStudioAiEditChat.round + 1;
            originalPrompt = imgStudioAiEditChat.originalPrompt;
            const liveOrigFollow = (imgStudioAiEditChat.originalSourceUri && imgStudioAiEditChat.originalSourceManualRev === imgStudioManualEditRev) ? imgStudioAiEditChat.originalSourceUri : '';
            originalImgB64 = liveOrigFollow || (await imgStudioPrepareAssistImageB64(imgStudioCanvasB64()));
            if (seq !== imgStudioAssistSeq || imgStudioBatchCancelled) {
                if (imgStudioBatchCancelled && seq === imgStudioAssistSeq)
                    setInlineStatus('AI Edit cancelled (pass 1/' + maxPasses + ')', false);
                return;
            }
            effectiveInstr = imgStudioAiEditChat.originalInstruction || inputText;
            userFeedback = inputText;
            if (refinePrev) {
                pass1WorkingUri = imgStudioAiEditChat.latestOutputUri;
                pass1WorkingB64 = await imgStudioPrepareAssistImageB64(pass1WorkingUri);
                if (seq !== imgStudioAssistSeq || imgStudioBatchCancelled) {
                    if (imgStudioBatchCancelled && seq === imgStudioAssistSeq)
                        setInlineStatus('AI Edit cancelled (pass 1/' + maxPasses + ')', false);
                    return;
                }
            }
            imgStudioAiEditChat.round = roundNum;
            imgStudioAiEditChat.turns.push({
                role: 'user',
                text: inputText,
                meta: 'Round ' + roundNum + (refinePrev ? ' · refine' : ' · retry'),
            });
        }
        imgStudioRenderAiEditRefs();
        imgStudioRenderAiEditChat();
        if (instrEl)
            instrEl.value = '';
        const hasManualMask1 = imgStudioHasManualMask();
        const hasActiveMask1 = imgStudioMaskHasContent();
        const activeMaskB641 = hasActiveMask1 ? imgStudioExportMaskB64() : '';
        const activeCns1 = imgStudioActiveControlNetsPayload();
        const extraRefs1 = imgStudioExtraRefsPayload();
        const namedRefs1 = imgStudioNamedRefsPayload(extraRefs1.length);
        const passHistory = [];
        const ctx1 = readAssistCtx();
        const useReviewForPass1 = isFollowUp && refinePrev;
        setInlineStatus(useReviewForPass1 ? 'reviewing feedback...' : 'planning edit...', false);
        const pass1Payload = useReviewForPass1 ? {
            action: 'review_edit',
            instruction: effectiveInstr,
            user_feedback: userFeedback,
            chat_history: imgStudioAiEditChatHistoryPayload(imgStudioAiEditChat.turns),
            original_prompt: originalPrompt,
            prompt: curPromptVal,
            negative_prompt: curNegVal,
            image_b64: pass1WorkingB64,
            original_image_b64: originalImgB64,
            pass_index: 1,
            max_passes: maxPasses,
            history: '',
            model: ctx1.info.name,
            arch: ctx1.info.rawArch || ctx1.info.arch,
            has_mask: hasManualMask1,
            auto_mask_active: !hasManualMask1 && hasActiveMask1,
            available_controlnets: ctx1.compatCns,
            active_controlnets: activeCns1,
            available_loras: ctx1.availLoras,
            workflow_plan: imgStudioAiEditChat.workflowPlan,
            current_step_index: imgStudioAiEditChat.currentStepIndex,
            layer_stack: imgStudioBuildLayerStackSummary(roundNum),
            width: ctx1.width,
            height: ctx1.height,
        } : {
            action: 'plan_edit',
            instruction: effectiveInstr,
            chat_history: imgStudioAiEditChatHistoryPayload(imgStudioAiEditChat.turns),
            original_prompt: originalPrompt,
            prompt: originalPrompt,
            negative_prompt: curNegVal,
            image_b64: originalImgB64,
            model: ctx1.info.name,
            arch: ctx1.info.rawArch || ctx1.info.arch,
            has_mask: hasManualMask1,
            auto_mask_active: !hasManualMask1 && hasActiveMask1,
            available_controlnets: ctx1.compatCns,
            active_controlnets: activeCns1,
            available_loras: ctx1.availLoras,
            workflow_plan: imgStudioAiEditChat.workflowPlan,
            current_step_index: imgStudioAiEditChat.currentStepIndex,
            layer_stack: imgStudioBuildLayerStackSummary(roundNum),
            width: ctx1.width,
            height: ctx1.height,
        };
        if (activeMaskB641)
            pass1Payload.mask_b64 = activeMaskB641;
        if (extraRefs1.length > 0)
            pass1Payload.reference_images_b64 = extraRefs1;
        if (namedRefs1.length > 0)
            pass1Payload.named_references = namedRefs1;
        if (!useReviewForPass1 && userFeedback)
            pass1Payload.user_feedback = userFeedback;
        aiAbort = (typeof AbortController !== 'undefined') ? new AbortController() : null;
        imgStudioAiEditAbortController = aiAbort;
        const aiSignal = aiAbort ? aiAbort.signal : undefined;
        const r = precomputedPass1Plan
            ? precomputedPass1Plan
            : await reqJson('/v1/image/prompt-assist', 'POST', JSON.stringify(pass1Payload), aiSignal);
        if (seq !== imgStudioAssistSeq || imgStudioBatchCancelled) {
            if (imgStudioBatchCancelled && seq === imgStudioAssistSeq)
                setInlineStatus('AI Edit cancelled (pass 1/' + maxPasses + ')', false);
            return;
        }
        if (!r || r.ok === false) {
            const errMsg = (r && r.notes) ? String(r.notes) : 'assistant returned no edit plan';
            setInlineStatus(errMsg, true);
            appendAssistantTurn(r, errMsg, 'Round ' + roundNum + ' · error');
            appendedAssistantTurn = true;
            return;
        }
        imgStudioApplyWorkflowPlanFromRes(r);
        let lastRes = r;
        let lastSatisfied = !!(useReviewForPass1 && r.satisfied === true);
        const editModeMeta = (res) => (res && res.edit_mode ? (' · ' + String(res.edit_mode)) : '');
        const processRefOpsAndCompose = async (res, defaultWorkingUri, passIdx, avoidStaleLatest) => {
            let workingUri = defaultWorkingUri || '';
            let protectedRegions = [];
            let harmonizeRegions = [];
            const meta = {
                baseLabel: '',
                savedRefs: [],
                appliedOps: [],
                editorOps: [],
                skippedOps: [],
            };
            const latestCandidate = avoidStaleLatest
                ? (defaultWorkingUri || originalImgB64)
                : (imgStudioLastOutputUri || defaultWorkingUri || originalImgB64);
            if (res && Array.isArray(res.save_references) && res.save_references.length > 0) {
                const curMap = imgStudioGetNamedRefsMap();
                let savedAny = false;
                for (const sr of res.save_references.slice(0, 4)) {
                    if (!sr || typeof sr !== 'object')
                        continue;
                    const nm = imgStudioSanitizeRefName(sr.name);
                    if (!nm) {
                        meta.skippedOps.push('save_ref: empty/invalid name');
                        continue;
                    }
                    const srcKey = String(sr.source || 'latest').trim();
                    const srcLow = srcKey.toLowerCase();
                    let fullUri = '';
                    if (srcLow === 'original')
                        fullUri = originalImgB64;
                    else if (srcLow === 'latest')
                        fullUri = latestCandidate;
                    else {
                        const found = curMap[imgStudioSanitizeRefName(srcKey)];
                        fullUri = found ? (found.fullUri || found.uri || '') : '';
                    }
                    if (!fullUri) {
                        meta.skippedOps.push('save_ref "' + nm + '": unknown source "' + srcKey + '"');
                        continue;
                    }
                    const hasRegInput = sr.region !== undefined && sr.region !== null;
                    const reg = hasRegInput ? imgStudioNormRefRegion(sr.region) : null;
                    if (hasRegInput && !reg)
                        meta.skippedOps.push('save_ref "' + nm + '": invalid region (saved full image)');
                    const croppedUri = reg ? await imgStudioCropRegionDataUrl(fullUri, reg) : fullUri;
                    const saved = imgStudioUpsertNamedRef({
                        name: nm,
                        uri: croppedUri,
                        fullUri: fullUri,
                        region: reg,
                        note: sr.note ? String(sr.note) : '',
                        pass: passIdx,
                        userAttached: false,
                    });
                    if (saved) {
                        curMap[saved.name] = saved;
                        meta.savedRefs.push(saved.name + (reg ? ' (crop)' : ''));
                        savedAny = true;
                    }
                }
                if (savedAny) {
                    imgStudioRenderAiEditRefs();
                    if (typeof imgStudioRenderCnUnits === 'function')
                        imgStudioRenderCnUnits();
                }
            }
            const refsMap = imgStudioGetNamedRefsMap();
            refsMap.__original = originalImgB64;
            refsMap.__latest = latestCandidate;
            let baseUri = defaultWorkingUri || originalImgB64;
            if (res && res.base_image) {
                const biRaw = String(res.base_image).trim();
                const biLow = biRaw.toLowerCase();
                if (biLow === 'original') {
                    baseUri = originalImgB64;
                    meta.baseLabel = 'original';
                }
                else if (biLow === 'latest') {
                    baseUri = latestCandidate;
                    meta.baseLabel = 'latest';
                }
                else {
                    const foundBase = refsMap[imgStudioSanitizeRefName(biRaw)];
                    if (foundBase && (foundBase.fullUri || foundBase.uri)) {
                        baseUri = foundBase.fullUri || foundBase.uri;
                        meta.baseLabel = biRaw;
                    }
                    else {
                        meta.skippedOps.push('unknown base_image "' + biRaw + '" (kept default base)');
                        meta.baseLabel = 'default (missing "' + biRaw + '")';
                    }
                }
                workingUri = baseUri;
            }
            const hasCompOps = res && Array.isArray(res.composite_ops) && res.composite_ops.length > 0;
            const hasExtraLayers = res && Array.isArray(res.layers) && res.layers.length > 0;
            if ((hasCompOps || hasExtraLayers) && baseUri) {
                const composed = await imgStudioComposeReferenceCanvas(baseUri, res.composite_ops || [], refsMap, res.layers || []);
                workingUri = composed.dataUrl;
                protectedRegions = composed.protectedRegions;
                harmonizeRegions = composed.harmonizeRegions;
                meta.appliedOps = composed.appliedOps;
                if (composed.skippedOps.length > 0)
                    meta.skippedOps.push(...composed.skippedOps);
                if (composed.appliedOps.length > 0) {
                    imgStudioAiEditChat.composedPreviewUri = composed.dataUrl;
                    imgStudioAiEditChat.lastComposeMeta = meta;
                    imgStudioRenderAiEditRefs();
                }
            }
            else if ((hasCompOps || hasExtraLayers) && !baseUri) {
                meta.skippedOps.push('composite_ops skipped: no base image available');
            }
            if (res && Array.isArray(res.editor_ops) && res.editor_ops.length > 0 && typeof imgStudioExecuteEditorOps === 'function') {
                const edRes = await imgStudioExecuteEditorOps(res.editor_ops, { targetUri: workingUri || baseUri, fromAiEdit: true, commitToCanvas: !!(res && res.skip_diffusion === true), turn: passIdx });
                if (edRes.workingUri)
                    workingUri = edRes.workingUri;
                if (edRes.appliedOps.length > 0) {
                    meta.editorOps.push(...edRes.appliedOps);
                    meta.appliedOps.push(...edRes.appliedOps.map((lbl) => ({ ref: lbl, kind: 'editor_op', protect: false })));
                    imgStudioAiEditChat.composedPreviewUri = workingUri;
                    imgStudioAiEditChat.lastComposeMeta = meta;
                    imgStudioRenderAiEditRefs();
                }
                if (edRes.skippedOps.length > 0)
                    meta.skippedOps.push(...edRes.skippedOps);
            }
            return { workingUri: workingUri, protectedRegions: protectedRegions, harmonizeRegions: harmonizeRegions, meta: meta };
        };
        const applyMaskAndWorkflowForComp = (comp, planObj) => {
            const summary = applyPlanAndWorkflow(planObj);
            let maskChanged = false;
            if (comp && Array.isArray(comp.harmonizeRegions) && comp.harmonizeRegions.length > 0 && !userHasManualMask) {
                if (imgStudioUnionHarmonizeMaskRegions(comp.harmonizeRegions) > 0)
                    maskChanged = true;
            }
            if (comp && Array.isArray(comp.protectedRegions) && comp.protectedRegions.length > 0) {
                if (imgStudioSubtractProtectedMaskRegions(comp.protectedRegions) > 0)
                    maskChanged = true;
            }
            if (maskChanged || (comp && comp.harmonizeRegions && comp.harmonizeRegions.length > 0) || (comp && comp.protectedRegions && comp.protectedRegions.length > 0)) {
                if (imgStudioMaskHasContent())
                    imgStudioSetWorkflow('inpaint');
                else
                    imgStudioSetWorkflow('img2img');
                imgStudioUpdateCtaLabel();
            }
            return summary;
        };
        if (useReviewForPass1 && r.satisfied === true) {
            const satComp = await processRefOpsAndCompose(r, pass1WorkingUri, 1, false);
            setInlineStatus('AI Edit done (round ' + roundNum + ' · satisfied)', false);
            appendAssistantTurn(r, 'No further edits requested.', 'Round ' + roundNum + editModeMeta(r) + ' · satisfied', satComp.meta);
            appendedAssistantTurn = true;
            return;
        }
        const pass1Comp = await processRefOpsAndCompose(r, useReviewForPass1 ? pass1WorkingUri : '', 1, usePendingPlan);
        let plannedStatus = '';
        if (r.skip_diffusion !== true) {
            plannedStatus = applyMaskAndWorkflowForComp(pass1Comp, r);
            passHistory.push({ pass: 1, prompt: r.prompt ? String(r.prompt) : '', summary: plannedStatus });
            if (maxPasses > 1)
                setInlineStatus('Round ' + roundNum + ' · Pass 1/' + maxPasses + ': ' + (plannedStatus || 'running...'), false);
            else
                setInlineStatus(plannedStatus ? (plannedStatus + ' · running...') : 'running planned edit...', false);
        }
        if (typeof imgStudioGenerate !== 'function') {
            if (maxPasses === 1 && statusEl && statusEl.textContent && statusEl.textContent.endsWith(' · running...'))
                statusEl.textContent = statusEl.textContent.slice(0, -' · running...'.length);
            appendAssistantTurn(r, plannedStatus, 'Round ' + roundNum + editModeMeta(r), pass1Comp.meta);
            appendedAssistantTurn = true;
            return;
        }
        const showIntermediateComposedPreview = (workingUri, baselineUri) => {
            if (!workingUri || workingUri === baselineUri)
                return;
            const outImg = document.getElementById('img_output');
            if (outImg) {
                outImg.src = workingUri;
                outImg.style.display = 'block';
            }
            const emptyOut = document.getElementById('img_output_empty');
            if (emptyOut)
                emptyOut.style.display = 'none';
            const canvasPanel = document.getElementById('img_canvas_panel');
            if (canvasPanel)
                canvasPanel.classList.remove('img-canvas-collapsed');
            const toggleBtn = document.getElementById('img_canvas_toggle_btn');
            if (toggleBtn)
                toggleBtn.textContent = 'Hide Canvas';
            imgStudioCanvasExpandedInTxt2Img = true;
        };
        const promoteCompositeOnlyOutput = (resObj, compObj, passNum) => {
            imgStudioLastOutputUri = compObj.workingUri;
            imgStudioAiEditChat.latestOutputUri = compObj.workingUri;
            const outImg = document.getElementById('img_output');
            if (outImg) {
                outImg.src = compObj.workingUri;
                outImg.style.display = 'block';
            }
            const emptyOut = document.getElementById('img_output_empty');
            if (emptyOut)
                emptyOut.style.display = 'none';
            const canvasPanel = document.getElementById('img_canvas_panel');
            if (canvasPanel)
                canvasPanel.classList.remove('img-canvas-collapsed');
            const toggleBtn = document.getElementById('img_canvas_toggle_btn');
            if (toggleBtn)
                toggleBtn.textContent = 'Hide Canvas';
            imgStudioCanvasExpandedInTxt2Img = true;
            const b64Part = compObj.workingUri.includes(',') ? compObj.workingUri.split(',')[1] : '';
            const compEntry = {
                id: Date.now() + '_' + Math.random().toString(36).slice(2, 8),
                uri: compObj.workingUri,
                b64: b64Part,
                mime: 'image/png',
                fmt: 'png',
                seed: null,
                meta: { mode: 'composite', skip_diffusion: true, layers: compObj.meta.appliedOps.length },
                params: { prompt: String((resObj && resObj.prompt) || originalPrompt), mode: 'composite' },
                favorite: false,
                tags: ['composite'],
                created_at: Date.now(),
            };
            if (Array.isArray(imgStudioGallery)) {
                imgStudioGallery.unshift(compEntry);
                if (typeof IMG_STUDIO_MAX_GALLERY !== 'undefined' && imgStudioGallery.length > IMG_STUDIO_MAX_GALLERY)
                    imgStudioGallery.length = IMG_STUDIO_MAX_GALLERY;
                if (typeof imgStudioGalleryPersist !== 'undefined' && imgStudioGalleryPersist && typeof imgStudioIdbSaveEntry === 'function')
                    imgStudioIdbSaveEntry(compEntry);
                imgStudioSelectedGalleryIdx = 0;
                if (typeof imgStudioRenderGallery === 'function')
                    imgStudioRenderGallery();
            }
            imgStudioRecordAiEditIteration(compObj.workingUri, roundNum, passNum);
            imgStudioSaveWorkflowStepRef(compObj.workingUri, passNum);
            imgStudioAdvanceWorkflowStep();
            imgStudioRenderAiEditRefs();
            if (typeof imgStudioSyncOutputButtons === 'function')
                imgStudioSyncOutputButtons();
            setInlineStatus('Round ' + roundNum + ' · composed (no diffusion)', false);
            appendAssistantTurn(resObj, 'Composed layers directly (no diffusion).', 'Round ' + roundNum + ' · composed (no diffusion)', compObj.meta);
            appendedAssistantTurn = true;
        };
        let completedPasses = 1;
        let stoppedEarly = false;
        let lastCompMeta = pass1Comp.meta;
        if (r.skip_diffusion === true) {
            if (pass1Comp.meta.appliedOps.length > 0 && pass1Comp.workingUri) {
                promoteCompositeOnlyOutput(r, pass1Comp, 1);
                passHistory.push({ pass: 1, prompt: r.prompt ? String(r.prompt) : '', summary: 'composed (no diffusion)' });
                if (r.satisfied === true || maxPasses <= 1) {
                    return;
                }
                // Continue into the review_edit loop so the VLM visually inspects its deterministic edits!
            }
            else {
                const skipDetail = pass1Comp.meta.skippedOps.length > 0 ? (': ' + pass1Comp.meta.skippedOps.join('; ')) : '';
                const noOpMsg = 'No diffusion requested, but no editor ops applied' + skipDetail;
                setInlineStatus(noOpMsg, true);
                appendAssistantTurn(r, noOpMsg, 'Round ' + roundNum + ' · no ops applied', pass1Comp.meta);
                appendedAssistantTurn = true;
                return;
            }
        }
        else {
            imgStudioReconcileCnUnitsForArch(imgStudioActiveModelInfo().arch);
            imgStudioLastGenError = false;
            const pass1GenOpts = { originalImageB64: originalImgB64, fromAiEdit: true };
            if (pass1Comp.workingUri) {
                pass1GenOpts.imageOverrideB64 = pass1Comp.workingUri;
                if (pass1Comp.meta.appliedOps.length > 0)
                    showIntermediateComposedPreview(pass1Comp.workingUri, originalImgB64);
            }
            await imgStudioGenerate(pass1GenOpts);
            if (imgStudioLastGenError || seq !== imgStudioAssistSeq) {
                if (imgStudioLastGenError && seq === imgStudioAssistSeq) {
                    appendAssistantTurn(r, 'Generation failed.', 'Round ' + roundNum + ' · gen error');
                    appendedAssistantTurn = true;
                }
                return;
            }
            if (imgStudioBatchCancelled) {
                setInlineStatus('AI Edit cancelled (pass 1/' + maxPasses + ')', false);
                appendAssistantTurn(r, 'Cancelled during pass 1/' + maxPasses + '.', 'Round ' + roundNum + ' · cancelled');
                appendedAssistantTurn = true;
                return;
            }
            if (imgStudioLastOutputUri) {
                imgStudioAiEditChat.latestOutputUri = imgStudioLastOutputUri;
                imgStudioRecordAiEditIteration(imgStudioLastOutputUri, roundNum, 1);
                imgStudioSaveWorkflowStepRef(imgStudioLastOutputUri, 1);
                imgStudioAdvanceWorkflowStep();
                imgStudioRenderAiEditRefs();
            }
            if (maxPasses <= 1) {
                if (plannedStatus)
                    setInlineStatus(plannedStatus, false);
                else if (statusEl && statusEl.textContent === 'running planned edit...')
                    statusEl.textContent = '';
                appendAssistantTurn(lastRes, plannedStatus, 'Round ' + roundNum + editModeMeta(lastRes) + ' · pass 1/1', pass1Comp.meta);
                appendedAssistantTurn = true;
                return;
            }
            appendAssistantTurn(lastRes, plannedStatus || 'Pass 1 complete.', 'Round ' + roundNum + editModeMeta(lastRes) + ' · pass 1/' + maxPasses, pass1Comp.meta);
            appendedAssistantTurn = true;
        }
        for (let pass = 1; pass < maxPasses; pass++) {
            if (imgStudioBatchCancelled || imgStudioLastGenError || !imgStudioLastOutputUri || seq !== imgStudioAssistSeq) {
                stoppedEarly = true;
                if (imgStudioBatchCancelled) {
                    setInlineStatus('AI Edit cancelled (pass ' + pass + '/' + maxPasses + ')', false);
                    appendAssistantTurn(lastRes, 'Cancelled after pass ' + pass + '/' + maxPasses + '.', 'Round ' + roundNum + ' · cancelled');
                    appendedAssistantTurn = true;
                }
                break;
            }
            setInlineStatus('Round ' + roundNum + ' · Pass ' + pass + '/' + maxPasses + ' done · reviewing...', false);
            const latestB64 = await imgStudioPrepareAssistImageB64(imgStudioLastOutputUri);
            if (seq !== imgStudioAssistSeq || imgStudioBatchCancelled) {
                stoppedEarly = true;
                if (imgStudioBatchCancelled) {
                    setInlineStatus('AI Edit cancelled (pass ' + pass + '/' + maxPasses + ')', false);
                    appendAssistantTurn(lastRes, 'Cancelled after pass ' + pass + '/' + maxPasses + '.', 'Round ' + roundNum + ' · cancelled');
                    appendedAssistantTurn = true;
                }
                break;
            }
            const revCtx = readAssistCtx();
            const curPromptEl = document.getElementById('img_prompt');
            const curNegEl = document.getElementById('img_neg_prompt');
            const currentPrompt = curPromptEl ? String(curPromptEl.value || '') : '';
            const currentNegPrompt = curNegEl ? String(curNegEl.value || '') : '';
            const hasManualMaskRev = imgStudioHasManualMask();
            const hasActiveMaskRev = imgStudioMaskHasContent();
            const activeMaskB64Rev = hasActiveMaskRev ? imgStudioExportMaskB64() : '';
            const extraRefsRev = imgStudioExtraRefsPayload();
            const namedRefsRev = imgStudioNamedRefsPayload(extraRefsRev.length);
            const revPayload = {
                action: 'review_edit',
                instruction: effectiveInstr,
                chat_history: imgStudioAiEditChatHistoryPayload(imgStudioAiEditChat.turns),
                original_prompt: originalPrompt,
                prompt: currentPrompt,
                negative_prompt: currentNegPrompt,
                image_b64: latestB64,
                original_image_b64: originalImgB64,
                pass_index: pass,
                max_passes: maxPasses,
                history: imgStudioFormatPassHistory(passHistory, 1800),
                model: revCtx.info.name,
                arch: revCtx.info.rawArch || revCtx.info.arch,
                has_mask: hasManualMaskRev,
                auto_mask_active: !hasManualMaskRev && hasActiveMaskRev,
                available_controlnets: revCtx.compatCns,
                active_controlnets: imgStudioActiveControlNetsPayload(),
                available_loras: revCtx.availLoras,
                workflow_plan: imgStudioAiEditChat.workflowPlan,
                current_step_index: imgStudioAiEditChat.currentStepIndex,
                layer_stack: imgStudioBuildLayerStackSummary(pass + 1),
                width: revCtx.width,
                height: revCtx.height,
            };
            if (activeMaskB64Rev)
                revPayload.mask_b64 = activeMaskB64Rev;
            if (extraRefsRev.length > 0)
                revPayload.reference_images_b64 = extraRefsRev;
            if (namedRefsRev.length > 0)
                revPayload.named_references = namedRefsRev;
            if (userFeedback)
                revPayload.user_feedback = userFeedback;
            const rev = await reqJson('/v1/image/prompt-assist', 'POST', JSON.stringify(revPayload), aiSignal);
            if (seq !== imgStudioAssistSeq || imgStudioBatchCancelled) {
                stoppedEarly = true;
                if (imgStudioBatchCancelled) {
                    setInlineStatus('AI Edit cancelled (pass ' + pass + '/' + maxPasses + ')', false);
                    appendAssistantTurn(lastRes, 'Cancelled after pass ' + pass + '/' + maxPasses + '.', 'Round ' + roundNum + ' · cancelled');
                    appendedAssistantTurn = true;
                }
                break;
            }
            if (!rev || rev.ok === false) {
                const revErr = (rev && rev.notes) ? String(rev.notes) : ('review failed (pass ' + pass + '/' + maxPasses + ')');
                setInlineStatus(revErr, true);
                appendAssistantTurn(rev, revErr, 'Round ' + roundNum + ' · review error');
                appendedAssistantTurn = true;
                stoppedEarly = true;
                break;
            }
            lastRes = rev;
            imgStudioApplyWorkflowPlanFromRes(rev);
            if (rev.satisfied === true) {
                const revSatComp = await processRefOpsAndCompose(rev, imgStudioLastOutputUri, pass + 1, false);
                lastSatisfied = true;
                setInlineStatus('AI Edit done (pass ' + pass + '/' + maxPasses + ')', false);
                appendAssistantTurn(rev, 'Satisfied after pass ' + pass + '/' + maxPasses + '.', 'Round ' + roundNum + editModeMeta(rev) + ' · satisfied', revSatComp.meta);
                appendedAssistantTurn = true;
                stoppedEarly = true;
                break;
            }
            const passInputUri = imgStudioLastOutputUri;
            const revComp = await processRefOpsAndCompose(rev, passInputUri, pass + 1, false);
            lastCompMeta = revComp.meta;
            if (rev.skip_diffusion === true) {
                if (revComp.meta.appliedOps.length > 0 && revComp.workingUri) {
                    promoteCompositeOnlyOutput(rev, revComp, pass + 1);
                    completedPasses = pass + 1;
                    passHistory.push({ pass: completedPasses, prompt: rev.prompt ? String(rev.prompt) : '', summary: 'composed (no diffusion)' });
                    if (rev.satisfied === true || completedPasses >= maxPasses) {
                        stoppedEarly = true;
                        break;
                    }
                    continue;
                }
                const skipDetail = revComp.meta.skippedOps.length > 0 ? (': ' + revComp.meta.skippedOps.join('; ')) : '';
                const noOpMsg = 'No diffusion requested, but no editor ops applied' + skipDetail;
                setInlineStatus(noOpMsg, true);
                appendAssistantTurn(rev, noOpMsg, 'Round ' + roundNum + ' · no ops applied', revComp.meta);
                appendedAssistantTurn = true;
                stoppedEarly = true;
                break;
            }
            const nextSummary = applyMaskAndWorkflowForComp(revComp, rev);
            const nextGoal = (rev.remaining_goal && String(rev.remaining_goal).trim())
                ? String(rev.remaining_goal).trim()
                : (nextSummary || 'refining...');
            passHistory.push({ pass: pass + 1, prompt: rev.prompt ? String(rev.prompt) : '', summary: nextGoal });
            setInlineStatus('Round ' + roundNum + ' · Pass ' + (pass + 1) + '/' + maxPasses + ': ' + nextGoal, false);
            imgStudioReconcileCnUnitsForArch(imgStudioActiveModelInfo().arch);
            imgStudioLastGenError = false;
            if (revComp.meta.appliedOps.length > 0 && revComp.workingUri)
                showIntermediateComposedPreview(revComp.workingUri, passInputUri);
            await imgStudioGenerate({ imageOverrideB64: revComp.workingUri || passInputUri, originalImageB64: originalImgB64, fromAiEdit: true });
            completedPasses = pass + 1;
            if (imgStudioLastGenError || seq !== imgStudioAssistSeq) {
                stoppedEarly = true;
                if (imgStudioLastGenError && seq === imgStudioAssistSeq) {
                    appendAssistantTurn(rev, 'Generation failed on pass ' + completedPasses + '/' + maxPasses + '.', 'Round ' + roundNum + ' · gen error');
                    appendedAssistantTurn = true;
                }
                break;
            }
            if (imgStudioBatchCancelled) {
                setInlineStatus('AI Edit cancelled (pass ' + completedPasses + '/' + maxPasses + ')', false);
                appendAssistantTurn(rev, 'Cancelled during pass ' + completedPasses + '/' + maxPasses + '.', 'Round ' + roundNum + ' · cancelled');
                appendedAssistantTurn = true;
                stoppedEarly = true;
                break;
            }
            if (imgStudioLastOutputUri) {
                imgStudioAiEditChat.latestOutputUri = imgStudioLastOutputUri;
                imgStudioRecordAiEditIteration(imgStudioLastOutputUri, roundNum, completedPasses);
                imgStudioSaveWorkflowStepRef(imgStudioLastOutputUri, completedPasses);
                imgStudioAdvanceWorkflowStep();
                imgStudioRenderAiEditRefs();
            }
            appendAssistantTurn(rev, nextGoal, 'Round ' + roundNum + editModeMeta(rev) + ' · pass ' + completedPasses + '/' + maxPasses, revComp.meta);
            appendedAssistantTurn = true;
        }
        if (!stoppedEarly) {
            setInlineStatus('AI Edit done (pass ' + completedPasses + '/' + maxPasses + ')', false);
        }
        if (!appendedAssistantTurn) {
            const finalMeta = 'Round ' + roundNum + editModeMeta(lastRes) + (lastSatisfied ? ' · satisfied' : (' · pass ' + completedPasses + '/' + maxPasses));
            appendAssistantTurn(lastRes, 'Completed ' + completedPasses + '/' + maxPasses + ' passes.', finalMeta, lastCompMeta);
        }
    }
    catch (e) {
        if (seq !== imgStudioAssistSeq)
            return;
        if (e && e.name === 'AbortError') {
            setInlineStatus('cancelled', false);
            if (!appendedAssistantTurn && imgStudioAiEditChat.active)
                appendAssistantTurn(null, 'Cancelled.', 'Round ' + roundNum + ' · cancelled');
            return;
        }
        const msg = e && e.message ? e.message : String(e);
        setInlineStatus('AI edit failed', true);
        imgStudioShowError('AI Edit: ' + msg);
        if (!appendedAssistantTurn && imgStudioAiEditChat.active)
            appendAssistantTurn(null, 'AI Edit failed: ' + msg, 'Round ' + roundNum + ' · error');
    }
    finally {
        if (imgStudioAiEditAbortController === aiAbort)
            imgStudioAiEditAbortController = null;
        if (seq === imgStudioAssistSeq)
            setAssistDisabled(false);
        imgStudioRenderAiEditChat();
    }
}
async function imgStudioRunPromptAssist(action, sourceKind) {
    const seq = ++imgStudioAssistSeq;
    const assistBtnIds = ['img_assist_enhance_btn', 'img_assist_neg_btn', 'img_assist_vars_btn', 'img_assist_desc_canvas_btn', 'img_assist_desc_out_btn', 'img_assist_plan_btn', 'img_ai_edit_run_btn'];
    const setAssistDisabled = (dis) => assistBtnIds.forEach((id) => {
        const b = document.getElementById(id);
        if (b)
            b.disabled = dis;
    });
    const info = imgStudioActiveModelInfo();
    const pEl = document.getElementById('img_prompt');
    const nEl = document.getElementById('img_neg_prompt');
    const undoBtn = document.getElementById('img_assist_undo_btn');
    const body = {
        action: action,
        prompt: pEl ? pEl.value : '',
        negative_prompt: nEl ? nEl.value : '',
        model: info.name,
        arch: info.rawArch || info.arch,
    };
    setAssistDisabled(true);
    imgStudioShowError('');
    imgStudioSetStatus('assistant: ' + action + '...', undefined, false);
    try {
        if (action === 'describe' || action === 'plan_edit') {
            let rawImg = '';
            if (sourceKind === 'output') {
                if (!imgStudioLastOutputUri) {
                    imgStudioSetStatus('no output image to inspect', undefined, false);
                    return;
                }
                rawImg = imgStudioLastOutputUri;
            }
            else {
                rawImg = imgStudioCanvasB64();
            }
            body.image_b64 = await imgStudioPrepareAssistImageB64(rawImg);
            if (seq !== imgStudioAssistSeq)
                return;
        }
        if (action === 'plan_edit') {
            body.instruction = pEl ? pEl.value : '';
            body.original_prompt = pEl ? pEl.value : '';
            const rec = imgStudioRecommendedForModel(info.name, info.rawArch || info.arch);
            const compatCns = imgStudioReadyCompatCnNames(info.arch);
            const availLoras = imgStudioLoras.map((l) => (l && l.name ? String(l.name) : '')).filter(Boolean);
            const wEl = document.getElementById('img_width');
            const hEl = document.getElementById('img_height');
            const hasMaskNow = imgStudioMaskHasContent();
            const maskB64Now = hasMaskNow ? imgStudioExportMaskB64() : '';
            const extraRefsNow = imgStudioExtraRefsPayload();
            const namedRefsNow = imgStudioNamedRefsPayload(extraRefsNow.length);
            body.has_mask = hasMaskNow;
            if (maskB64Now)
                body.mask_b64 = maskB64Now;
            body.available_controlnets = compatCns;
            body.active_controlnets = imgStudioActiveControlNetsPayload();
            body.available_loras = availLoras;
            if (extraRefsNow.length > 0)
                body.reference_images_b64 = extraRefsNow;
            if (namedRefsNow.length > 0)
                body.named_references = namedRefsNow;
            body.width = wEl ? imgStudioIntOr(wEl.value, rec.width) : rec.width;
            body.height = hEl ? imgStudioIntOr(hEl.value, rec.height) : rec.height;
        }
        const r = await reqJson('/v1/image/prompt-assist', 'POST', JSON.stringify(body));
        if (seq !== imgStudioAssistSeq)
            return;
        if (!r || r.ok === false) {
            imgStudioSetStatus((r && r.notes) ? String(r.notes) : 'assistant returned no result', undefined, true);
            return;
        }
        if (action === 'enhance' || action === 'describe') {
            if (pEl && r.prompt) {
                imgStudioAssistPrevPrompt = pEl.value;
                pEl.value = String(r.prompt);
                imgStudioRefreshPromptMeta();
                if (undoBtn)
                    undoBtn.style.display = 'inline-flex';
            }
            imgStudioSetStatus('assistant: ' + action + ' done', undefined, false);
        }
        else if (action === 'negative') {
            if (nEl && r.negative_prompt)
                nEl.value = String(r.negative_prompt);
            imgStudioSetStatus('assistant: negatives updated', undefined, false);
        }
        else if (action === 'variations') {
            imgStudioRenderAssistVariations(r.variations || []);
            imgStudioSetStatus('assistant: choose a variation', undefined, false);
        }
        else if (action === 'plan_edit') {
            imgStudioAssistLastPlan = r;
            const card = document.getElementById('img_assist_plan_card');
            const pBody = document.getElementById('img_assist_plan_body');
            const lines = [];
            if (r.prompt)
                lines.push('Prompt: ' + r.prompt);
            if (r.suggested_params && typeof r.suggested_params === 'object') {
                const sp = r.suggested_params;
                const kv = [];
                if (sp.strength !== undefined)
                    kv.push('strength=' + sp.strength);
                if (sp.cfg_scale !== undefined)
                    kv.push('cfg=' + sp.cfg_scale);
                if (sp.steps !== undefined)
                    kv.push('steps=' + sp.steps);
                if (sp.sampler)
                    kv.push('sampler=' + sp.sampler);
                if (sp.scheduler)
                    kv.push('scheduler=' + sp.scheduler);
                if (sp.clip_skip !== undefined)
                    kv.push('clip_skip=' + sp.clip_skip);
                if (sp.guidance_mode)
                    kv.push('guidance_mode=' + sp.guidance_mode);
                if (kv.length)
                    lines.push('Params: ' + kv.join(', '));
            }
            if (r.mask_params && typeof r.mask_params === 'object') {
                const mp = r.mask_params;
                const mkv = [];
                if (mp.feather !== undefined)
                    mkv.push('feather=' + mp.feather);
                if (mp.expand !== undefined)
                    mkv.push('expand=' + mp.expand);
                if (mp.invert_mask !== undefined) {
                    if (imgStudioMaskHasContent() && !imgStudioAutoMaskApplied)
                        mkv.push('manual mask preserved');
                    else
                        mkv.push('invert=' + !!mp.invert_mask);
                }
                if (mp.inpaint_fill)
                    mkv.push('fill=' + mp.inpaint_fill);
                if (mp.inpaint_full_res !== undefined)
                    mkv.push('full_res=' + !!mp.inpaint_full_res);
                if (mp.inpaint_full_res_padding !== undefined)
                    mkv.push('pad=' + mp.inpaint_full_res_padding);
                if (mkv.length)
                    lines.push('Mask: ' + mkv.join(', '));
            }
            if (Array.isArray(r.regions) && r.regions.length > 0) {
                lines.push('Regions: ' + r.regions.length + ' AI mask region' + (r.regions.length === 1 ? '' : 's'));
            }
            const cnList = Array.isArray(r.suggested_controlnets) && r.suggested_controlnets.length > 0
                ? r.suggested_controlnets
                : (r.suggested_controlnet && typeof r.suggested_controlnet === 'object' ? [r.suggested_controlnet] : []);
            cnList.forEach((cn) => {
                if (cn && cn.preprocessor && String(cn.preprocessor).toLowerCase() !== 'none')
                    lines.push('ControlNet: ' + (cn.model || '(auto)') + ' · ' + cn.preprocessor + (cn.weight !== undefined ? (' @ ' + cn.weight) : ''));
            });
            if (Array.isArray(r.suggested_loras) && r.suggested_loras.length > 0) {
                r.suggested_loras.forEach((lr) => {
                    if (lr && lr.name)
                        lines.push('LoRA: ' + lr.name + (lr.weight !== undefined ? (' @ ' + lr.weight) : ''));
                });
            }
            if (r.notes)
                lines.push('Notes: ' + r.notes);
            if (pBody)
                pBody.textContent = lines.join('\n') || 'Plan ready.';
            if (card)
                card.classList.add('visible');
            imgStudioSetStatus('assistant: edit plan ready', undefined, false);
        }
    }
    catch (e) {
        if (seq !== imgStudioAssistSeq)
            return;
        const msg = e && e.message ? e.message : String(e);
        imgStudioSetStatus('assistant unavailable', undefined, true);
        imgStudioShowError('Prompt Assist: ' + msg);
    }
    finally {
        if (seq === imgStudioAssistSeq)
            setAssistDisabled(false);
    }
}
// ---------- Pure-JS PNG tEXt Chunk Reader ----------
function imgStudioReadPngTextChunks(bytes) {
    const out = {};
    if (!bytes || bytes.length < 8)
        return out;
    const sig = [137, 80, 78, 71, 13, 10, 26, 10];
    for (let i = 0; i < 8; i++) {
        if (bytes[i] !== sig[i])
            return out;
    }
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    let off = 8;
    const dec = (typeof TextDecoder !== 'undefined') ? new TextDecoder('utf-8', { fatal: false }) : null;
    while (off + 8 <= bytes.length) {
        const len = dv.getUint32(off, false);
        const type = String.fromCharCode(bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]);
        const dataStart = off + 8;
        const dataEnd = dataStart + len;
        if (len > bytes.length || dataEnd + 4 > bytes.length)
            break;
        if (type === 'tEXt' && len > 0) {
            let nulIdx = -1;
            for (let j = dataStart; j < dataEnd; j++) {
                if (bytes[j] === 0) {
                    nulIdx = j;
                    break;
                }
            }
            if (nulIdx > dataStart) {
                const kwSlice = bytes.subarray(dataStart, nulIdx);
                const valSlice = bytes.subarray(nulIdx + 1, dataEnd);
                let kw = '';
                for (let k = 0; k < kwSlice.length; k++)
                    kw += String.fromCharCode(kwSlice[k]);
                let val = '';
                for (let k = 0; k < valSlice.length; k++)
                    val += String.fromCharCode(valSlice[k]);
                out[kw] = val;
            }
        }
        else if (type === 'iTXt' && len > 5) {
            let nulIdx = -1;
            for (let j = dataStart; j < dataEnd; j++) {
                if (bytes[j] === 0) {
                    nulIdx = j;
                    break;
                }
            }
            if (nulIdx > dataStart && nulIdx + 2 < dataEnd) {
                const compFlag = bytes[nulIdx + 1];
                if (compFlag === 0) {
                    let pos = nulIdx + 3;
                    while (pos < dataEnd && bytes[pos] !== 0)
                        pos++;
                    pos++;
                    while (pos < dataEnd && bytes[pos] !== 0)
                        pos++;
                    pos++;
                    if (pos <= dataEnd) {
                        let kw = '';
                        for (let k = dataStart; k < nulIdx; k++)
                            kw += String.fromCharCode(bytes[k]);
                        const valSlice = bytes.subarray(pos, dataEnd);
                        const val = dec ? dec.decode(valSlice) : Array.from(valSlice).map((b) => String.fromCharCode(b)).join('');
                        out[kw] = val;
                    }
                }
            }
        }
        else if (type === 'IEND') {
            break;
        }
        off = dataEnd + 4;
    }
    return out;
}
function imgStudioParsePngParamsText(raw) {
    const parsed = { prompt: '', negative_prompt: '', fields: {} };
    const s = String(raw || '').trim();
    if (!s)
        return parsed;
    if (s.startsWith('{')) {
        try {
            const j = JSON.parse(s);
            if (j && typeof j === 'object') {
                if (j.prompt)
                    parsed.prompt = String(j.prompt);
                if (j.negative_prompt)
                    parsed.negative_prompt = String(j.negative_prompt);
                Object.keys(j).forEach((k) => {
                    if (k !== 'prompt' && k !== 'negative_prompt' && (typeof j[k] === 'string' || typeof j[k] === 'number')) {
                        parsed.fields[k.toLowerCase()] = String(j[k]);
                    }
                });
                return parsed;
            }
        }
        catch (_e) { }
    }
    const lines = s.split(/\r?\n/);
    const promptLines = [];
    let inNeg = false;
    let negLines = [];
    let kvLine = '';
    for (let i = 0; i < lines.length; i++) {
        const ln = lines[i];
        if (ln.startsWith('Negative prompt:')) {
            inNeg = true;
            negLines.push(ln.slice('Negative prompt:'.length).trim());
        }
        else if (/^Steps:\s*\d+/i.test(ln) || (i === lines.length - 1 && /^(Steps|Sampler|Schedule\s*type|Scheduler|CFG\s*scale|Seed|Size|Model|Denoising\s*strength)\s*:/i.test(ln))) {
            kvLine = ln;
            inNeg = false;
        }
        else if (inNeg) {
            negLines.push(ln);
        }
        else {
            promptLines.push(ln);
        }
    }
    parsed.prompt = promptLines.join('\n').trim();
    parsed.negative_prompt = negLines.join('\n').trim();
    if (kvLine) {
        kvLine.split(',').forEach((pair) => {
            const ci = pair.indexOf(':');
            if (ci <= 0)
                return;
            const k = pair.slice(0, ci).trim().toLowerCase().replace(/\s+/g, '_');
            const v = pair.slice(ci + 1).trim();
            if (k && v)
                parsed.fields[k] = v;
        });
    }
    return parsed;
}
function imgStudioDisplayPngInfo(dataUrl, chunks) {
    const wrap = document.getElementById('img_png_preview_wrap');
    const im = document.getElementById('img_png_preview_img');
    const pills = document.getElementById('img_png_kv_pills');
    const rawPre = document.getElementById('img_png_raw_text');
    const rawParams = chunks['parameters'] || '';
    const parsed = imgStudioParsePngParamsText(rawParams);
    imgStudioPngInfo = { dataUrl: dataUrl, chunks: chunks, parsed: parsed };
    if (im)
        im.src = dataUrl;
    if (wrap)
        wrap.style.display = 'grid';
    if (pills) {
        pills.innerHTML = '';
        const addPill = (k, v) => {
            const sp = document.createElement('span');
            sp.className = 'img-studio-kv-pill';
            const b = document.createElement('b');
            b.textContent = k + ':';
            sp.append(b, document.createTextNode(' ' + v));
            pills.appendChild(sp);
        };
        if (parsed.prompt)
            addPill('prompt', parsed.prompt.slice(0, 60) + (parsed.prompt.length > 60 ? '…' : ''));
        Object.keys(parsed.fields).forEach((k) => addPill(k, parsed.fields[k]));
        if (pills.children.length === 0)
            addPill('info', Object.keys(chunks).length > 0 ? ('chunks: ' + Object.keys(chunks).join(', ')) : 'No tEXt metadata found');
    }
    if (rawPre) {
        if (rawParams)
            rawPre.textContent = rawParams;
        else if (Object.keys(chunks).length > 0)
            rawPre.textContent = JSON.stringify(chunks, null, 2);
        else
            rawPre.textContent = 'No PNG tEXt "parameters" chunk found in this file.';
    }
    ['img_png_send_txt2img_btn', 'img_png_send_img2img_btn', 'img_png_send_inpaint_btn'].forEach((id) => {
        const b = document.getElementById(id);
        if (b)
            b.disabled = false;
    });
}
function imgStudioApplyPngInfoToWorkflow(wf) {
    if (!imgStudioPngInfo)
        return;
    const p = imgStudioPngInfo.parsed || { prompt: '', negative_prompt: '', fields: {} };
    const f = p.fields || {};
    const setV = (id, rangeId, v) => {
        const el = document.getElementById(id);
        if (el && v !== undefined && v !== '') {
            el.value = String(v);
            if (rangeId)
                imgStudioSyncSliderPair(rangeId, id, true);
        }
    };
    if (p.prompt) {
        setV('img_prompt', '', p.prompt);
        imgStudioRefreshPromptMeta();
    }
    if (p.negative_prompt)
        setV('img_neg_prompt', '', p.negative_prompt);
    if (f.steps)
        setV('img_steps', 'img_steps_range', f.steps);
    if (f.cfg_scale || f.cfg)
        setV('img_cfg', 'img_cfg_range', f.cfg_scale || f.cfg);
    if (f.seed)
        setV('img_seed', '', f.seed);
    const setSelectOptSafe = (selId, rawVal) => {
        const sel = document.getElementById(selId);
        if (!sel || !rawVal)
            return;
        const low = String(rawVal).trim().toLowerCase();
        const norm = low.replace(/\+\+/g, 'pp').replace(/[\s-]+/g, '_');
        const hit = Array.from(sel.options).find((o) => {
            const ov = String(o.value || '').trim().toLowerCase();
            const ot = String(o.textContent || '').trim().toLowerCase();
            return ov === low || ov === norm || ot === low;
        });
        if (hit && !hit.disabled)
            sel.value = hit.value;
    };
    if (f.sampler)
        setSelectOptSafe('img_sampler', f.sampler);
    if (f.scheduler)
        setSelectOptSafe('img_scheduler', f.scheduler);
    if (f.strength || f.denoising_strength)
        setV('img_edit_strength', 'img_strength_range', f.strength || f.denoising_strength);
    if (f.size && /^\d+x\d+$/i.test(f.size)) {
        const parts = f.size.toLowerCase().split('x');
        setV('img_width', '', parts[0]);
        setV('img_height', '', parts[1]);
        imgStudioUserEditedDims = true;
    }
    if (f.width) {
        setV('img_width', '', f.width);
        imgStudioUserEditedDims = true;
    }
    if (f.height) {
        setV('img_height', '', f.height);
        imgStudioUserEditedDims = true;
    }
    if (f.model) {
        const mSel = document.getElementById('img_model');
        if (mSel && Array.from(mSel.options).some((o) => o.value === f.model))
            mSel.value = f.model;
    }
    if ((wf === 'img2img' || wf === 'inpaint') && imgStudioPngInfo.dataUrl) {
        imgStudioLoadDataUrlOntoCanvas(imgStudioPngInfo.dataUrl);
    }
    imgStudioUpdateTopBarAndCaps();
    imgStudioSetWorkflow(wf);
    imgStudioSetStatus('loaded PNG Info into ' + wf, undefined, false);
}
// ---------- Wave C Pro Studio Helpers ----------
function imgStudioBase64ToBytes(b64) {
    const raw = String(b64 || '').replace(/^data:[^;]+;base64,/, '');
    let bin = '';
    try {
        bin = atob(raw);
    }
    catch (_e) {
        return new Uint8Array(0);
    }
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++)
        out[i] = bin.charCodeAt(i);
    return out;
}
function imgStudioCrc32(bytes) {
    let crc = 0xFFFFFFFF;
    for (let i = 0; i < bytes.length; i++) {
        crc ^= bytes[i];
        for (let j = 0; j < 8; j++)
            crc = (crc >>> 1) ^ (0xEDB88320 & -(crc & 1));
    }
    return (crc ^ 0xFFFFFFFF) >>> 0;
}
function imgStudioBuildZip(files) {
    const enc = typeof TextEncoder !== 'undefined' ? new TextEncoder() : null;
    const toUtf8 = (str) => {
        if (enc)
            return enc.encode(str);
        const a = new Uint8Array(str.length);
        for (let i = 0; i < str.length; i++)
            a[i] = str.charCodeAt(i) & 0xFF;
        return a;
    };
    const localParts = [];
    const centralParts = [];
    let offset = 0;
    const writeU16 = (view, pos, v) => view.setUint16(pos, v & 0xFFFF, true);
    const writeU32 = (view, pos, v) => view.setUint32(pos, v >>> 0, true);
    const usedNames = new Set();
    (files || []).forEach((f) => {
        const cleanParts = String(f.name || 'file.bin').replace(/\\/g, '/').replace(/[\x00-\x1f]/g, '').split('/').filter((seg) => seg && seg !== '.' && seg !== '..');
        let safeName = cleanParts.length > 0 ? cleanParts.join('/') : 'file.bin';
        if (usedNames.has(safeName)) {
            const dot = safeName.lastIndexOf('.');
            const stem = dot > 0 ? safeName.slice(0, dot) : safeName;
            const ext = dot > 0 ? safeName.slice(dot) : '';
            let n = 2;
            while (usedNames.has(stem + '_' + n + ext))
                n++;
            safeName = stem + '_' + n + ext;
        }
        usedNames.add(safeName);
        const nameBytes = toUtf8(safeName);
        const data = f.data instanceof Uint8Array ? f.data : new Uint8Array(f.data || 0);
        const crc = imgStudioCrc32(data);
        const lh = new Uint8Array(30 + nameBytes.length);
        const lv = new DataView(lh.buffer);
        writeU32(lv, 0, 0x04034B50);
        writeU16(lv, 4, 20);
        writeU16(lv, 6, 0x0800);
        writeU16(lv, 8, 0);
        writeU16(lv, 10, 0);
        writeU16(lv, 12, 0);
        writeU32(lv, 14, crc);
        writeU32(lv, 18, data.length);
        writeU32(lv, 22, data.length);
        writeU16(lv, 26, nameBytes.length);
        writeU16(lv, 28, 0);
        lh.set(nameBytes, 30);
        localParts.push(lh, data);
        const ch = new Uint8Array(46 + nameBytes.length);
        const cv = new DataView(ch.buffer);
        writeU32(cv, 0, 0x02014B50);
        writeU16(cv, 4, 20);
        writeU16(cv, 6, 20);
        writeU16(cv, 8, 0x0800);
        writeU16(cv, 10, 0);
        writeU16(cv, 12, 0);
        writeU16(cv, 14, 0);
        writeU32(cv, 16, crc);
        writeU32(cv, 20, data.length);
        writeU32(cv, 24, data.length);
        writeU16(cv, 28, nameBytes.length);
        writeU16(cv, 30, 0);
        writeU16(cv, 32, 0);
        writeU16(cv, 34, 0);
        writeU16(cv, 36, 0);
        writeU32(cv, 38, 0);
        writeU32(cv, 42, offset);
        ch.set(nameBytes, 46);
        centralParts.push(ch);
        offset += lh.length + data.length;
    });
    const cdSize = centralParts.reduce((s, p) => s + p.length, 0);
    const eocd = new Uint8Array(22);
    const ev = new DataView(eocd.buffer);
    writeU32(ev, 0, 0x06054B50);
    writeU16(ev, 4, 0);
    writeU16(ev, 6, 0);
    writeU16(ev, 8, files.length);
    writeU16(ev, 10, files.length);
    writeU32(ev, 12, cdSize);
    writeU32(ev, 16, offset);
    writeU16(ev, 20, 0);
    const total = offset + cdSize + eocd.length;
    const out = new Uint8Array(total);
    let pos = 0;
    localParts.forEach((p) => { out.set(p, pos); pos += p.length; });
    centralParts.forEach((p) => { out.set(p, pos); pos += p.length; });
    out.set(eocd, pos);
    return out;
}
function imgStudioDownloadBlob(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
}
// C1: Viewport zoom/pan & minimap (CSS transform only — never alters canvas pixels)
function imgStudioApplyViewTransform() {
    const stage = document.getElementById('img_canvas_stage');
    const badge = document.getElementById('img_view_zoom_badge');
    const vp = document.getElementById('img_canvas_viewport');
    imgStudioViewZoom = Math.max(0.25, Math.min(8.0, imgStudioViewZoom));
    if (Math.abs(imgStudioViewZoom - 1.0) < 0.005 && Math.abs(imgStudioViewPanX) < 0.5 && Math.abs(imgStudioViewPanY) < 0.5) {
        imgStudioViewZoom = 1.0;
        imgStudioViewPanX = 0;
        imgStudioViewPanY = 0;
    }
    if (stage) {
        stage.style.transform = 'translate(' + imgStudioViewPanX.toFixed(1) + 'px, ' + imgStudioViewPanY.toFixed(1) + 'px) scale(' + imgStudioViewZoom.toFixed(3) + ')';
    }
    if (badge)
        badge.textContent = Math.round(imgStudioViewZoom * 100) + '%';
    if (vp)
        vp.classList.toggle('pan-ready', imgStudioSpaceHeld);
    imgStudioSyncCanvasCursor();
    imgStudioRenderMinimap();
}
function imgStudioResetViewZoom() {
    imgStudioViewZoom = 1.0;
    imgStudioViewPanX = 0;
    imgStudioViewPanY = 0;
    imgStudioApplyViewTransform();
}
function imgStudioRenderMinimap() {
    const mm = document.getElementById('img_canvas_minimap');
    const canvas = document.getElementById('img_canvas');
    const vp = document.getElementById('img_canvas_viewport');
    if (!mm || !canvas || !vp)
        return;
    const show = imgStudioViewZoom > 1.01;
    mm.classList.toggle('visible', show);
    if (!show)
        return;
    const mctx = mm.getContext('2d');
    if (!mctx)
        return;
    const mw = mm.width;
    const mh = mm.height;
    mctx.fillStyle = '#070a10';
    mctx.fillRect(0, 0, mw, mh);
    const scale = Math.min(mw / canvas.width, mh / canvas.height);
    const dw = canvas.width * scale;
    const dh = canvas.height * scale;
    const ox = (mw - dw) / 2;
    const oy = (mh - dh) / 2;
    mctx.drawImage(canvas, ox, oy, dw, dh);
    const vpRect = vp.getBoundingClientRect();
    const cRect = canvas.getBoundingClientRect();
    if (cRect.width > 0 && cRect.height > 0) {
        const vx1 = Math.max(0, (vpRect.left - cRect.left) / cRect.width);
        const vy1 = Math.max(0, (vpRect.top - cRect.top) / cRect.height);
        const vx2 = Math.min(1, (vpRect.right - cRect.left) / cRect.width);
        const vy2 = Math.min(1, (vpRect.bottom - cRect.top) / cRect.height);
        mctx.strokeStyle = '#38bdf8';
        mctx.lineWidth = 1.5;
        mctx.strokeRect(ox + vx1 * dw, oy + vy1 * dh, Math.max(4, (vx2 - vx1) * dw), Math.max(4, (vy2 - vy1) * dh));
    }
}
// C2: Multi-layer composition stack
function imgStudioEnsureLayers() {
    if (imgStudioLayers.length > 0)
        return;
    imgStudioLayers = [
        { id: 'layer_base', name: 'Background', type: 'raster', visible: true, opacity: 1.0, blend: 'normal', isBase: true, isBaseMask: false, canvas: null },
        { id: 'layer_mask', name: 'Inpaint Mask', type: 'mask', visible: true, opacity: 1.0, blend: 'normal', isBase: false, isBaseMask: true, canvas: null },
    ];
    imgStudioActiveLayerId = 'layer_base';
    imgStudioNextLayerId = 3;
}
function imgStudioActiveLayer() {
    imgStudioEnsureLayers();
    return imgStudioLayers.find((l) => l.id === imgStudioActiveLayerId) || imgStudioLayers[0];
}
function imgStudioAddLayer(type) {
    imgStudioEnsureLayers();
    if (type === 'mask')
        imgStudioAutoSelectionApplied = false;
    const canvas = document.getElementById('img_canvas');
    const w = canvas ? canvas.width : 512;
    const h = canvas ? canvas.height : 512;
    const buf = document.createElement('canvas');
    buf.width = w;
    buf.height = h;
    const id = 'layer_' + (imgStudioNextLayerId++);
    const label = type === 'mask' ? ('Mask ' + (imgStudioNextLayerId - 1)) : (type === 'control' ? ('Control ' + (imgStudioNextLayerId - 1)) : ('Layer ' + (imgStudioNextLayerId - 1)));
    imgStudioLayers.push({ id: id, name: label, type: type, visible: true, opacity: 1.0, blend: 'normal', isBase: false, isBaseMask: false, canvas: buf });
    imgStudioActiveLayerId = id;
    imgStudioCompositeLayersPreview();
    imgStudioRenderLayersList();
}
function imgStudioHasActiveChildAdjs(l) {
    if (!l || !Array.isArray(l.adjustments) || l.adjustments.length === 0)
        return false;
    return l.adjustments.some((a) => a && a.enabled !== false && Math.abs(Number(a.value || 0)) > 0.004);
}
function imgStudioApplyChildAdjustmentsToCanvas(src, w, h, adjs) {
    const out = document.createElement('canvas');
    out.width = w;
    out.height = h;
    const octx = out.getContext('2d');
    if (!octx)
        return src;
    let bright = 1;
    let contrast = 1;
    let saturate = 1;
    let grain = 0;
    adjs.forEach((a) => {
        if (!a || a.enabled === false)
            return;
        const v = Number(a.value || 0);
        if (!Number.isFinite(v) || Math.abs(v) <= 0.004)
            return;
        if (a.type === 'exposure') {
            bright *= Math.max(0.1, Math.pow(2, v * 0.55));
        }
        else if (a.type === 'levels') {
            contrast *= Math.max(0.2, 1 + v * 0.65);
            bright *= Math.max(0.2, 1 + v * 0.12);
        }
        else if (a.type === 'clarity') {
            contrast *= Math.max(0.2, 1 + v * 0.45);
            saturate *= Math.max(0, 1 + v * 0.25);
        }
        else if (a.type === 'dehaze') {
            contrast *= Math.max(0.2, 1 + v * 0.5);
            bright *= Math.max(0.2, 1 - v * 0.08);
            saturate *= Math.max(0, 1 + v * 0.35);
        }
        else if (a.type === 'grain') {
            grain = Math.max(0, Math.min(1, grain + v));
        }
    });
    octx.save();
    octx.filter = 'brightness(' + bright.toFixed(3) + ') contrast(' + contrast.toFixed(3) + ') saturate(' + saturate.toFixed(3) + ')';
    octx.drawImage(src, 0, 0, w, h);
    octx.restore();
    if (grain > 0.005) {
        try {
            const imgData = octx.getImageData(0, 0, w, h);
            const px = imgData.data;
            const amp = grain * 42;
            let seed = 0x5f3759df;
            for (let i = 0; i < px.length; i += 4) {
                if (px[i + 3] === 0)
                    continue;
                seed = (seed * 1664525 + 1013904223) >>> 0;
                const n = ((seed / 4294967296) - 0.5) * 2 * amp;
                px[i] = Math.max(0, Math.min(255, px[i] + n));
                px[i + 1] = Math.max(0, Math.min(255, px[i + 1] + n));
                px[i + 2] = Math.max(0, Math.min(255, px[i + 2] + n));
            }
            octx.putImageData(imgData, 0, 0);
        }
        catch (_e) { }
    }
    return out;
}
function imgStudioLayerAlphaToMask(layer) {
    if (!layer || !layer.canvas || layer.canvas.width <= 0 || layer.canvas.height <= 0)
        return false;
    const base = document.getElementById('img_canvas');
    const mw = (base && base.width > 0) ? base.width : layer.canvas.width;
    const mh = (base && base.height > 0) ? base.height : layer.canvas.height;
    if (typeof imgStudioPushUndo === 'function')
        imgStudioPushUndo();
    if (!imgStudioMaskBuf) {
        imgStudioMaskBuf = document.createElement('canvas');
        imgStudioMaskCtx = imgStudioMaskBuf.getContext('2d');
    }
    if (imgStudioMaskBuf.width !== mw || imgStudioMaskBuf.height !== mh) {
        imgStudioMaskBuf.width = mw;
        imgStudioMaskBuf.height = mh;
    }
    if (!imgStudioMaskCtx)
        return false;
    const tmp = document.createElement('canvas');
    tmp.width = mw;
    tmp.height = mh;
    const tctx = tmp.getContext('2d');
    if (!tctx)
        return false;
    tctx.clearRect(0, 0, mw, mh);
    tctx.drawImage(layer.canvas, 0, 0, mw, mh);
    const srcData = tctx.getImageData(0, 0, mw, mh);
    const dstData = imgStudioMaskCtx.createImageData(mw, mh);
    const sd = srcData.data;
    const dd = dstData.data;
    for (let i = 0; i < sd.length; i += 4) {
        const a = sd[i + 3];
        dd[i] = 255;
        dd[i + 1] = 255;
        dd[i + 2] = 255;
        dd[i + 3] = a;
    }
    imgStudioMaskCtx.putImageData(dstData, 0, 0);
    const baseMaskLayer = imgStudioLayers.find((x) => x && x.isBaseMask);
    if (baseMaskLayer)
        baseMaskLayer.visible = true;
    imgStudioAutoMaskApplied = false;
    imgStudioMaskDirty = true;
    imgStudioRenderMaskOverlay();
    if (typeof imgStudioSetStatus === 'function')
        imgStudioSetStatus('copied layer alpha to mask', undefined, false);
    return true;
}
function imgStudioCompositeLayersPreview() {
    const pv = document.getElementById('img_layers_preview');
    const base = document.getElementById('img_canvas');
    if (!pv || !base)
        return;
    const ctx = pv.getContext('2d');
    if (!ctx)
        return;
    ctx.clearRect(0, 0, pv.width, pv.height);
    if (imgStudioBeforeCompareActive) {
        const origUri = (imgStudioAiEditChat && imgStudioAiEditChat.originalSourceUri) ? String(imgStudioAiEditChat.originalSourceUri) : '';
        if (origUri && origUri.startsWith('data:image/')) {
            const img = new Image();
            img.onload = () => {
                if (!imgStudioBeforeCompareActive)
                    return;
                ctx.clearRect(0, 0, pv.width, pv.height);
                ctx.drawImage(img, 0, 0, pv.width, pv.height);
            };
            img.src = origUri;
        }
        return;
    }
    const extraVisible = imgStudioLayers.filter((l) => !l.isBase && l.type !== 'mask' && l.visible && (l.canvas || l.type === 'adjustment' || l.layerOp));
    const baseLayer = imgStudioLayers.find((l) => l.isBase);
    const baseHidden = !!(baseLayer && !baseLayer.visible);
    const anyAdj = imgStudioLayers.some((l) => l && l.visible && imgStudioHasActiveChildAdjs(l));
    if (extraVisible.length === 0 && !baseHidden && !anyAdj && (!baseLayer || (baseLayer.opacity >= 0.999 && baseLayer.blend === 'normal'))) {
        return;
    }
    imgStudioDrawStackToCtx(ctx, base, pv.width, pv.height);
}
function imgStudioRenderLayersList() {
    imgStudioEnsureLayers();
    imgStudioEnsureLayerShortIds();
    const list = document.getElementById('img_layers_list');
    const cnt = document.getElementById('img_layers_count');
    if (cnt)
        cnt.textContent = String(imgStudioLayers.length);
    if (!list)
        return;
    list.innerHTML = '';
    for (let i = imgStudioLayers.length - 1; i >= 0; i--) {
        const l = imgStudioLayers[i];
        const row = document.createElement('div');
        row.className = 'img-studio-layer-row' + (l.id === imgStudioActiveLayerId ? ' active' : '');
        const top = document.createElement('div');
        top.className = 'img-studio-layer-top';
        const eye = imgStudioMkBtn(l.visible ? '👁' : '◌', 'sm', () => {
            imgStudioExecuteEditorOps([{ op: 'stack.update', layer: l.shortId || l.id, vis: !l.visible }]);
        });
        eye.title = l.visible ? 'Hide layer' : 'Show layer';
        const idTag = document.createElement('span');
        idTag.className = 'img-studio-layer-id';
        idTag.textContent = l.shortId || ('L' + i);
        const nameEl = document.createElement('span');
        nameEl.className = 'img-studio-layer-name';
        nameEl.textContent = l.name;
        nameEl.title = 'Click to select · Double-click to rename';
        nameEl.addEventListener('click', () => {
            imgStudioActiveLayerId = l.id;
            if (typeof imgStudioSetCanvasMode === 'function')
                imgStudioSetCanvasMode(l.type === 'mask' ? 'mask' : 'sketch');
            imgStudioRenderLayersList();
        });
        nameEl.addEventListener('dblclick', (ev) => {
            ev.stopPropagation();
            const inp = document.createElement('input');
            inp.type = 'text';
            inp.value = l.name;
            inp.className = 'img-studio-layer-rename-input';
            inp.setAttribute('aria-label', 'Rename layer');
            inp.style.width = '100%';
            inp.style.fontSize = '11px';
            inp.style.padding = '1px 4px';
            let done = false;
            const commit = (save) => {
                if (done)
                    return;
                done = true;
                const next = inp.value.trim();
                if (save && next && next !== l.name) {
                    if (typeof imgStudioPushUndo === 'function')
                        imgStudioPushUndo();
                    l.name = next;
                }
                imgStudioRenderLayersList();
            };
            inp.addEventListener('keydown', (kev) => {
                if (kev.key === 'Enter') {
                    kev.preventDefault();
                    commit(true);
                }
                else if (kev.key === 'Escape') {
                    kev.preventDefault();
                    commit(false);
                }
            });
            inp.addEventListener('blur', () => commit(true));
            nameEl.replaceWith(inp);
            inp.focus();
            inp.select();
        });
        const typeTag = document.createElement('span');
        typeTag.className = 'img-studio-layer-type';
        typeTag.textContent = l.type;
        const clipBtn = document.createElement('button');
        clipBtn.type = 'button';
        clipBtn.className = 'img-studio-layer-clip' + (l.clip ? ' active' : '');
        clipBtn.textContent = '↳';
        clipBtn.title = l.clip ? 'Clipping mask active (click to toggle)' : 'Clip to layer below';
        clipBtn.disabled = !!(l.isBase || l.isBaseMask);
        clipBtn.addEventListener('click', () => {
            imgStudioExecuteEditorOps([{ op: 'stack.clip_mask', layer: l.shortId || l.id }]);
        });
        const dupBtn = imgStudioMkBtn('⧉', 'sm', () => {
            imgStudioExecuteEditorOps([{ op: 'stack.duplicate', layer: l.shortId || l.id }]);
        });
        dupBtn.title = 'Duplicate layer';
        const mergeBtn = imgStudioMkBtn('⤵', 'sm', () => {
            imgStudioExecuteEditorOps([{ op: 'stack.merge', layer: l.shortId || l.id }]);
        });
        mergeBtn.title = 'Merge down';
        let hasMergeTarget = false;
        if (!l.isBase && !l.isBaseMask) {
            for (let j = i - 1; j >= 0; j--) {
                if (imgStudioLayers[j] && !imgStudioLayers[j].isBaseMask) {
                    hasMergeTarget = true;
                    break;
                }
            }
        }
        mergeBtn.disabled = !hasMergeTarget;
        const upBtn = imgStudioMkBtn('↑', 'sm', () => {
            imgStudioExecuteEditorOps([{ op: 'stack.reorder', layer: l.shortId || l.id, direction: 'up' }]);
        });
        upBtn.title = 'Move layer up';
        upBtn.setAttribute('aria-label', 'Move layer up');
        upBtn.disabled = i === imgStudioLayers.length - 1;
        const dnBtn = imgStudioMkBtn('↓', 'sm', () => {
            imgStudioExecuteEditorOps([{ op: 'stack.reorder', layer: l.shortId || l.id, direction: 'down' }]);
        });
        dnBtn.title = 'Move layer down';
        dnBtn.setAttribute('aria-label', 'Move layer down');
        dnBtn.disabled = i === 0;
        const delBtn = imgStudioMkBtn('×', 'sm', () => {
            imgStudioExecuteEditorOps([{ op: 'stack.delete', layer: l.shortId || l.id }]);
        });
        delBtn.title = 'Delete layer';
        delBtn.setAttribute('aria-label', 'Delete layer');
        delBtn.disabled = !!(l.isBase || l.isBaseMask);
        top.append(eye, idTag, nameEl, typeTag, clipBtn);
        if (!l.isBase && !l.isBaseMask && l.type === 'raster' && l.canvas) {
            const alphaMaskBtn = imgStudioMkBtn('M', 'sm img-studio-layer-alpha-mask', () => {
                imgStudioLayerAlphaToMask(l);
            });
            alphaMaskBtn.title = 'Copy layer alpha to mask (Alpha\u2192Mask)';
            alphaMaskBtn.setAttribute('aria-label', 'Alpha\u2192Mask for ' + l.name);
            top.appendChild(alphaMaskBtn);
        }
        top.append(dupBtn, mergeBtn, upBtn, dnBtn, delBtn);
        const bot = document.createElement('div');
        bot.className = 'action-row';
        bot.style.gap = '6px';
        bot.style.alignItems = 'center';
        const opRng = document.createElement('input');
        opRng.type = 'range';
        opRng.min = '0';
        opRng.max = '100';
        opRng.value = String(Math.round(l.opacity * 100));
        opRng.title = 'Layer opacity';
        opRng.setAttribute('aria-label', 'Layer opacity for ' + l.name);
        opRng.style.flex = '1';
        opRng.style.accentColor = 'var(--acc)';
        const opTxt = document.createElement('span');
        opTxt.className = 'meta mono';
        opTxt.style.minWidth = '32px';
        opTxt.textContent = Math.round(l.opacity * 100) + '%';
        let opUndoPushed = false;
        const armOpUndo = () => {
            if (!opUndoPushed) {
                opUndoPushed = true;
                if (typeof imgStudioPushUndo === 'function')
                    imgStudioPushUndo();
            }
        };
        const resetOpUndo = () => { opUndoPushed = false; };
        opRng.addEventListener('pointerdown', armOpUndo);
        opRng.addEventListener('focus', armOpUndo);
        opRng.addEventListener('pointerup', resetOpUndo);
        opRng.addEventListener('change', resetOpUndo);
        opRng.addEventListener('blur', resetOpUndo);
        opRng.addEventListener('input', () => {
            armOpUndo();
            l.opacity = Math.max(0, Math.min(1, imgStudioIntOr(opRng.value, 0) / 100));
            opTxt.textContent = Math.round(l.opacity * 100) + '%';
            if (l.type === 'mask')
                imgStudioRenderMaskOverlay();
            else
                imgStudioCompositeLayersPreview();
        });
        const blendSel = document.createElement('select');
        blendSel.style.fontSize = '11px';
        blendSel.title = 'Layer blend mode';
        blendSel.setAttribute('aria-label', 'Blend mode for ' + l.name);
        IMG_STUDIO_BLEND_KEYS.forEach((b) => {
            const o = document.createElement('option');
            o.value = b;
            o.textContent = b;
            if (imgStudioNormBlendKey(l.blend) === b)
                o.selected = true;
            blendSel.appendChild(o);
        });
        blendSel.addEventListener('change', () => {
            if (typeof imgStudioPushUndo === 'function')
                imgStudioPushUndo();
            l.blend = imgStudioNormBlendKey(blendSel.value);
            imgStudioCompositeLayersPreview();
        });
        bot.append(opRng, opTxt, blendSel);
        if (l.type === 'raster' || l.isBase) {
            const addAdjBtn = imgStudioMkBtn('+ Adj', 'sm img-studio-layer-adj-add', () => {
                imgStudioAdjPickerOpenLayerId = (imgStudioAdjPickerOpenLayerId === l.id) ? '' : l.id;
                imgStudioRenderLayersList();
            });
            addAdjBtn.title = 'Add non-destructive child adjustment';
            addAdjBtn.setAttribute('aria-label', 'Add adjustment to ' + l.name);
            bot.appendChild(addAdjBtn);
        }
        row.append(top, bot);
        if (imgStudioAdjPickerOpenLayerId === l.id && (l.type === 'raster' || l.isBase)) {
            const picker = document.createElement('div');
            picker.className = 'img-studio-layer-adj-picker';
            if (!Array.isArray(l.adjustments))
                l.adjustments = [];
            IMG_STUDIO_CHILD_ADJS.forEach((def) => {
                const exists = l.adjustments.some((a) => a && a.type === def.key);
                const chip = imgStudioMkBtn(def.label, 'sm' + (exists ? ' active' : ''), () => {
                    if (typeof imgStudioPushUndo === 'function')
                        imgStudioPushUndo();
                    if (!Array.isArray(l.adjustments))
                        l.adjustments = [];
                    const idx = l.adjustments.findIndex((a) => a && a.type === def.key);
                    if (idx >= 0)
                        l.adjustments.splice(idx, 1);
                    else
                        l.adjustments.push({ type: def.key, enabled: true, value: def.def });
                    imgStudioCompositeLayersPreview();
                    imgStudioRenderLayersList();
                });
                picker.appendChild(chip);
            });
            row.appendChild(picker);
        }
        if (Array.isArray(l.adjustments) && l.adjustments.length > 0 && (l.type === 'raster' || l.isBase)) {
            const adjWrap = document.createElement('div');
            adjWrap.className = 'img-studio-layer-adj-children';
            l.adjustments.forEach((adj, adjIdx) => {
                const def = IMG_STUDIO_CHILD_ADJS.find((d) => d.key === (adj && adj.type)) || IMG_STUDIO_CHILD_ADJS[0];
                if (!adj)
                    return;
                const aRow = document.createElement('div');
                aRow.className = 'img-studio-layer-adj-row';
                const aChk = document.createElement('input');
                aChk.type = 'checkbox';
                aChk.checked = adj.enabled !== false;
                aChk.title = 'Toggle ' + def.label;
                aChk.setAttribute('aria-label', 'Toggle ' + def.label + ' on ' + l.name);
                aChk.addEventListener('change', () => {
                    if (typeof imgStudioPushUndo === 'function')
                        imgStudioPushUndo();
                    adj.enabled = aChk.checked;
                    imgStudioCompositeLayersPreview();
                });
                const aLbl = document.createElement('span');
                aLbl.style.minWidth = '50px';
                aLbl.textContent = def.label;
                const aRng = document.createElement('input');
                aRng.type = 'range';
                aRng.min = String(def.min);
                aRng.max = String(def.max);
                aRng.step = String(def.step);
                aRng.value = String(Number.isFinite(Number(adj.value)) ? Number(adj.value) : def.def);
                aRng.setAttribute('aria-label', def.label + ' amount for ' + l.name);
                const aVal = document.createElement('span');
                aVal.className = 'meta mono';
                aVal.style.minWidth = '34px';
                aVal.style.textAlign = 'right';
                aVal.textContent = Number(aRng.value).toFixed(2);
                let adjUndoArmed = false;
                aRng.addEventListener('pointerdown', () => {
                    if (!adjUndoArmed) {
                        adjUndoArmed = true;
                        if (typeof imgStudioPushUndo === 'function')
                            imgStudioPushUndo();
                    }
                });
                const resetAdjUndo = () => { adjUndoArmed = false; };
                aRng.addEventListener('pointerup', resetAdjUndo);
                aRng.addEventListener('change', resetAdjUndo);
                aRng.addEventListener('input', () => {
                    const nv = Number(aRng.value);
                    adj.value = Number.isFinite(nv) ? nv : def.def;
                    aVal.textContent = adj.value.toFixed(2);
                    imgStudioCompositeLayersPreview();
                });
                const aRm = imgStudioMkBtn('×', 'sm', () => {
                    if (typeof imgStudioPushUndo === 'function')
                        imgStudioPushUndo();
                    l.adjustments.splice(adjIdx, 1);
                    imgStudioCompositeLayersPreview();
                    imgStudioRenderLayersList();
                });
                aRm.title = 'Remove ' + def.label;
                aRm.setAttribute('aria-label', 'Remove ' + def.label);
                aRow.append(aChk, aLbl, aRng, aVal, aRm);
                adjWrap.appendChild(aRow);
            });
            row.appendChild(adjWrap);
        }
        const hasStyles = Array.isArray(l.styles) && l.styles.length > 0;
        if (l.aiGenerated || l.clip || hasStyles || l.maskSummary || l.transformSummary || l.colorSummary) {
            const tags = document.createElement('div');
            tags.className = 'img-studio-layer-tags';
            const addTag = (txt, cls) => {
                if (!txt)
                    return;
                const sp = document.createElement('span');
                sp.className = cls || 'img-studio-layer-tag';
                sp.textContent = txt;
                tags.appendChild(sp);
            };
            if (l.aiGenerated)
                addTag('AI', 'img-studio-layer-tag ai');
            if (l.clip)
                addTag('clip', 'img-studio-layer-tag');
            if (hasStyles) {
                l.styles.forEach((st) => {
                    const nm = typeof st === 'string' ? st : String((st && (st.kind || st.type)) || 'style');
                    addTag(nm, 'img-studio-style-chip');
                });
            }
            if (l.maskSummary)
                addTag('Mask: ' + l.maskSummary, 'img-studio-layer-tag');
            if (l.transformSummary)
                addTag(l.transformSummary, 'img-studio-layer-tag');
            if (l.colorSummary)
                addTag(l.colorSummary, 'img-studio-layer-tag');
            row.appendChild(tags);
        }
        if (l.id === imgStudioActiveLayerId && l.type !== 'mask' && !l.isBaseMask) {
            if (!l.layerOp)
                l.layerOp = { kind: l.type === 'adjustment' ? 'adjustment' : 'ref', rotate_deg: 0, scale_x: 1, scale_y: 1, flip_h: false, flip_v: false, brightness: 0, contrast: 0, saturation: 0, hue_deg: 0, exposure: 0, gamma: 1 };
            const ed = document.createElement('div');
            ed.className = 'img-studio-layer-editor';
            const mkNum = (lblTxt, key, min, max, step, defVal) => {
                const lb = document.createElement('label');
                lb.textContent = lblTxt;
                const inp = document.createElement('input');
                inp.type = 'number';
                inp.min = String(min);
                inp.max = String(max);
                inp.step = String(step);
                const cur = l.layerOp[key];
                inp.value = String(Number.isFinite(Number(cur)) ? Number(cur) : defVal);
                inp.addEventListener('change', () => {
                    if (typeof imgStudioPushUndo === 'function')
                        imgStudioPushUndo();
                    const prevSx = Number.isFinite(Number(l.layerOp.scale_x)) ? Number(l.layerOp.scale_x) : 1;
                    const prevSy = Number.isFinite(Number(l.layerOp.scale_y)) ? Number(l.layerOp.scale_y) : 1;
                    const v = Number(inp.value);
                    l.layerOp[key] = Number.isFinite(v) ? v : defVal;
                    if (key === 'scale_x' && Math.abs(prevSy - prevSx) < 1e-4)
                        l.layerOp.scale_y = l.layerOp[key];
                    const s = imgStudioSummarizeLayerOp(l.layerOp);
                    l.transformSummary = s.transformSummary;
                    l.colorSummary = s.colorSummary;
                    imgStudioCompositeLayersPreview();
                    imgStudioRenderLayersList();
                });
                lb.appendChild(inp);
                return lb;
            };
            const mkChk = (lblTxt, key) => {
                const lb = document.createElement('label');
                lb.textContent = lblTxt;
                const inp = document.createElement('input');
                inp.type = 'checkbox';
                inp.checked = !!l.layerOp[key];
                inp.addEventListener('change', () => {
                    if (typeof imgStudioPushUndo === 'function')
                        imgStudioPushUndo();
                    l.layerOp[key] = inp.checked;
                    const s = imgStudioSummarizeLayerOp(l.layerOp);
                    l.transformSummary = s.transformSummary;
                    imgStudioCompositeLayersPreview();
                });
                lb.appendChild(inp);
                return lb;
            };
            ed.append(
                mkNum('Rotate°', 'rotate_deg', -180, 180, 1, 0),
                mkNum('Scale', 'scale_x', 0.1, 4, 0.05, 1),
                mkChk('Flip H', 'flip_h'),
                mkChk('Flip V', 'flip_v'),
                mkNum('Bright', 'brightness', -1, 1, 0.05, 0),
                mkNum('Contrast', 'contrast', -1, 1, 0.05, 0),
                mkNum('Saturate', 'saturation', -1, 1, 0.05, 0),
                mkNum('Hue°', 'hue_deg', -180, 180, 5, 0),
                mkNum('Exposure', 'exposure', -3, 3, 0.1, 0),
                mkNum('Gamma', 'gamma', 0.2, 3, 0.05, 1),
            );
            row.appendChild(ed);
        }
        list.appendChild(row);
    }
}
// C4: Interactive 18-keypoint Skeleton Pose Editor (zero neural weights)
const IMG_STUDIO_POSE_NAMES = [
    'nose', 'neck', 'r_shoulder', 'r_elbow', 'r_wrist',
    'l_shoulder', 'l_elbow', 'l_wrist', 'r_hip', 'r_knee',
    'r_ankle', 'l_hip', 'l_knee', 'l_ankle', 'r_eye',
    'l_eye', 'r_ear', 'l_ear',
];
const IMG_STUDIO_POSE_BONES = [
    [1, 2], [1, 5], [2, 3], [3, 4], [5, 6], [6, 7],
    [1, 8], [8, 9], [9, 10], [1, 11], [11, 12], [12, 13],
    [1, 0], [0, 14], [14, 16], [0, 15], [15, 17],
];
const IMG_STUDIO_POSE_COLORS = [
    '#ff0000', '#ff5500', '#ffaa00', '#ffff00', '#aaff00', '#55ff00',
    '#00ff00', '#00ff55', '#00ffaa', '#00ffff', '#00aaff', '#0055ff',
    '#0000ff', '#5500ff', '#aa00ff', '#ff00ff', '#ff00aa', '#ff0055',
];
function imgStudioDefaultPosePerson(offsetX) {
    const dx = Number(offsetX) || 0;
    return [
        [0.5 + dx, 0.14], [0.5 + dx, 0.25], [0.40 + dx, 0.27], [0.27 + dx, 0.29], [0.16 + dx, 0.30],
        [0.60 + dx, 0.27], [0.73 + dx, 0.29], [0.84 + dx, 0.30], [0.43 + dx, 0.50], [0.42 + dx, 0.69],
        [0.41 + dx, 0.88], [0.57 + dx, 0.50], [0.58 + dx, 0.69], [0.59 + dx, 0.88], [0.47 + dx, 0.11],
        [0.53 + dx, 0.11], [0.43 + dx, 0.13], [0.57 + dx, 0.13],
    ];
}
function imgStudioRenderPoseMap(targetCanvas, people, showHandles, activePersonIdx) {
    if (!targetCanvas)
        return;
    const ctx = targetCanvas.getContext('2d');
    if (!ctx)
        return;
    const w = targetCanvas.width;
    const h = targetCanvas.height;
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, w, h);
    const lineW = Math.max(3, Math.round(Math.min(w, h) * 0.01));
    const dotR = Math.max(4, Math.round(Math.min(w, h) * 0.011));
    (people || []).forEach((pts, pIdx) => {
        if (!Array.isArray(pts) || pts.length < 18)
            return;
        IMG_STUDIO_POSE_BONES.forEach(([a, b], bi) => {
            const pa = pts[a];
            const pb = pts[b];
            if (!pa || !pb)
                return;
            ctx.save();
            ctx.strokeStyle = IMG_STUDIO_POSE_COLORS[bi % IMG_STUDIO_POSE_COLORS.length];
            ctx.globalAlpha = showHandles && pIdx !== activePersonIdx ? 0.55 : 0.92;
            ctx.lineWidth = lineW;
            ctx.lineCap = 'round';
            ctx.beginPath();
            ctx.moveTo(pa[0] * w, pa[1] * h);
            ctx.lineTo(pb[0] * w, pb[1] * h);
            ctx.stroke();
            ctx.restore();
        });
        pts.forEach((p, ki) => {
            if (!p)
                return;
            ctx.save();
            ctx.fillStyle = IMG_STUDIO_POSE_COLORS[ki % IMG_STUDIO_POSE_COLORS.length];
            ctx.beginPath();
            ctx.arc(p[0] * w, p[1] * h, showHandles && pIdx === activePersonIdx ? dotR + 1.5 : dotR, 0, Math.PI * 2);
            ctx.fill();
            if (showHandles && pIdx === activePersonIdx) {
                ctx.strokeStyle = '#ffffff';
                ctx.lineWidth = 1.25;
                ctx.stroke();
            }
            ctx.restore();
        });
    });
}
function imgStudioSyncPosePersonSelect() {
    const sel = document.getElementById('img_pose_person_sel');
    if (!sel)
        return;
    sel.innerHTML = '';
    imgStudioPosePeople.forEach((_, idx) => {
        const o = document.createElement('option');
        o.value = String(idx);
        o.textContent = 'Person ' + (idx + 1);
        if (idx === imgStudioPoseActivePerson)
            o.selected = true;
        sel.appendChild(o);
    });
}
function imgStudioOpenPoseEditor(unitId) {
    imgStudioPoseTargetUnitId = unitId || null;
    if (imgStudioPosePeople.length === 0)
        imgStudioPosePeople = [imgStudioDefaultPosePerson(0)];
    imgStudioPoseActivePerson = Math.max(0, Math.min(imgStudioPosePeople.length - 1, imgStudioPoseActivePerson));
    const wEl = document.getElementById('img_width');
    const hEl = document.getElementById('img_height');
    imgStudioPoseW = Math.max(64, Math.min(2048, imgStudioIntOr(wEl ? wEl.value : '512', 512)));
    imgStudioPoseH = Math.max(64, Math.min(2048, imgStudioIntOr(hEl ? hEl.value : '512', 512)));
    const pv = document.getElementById('img_pose_canvas');
    if (pv) {
        const aspect = imgStudioPoseW / imgStudioPoseH;
        if (aspect >= 1) {
            pv.width = 560;
            pv.height = Math.max(200, Math.round(560 / aspect));
        }
        else {
            pv.height = 560;
            pv.width = Math.max(200, Math.round(560 * aspect));
        }
        imgStudioRenderPoseMap(pv, imgStudioPosePeople, true, imgStudioPoseActivePerson);
    }
    imgStudioSyncPosePersonSelect();
    const modal = document.getElementById('img_pose_modal');
    if (modal)
        imgStudioOpenModal(modal, 'visible', document.getElementById('img_pose_close_btn'), () => imgStudioCloseModal(modal, 'visible'));
}
function imgStudioExportPoseDataUrl() {
    const out = document.createElement('canvas');
    out.width = imgStudioPoseW;
    out.height = imgStudioPoseH;
    imgStudioRenderPoseMap(out, imgStudioPosePeople, false, -1);
    return out.toDataURL('image/png');
}
// C5: Regional Spatial Zones ([0,1] normalized)
function imgStudioNormalizeZone(z) {
    const x1 = Math.max(0, Math.min(1, Math.min(imgStudioNumOr(z.x1, 0), imgStudioNumOr(z.x2, 1))));
    const y1 = Math.max(0, Math.min(1, Math.min(imgStudioNumOr(z.y1, 0), imgStudioNumOr(z.y2, 1))));
    const x2 = Math.max(x1 + 0.02, Math.min(1, Math.max(imgStudioNumOr(z.x1, 0), imgStudioNumOr(z.x2, 1))));
    const y2 = Math.max(y1 + 0.02, Math.min(1, Math.max(imgStudioNumOr(z.y1, 0), imgStudioNumOr(z.y2, 1))));
    return {
        x1: Math.min(0.98, x1),
        y1: Math.min(0.98, y1),
        x2: Math.min(1, x2),
        y2: Math.min(1, y2),
        prompt: String(z.prompt || ''),
        weight: Math.max(0, Math.min(2, imgStudioNumOr(z.weight, 1.0))),
        feather: Math.max(0, Math.min(0.5, imgStudioNumOr(z.feather, 0.05))),
    };
}
function imgStudioRenderZonesOverlay(tempRect) {
    const ov = document.getElementById('img_zones_overlay');
    if (!ov)
        return;
    const ctx = ov.getContext('2d');
    if (!ctx)
        return;
    ctx.clearRect(0, 0, ov.width, ov.height);
    const drawBox = (x1, y1, x2, y2, color, label) => {
        const px = x1 * ov.width;
        const py = y1 * ov.height;
        const pw = (x2 - x1) * ov.width;
        const ph = (y2 - y1) * ov.height;
        ctx.save();
        ctx.fillStyle = color;
        ctx.globalAlpha = 0.16;
        ctx.fillRect(px, py, pw, ph);
        ctx.globalAlpha = 0.9;
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.setLineDash([6, 4]);
        ctx.strokeRect(px, py, pw, ph);
        ctx.setLineDash([]);
        if (label) {
            ctx.font = 'bold 12px monospace';
            ctx.fillStyle = color;
            ctx.fillText(label, px + 6, Math.max(14, py + 14));
        }
        ctx.restore();
    };
    imgStudioZones.forEach((z, idx) => {
        drawBox(z.x1, z.y1, z.x2, z.y2, z.color, 'Z' + (idx + 1) + ' (' + z.weight.toFixed(1) + ')');
    });
    if (tempRect)
        drawBox(tempRect.x1, tempRect.y1, tempRect.x2, tempRect.y2, '#38bdf8', 'New Zone');
}
function imgStudioRenderZonesList() {
    const host = document.getElementById('img_zones_list');
    const cnt = document.getElementById('img_zones_count');
    if (cnt)
        cnt.textContent = String(imgStudioZones.length);
    if (!host)
        return;
    host.innerHTML = '';
    imgStudioZones.forEach((z, idx) => {
        const row = document.createElement('div');
        row.className = 'img-studio-zone-row';
        const top = document.createElement('div');
        top.className = 'img-studio-layer-top';
        const sw = document.createElement('span');
        sw.className = 'img-studio-zone-swatch';
        sw.style.background = z.color;
        const lbl = document.createElement('span');
        lbl.className = 'mono';
        lbl.textContent = 'Zone ' + (idx + 1) + ' [' + z.x1.toFixed(2) + ',' + z.y1.toFixed(2) + ' → ' + z.x2.toFixed(2) + ',' + z.y2.toFixed(2) + ']';
        lbl.style.flex = '1';
        const del = imgStudioMkBtn('×', 'sm', () => {
            imgStudioZones = imgStudioZones.filter((x) => x.id !== z.id);
            imgStudioRenderZonesList();
            imgStudioRenderZonesOverlay();
        });
        top.append(sw, lbl, del);
        const promptInp = document.createElement('input');
        promptInp.type = 'text';
        promptInp.placeholder = 'Prompt for this spatial zone...';
        promptInp.value = z.prompt;
        promptInp.addEventListener('input', () => { z.prompt = promptInp.value; });
        const metaRow = document.createElement('div');
        metaRow.className = 'img-studio-row-2-tight';
        const wLbl = document.createElement('label');
        wLbl.className = 'ctrl-group';
        wLbl.textContent = 'Weight ';
        const wInp = document.createElement('input');
        wInp.type = 'number';
        wInp.min = '0';
        wInp.max = '2';
        wInp.step = '0.1';
        wInp.value = String(z.weight);
        wInp.style.width = '58px';
        wInp.addEventListener('input', () => {
            z.weight = Math.max(0, Math.min(2, imgStudioNumOr(wInp.value, 1.0)));
            imgStudioRenderZonesOverlay();
        });
        wLbl.appendChild(wInp);
        const fLbl = document.createElement('label');
        fLbl.className = 'ctrl-group';
        fLbl.textContent = 'Feather ';
        const fInp = document.createElement('input');
        fInp.type = 'number';
        fInp.min = '0';
        fInp.max = '0.5';
        fInp.step = '0.02';
        fInp.value = String(z.feather);
        fInp.style.width = '58px';
        fInp.addEventListener('input', () => {
            z.feather = Math.max(0, Math.min(0.5, imgStudioNumOr(fInp.value, 0.05)));
        });
        fLbl.appendChild(fInp);
        metaRow.append(wLbl, fLbl);
        row.append(top, promptInp, metaRow);
        host.appendChild(row);
    });
}
// C7: Session-only in-memory gallery pin (zero client disk storage)
const imgStudioSessionGallery = new Map();
function imgStudioIdbSaveEntry(entry) {
    if (!imgStudioGalleryPersist || !entry || !entry.id)
        return Promise.resolve();
    if (imgStudioSessionGallery.has(entry.id))
        imgStudioSessionGallery.delete(entry.id);
    imgStudioSessionGallery.set(entry.id, entry);
    while (imgStudioSessionGallery.size > IMG_STUDIO_MAX_GALLERY) {
        const oldestKey = imgStudioSessionGallery.keys().next().value;
        if (oldestKey === undefined)
            break;
        imgStudioSessionGallery.delete(oldestKey);
    }
    return Promise.resolve();
}
function imgStudioIdbLoadAll() {
    return Promise.resolve(Array.from(imgStudioSessionGallery.values()));
}
function imgStudioIdbClearAll() {
    imgStudioSessionGallery.clear();
    return Promise.resolve();
}
// C9: Saved Recipes (in-memory session JSON only — zero disk storage, never image bytes)
function imgStudioSanitizeRecipeParams(raw) {
    const out = {};
    const allow = ['prompt', 'negative_prompt', 'width', 'height', 'steps', 'cfg_scale', 'seed', 'sampler', 'scheduler', 'guidance_mode', 'cache_mode', 'attn_backend', 'clip_skip', 'rescale_phi', 'loras', 'arch', 'variation_seed', 'variation_strength', 'mimic_scale', 'percentile', 'spectral_balance', 'soft_blend', 'blur_contrast_scale', 'token_merge_ratio', 'color_match', 'stages', 'tiled_upscale', 'regional_zones', 't2i_adapters', 'ip_adapters', 'control_lora'];
    allow.forEach((k) => {
        if (raw && raw[k] !== undefined)
            out[k] = raw[k];
    });
    return out;
}
function imgStudioLoadRecipes() {
    imgStudioRenderRecipesSelect();
}
function imgStudioSaveRecipesStorage() {
    // Intentionally session-only in memory to preserve stateless Image Studio contract.
}
function imgStudioRenderRecipesSelect() {
    const sel = document.getElementById('img_recipe_select');
    const cnt = document.getElementById('img_recipes_count');
    if (cnt)
        cnt.textContent = String(imgStudioRecipes.length);
    if (!sel)
        return;
    const prev = sel.value;
    sel.innerHTML = '';
    if (imgStudioRecipes.length === 0) {
        const o = document.createElement('option');
        o.value = '';
        o.textContent = '(no recipes)';
        sel.appendChild(o);
        return;
    }
    imgStudioRecipes.forEach((r, idx) => {
        const o = document.createElement('option');
        o.value = String(idx);
        o.textContent = r.name + (r.params && r.params.arch ? (' [' + r.params.arch + ']') : '');
        sel.appendChild(o);
    });
    if (prev && parseInt(prev, 10) < imgStudioRecipes.length)
        sel.value = prev;
}
function imgStudioApplyRecipe(recipe) {
    if (!recipe || !recipe.params)
        return;
    const p = recipe.params;
    const set = (id, rangeId, v) => {
        const el = document.getElementById(id);
        if (el && v !== undefined && v !== null) {
            el.value = String(v);
            if (rangeId)
                imgStudioSyncSliderPair(rangeId, id, true);
        }
    };
    const setChk = (id, v) => {
        const el = document.getElementById(id);
        if (el && v !== undefined)
            el.checked = !!v;
    };
    set('img_prompt', '', p.prompt);
    set('img_neg_prompt', '', p.negative_prompt);
    if (p.width !== undefined && p.width !== null) {
        set('img_width', '', p.width);
        imgStudioUserEditedDims = true;
    }
    if (p.height !== undefined && p.height !== null) {
        set('img_height', '', p.height);
        imgStudioUserEditedDims = true;
    }
    set('img_steps', 'img_steps_range', p.steps);
    set('img_cfg', 'img_cfg_range', p.cfg_scale);
    set('img_sampler', '', p.sampler);
    set('img_scheduler', '', p.scheduler);
    set('img_guidance_mode', '', p.guidance_mode);
    set('img_cache_mode', '', p.cache_mode);
    set('img_attn_backend', '', p.attn_backend);
    set('img_clip_skip', '', p.clip_skip);
    set('img_rescale_phi', '', p.rescale_phi);
    set('img_var_seed', '', p.variation_seed);
    set('img_var_strength', '', p.variation_strength);
    set('img_mimic_scale', '', p.mimic_scale);
    set('img_clamp_percentile', '', p.percentile);
    set('img_blur_contrast_scale', '', p.blur_contrast_scale);
    set('img_token_merge_ratio', '', p.token_merge_ratio);
    set('img_color_match', '', p.color_match || 'none');
    setChk('img_soft_blend', p.soft_blend);
    if (p.spectral_balance) {
        setChk('img_spec_enable', true);
        set('img_spec_b1', '', p.spectral_balance.b1);
        set('img_spec_b2', '', p.spectral_balance.b2);
        set('img_spec_s1', '', p.spectral_balance.s1);
        set('img_spec_s2', '', p.spectral_balance.s2);
    }
    else {
        setChk('img_spec_enable', false);
    }
    if (Array.isArray(p.loras)) {
        const host = document.getElementById('img_lora_rows');
        if (host)
            host.innerHTML = '';
        p.loras.forEach((lr) => {
            if (lr && lr.name) {
                imgStudioAddLoraRow(lr.name);
                const rows = host ? host.querySelectorAll('.img-studio-lora-row') : [];
                const last = rows[rows.length - 1];
                if (last && lr.weight !== undefined) {
                    const wInp = last.querySelector('[data-role="lora-weight"]');
                    if (wInp) {
                        wInp.value = String(lr.weight);
                        wInp.dispatchEvent(new Event('input'));
                    }
                }
                if (last && lr.start_step !== undefined) {
                    const s0 = last.querySelector('[data-role="lora-start"]');
                    if (s0)
                        s0.value = String(lr.start_step);
                }
                if (last && lr.end_step !== undefined) {
                    const s1 = last.querySelector('[data-role="lora-end"]');
                    if (s1)
                        s1.value = String(lr.end_step);
                }
            }
        });
        imgStudioUpdateLoraCount();
    }
    if (p.seed !== undefined)
        set('img_seed', '', p.seed);
    imgStudioSyncArPills();
    imgStudioUpdateDimsAndTips();
    imgStudioUpdateWildcardPreview();
    imgStudioScheduleTokenCount();
    imgStudioSetStatus('applied recipe "' + recipe.name + '"', undefined, false);
}
// C10: Live Prompt Token Counter Badge & Wildcard Preview Pill
function imgStudioUpdateWildcardPreview() {
    const pill = document.getElementById('img_wildcard_preview');
    const ta = document.getElementById('img_prompt');
    if (!pill || !ta)
        return;
    const raw = ta.value || '';
    if (!/\{[^{}|]+\|[^{}]+\}/.test(raw)) {
        pill.classList.remove('visible');
        pill.textContent = '';
        return;
    }
    const seedRaw = imgStudioIntOr((document.getElementById('img_seed') || {}).value, -1);
    const seedVal = seedRaw >= 0 ? seedRaw : 1;
    pill.textContent = 'Preview (seed ' + seedVal + '): ' + imgStudioExpandWildcards(raw, seedVal);
    pill.classList.add('visible');
}
function imgStudioScheduleTokenCount() {
    if (imgStudioTokenTimer)
        clearTimeout(imgStudioTokenTimer);
    imgStudioTokenTimer = setTimeout(async () => {
        const seq = ++imgStudioTokenSeq;
        const ta = document.getElementById('img_prompt');
        const badge = document.getElementById('img_token_badge');
        if (!ta || !badge)
            return;
        const info = imgStudioActiveModelInfo();
        const defaultChunkSz = imgStudioChunkSizeForArch(info.arch);
        const text = ta.value || '';
        if (!text.trim()) {
            badge.textContent = '0 / ' + defaultChunkSz + ' (chunk 1)';
            badge.classList.remove('warn');
            return;
        }
        try {
            const res = await reqJson('/v1/image/tokenize', 'POST', JSON.stringify({ prompt: text, model: info.name }));
            if (seq !== imgStudioTokenSeq)
                return;
            if (res && typeof res.total_tokens === 'number') {
                const chunkSz = Math.max(1, imgStudioIntOr(res.chunk_size, defaultChunkSz));
                const chunks = Math.max(1, imgStudioIntOr(res.chunk_count, Math.ceil(res.total_tokens / chunkSz)));
                badge.textContent = res.total_tokens + ' / ' + chunkSz + ' (chunk ' + chunks + ')';
                badge.classList.toggle('warn', chunks > 1);
                return;
            }
        }
        catch (_e) {
            if (seq !== imgStudioTokenSeq)
                return;
        }
        const est = Math.max(1, text.trim().split(/[\s,]+/).filter(Boolean).length);
        const chunks = Math.max(1, Math.ceil(est / defaultChunkSz));
        badge.textContent = '~' + est + ' / ' + defaultChunkSz + ' (chunk ' + chunks + ')';
        badge.classList.toggle('warn', chunks > 1);
    }, 250);
}
// C8: Inline Prompt & Asset Autocomplete
function imgStudioHideAutocomplete() {
    const popup = document.getElementById('img_ac_popup');
    if (popup)
        popup.classList.remove('visible');
    imgStudioAcMatches = [];
    imgStudioAcIndex = -1;
    imgStudioAcTarget = null;
    imgStudioAcRange = null;
}
function imgStudioShowAutocomplete(ta) {
    const popup = document.getElementById('img_ac_popup');
    if (!popup || !ta)
        return;
    const pos = ta.selectionStart || 0;
    const before = ta.value.slice(0, pos);
    let matches = [];
    let startIdx = pos;
    const loraM = before.match(/<lora:([^\s>:]*)$/i);
    if (loraM) {
        const needle = loraM[1].toLowerCase();
        startIdx = pos - loraM[0].length;
        const loras = (imgStudioAssets && Array.isArray(imgStudioAssets.loras)) ? imgStudioAssets.loras : [];
        matches = loras.filter((l) => String(l.name || '').toLowerCase().includes(needle)).slice(0, 10).map((l) => ({
            insert: '<lora:' + l.name + ':0.8>',
            label: l.name,
            cat: 'lora',
        }));
    }
    else {
        const tokM = before.match(/([a-zA-Z0-9_-]{2,})$/);
        if (!tokM) {
            imgStudioHideAutocomplete();
            return;
        }
        const needle = tokM[1].toLowerCase();
        startIdx = pos - tokM[1].length;
        const embs = (imgStudioAssets && Array.isArray(imgStudioAssets.embeddings)) ? imgStudioAssets.embeddings : [];
        embs.forEach((e) => {
            const nm = String(e.trigger || e.name || '');
            if (nm && nm.toLowerCase().includes(needle))
                matches.push({ insert: nm, label: nm, cat: 'embedding' });
        });
        IMG_STUDIO_AC_TAGS.forEach((t) => {
            if (t.val.toLowerCase().includes(needle))
                matches.push({ insert: t.val, label: t.val, cat: t.cat });
        });
        matches = matches.slice(0, 10);
    }
    if (matches.length === 0) {
        imgStudioHideAutocomplete();
        return;
    }
    imgStudioAcMatches = matches;
    imgStudioAcIndex = 0;
    imgStudioAcTarget = ta;
    imgStudioAcRange = [startIdx, pos];
    popup.innerHTML = '';
    matches.forEach((m, idx) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'img-studio-ac-item' + (idx === 0 ? ' active' : '');
        const lbl = document.createElement('span');
        lbl.textContent = m.label;
        const cat = document.createElement('span');
        cat.className = 'img-studio-ac-cat';
        cat.textContent = m.cat;
        btn.append(lbl, cat);
        btn.addEventListener('mousedown', (ev) => {
            ev.preventDefault();
            imgStudioAcceptAutocomplete(idx);
        });
        popup.appendChild(btn);
    });
    const rect = ta.getBoundingClientRect();
    popup.style.left = Math.max(8, Math.min(window.innerWidth - 260, rect.left)) + 'px';
    popup.style.top = Math.min(window.innerHeight - 160, rect.bottom + 4) + 'px';
    popup.classList.add('visible');
}
function imgStudioAcceptAutocomplete(idx) {
    if (!imgStudioAcTarget || !imgStudioAcRange)
        return;
    const m = imgStudioAcMatches[idx];
    if (!m)
        return;
    const ta = imgStudioAcTarget;
    const [s, e] = imgStudioAcRange;
    ta.value = ta.value.slice(0, s) + m.insert + ta.value.slice(e);
    const caret = s + m.insert.length;
    ta.selectionStart = caret;
    ta.selectionEnd = caret;
    ta.focus();
    imgStudioHideAutocomplete();
    imgStudioUpdateWildcardPreview();
    imgStudioScheduleTokenCount();
}
// C6: Contact-Sheet PNG Export
async function imgStudioBuildContactSheet(cellsData) {
    if (!Array.isArray(cellsData) || cellsData.length === 0)
        return null;
    const zKeys = [];
    const byZ = {};
    cellsData.forEach((c) => {
        const zk = c.zLabel || '';
        if (!byZ[zk]) {
            byZ[zk] = [];
            zKeys.push(zk);
        }
        byZ[zk].push(c);
    });
    const thumb = 256;
    const pad = 12;
    const labelH = 22;
    const zHeaderH = 28;
    const maxCols = Math.max(...zKeys.map((zk) => Math.max(...byZ[zk].map((c) => c.xi + 1))));
    const totalRows = zKeys.reduce((acc, zk) => acc + Math.max(...byZ[zk].map((c) => c.yi + 1)), 0);
    const sheetW = pad + maxCols * (thumb + pad);
    const sheetH = pad + zKeys.length * zHeaderH + totalRows * (thumb + labelH + pad);
    const out = document.createElement('canvas');
    out.width = sheetW;
    out.height = sheetH;
    const ctx = out.getContext('2d');
    if (!ctx)
        return null;
    ctx.fillStyle = '#0b0e14';
    ctx.fillRect(0, 0, sheetW, sheetH);
    ctx.font = 'bold 13px monospace';
    let curY = pad;
    for (const zk of zKeys) {
        if (zk) {
            ctx.fillStyle = '#7dd3fc';
            ctx.fillText(zk, pad, curY + 18);
            curY += zHeaderH;
        }
        const slice = byZ[zk];
        const rowsInSlice = Math.max(...slice.map((c) => c.yi + 1));
        for (const c of slice) {
            const cx = pad + c.xi * (thumb + pad);
            const cy = curY + c.yi * (thumb + labelH + pad);
            ctx.fillStyle = '#151a24';
            ctx.fillRect(cx, cy, thumb, thumb);
            if (c.uri) {
                try {
                    const im = new Image();
                    await new Promise((res, rej) => { im.onload = res; im.onerror = rej; im.src = c.uri; });
                    const sc = Math.min(thumb / im.width, thumb / im.height);
                    const dw = im.width * sc;
                    const dh = im.height * sc;
                    ctx.drawImage(im, cx + (thumb - dw) / 2, cy + (thumb - dh) / 2, dw, dh);
                }
                catch (_e) { }
            }
            ctx.fillStyle = '#e5e7eb';
            ctx.font = '11px monospace';
            ctx.fillText(String(c.label || '').slice(0, 34), cx + 2, cy + thumb + 15);
        }
        curY += rowsInSlice * (thumb + labelH + pad);
    }
    return out;
}
function imgStudioUpdateTiledBadge() {
    const chk = document.getElementById('img_tiled_enable');
    const b = document.getElementById('img_tiled_badge');
    const sc = document.getElementById('img_tiled_scale');
    if (b)
        b.textContent = (chk && chk.checked) ? ((sc ? sc.value : '2') + '×') : 'off';
}
function imgStudioApplyQualityProfile(profile) {
    const info = imgStudioActiveModelInfo();
    const rec = imgStudioRecommendedForModel(info.name, info.rawArch || info.arch);
    const set = (id, rangeId, v) => {
        const el = document.getElementById(id);
        if (el) {
            el.value = String(v);
            if (rangeId)
                imgStudioSyncSliderPair(rangeId, id, true);
        }
    };
    const setChk = (id, v) => {
        const el = document.getElementById(id);
        if (el)
            el.checked = !!v;
    };
    const recSteps = (Number.isFinite(Number(rec.steps)) && Number(rec.steps) > 0) ? Math.round(Number(rec.steps)) : 8;
    const recCfg = Number.isFinite(Number(rec.cfg_scale))
        ? Number(rec.cfg_scale)
        : (Number.isFinite(Number(rec.cfg)) ? Number(rec.cfg) : 1.0);
    if (profile === 'draft') {
        set('img_steps', 'img_steps_range', Math.min(recSteps, 6));
        set('img_cfg', 'img_cfg_range', 1.0);
        set('img_guidance_mode', '', 'cfg');
        set('img_token_merge_ratio', '', 0.35);
        setChk('img_spec_enable', false);
        setChk('img_tiled_enable', false);
    }
    else if (profile === 'balanced') {
        set('img_steps', 'img_steps_range', recSteps);
        set('img_cfg', 'img_cfg_range', recCfg);
        set('img_guidance_mode', '', 'cfg');
        set('img_token_merge_ratio', '', 0);
        setChk('img_spec_enable', false);
        setChk('img_tiled_enable', false);
    }
    else if (profile === 'high') {
        set('img_steps', 'img_steps_range', Math.max(recSteps, 24));
        set('img_cfg', 'img_cfg_range', Math.max(recCfg, 3.5));
        set('img_guidance_mode', '', 'apg');
        set('img_token_merge_ratio', '', 0);
        setChk('img_spec_enable', true);
        setChk('img_tiled_enable', false);
    }
    else if (profile === 'ultra_tiled') {
        let switchedMsg = '';
        if (imgStudioWorkflow === 'txt2img') {
            imgStudioSetWorkflow('img2img');
            switchedMsg = ' (switched to img2img for tiled 2×)';
        }
        set('img_steps', 'img_steps_range', Math.max(recSteps, 24));
        set('img_cfg', 'img_cfg_range', Math.max(recCfg, 3.5));
        set('img_guidance_mode', '', 'cfg');
        set('img_token_merge_ratio', '', 0);
        setChk('img_spec_enable', true);
        setChk('img_tiled_enable', true);
        set('img_tiled_scale', '', 2.0);
        document.querySelectorAll('#img_quality_profiles [data-quality-profile]').forEach((b) => {
            b.classList.toggle('active', b.getAttribute('data-quality-profile') === profile);
        });
        imgStudioUpdateTiledBadge();
        imgStudioUpdateDimsAndTips();
        imgStudioSetStatus('quality profile: ' + profile + switchedMsg, undefined, false);
        return;
    }
    document.querySelectorAll('#img_quality_profiles [data-quality-profile]').forEach((b) => {
        b.classList.toggle('active', b.getAttribute('data-quality-profile') === profile);
    });
    imgStudioUpdateTiledBadge();
    imgStudioUpdateDimsAndTips();
    imgStudioSetStatus('quality profile: ' + profile, undefined, false);
}
function imgStudioPopulateAbModal() {
    const selA = document.getElementById('img_ab_sel_a');
    const selB = document.getElementById('img_ab_sel_b');
    if (!selA || !selB)
        return;
    const fill = (sel, defIdx) => {
        sel.innerHTML = '';
        imgStudioGallery.forEach((e, i) => {
            const o = document.createElement('option');
            o.value = String(i);
            o.textContent = '#' + (i + 1) + ' · seed ' + (e.seed !== null ? e.seed : '?') + (e.meta && e.meta.model ? (' · ' + e.meta.model) : '');
            if (i === defIdx)
                o.selected = true;
            sel.appendChild(o);
        });
    };
    const aIdx = Math.max(0, imgStudioSelectedGalleryIdx);
    const bIdx = Math.min(imgStudioGallery.length - 1, aIdx === 0 ? 1 : 0);
    fill(selA, aIdx);
    fill(selB, bIdx);
    imgStudioSyncAbPanes();
}
function imgStudioSyncAbPanes() {
    const sync = (selId, imgId, metaId) => {
        const sel = document.getElementById(selId);
        const im = document.getElementById(imgId);
        const mt = document.getElementById(metaId);
        const idx = sel ? parseInt(sel.value, 10) : -1;
        const entry = (idx >= 0 && idx < imgStudioGallery.length) ? imgStudioGallery[idx] : null;
        if (im)
            im.src = entry ? entry.uri : '';
        if (mt)
            mt.textContent = entry ? JSON.stringify({ meta: entry.meta, prompt: entry.params ? entry.params.prompt : '', tags: entry.tags || [] }, null, 2) : '';
    };
    sync('img_ab_sel_a', 'img_ab_img_a', 'img_ab_meta_a');
    sync('img_ab_sel_b', 'img_ab_img_b', 'img_ab_meta_b');
}
function wireImageStudio() {
    const canvas = document.getElementById('img_canvas');
    if (!canvas)
        return;
    imgStudioAgentLoadCtx();
    const ctx = canvas.getContext('2d');
    if (ctx) {
        ctx.fillStyle = '#ffffff';
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
    }
    imgStudioMaskBuf = document.createElement('canvas');
    imgStudioMaskBuf.width = canvas.width;
    imgStudioMaskBuf.height = canvas.height;
    imgStudioMaskCtx = imgStudioMaskBuf.getContext('2d');
    if (imgStudioMaskCtx) {
        imgStudioMaskCtx.lineCap = 'round';
        imgStudioMaskCtx.lineJoin = 'round';
    }
    const getPt = (ev) => {
        const rect = canvas.getBoundingClientRect();
        return { x: (ev.clientX - rect.left) * (canvas.width / rect.width), y: (ev.clientY - rect.top) * (canvas.height / rect.height) };
    };
    const shapeOverlay = document.getElementById('img_shape_overlay');
    const sCtx = shapeOverlay ? shapeOverlay.getContext('2d') : null;
    const getBrushParams = () => {
        const bsEl = document.getElementById('img_brush_size');
        const opEl = document.getElementById('img_brush_opacity');
        const hdEl = document.getElementById('img_brush_hardness');
        const colEl = document.getElementById('img_brush_color');
        return {
            size: bsEl ? Math.max(1, imgStudioIntOr(bsEl.value, 8)) : 8,
            opacity: opEl ? Math.max(0.1, Math.min(1.0, imgStudioIntOr(opEl.value, 100) / 100)) : 1.0,
            hardness: hdEl ? Math.max(0, Math.min(1.0, imgStudioIntOr(hdEl.value, 100) / 100)) : 1.0,
            color: colEl ? colEl.value : '#111111',
        };
    };
    const hexToRgb = (hex) => {
        const h = String(hex || '#000000').replace('#', '');
        const v = h.length === 3 ? h.split('').map((c) => c + c).join('') : h.padEnd(6, '0');
        return [parseInt(v.slice(0, 2), 16) || 0, parseInt(v.slice(2, 4), 16) || 0, parseInt(v.slice(4, 6), 16) || 0];
    };
    const stampSoftDot = (tCtx, x, y, r, color, opacity, hardness, isErase) => {
        tCtx.save();
        tCtx.globalCompositeOperation = isErase ? 'destination-out' : 'source-over';
        const [cr, cg, cb] = hexToRgb(color);
        const grad = tCtx.createRadialGradient(x, y, r * hardness * 0.9, x, y, Math.max(1, r));
        grad.addColorStop(0, isErase ? ('rgba(0,0,0,' + opacity + ')') : ('rgba(' + cr + ',' + cg + ',' + cb + ',' + opacity + ')'));
        grad.addColorStop(1, isErase ? 'rgba(0,0,0,0)' : ('rgba(' + cr + ',' + cg + ',' + cb + ',0)'));
        tCtx.fillStyle = grad;
        tCtx.beginPath();
        tCtx.arc(x, y, Math.max(1, r), 0, Math.PI * 2);
        tCtx.fill();
        tCtx.restore();
    };
    const drawStroke = (a, b) => {
        const bp = getBrushParams();
        const activeL = imgStudioActiveLayer();
        const isMask = imgStudioCanvasMode === 'mask' || (activeL && activeL.type === 'mask');
        const useExtraLayer = !!(activeL && !activeL.isBase && !activeL.isBaseMask && activeL.canvas && (isMask ? activeL.type === 'mask' : activeL.type !== 'mask'));
        let tCtx = isMask ? imgStudioMaskCtx : ctx;
        if (useExtraLayer) {
            tCtx = activeL.canvas.getContext('2d');
        }
        if (!tCtx)
            return;
        const isErase = imgStudioTool === 'erase';
        const col = isMask ? '#ff0000' : (isErase ? '#ffffff' : bp.color);
        if (bp.hardness < 0.99) {
            const dist = Math.hypot(b.x - a.x, b.y - a.y);
            const step = Math.max(1, bp.size * 0.25);
            const n = Math.max(1, Math.ceil(dist / step));
            for (let i = 0; i <= n; i++) {
                const t = i / n;
                stampSoftDot(tCtx, a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, bp.size / 2, col, bp.opacity, bp.hardness, isErase && (isMask || (activeL && !activeL.isBase)));
            }
        }
        else {
            tCtx.save();
            tCtx.globalAlpha = bp.opacity;
            tCtx.lineWidth = bp.size;
            tCtx.lineCap = 'round';
            tCtx.lineJoin = 'round';
            if (isMask) {
                tCtx.globalCompositeOperation = isErase ? 'destination-out' : 'source-over';
                tCtx.strokeStyle = '#ff0000';
            }
            else if (activeL && !activeL.isBase && isErase) {
                tCtx.globalCompositeOperation = 'destination-out';
                tCtx.strokeStyle = '#000000';
            }
            else {
                tCtx.strokeStyle = isErase ? '#ffffff' : bp.color;
            }
            tCtx.beginPath();
            tCtx.moveTo(a.x, a.y);
            tCtx.lineTo(b.x, b.y);
            tCtx.stroke();
            tCtx.restore();
        }
        if (isMask) {
            imgStudioAutoMaskApplied = false;
            imgStudioAutoSelectionApplied = false;
            if (!isErase && !imgStudioUserEditedStrength) {
                const st = document.getElementById('img_edit_strength');
                if (st) {
                    st.value = '0.85';
                    imgStudioSyncSliderPair('img_strength_range', 'img_edit_strength', true);
                }
            }
            if (!isErase && !imgStudioUserEditedFeather) {
                const mf = document.getElementById('img_mask_feather');
                const mfv = document.getElementById('img_mask_feather_val');
                if (mf)
                    mf.value = '8';
                if (mfv)
                    mfv.textContent = '8px';
            }
            if (isErase) {
                imgStudioMaskDirty = true;
            }
            else if (!useExtraLayer || activeL.visible) {
                imgStudioMaskDirty = false;
                imgStudioMaskHasContentCache = true;
            }
            imgStudioRenderMaskOverlay();
        }
        else {
            imgStudioManualEditRev++;
            imgStudioCanvasRev++;
            if (useExtraLayer) {
                imgStudioCompositeLayersPreview();
            }
            else if (imgStudioLayers.some((l) => !l.isBase && l.type !== 'mask' && l.visible)) {
                imgStudioCompositeLayersPreview();
            }
        }
        imgStudioRenderMinimap();
    };
    const drawShape = (tCtx, tool, a, b, isMask) => {
        const bp = getBrushParams();
        tCtx.save();
        tCtx.globalAlpha = bp.opacity;
        tCtx.lineWidth = bp.size;
        tCtx.lineCap = 'round';
        tCtx.lineJoin = 'round';
        tCtx.strokeStyle = isMask ? '#ff0000' : bp.color;
        tCtx.fillStyle = isMask ? '#ff0000' : bp.color;
        tCtx.beginPath();
        if (tool === 'line') {
            tCtx.moveTo(a.x, a.y);
            tCtx.lineTo(b.x, b.y);
            tCtx.stroke();
        }
        else if (tool === 'rect') {
            if (isMask)
                tCtx.fillRect(a.x, a.y, b.x - a.x, b.y - a.y);
            else
                tCtx.strokeRect(a.x, a.y, b.x - a.x, b.y - a.y);
        }
        else if (tool === 'ellipse') {
            const cx = (a.x + b.x) / 2;
            const cy = (a.y + b.y) / 2;
            const rx = Math.abs(b.x - a.x) / 2;
            const ry = Math.abs(b.y - a.y) / 2;
            tCtx.ellipse(cx, cy, Math.max(0.5, rx), Math.max(0.5, ry), 0, 0, Math.PI * 2);
            if (isMask)
                tCtx.fill();
            else
                tCtx.stroke();
        }
        tCtx.restore();
    };
    const getTolerance = () => {
        const tolEl = document.getElementById('img_wand_tolerance');
        return tolEl ? Math.max(0, Math.min(128, imgStudioIntOr(tolEl.value, 28))) : 28;
    };
    const renderLassoPreview = () => {
        if (!sCtx || !shapeOverlay)
            return;
        sCtx.clearRect(0, 0, shapeOverlay.width, shapeOverlay.height);
        if (imgStudioLassoPts.length === 0)
            return;
        sCtx.save();
        sCtx.strokeStyle = imgStudioCanvasMode === 'mask' ? '#fb7185' : '#38bdf8';
        sCtx.lineWidth = 2;
        sCtx.setLineDash([5, 4]);
        sCtx.beginPath();
        sCtx.moveTo(imgStudioLassoPts[0].x, imgStudioLassoPts[0].y);
        for (let i = 1; i < imgStudioLassoPts.length; i++)
            sCtx.lineTo(imgStudioLassoPts[i].x, imgStudioLassoPts[i].y);
        if (imgStudioLassoHoverPt)
            sCtx.lineTo(imgStudioLassoHoverPt.x, imgStudioLassoHoverPt.y);
        sCtx.stroke();
        sCtx.setLineDash([]);
        sCtx.fillStyle = '#ffffff';
        imgStudioLassoPts.forEach((p, idx) => {
            sCtx.beginPath();
            sCtx.arc(p.x, p.y, idx === 0 ? 5 : 3.5, 0, Math.PI * 2);
            sCtx.fill();
            sCtx.stroke();
        });
        sCtx.restore();
    };
    const closeLassoPolygon = () => {
        if (imgStudioLassoPts.length < 3) {
            imgStudioLassoPts = [];
            imgStudioLassoHoverPt = null;
            renderLassoPreview();
            return;
        }
        imgStudioPushUndo();
        const activeL = imgStudioActiveLayer();
        const isMask = imgStudioCanvasMode === 'mask' || (activeL && activeL.type === 'mask');
        let tCtx = isMask ? imgStudioMaskCtx : ctx;
        if (activeL && !activeL.isBase && !activeL.isBaseMask && activeL.canvas && (isMask ? activeL.type === 'mask' : activeL.type !== 'mask'))
            tCtx = activeL.canvas.getContext('2d');
        if (tCtx) {
            const bp = getBrushParams();
            tCtx.save();
            tCtx.globalAlpha = isMask ? 1.0 : bp.opacity;
            tCtx.fillStyle = isMask ? '#ff0000' : bp.color;
            tCtx.beginPath();
            tCtx.moveTo(imgStudioLassoPts[0].x, imgStudioLassoPts[0].y);
            for (let i = 1; i < imgStudioLassoPts.length; i++)
                tCtx.lineTo(imgStudioLassoPts[i].x, imgStudioLassoPts[i].y);
            tCtx.closePath();
            tCtx.fill();
            tCtx.restore();
        }
        imgStudioLassoPts = [];
        imgStudioLassoHoverPt = null;
        renderLassoPreview();
        if (isMask) {
            imgStudioAutoMaskApplied = false;
            imgStudioAutoSelectionApplied = false;
            imgStudioMaskDirty = true;
            imgStudioRenderMaskOverlay();
            imgStudioSetStatus('lasso filled mask', undefined, false);
        }
        else {
            imgStudioManualEditRev++;
            imgStudioCanvasRev++;
            imgStudioCompositeLayersPreview();
            imgStudioSetStatus('lasso filled polygon', undefined, false);
        }
    };
    const wandSelectMaskAt = (pt) => {
        if (!ctx || !imgStudioMaskCtx || !imgStudioMaskBuf)
            return;
        const activeL = imgStudioActiveLayer();
        const isExtraMask = !!(activeL && !activeL.isBaseMask && activeL.type === 'mask' && activeL.canvas);
        const destCanvas = isExtraMask ? activeL.canvas : imgStudioMaskBuf;
        const destCtx = isExtraMask ? activeL.canvas.getContext('2d') : imgStudioMaskCtx;
        if (!destCtx || !destCanvas)
            return;
        const w = canvas.width;
        const h = canvas.height;
        const sx = Math.max(0, Math.min(w - 1, Math.floor(pt.x)));
        const sy = Math.max(0, Math.min(h - 1, Math.floor(pt.y)));
        const flat = document.createElement('canvas');
        flat.width = w;
        flat.height = h;
        const fctx = flat.getContext('2d');
        if (!fctx)
            return;
        fctx.fillStyle = '#ffffff';
        fctx.fillRect(0, 0, w, h);
        const stackCvs = document.createElement('canvas');
        stackCvs.width = w;
        stackCvs.height = h;
        const sctx = stackCvs.getContext('2d');
        if (sctx) {
            imgStudioDrawStackToCtx(sctx, canvas, w, h);
            fctx.drawImage(stackCvs, 0, 0);
        }
        const src = fctx.getImageData(0, 0, w, h).data;
        const mImg = destCtx.getImageData(0, 0, w, h);
        const md = mImg.data;
        const si = (sy * w + sx) * 4;
        const tr = src[si], tg = src[si + 1], tb = src[si + 2];
        const tol = getTolerance();
        const visited = new Uint8Array(w * h);
        const stack = new Int32Array(w * h);
        let sp = 0;
        const start = sy * w + sx;
        stack[sp++] = start;
        visited[start] = 1;
        let filled = 0;
        while (sp > 0) {
            const p = stack[--sp];
            const px = p % w;
            const py = (p - px) / w;
            const mi = p * 4;
            md[mi] = 255;
            md[mi + 1] = 0;
            md[mi + 2] = 0;
            md[mi + 3] = 255;
            filled++;
            if (px > 0 && !visited[p - 1]) {
                const ni = (p - 1) * 4;
                if (Math.abs(src[ni] - tr) <= tol && Math.abs(src[ni + 1] - tg) <= tol && Math.abs(src[ni + 2] - tb) <= tol) {
                    visited[p - 1] = 1;
                    stack[sp++] = p - 1;
                }
            }
            if (px < w - 1 && !visited[p + 1]) {
                const ni = (p + 1) * 4;
                if (Math.abs(src[ni] - tr) <= tol && Math.abs(src[ni + 1] - tg) <= tol && Math.abs(src[ni + 2] - tb) <= tol) {
                    visited[p + 1] = 1;
                    stack[sp++] = p + 1;
                }
            }
            if (py > 0 && !visited[p - w]) {
                const ni = (p - w) * 4;
                if (Math.abs(src[ni] - tr) <= tol && Math.abs(src[ni + 1] - tg) <= tol && Math.abs(src[ni + 2] - tb) <= tol) {
                    visited[p - w] = 1;
                    stack[sp++] = p - w;
                }
            }
            if (py < h - 1 && !visited[p + w]) {
                const ni = (p + w) * 4;
                if (Math.abs(src[ni] - tr) <= tol && Math.abs(src[ni + 1] - tg) <= tol && Math.abs(src[ni + 2] - tb) <= tol) {
                    visited[p + w] = 1;
                    stack[sp++] = p + w;
                }
            }
        }
        destCtx.putImageData(mImg, 0, 0);
        imgStudioAutoMaskApplied = false;
        imgStudioAutoSelectionApplied = false;
        imgStudioMaskDirty = true;
        imgStudioRenderMaskOverlay();
        setCanvasMode('mask');
        imgStudioSetStatus('wand masked ' + filled + ' px (tol ' + tol + ')', undefined, false);
    };
    const floodFillAt = (pt) => {
        const activeL = imgStudioActiveLayer();
        const isMask = imgStudioCanvasMode === 'mask' || (activeL && activeL.type === 'mask');
        let targetCanvas = isMask ? imgStudioMaskBuf : canvas;
        let tCtx = isMask ? imgStudioMaskCtx : ctx;
        if (activeL && !activeL.isBase && !activeL.isBaseMask && activeL.canvas && (isMask ? activeL.type === 'mask' : activeL.type !== 'mask')) {
            targetCanvas = activeL.canvas;
            tCtx = activeL.canvas.getContext('2d');
        }
        if (!tCtx || !targetCanvas)
            return;
        const w = targetCanvas.width;
        const h = targetCanvas.height;
        const sx = Math.max(0, Math.min(w - 1, Math.floor(pt.x)));
        const sy = Math.max(0, Math.min(h - 1, Math.floor(pt.y)));
        const imgData = tCtx.getImageData(0, 0, w, h);
        const d = imgData.data;
        const bp = getBrushParams();
        const [nr, ng, nb] = isMask ? [255, 0, 0] : hexToRgb(bp.color);
        const na = isMask ? 255 : Math.round(bp.opacity * 255);
        const si = (sy * w + sx) * 4;
        const tr = d[si], tg = d[si + 1], tb = d[si + 2], ta = d[si + 3];
        if (tr === nr && tg === ng && tb === nb && ta === na)
            return;
        const tol = getTolerance();
        const visited = new Uint8Array(w * h);
        const stack = new Int32Array(w * h);
        let sp = 0;
        const start = sy * w + sx;
        stack[sp++] = start;
        visited[start] = 1;
        while (sp > 0) {
            const p = stack[--sp];
            const px = p % w;
            const py = (p - px) / w;
            const i = p * 4;
            d[i] = nr;
            d[i + 1] = ng;
            d[i + 2] = nb;
            d[i + 3] = na;
            if (px > 0 && !visited[p - 1]) {
                const ni = (p - 1) * 4;
                if (Math.abs(d[ni] - tr) <= tol && Math.abs(d[ni + 1] - tg) <= tol && Math.abs(d[ni + 2] - tb) <= tol && Math.abs(d[ni + 3] - ta) <= tol) {
                    visited[p - 1] = 1;
                    stack[sp++] = p - 1;
                }
            }
            if (px < w - 1 && !visited[p + 1]) {
                const ni = (p + 1) * 4;
                if (Math.abs(d[ni] - tr) <= tol && Math.abs(d[ni + 1] - tg) <= tol && Math.abs(d[ni + 2] - tb) <= tol && Math.abs(d[ni + 3] - ta) <= tol) {
                    visited[p + 1] = 1;
                    stack[sp++] = p + 1;
                }
            }
            if (py > 0 && !visited[p - w]) {
                const ni = (p - w) * 4;
                if (Math.abs(d[ni] - tr) <= tol && Math.abs(d[ni + 1] - tg) <= tol && Math.abs(d[ni + 2] - tb) <= tol && Math.abs(d[ni + 3] - ta) <= tol) {
                    visited[p - w] = 1;
                    stack[sp++] = p - w;
                }
            }
            if (py < h - 1 && !visited[p + w]) {
                const ni = (p + w) * 4;
                if (Math.abs(d[ni] - tr) <= tol && Math.abs(d[ni + 1] - tg) <= tol && Math.abs(d[ni + 2] - tb) <= tol && Math.abs(d[ni + 3] - ta) <= tol) {
                    visited[p + w] = 1;
                    stack[sp++] = p + w;
                }
            }
        }
        tCtx.putImageData(imgData, 0, 0);
        if (isMask) {
            imgStudioAutoMaskApplied = false;
            imgStudioAutoSelectionApplied = false;
            imgStudioMaskDirty = true;
            imgStudioRenderMaskOverlay();
        }
        else {
            imgStudioCanvasRev++;
            imgStudioCompositeLayersPreview();
        }
    };
    const morphMask = (radius, grow) => {
        const activeL = imgStudioActiveLayer();
        const isMask = imgStudioCanvasMode === 'mask' || (activeL && activeL.type === 'mask');
        const useExtraMask = !!(isMask && activeL && activeL.type === 'mask' && !activeL.isBaseMask && activeL.canvas);
        const targetCanvas = useExtraMask ? activeL.canvas : imgStudioMaskBuf;
        const targetCtx = useExtraMask ? activeL.canvas.getContext('2d') : imgStudioMaskCtx;
        if (!targetCanvas || !targetCtx)
            return;
        imgStudioPushUndo();
        const w = targetCanvas.width;
        const h = targetCanvas.height;
        const src = targetCtx.getImageData(0, 0, w, h);
        const sd = src.data;
        const tmp = new Uint8Array(w * h);
        for (let y = 0; y < h; y++) {
            const row = y * w;
            for (let x = 0; x < w; x++) {
                let acc = grow ? 0 : 255;
                const x0 = Math.max(0, x - radius);
                const x1 = Math.min(w - 1, x + radius);
                for (let nx = x0; nx <= x1; nx++) {
                    const a = sd[(row + nx) * 4 + 3];
                    if (grow) {
                        if (a > acc)
                            acc = a;
                    }
                    else {
                        if (a < acc)
                            acc = a;
                    }
                }
                tmp[row + x] = acc;
            }
        }
        const out = targetCtx.createImageData(w, h);
        const od = out.data;
        for (let x = 0; x < w; x++) {
            for (let y = 0; y < h; y++) {
                let acc = grow ? 0 : 255;
                const y0 = Math.max(0, y - radius);
                const y1 = Math.min(h - 1, y + radius);
                for (let ny = y0; ny <= y1; ny++) {
                    const a = tmp[ny * w + x];
                    if (grow) {
                        if (a > acc)
                            acc = a;
                    }
                    else {
                        if (a < acc)
                            acc = a;
                    }
                }
                const idx = (y * w + x) * 4;
                if (acc > 8) {
                    od[idx] = 255;
                    od[idx + 1] = 0;
                    od[idx + 2] = 0;
                    od[idx + 3] = acc;
                }
            }
        }
        targetCtx.putImageData(out, 0, 0);
        imgStudioAutoMaskApplied = false;
        imgStudioAutoSelectionApplied = false;
        imgStudioMaskDirty = true;
        imgStudioRenderMaskOverlay();
    };
    const setActiveTool = (tool) => {
        imgStudioTool = tool;
        let label = tool;
        document.querySelectorAll('[data-canvas-tool]').forEach((b) => {
            const isActive = b.getAttribute('data-canvas-tool') === tool;
            b.classList.toggle('active', isActive);
            if (isActive && b.textContent)
                label = b.textContent.trim();
        });
        const badge = document.getElementById('img_canvas_tools_badge');
        if (badge)
            badge.textContent = label;
        const chip = document.getElementById('img_active_tool_chip');
        if (chip)
            chip.textContent = label;
    };
    canvas.addEventListener('pointerdown', (ev) => {
        if (ev.button === 1 || imgStudioSpaceHeld) {
            ev.preventDefault();
            imgStudioPanning = true;
            imgStudioPanStart = { x: ev.clientX, y: ev.clientY, px: imgStudioViewPanX, py: imgStudioViewPanY };
            const vp = document.getElementById('img_canvas_viewport');
            if (vp)
                vp.classList.add('panning');
            if (typeof canvas.setPointerCapture === 'function') {
                try {
                    canvas.setPointerCapture(ev.pointerId);
                }
                catch (_e) { }
            }
            return;
        }
        const pt = getPt(ev);
        const zoneToggle = document.getElementById('img_zones_draw_toggle');
        if (zoneToggle && zoneToggle.checked) {
            imgStudioZoneDrawing = true;
            imgStudioZoneStart = { x: Math.max(0, Math.min(1, pt.x / canvas.width)), y: Math.max(0, Math.min(1, pt.y / canvas.height)) };
            return;
        }
        if (imgStudioTool === 'lasso') {
            if (imgStudioLassoPts.length >= 3) {
                const f = imgStudioLassoPts[0];
                if (Math.hypot(pt.x - f.x, pt.y - f.y) <= Math.max(8, 12 / imgStudioViewZoom)) {
                    closeLassoPolygon();
                    return;
                }
            }
            imgStudioLassoPts.push(pt);
            imgStudioLassoHoverPt = pt;
            renderLassoPreview();
            return;
        }
        if (imgStudioTool === 'wand') {
            imgStudioPushUndo();
            wandSelectMaskAt(pt);
            return;
        }
        if (imgStudioTool === 'eyedropper') {
            if (ctx) {
                const px = ctx.getImageData(Math.max(0, Math.min(canvas.width - 1, Math.floor(pt.x))), Math.max(0, Math.min(canvas.height - 1, Math.floor(pt.y))), 1, 1).data;
                const hex = '#' + [px[0], px[1], px[2]].map((c) => c.toString(16).padStart(2, '0')).join('');
                const colEl = document.getElementById('img_brush_color');
                if (colEl)
                    colEl.value = hex;
                imgStudioSetStatus('picked ' + hex, undefined, false);
                setActiveTool('draw');
            }
            return;
        }
        imgStudioPushUndo();
        if (imgStudioTool === 'fill') {
            floodFillAt(pt);
            return;
        }
        imgStudioDrawing = true;
        imgStudioLastPt = pt;
        if (imgStudioTool === 'line' || imgStudioTool === 'rect' || imgStudioTool === 'ellipse') {
            imgStudioShapeStart = pt;
        }
        else {
            drawStroke(pt, { x: pt.x + 0.01, y: pt.y + 0.01 });
        }
        if (typeof canvas.setPointerCapture === 'function') {
            try {
                canvas.setPointerCapture(ev.pointerId);
            }
            catch (_e) { }
        }
    });
    canvas.addEventListener('dblclick', () => {
        if (imgStudioTool === 'lasso' && imgStudioLassoPts.length >= 3)
            closeLassoPolygon();
    });
    canvas.addEventListener('pointermove', (ev) => {
        if (imgStudioPanning && imgStudioPanStart) {
            imgStudioViewPanX = imgStudioPanStart.px + (ev.clientX - imgStudioPanStart.x);
            imgStudioViewPanY = imgStudioPanStart.py + (ev.clientY - imgStudioPanStart.y);
            imgStudioApplyViewTransform();
            return;
        }
        const pt = getPt(ev);
        if (imgStudioZoneDrawing && imgStudioZoneStart) {
            const curX = Math.max(0, Math.min(1, pt.x / canvas.width));
            const curY = Math.max(0, Math.min(1, pt.y / canvas.height));
            imgStudioRenderZonesOverlay({
                x1: Math.min(imgStudioZoneStart.x, curX),
                y1: Math.min(imgStudioZoneStart.y, curY),
                x2: Math.max(imgStudioZoneStart.x, curX),
                y2: Math.max(imgStudioZoneStart.y, curY),
            });
            return;
        }
        if (imgStudioTool === 'lasso' && imgStudioLassoPts.length > 0) {
            imgStudioLassoHoverPt = pt;
            renderLassoPreview();
            return;
        }
        if (!imgStudioDrawing)
            return;
        if (imgStudioShapeStart && sCtx && shapeOverlay) {
            const activeL = imgStudioActiveLayer();
            const isMask = imgStudioCanvasMode === 'mask' || (activeL && activeL.type === 'mask');
            sCtx.clearRect(0, 0, shapeOverlay.width, shapeOverlay.height);
            drawShape(sCtx, imgStudioTool, imgStudioShapeStart, pt, isMask);
            return;
        }
        if (!imgStudioLastPt)
            return;
        drawStroke(imgStudioLastPt, pt);
        imgStudioLastPt = pt;
    });
    const stopDraw = (ev) => {
        if (imgStudioPanning) {
            imgStudioPanning = false;
            imgStudioPanStart = null;
            const vp = document.getElementById('img_canvas_viewport');
            if (vp)
                vp.classList.remove('panning');
            return;
        }
        if (imgStudioZoneDrawing && imgStudioZoneStart) {
            const pt = ev ? getPt(ev) : null;
            imgStudioZoneDrawing = false;
            if (pt) {
                const curX = Math.max(0, Math.min(1, pt.x / canvas.width));
                const curY = Math.max(0, Math.min(1, pt.y / canvas.height));
                if (Math.abs(curX - imgStudioZoneStart.x) > 0.02 && Math.abs(curY - imgStudioZoneStart.y) > 0.02) {
                    const norm = imgStudioNormalizeZone({ x1: imgStudioZoneStart.x, y1: imgStudioZoneStart.y, x2: curX, y2: curY, prompt: '', weight: 1.0, feather: 0.05 });
                    norm.id = 'zone_' + (imgStudioNextZoneId++);
                    norm.color = IMG_STUDIO_ZONE_COLORS[(imgStudioNextZoneId - 2) % IMG_STUDIO_ZONE_COLORS.length];
                    imgStudioZones.push(norm);
                    imgStudioRenderZonesList();
                }
            }
            imgStudioZoneStart = null;
            imgStudioRenderZonesOverlay();
            return;
        }
        if (imgStudioDrawing && imgStudioShapeStart) {
            const pt = ev ? getPt(ev) : imgStudioLastPt;
            const activeL = imgStudioActiveLayer();
            const isMask = imgStudioCanvasMode === 'mask' || (activeL && activeL.type === 'mask');
            let tCtx = isMask ? imgStudioMaskCtx : ctx;
            if (activeL && !activeL.isBase && !activeL.isBaseMask && activeL.canvas && (isMask ? activeL.type === 'mask' : activeL.type !== 'mask'))
                tCtx = activeL.canvas.getContext('2d');
            if (tCtx && pt) {
                drawShape(tCtx, imgStudioTool, imgStudioShapeStart, pt, isMask);
                if (isMask) {
                    imgStudioAutoMaskApplied = false;
                    imgStudioAutoSelectionApplied = false;
                    imgStudioMaskDirty = true;
                    imgStudioRenderMaskOverlay();
                }
                else {
                    imgStudioCanvasRev++;
                    imgStudioCompositeLayersPreview();
                }
            }
            if (sCtx && shapeOverlay)
                sCtx.clearRect(0, 0, shapeOverlay.width, shapeOverlay.height);
        }
        imgStudioDrawing = false;
        imgStudioLastPt = null;
        imgStudioShapeStart = null;
    };
    canvas.addEventListener('pointerup', stopDraw);
    canvas.addEventListener('pointercancel', stopDraw);
    canvas.addEventListener('pointerleave', stopDraw);
    // Photocraft Interactive Canvas Tool Dock & Contextual Options Bar
    const pcToolGroups = {
        sel_rect: ['select'],
        sel_ellipse: ['select'],
        sel_lasso: ['select'],
        sel_wand: ['select'],
        sel_color: ['select'],
        sel_subject: ['select'],
        pc_brush: ['paint'],
        pc_eraser: ['paint'],
        pc_clone: ['paint', 'clone'],
        pc_heal: ['paint', 'clone'],
        pc_dodge_burn: ['paint', 'dodge_burn'],
        pc_fill: ['paint', 'select'],
        pc_gradient: ['paint', 'gradient'],
        pc_text: ['paint', 'text'],
        pc_crop: ['crop'],
        pc_transform: ['transform'],
        pc_perspective: ['perspective'],
        pc_liquify: ['liquify'],
    };
    const pcToolLabels = {
        mask: 'Inpaint Mask',
        sel_rect: 'Select Rect',
        sel_ellipse: 'Select Ellipse',
        sel_lasso: 'Select Lasso',
        sel_wand: 'Magic Wand',
        sel_color: 'Color Range',
        sel_subject: 'Select Subject',
        pc_brush: 'Brush',
        pc_eraser: 'Eraser',
        pc_clone: 'Clone Stamp',
        pc_heal: 'Healing Brush',
        pc_dodge_burn: 'Dodge / Burn',
        pc_fill: 'Bucket Fill',
        pc_gradient: 'Gradient',
        pc_text: 'Text',
        pc_crop: 'Crop',
        pc_transform: 'Transform',
        pc_perspective: 'Perspective',
        pc_liquify: 'Liquify',
    };
    const pcNum = (id, fb) => {
        const el = document.getElementById(id);
        const v = el ? Number(el.value) : NaN;
        return Number.isFinite(v) ? v : fb;
    };
    const pcHexToRgba = (hex, alpha) => {
        const [r, g, b] = hexToRgb(hex || '#38bdf8');
        const a = Math.max(0, Math.min(255, Math.round((Number.isFinite(alpha) ? alpha : 1) * 255)));
        return [r, g, b, a];
    };
    const pcNormPt = (pt) => ({
        x: Math.max(0, Math.min(1, pt.x / Math.max(1, canvas.width))),
        y: Math.max(0, Math.min(1, pt.y / Math.max(1, canvas.height))),
    });
    const pcSyncPerspInputs = () => {
        const ids = [
            ['img_pc_persp_tlx', 'img_pc_persp_tly'],
            ['img_pc_persp_trx', 'img_pc_persp_try'],
            ['img_pc_persp_brx', 'img_pc_persp_bry'],
            ['img_pc_persp_blx', 'img_pc_persp_bly'],
        ];
        ids.forEach(([ix, iy], idx) => {
            const c = imgStudioPcPerspCorners[idx] || [0, 0];
            const ex = document.getElementById(ix);
            const ey = document.getElementById(iy);
            if (ex) ex.value = c[0].toFixed(2);
            if (ey) ey.value = c[1].toFixed(2);
        });
    };
    const pcReadPerspInputs = () => {
        imgStudioPcPerspCorners = [
            [Math.max(0, Math.min(1, pcNum('img_pc_persp_tlx', 0))), Math.max(0, Math.min(1, pcNum('img_pc_persp_tly', 0)))],
            [Math.max(0, Math.min(1, pcNum('img_pc_persp_trx', 1))), Math.max(0, Math.min(1, pcNum('img_pc_persp_try', 0)))],
            [Math.max(0, Math.min(1, pcNum('img_pc_persp_brx', 1))), Math.max(0, Math.min(1, pcNum('img_pc_persp_bry', 1)))],
            [Math.max(0, Math.min(1, pcNum('img_pc_persp_blx', 0))), Math.max(0, Math.min(1, pcNum('img_pc_persp_bly', 1)))],
        ];
    };
    const pcDrawPerspOverlay = (pCtx, ow, oh) => {
        const pts = imgStudioPcPerspCorners.map((c) => [c[0] * ow, c[1] * oh]);
        pCtx.save();
        pCtx.strokeStyle = 'rgba(250, 204, 21, 0.95)';
        pCtx.lineWidth = Math.max(1.5, Math.min(ow, oh) / 300);
        pCtx.beginPath();
        pCtx.moveTo(pts[0][0], pts[0][1]);
        for (let i = 1; i < 4; i++) pCtx.lineTo(pts[i][0], pts[i][1]);
        pCtx.closePath();
        pCtx.stroke();
        const r = Math.max(6, Math.min(ow, oh) / 60);
        pts.forEach((p, idx) => {
            pCtx.fillStyle = idx === 0 ? '#38bdf8' : '#facc15';
            pCtx.beginPath();
            pCtx.arc(p[0], p[1], r, 0, Math.PI * 2);
            pCtx.fill();
            pCtx.strokeStyle = '#0f172a';
            pCtx.lineWidth = 1.5;
            pCtx.stroke();
        });
        pCtx.restore();
    };
    const pcDrawCropOverlay = (pCtx, ow, oh, rect) => {
        if (!rect) return;
        const x = rect.x * ow;
        const y = rect.y * oh;
        const w = rect.w * ow;
        const h = rect.h * oh;
        pCtx.save();
        pCtx.fillStyle = 'rgba(2, 6, 23, 0.52)';
        pCtx.fillRect(0, 0, ow, y);
        pCtx.fillRect(0, y + h, ow, Math.max(0, oh - (y + h)));
        pCtx.fillRect(0, y, x, h);
        pCtx.fillRect(x + w, y, Math.max(0, ow - (x + w)), h);
        pCtx.strokeStyle = '#f8fafc';
        pCtx.lineWidth = Math.max(1.5, Math.min(ow, oh) / 340);
        pCtx.strokeRect(x, y, w, h);
        pCtx.restore();
    };
    const pcRunOp = async (ops, label) => {
        const res = await imgStudioExecuteEditorOps(ops, {});
        if (res.ok && res.appliedOps.length > 0)
            imgStudioSetStatus(label + ' applied', undefined, false);
        else if (res.skippedOps.length > 0)
            imgStudioSetStatus(res.skippedOps[0], undefined, true);
        else if (res.error)
            imgStudioSetStatus(res.error, undefined, res.error !== 'cancelled');
        return res;
    };
    let pcDragActive = false;
    let pcDragStart = null;
    let pcStrokePts = [];
    let pcPerspDragIdx = -1;
    let pcLassoHover = null;
    const pcCommitCropInfo = () => {
        const el = document.getElementById('img_pc_crop_info');
        if (!el) return;
        if (!imgStudioPcCropRect) {
            el.textContent = 'Drag on canvas to select crop box';
            return;
        }
        const pw = Math.round(imgStudioPcCropRect.w * canvas.width);
        const ph = Math.round(imgStudioPcCropRect.h * canvas.height);
        el.textContent = pw + 'x' + ph + ' (' + Math.round(imgStudioPcCropRect.x * 100) + '%,' + Math.round(imgStudioPcCropRect.y * 100) + '%)';
    };
    const pcPaintTools = new Set(['pc_brush', 'pc_eraser', 'pc_clone', 'pc_heal', 'pc_dodge_burn']);
    const pcAdjustBrushSize = (delta) => {
        const el = document.getElementById('img_pc_brush_size');
        if (!el) return;
        const cur = parseInt(el.value, 10) || 18;
        const next = Math.max(1, Math.min(128, cur + delta));
        el.value = String(next);
        if (typeof el.dispatchEvent === 'function')
            el.dispatchEvent(new Event('input', { bubbles: true }));
    };
    const pcCancelActive = () => {
        const hadState = imgStudioPcLassoPts.length > 0 || pcDragActive || pcStrokePts.length > 0 || !!imgStudioPcCropRect || pcPerspDragIdx >= 0;
        if (!hadState) return;
        imgStudioPcLassoPts = [];
        pcLassoHover = null;
        pcDragActive = false;
        pcDragStart = null;
        pcStrokePts = [];
        pcPerspDragIdx = -1;
        imgStudioPcCropRect = null;
        pcCommitCropInfo();
        if (imgStudioPcTool === 'pc_perspective')
            imgStudioRenderSelectionOverlay((pCtx, ow, oh) => pcDrawPerspOverlay(pCtx, ow, oh));
        else
            imgStudioRenderSelectionOverlay();
    };
    const imgStudioSetPcTool = (tool, opts) => {
        const o = opts && typeof opts === 'object' ? opts : {};
        imgStudioPcTool = tool || 'mask';
        pcDragActive = false;
        pcDragStart = null;
        pcStrokePts = [];
        pcPerspDragIdx = -1;
        pcLassoHover = null;
        imgStudioPcLassoPts = [];
        document.querySelectorAll('[data-pc-tool]').forEach((b) => {
            const active = b.getAttribute('data-pc-tool') === imgStudioPcTool;
            b.classList.toggle('active', active);
            b.setAttribute('aria-pressed', active ? 'true' : 'false');
        });
        imgStudioSyncCanvasCursor();
        const optsBar = document.getElementById('img_tool_opts_bar');
        const activeGrps = pcToolGroups[imgStudioPcTool] || [];
        if (optsBar)
            optsBar.classList.toggle('visible', imgStudioPcTool !== 'mask' && activeGrps.length > 0);
        document.querySelectorAll('[data-pc-opts]').forEach((g) => {
            g.classList.toggle('active', activeGrps.includes(g.getAttribute('data-pc-opts')));
        });
        const colWrap = document.getElementById('img_pc_color_wrap');
        if (colWrap)
            colWrap.style.display = (imgStudioPcTool === 'pc_brush' || imgStudioPcTool === 'pc_fill' || imgStudioPcTool === 'pc_gradient' || imgStudioPcTool === 'pc_text') ? '' : 'none';
        const lbl = pcToolLabels[imgStudioPcTool] || imgStudioPcTool;
        const badge = document.getElementById('img_canvas_tools_badge');
        if (badge) badge.textContent = lbl;
        const chip = document.getElementById('img_active_tool_chip');
        if (chip) chip.textContent = lbl;
        if (imgStudioPcTool === 'pc_perspective') {
            pcSyncPerspInputs();
            imgStudioRenderSelectionOverlay((pCtx, ow, oh) => pcDrawPerspOverlay(pCtx, ow, oh));
        }
        else if (imgStudioPcTool === 'pc_crop' && imgStudioPcCropRect) {
            pcCommitCropInfo();
            imgStudioRenderSelectionOverlay((pCtx, ow, oh) => pcDrawCropOverlay(pCtx, ow, oh, imgStudioPcCropRect));
        }
        else {
            imgStudioRenderSelectionOverlay();
        }
        if (imgStudioPcTool === 'mask') {
            if (!o.skipModeSync) {
                const mm = document.getElementById('img_mode_mask');
                if (mm && imgStudioCanvasMode !== 'mask') mm.click();
            }
            setActiveTool('draw');
        }
        else if (imgStudioPcTool === 'sel_subject') {
            const hasContent = typeof imgStudioCanvasHasContent === 'function' ? imgStudioCanvasHasContent() : true;
            if (!hasContent)
                imgStudioSetStatus('load or draw an image before selecting subject', undefined, true);
            else
                pcRunOp([{ op: 'sel.subject' }], 'subject selection');
        }
    };
    const pcCloseLasso = () => {
        if (imgStudioPcLassoPts.length < 3) {
            imgStudioPcLassoPts = [];
            imgStudioRenderSelectionOverlay();
            return;
        }
        const flat = [];
        imgStudioPcLassoPts.forEach((p) => { flat.push(p.x, p.y); });
        imgStudioPcLassoPts = [];
        pcLassoHover = null;
        imgStudioRenderSelectionOverlay();
        pcRunOp([{ op: 'sel.shape', mode: 'lasso', points: flat }], 'lasso selection');
    };
    document.querySelectorAll('[data-pc-tool]').forEach((b) => {
        b.addEventListener('click', () => imgStudioSetPcTool(b.getAttribute('data-pc-tool') || 'mask'));
    });
    const wirePcBtn = (id, fn) => {
        const el = document.getElementById(id);
        if (el) el.addEventListener('click', fn);
    };
    wirePcBtn('img_pc_sel_inv_btn', () => pcRunOp([{ op: 'sel.modify', mode: 'invert' }], 'invert selection'));
    wirePcBtn('img_pc_sel_grow_btn', () => pcRunOp([{ op: 'sel.modify', mode: 'grow', params: { radius: 4 } }], 'grow selection'));
    wirePcBtn('img_pc_sel_shrink_btn', () => pcRunOp([{ op: 'sel.modify', mode: 'shrink', params: { radius: 4 } }], 'shrink selection'));
    wirePcBtn('img_pc_sel_feather_btn', () => pcRunOp([{ op: 'sel.modify', mode: 'feather', params: { radius: 6 } }], 'feather selection'));
    wirePcBtn('img_pc_sel_clear_btn', () => pcRunOp([{ op: 'sel.modify', mode: 'clear' }], 'clear selection'));
    wirePcBtn('img_pc_crop_apply_btn', () => {
        if (!imgStudioPcCropRect || imgStudioPcCropRect.w < 0.01 || imgStudioPcCropRect.h < 0.01) {
            imgStudioSetStatus('drag a crop box first', undefined, true);
            return;
        }
        const r = imgStudioPcCropRect;
        imgStudioPcCropRect = null;
        pcCommitCropInfo();
        imgStudioRenderSelectionOverlay();
        pcRunOp([{ op: 'xform.crop', params: { x: r.x, y: r.y, w: r.w, h: r.h } }], 'crop');
    });
    wirePcBtn('img_pc_crop_cancel_btn', () => {
        imgStudioPcCropRect = null;
        pcCommitCropInfo();
        imgStudioRenderSelectionOverlay();
    });
    wirePcBtn('img_pc_tf_fliph', () => pcRunOp([{ op: 'xform.basic', mode: 'flip_h', params: { flip_h: 1 } }], 'flip horizontal'));
    wirePcBtn('img_pc_tf_flipv', () => pcRunOp([{ op: 'xform.basic', mode: 'flip_v', params: { flip_v: 1 } }], 'flip vertical'));
    wirePcBtn('img_pc_tf_rot_l', () => pcRunOp([{ op: 'xform.basic', mode: 'rot_ccw', params: { rotate_deg: -90 } }], 'rotate -90°'));
    wirePcBtn('img_pc_tf_rot_r', () => pcRunOp([{ op: 'xform.basic', mode: 'rot_cw', params: { rotate_deg: 90 } }], 'rotate +90°'));
    wirePcBtn('img_pc_tf_apply', () => {
        const angle = pcNum('img_pc_tf_angle', 0);
        const scale = Math.max(0.1, Math.min(4, pcNum('img_pc_tf_scale', 1)));
        const skewX = pcNum('img_pc_tf_skewx', 0);
        const skewY = pcNum('img_pc_tf_skewy', 0);
        pcRunOp([{ op: 'xform.basic', params: { rotate_deg: angle, scale_x: scale, scale_y: scale, skew_x: skewX, skew_y: skewY } }], 'transform');
    });
    ['img_pc_persp_tlx', 'img_pc_persp_tly', 'img_pc_persp_trx', 'img_pc_persp_try', 'img_pc_persp_brx', 'img_pc_persp_bry', 'img_pc_persp_blx', 'img_pc_persp_bly'].forEach((id) => {
        const el = document.getElementById(id);
        if (el) el.addEventListener('input', () => {
            pcReadPerspInputs();
            if (imgStudioPcTool === 'pc_perspective')
                imgStudioRenderSelectionOverlay((pCtx, ow, oh) => pcDrawPerspOverlay(pCtx, ow, oh));
        });
    });
    wirePcBtn('img_pc_persp_reset', () => {
        imgStudioPcPerspCorners = [[0, 0], [1, 0], [1, 1], [0, 1]];
        pcSyncPerspInputs();
        imgStudioRenderSelectionOverlay((pCtx, ow, oh) => pcDrawPerspOverlay(pCtx, ow, oh));
    });
    wirePcBtn('img_pc_persp_apply', () => {
        pcReadPerspInputs();
        const flat = imgStudioPcPerspCorners.reduce((acc, c) => acc.concat([c[0], c[1]]), []);
        pcRunOp([{ op: 'xform.perspective', points: flat }], 'perspective warp');
    });
    const pcShouldIntercept = (ev) => {
        if (imgStudioPcTool === 'mask') return false;
        if (ev && (ev.button === 1 || imgStudioSpaceHeld)) return false;
        const zoneToggle = document.getElementById('img_zones_draw_toggle');
        if (zoneToggle && zoneToggle.checked) return false;
        return true;
    };
    canvas.addEventListener('pointerdown', (ev) => {
        if (!pcShouldIntercept(ev)) return;
        ev.stopPropagation();
        ev.preventDefault();
        const pt = getPt(ev);
        const np = pcNormPt(pt);
        const tool = imgStudioPcTool;
        if (tool === 'sel_lasso') {
            if (imgStudioPcLassoPts.length >= 3) {
                const f = imgStudioPcLassoPts[0];
                if (Math.hypot((np.x - f.x) * canvas.width, (np.y - f.y) * canvas.height) <= Math.max(10, 14 / imgStudioViewZoom)) {
                    pcCloseLasso();
                    return;
                }
            }
            imgStudioPcLassoPts.push(np);
            pcLassoHover = np;
            imgStudioRenderSelectionOverlay((pCtx, ow, oh) => {
                pCtx.save();
                pCtx.strokeStyle = '#38bdf8';
                pCtx.lineWidth = Math.max(1.5, Math.min(ow, oh) / 340);
                pCtx.beginPath();
                pCtx.moveTo(imgStudioPcLassoPts[0].x * ow, imgStudioPcLassoPts[0].y * oh);
                for (let i = 1; i < imgStudioPcLassoPts.length; i++) pCtx.lineTo(imgStudioPcLassoPts[i].x * ow, imgStudioPcLassoPts[i].y * oh);
                if (pcLassoHover) pCtx.lineTo(pcLassoHover.x * ow, pcLassoHover.y * oh);
                pCtx.stroke();
                pCtx.restore();
            });
            return;
        }
        if (tool === 'sel_wand') {
            const tol = Math.max(0, Math.min(128, pcNum('img_pc_sel_tol', 24)));
            const contigEl = document.getElementById('img_pc_sel_contig');
            const contig = contigEl ? !!contigEl.checked : true;
            pcRunOp([{ op: 'sel.wand', contiguous: contig, params: { x: np.x, y: np.y, tolerance: tol } }], 'magic wand');
            return;
        }
        if (tool === 'sel_color') {
            const tol = Math.max(0, Math.min(128, pcNum('img_pc_sel_tol', 24)));
            let rgb = [128, 128, 128];
            if (ctx) {
                const px = ctx.getImageData(Math.max(0, Math.min(canvas.width - 1, Math.floor(pt.x))), Math.max(0, Math.min(canvas.height - 1, Math.floor(pt.y))), 1, 1).data;
                rgb = [px[0], px[1], px[2]];
            }
            pcRunOp([{ op: 'sel.color_range', color: [rgb[0], rgb[1], rgb[2], 255], params: { tolerance: tol } }], 'color range');
            return;
        }
        if (tool === 'sel_subject') {
            const hasContent = typeof imgStudioCanvasHasContent === 'function' ? imgStudioCanvasHasContent() : true;
            if (!hasContent)
                imgStudioSetStatus('load or draw an image before selecting subject', undefined, true);
            else
                pcRunOp([{ op: 'sel.subject' }], 'subject selection');
            return;
        }
        if (tool === 'pc_fill') {
            const tol = Math.max(0, Math.min(128, pcNum('img_pc_sel_tol', 24)));
            const contigEl = document.getElementById('img_pc_sel_contig');
            const contig = contigEl ? !!contigEl.checked : true;
            const colHex = (document.getElementById('img_pc_color') || {}).value || '#38bdf8';
            const opac = Math.max(0.01, Math.min(1, pcNum('img_pc_brush_opac', 100) / 100));
            pcRunOp([{ op: 'draw.fill', mode: 'flood', contiguous: contig, color: pcHexToRgba(colHex, 1), params: { x: np.x, y: np.y, tolerance: tol, opacity: opac } }], 'bucket fill');
            return;
        }
        if (tool === 'pc_text') {
            const txt = String((document.getElementById('img_pc_text_val') || {}).value || '').trim();
            if (!txt) {
                imgStudioSetStatus('enter text first', undefined, true);
                return;
            }
            const colHex = (document.getElementById('img_pc_color') || {}).value || '#ffffff';
            const fsize = Math.max(8, Math.min(256, pcNum('img_pc_text_size', 36)));
            pcRunOp([{ op: 'draw.text', text: txt, x: np.x, y: np.y, font_size: fsize, fill: colHex }], 'text');
            return;
        }
        if ((tool === 'pc_clone' || tool === 'pc_heal') && ev.altKey) {
            imgStudioPcCloneSrc = np;
            const lbl = document.getElementById('img_pc_clone_src_lbl');
            if (lbl) lbl.textContent = 'src ' + Math.round(np.x * 100) + '%,' + Math.round(np.y * 100) + '%';
            imgStudioSetStatus('source set (' + Math.round(np.x * 100) + '%, ' + Math.round(np.y * 100) + '%)', undefined, false);
            return;
        }
        if (tool === 'pc_perspective') {
            let bestIdx = -1;
            let bestDist = 0.08;
            imgStudioPcPerspCorners.forEach((c, idx) => {
                const d = Math.hypot(np.x - c[0], np.y - c[1]);
                if (d < bestDist) {
                    bestDist = d;
                    bestIdx = idx;
                }
            });
            pcPerspDragIdx = bestIdx;
            if (bestIdx >= 0 && typeof canvas.setPointerCapture === 'function') {
                try { canvas.setPointerCapture(ev.pointerId); } catch (_e) { }
            }
            return;
        }
        pcDragActive = true;
        pcDragStart = np;
        pcStrokePts = [np.x, np.y];
        if (typeof canvas.setPointerCapture === 'function') {
            try { canvas.setPointerCapture(ev.pointerId); } catch (_e) { }
        }
    }, true);
    canvas.addEventListener('dblclick', (ev) => {
        if (imgStudioPcTool === 'sel_lasso' && imgStudioPcLassoPts.length >= 3) {
            ev.stopPropagation();
            ev.preventDefault();
            pcCloseLasso();
        }
    }, true);
    canvas.addEventListener('pointermove', (ev) => {
        if (imgStudioPcTool === 'mask') return;
        const zoneToggle = document.getElementById('img_zones_draw_toggle');
        if (imgStudioSpaceHeld || (zoneToggle && zoneToggle.checked)) return;
        if (!pcDragActive && pcPerspDragIdx < 0 && !(imgStudioPcTool === 'sel_lasso' && imgStudioPcLassoPts.length > 0)) return;
        ev.stopPropagation();
        const np = pcNormPt(getPt(ev));
        const tool = imgStudioPcTool;
        if (tool === 'pc_perspective' && pcPerspDragIdx >= 0) {
            imgStudioPcPerspCorners[pcPerspDragIdx] = [np.x, np.y];
            pcSyncPerspInputs();
            imgStudioRenderSelectionOverlay((pCtx, ow, oh) => pcDrawPerspOverlay(pCtx, ow, oh));
            return;
        }
        if (tool === 'sel_lasso' && imgStudioPcLassoPts.length > 0) {
            pcLassoHover = np;
            imgStudioRenderSelectionOverlay((pCtx, ow, oh) => {
                pCtx.save();
                pCtx.strokeStyle = '#38bdf8';
                pCtx.lineWidth = Math.max(1.5, Math.min(ow, oh) / 340);
                pCtx.beginPath();
                pCtx.moveTo(imgStudioPcLassoPts[0].x * ow, imgStudioPcLassoPts[0].y * oh);
                for (let i = 1; i < imgStudioPcLassoPts.length; i++) pCtx.lineTo(imgStudioPcLassoPts[i].x * ow, imgStudioPcLassoPts[i].y * oh);
                pCtx.lineTo(np.x * ow, np.y * oh);
                pCtx.stroke();
                pCtx.restore();
            });
            return;
        }
        if (!pcDragActive || !pcDragStart) return;
        if (tool === 'sel_rect' || tool === 'sel_ellipse') {
            const x = Math.min(pcDragStart.x, np.x);
            const y = Math.min(pcDragStart.y, np.y);
            const w = Math.abs(np.x - pcDragStart.x);
            const h = Math.abs(np.y - pcDragStart.y);
            imgStudioRenderSelectionOverlay((pCtx, ow, oh) => {
                pCtx.save();
                pCtx.strokeStyle = '#38bdf8';
                pCtx.fillStyle = 'rgba(56, 189, 248, 0.14)';
                pCtx.lineWidth = Math.max(1.5, Math.min(ow, oh) / 340);
                if (tool === 'sel_rect') {
                    pCtx.fillRect(x * ow, y * oh, w * ow, h * oh);
                    pCtx.strokeRect(x * ow, y * oh, w * ow, h * oh);
                }
                else {
                    pCtx.beginPath();
                    pCtx.ellipse((x + w / 2) * ow, (y + h / 2) * oh, Math.max(1, (w / 2) * ow), Math.max(1, (h / 2) * oh), 0, 0, Math.PI * 2);
                    pCtx.fill();
                    pCtx.stroke();
                }
                pCtx.restore();
            });
            return;
        }
        if (tool === 'pc_crop') {
            imgStudioPcCropRect = {
                x: Math.min(pcDragStart.x, np.x),
                y: Math.min(pcDragStart.y, np.y),
                w: Math.abs(np.x - pcDragStart.x),
                h: Math.abs(np.y - pcDragStart.y),
            };
            pcCommitCropInfo();
            imgStudioRenderSelectionOverlay((pCtx, ow, oh) => pcDrawCropOverlay(pCtx, ow, oh, imgStudioPcCropRect));
            return;
        }
        if (tool === 'pc_gradient') {
            const c1 = (document.getElementById('img_pc_color') || {}).value || '#38bdf8';
            imgStudioRenderSelectionOverlay((pCtx, ow, oh) => {
                pCtx.save();
                pCtx.strokeStyle = c1;
                pCtx.lineWidth = Math.max(2, Math.min(ow, oh) / 260);
                pCtx.beginPath();
                pCtx.moveTo(pcDragStart.x * ow, pcDragStart.y * oh);
                pCtx.lineTo(np.x * ow, np.y * oh);
                pCtx.stroke();
                pCtx.fillStyle = c1;
                pCtx.beginPath();
                pCtx.arc(np.x * ow, np.y * oh, 4, 0, Math.PI * 2);
                pCtx.fill();
                pCtx.restore();
            });
            return;
        }
        if (tool === 'pc_liquify') {
            const rad = Math.max(0.03, Math.min(0.6, pcNum('img_pc_liq_radius', 0.18)));
            imgStudioRenderSelectionOverlay((pCtx, ow, oh) => {
                pCtx.save();
                pCtx.strokeStyle = '#facc15';
                pCtx.lineWidth = 1.5;
                pCtx.beginPath();
                pCtx.arc(np.x * ow, np.y * oh, rad * Math.min(ow, oh), 0, Math.PI * 2);
                pCtx.stroke();
                pCtx.beginPath();
                pCtx.moveTo(pcDragStart.x * ow, pcDragStart.y * oh);
                pCtx.lineTo(np.x * ow, np.y * oh);
                pCtx.stroke();
                pCtx.restore();
            });
            return;
        }
        if (tool === 'pc_brush' || tool === 'pc_eraser' || tool === 'pc_clone' || tool === 'pc_heal' || tool === 'pc_dodge_burn') {
            const n = pcStrokePts.length;
            if (n < 2 || Math.hypot(np.x - pcStrokePts[n - 2], np.y - pcStrokePts[n - 1]) > 0.004)
                pcStrokePts.push(np.x, np.y);
            const sz = Math.max(1, Math.min(128, pcNum('img_pc_brush_size', 18)));
            const colHex = (document.getElementById('img_pc_color') || {}).value || '#38bdf8';
            imgStudioRenderSelectionOverlay((pCtx, ow, oh) => {
                pCtx.save();
                pCtx.strokeStyle = tool === 'pc_eraser' ? 'rgba(248, 250, 252, 0.85)' : (tool === 'pc_dodge_burn' ? 'rgba(250, 204, 21, 0.8)' : colHex);
                pCtx.lineWidth = Math.max(1.5, sz);
                pCtx.lineCap = 'round';
                pCtx.lineJoin = 'round';
                pCtx.globalAlpha = 0.55;
                pCtx.beginPath();
                pCtx.moveTo(pcStrokePts[0] * ow, pcStrokePts[1] * oh);
                for (let i = 2; i < pcStrokePts.length; i += 2) pCtx.lineTo(pcStrokePts[i] * ow, pcStrokePts[i + 1] * oh);
                pCtx.stroke();
                pCtx.restore();
            });
        }
    }, true);
    const pcEndDrag = (ev) => {
        if (imgStudioPcTool === 'mask') return;
        if (pcPerspDragIdx >= 0) {
            ev.stopPropagation();
            pcPerspDragIdx = -1;
            return;
        }
        if (!pcDragActive || !pcDragStart) return;
        ev.stopPropagation();
        const np = ev ? pcNormPt(getPt(ev)) : pcDragStart;
        const start = pcDragStart;
        const pts = pcStrokePts.slice();
        const tool = imgStudioPcTool;
        pcDragActive = false;
        pcDragStart = null;
        pcStrokePts = [];
        if (tool === 'sel_rect' || tool === 'sel_ellipse') {
            const x = Math.min(start.x, np.x);
            const y = Math.min(start.y, np.y);
            const w = Math.abs(np.x - start.x);
            const h = Math.abs(np.y - start.y);
            if (w > 0.005 && h > 0.005) {
                const op = tool === 'sel_rect'
                    ? { op: 'sel.shape', mode: 'rect', params: { x, y, w, h } }
                    : { op: 'sel.shape', mode: 'ellipse', params: { cx: x + w / 2, cy: y + h / 2, rx: w / 2, ry: h / 2 } };
                pcRunOp([op], tool === 'sel_rect' ? 'rect selection' : 'ellipse selection');
            }
            else {
                imgStudioRenderSelectionOverlay();
            }
            return;
        }
        if (tool === 'pc_crop') {
            pcCommitCropInfo();
            return;
        }
        if (tool === 'pc_gradient') {
            const c1 = (document.getElementById('img_pc_color') || {}).value || '#38bdf8';
            const c2 = (document.getElementById('img_pc_color2') || {}).value || '#0f172a';
            const mode = String((document.getElementById('img_pc_grad_mode') || {}).value || 'linear');
            const opac = Math.max(0.01, Math.min(1, pcNum('img_pc_brush_opac', 100) / 100));
            imgStudioRenderSelectionOverlay();
            pcRunOp([{ op: 'draw.gradient', mode, color: pcHexToRgba(c1, 1), color2: pcHexToRgba(c2, 1), params: { x0: start.x, y0: start.y, x1: np.x, y1: np.y, opacity: opac } }], 'gradient');
            return;
        }
        if (tool === 'pc_liquify') {
            const mode = String((document.getElementById('img_pc_liq_mode') || {}).value || 'push');
            const rad = Math.max(0.03, Math.min(0.6, pcNum('img_pc_liq_radius', 0.18)));
            const str = Math.max(0.05, Math.min(1, pcNum('img_pc_liq_strength', 0.6)));
            imgStudioRenderSelectionOverlay();
            pcRunOp([{ op: 'xform.liquify', mode, params: { cx: start.x, cy: start.y, dx: np.x - start.x, dy: np.y - start.y, radius: rad, strength: str } }], 'liquify ' + mode);
            return;
        }
        const sz = Math.max(1, Math.min(128, pcNum('img_pc_brush_size', 8)));
        const hard = Math.max(0, Math.min(1, pcNum('img_pc_brush_hard', 100) / 100));
        const opac = Math.max(0.01, Math.min(1, pcNum('img_pc_brush_opac', 100) / 100));
        const colHex = (document.getElementById('img_pc_color') || {}).value || '#111111';
        imgStudioRenderSelectionOverlay();
        if (pts.length < 2) return;
        if (tool === 'pc_brush' || tool === 'pc_eraser') {
            pcRunOp([{ op: 'draw.stroke', mode: tool === 'pc_eraser' ? 'eraser' : 'brush', color: pcHexToRgba(colHex, 1), points: pts, params: { radius: sz / 2, hardness: hard, opacity: opac } }], tool === 'pc_eraser' ? 'eraser' : 'brush');
        }
        else if (tool === 'pc_clone' || tool === 'pc_heal') {
            if (!imgStudioPcCloneSrc) {
                imgStudioSetStatus('Alt+Click canvas first to set source point', undefined, true);
                return;
            }
            pcRunOp([{ op: tool === 'pc_clone' ? 'draw.clone' : 'draw.heal', points: pts, params: { src_x: imgStudioPcCloneSrc.x, src_y: imgStudioPcCloneSrc.y, radius: sz / 2, hardness: hard, opacity: opac } }], tool === 'pc_clone' ? 'clone stamp' : 'heal');
        }
        else if (tool === 'pc_dodge_burn') {
            const dbMode = String((document.getElementById('img_pc_db_mode') || {}).value || 'dodge');
            const dbRangeStr = String((document.getElementById('img_pc_db_range') || {}).value || 'midtones');
            const dbRange = dbRangeStr === 'shadows' ? 0 : (dbRangeStr === 'highlights' ? 2 : 1);
            const dbExp = Math.max(0.05, Math.min(1, pcNum('img_pc_db_exp', 0.35)));
            pcRunOp([{ op: 'draw.dodge_burn', mode: dbMode, points: pts, params: { radius: sz / 2, hardness: hard, exposure: dbExp, range: dbRange } }], dbMode);
        }
    };
    canvas.addEventListener('pointerup', pcEndDrag, true);
    canvas.addEventListener('pointercancel', pcEndDrag, true);
    const modeSketch = document.getElementById('img_mode_sketch');
    const modeMask = document.getElementById('img_mode_mask');
    const colorWrap = document.getElementById('img_brush_color_wrap');
    const setCanvasMode = (mode) => {
        imgStudioCanvasMode = mode;
        if (modeSketch)
            modeSketch.className = mode === 'sketch' ? 'active' : '';
        if (modeMask)
            modeMask.className = mode === 'mask' ? 'active-mask' : '';
        if (colorWrap)
            colorWrap.style.opacity = mode === 'mask' ? '0.35' : '1';
        if ((mode === 'mask' || mode === 'sketch') && imgStudioPcTool !== 'mask') {
            imgStudioSetPcTool('mask', { skipModeSync: true });
        }
    };
    imgStudioSetCanvasMode = setCanvasMode;
    if (modeSketch)
        modeSketch.addEventListener('click', () => setCanvasMode('sketch'));
    if (modeMask)
        modeMask.addEventListener('click', () => setCanvasMode('mask'));
    document.querySelectorAll('[data-canvas-tool]').forEach((btn) => {
        btn.addEventListener('click', () => setActiveTool(btn.getAttribute('data-canvas-tool') || 'draw'));
    });
    const syncPairVal = (srcId, dstId, lblId, suffix) => {
        const src = document.getElementById(srcId);
        const dst = document.getElementById(dstId);
        const lbl = lblId ? document.getElementById(lblId) : null;
        if (src && lbl)
            lbl.textContent = src.value + (suffix || '');
        if (!src || !dst)
            return;
        let syncing = false;
        const sync = (from, to) => {
            if (syncing)
                return;
            syncing = true;
            if (to.value !== from.value)
                to.value = from.value;
            if (lbl)
                lbl.textContent = from.value + (suffix || '');
            syncing = false;
        };
        src.addEventListener('input', () => sync(src, dst));
        src.addEventListener('change', () => sync(src, dst));
        dst.addEventListener('input', () => sync(dst, src));
        dst.addEventListener('change', () => sync(dst, src));
    };
    syncPairVal('img_brush_size', 'img_pc_brush_size', 'img_brush_val', 'px');
    syncPairVal('img_brush_opacity', 'img_pc_brush_opac', 'img_brush_opacity_val', '%');
    syncPairVal('img_brush_hardness', 'img_pc_brush_hard', 'img_brush_hardness_val', '%');
    syncPairVal('img_wand_tolerance', 'img_pc_sel_tol', 'img_wand_tolerance_val', '');
    syncPairVal('img_brush_color', 'img_pc_color', '', '');
    // Zoom controls + C1 cursor-anchored wheel zoom & minimap recenter
    document.querySelectorAll('[data-canvas-zoom]').forEach((btn) => {
        btn.addEventListener('click', () => {
            imgStudioCanvasZoom = btn.getAttribute('data-canvas-zoom') || 'fit';
            document.querySelectorAll('[data-canvas-zoom]').forEach((b) => b.classList.toggle('active', b === btn));
            imgStudioResetViewZoom();
            imgStudioSyncCanvasDimsUI();
        });
    });
    const vpEl = document.getElementById('img_canvas_viewport');
    if (vpEl) {
        vpEl.addEventListener('wheel', (ev) => {
            if (!ev.ctrlKey && !ev.metaKey && !imgStudioSpaceHeld)
                return;
            ev.preventDefault();
            const prev = imgStudioViewZoom;
            const factor = ev.deltaY < 0 ? 1.15 : (1 / 1.15);
            const next = Math.max(0.25, Math.min(8.0, prev * factor));
            if (Math.abs(next - prev) < 1e-4)
                return;
            const vpRect = vpEl.getBoundingClientRect();
            const cx = ev.clientX - (vpRect.left + vpRect.width / 2);
            const cy = ev.clientY - (vpRect.top + vpRect.height / 2);
            const ratio = next / prev;
            imgStudioViewPanX = cx - (cx - imgStudioViewPanX) * ratio;
            imgStudioViewPanY = cy - (cy - imgStudioViewPanY) * ratio;
            imgStudioViewZoom = next;
            imgStudioApplyViewTransform();
        }, { passive: false });
    }
    const mmEl = document.getElementById('img_canvas_minimap');
    if (mmEl) {
        mmEl.addEventListener('click', (ev) => {
            const r = mmEl.getBoundingClientRect();
            const nx = (ev.clientX - r.left) / r.width - 0.5;
            const ny = (ev.clientY - r.top) / r.height - 0.5;
            const cRect = canvas.getBoundingClientRect();
            imgStudioViewPanX = -nx * cRect.width;
            imgStudioViewPanY = -ny * cRect.height;
            imgStudioApplyViewTransform();
        });
    }
    // Canvas collapse toggle (Text to Image mode)
    const canvasToggleBtn = document.getElementById('img_canvas_toggle_btn');
    if (canvasToggleBtn) {
        canvasToggleBtn.addEventListener('click', () => {
            imgStudioCanvasExpandedInTxt2Img = !imgStudioCanvasExpandedInTxt2Img;
            imgStudioSetWorkflow(imgStudioWorkflow);
        });
    }
    // Transform bar (Rotate 90 CCW/CW, Flip H/V, Crop to Target WxH)
    const transformBoth = (newW, newH, drawFn) => {
        imgStudioPushUndo();
        const bTmp = document.createElement('canvas');
        bTmp.width = canvas.width;
        bTmp.height = canvas.height;
        const bt = bTmp.getContext('2d');
        if (bt)
            bt.drawImage(canvas, 0, 0);
        const mTmp = document.createElement('canvas');
        mTmp.width = imgStudioMaskBuf.width;
        mTmp.height = imgStudioMaskBuf.height;
        const mt = mTmp.getContext('2d');
        if (mt)
            mt.drawImage(imgStudioMaskBuf, 0, 0);
        const extraSnaps = imgStudioLayers
            .filter((l) => l && !l.isBase && !l.isBaseMask && l.canvas)
            .map((l) => {
                const lTmp = document.createElement('canvas');
                lTmp.width = l.canvas.width;
                lTmp.height = l.canvas.height;
                const lt = lTmp.getContext('2d');
                if (lt)
                    lt.drawImage(l.canvas, 0, 0);
                return { layer: l, tmp: lTmp };
            });
        imgStudioResizeCanvasBuffers(newW, newH);
        const nCtx = canvas.getContext('2d');
        if (nCtx)
            drawFn(nCtx, bTmp, newW, newH);
        if (imgStudioMaskCtx) {
            imgStudioMaskCtx.clearRect(0, 0, newW, newH);
            drawFn(imgStudioMaskCtx, mTmp, newW, newH);
            imgStudioRenderMaskOverlay();
        }
        extraSnaps.forEach((es) => {
            es.layer.canvas.width = newW;
            es.layer.canvas.height = newH;
            const lCtx = es.layer.canvas.getContext('2d');
            if (lCtx) {
                lCtx.clearRect(0, 0, newW, newH);
                drawFn(lCtx, es.tmp, newW, newH);
            }
        });
        imgStudioCanvasRev++;
        if (typeof imgStudioCompositeLayersPreview === 'function')
            imgStudioCompositeLayersPreview();
        imgStudioUpdateCompareView();
    };
    const rotCcw = document.getElementById('img_tf_rot_ccw');
    if (rotCcw)
        rotCcw.addEventListener('click', () => transformBoth(canvas.height, canvas.width, (c, src, nw) => { c.save(); c.translate(0, src.width); c.rotate(-Math.PI / 2); c.drawImage(src, 0, 0); c.restore(); }));
    const rotCw = document.getElementById('img_tf_rot_cw');
    if (rotCw)
        rotCw.addEventListener('click', () => transformBoth(canvas.height, canvas.width, (c, src, nw) => { c.save(); c.translate(nw, 0); c.rotate(Math.PI / 2); c.drawImage(src, 0, 0); c.restore(); }));
    const flipH = document.getElementById('img_tf_flip_h');
    if (flipH)
        flipH.addEventListener('click', () => transformBoth(canvas.width, canvas.height, (c, src, nw) => { c.save(); c.translate(nw, 0); c.scale(-1, 1); c.drawImage(src, 0, 0); c.restore(); }));
    const flipV = document.getElementById('img_tf_flip_v');
    if (flipV)
        flipV.addEventListener('click', () => transformBoth(canvas.width, canvas.height, (c, src, _nw, nh) => { c.save(); c.translate(0, nh); c.scale(1, -1); c.drawImage(src, 0, 0); c.restore(); }));
    const cropBtn = document.getElementById('img_tf_crop_target');
    if (cropBtn)
        cropBtn.addEventListener('click', () => {
            const tw = imgStudioIntOr((document.getElementById('img_width') || {}).value, canvas.width);
            const th = imgStudioIntOr((document.getElementById('img_height') || {}).value, canvas.height);
            if (tw <= 0 || th <= 0)
                return;
            const targetAr = tw / th;
            const curAr = canvas.width / canvas.height;
            let sx = 0, sy = 0, sw = canvas.width, sh = canvas.height;
            if (curAr > targetAr) {
                sw = Math.max(16, Math.round(sh * targetAr));
                sx = Math.round((canvas.width - sw) / 2);
            }
            else if (curAr < targetAr) {
                sh = Math.max(16, Math.round(sw / targetAr));
                sy = Math.round((canvas.height - sh) / 2);
            }
            transformBoth(sw, sh, (c, src) => c.drawImage(src, sx, sy, sw, sh, 0, 0, sw, sh));
            imgStudioSetStatus('cropped canvas to ' + sw + '×' + sh, undefined, false);
        });
    const padTargetBtn = document.getElementById('img_tf_pad_target');
    if (padTargetBtn)
        padTargetBtn.addEventListener('click', () => {
            const cw = canvas.width;
            const ch = canvas.height;
            const tw = Math.max(16, imgStudioIntOr((document.getElementById('img_width') || {}).value, cw));
            const th = Math.max(16, imgStudioIntOr((document.getElementById('img_height') || {}).value, ch));
            if (cw <= 0 || ch <= 0 || tw <= 0 || th <= 0)
                return;
            const sc = Math.min(tw / cw, th / ch);
            const rw = Math.max(1, Math.min(tw, Math.round(cw * sc)));
            const rh = Math.max(1, Math.min(th, Math.round(ch * sc)));
            const ox = Math.round((tw - rw) / 2);
            const oy = Math.round((th - rh) / 2);
            transformBoth(tw, th, (c, src) => {
                c.clearRect(0, 0, tw, th);
                c.drawImage(src, 0, 0, src.width, src.height, ox, oy, rw, rh);
            });
            const nCtx = canvas.getContext('2d');
            if (nCtx) {
                const px = nCtx.getImageData(0, 0, tw, th).data;
                let hasAlpha = false;
                for (let i = 3; i < px.length; i += 4) {
                    if (px[i] < 245) {
                        hasAlpha = true;
                        break;
                    }
                }
                if (hasAlpha) {
                    imgStudioSourceAlphaMask = new Uint8Array(tw * th);
                    imgStudioSourceAlphaW = tw;
                    imgStudioSourceAlphaH = th;
                    for (let i = 0; i < tw * th; i++) {
                        imgStudioSourceAlphaMask[i] = px[i * 4 + 3] < 245 ? 255 : 0;
                    }
                }
                else {
                    imgStudioSourceAlphaMask = null;
                    imgStudioSourceAlphaW = 0;
                    imgStudioSourceAlphaH = 0;
                }
            }
            imgStudioSetStatus('padded canvas to ' + tw + '×' + th + ' (transparent margins)', undefined, false);
        });
    // Outpaint / Expand Canvas (edge-mirror fill + auto-paint border mask)
    const outpaintBtn = document.getElementById('img_outpaint_apply_btn');
    if (outpaintBtn)
        outpaintBtn.addEventListener('click', () => {
            const padT = Math.max(0, Math.min(512, imgStudioIntOr((document.getElementById('img_outpaint_top') || {}).value, 0)));
            const padB = Math.max(0, Math.min(512, imgStudioIntOr((document.getElementById('img_outpaint_bottom') || {}).value, 0)));
            const padL = Math.max(0, Math.min(512, imgStudioIntOr((document.getElementById('img_outpaint_left') || {}).value, 0)));
            const padR = Math.max(0, Math.min(512, imgStudioIntOr((document.getElementById('img_outpaint_right') || {}).value, 0)));
            if (padT + padB + padL + padR <= 0)
                return;
            imgStudioPushUndo();
            const ow = canvas.width;
            const oh = canvas.height;
            const nw = ow + padL + padR;
            const nh = oh + padT + padB;
            const bTmp = document.createElement('canvas');
            bTmp.width = ow;
            bTmp.height = oh;
            bTmp.getContext('2d').drawImage(canvas, 0, 0);
            const mTmp = document.createElement('canvas');
            mTmp.width = ow;
            mTmp.height = oh;
            mTmp.getContext('2d').drawImage(imgStudioMaskBuf, 0, 0);
            imgStudioResizeCanvasBuffers(nw, nh, null, { x: padL, y: padT });
            const wEl = document.getElementById('img_width');
            const hEl = document.getElementById('img_height');
            if (wEl)
                wEl.value = String(nw);
            if (hEl)
                hEl.value = String(nh);
            if (typeof imgStudioSyncArPills === 'function')
                imgStudioSyncArPills();
            const nc = canvas.getContext('2d');
            if (nc) {
                nc.fillStyle = '#ffffff';
                nc.fillRect(0, 0, nw, nh);
                // Center original
                nc.drawImage(bTmp, padL, padT);
                // Edge-mirror strips (top, bottom, left, right)
                if (padT > 0) {
                    nc.save();
                    nc.translate(padL, padT);
                    nc.scale(1, -1);
                    nc.drawImage(bTmp, 0, 0, ow, Math.min(oh, padT), 0, 0, ow, padT);
                    nc.restore();
                }
                if (padB > 0) {
                    nc.save();
                    nc.translate(padL, padT + oh);
                    nc.scale(1, -1);
                    nc.drawImage(bTmp, 0, Math.max(0, oh - padB), ow, Math.min(oh, padB), 0, -padB, ow, padB);
                    nc.restore();
                }
                if (padL > 0) {
                    nc.save();
                    nc.translate(padL, padT);
                    nc.scale(-1, 1);
                    nc.drawImage(bTmp, 0, 0, Math.min(ow, padL), oh, 0, 0, padL, oh);
                    nc.restore();
                }
                if (padR > 0) {
                    nc.save();
                    nc.translate(padL + ow, padT);
                    nc.scale(-1, 1);
                    nc.drawImage(bTmp, Math.max(0, ow - padR), 0, Math.min(ow, padR), oh, -padR, 0, padR, oh);
                    nc.restore();
                }
                // Fill corners by clamping nearest mirrored edge
                if (padT > 0 && padL > 0)
                    nc.drawImage(bTmp, 0, 0, 1, 1, 0, 0, padL, padT);
                if (padT > 0 && padR > 0)
                    nc.drawImage(bTmp, ow - 1, 0, 1, 1, padL + ow, 0, padR, padT);
                if (padB > 0 && padL > 0)
                    nc.drawImage(bTmp, 0, oh - 1, 1, 1, 0, padT + oh, padL, padB);
                if (padB > 0 && padR > 0)
                    nc.drawImage(bTmp, ow - 1, oh - 1, 1, 1, padL + ow, padT + oh, padR, padB);
            }
            if (imgStudioMaskCtx) {
                imgStudioMaskCtx.clearRect(0, 0, nw, nh);
                imgStudioMaskCtx.fillStyle = '#ff0000';
                if (padT > 0)
                    imgStudioMaskCtx.fillRect(0, 0, nw, padT);
                if (padB > 0)
                    imgStudioMaskCtx.fillRect(0, padT + oh, nw, padB);
                if (padL > 0)
                    imgStudioMaskCtx.fillRect(0, padT, padL, oh);
                if (padR > 0)
                    imgStudioMaskCtx.fillRect(padL + ow, padT, padR, oh);
                imgStudioMaskCtx.drawImage(mTmp, padL, padT);
            }
            imgStudioOutpaintApplied = true;
            imgStudioAutoMaskApplied = false;
            if (!imgStudioUserEditedStrength) {
                const st = document.getElementById('img_edit_strength');
                if (st) {
                    st.value = '0.95';
                    imgStudioSyncSliderPair('img_strength_range', 'img_edit_strength', true);
                }
            }
            if (!imgStudioUserEditedFeather) {
                const mf = document.getElementById('img_mask_feather');
                const mfv = document.getElementById('img_mask_feather_val');
                if (mf)
                    mf.value = '12';
                if (mfv)
                    mfv.textContent = '12px';
            }
            imgStudioRenderMaskOverlay();
            setCanvasMode('mask');
            imgStudioUpdateCompareView();
            imgStudioSetStatus('outpaint canvas ' + nw + '×' + nh + ' (border masked)', undefined, false);
        });
    // Color & Tone Adjustments (non-destructive CSS preview + Apply / Reset)
    const toneIds = ['img_tone_brightness', 'img_tone_contrast', 'img_tone_saturation', 'img_tone_hue', 'img_tone_blur', 'img_tone_sharpen', 'img_tone_invert', 'img_tone_grayscale'];
    const buildToneFilter = () => {
        const b = imgStudioNumOr((document.getElementById('img_tone_brightness') || {}).value, 100);
        const c = imgStudioNumOr((document.getElementById('img_tone_contrast') || {}).value, 100);
        const s = imgStudioNumOr((document.getElementById('img_tone_saturation') || {}).value, 100);
        const h = imgStudioNumOr((document.getElementById('img_tone_hue') || {}).value, 0);
        const bl = imgStudioNumOr((document.getElementById('img_tone_blur') || {}).value, 0);
        const inv = !!(document.getElementById('img_tone_invert') || {}).checked;
        const gs = !!(document.getElementById('img_tone_grayscale') || {}).checked;
        const parts = [];
        if (b !== 100)
            parts.push('brightness(' + b + '%)');
        if (c !== 100)
            parts.push('contrast(' + c + '%)');
        if (s !== 100)
            parts.push('saturate(' + s + '%)');
        if (h !== 0)
            parts.push('hue-rotate(' + h + 'deg)');
        if (bl > 0)
            parts.push('blur(' + bl + 'px)');
        if (inv)
            parts.push('invert(100%)');
        if (gs)
            parts.push('grayscale(100%)');
        return parts.length > 0 ? parts.join(' ') : 'none';
    };
    const syncTonePreview = () => {
        const mapVal = [
            ['img_tone_brightness', 'img_tone_brightness_val', '%'],
            ['img_tone_contrast', 'img_tone_contrast_val', '%'],
            ['img_tone_saturation', 'img_tone_saturation_val', '%'],
            ['img_tone_hue', 'img_tone_hue_val', '°'],
            ['img_tone_blur', 'img_tone_blur_val', 'px'],
            ['img_tone_sharpen', 'img_tone_sharpen_val', '%'],
        ];
        mapVal.forEach(([id, vid, unit]) => {
            const el = document.getElementById(id);
            const vEl = document.getElementById(vid);
            if (el && vEl)
                vEl.textContent = el.value + unit;
        });
        canvas.style.filter = buildToneFilter();
    };
    const resetTone = () => {
        const set = (id, v) => { const el = document.getElementById(id); if (el)
            el.value = String(v); };
        set('img_tone_brightness', 100);
        set('img_tone_contrast', 100);
        set('img_tone_saturation', 100);
        set('img_tone_hue', 0);
        set('img_tone_blur', 0);
        set('img_tone_sharpen', 0);
        ['img_tone_invert', 'img_tone_grayscale'].forEach((id) => { const el = document.getElementById(id); if (el)
            el.checked = false; });
        syncTonePreview();
    };
    toneIds.forEach((id) => {
        const el = document.getElementById(id);
        if (el)
            el.addEventListener(el.type === 'checkbox' ? 'change' : 'input', syncTonePreview);
    });
    const toneResetBtn = document.getElementById('img_tone_reset_btn');
    if (toneResetBtn)
        toneResetBtn.addEventListener('click', resetTone);
    const toneApplyBtn = document.getElementById('img_tone_apply_btn');
    if (toneApplyBtn)
        toneApplyBtn.addEventListener('click', () => {
            if (!ctx)
                return;
            imgStudioPushUndo();
            const fStr = buildToneFilter();
            const sharpPct = imgStudioNumOr((document.getElementById('img_tone_sharpen') || {}).value, 0);
            const tmp = document.createElement('canvas');
            tmp.width = canvas.width;
            tmp.height = canvas.height;
            const tc = tmp.getContext('2d');
            if (tc) {
                tc.filter = fStr;
                tc.drawImage(canvas, 0, 0);
                ctx.filter = 'none';
                ctx.clearRect(0, 0, canvas.width, canvas.height);
                ctx.drawImage(tmp, 0, 0);
            }
            if (sharpPct > 0) {
                const a = Math.min(1, sharpPct / 100) * 0.8;
                const w = canvas.width;
                const h = canvas.height;
                const src = ctx.getImageData(0, 0, w, h);
                const sd = src.data;
                const dst = ctx.createImageData(w, h);
                const dd = dst.data;
                for (let y = 0; y < h; y++) {
                    for (let x = 0; x < w; x++) {
                        const i = (y * w + x) * 4;
                        if (x === 0 || y === 0 || x === w - 1 || y === h - 1) {
                            dd[i] = sd[i];
                            dd[i + 1] = sd[i + 1];
                            dd[i + 2] = sd[i + 2];
                            dd[i + 3] = sd[i + 3];
                            continue;
                        }
                        for (let c = 0; c < 3; c++) {
                            const center = sd[i + c];
                            const lap = center * (1 + 4 * a) - a * (sd[i - 4 + c] + sd[i + 4 + c] + sd[i - w * 4 + c] + sd[i + w * 4 + c]);
                            dd[i + c] = Math.max(0, Math.min(255, Math.round(lap)));
                        }
                        dd[i + 3] = sd[i + 3];
                    }
                }
                ctx.putImageData(dst, 0, 0);
            }
            resetTone();
            imgStudioUpdateCompareView();
            imgStudioSetStatus('tone adjustments applied', undefined, false);
        });
    // Full Mask / Inpaint Controls
    const mPaintBtn = document.getElementById('img_mask_paint_btn');
    if (mPaintBtn)
        mPaintBtn.addEventListener('click', () => { setCanvasMode('mask'); setActiveTool('draw'); });
    const mEraseBtn = document.getElementById('img_mask_erase_btn');
    if (mEraseBtn)
        mEraseBtn.addEventListener('click', () => { setCanvasMode('mask'); setActiveTool('erase'); });
    const mInvertBtn = document.getElementById('img_mask_invert_btn');
    if (mInvertBtn)
        mInvertBtn.addEventListener('click', () => {
            if (!imgStudioMaskBuf || !imgStudioMaskCtx)
                return;
            imgStudioPushUndo();
            const w = imgStudioMaskBuf.width;
            const h = imgStudioMaskBuf.height;
            const imd = imgStudioMaskCtx.getImageData(0, 0, w, h);
            const d = imd.data;
            for (let i = 0; i < d.length; i += 4) {
                if (d[i + 3] > 8) {
                    d[i + 3] = 0;
                }
                else {
                    d[i] = 255;
                    d[i + 1] = 0;
                    d[i + 2] = 0;
                    d[i + 3] = 255;
                }
            }
            imgStudioMaskCtx.putImageData(imd, 0, 0);
            imgStudioAutoMaskApplied = false;
            imgStudioMaskDirty = true;
            imgStudioRenderMaskOverlay();
        });
    const mGrowBtn = document.getElementById('img_mask_grow_btn');
    if (mGrowBtn)
        mGrowBtn.addEventListener('click', () => morphMask(8, true));
    const mShrinkBtn = document.getElementById('img_mask_shrink_btn');
    if (mShrinkBtn)
        mShrinkBtn.addEventListener('click', () => morphMask(8, false));
    const mFillBtn = document.getElementById('img_mask_fill_btn');
    if (mFillBtn)
        mFillBtn.addEventListener('click', () => {
            if (!imgStudioMaskBuf || !imgStudioMaskCtx)
                return;
            imgStudioPushUndo();
            imgStudioMaskCtx.fillStyle = '#ff0000';
            imgStudioMaskCtx.fillRect(0, 0, imgStudioMaskBuf.width, imgStudioMaskBuf.height);
            imgStudioAutoMaskApplied = false;
            imgStudioMaskDirty = true;
            imgStudioRenderMaskOverlay();
        });
    const mClearBtn = document.getElementById('img_mask_clear_btn');
    if (mClearBtn)
        mClearBtn.addEventListener('click', () => {
            if (!imgStudioMaskBuf || !imgStudioMaskCtx)
                return;
            imgStudioPushUndo();
            imgStudioMaskCtx.clearRect(0, 0, imgStudioMaskBuf.width, imgStudioMaskBuf.height);
            imgStudioOutpaintApplied = false;
            imgStudioAutoMaskApplied = false;
            imgStudioMaskDirty = true;
            imgStudioRenderMaskOverlay();
        });
    const mAlphaBtn = document.getElementById('img_mask_alpha_btn');
    if (mAlphaBtn)
        mAlphaBtn.addEventListener('click', () => {
            if (!imgStudioMaskBuf || !imgStudioMaskCtx)
                return;
            if (!imgStudioSourceAlphaMask || imgStudioSourceAlphaW !== imgStudioMaskBuf.width || imgStudioSourceAlphaH !== imgStudioMaskBuf.height) {
                imgStudioSetStatus('no transparent pixels detected in loaded image', undefined, false);
                return;
            }
            imgStudioPushUndo();
            const w = imgStudioMaskBuf.width;
            const h = imgStudioMaskBuf.height;
            const imd = imgStudioMaskCtx.createImageData(w, h);
            const d = imd.data;
            let count = 0;
            for (let i = 0; i < w * h; i++) {
                if (imgStudioSourceAlphaMask[i] > 0) {
                    const p = i * 4;
                    d[p] = 255;
                    d[p + 1] = 0;
                    d[p + 2] = 0;
                    d[p + 3] = 255;
                    count++;
                }
            }
            imgStudioMaskCtx.putImageData(imd, 0, 0);
            imgStudioAutoMaskApplied = false;
            imgStudioMaskDirty = true;
            setCanvasMode('mask');
            imgStudioRenderMaskOverlay();
            imgStudioSetStatus('auto-masked ' + count + ' transparent pixels', undefined, false);
        });
    const mFeather = document.getElementById('img_mask_feather');
    const mFeatherVal = document.getElementById('img_mask_feather_val');
    if (mFeather && mFeatherVal) {
        mFeather.addEventListener('input', () => {
            imgStudioUserEditedFeather = true;
            mFeatherVal.textContent = mFeather.value + 'px';
            imgStudioRenderMaskOverlay();
        });
    }
    const mExpand = document.getElementById('img_mask_expand');
    const mExpandVal = document.getElementById('img_mask_expand_val');
    if (mExpand && mExpandVal) {
        mExpand.addEventListener('input', () => {
            mExpandVal.textContent = mExpand.value + 'px';
            imgStudioRenderMaskOverlay();
        });
    }
    const mOpacity = document.getElementById('img_mask_opacity');
    const mOpacityVal = document.getElementById('img_mask_opacity_val');
    if (mOpacity && mOpacityVal) {
        mOpacity.addEventListener('input', () => {
            imgStudioMaskOpacity = Math.max(0.2, Math.min(0.9, (parseInt(mOpacity.value, 10) || 55) / 100));
            mOpacityVal.textContent = mOpacity.value + '%';
            imgStudioRenderMaskOverlay();
        });
    }
    ['img_canvas_undo', 'img_undo_btn'].forEach((id) => {
        const b = document.getElementById(id);
        if (b)
            b.addEventListener('click', () => { imgStudioPerformUndo(); });
    });
    ['img_canvas_redo', 'img_redo_btn'].forEach((id) => {
        const b = document.getElementById(id);
        if (b)
            b.addEventListener('click', () => { imgStudioPerformRedo(); });
    });
    const clrBtn = document.getElementById('img_canvas_clear');
    if (clrBtn) {
        clrBtn.addEventListener('click', () => {
            imgStudioPushUndo();
            const activeL = imgStudioActiveLayer();
            if (activeL && !activeL.isBase && !activeL.isBaseMask && activeL.canvas) {
                const lc = activeL.canvas.getContext('2d');
                if (lc)
                    lc.clearRect(0, 0, activeL.canvas.width, activeL.canvas.height);
                if (activeL.type === 'mask') {
                    imgStudioAutoMaskApplied = false;
                    imgStudioOutpaintApplied = false;
                    imgStudioMaskDirty = true;
                    imgStudioRenderMaskOverlay();
                }
                else {
                    imgStudioCanvasRev++;
                    imgStudioCompositeLayersPreview();
                }
            }
            else if (imgStudioCanvasMode === 'mask') {
                if (imgStudioMaskCtx) {
                    imgStudioMaskCtx.clearRect(0, 0, imgStudioMaskBuf.width, imgStudioMaskBuf.height);
                    imgStudioAutoMaskApplied = false;
                    imgStudioOutpaintApplied = false;
                    imgStudioMaskDirty = true;
                    imgStudioRenderMaskOverlay();
                }
            }
            else if (ctx) {
                ctx.fillStyle = '#ffffff';
                ctx.fillRect(0, 0, canvas.width, canvas.height);
                imgStudioManualEditRev++;
                imgStudioCanvasRev++;
                imgStudioCompositeLayersPreview();
            }
        });
    }
    const up = document.getElementById('img_file_upload');
    if (up) {
        up.addEventListener('change', () => {
            const f = up.files && up.files[0];
            if (f) {
                imgStudioReadImageFileAsDataUrl(f, (dataUrl) => {
                    imgStudioLoadDataUrlOntoCanvas(dataUrl);
                    up.value = '';
                });
            }
        });
    }
    const stage = document.getElementById('img_canvas_stage');
    if (stage) {
        stage.addEventListener('dragover', (ev) => {
            ev.preventDefault();
            stage.classList.add('drag-over');
        });
        stage.addEventListener('dragleave', () => stage.classList.remove('drag-over'));
        stage.addEventListener('drop', (ev) => {
            ev.preventDefault();
            stage.classList.remove('drag-over');
            const f = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];
            if (f)
                imgStudioReadImageFileAsDataUrl(f, imgStudioLoadDataUrlOntoCanvas);
        });
    }
    const outFrameDrop = document.getElementById('img_out_frame');
    if (outFrameDrop) {
        outFrameDrop.addEventListener('dragover', (ev) => {
            if (ev.dataTransfer && ev.dataTransfer.types && Array.from(ev.dataTransfer.types).includes('Files')) {
                ev.preventDefault();
                outFrameDrop.classList.add('drag-over');
            }
        });
        outFrameDrop.addEventListener('dragleave', () => outFrameDrop.classList.remove('drag-over'));
        outFrameDrop.addEventListener('drop', (ev) => {
            const f = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];
            outFrameDrop.classList.remove('drag-over');
            if (f && (!f.type || imgStudioIsAllowedMime(f.type))) {
                ev.preventDefault();
                imgStudioReadImageFileAsDataUrl(f, imgStudioLoadDataUrlOntoCanvas);
            }
        });
    }
    document.addEventListener('paste', (ev) => {
        if (ev.target && ev.target.closest && ev.target.closest('#img_agent_panel'))
            return;
        const tab = document.getElementById('tab-image');
        if (!tab || !tab.classList.contains('active'))
            return;
        const items = ev.clipboardData && ev.clipboardData.items;
        if (!items)
            return;
        for (let i = 0; i < items.length; i++) {
            const it = items[i];
            if (it.type && imgStudioIsAllowedMime(it.type)) {
                const f = it.getAsFile();
                if (f) {
                    ev.preventDefault();
                    imgStudioReadImageFileAsDataUrl(f, imgStudioLoadDataUrlOntoCanvas);
                    imgStudioSetStatus('pasted image to canvas', undefined, false);
                    return;
                }
            }
        }
    });
    const pasteBtn = document.getElementById('img_canvas_paste_btn');
    if (pasteBtn) {
        pasteBtn.addEventListener('click', async () => {
            if (!navigator.clipboard || typeof navigator.clipboard.read !== 'function') {
                imgStudioSetStatus('use Ctrl+V to paste image', undefined, false);
                return;
            }
            try {
                const items = await navigator.clipboard.read();
                for (const item of items) {
                    const imgType = item.types.find((t) => imgStudioIsAllowedMime(t));
                    if (imgType) {
                        const blob = await item.getType(imgType);
                        imgStudioReadImageFileAsDataUrl(blob, imgStudioLoadDataUrlOntoCanvas);
                        imgStudioSetStatus('pasted image to canvas', undefined, false);
                        return;
                    }
                }
                imgStudioSetStatus('no image in clipboard', undefined, false);
            }
            catch (_e) {
                imgStudioSetStatus('use Ctrl+V to paste image', undefined, false);
            }
        });
    }
    const useOutCanvasBtn = document.getElementById('img_canvas_use_out_btn');
    if (useOutCanvasBtn) {
        useOutCanvasBtn.addEventListener('click', () => {
            if (imgStudioLastOutputUri)
                imgStudioLoadDataUrlOntoCanvas(imgStudioLastOutputUri);
        });
    }
    // Synced range + numeric inputs
    const bindPair = (rangeId, numId, onUser) => {
        const r = document.getElementById(rangeId);
        const n = document.getElementById(numId);
        if (!r || !n)
            return;
        r.addEventListener('input', () => {
            n.value = r.value;
            if (onUser)
                onUser();
        });
        n.addEventListener('input', () => {
            imgStudioSyncSliderPair(rangeId, numId, true);
            if (onUser)
                onUser();
        });
    };
    bindPair('img_steps_range', 'img_steps', () => { imgStudioUserEditedSteps = true; imgStudioUpdateGenSettingsSummary(); });
    bindPair('img_cfg_range', 'img_cfg', () => { imgStudioUserEditedCfg = true; imgStudioUpdateDimsAndTips(); });
    bindPair('img_strength_range', 'img_edit_strength', () => { imgStudioUserEditedStrength = true; imgStudioUpdateInpaintModeBadge(); });
    bindPair('img_stage_denoise_range', 'img_stage_denoise');
    const stageScaleEl = document.getElementById('img_stage_scale');
    if (stageScaleEl)
        stageScaleEl.addEventListener('input', imgStudioUpdateStageTargetRes);
    // Track explicit user edits on clip_skip and guidance_mode so AI Edit plans never clobber them.
    const clipSkipEl = document.getElementById('img_clip_skip');
    if (clipSkipEl) {
        clipSkipEl.addEventListener('input', () => { imgStudioUserEditedClipSkip = true; });
        clipSkipEl.addEventListener('change', () => { imgStudioUserEditedClipSkip = true; });
    }
    const guidanceModeEl = document.getElementById('img_guidance_mode');
    if (guidanceModeEl) {
        guidanceModeEl.addEventListener('change', () => { imgStudioUserEditedGuidanceMode = true; });
    }
    // Workflow Sub-Tabs
    document.querySelectorAll('.img-studio-wf-tab').forEach((btn) => {
        btn.addEventListener('click', () => imgStudioSetWorkflow(btn.getAttribute('data-img-workflow') || 'txt2img'));
    });
    // Sampler <-> Scheduler Coupling
    const samplerSel = document.getElementById('img_sampler');
    const schedSel = document.getElementById('img_scheduler');
    if (samplerSel && schedSel) {
        samplerSel.addEventListener('change', () => {
            imgStudioUserEditedSampler = true;
            const info = imgStudioActiveModelInfo();
            const rec = imgStudioRecommendedForModel(info.name, info.rawArch || info.arch);
            const valid = rec.valid_schedulers || [];
            if (!imgStudioUserEditedScheduler) {
                if (samplerSel.value === 'ddim' && valid.includes('ddim')) {
                    schedSel.value = 'ddim';
                }
                else if (['dpmpp_2m', 'dpmpp_2m_sde', 'unipc'].includes(samplerSel.value) && (info.arch === 'sd15' || info.arch === 'sdxl') && valid.includes('karras')) {
                    schedSel.value = 'karras';
                }
            }
            imgStudioUpdateGenSettingsSummary();
        });
        schedSel.addEventListener('change', () => { imgStudioUserEditedScheduler = true; });
    }
    else if (samplerSel) {
        samplerSel.addEventListener('change', () => { imgStudioUserEditedSampler = true; });
    }
    else if (schedSel) {
        schedSel.addEventListener('change', () => { imgStudioUserEditedScheduler = true; });
    }
    // Style preset chips
    document.querySelectorAll('[data-style-chip]').forEach((btn) => {
        btn.addEventListener('click', () => {
            const snippet = btn.getAttribute('data-style-chip') || '';
            const ta = document.getElementById('img_prompt');
            if (!ta || !snippet)
                return;
            if (!ta.value.toLowerCase().includes(snippet.toLowerCase())) {
                ta.value = ta.value.trim() ? (ta.value.trim().replace(/,+$/, '') + ', ' + snippet) : snippet;
                imgStudioRefreshPromptMeta();
                ta.focus();
            }
        });
    });
    // Prompt Assist Bar
    const wireAssist = (id, fn) => { const el = document.getElementById(id); if (el)
        el.addEventListener('click', fn); };
    wireAssist('img_assist_enhance_btn', () => imgStudioRunPromptAssist('enhance'));
    wireAssist('img_assist_neg_btn', () => imgStudioRunPromptAssist('negative'));
    wireAssist('img_assist_vars_btn', () => imgStudioRunPromptAssist('variations'));
    wireAssist('img_assist_desc_canvas_btn', () => imgStudioRunPromptAssist('describe', 'canvas'));
    wireAssist('img_assist_desc_out_btn', () => imgStudioRunPromptAssist('describe', 'output'));
    wireAssist('img_assist_plan_btn', () => imgStudioRunPromptAssist('plan_edit', imgStudioLastOutputUri ? 'output' : 'canvas'));
    wireAssist('img_ai_edit_plan_only_btn', imgStudioPlanAiEditWorkflowOnly);
    wireAssist('img_agent_chat_run_btn', () => { imgStudioAgentRun({}); });
    wireAssist('img_agent_send_btn', () => { imgStudioAgentRun({}); });
    wireAssist('img_agent_stop_btn', imgStudioAgentStopRun);
    wireAssist('img_agent_new_chat_btn', () => {
        imgStudioAgentClearLocalUi(true);
        const compEl = document.getElementById('img_agent_composer_input');
        if (compEl) {
            compEl.value = '';
            imgStudioAgentResizeComposer();
            compEl.focus();
        }
    });
    const toggleAgentExpand = () => {
        const tab = document.getElementById('tab-image');
        const nextExp = !(tab && tab.classList.contains('img-agent-expanded'));
        imgStudioAgentSetExpanded(nextExp);
    };
    wireAssist('img_agent_expand_btn', toggleAgentExpand);
    wireAssist('img_agent_layout_toggle_btn', toggleAgentExpand);
    wireAssist('img_agent_show_btn', () => { imgStudioAgentShowPanel(true); });
    wireAssist('img_rail_tab_agent', () => { imgStudioSetRailTab('agent'); });
    wireAssist('img_rail_tab_controls', () => { imgStudioSetRailTab('controls'); });
    imgStudioSetRailTab('agent');
    const agentComposerEl = document.getElementById('img_agent_composer_input');
    if (agentComposerEl) {
        agentComposerEl.addEventListener('input', imgStudioAgentResizeComposer);
        agentComposerEl.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                if (imgStudioAgentState.running) {
                    imgStudioAgentSetStatus('Agent running — wait or click Stop before sending', false);
                    return;
                }
                imgStudioAgentRun({});
            }
        });
        agentComposerEl.addEventListener('paste', (ev) => {
            const items = ev.clipboardData && ev.clipboardData.items;
            if (!items)
                return;
            const imgFiles = [];
            for (let i = 0; i < items.length; i++) {
                const it = items[i];
                if (it && it.kind === 'file') {
                    const f = it.getAsFile();
                    if (f && (imgStudioIsAllowedMime(f.type) || (!f.type && /\.bmp$/i.test(String(f.name || '')))))
                        imgFiles.push(f);
                }
            }
            if (imgFiles.length > 0) {
                ev.preventDefault();
                ev.stopPropagation();
                imgStudioAgentAddAttachments(imgFiles);
            }
        });
    }
    const agentSkillsPanel = document.getElementById('img_agent_skills_panel');
    const agentSkillsRefreshBtn = document.getElementById('img_agent_skills_refresh_btn');
    if (agentSkillsRefreshBtn) {
        agentSkillsRefreshBtn.addEventListener('click', (ev) => {
            ev.preventDefault();
            ev.stopPropagation();
            imgStudioAgentFetchSkills();
        });
    }
    wireAssist('img_skill_save_btn', imgStudioAgentSaveSkillFromForm);
    wireAssist('img_skill_clear_btn', imgStudioAgentClearSkillForm);
    if (agentSkillsPanel) {
        agentSkillsPanel.addEventListener('toggle', () => {
            if (agentSkillsPanel.open && !imgStudioAgentSkillsCache.loaded)
                imgStudioAgentFetchSkills();
        });
    }
    imgStudioAgentRenderSkillsList();
    const agentAttachBtn = document.getElementById('img_agent_attach_btn');
    const agentRefFileInp = document.getElementById('img_agent_ref_file');
    if (agentAttachBtn && agentRefFileInp) {
        agentAttachBtn.addEventListener('click', () => agentRefFileInp.click());
        agentRefFileInp.addEventListener('change', () => {
            if (agentRefFileInp.files && agentRefFileInp.files.length > 0)
                imgStudioAgentAddAttachments(agentRefFileInp.files);
            agentRefFileInp.value = '';
        });
    }
    const agentPanelDrop = document.getElementById('img_agent_panel');
    if (agentPanelDrop) {
        const composerBox = agentPanelDrop.querySelector('.img-agent-composer');
        const setDragOver = (on) => {
            if (composerBox)
                composerBox.classList.toggle('drag-over', !!on);
            else
                agentPanelDrop.classList.toggle('drag-over', !!on);
        };
        agentPanelDrop.addEventListener('dragover', (ev) => {
            if (ev.dataTransfer && ev.dataTransfer.types && Array.from(ev.dataTransfer.types).includes('Files')) {
                ev.preventDefault();
                setDragOver(true);
            }
        });
        agentPanelDrop.addEventListener('dragleave', (ev) => {
            if (!ev.relatedTarget || !agentPanelDrop.contains(ev.relatedTarget))
                setDragOver(false);
        });
        agentPanelDrop.addEventListener('drop', (ev) => {
            const files = ev.dataTransfer && ev.dataTransfer.files ? Array.from(ev.dataTransfer.files) : [];
            setDragOver(false);
            if (files.length > 0) {
                ev.preventDefault();
                ev.stopPropagation();
                imgStudioAgentAddAttachments(files);
            }
        });
    }
    wireAssist('img_agent_revert_all_btn', () => { imgStudioAgentCommit('revert', '', null); });
    wireAssist('img_agent_hide_btn', () => { imgStudioAgentShowPanel(false); });
    wireAssist('img_agent_preview_close_btn', imgStudioAgentClosePreview);
    const agentPreviewOverlay = document.getElementById('img_agent_preview_overlay');
    if (agentPreviewOverlay) {
        agentPreviewOverlay.addEventListener('click', (e) => {
            if (e.target === agentPreviewOverlay)
                imgStudioAgentClosePreview();
        });
    }
    wireAssist('img_ai_edit_run_btn', imgStudioRunAutoAiEdit);
    const addRefBtn = document.getElementById('img_ai_edit_add_ref_btn');
    const refFileInp = document.getElementById('img_ai_edit_ref_file');
    if (addRefBtn && refFileInp) {
        addRefBtn.addEventListener('click', () => refFileInp.click());
        refFileInp.addEventListener('change', () => {
            if (refFileInp.files && refFileInp.files.length > 0)
                imgStudioAddExtraRefFiles(refFileInp.files);
            refFileInp.value = '';
        });
    }
    wireAssist('img_ai_edit_clear_btn', () => { imgStudioClearAiEdits({ restoreOriginal: true }); });
    wireAssist('img_ai_edit_restore_orig_btn', () => { imgStudioClearAiEdits({ restoreOriginal: true, keepChat: true }); });
    wireAssist('img_ai_edit_chat_reset_btn', () => {
        imgStudioResetAiEditChat();
        const inputEl = document.getElementById('img_ai_edit_input');
        if (inputEl)
            inputEl.value = '';
        const statusEl = document.getElementById('img_ai_edit_status');
        if (statusEl) {
            statusEl.textContent = '';
            statusEl.style.color = '';
        }
        if (inputEl)
            inputEl.focus();
    });
    const aiEditInputEl = document.getElementById('img_ai_edit_input');
    if (aiEditInputEl) {
        aiEditInputEl.addEventListener('keydown', (e) => {
            if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
                e.preventDefault();
                imgStudioRunAutoAiEdit();
            }
        });
    }
    wireAssist('img_assist_apply_plan_btn', imgStudioApplyEditPlan);
    wireAssist('img_assist_dismiss_plan_btn', () => {
        const card = document.getElementById('img_assist_plan_card');
        if (card)
            card.classList.remove('visible');
    });
    wireAssist('img_assist_undo_btn', () => {
        const ta = document.getElementById('img_prompt');
        if (ta && imgStudioAssistPrevPrompt) {
            ta.value = imgStudioAssistPrevPrompt;
            imgStudioAssistPrevPrompt = '';
            imgStudioRefreshPromptMeta();
            const uBtn = document.getElementById('img_assist_undo_btn');
            if (uBtn)
                uBtn.style.display = 'none';
        }
    });
    // Match Canvas Size button
    const matchCanvasBtn = document.getElementById('img_match_canvas_btn');
    if (matchCanvasBtn)
        matchCanvasBtn.addEventListener('click', imgStudioMatchCanvasSize);
    // Aspect ratio pills & dimension swap
    document.querySelectorAll('#img_ar_pills [data-ar]').forEach((btn) => {
        btn.addEventListener('click', () => {
            const ar = btn.getAttribute('data-ar');
            const info = imgStudioActiveModelInfo();
            const d = imgStudioArDims(ar, info.arch);
            const wEl = document.getElementById('img_width');
            const hEl = document.getElementById('img_height');
            if (wEl)
                wEl.value = String(d.width);
            if (hEl)
                hEl.value = String(d.height);
            imgStudioUserEditedDims = true;
            imgStudioSyncArPills();
        });
    });
    const wInput = document.getElementById('img_width');
    const hInput = document.getElementById('img_height');
    const onDimEdited = () => {
        imgStudioUserEditedDims = true;
        imgStudioSyncArPills();
    };
    if (wInput) {
        wInput.addEventListener('input', onDimEdited);
        wInput.addEventListener('change', onDimEdited);
    }
    if (hInput) {
        hInput.addEventListener('input', onDimEdited);
        hInput.addEventListener('change', onDimEdited);
    }
    const swapBtn = document.getElementById('img_swap_dims_btn');
    if (swapBtn && wInput && hInput) {
        swapBtn.addEventListener('click', () => {
            const tmp = wInput.value;
            wInput.value = hInput.value;
            hInput.value = tmp;
            imgStudioUserEditedDims = true;
            imgStudioSyncArPills();
        });
    }
    // Seed buttons
    const seedLockBtn = document.getElementById('img_seed_lock_toggle');
    const syncSeedLockUI = () => {
        if (!seedLockBtn)
            return;
        seedLockBtn.classList.toggle('active', imgStudioSeedLocked);
        seedLockBtn.setAttribute('aria-pressed', imgStudioSeedLocked ? 'true' : 'false');
        seedLockBtn.textContent = imgStudioSeedLocked ? '\uD83D\uDD12' : '\uD83D\uDD13';
        seedLockBtn.title = imgStudioSeedLocked
            ? 'Seed locked (click to unlock)'
            : 'Lock current seed across edits and regenerations';
    };
    if (seedLockBtn) {
        syncSeedLockUI();
        seedLockBtn.addEventListener('click', () => {
            imgStudioSeedLocked = !imgStudioSeedLocked;
            if (imgStudioSeedLocked) {
                const s = document.getElementById('img_seed');
                if (s) {
                    const cur = imgStudioIntOr(s.value, -1);
                    if (cur < 0) {
                        const pin = (imgStudioLastSeed !== null && imgStudioLastSeed >= 0)
                            ? imgStudioLastSeed
                            : Math.floor(Math.random() * 2147483000);
                        s.value = String(pin);
                    }
                }
            }
            syncSeedLockUI();
            imgStudioSetStatus(imgStudioSeedLocked ? 'seed locked' : 'seed unlocked', undefined, false);
        });
    }
    const seedRandBtn = document.getElementById('img_seed_random_btn');
    if (seedRandBtn) {
        seedRandBtn.addEventListener('click', () => {
            const s = document.getElementById('img_seed');
            if (s)
                s.value = '-1';
            if (imgStudioSeedLocked) {
                imgStudioSeedLocked = false;
                syncSeedLockUI();
            }
        });
    }
    const seedLastBtn = document.getElementById('img_seed_last_btn');
    if (seedLastBtn) {
        seedLastBtn.addEventListener('click', () => {
            const s = document.getElementById('img_seed');
            if (s && imgStudioLastSeed !== null)
                s.value = String(imgStudioLastSeed);
        });
    }
    const inpaintFillSel = document.getElementById('img_inpaint_fill');
    if (inpaintFillSel)
        inpaintFillSel.addEventListener('change', imgStudioUpdateInpaintModeBadge);
    // Reset defaults
    const resetBtn = document.getElementById('img_reset_defaults_btn');
    if (resetBtn) {
        resetBtn.addEventListener('click', () => {
            const info = imgStudioActiveModelInfo();
            imgStudioResetUserEditedFlags();
            applyImgStudioPreset(info.name, info.rawArch || info.arch, false, true);
            imgStudioSetStatus('reset to defaults', undefined, false);
        });
    }
    // Stage badge toggle
    const stageChk = document.getElementById('img_stage_enable');
    if (stageChk)
        stageChk.addEventListener('change', imgStudioUpdateStageBadge);
    // Quick canvas preprocessor Canny / Threshold toggle
    const preSel = document.getElementById('img_preproc');
    const preCannyRow = document.getElementById('img_preproc_canny_row');
    const preThreshRow = document.getElementById('img_preproc_thresh_row');
    const syncQuickCanny = () => {
        if (preCannyRow && preSel)
            preCannyRow.style.display = preSel.value === 'canny' ? 'flex' : 'none';
        if (preThreshRow && preSel)
            preThreshRow.style.display = preSel.value === 'threshold' ? 'flex' : 'none';
    };
    if (preSel) {
        preSel.addEventListener('change', syncQuickCanny);
        syncQuickCanny();
    }
    const qLow = document.getElementById('img_preproc_low');
    const qLowV = document.getElementById('img_preproc_low_val');
    if (qLow && qLowV)
        qLow.addEventListener('input', () => { qLowV.textContent = qLow.value; });
    const qHigh = document.getElementById('img_preproc_high');
    const qHighV = document.getElementById('img_preproc_high_val');
    if (qHigh && qHighV)
        qHigh.addEventListener('input', () => { qHighV.textContent = qHigh.value; });
    const qThresh = document.getElementById('img_preproc_thresh');
    const qThreshV = document.getElementById('img_preproc_thresh_val');
    if (qThresh && qThreshV)
        qThresh.addEventListener('input', () => { qThreshV.textContent = qThresh.value; });
    const loraAdd = document.getElementById('img_lora_add_btn');
    if (loraAdd)
        loraAdd.addEventListener('click', () => imgStudioAddLoraRow(''));
    const cnAdd = document.getElementById('img_cn_add_btn');
    if (cnAdd)
        cnAdd.addEventListener('click', () => imgStudioAddCnUnit({}));
    const cnEmptyAdd = document.getElementById('img_cn_empty_add_btn');
    if (cnEmptyAdd)
        cnEmptyAdd.addEventListener('click', () => imgStudioAddCnUnit({}));
    const cnAutoMatchBtn = document.getElementById('img_cn_automatch_btn');
    if (cnAutoMatchBtn)
        cnAutoMatchBtn.addEventListener('click', imgStudioAutoMatchControlNets);
    document.querySelectorAll('[data-cn-quick]').forEach((btn) => {
        btn.addEventListener('click', () => {
            const key = btn.getAttribute('data-cn-quick') || 'canny';
            const pre = key === 'inpaint' ? 'none' : key;
            const info = imgStudioActiveModelInfo();
            const bestModel = imgStudioPickBestCnForPreproc(key, info.arch);
            imgStudioAddCnUnit({ model: bestModel, preprocessor: pre });
            imgStudioSetStatus('added ' + key + ' ControlNet unit', undefined, false);
        });
    });
    const embBtn = document.getElementById('img_emb_insert_btn');
    if (embBtn) {
        embBtn.addEventListener('click', () => {
            const s = document.getElementById('img_emb_select');
            if (s && s.value)
                imgStudioInsertEmbeddingTrigger(s.value);
        });
    }
    const errDismiss = document.getElementById('img_error_dismiss_btn');
    if (errDismiss)
        errDismiss.addEventListener('click', () => imgStudioShowError(''));
    // Output actions & Lightbox
    const outImg = document.getElementById('img_output');
    if (outImg)
        outImg.addEventListener('click', imgStudioOpenLightbox);
    const lb = document.getElementById('img_lightbox');
    const lbClose = document.getElementById('img_lightbox_close');
    if (lbClose)
        lbClose.addEventListener('click', imgStudioCloseLightbox);
    if (lb) {
        lb.addEventListener('click', (ev) => {
            if (ev.target === lb)
                imgStudioCloseLightbox();
        });
    }
    document.addEventListener('keydown', (ev) => {
        if (ev.key === 'Escape')
            imgStudioCloseLightbox();
    });
    const sendCanvasBtn = document.getElementById('img_out_send_canvas_btn');
    if (sendCanvasBtn) {
        sendCanvasBtn.addEventListener('click', () => {
            if (imgStudioLastOutputUri) {
                imgStudioLoadDataUrlOntoCanvas(imgStudioLastOutputUri);
                imgStudioSetStatus('sent output to canvas', undefined, false);
            }
        });
    }
    const useOutCnBtn = document.getElementById('img_out_use_cn_btn');
    if (useOutCnBtn) {
        useOutCnBtn.addEventListener('click', () => {
            if (!imgStudioLastOutputUri)
                return;
            const unit = imgStudioAddCnUnit({ image_b64: imgStudioLastOutputUri });
            const card = document.querySelector('#img_cn_rows [data-unit-id="' + unit.id + '"]');
            if (card && typeof card.scrollIntoView === 'function')
                card.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
            imgStudioSetStatus('added output to ControlNet stack', undefined, false);
        });
    }
    const copySeedBtn = document.getElementById('img_out_copy_seed_btn');
    if (copySeedBtn) {
        copySeedBtn.addEventListener('click', () => {
            if (imgStudioLastSeed !== null)
                imgStudioCopyText(String(imgStudioLastSeed), 'seed copied');
        });
    }
    const copyParamsBtn = document.getElementById('img_out_copy_params_btn');
    if (copyParamsBtn) {
        copyParamsBtn.addEventListener('click', () => {
            if (imgStudioLastParams)
                imgStudioCopyText(JSON.stringify(imgStudioLastParams, null, 2), 'params JSON copied');
        });
    }
    const galleryClrBtn = document.getElementById('img_gallery_clear_btn');
    if (galleryClrBtn) {
        galleryClrBtn.addEventListener('click', () => {
            imgStudioGallery = [];
            imgStudioSessionGallery.clear();
            imgStudioSelectedGalleryIdx = -1;
            imgStudioLastOutputUri = '';
            imgStudioLastOutputB64 = '';
            imgStudioLastParams = null;
            imgStudioLastSeed = null;
            const outImgEl = document.getElementById('img_output');
            const emptyEl = document.getElementById('img_output_empty');
            const dlEl = document.getElementById('img_download_link');
            const dimsEl = document.getElementById('img_out_dims_meta');
            const metaEl = document.getElementById('img_meta_out');
            if (outImgEl) {
                outImgEl.removeAttribute('src');
                outImgEl.style.display = 'none';
            }
            if (emptyEl)
                emptyEl.style.display = '';
            if (dlEl) {
                dlEl.removeAttribute('href');
                dlEl.style.display = 'none';
            }
            if (dimsEl)
                dimsEl.textContent = '—';
            if (metaEl)
                metaEl.textContent = 'No generation yet.';
            imgStudioUpdateCompareView();
            imgStudioSyncOutputButtons();
            imgStudioRenderGallery();
        });
    }
    const runImageRefreshAll = async () => {
        imgStudioSetMgmtError('');
        imgStudioShowError('');
        try {
            const rep = await reqJson('/v1/image/refresh', 'POST', '{}');
            await imgStudioLoadCatalogs();
            imgStudioCheckPromptAssistStatus();
            if (rep && Array.isArray(rep.errors) && rep.errors.length > 0) {
                imgStudioSetStatus('refresh warnings (' + rep.errors.length + ')', undefined, true);
                imgStudioSetMgmtError('Refresh warnings:\n' + rep.errors.join('\n'));
                imgStudioShowMeta({ action: 'refresh', report: rep });
            }
            else if (rep) {
                imgStudioSetStatus('refreshed (' + rep.models_count + ' models, ' + rep.loras_count + ' loras)', undefined, false);
                imgStudioSetMgmtStatus('refreshed (' + rep.models_count + ' models, ' + rep.loras_count + ' loras, ' + rep.embeddings_count + ' embeddings, ' + rep.controlnets_count + ' controlnets)');
                imgStudioShowMeta({ action: 'refresh', report: rep });
            }
        }
        catch (e) {
            imgStudioLastGenError = true;
            const msg = e && e.message ? e.message : String(e);
            imgStudioSetStatus('refresh err', undefined, true);
            imgStudioSetMgmtError(msg);
            imgStudioShowMeta({ action: 'refresh', error: msg });
        }
    };
    const refreshBtn = document.getElementById('img_refresh_btn');
    if (refreshBtn)
        refreshBtn.addEventListener('click', runImageRefreshAll);
    const mgmtRefreshBtn = document.getElementById('img_mgmt_refresh_btn');
    if (mgmtRefreshBtn)
        mgmtRefreshBtn.addEventListener('click', runImageRefreshAll);
    document.querySelectorAll('[data-asset-tab]').forEach((btn) => {
        btn.addEventListener('click', () => {
            const t = btn.getAttribute('data-asset-tab');
            if (!t)
                return;
            imgStudioAssetTab = t;
            const kindSel = document.getElementById('img_upload_kind');
            if (kindSel)
                kindSel.value = t;
            imgStudioRenderAssetsTable();
        });
    });
    const upZone = document.getElementById('img_upload_zone');
    const upFile = document.getElementById('img_upload_file');
    const upKind = document.getElementById('img_upload_kind');
    const upStart = document.getElementById('img_upload_start_btn');
    const upCancel = document.getElementById('img_upload_cancel_btn');
    if (upFile) {
        upFile.addEventListener('change', () => {
            imgStudioDroppedFile = (upFile.files && upFile.files[0]) ? upFile.files[0] : null;
        });
    }
    if (upZone) {
        upZone.addEventListener('dragover', (ev) => {
            ev.preventDefault();
            upZone.classList.add('drag-over');
        });
        upZone.addEventListener('dragleave', () => {
            upZone.classList.remove('drag-over');
        });
        upZone.addEventListener('drop', (ev) => {
            ev.preventDefault();
            upZone.classList.remove('drag-over');
            const f = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];
            if (f) {
                imgStudioDroppedFile = f;
                imgStudioUploadChunked(upKind ? upKind.value : imgStudioAssetTab, f);
            }
        });
    }
    if (upStart) {
        upStart.addEventListener('click', () => {
            const f = (upFile && upFile.files && upFile.files[0]) ? upFile.files[0] : imgStudioDroppedFile;
            imgStudioUploadChunked(upKind ? upKind.value : imgStudioAssetTab, f);
        });
    }
    if (upCancel) {
        upCancel.addEventListener('click', () => {
            if (imgStudioUploadAbort)
                imgStudioUploadAbort.abort();
        });
    }
    // Before/After Compare Slider
    const cmpModeSel = document.getElementById('img_compare_mode');
    if (cmpModeSel) {
        cmpModeSel.addEventListener('change', () => {
            imgStudioCompareMode = cmpModeSel.value || 'off';
            imgStudioUpdateCompareView();
        });
    }
    const cmpWrap = document.getElementById('img_compare_wrap');
    const cmpHandle = document.getElementById('img_compare_handle');
    if (cmpWrap && cmpHandle) {
        let draggingSplit = false;
        const setSplitFromClientX = (clientX) => {
            const rect = cmpWrap.getBoundingClientRect();
            if (rect.width <= 0)
                return;
            imgStudioCompareSplit = Math.max(0, Math.min(100, ((clientX - rect.left) / rect.width) * 100));
            cmpWrap.style.setProperty('--split', imgStudioCompareSplit + '%');
            cmpHandle.setAttribute('aria-valuenow', String(Math.round(imgStudioCompareSplit)));
        };
        cmpHandle.addEventListener('pointerdown', (ev) => {
            draggingSplit = true;
            setSplitFromClientX(ev.clientX);
            try {
                cmpHandle.setPointerCapture(ev.pointerId);
            }
            catch (_e) { }
        });
        cmpHandle.addEventListener('pointermove', (ev) => {
            if (draggingSplit)
                setSplitFromClientX(ev.clientX);
        });
        const stopSplit = () => { draggingSplit = false; };
        cmpHandle.addEventListener('pointerup', stopSplit);
        cmpHandle.addEventListener('pointercancel', stopSplit);
        cmpHandle.addEventListener('keydown', (ev) => {
            if (ev.key === 'ArrowLeft') {
                imgStudioCompareSplit = Math.max(0, imgStudioCompareSplit - 5);
                imgStudioUpdateCompareView();
            }
            else if (ev.key === 'ArrowRight') {
                imgStudioCompareSplit = Math.min(100, imgStudioCompareSplit + 5);
                imgStudioUpdateCompareView();
            }
        });
    }
    // PNG Info Reader (pure-JS tEXt parser)
    const inspectPngFile = (f) => {
        if (!f)
            return;
        const rdArr = new FileReader();
        rdArr.onload = () => {
            const bytes = new Uint8Array(rdArr.result);
            const chunks = imgStudioReadPngTextChunks(bytes);
            const rdUrl = new FileReader();
            rdUrl.onload = () => imgStudioDisplayPngInfo(String(rdUrl.result || ''), chunks);
            rdUrl.readAsDataURL(f);
        };
        rdArr.readAsArrayBuffer(f);
    };
    const pngFileInput = document.getElementById('img_png_file');
    if (pngFileInput)
        pngFileInput.addEventListener('change', () => {
            const f = pngFileInput.files && pngFileInput.files[0];
            if (f)
                inspectPngFile(f);
        });
    const pngDrop = document.getElementById('img_png_drop');
    if (pngDrop) {
        pngDrop.addEventListener('dragover', (ev) => { ev.preventDefault(); pngDrop.classList.add('drag-over'); });
        pngDrop.addEventListener('dragleave', () => pngDrop.classList.remove('drag-over'));
        pngDrop.addEventListener('drop', (ev) => {
            ev.preventDefault();
            pngDrop.classList.remove('drag-over');
            const f = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];
            if (f)
                inspectPngFile(f);
        });
    }
    const pngInspectOutBtn = document.getElementById('img_png_inspect_out_btn');
    if (pngInspectOutBtn)
        pngInspectOutBtn.addEventListener('click', () => {
            if (!imgStudioLastOutputB64 || !imgStudioLastOutputUri) {
                imgStudioSetStatus('no output image yet', undefined, false);
                return;
            }
            let bin = '';
            try {
                bin = atob(imgStudioLastOutputB64);
            }
            catch (_e) {
                imgStudioSetStatus('invalid output base64', undefined, true);
                return;
            }
            const bytes = new Uint8Array(bin.length);
            for (let i = 0; i < bin.length; i++)
                bytes[i] = bin.charCodeAt(i);
            const chunks = imgStudioReadPngTextChunks(bytes);
            imgStudioDisplayPngInfo(imgStudioLastOutputUri, chunks);
        });
    wireAssist('img_png_send_txt2img_btn', () => imgStudioApplyPngInfoToWorkflow('txt2img'));
    wireAssist('img_png_send_img2img_btn', () => imgStudioApplyPngInfoToWorkflow('img2img'));
    wireAssist('img_png_send_inpaint_btn', () => imgStudioApplyPngInfoToWorkflow('inpaint'));
    // Refresh Assist status alongside catalog refresh
    const modelSel = document.getElementById('img_model');
    if (modelSel) {
        modelSel.addEventListener('change', () => {
            const selOpt = modelSel.selectedOptions && modelSel.selectedOptions[0];
            const allModels = (imgStudioAssets && imgStudioAssets.models) ? imgStudioAssets.models : [];
            const found = allModels.find((m) => m.name === modelSel.value);
            const arch = (selOpt && selOpt.dataset && selOpt.dataset.arch) || (found && found.arch) || '';
            applyImgStudioPreset(modelSel.value, arch, true);
            imgStudioInitialPresetDone = true;
            imgStudioReconcileCnUnitsForArch(imgStudioNormArch(arch, modelSel.value));
        });
    }
    const fmtSelEl = document.getElementById('img_format');
    if (fmtSelEl)
        fmtSelEl.addEventListener('change', imgStudioUpdateTopBarAndCaps);
    const loadBtn = document.getElementById('img_load_btn');
    if (loadBtn) {
        loadBtn.addEventListener('click', async () => {
            const m = document.getElementById('img_model');
            if (!m || !m.value)
                return;
            await imgStudioLoadModelByName(m.value);
        });
    }
    const unloadBtn = document.getElementById('img_unload_btn');
    if (unloadBtn) {
        unloadBtn.addEventListener('click', async () => {
            await imgStudioUnloadModelByName('');
        });
    }
    const preBtn = document.getElementById('img_preproc_btn');
    if (preBtn) {
        preBtn.addEventListener('click', async () => {
            const preName = preSel ? preSel.value : 'canny';
            imgStudioShowError('');
            imgStudioSetStatus('preprocessing...', undefined, false);
            try {
                const body = { image_b64: imgStudioCanvasB64(), preprocessor: preName };
                if (preName === 'canny') {
                    const lo = imgStudioIntOr(qLow ? qLow.value : '100', 100);
                    const hi = imgStudioIntOr(qHigh ? qHigh.value : '200', 200);
                    body.low_threshold = lo;
                    body.high_threshold = hi;
                    body.low_thresh = Number((lo / 255).toFixed(4));
                    body.high_thresh = Number((hi / 255).toFixed(4));
                }
                else if (preName === 'threshold') {
                    body.threshold = imgStudioIntOr(qThresh ? qThresh.value : '128', 128);
                }
                const prAbort = imgStudioBeginAbortableOp();
                try {
                    const r = await reqJson('/v1/image/preprocess', 'POST', JSON.stringify(body), prAbort ? prAbort.signal : undefined);
                    const pv = document.getElementById('img_control_preview');
                    if (pv && r.image_b64) {
                        pv.src = 'data:' + imgStudioSafeMime(r.mime_type, 'image/png') + ';base64,' + r.image_b64;
                        pv.style.display = 'block';
                    }
                    imgStudioSetStatus('preview ready', undefined, false);
                }
                finally {
                    imgStudioEndAbortableOp(prAbort);
                }
            }
            catch (e) {
                if (e && e.name === 'AbortError') {
                    imgStudioSetStatus('cancelled', undefined, false);
                }
                else {
                    const msg = e && e.message ? e.message : String(e);
                    imgStudioSetStatus('preproc err', undefined, true);
                    imgStudioShowError(msg);
                    imgStudioShowMeta({ action: 'preprocess', error: msg });
                }
            }
        });
    }
    let imgProgressTimer = null;
    let imgProgressInFlight = false;
    const setImgProgress = (txt, pct, indeterminate) => {
        const el = document.getElementById('img_progress_txt');
        const pctEl = document.getElementById('img_progress_pct');
        const bar = document.getElementById('img_progress_bar');
        const track = document.getElementById('img_progress_track');
        if (el)
            el.textContent = txt;
        if (pctEl && pct !== undefined)
            pctEl.textContent = Math.max(0, Math.min(100, Math.round(pct))) + '%';
        if (bar && pct !== undefined)
            bar.style.width = indeterminate ? '' : (Math.max(0, Math.min(100, pct)) + '%');
        if (track)
            track.classList.toggle('indeterminate', !!indeterminate);
    };
    const updateElapsed = () => {
        const el = document.getElementById('img_progress_elapsed');
        if (!el || !imgStudioGenStartMs)
            return;
        el.textContent = ((performance.now() - imgStudioGenStartMs) / 1000).toFixed(1) + 's';
    };
    const pollImgProgress = async () => {
        if (imgProgressInFlight)
            return;
        imgProgressInFlight = true;
        try {
            const pr = await reqJson('/sdapi/v1/progress', 'GET');
            if (!pr)
                return;
            if (pr.interrupted) {
                setImgProgress('interrupted', 0, false);
            }
            else if (pr.active) {
                const pct = Math.round((pr.progress || 0) * 100);
                const prefix = imgStudioBatchLabel ? (imgStudioBatchLabel + ' · ') : '';
                const stepTxt = prefix + 'step ' + (pr.step || 0) + '/' + (pr.total_steps || 0);
                setImgProgress(stepTxt, pct, pct === 0);
                const lTxt = document.getElementById('img_out_loading_txt');
                if (lTxt)
                    lTxt.textContent = stepTxt + ' (' + pct + '%)';
                if (pr.current_image) {
                    const livePv = document.getElementById('img_live_preview');
                    const loadingEl = document.getElementById('img_out_loading');
                    if (livePv) {
                        const safePv = imgStudioSafeDataUrl(String(pr.current_image));
                        if (safePv) {
                            livePv.src = safePv;
                            livePv.classList.add('active');
                        }
                    }
                    if (loadingEl)
                        loadingEl.classList.add('has-preview');
                }
            }
            else {
                setImgProgress(imgStudioGenerating ? 'starting...' : 'idle', 0, imgStudioGenerating);
            }
        }
        catch (_) {
            setImgProgress(imgStudioGenerating ? 'working...' : 'idle', imgStudioGenerating ? 0 : 0, imgStudioGenerating);
        }
        finally {
            imgProgressInFlight = false;
        }
    };
    const startImgProgress = () => {
        if (imgProgressTimer)
            clearInterval(imgProgressTimer);
        if (imgStudioElapsedTimer)
            clearInterval(imgStudioElapsedTimer);
        imgStudioGenStartMs = performance.now();
        updateElapsed();
        setImgProgress('starting...', 0, true);
        imgStudioElapsedTimer = setInterval(updateElapsed, 200);
        pollImgProgress();
        imgProgressTimer = setInterval(pollImgProgress, 500);
    };
    const stopImgProgress = (finalTxt, finalPct) => {
        if (imgProgressTimer) {
            clearInterval(imgProgressTimer);
            imgProgressTimer = null;
        }
        if (imgStudioElapsedTimer) {
            clearInterval(imgStudioElapsedTimer);
            imgStudioElapsedTimer = null;
        }
        updateElapsed();
        setImgProgress(finalTxt || 'idle', finalPct !== undefined ? finalPct : 0, false);
    };
    const intBtn = document.getElementById('img_interrupt_btn');
    if (intBtn)
        intBtn.addEventListener('click', async () => {
            imgStudioBatchCancelled = true;
            imgStudioGridCancel = true;
            imgStudioBatchQueueCancel = true;
            ++imgStudioAssistSeq;
            imgStudioAbortActiveOps();
            stopImgProgress('cancelled', 0);
            imgStudioSetBusy(false);
            imgStudioSetStatus('cancelled', undefined, false);
            try {
                await reqJson('/sdapi/v1/interrupt', 'POST', '{}');
            }
            catch (e) {
                if (!(e && e.name === 'AbortError')) {
                    const msg = e && e.message ? e.message : String(e);
                    imgStudioShowError(msg);
                    imgStudioShowMeta({ action: 'interrupt', error: msg });
                }
            }
        });
    const collectMaskEditFields = (p) => {
        const mf = document.getElementById('img_mask_feather');
        const me = document.getElementById('img_mask_expand');
        const mi = document.getElementById('img_mask_invert_server');
        const fill = document.getElementById('img_inpaint_fill');
        const fr = document.getElementById('img_inpaint_full_res');
        const pad = document.getElementById('img_inpaint_padding');
        p.mask_feather = imgStudioIntOr(mf ? mf.value : '0', 0);
        p.mask_expand = imgStudioIntOr(me ? me.value : '0', 0);
        p.invert_mask = !!(mi && mi.checked);
        p.inpaint_fill = imgStudioResolveInpaintFill(fill ? fill.value : 'original');
        p.inpaint_full_res = !!(fr && fr.value === '1');
        p.inpaint_full_res_padding = imgStudioIntOr(pad ? pad.value : '32', 32);
    };
    const runBatch = async (isEdit, opts) => {
        if (imgStudioGenerating)
            return;
        if (opts && opts.fromAiEdit && imgStudioBatchCancelled)
            return;
        const imageOverrideB64 = (opts && typeof opts.imageOverrideB64 === 'string' && opts.imageOverrideB64)
            ? opts.imageOverrideB64
            : '';
        const bcEl = document.getElementById('img_batch_count');
        const batchCount = Math.max(1, Math.min(8, imgStudioIntOr(bcEl ? bcEl.value : '1', 1)));
        const seedEl = document.getElementById('img_seed');
        const rawSeed = imgStudioIntOr((seedEl || {}).value, -1);
        const baseSeed = rawSeed >= 0 ? rawSeed : Math.floor(Math.random() * 2147483000);
        if (imgStudioSeedLocked && seedEl && rawSeed < 0)
            seedEl.value = String(baseSeed);
        const batchAbort = imgStudioBeginAbortableOp();
        const batchSignal = batchAbort ? batchAbort.signal : undefined;
        if (!(opts && opts.fromAiEdit))
            imgStudioBatchCancelled = false;
        imgStudioLastGenError = false;
        imgStudioShowError('');
        startImgProgress();
        try {
            for (let i = 0; i < batchCount; i++) {
                if (imgStudioBatchCancelled)
                    break;
                const p = imgStudioBuildPayload(isEdit, opts);
                const itemSeed = baseSeed + i;
                p.seed = itemSeed;
                p.prompt = imgStudioExpandWildcards(p.prompt, itemSeed);
                p.negative_prompt = imgStudioExpandWildcards(p.negative_prompt, itemSeed);
                let endpoint = '/v1/images/generations';
                let busyLabel = 'Generating image...';
                if (isEdit) {
                    endpoint = '/v1/images/edits';
                    const stEl = document.getElementById('img_edit_strength');
                    p.image_b64 = imageOverrideB64 || imgStudioCanvasB64();
                    const maskB64 = imgStudioExportMaskB64();
                    if (maskB64)
                        p.mask_b64 = maskB64;
                    p.strength = imgStudioNumOr(stEl ? stEl.value : '0.75', 0.75);
                    collectMaskEditFields(p);
                    busyLabel = maskB64 ? (imgStudioOutpaintApplied ? 'Outpainting canvas...' : 'Inpainting masked region...') : 'Editing canvas image...';
                }
                imgStudioBatchLabel = batchCount > 1 ? ('Image ' + (i + 1) + '/' + batchCount) : '';
                imgStudioSetBusy(true, (imgStudioBatchLabel ? imgStudioBatchLabel + ' · ' : '') + busyLabel);
                imgStudioSetStatus((imgStudioBatchLabel ? imgStudioBatchLabel + ' · ' : '') + (isEdit ? 'editing...' : 'generating...'), undefined, false);
                const r = await reqJson(endpoint, 'POST', JSON.stringify(p), batchSignal);
                imgStudioRenderResult(r, p.output_format, p);
            }
            imgStudioSetStatus(imgStudioBatchCancelled ? 'cancelled' : 'done', undefined, imgStudioBatchCancelled);
            stopImgProgress(imgStudioBatchCancelled ? 'cancelled' : 'done', imgStudioBatchCancelled ? 0 : 100);
        }
        catch (e) {
            if (e && e.name === 'AbortError') {
                imgStudioBatchCancelled = true;
                imgStudioSetStatus('cancelled', undefined, false);
                stopImgProgress('cancelled', 0);
            }
            else {
                imgStudioLastGenError = true;
                const msg = e && e.message ? e.message : String(e);
                imgStudioSetStatus(isEdit ? 'edit err' : 'gen err', undefined, true);
                imgStudioShowError(msg);
                imgStudioShowMeta({ action: isEdit ? 'edit' : 'generate', error: msg });
                stopImgProgress('error', 0);
            }
        }
        finally {
            imgStudioEndAbortableOp(batchAbort);
            imgStudioBatchLabel = '';
            imgStudioSetBusy(false);
        }
    };
    const runGenerate = () => runBatch(false);
    const runEdit = (opts) => runBatch(true, opts);
    const runPrimaryAction = (opts) => {
        if (imgStudioWorkflow === 'img2img' || imgStudioWorkflow === 'inpaint' || (opts && (opts.imageOverrideB64 || opts.originalImageB64 || opts.fromAiEdit)))
            return runEdit(opts);
        return runGenerate();
    };
    imgStudioGenerate = runPrimaryAction;
    const genBtn = document.getElementById('img_gen_btn');
    if (genBtn)
        genBtn.addEventListener('click', () => runPrimaryAction());
    const editBtn = document.getElementById('img_edit_btn');
    if (editBtn)
        editBtn.addEventListener('click', () => runEdit());
    // 1-click Upscale 2x
    const upscaleBtn = document.getElementById('img_out_upscale_btn');
    if (upscaleBtn)
        upscaleBtn.addEventListener('click', async () => {
            if (!imgStudioLastOutputUri || imgStudioGenerating)
                return;
            const info = imgStudioActiveModelInfo();
            const rec = imgStudioRecommendedForModel(info.name, info.rawArch || info.arch);
            const curW = (imgStudioLastParams && imgStudioLastParams.width) ? imgStudioLastParams.width : imgStudioIntOr((document.getElementById('img_width') || {}).value, rec.width);
            const curH = (imgStudioLastParams && imgStudioLastParams.height) ? imgStudioLastParams.height : imgStudioIntOr((document.getElementById('img_height') || {}).value, rec.height);
            const p = imgStudioBuildPayload(true);
            let upW = curW * 2;
            let upH = curH * 2;
            const maxSide = 4096;
            if (Math.max(upW, upH) > maxSide) {
                const capScale = maxSide / Math.max(upW, upH);
                upW = Math.max(rec.stride_px, Math.round(upW * capScale));
                upH = Math.max(rec.stride_px, Math.round(upH * capScale));
            }
            p.width = imgStudioSnapToStride(upW, rec.stride_px);
            p.height = imgStudioSnapToStride(upH, rec.stride_px);
            p.steps = 10;
            p.strength = 0.35;
            const hadCns = Array.isArray(p.controlnets) && p.controlnets.length > 0;
            p.controlnets = [];
            p.image_b64 = imgStudioLastOutputUri;
            imgStudioShowError('');
            imgStudioSetBusy(true, 'Upscaling 2× to ' + p.width + '×' + p.height + (hadCns ? ' (ControlNets omitted)...' : '...'));
            imgStudioSetStatus('upscaling 2×...' + (hadCns ? ' (ControlNets omitted)' : ''), undefined, false);
            startImgProgress();
            const upAbort = imgStudioBeginAbortableOp();
            try {
                const r = await reqJson('/v1/images/edits', 'POST', JSON.stringify(p), upAbort ? upAbort.signal : undefined);
                imgStudioRenderResult(r, p.output_format, p);
                imgStudioSetStatus('upscale 2× done', undefined, false);
                stopImgProgress('done', 100);
            }
            catch (e) {
                if (e && e.name === 'AbortError') {
                    imgStudioSetStatus('cancelled', undefined, false);
                    stopImgProgress('cancelled', 0);
                }
                else {
                    const msg = e && e.message ? e.message : String(e);
                    imgStudioSetStatus('upscale err', undefined, true);
                    imgStudioShowError(msg);
                    stopImgProgress('error', 0);
                }
            }
            finally {
                imgStudioEndAbortableOp(upAbort);
                imgStudioSetBusy(false);
            }
        });
    // 1-click Vision Detail Refine
    const refineBtn = document.getElementById('img_out_refine_btn');
    if (refineBtn)
        refineBtn.addEventListener('click', async () => {
            if (!imgStudioLastOutputUri || imgStudioGenerating)
                return;
            const info = imgStudioActiveModelInfo();
            imgStudioShowError('');
            imgStudioSetBusy(true, 'Detecting subject / face regions...');
            imgStudioSetStatus('detail refine: detecting regions...', undefined, false);
            try {
                const assistImg = await imgStudioPrepareAssistImageB64(imgStudioLastOutputUri);
                const det = await reqJson('/v1/image/prompt-assist', 'POST', JSON.stringify({
                    action: 'detect_regions',
                    prompt: (document.getElementById('img_prompt') || {}).value || '',
                    model: info.name,
                    arch: info.rawArch || info.arch,
                    image_b64: assistImg,
                }));
                const regions = (det && Array.isArray(det.regions)) ? det.regions : [];
                if (regions.length === 0) {
                    imgStudioSetBusy(false);
                    imgStudioSetStatus((det && det.notes) ? ('detail refine: ' + det.notes) : 'detail refine: no regions detected (assistant may be unconfigured)', undefined, false);
                    return;
                }
                const im = new Image();
                await new Promise((res, rej) => { im.onload = res; im.onerror = rej; im.src = imgStudioLastOutputUri; });
                const iw = im.naturalWidth || im.width;
                const ih = im.naturalHeight || im.height;
                const mc = document.createElement('canvas');
                mc.width = iw;
                mc.height = ih;
                const mctx = mc.getContext('2d');
                mctx.fillStyle = '#000000';
                mctx.fillRect(0, 0, iw, ih);
                mctx.fillStyle = '#ffffff';
                regions.forEach((rg) => {
                    let x1 = imgStudioNumOr(rg.x1, 0), y1 = imgStudioNumOr(rg.y1, 0);
                    let x2 = imgStudioNumOr(rg.x2, 0), y2 = imgStudioNumOr(rg.y2, 0);
                    if (x2 <= 1.0 && y2 <= 1.0) {
                        x1 *= iw;
                        x2 *= iw;
                        y1 *= ih;
                        y2 *= ih;
                    }
                    const rx = Math.max(0, Math.min(iw, x1));
                    const ry = Math.max(0, Math.min(ih, y1));
                    const rw = Math.max(8, Math.min(iw - rx, x2 - rx));
                    const rh = Math.max(8, Math.min(ih - ry, y2 - ry));
                    mctx.fillRect(rx, ry, rw, rh);
                });
                const p = imgStudioBuildPayload(true);
                p.image_b64 = imgStudioLastOutputUri;
                p.mask_b64 = mc.toDataURL('image/png');
                p.strength = 0.4;
                p.steps = Math.max(8, p.steps);
                p.mask_feather = 12;
                p.inpaint_full_res = true;
                p.inpaint_full_res_padding = 64;
                p.inpaint_fill = 'original';
                imgStudioSetBusy(true, 'Refining ' + regions.length + ' detected region' + (regions.length === 1 ? '' : 's') + '...');
                imgStudioSetStatus('detail refine: inpainting...', undefined, false);
                startImgProgress();
                const refAbort = imgStudioBeginAbortableOp();
                try {
                    const r = await reqJson('/v1/images/edits', 'POST', JSON.stringify(p), refAbort ? refAbort.signal : undefined);
                    imgStudioRenderResult(r, p.output_format, p);
                    imgStudioSetStatus('detail refine done', undefined, false);
                    stopImgProgress('done', 100);
                }
                finally {
                    imgStudioEndAbortableOp(refAbort);
                }
            }
            catch (e) {
                if (e && e.name === 'AbortError') {
                    imgStudioSetStatus('cancelled', undefined, false);
                    stopImgProgress('cancelled', 0);
                }
                else {
                    const msg = e && e.message ? e.message : String(e);
                    imgStudioSetStatus('detail refine unavailable', undefined, true);
                    imgStudioShowError('Detail Refine: ' + msg);
                    stopImgProgress('error', 0);
                }
            }
            finally {
                imgStudioSetBusy(false);
            }
        });
    // Parameter Grid (X / Y / Z matrix + prompt_diff + Contact-Sheet PNG Export)
    const gridRunBtn = document.getElementById('img_grid_run_btn');
    const gridCancelBtn = document.getElementById('img_grid_cancel_btn');
    const gridAdoptBtn = document.getElementById('img_grid_adopt_btn');
    const gridSheetBtn = document.getElementById('img_grid_contact_sheet_btn');
    const gridOut = document.getElementById('img_grid_output');
    const gridStatus = document.getElementById('img_grid_status');
    const applyGridAxis = (p, axis, rawVal) => {
        const s = String(rawVal).trim();
        if (axis === 'steps')
            p.steps = imgStudioIntOr(s, p.steps);
        else if (axis === 'cfg_scale')
            p.cfg_scale = imgStudioNumOr(s, p.cfg_scale);
        else if (axis === 'sampler')
            p.sampler = s;
        else if (axis === 'scheduler')
            p.scheduler = s;
        else if (axis === 'seed')
            p.seed = imgStudioIntOr(s, p.seed);
        else if (axis === 'strength')
            p.strength = imgStudioNumOr(s, 0.75);
        else if (axis === 'prompt_diff') {
            p.prompt = p.prompt ? (p.prompt.replace(/,+$/, '') + ', ' + s) : s;
        }
        else if (axis === 'controlnet_weight' && Array.isArray(p.controlnets)) {
            const w = imgStudioNumOr(s, 0.8);
            p.controlnets = p.controlnets.map((c) => ({ ...c, weight: w }));
        }
    };
    if (gridCancelBtn)
        gridCancelBtn.addEventListener('click', () => { imgStudioGridCancel = true; });
    if (gridSheetBtn) {
        gridSheetBtn.addEventListener('click', async () => {
            const sheet = await imgStudioBuildContactSheet(imgStudioGridCellsData);
            if (sheet) {
                sheet.toBlob((blob) => {
                    if (blob)
                        imgStudioDownloadBlob(blob, 'esv_contact_sheet.png');
                }, 'image/png');
            }
        });
    }
    if (gridAdoptBtn)
        gridAdoptBtn.addEventListener('click', () => {
            if (!imgStudioGridSelected)
                return;
            const { entry, xAxis, xVal, yAxis, yVal, zAxis, zVal } = imgStudioGridSelected;
            const setAxisToUi = (ax, val) => {
                if (ax === 'steps') {
                    const e = document.getElementById('img_steps');
                    if (e) {
                        e.value = val;
                        imgStudioSyncSliderPair('img_steps_range', 'img_steps', true);
                    }
                }
                else if (ax === 'cfg_scale') {
                    const e = document.getElementById('img_cfg');
                    if (e) {
                        e.value = val;
                        imgStudioSyncSliderPair('img_cfg_range', 'img_cfg', true);
                    }
                }
                else if (ax === 'sampler') {
                    const e = document.getElementById('img_sampler');
                    if (e)
                        e.value = val;
                }
                else if (ax === 'scheduler') {
                    const e = document.getElementById('img_scheduler');
                    if (e)
                        e.value = val;
                }
                else if (ax === 'seed') {
                    const e = document.getElementById('img_seed');
                    if (e)
                        e.value = val;
                }
                else if (ax === 'strength') {
                    const e = document.getElementById('img_edit_strength');
                    if (e) {
                        e.value = val;
                        imgStudioSyncSliderPair('img_strength_range', 'img_edit_strength', true);
                    }
                }
                else if (ax === 'prompt_diff') {
                    const e = document.getElementById('img_prompt');
                    if (e && val)
                        e.value = e.value ? (e.value.replace(/,+$/, '') + ', ' + val) : val;
                }
                else if (ax === 'controlnet_weight') {
                    const w = imgStudioNumOr(val, 0.8);
                    imgStudioCnUnits.forEach((u) => { u.weight = w; });
                    imgStudioRenderCnUnits();
                }
            };
            setAxisToUi(xAxis, xVal);
            if (yAxis && yAxis !== 'none')
                setAxisToUi(yAxis, yVal);
            if (zAxis && zAxis !== 'none')
                setAxisToUi(zAxis, zVal);
            imgStudioDisplayEntry(entry);
            imgStudioUpdateDimsAndTips();
            imgStudioSetWorkflow(entry.is_edit || (entry.params && entry.params.image_b64) ? 'img2img' : 'txt2img');
            imgStudioSetStatus('adopted grid cell settings', undefined, false);
        });
    if (gridRunBtn && gridOut)
        gridRunBtn.addEventListener('click', async () => {
            if (imgStudioGridRunning || imgStudioGenerating)
                return;
            const xAxis = (document.getElementById('img_grid_x_axis') || {}).value || 'steps';
            const xVals = String((document.getElementById('img_grid_x_vals') || {}).value || '').split(',').map((s) => s.trim()).filter(Boolean);
            const yAxis = (document.getElementById('img_grid_y_axis') || {}).value || 'none';
            const yValsRaw = String((document.getElementById('img_grid_y_vals') || {}).value || '').split(',').map((s) => s.trim()).filter(Boolean);
            const yVals = (yAxis !== 'none' && yValsRaw.length > 0) ? yValsRaw : [''];
            const zAxis = (document.getElementById('img_grid_z_axis') || {}).value || 'none';
            const zValsRaw = String((document.getElementById('img_grid_z_vals') || {}).value || '').split(',').map((s) => s.trim()).filter(Boolean);
            const zVals = (zAxis !== 'none' && zValsRaw.length > 0) ? zValsRaw : [''];
            const mode = (document.getElementById('img_grid_mode') || {}).value || 'txt2img';
            const isEdit = mode === 'img2img';
            if (xVals.length === 0) {
                if (gridStatus)
                    gridStatus.textContent = 'enter X values';
                return;
            }
            imgStudioGridRunning = true;
            imgStudioGridCancel = false;
            imgStudioGridSelected = null;
            imgStudioGridCellsData = [];
            if (gridAdoptBtn)
                gridAdoptBtn.disabled = true;
            if (gridSheetBtn)
                gridSheetBtn.disabled = true;
            gridRunBtn.disabled = true;
            if (gridCancelBtn)
                gridCancelBtn.disabled = false;
            imgStudioSetBusy(true, 'Running Parameter Grid...');
            startImgProgress();
            gridOut.innerHTML = '';
            const total = xVals.length * yVals.length * zVals.length;
            let done = 0;
            try {
                for (let zi = 0; zi < zVals.length; zi++) {
                    const zv = zVals[zi];
                    const zLabel = (zAxis !== 'none' && zv !== '') ? (zAxis + '=' + zv) : '';
                    if (zLabel) {
                        const zh = document.createElement('div');
                        zh.className = 'img-studio-z-title';
                        zh.textContent = 'Z Slice: ' + zLabel;
                        gridOut.appendChild(zh);
                    }
                    const tbl = document.createElement('table');
                    tbl.className = 'img-studio-grid-table';
                    const thead = document.createElement('thead');
                    const hr = document.createElement('tr');
                    const corner = document.createElement('th');
                    corner.textContent = (yAxis !== 'none' && yValsRaw.length > 0) ? (yAxis + ' \\ ' + xAxis) : xAxis;
                    hr.appendChild(corner);
                    xVals.forEach((xv) => {
                        const th = document.createElement('th');
                        th.textContent = xAxis + '=' + xv;
                        hr.appendChild(th);
                    });
                    thead.appendChild(hr);
                    tbl.appendChild(thead);
                    const tbody = document.createElement('tbody');
                    tbl.appendChild(tbody);
                    gridOut.appendChild(tbl);
                    for (let yi = 0; yi < yVals.length; yi++) {
                        const yv = yVals[yi];
                        const tr = document.createElement('tr');
                        const rth = document.createElement('th');
                        rth.textContent = (yAxis !== 'none' && yv !== '') ? (yAxis + '=' + yv) : 'run';
                        tr.appendChild(rth);
                        tbody.appendChild(tr);
                        for (let xi = 0; xi < xVals.length; xi++) {
                            const xv = xVals[xi];
                            const td = document.createElement('td');
                            td.textContent = '…';
                            tr.appendChild(td);
                            if (imgStudioGridCancel) {
                                td.textContent = 'cancelled';
                                continue;
                            }
                            done++;
                            if (gridStatus)
                                gridStatus.textContent = 'Cell ' + done + '/' + total + ' · ' + xAxis + '=' + xv + (yAxis !== 'none' && yv ? (', ' + yAxis + '=' + yv) : '') + (zLabel ? (', ' + zLabel) : '');
                            const p = imgStudioBuildPayload(isEdit);
                            if (isEdit) {
                                p.image_b64 = imgStudioCanvasB64();
                                p.strength = imgStudioNumOr((document.getElementById('img_edit_strength') || {}).value, 0.75);
                            }
                            applyGridAxis(p, xAxis, xv);
                            if (yAxis !== 'none' && yv !== '')
                                applyGridAxis(p, yAxis, yv);
                            if (zAxis !== 'none' && zv !== '')
                                applyGridAxis(p, zAxis, zv);
                            p.prompt = imgStudioExpandWildcards(p.prompt, p.seed);
                            p.negative_prompt = imgStudioExpandWildcards(p.negative_prompt, p.seed);
                            const gAbort = imgStudioBeginAbortableOp();
                            let r;
                            try {
                                r = await reqJson(isEdit ? '/v1/images/edits' : '/v1/images/generations', 'POST', JSON.stringify(p), gAbort ? gAbort.signal : undefined);
                            }
                            finally {
                                imgStudioEndAbortableOp(gAbort);
                            }
                            td.innerHTML = '';
                            if (r && r.data && r.data.length > 0) {
                                const it = r.data[0];
                                const mime = imgStudioSafeMime(it.mime_type, 'image/png');
                                const uri = 'data:' + mime + ';base64,' + it.b64_json;
                                const cellW = (Number.isFinite(Number(it.width)) && Number(it.width) > 0) ? Number(it.width) : ((Number.isFinite(Number(r.width)) && Number(r.width) > 0) ? Number(r.width) : p.width);
                                const cellH = (Number.isFinite(Number(it.height)) && Number(it.height) > 0) ? Number(it.height) : ((Number.isFinite(Number(r.height)) && Number(r.height) > 0) ? Number(r.height) : p.height);
                                const safeGridParams = { ...p };
                                delete safeGridParams.image_b64;
                                delete safeGridParams.mask_b64;
                                if (Array.isArray(safeGridParams.controlnets)) {
                                    safeGridParams.controlnets = safeGridParams.controlnets.map((c) => ({ ...c, image_b64: c.image_b64 ? '<omitted>' : '' }));
                                }
                                const entry = {
                                    id: Date.now() + '_' + done,
                                    uri: uri,
                                    b64: it.b64_json,
                                    mime: mime,
                                    fmt: imgStudioSafeFmt(p.output_format),
                                    seed: it.seed !== undefined ? it.seed : r.seed,
                                    is_edit: isEdit,
                                    meta: { model: r.model, seed: r.seed, steps: r.steps_completed, duration_ms: r.duration_ms, width: cellW, height: cellH },
                                    params: safeGridParams,
                                    favorite: false,
                                    tags: [],
                                };
                                imgStudioGridCellsData.push({ xi: xi, yi: yi, zLabel: zLabel, label: xAxis + '=' + xv + (yAxis !== 'none' && yv ? (' ' + yAxis + '=' + yv) : ''), uri: uri });
                                if (gridSheetBtn)
                                    gridSheetBtn.disabled = false;
                                const cellBtn = document.createElement('button');
                                cellBtn.type = 'button';
                                cellBtn.className = 'img-studio-grid-cell';
                                const cim = document.createElement('img');
                                cim.src = uri;
                                cim.alt = xAxis + '=' + xv;
                                const lbl = document.createElement('span');
                                lbl.className = 'meta mono';
                                lbl.textContent = (r.duration_ms ? ((r.duration_ms / 1000).toFixed(1) + 's') : '');
                                cellBtn.append(cim, lbl);
                                cellBtn.addEventListener('click', () => {
                                    gridOut.querySelectorAll('.img-studio-grid-cell').forEach((c) => c.classList.remove('selected'));
                                    cellBtn.classList.add('selected');
                                    imgStudioGridSelected = { entry: entry, xAxis: xAxis, xVal: xv, yAxis: yAxis, yVal: yv, zAxis: zAxis, zVal: zv };
                                    if (gridAdoptBtn)
                                        gridAdoptBtn.disabled = false;
                                    imgStudioDisplayEntry(entry);
                                });
                                td.appendChild(cellBtn);
                            }
                            else {
                                td.textContent = 'empty';
                            }
                        }
                    }
                }
                if (gridStatus)
                    gridStatus.textContent = imgStudioGridCancel ? ('cancelled (' + done + '/' + total + ')') : ('done (' + done + '/' + total + ')');
            }
            catch (e) {
                const msg = e && e.message ? e.message : String(e);
                if (gridStatus)
                    gridStatus.textContent = 'error: ' + msg;
                imgStudioShowError('Parameter Grid: ' + msg);
            }
            finally {
                imgStudioGridRunning = false;
                stopImgProgress(imgStudioGridCancel ? 'cancelled' : 'done', imgStudioGridCancel ? 0 : 100);
                imgStudioSetBusy(false);
                gridRunBtn.disabled = false;
                if (gridCancelBtn)
                    gridCancelBtn.disabled = true;
            }
        });
    // Ctrl+Enter / Cmd+Enter runs active workflow; Ctrl+ArrowUp/Down adjusts prompt emphasis; C8 Autocomplete
    ['img_prompt', 'img_neg_prompt'].forEach((tid) => {
        const ta = document.getElementById(tid);
        if (ta) {
            ta.addEventListener('input', () => {
                if (tid === 'img_prompt') {
                    imgStudioUpdateWildcardPreview();
                    imgStudioScheduleTokenCount();
                }
                else if (tid === 'img_neg_prompt') {
                    imgStudioUserEditedNegPrompt = true;
                }
                imgStudioShowAutocomplete(ta);
            });
            ta.addEventListener('blur', () => { setTimeout(imgStudioHideAutocomplete, 120); });
            ta.addEventListener('keydown', (ev) => {
                const popup = document.getElementById('img_ac_popup');
                if (popup && popup.classList.contains('visible') && imgStudioAcMatches.length > 0) {
                    if (ev.key === 'ArrowDown') {
                        ev.preventDefault();
                        imgStudioAcIndex = (imgStudioAcIndex + 1) % imgStudioAcMatches.length;
                        popup.querySelectorAll('.img-studio-ac-item').forEach((el, i) => el.classList.toggle('active', i === imgStudioAcIndex));
                        return;
                    }
                    if (ev.key === 'ArrowUp') {
                        ev.preventDefault();
                        imgStudioAcIndex = (imgStudioAcIndex - 1 + imgStudioAcMatches.length) % imgStudioAcMatches.length;
                        popup.querySelectorAll('.img-studio-ac-item').forEach((el, i) => el.classList.toggle('active', i === imgStudioAcIndex));
                        return;
                    }
                    if (ev.key === 'Tab' || (ev.key === 'Enter' && !ev.ctrlKey && !ev.metaKey)) {
                        ev.preventDefault();
                        imgStudioAcceptAutocomplete(Math.max(0, imgStudioAcIndex));
                        return;
                    }
                    if (ev.key === 'Escape') {
                        ev.preventDefault();
                        imgStudioHideAutocomplete();
                        return;
                    }
                }
                if ((ev.ctrlKey || ev.metaKey) && ev.key === 'Enter') {
                    ev.preventDefault();
                    runPrimaryAction();
                }
                else if (ev.ctrlKey && ev.key === 'ArrowUp') {
                    ev.preventDefault();
                    imgStudioAdjustEmphasis(ta, 0.1);
                }
                else if (ev.ctrlKey && ev.key === 'ArrowDown') {
                    ev.preventDefault();
                    imgStudioAdjustEmphasis(ta, -0.1);
                }
            });
        }
    });
    const seedElForWc = document.getElementById('img_seed');
    if (seedElForWc)
        seedElForWc.addEventListener('input', imgStudioUpdateWildcardPreview);
    // Wave A/B: Quality Profiles & Tiled Upscale badge
    document.querySelectorAll('#img_quality_profiles [data-quality-profile]').forEach((btn) => {
        btn.addEventListener('click', () => imgStudioApplyQualityProfile(btn.getAttribute('data-quality-profile') || 'balanced'));
    });
    const tiledChk = document.getElementById('img_tiled_enable');
    const tiledScale = document.getElementById('img_tiled_scale');
    if (tiledChk)
        tiledChk.addEventListener('change', imgStudioUpdateTiledBadge);
    if (tiledScale)
        tiledScale.addEventListener('input', imgStudioUpdateTiledBadge);
    // C2: Layers drawer buttons
    wireAssist('img_layer_add_raster_btn', () => imgStudioAddLayer('raster'));
    wireAssist('img_layer_add_mask_btn', () => imgStudioAddLayer('mask'));
    wireAssist('img_layer_add_control_btn', () => imgStudioAddLayer('control'));
    wireAssist('img_layer_add_adjust_btn', () => {
        imgStudioEnsureLayers();
        const id = 'layer_' + (imgStudioNextLayerId++);
        imgStudioLayers.push({
            id: id,
            name: 'Adjust ' + (imgStudioNextLayerId - 1),
            type: 'adjustment',
            kind: 'adjustment',
            visible: true,
            opacity: 1.0,
            blend: 'normal',
            isBase: false,
            isBaseMask: false,
            canvas: null,
            layerOp: { kind: 'adjustment', brightness: 0, contrast: 0, saturation: 0, hue_deg: 0, exposure: 0, gamma: 1 },
        });
        imgStudioActiveLayerId = id;
        imgStudioCompositeLayersPreview();
        imgStudioRenderLayersList();
    });
    wireAssist('img_layer_flatten_btn', () => imgStudioFlattenLayersToCanvas());
    wireAssist('img_layer_clear_ai_btn', () => {
        const hasAi = imgStudioLayers.some((l) => l && l.aiGenerated);
        if (!hasAi) {
            imgStudioSetStatus('no AI layers to clear', undefined, false);
            return;
        }
        imgStudioPushUndo();
        imgStudioLayers = imgStudioLayers.filter((l) => !(l && l.aiGenerated));
        if (!imgStudioLayers.some((l) => l && l.id === imgStudioActiveLayerId))
            imgStudioActiveLayerId = 'layer_base';
        imgStudioCanvasRev++;
        imgStudioCompositeLayersPreview();
        imgStudioRenderLayersList();
        imgStudioRenderAiEditChat();
        imgStudioSetStatus('cleared AI layers', undefined, false);
    });
    const cmpBtn = document.getElementById('img_canvas_compare_btn');
    if (cmpBtn) {
        const setBeforeCompare = (on) => {
            imgStudioBeforeCompareActive = !!on;
            cmpBtn.classList.toggle('active', imgStudioBeforeCompareActive);
            cmpBtn.setAttribute('aria-pressed', imgStudioBeforeCompareActive ? 'true' : 'false');
            imgStudioCompositeLayersPreview();
            imgStudioRenderMaskOverlay();
        };
        let cmpHoldTimer = 0;
        let cmpHeld = false;
        cmpBtn.addEventListener('pointerdown', () => {
            cmpHeld = false;
            cmpHoldTimer = setTimeout(() => {
                cmpHeld = true;
                setBeforeCompare(true);
            }, 180);
        });
        const endHold = () => {
            if (cmpHoldTimer) {
                clearTimeout(cmpHoldTimer);
                cmpHoldTimer = 0;
            }
            if (cmpHeld) {
                setBeforeCompare(false);
                cmpHeld = false;
            }
        };
        cmpBtn.addEventListener('pointerup', endHold);
        cmpBtn.addEventListener('pointerleave', endHold);
        cmpBtn.addEventListener('pointercancel', endHold);
        cmpBtn.addEventListener('click', (ev) => {
            if (cmpHeld) {
                ev.preventDefault();
                return;
            }
            setBeforeCompare(!imgStudioBeforeCompareActive);
        });
    }
    wireAssist('img_scan_to_art_btn', () => {
        const negEl = document.getElementById('img_neg_prompt');
        if (negEl) {
            negEl.value = 'sketch, pencil, monochrome, paper texture, scan artifacts';
            imgStudioUserEditedNegPrompt = true;
        }
        let cnNote = 'no matching ControlNet model found';
        const existingCn = Array.isArray(imgStudioCnUnits) ? imgStudioCnUnits.find((u) => u && (u.preprocessor === 'lineart' || u.preprocessor === 'canny' || u.preprocessor === 'scribble')) : null;
        if (existingCn) {
            existingCn.enabled = true;
            existingCn.weight = 0.75;
            existingCn.guidance_start = 0.0;
            existingCn.guidance_end = 0.65;
            cnNote = 'updated ' + existingCn.preprocessor + ' CN unit';
            if (typeof imgStudioRenderCnUnits === 'function')
                imgStudioRenderCnUnits();
        }
        else if (typeof imgStudioAddCnUnit === 'function') {
            const info = typeof imgStudioActiveModelInfo === 'function' ? imgStudioActiveModelInfo() : { arch: '' };
            let pre = 'lineart';
            let bestModel = typeof imgStudioPickBestCnForPreproc === 'function' ? imgStudioPickBestCnForPreproc(pre, info.arch) : '';
            if (!bestModel) {
                pre = 'canny';
                bestModel = typeof imgStudioPickBestCnForPreproc === 'function' ? imgStudioPickBestCnForPreproc(pre, info.arch) : '';
            }
            if (bestModel) {
                imgStudioAddCnUnit({ model: bestModel, preprocessor: pre, weight: 0.75, guidance_start: 0.0, guidance_end: 0.65 });
                cnNote = 'added ' + pre + ' CN (' + bestModel + ')';
            }
        }
        imgStudioSetStatus('Scan-to-Art prompt/CN preset applied (' + cnNote + ') · optional cleanup via /v1/image/ops tone.scan_cleanup', undefined, false);
    });
    let imgStudioLayerModalMode = 'vector';
    const openLayerModal = (mode) => {
        const modal = document.getElementById('img_layer_modal');
        if (!modal)
            return;
        imgStudioLayerModalMode = mode;
        const title = document.getElementById('img_layer_modal_title');
        const nameInp = document.getElementById('img_layer_modal_name');
        const hint = document.getElementById('img_layer_modal_hint');
        const ta = document.getElementById('img_layer_modal_input');
        const err = document.getElementById('img_layer_modal_err');
        if (err) {
            err.textContent = '';
            err.style.display = 'none';
        }
        if (mode === 'svg') {
            if (title) title.textContent = 'Add Sanitized SVG Layer';
            if (nameInp) nameInp.value = 'SVG Layer';
            if (hint) hint.textContent = 'Strict allowlist (max 32 KiB). No <script>, <foreignObject>, on*, external href/url().';
            if (ta) ta.value = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200">\n  <circle cx="100" cy="100" r="60" fill="#38bdf8" fill-opacity="0.5" stroke="#ffffff" stroke-width="4"/>\n</svg>';
        }
        else {
            if (title) title.textContent = 'Add Vector Shapes Layer (JSON)';
            if (nameInp) nameInp.value = 'Vector Layer';
            if (hint) hint.textContent = 'Array of shapes (rect, round_rect, ellipse, line, polygon, polyline, path, text) in normalized 0..1 coords.';
            if (ta) ta.value = '[\n  { "type": "round_rect", "x": 0.1, "y": 0.1, "w": 0.8, "h": 0.2, "radius": 0.04, "fill": "rgba(15,23,42,0.7)", "stroke": "#38bdf8", "stroke_width": 2 },\n  { "type": "text", "x": 0.15, "y": 0.15, "text": "Title", "font_size": 36, "fill": "#ffffff" }\n]';
        }
        modal.classList.add('open');
    };
    const closeLayerModal = () => {
        const modal = document.getElementById('img_layer_modal');
        if (modal)
            modal.classList.remove('open');
    };
    wireAssist('img_layer_add_vector_btn', () => openLayerModal('vector'));
    wireAssist('img_layer_add_svg_btn', () => openLayerModal('svg'));
    wireAssist('img_layer_modal_close_btn', closeLayerModal);
    wireAssist('img_layer_modal_cancel_btn', closeLayerModal);
    wireAssist('img_layer_modal_submit_btn', async () => {
        const ta = document.getElementById('img_layer_modal_input');
        const nameInp = document.getElementById('img_layer_modal_name');
        const err = document.getElementById('img_layer_modal_err');
        const raw = ta ? String(ta.value || '') : '';
        const showErr = (msg) => {
            if (err) {
                err.textContent = msg;
                err.style.display = 'block';
            }
        };
        const base = document.getElementById('img_canvas');
        const bw = base ? base.width : 512;
        const bh = base ? base.height : 512;
        if (imgStudioLayerModalMode === 'svg') {
            const san = imgStudioSanitizeSvg(raw);
            if (!san.ok) {
                showErr(san.error);
                return;
            }
            try {
                const svgImg = await imgStudioRenderSvgToImage(san.svg);
                const out = document.createElement('canvas');
                out.width = bw;
                out.height = bh;
                const octx = out.getContext('2d');
                const op = { kind: 'svg', svg: san.svg, opacity: 1, blend_mode: 'normal', dst_region: { x1: 0, y1: 0, x2: 1, y2: 1 } };
                imgStudioRenderLayerOpToCtx(octx, op, bw, bh, null, svgImg);
                imgStudioEnsureLayers();
                const id = 'layer_' + (imgStudioNextLayerId++);
                imgStudioLayers.push({ id: id, name: (nameInp && nameInp.value.trim()) || 'SVG Layer', type: 'svg', kind: 'svg', visible: true, opacity: 1.0, blend: 'normal', isBase: false, isBaseMask: false, canvas: out, layerOp: op });
                imgStudioActiveLayerId = id;
                imgStudioCompositeLayersPreview();
                imgStudioRenderLayersList();
                closeLayerModal();
            }
            catch (e) {
                showErr(e && e.message ? e.message : String(e));
            }
        }
        else {
            let shapes;
            try {
                shapes = JSON.parse(raw);
            }
            catch (e) {
                showErr('Invalid JSON: ' + (e && e.message ? e.message : String(e)));
                return;
            }
            if (!Array.isArray(shapes) || shapes.length === 0) {
                showErr('Shapes must be a non-empty JSON array.');
                return;
            }
            const out = document.createElement('canvas');
            out.width = bw;
            out.height = bh;
            const octx = out.getContext('2d');
            const op = { kind: 'vector', shapes: shapes, opacity: 1, blend_mode: 'normal', dst_region: { x1: 0, y1: 0, x2: 1, y2: 1 } };
            imgStudioRenderLayerOpToCtx(octx, op, bw, bh, null, null);
            imgStudioEnsureLayers();
            const id = 'layer_' + (imgStudioNextLayerId++);
            imgStudioLayers.push({ id: id, name: (nameInp && nameInp.value.trim()) || 'Vector Layer', type: 'vector', kind: 'vector', visible: true, opacity: 1.0, blend: 'normal', isBase: false, isBaseMask: false, canvas: out, layerOp: op });
            imgStudioActiveLayerId = id;
            imgStudioCompositeLayersPreview();
            imgStudioRenderLayersList();
            closeLayerModal();
        }
    });
    const svgTa = document.getElementById('img_layer_modal_input');
    if (svgTa) {
        svgTa.addEventListener('input', () => {
            const err = document.getElementById('img_layer_modal_err');
            if (!err)
                return;
            if (imgStudioLayerModalMode === 'svg') {
                const san = imgStudioSanitizeSvg(svgTa.value);
                if (!san.ok) {
                    err.textContent = san.error;
                    err.style.display = 'block';
                }
                else {
                    err.textContent = '';
                    err.style.display = 'none';
                }
            }
        });
    }
    wireAssist('img_ref_preview_close_btn', () => {
        const modal = document.getElementById('img_ref_preview_modal');
        if (modal)
            modal.classList.remove('open');
    });
    // Quick Grade & Filters (#img_ops_panel) — every action dispatches via unified imgStudioExecuteEditorOps bus.
    const opNumVal = (id, fb) => imgStudioNumOr((document.getElementById(id) || {}).value, fb);
    const runQuickOp = async (ops, label) => {
        const res = await imgStudioExecuteEditorOps(ops, {});
        if (res.ok && res.appliedOps.length > 0)
            imgStudioSetStatus(label + ' applied', undefined, false);
        else if (res.skippedOps.length > 0)
            imgStudioSetStatus(res.skippedOps[0], undefined, true);
        else if (res.error)
            imgStudioSetStatus(res.error, undefined, res.error !== 'cancelled');
    };
    wireAssist('img_op_wb_apply', () => runQuickOp([{
        op: 'tone.white_balance',
        temp: opNumVal('img_op_wb_temp', 0),
        tint: opNumVal('img_op_wb_tint', 0),
        vibrance: opNumVal('img_op_wb_vibrance', 0),
    }], 'white balance'));
    wireAssist('img_op_lvl_apply', () => runQuickOp([{
        op: 'tone.levels',
        black: opNumVal('img_op_lvl_black', 0),
        gamma: opNumVal('img_op_lvl_gamma', 1),
        white: opNumVal('img_op_lvl_white', 1),
    }], 'levels'));
    wireAssist('img_op_sh_apply', () => runQuickOp([{
        op: 'tone.shadow_highlight',
        shadows: opNumVal('img_op_sh_shadows', 0),
        highlights: opNumVal('img_op_sh_highlights', 0),
    }], 'shadows/highlights'));
    wireAssist('img_op_usm_apply', () => runQuickOp([{
        op: 'fx.sharpen',
        amount: opNumVal('img_op_usm_amount', 0.6),
        radius: opNumVal('img_op_usm_radius', 1.5),
    }], 'unsharp mask'));
    wireAssist('img_op_blur_apply', () => runQuickOp([{
        op: 'fx.blur',
        kind: String((document.getElementById('img_op_blur_kind') || {}).value || 'gaussian'),
        radius: opNumVal('img_op_blur_radius', 4),
    }], 'blur'));
    wireAssist('img_op_vig_apply', () => runQuickOp([{
        op: 'fx.vignette',
        amount: opNumVal('img_op_vig_amount', 0.35),
    }], 'vignette'));
    wireAssist('img_op_ds_apply', () => runQuickOp([{
        op: 'style.set',
        style: 'shadow',
        blur: opNumVal('img_op_ds_blur', 12),
        offset_x: opNumVal('img_op_ds_offset', 8),
        offset_y: opNumVal('img_op_ds_offset', 8),
    }], 'drop shadow'));
    wireAssist('img_op_cutout_apply', () => runQuickOp([{ op: 'sel.subject' }], 'subject cutout'));
    // C5: Regional Zones drawer buttons
    wireAssist('img_zone_add_btn', () => {
        const norm = imgStudioNormalizeZone({ x1: 0.1, y1: 0.1, x2: 0.5, y2: 0.9, prompt: '', weight: 1.0, feather: 0.05 });
        norm.id = 'zone_' + (imgStudioNextZoneId++);
        norm.color = IMG_STUDIO_ZONE_COLORS[(imgStudioNextZoneId - 2) % IMG_STUDIO_ZONE_COLORS.length];
        imgStudioZones.push(norm);
        imgStudioRenderZonesList();
        imgStudioRenderZonesOverlay();
    });
    wireAssist('img_zone_clear_btn', () => {
        imgStudioZones = [];
        imgStudioRenderZonesList();
        imgStudioRenderZonesOverlay();
    });
    // C4: Skeleton Pose Editor Modal wiring
    wireAssist('img_pose_editor_btn', () => imgStudioOpenPoseEditor(null));
    const poseModal = document.getElementById('img_pose_modal');
    const poseCanvas = document.getElementById('img_pose_canvas');
    const closePoseModal = () => imgStudioCloseModal(poseModal, 'visible');
    wireAssist('img_pose_close_btn', closePoseModal);
    if (poseModal)
        poseModal.addEventListener('click', (ev) => { if (ev.target === poseModal)
            closePoseModal(); });
    const posePersonSel = document.getElementById('img_pose_person_sel');
    if (posePersonSel)
        posePersonSel.addEventListener('change', () => {
            imgStudioPoseActivePerson = Math.max(0, Math.min(imgStudioPosePeople.length - 1, parseInt(posePersonSel.value, 10) || 0));
            imgStudioRenderPoseMap(poseCanvas, imgStudioPosePeople, true, imgStudioPoseActivePerson);
        });
    wireAssist('img_pose_add_btn', () => {
        const off = (imgStudioPosePeople.length % 2 === 1) ? 0.18 : -0.18;
        imgStudioPosePeople.push(imgStudioDefaultPosePerson(off));
        imgStudioPoseActivePerson = imgStudioPosePeople.length - 1;
        imgStudioSyncPosePersonSelect();
        imgStudioRenderPoseMap(poseCanvas, imgStudioPosePeople, true, imgStudioPoseActivePerson);
    });
    wireAssist('img_pose_del_btn', () => {
        if (imgStudioPosePeople.length <= 1)
            return;
        imgStudioPosePeople.splice(imgStudioPoseActivePerson, 1);
        imgStudioPoseActivePerson = Math.max(0, imgStudioPoseActivePerson - 1);
        imgStudioSyncPosePersonSelect();
        imgStudioRenderPoseMap(poseCanvas, imgStudioPosePeople, true, imgStudioPoseActivePerson);
    });
    wireAssist('img_pose_mirror_btn', () => {
        const p = imgStudioPosePeople[imgStudioPoseActivePerson];
        if (!p)
            return;
        const mirrored = p.map(([x, y]) => [Math.max(0.02, Math.min(0.98, 1 - x)), y]);
        [[2, 5], [3, 6], [4, 7], [8, 11], [9, 12], [10, 13], [14, 15], [16, 17]].forEach(([a, b]) => {
            if (a < mirrored.length && b < mirrored.length) {
                const tmp = mirrored[a];
                mirrored[a] = mirrored[b];
                mirrored[b] = tmp;
            }
        });
        imgStudioPosePeople[imgStudioPoseActivePerson] = mirrored;
        imgStudioRenderPoseMap(poseCanvas, imgStudioPosePeople, true, imgStudioPoseActivePerson);
    });
    wireAssist('img_pose_reset_btn', () => {
        imgStudioPosePeople[imgStudioPoseActivePerson] = imgStudioDefaultPosePerson(0);
        imgStudioRenderPoseMap(poseCanvas, imgStudioPosePeople, true, imgStudioPoseActivePerson);
    });
    wireAssist('img_pose_dl_btn', () => {
        const url = imgStudioExportPoseDataUrl();
        const a = document.createElement('a');
        a.href = url;
        a.download = 'esv_pose_map.png';
        document.body.appendChild(a);
        a.click();
        a.remove();
    });
    wireAssist('img_pose_apply_btn', () => {
        const url = imgStudioExportPoseDataUrl();
        let unit = imgStudioPoseTargetUnitId ? imgStudioCnUnits.find((u) => u.id === imgStudioPoseTargetUnitId) : null;
        if (unit) {
            unit.image_b64 = url;
            unit.preprocessor = 'none';
            unit.preview_b64 = url.replace(/^data:[^;]+;base64,/, '');
            unit.preview_mime = 'image/png';
        }
        else {
            const info = imgStudioActiveModelInfo();
            const bestModel = imgStudioPickBestCnForPreproc('openpose', info.arch);
            unit = imgStudioAddCnUnit({ model: bestModel, preprocessor: 'none', image_b64: url });
            unit.preview_b64 = url.replace(/^data:[^;]+;base64,/, '');
            unit.preview_mime = 'image/png';
        }
        imgStudioRenderCnUnits();
        closePoseModal();
        imgStudioSetStatus('applied pose map to ControlNet unit', undefined, false);
    });
    if (poseCanvas) {
        const posePt = (ev) => {
            const r = poseCanvas.getBoundingClientRect();
            return { x: Math.max(0.01, Math.min(0.99, (ev.clientX - r.left) / r.width)), y: Math.max(0.01, Math.min(0.99, (ev.clientY - r.top) / r.height)) };
        };
        poseCanvas.addEventListener('pointerdown', (ev) => {
            const pt = posePt(ev);
            let bestP = imgStudioPoseActivePerson;
            let bestK = -1;
            let bestD = 0.045;
            imgStudioPosePeople.forEach((pts, pIdx) => {
                pts.forEach((kp, kIdx) => {
                    const d = Math.hypot(pt.x - kp[0], pt.y - kp[1]);
                    if (d < bestD) {
                        bestD = d;
                        bestP = pIdx;
                        bestK = kIdx;
                    }
                });
            });
            if (bestK >= 0) {
                imgStudioPoseActivePerson = bestP;
                imgStudioPoseDragIdx = bestK;
                imgStudioSyncPosePersonSelect();
                try {
                    poseCanvas.setPointerCapture(ev.pointerId);
                }
                catch (_e) { }
            }
        });
        poseCanvas.addEventListener('pointermove', (ev) => {
            if (imgStudioPoseDragIdx < 0)
                return;
            const pt = posePt(ev);
            const person = imgStudioPosePeople[imgStudioPoseActivePerson];
            if (person && person[imgStudioPoseDragIdx]) {
                person[imgStudioPoseDragIdx] = [pt.x, pt.y];
                imgStudioRenderPoseMap(poseCanvas, imgStudioPosePeople, true, imgStudioPoseActivePerson);
                const hint = document.getElementById('img_pose_hint');
                if (hint)
                    hint.textContent = IMG_STUDIO_POSE_NAMES[imgStudioPoseDragIdx] + ': (' + pt.x.toFixed(2) + ', ' + pt.y.toFixed(2) + ')';
            }
        });
        const stopPoseDrag = () => { imgStudioPoseDragIdx = -1; };
        poseCanvas.addEventListener('pointerup', stopPoseDrag);
        poseCanvas.addEventListener('pointercancel', stopPoseDrag);
    }
    // C7: Rich Gallery Search, Favorites, Tags, Opt-In Session Memory Pin, A/B Modal & ZIP Export
    const galSearch = document.getElementById('img_gallery_search');
    if (galSearch)
        galSearch.addEventListener('input', () => { imgStudioGallerySearch = galSearch.value; imgStudioRenderGallery(); });
    const galFavFilter = document.getElementById('img_gallery_fav_filter');
    if (galFavFilter)
        galFavFilter.addEventListener('change', () => { imgStudioGalleryFavOnly = galFavFilter.checked; imgStudioRenderGallery(); });
    wireAssist('img_gallery_fav_btn', () => {
        const sel = imgStudioSelectedGalleryIdx >= 0 ? imgStudioGallery[imgStudioSelectedGalleryIdx] : null;
        if (!sel)
            return;
        sel.favorite = !sel.favorite;
        if (imgStudioGalleryPersist)
            imgStudioIdbSaveEntry(sel);
        imgStudioRenderGallery();
        imgStudioSyncOutputButtons();
    });
    const galTags = document.getElementById('img_gallery_tags_input');
    if (galTags)
        galTags.addEventListener('change', () => {
            const sel = imgStudioSelectedGalleryIdx >= 0 ? imgStudioGallery[imgStudioSelectedGalleryIdx] : null;
            if (!sel)
                return;
            sel.tags = galTags.value.split(',').map((s) => s.trim()).filter(Boolean);
            if (imgStudioGalleryPersist)
                imgStudioIdbSaveEntry(sel);
            imgStudioRenderGallery();
        });
    const persistChk = document.getElementById('img_gallery_persist_chk');
    const clearDbBtn = document.getElementById('img_gallery_clear_db_btn');
    if (persistChk)
        persistChk.addEventListener('change', async () => {
            imgStudioGalleryPersist = persistChk.checked;
            if (clearDbBtn)
                clearDbBtn.style.display = imgStudioGalleryPersist ? 'inline-flex' : 'none';
            if (imgStudioGalleryPersist) {
                const saved = await imgStudioIdbLoadAll();
                if (saved.length > 0) {
                    const seen = new Set(imgStudioGallery.map((e) => e.id));
                    saved.sort((a, b) => (b.created_at || 0) - (a.created_at || 0)).forEach((e) => {
                        if (e && e.id && e.uri && !seen.has(e.id))
                            imgStudioGallery.push(e);
                    });
                    if (imgStudioGallery.length > IMG_STUDIO_MAX_GALLERY)
                        imgStudioGallery.length = IMG_STUDIO_MAX_GALLERY;
                }
                for (const e of imgStudioGallery)
                    imgStudioIdbSaveEntry(e);
                imgStudioRenderGallery();
                imgStudioSyncOutputButtons();
                imgStudioSetStatus('session memory pin enabled', undefined, false);
            }
            else {
                imgStudioSetStatus('session memory pin disabled', undefined, false);
            }
        });
    if (clearDbBtn)
        clearDbBtn.addEventListener('click', async () => {
            await imgStudioIdbClearAll();
            imgStudioSetStatus('cleared pinned session gallery', undefined, false);
        });
    const abModal = document.getElementById('img_ab_modal');
    const closeAbModal = () => imgStudioCloseModal(abModal, 'visible');
    wireAssist('img_gallery_ab_btn', () => {
        if (imgStudioGallery.length < 2)
            return;
        imgStudioPopulateAbModal();
        imgStudioOpenModal(abModal, 'visible', document.getElementById('img_ab_close_btn'), closeAbModal);
    });
    wireAssist('img_ab_close_btn', closeAbModal);
    if (abModal)
        abModal.addEventListener('click', (ev) => { if (ev.target === abModal)
            closeAbModal(); });
    const abSelA = document.getElementById('img_ab_sel_a');
    const abSelB = document.getElementById('img_ab_sel_b');
    if (abSelA)
        abSelA.addEventListener('change', imgStudioSyncAbPanes);
    if (abSelB)
        abSelB.addEventListener('change', imgStudioSyncAbPanes);
    wireAssist('img_gallery_zip_btn', () => {
        if (imgStudioGallery.length === 0)
            return;
        const files = imgStudioGallery.map((e, i) => ({
            name: 'esv_' + String(i + 1).padStart(2, '0') + '_seed_' + (e.seed !== null ? e.seed : 0) + '.' + imgStudioSafeFmt(e.fmt),
            data: imgStudioBase64ToBytes(e.b64),
        }));
        const zipBytes = imgStudioBuildZip(files);
        imgStudioDownloadBlob(new Blob([zipBytes], { type: 'application/zip' }), 'esv_gallery.zip');
        imgStudioSetStatus('exported ' + files.length + ' image(s) to ZIP', undefined, false);
    });
    // C9: Saved Recipes (session memory JSON only — zero disk writes, zero images)
    wireAssist('img_recipe_save_btn', () => {
        const nameEl = document.getElementById('img_recipe_name');
        const nm = nameEl ? nameEl.value.trim() : '';
        if (!nm) {
            imgStudioSetStatus('enter recipe name', undefined, true);
            return;
        }
        const p = imgStudioBuildPayload(false);
        const bindArch = !!(document.getElementById('img_recipe_bind_arch') || {}).checked;
        if (bindArch) {
            const info = imgStudioActiveModelInfo();
            p.arch = info.rawArch || info.arch;
        }
        const safe = imgStudioSanitizeRecipeParams(p);
        const existingIdx = imgStudioRecipes.findIndex((r) => r.name === nm);
        const rec = { name: nm, params: safe, updated_at: Date.now() };
        if (existingIdx >= 0)
            imgStudioRecipes[existingIdx] = rec;
        else
            imgStudioRecipes.push(rec);
        imgStudioSaveRecipesStorage();
        imgStudioRenderRecipesSelect();
        imgStudioSetStatus('saved recipe "' + nm + '"', undefined, false);
    });
    wireAssist('img_recipe_apply_btn', () => {
        const sel = document.getElementById('img_recipe_select');
        const idx = sel ? parseInt(sel.value, 10) : -1;
        if (idx >= 0 && idx < imgStudioRecipes.length)
            imgStudioApplyRecipe(imgStudioRecipes[idx]);
    });
    wireAssist('img_recipe_rename_btn', () => {
        const sel = document.getElementById('img_recipe_select');
        const nameEl = document.getElementById('img_recipe_name');
        const idx = sel ? parseInt(sel.value, 10) : -1;
        const nn = nameEl ? nameEl.value.trim() : '';
        if (idx >= 0 && idx < imgStudioRecipes.length && nn) {
            imgStudioRecipes[idx].name = nn;
            imgStudioRecipes[idx].updated_at = Date.now();
            imgStudioSaveRecipesStorage();
            imgStudioRenderRecipesSelect();
        }
    });
    wireAssist('img_recipe_delete_btn', () => {
        const sel = document.getElementById('img_recipe_select');
        const idx = sel ? parseInt(sel.value, 10) : -1;
        if (idx >= 0 && idx < imgStudioRecipes.length) {
            imgStudioRecipes.splice(idx, 1);
            imgStudioSaveRecipesStorage();
            imgStudioRenderRecipesSelect();
        }
    });
    wireAssist('img_recipe_export_btn', () => {
        const clean = imgStudioRecipes.map((r) => ({ name: r.name, params: imgStudioSanitizeRecipeParams(r.params), updated_at: r.updated_at }));
        imgStudioDownloadBlob(new Blob([JSON.stringify(clean, null, 2)], { type: 'application/json' }), 'esv_recipes.json');
    });
    const recImp = document.getElementById('img_recipe_import_file');
    if (recImp)
        recImp.addEventListener('change', () => {
            const f = recImp.files && recImp.files[0];
            if (!f)
                return;
            if (f.size > 2 * 1024 * 1024) {
                imgStudioShowError('Recipes JSON exceeds 2 MiB limit.');
                recImp.value = '';
                return;
            }
            const rd = new FileReader();
            rd.onload = () => {
                try {
                    const parsed = JSON.parse(String(rd.result || '[]'));
                    const arr = Array.isArray(parsed) ? parsed : [parsed];
                    let added = 0;
                    arr.forEach((r) => {
                        if (r && r.name && r.params && typeof r.params === 'object' && !Array.isArray(r.params)) {
                            imgStudioRecipes.push({ name: String(r.name), params: imgStudioSanitizeRecipeParams(r.params), updated_at: Date.now() });
                            added++;
                        }
                    });
                    imgStudioSaveRecipesStorage();
                    imgStudioRenderRecipesSelect();
                    imgStudioSetStatus('imported ' + added + ' recipe(s) (params only)', undefined, false);
                }
                catch (_e) {
                    imgStudioShowError('Invalid recipes JSON file.');
                }
                recImp.value = '';
            };
            rd.readAsText(f);
        });
    // C11: Client-Side Batch Multi-File Edit Queue & ZIP Download
    const renderBatchTable = () => {
        const tb = document.getElementById('img_batch_tbody');
        const stBtn = document.getElementById('img_batch_start_btn');
        const zipBtn = document.getElementById('img_batch_zip_btn');
        const clrBtn = document.getElementById('img_batch_clear_btn');
        const hasDone = imgStudioBatchQueue.some((it) => it.status === 'done' && it.outBytes);
        if (stBtn)
            stBtn.disabled = imgStudioBatchQueueRunning || imgStudioBatchQueue.length === 0;
        if (zipBtn)
            zipBtn.disabled = !hasDone;
        if (clrBtn)
            clrBtn.disabled = imgStudioBatchQueueRunning || imgStudioBatchQueue.length === 0;
        if (!tb)
            return;
        tb.innerHTML = '';
        if (imgStudioBatchQueue.length === 0) {
            const tr = document.createElement('tr');
            const td = document.createElement('td');
            td.colSpan = 4;
            td.className = 'meta';
            td.textContent = 'No files queued.';
            tr.appendChild(td);
            tb.appendChild(tr);
            return;
        }
        imgStudioBatchQueue.forEach((it, idx) => {
            const tr = document.createElement('tr');
            tr.append(imgStudioMkTd(String(idx + 1), 'mono'), imgStudioMkTd(it.file.name, ''), imgStudioMkTd(it.status, 'mono'), imgStudioMkTd(it.detail || '', 'meta'));
            tb.appendChild(tr);
        });
    };
    const enqueueBatchFiles = (fileList) => {
        Array.from(fileList || []).forEach((f) => {
            if (f && imgStudioIsAllowedMime(f.type))
                imgStudioBatchQueue.push({ file: f, status: 'queued', detail: imgStudioFormatBytes(f.size), outBytes: null, outName: '' });
        });
        renderBatchTable();
    };
    const batchFilesEl = document.getElementById('img_batch_files');
    if (batchFilesEl)
        batchFilesEl.addEventListener('change', () => { enqueueBatchFiles(batchFilesEl.files); batchFilesEl.value = ''; });
    const batchDrop = document.getElementById('img_batch_drop');
    if (batchDrop) {
        batchDrop.addEventListener('dragover', (ev) => { ev.preventDefault(); batchDrop.classList.add('drag-over'); });
        batchDrop.addEventListener('dragleave', () => batchDrop.classList.remove('drag-over'));
        batchDrop.addEventListener('drop', (ev) => {
            ev.preventDefault();
            batchDrop.classList.remove('drag-over');
            if (ev.dataTransfer && ev.dataTransfer.files)
                enqueueBatchFiles(ev.dataTransfer.files);
        });
    }
    wireAssist('img_batch_cancel_btn', () => { imgStudioBatchQueueCancel = true; });
    wireAssist('img_batch_clear_btn', () => {
        imgStudioBatchQueue = [];
        const bar = document.getElementById('img_batch_progress_bar');
        const st = document.getElementById('img_batch_status');
        if (bar)
            bar.style.width = '0%';
        if (st)
            st.textContent = 'idle';
        renderBatchTable();
    });
    wireAssist('img_batch_zip_btn', () => {
        const files = imgStudioBatchQueue.filter((it) => it.status === 'done' && it.outBytes).map((it) => ({ name: it.outName, data: it.outBytes }));
        if (files.length === 0)
            return;
        imgStudioDownloadBlob(new Blob([imgStudioBuildZip(files)], { type: 'application/zip' }), 'esv_batch_output.zip');
    });
    wireAssist('img_batch_start_btn', async () => {
        if (imgStudioBatchQueueRunning || imgStudioGenerating || imgStudioGridRunning || imgStudioBatchQueue.length === 0)
            return;
        imgStudioBatchQueueRunning = true;
        imgStudioBatchQueueCancel = false;
        imgStudioSetBusy(true, 'Running batch queue...');
        const cancelBtn = document.getElementById('img_batch_cancel_btn');
        const bar = document.getElementById('img_batch_progress_bar');
        const st = document.getElementById('img_batch_status');
        const mode = (document.getElementById('img_batch_mode') || {}).value || 'edit';
        const fmtSelVal = (document.getElementById('img_format') || {}).value || 'png';
        if (cancelBtn)
            cancelBtn.disabled = false;
        renderBatchTable();
        try {
            for (let i = 0; i < imgStudioBatchQueue.length; i++) {
                const it = imgStudioBatchQueue[i];
                if (imgStudioBatchQueueCancel) {
                    it.status = 'cancelled';
                    continue;
                }
                it.status = 'processing';
                renderBatchTable();
                if (st)
                    st.textContent = 'Processing ' + (i + 1) + '/' + imgStudioBatchQueue.length + ' · ' + it.file.name;
                try {
                    const dataUrl = await new Promise((res, rej) => {
                        const rd = new FileReader();
                        rd.onload = () => res(String(rd.result || ''));
                        rd.onerror = rej;
                        rd.readAsDataURL(it.file);
                    });
                    let resp;
                    const qAbort = imgStudioBeginAbortableOp();
                    try {
                        if (mode === 'postprocess') {
                            resp = await reqJson('/v1/image/postprocess', 'POST', JSON.stringify(imgStudioPostprocPayload(dataUrl)), qAbort ? qAbort.signal : undefined);
                        }
                        else {
                            const p = imgStudioBuildPayload(true);
                            p.prompt = imgStudioExpandWildcards(p.prompt, p.seed);
                            p.negative_prompt = imgStudioExpandWildcards(p.negative_prompt, p.seed);
                            p.image_b64 = dataUrl;
                            p.strength = imgStudioNumOr((document.getElementById('img_edit_strength') || {}).value, 0.75);
                            collectMaskEditFields(p);
                            resp = await reqJson('/v1/images/edits', 'POST', JSON.stringify(p), qAbort ? qAbort.signal : undefined);
                        }
                    }
                    finally {
                        imgStudioEndAbortableOp(qAbort);
                    }
                    const outItem = (resp && resp.data && resp.data[0]) ? resp.data[0] : null;
                    const outB64 = (outItem && outItem.b64_json) || (resp && resp.image_b64) || '';
                    if (!outB64)
                        throw new Error('empty image response');
                    it.outBytes = imgStudioBase64ToBytes(outB64);
                    const respMime = (outItem && outItem.mime_type) || (resp && resp.mime_type) || '';
                    const ext = imgStudioMimeToExt(respMime, mode === 'postprocess' ? 'png' : fmtSelVal);
                    const base = it.file.name.replace(/\.[^.]+$/, '');
                    it.outName = String(i + 1).padStart(2, '0') + '_' + base + '_out.' + ext;
                    it.status = 'done';
                    it.detail = imgStudioFormatBytes(it.outBytes.length);
                }
                catch (e) {
                    if (e && e.name === 'AbortError') {
                        it.status = 'cancelled';
                        it.detail = 'cancelled';
                        break;
                    }
                    it.status = 'error';
                    it.detail = e && e.message ? e.message : String(e);
                }
                if (bar)
                    bar.style.width = Math.round(((i + 1) / imgStudioBatchQueue.length) * 100) + '%';
                renderBatchTable();
            }
        }
        finally {
            imgStudioBatchQueueRunning = false;
            imgStudioSetBusy(false);
            if (cancelBtn)
                cancelBtn.disabled = true;
            if (st)
                st.textContent = imgStudioBatchQueueCancel ? 'cancelled' : 'done';
            renderBatchTable();
        }
    });
    // Wave A/B: Post-Process / Extras & Loopback
    wireAssist('img_pp_run_btn', async () => {
        if (!imgStudioLastOutputUri || imgStudioGenerating)
            return;
        imgStudioShowError('');
        imgStudioSetBusy(true, 'Running post-process...');
        const ppAbort = imgStudioBeginAbortableOp();
        try {
            const body = imgStudioPostprocPayload(imgStudioLastOutputUri);
            const r = await reqJson('/v1/image/postprocess', 'POST', JSON.stringify(body), ppAbort ? ppAbort.signal : undefined);
            const b64 = (r && r.image_b64) || (r && r.data && r.data[0] && r.data[0].b64_json) || '';
            if (b64) {
                const mime = (r && r.mime_type) || 'image/png';
                const ext = imgStudioMimeToExt(mime, 'png');
                imgStudioRenderResult({ model: 'postprocess', stateless: true, width: r.width, height: r.height, data: [{ b64_json: b64, mime_type: mime, width: r.width, height: r.height }] }, ext, imgStudioLastParams);
                imgStudioSetStatus('post-process done', undefined, false);
            }
        }
        catch (e) {
            if (e && e.name === 'AbortError') {
                imgStudioSetStatus('cancelled', undefined, false);
            }
            else {
                imgStudioLastGenError = true;
                const msg = e && e.message ? e.message : String(e);
                imgStudioSetStatus('post-process err', undefined, true);
                imgStudioShowError('Post-Process: ' + msg);
            }
        }
        finally {
            imgStudioEndAbortableOp(ppAbort);
            imgStudioSetBusy(false);
        }
    });
    wireAssist('img_lb_run_btn', async () => {
        if (imgStudioGenerating)
            return;
        const srcUri = imgStudioLastOutputUri || imgStudioCanvasB64();
        if (!srcUri)
            return;
        imgStudioShowError('');
        imgStudioSetBusy(true, 'Running loopback pass...');
        startImgProgress();
        const lbAbort = imgStudioBeginAbortableOp();
        try {
            const p = imgStudioBuildPayload(true);
            p.image_b64 = srcUri;
            p.iterations = imgStudioIntOr((document.getElementById('img_lb_iters') || {}).value, 4);
            p.denoise_decay = imgStudioNumOr((document.getElementById('img_lb_decay') || {}).value, 0.95);
            p.zoom_per_pass = imgStudioNumOr((document.getElementById('img_lb_zoom') || {}).value, 1.0);
            p.rotate_deg_per_pass = imgStudioNumOr((document.getElementById('img_lb_rotate') || {}).value, 0);
            p.color_lock = !!(document.getElementById('img_lb_color_lock') || {}).checked;
            const r = await reqJson('/v1/image/loopback', 'POST', JSON.stringify(p), lbAbort ? lbAbort.signal : undefined);
            imgStudioRenderResult(r, p.output_format, p);
            imgStudioSetStatus('loopback done', undefined, false);
            stopImgProgress('done', 100);
        }
        catch (e) {
            if (e && e.name === 'AbortError') {
                imgStudioSetStatus('cancelled', undefined, false);
                stopImgProgress('cancelled', 0);
            }
            else {
                imgStudioLastGenError = true;
                const msg = e && e.message ? e.message : String(e);
                imgStudioSetStatus('loopback err', undefined, true);
                imgStudioShowError('Loopback: ' + msg);
                stopImgProgress('error', 0);
            }
        }
        finally {
            imgStudioEndAbortableOp(lbAbort);
            imgStudioSetBusy(false);
        }
    });
    // C12: Keyboard Shortcuts Cheat-Sheet Modal & Global Keymap
    const scModal = document.getElementById('img_shortcuts_modal');
    const toggleScModal = (force) => {
        if (!scModal)
            return;
        const next = force !== undefined ? !!force : !scModal.classList.contains('visible');
        if (next)
            imgStudioOpenModal(scModal, 'visible', document.getElementById('img_shortcuts_close_btn'), () => toggleScModal(false));
        else
            imgStudioCloseModal(scModal, 'visible');
    };
    wireAssist('img_shortcuts_btn', () => toggleScModal());
    wireAssist('img_shortcuts_close_btn', () => toggleScModal(false));
    if (scModal)
        scModal.addEventListener('click', (ev) => { if (ev.target === scModal)
            toggleScModal(false); });
    const isTypingTarget = (el) => {
        if (!el)
            return false;
        const tag = (el.tagName || '').toLowerCase();
        return tag === 'input' || tag === 'textarea' || tag === 'select' || !!el.isContentEditable;
    };
    document.addEventListener('keydown', (ev) => {
        const tab = document.getElementById('tab-image');
        if (!tab || !tab.classList.contains('active'))
            return;
        if (ev.key === 'Tab' && imgStudioActiveModal) {
            const focusables = imgStudioModalFocusable(imgStudioActiveModal);
            if (focusables.length > 0) {
                const first = focusables[0];
                const last = focusables[focusables.length - 1];
                const outside = !imgStudioActiveModal.contains(document.activeElement);
                if (ev.shiftKey && (outside || document.activeElement === first)) {
                    ev.preventDefault();
                    last.focus();
                }
                else if (!ev.shiftKey && (outside || document.activeElement === last)) {
                    ev.preventDefault();
                    first.focus();
                }
            }
            return;
        }
        if (ev.key === 'Escape') {
            if (imgStudioActiveModalClose)
                imgStudioActiveModalClose();
            closePoseModal();
            closeAbModal();
            toggleScModal(false);
            imgStudioHideAutocomplete();
            if (imgStudioLassoPts.length > 0) {
                imgStudioLassoPts = [];
                imgStudioLassoHoverPt = null;
                renderLassoPreview();
            }
            pcCancelActive();
            return;
        }
        if (isTypingTarget(document.activeElement))
            return;
        if (ev.key === ' ') {
            if (!imgStudioSpaceHeld) {
                imgStudioSpaceHeld = true;
                imgStudioApplyViewTransform();
            }
            return;
        }
        if (ev.key === 'Enter' && imgStudioPcTool === 'sel_lasso' && imgStudioPcLassoPts.length >= 3) {
            ev.preventDefault();
            pcCloseLasso();
            return;
        }
        if (ev.key === 'Enter' && imgStudioTool === 'lasso' && imgStudioLassoPts.length >= 3) {
            ev.preventDefault();
            closeLassoPolygon();
            return;
        }
        if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === 'z') {
            ev.preventDefault();
            const btn = document.getElementById(ev.shiftKey ? 'img_canvas_redo' : 'img_canvas_undo');
            if (btn && !btn.disabled)
                btn.click();
            return;
        }
        if (ev.key === '[') {
            if (imgStudioPcTool !== 'mask' && pcPaintTools.has(imgStudioPcTool)) {
                pcAdjustBrushSize(-4);
            }
            else if (brushSize) {
                brushSize.value = String(Math.max(1, (parseInt(brushSize.value, 10) || 8) - 4));
                if (brushVal)
                    brushVal.textContent = brushSize.value + 'px';
            }
        }
        else if (ev.key === ']') {
            if (imgStudioPcTool !== 'mask' && pcPaintTools.has(imgStudioPcTool)) {
                pcAdjustBrushSize(4);
            }
            else if (brushSize) {
                brushSize.value = String(Math.min(96, (parseInt(brushSize.value, 10) || 8) + 4));
                if (brushVal)
                    brushVal.textContent = brushSize.value + 'px';
            }
        }
        else if (ev.key === '0') {
            imgStudioResetViewZoom();
        }
        else if (ev.key === '?') {
            ev.preventDefault();
            toggleScModal();
        }
        else if (!ev.ctrlKey && !ev.metaKey && !ev.altKey) {
            const k = ev.key.toLowerCase();
            if (k === 'b' || k === 'e' || k === 'i' || k === 'l') {
                if (imgStudioPcTool !== 'mask')
                    imgStudioSetPcTool('mask');
                if (k === 'b')
                    setActiveTool('draw');
                else if (k === 'e')
                    setActiveTool('erase');
                else if (k === 'i')
                    setActiveTool('eyedropper');
                else if (k === 'l')
                    setActiveTool('lasso');
            }
            else if (k === 'c') {
                const cmpSel = document.getElementById('img_compare_mode');
                imgStudioCompareMode = imgStudioCompareMode === 'off' ? 'canvas' : 'off';
                if (cmpSel)
                    cmpSel.value = imgStudioCompareMode;
                imgStudioUpdateCompareView();
            }
        }
    });
    document.addEventListener('keyup', (ev) => {
        if (ev.key === ' ' && imgStudioSpaceHeld) {
            imgStudioSpaceHeld = false;
            imgStudioApplyViewTransform();
        }
    });
    window.addEventListener('blur', () => {
        if (imgStudioSpaceHeld) {
            imgStudioSpaceHeld = false;
            imgStudioApplyViewTransform();
        }
    });
    imgStudioEnsureLayers();
    imgStudioRenderLayersList();
    imgStudioRenderZonesList();
    imgStudioLoadRecipes();
    imgStudioUpdateTiledBadge();
    imgStudioUpdateWildcardPreview();
    imgStudioScheduleTokenCount();
    imgStudioUpdateCnCount();
    imgStudioUpdateLoraCount();
    imgStudioUpdateStageBadge();
    imgStudioUpdateMaskBadge();
    imgStudioUpdateDimsAndTips();
    imgStudioSetWorkflow('txt2img');
    imgStudioRenderGallery();
    imgStudioSyncOutputButtons();
    imgStudioLoadCatalogs();
    imgStudioCheckPromptAssistStatus();
}
document.addEventListener('DOMContentLoaded', () => {
    wire();
    wireImageStudio();
    loadKnobs();
    pollAll();
    loadModels();
});
