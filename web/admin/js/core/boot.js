import { CLUSTER_HOSTS_STORAGE_KEY, copyToClipboard, DEFAULT_HOSTS, el, esvConnectSseStream, esvIsSurfaceVisible, esvRecordPollSuccess, esvSseState, esvStopSseStream, esvSyncFallbackPoller, flashButtonLabel, logLine, readStoredKey, reqJson, reqRaw, writeStoredKey } from './api-sse.js';
import { state } from '../store/state.js';
import { wireImageStudio } from '../studio/pro/studio-init.js';
import { ingestDroppedFiles } from '../tabs/chat-attachments.js';
import { clearChat, continueMidThink, createNewChat, interjectChat, loadChatSessions, renderSessionList, saveChatSessions, sendChat, updateContextFillBar } from '../tabs/chat.js';
import { closeArtifactPreview, openArtifactPreview } from '../tabs/chat-markdown.js';
import { buildConnectSnippet, loadBenchDvr, loadBenchmark, loadDebugInspector, loadModels, loadStatus, loadTelemetry, pollAll, renderBenchDvr, renderBenchDvrDiff, renderConnectPanel, renderMetricsTable, renderSmPhaseGrid, reschedule, resetKernelCoverage, runQuickBench, saveBenchDvr, showPollStatus, updateSiliconStrip } from '../tabs/metrics-telemetry.js';
import { applyLayoutMode, esvMountAllOverlaysToRoot, nextLayoutMode, readLayoutMode, switchTab, syncEdgeAutoAttr } from '../tabs/overview.js';
import { applyKnobFilters, applyKnobs, clearPrefixKvCache, loadKnobs, reallocateCapacity, resetToBootDefaults, setLoop, toggleProfileStages } from '../tabs/settings-knobs.js';
import { traceTmReschedulePoll, traceTmState, wireTraceTreemap } from '../tabs/trace-treemap.js';

// ---------- boot & event wiring ----------
let d9ResidencyInitialLoaded = false;
function maybeLoadD9ResidencyOnce() {
    if (d9ResidencyInitialLoaded)
        return;
    const resOut = document.getElementById('d9_res_out');
    if (resOut && esvIsSurfaceVisible(resOut)) {
        d9ResidencyInitialLoaded = true;
        void renderD9Residency('assess');
    }
}
export function wire() {
    // Tabs
    document.querySelectorAll('.tab-btn').forEach((btn) => {
        btn.addEventListener('click', () => {
            const tab = btn.dataset['tab'] || 'overview';
            switchTab(tab);
            if (tab === 'metrics' && state.lastMetrics !== null) {
                renderMetricsTable(state.lastMetrics, state.lastMetricsPrev, state.lastMetricsDt);
            }
            maybeLoadD9ResidencyOnce();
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
        esvRecordPollSuccess();
        loadKnobs();
        pollAll();
        loadModels();
    });
    el('apikey_clear').addEventListener('click', () => {
        keyInput.value = '';
        writeStoredKey('');
        logLine('session API key cleared');
        renderConnectPanel();
        esvRecordPollSuccess();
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
    const clearCacheBtn = document.getElementById('clear_cache_btn');
    if (clearCacheBtn !== null) {
        clearCacheBtn.addEventListener('click', clearPrefixKvCache);
    }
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
            state.activeConnectAgent = btn.dataset['agent'] || 'claude';
            document.querySelectorAll('#connect_tabs .connect-tab').forEach((b) => {
                const isActive = b === btn;
                b.classList.toggle('active', isActive);
                b.setAttribute('aria-selected', isActive ? 'true' : 'false');
            });
            renderConnectPanel();
        });
    });
    const connectReveal = document.getElementById('connect_reveal');
    if (connectReveal !== null) {
        connectReveal.addEventListener('click', () => {
            state.connectRevealKey = !state.connectRevealKey;
            connectReveal.textContent = state.connectRevealKey ? 'Hide Key' : 'Reveal Key';
            renderConnectPanel();
        });
    }
    const connectCopy = document.getElementById('connect_copy');
    if (connectCopy !== null) {
        connectCopy.addEventListener('click', () => {
            copyToClipboard(buildConnectSnippet(state.activeConnectAgent, true)).then((ok) => {
                flashButtonLabel(connectCopy, ok ? 'Copied!' : 'Failed', 'Copy Snippet');
            });
        });
    }
    renderConnectPanel();
    // Knob search & category pills
    el('knob_search').addEventListener('input', applyKnobFilters);
    document.querySelectorAll('#knob_cats .cat-pill').forEach((pill) => {
        pill.addEventListener('click', () => {
            state.activeKnobCat = pill.dataset['cat'] || 'All';
            document.querySelectorAll('#knob_cats .cat-pill').forEach((p) => {
                p.classList.toggle('active', p === pill);
            });
            applyKnobFilters();
        });
    });
    // Metrics & Status tab controls
    el('metrics_search').addEventListener('input', () => {
        if (state.lastMetrics !== null) {
            renderMetricsTable(state.lastMetrics, state.lastMetricsPrev, state.lastMetricsDt);
        }
    });
    el('refresh_status').addEventListener('click', () => { void loadStatus({ skipCudaVramFallback: true }); });
    el('refresh_models').addEventListener('click', loadModels);
    el('clear_ring').addEventListener('click', () => {
        el('ring').textContent = '';
    });
    document.querySelectorAll('#debug_tabs .connect-tab').forEach((btn) => {
        btn.addEventListener('click', () => {
            state.activeDebugEndpoint = btn.dataset['debug'] || '/debug/traces/recent';
            document.querySelectorAll('#debug_tabs .connect-tab').forEach((b) => {
                const isActive = b === btn;
                b.classList.toggle('active', isActive);
                b.setAttribute('aria-selected', isActive ? 'true' : 'false');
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
            state.benchDvrHistory = [];
            saveBenchDvr();
            renderBenchDvr();
        });
    }
    loadBenchDvr();
    updateSiliconStrip(null);
    renderSmPhaseGrid(0, 0, 0);
    el('chat_stop').addEventListener('click', () => {
        if (state.activeChatAbort !== null) {
            state.activeChatAbort.abort();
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
        else if (state.currentArtifactCode.length > 0) {
            openArtifactPreview(state.currentArtifactCode, state.currentArtifactLang);
        }
    });
    const artCopy = el('artifact_copy');
    artCopy.addEventListener('click', () => {
        copyToClipboard(state.currentArtifactCode).then((ok) => {
            flashButtonLabel(artCopy, ok ? 'Copied!' : 'Failed', 'Copy');
        });
    });
    loadChatSessions();
    wireClusterControlPlane();
    document.addEventListener('visibilitychange', () => {
        if (document.hidden) {
            esvStopSseStream();
            esvSyncFallbackPoller();
            if (state.statusClockTimer !== 0) {
                clearInterval(state.statusClockTimer);
                state.statusClockTimer = 0;
            }
            if (traceTmState.timerId !== null) {
                clearInterval(traceTmState.timerId);
                traceTmState.timerId = null;
            }
            showPollStatus();
        }
        else {
            if (!state.paused) {
                esvSseState.attempts = 0;
                esvSseState.usingFallback = false;
                esvRecordPollSuccess();
                void pollAll();
                void esvConnectSseStream();
            }
            if (state.statusClockTimer === 0) {
                state.statusClockTimer = setInterval(showPollStatus, 1000);
            }
            traceTmReschedulePoll();
            showPollStatus();
        }
    });
    if (!document.hidden && state.statusClockTimer === 0) {
        state.statusClockTimer = setInterval(showPollStatus, 1000);
    }
    reschedule();
}
export const d9State = {
    replicas: [
        { id: 0, gpu: 0, cpus: [0, 1, 2, 3], healthy: true, warmPrefixes: {}, shmArenaVer: 1 },
        { id: 1, gpu: 1, cpus: [4, 5, 6, 7], healthy: true, warmPrefixes: {}, shmArenaVer: 1 },
    ],
};
export function renderD9TpPlan() {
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
        mode: 'offline_estimate',
        world_size: world,
        collective_backend: backend,
        pairwise_min_bw_gbps: bwGbps,
        est_allreduce_us: Number(allreduceUs.toFixed(2)),
        lm_head_vocab_shard: vocabShard,
        ring_order: Array.from({ length: world }, (_v, i) => i),
    }, null, 2);
    if (stEl)
        stEl.textContent = 'offline-estimate (tp=' + world + ')';
}
export function renderD9PpPlan() {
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
        mode: 'offline_estimate',
        max_gpus_supported: 16,
        shards: shards,
        tcp_stage_range: stageEl.value.trim() || '0:32',
        dual_stage_cache_sync: 'hmac-sha256-monotonic-seq',
    }, null, 2);
    if (stEl)
        stEl.textContent = 'offline-estimate (pp=' + effDevs.length + ')';
}
export function renderD9EpPlan() {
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
        mode: 'offline_estimate',
        protocol: 'UniEP-Q8',
        gpus: gpus,
        experts_per_gpu: perGpu,
        q8_bandwidth_saving_pct: 48.4,
        nvme_to_vram_driver: p2pPath,
        bar1_alignment_bytes: 4096,
    }, null, 2);
    if (stEl)
        stEl.textContent = 'offline-estimate (ep=' + gpus + ')';
}
export function renderD9DpRoute(triggerFailover) {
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
        mode: 'offline_estimate',
        prefix_hash: prefix,
        simulated_backend: picked ? 'replica-' + picked.id : 'standby-secondary (simulated failover)',
        prefix_affinity_hit: Boolean(warm),
        simulated_failover: !picked,
        shm_expert_arena: '/dev/shm/esv_expert_arena',
        disjoint_cpu_masks: d9State.replicas.map((r) => ({ replica: r.id, cpus: r.cpus, healthy: r.healthy })),
    }, null, 2);
    if (stEl)
        stEl.textContent = picked ? 'offline-estimate (replica-' + picked.id + ')' : 'offline-estimate (sim-failover)';
}
export function renderD91p1d() {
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
        mode: 'offline_estimate',
        transport: tr,
        prompt_tokens: toks,
        kv_transfer_ms: Number(xferMs.toFixed(2)),
        decode_interference_saved_ms: Number(saveMs.toFixed(2)),
        should_disaggregate: shouldDisagg,
        cluster_control_auth: 'hmac-sha256-nonce-verified',
    }, null, 2);
    if (stEl)
        stEl.textContent = shouldDisagg ? 'offline-estimate (disagg)' : 'offline-estimate (colocated)';
}
export async function renderD9Residency(action) {
    const modelEl = document.getElementById('d9_res_model');
    const vramEl = document.getElementById('d9_res_vram_gib');
    const outEl = document.getElementById('d9_res_out');
    const stEl = document.getElementById('d9_res_status');
    if (!vramEl || !outEl)
        return;
    const reserveGib = Math.max(0.5, parseFloat(vramEl.value || '1.5') || 1.5);
    if (action === 'vram') {
        if (stEl)
            stEl.textContent = 'updating /v1/vram...';
        try {
            const live = await reqJson('/v1/vram', 'POST', JSON.stringify({ vram_reserve_gib: reserveGib, non_draining: true }));
            if (stEl)
                stEl.textContent = 'live: vram updated';
            outEl.textContent = JSON.stringify({
                item: 'D9-06',
                action: 'vram',
                endpoint: 'POST /v1/vram',
                live_response: live,
            }, null, 2);
        }
        catch (err) {
            const msg = err && err.message ? err.message : String(err);
            if (stEl)
                stEl.textContent = 'error: /v1/vram failed';
            outEl.textContent = JSON.stringify({
                item: 'D9-06',
                action: 'vram',
                endpoint: 'POST /v1/vram',
                ok: false,
                error: msg,
            }, null, 2);
        }
        return;
    }
    if (action === 'reallocate') {
        if (stEl)
            stEl.textContent = 'reallocating KV...';
        try {
            const live = await reqJson('/admin/reallocate', 'POST', JSON.stringify({ vram_reserve_gib: reserveGib }));
            if (stEl)
                stEl.textContent = 'live: reallocated';
            outEl.textContent = JSON.stringify({
                item: 'D9-06',
                action: 'reallocate',
                endpoint: 'POST /admin/reallocate',
                live_response: live,
            }, null, 2);
        }
        catch (err) {
            const msg = err && err.message ? err.message : String(err);
            if (stEl)
                stEl.textContent = 'error: /admin/reallocate failed';
            outEl.textContent = JSON.stringify({
                item: 'D9-06',
                action: 'reallocate',
                endpoint: 'POST /admin/reallocate',
                ok: false,
                error: msg,
            }, null, 2);
        }
        return;
    }
    if (stEl)
        stEl.textContent = 'querying live /v1/vram + /v1/status...';
    try {
        const [vramRes, statusRes] = await Promise.all([
            reqJson('/v1/vram', 'GET'),
            reqJson('/v1/status', 'GET'),
        ]);
        const activeModel = (statusRes && (statusRes.served_name || statusRes.model)) || 'unknown';
        if (modelEl)
            modelEl.value = activeModel;
        const totalMb = Number(vramRes && vramRes.vram_total_mb) || 0;
        const usedMb = Number(vramRes && vramRes.vram_used_mb) || 0;
        const freeMb = Number(vramRes && vramRes.vram_free_mb) || 0;
        const freeGib = freeMb / 1024.0;
        const headroomGib = Number((freeGib - reserveGib).toFixed(2));
        const verdict = totalMb <= 0 ? 'vram_unmeasured' : headroomGib >= 0 ? 'within_live_vram' : 'exceeds_live_free_vram';
        if (stEl)
            stEl.textContent = 'live: ' + activeModel + ' (' + verdict + ')';
        outEl.textContent = JSON.stringify({
            item: 'D9-06',
            action: 'assess',
            source: 'live (/v1/vram + /v1/status)',
            active_model: activeModel,
            verdict: verdict,
            requested_vram_reserve_gib: reserveGib,
            live_headroom_after_reserve_gib: headroomGib,
            vram: {
                measured: Boolean(vramRes && vramRes.vram_measured),
                residency: vramRes ? vramRes.residency : null,
                vram_total_mb: totalMb,
                vram_used_mb: usedMb,
                vram_free_mb: freeMb,
                effective_vram_reserve_gib: vramRes ? vramRes.effective_vram_reserve_gib : null,
                expert_cache_mb: vramRes ? vramRes.expert_cache_mb : null,
                vision_lent_vram_mb: vramRes ? vramRes.vision_lent_vram_mb : null,
            },
            kv_status: {
                epoch: statusRes ? statusRes.epoch : null,
                cache_mode: statusRes ? statusRes.cache_mode : null,
                active_jobs: statusRes ? statusRes.active_jobs : null,
                max_batch_size: statusRes ? statusRes.max_batch_size : null,
                max_seq_len: statusRes ? statusRes.max_seq_len : null,
                total_kv_tokens: statusRes ? statusRes.total_kv_tokens : null,
                kv_pages_total: statusRes ? statusRes.kv_pages_total : null,
                kv_pages_used: statusRes ? statusRes.kv_pages_used : null,
                kv_pages_free: statusRes ? statusRes.kv_pages_free : null,
            },
        }, null, 2);
    }
    catch (err) {
        const msg = err && err.message ? err.message : String(err);
        if (stEl)
            stEl.textContent = 'error: live status unavailable';
        outEl.textContent = JSON.stringify({
            item: 'D9-06',
            action: 'assess',
            source: 'live (/v1/vram + /v1/status)',
            ok: false,
            error: msg,
        }, null, 2);
    }
}
export function wireClusterControlPlane() {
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
        resAssess.addEventListener('click', () => { void renderD9Residency('assess'); });
    const resSwap = document.getElementById('d9_res_swap_btn');
    if (resSwap)
        resSwap.addEventListener('click', () => { void renderD9Residency('reallocate'); });
    const resVram = document.getElementById('d9_res_vram_btn');
    if (resVram)
        resVram.addEventListener('click', () => { void renderD9Residency('vram'); });
    renderD9TpPlan();
    renderD9PpPlan();
    renderD9EpPlan();
    renderD9DpRoute(false);
    renderD91p1d();
    maybeLoadD9ResidencyOnce();
}
document.addEventListener('DOMContentLoaded', () => {
    syncEdgeAutoAttr();
    esvMountAllOverlaysToRoot();
    wire();
    wireImageStudio();
    wireTraceTreemap();
    loadKnobs();
    pollAll();
    loadModels();
});
