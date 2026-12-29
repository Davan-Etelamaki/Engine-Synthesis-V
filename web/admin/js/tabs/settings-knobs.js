import { el, logLine, META_KEYS, reqJson, reqRaw } from '../core/api-sse.js';
import { state } from '../store/state.js';
import { loadBenchmark, loadStatus, pollAll } from './metrics-telemetry.js';
import { updateHeaderIdentity, updateOverview } from './overview.js';

// ---------- knobs pane (descriptor-driven + categorized + searchable) ----------
export function categorizeKnob(key, desc) {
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
export function applyKnobFilters() {
    const search = el('knob_search').value.trim().toLowerCase();
    let shown = 0;
    let total = 0;
    document.querySelectorAll('#knobs .krow').forEach((row) => {
        total++;
        const cat = row.dataset['cat'] || 'Server & Logging';
        const isHard = row.dataset['hard'] === '1';
        const hay = row.dataset['search'] || '';
        let catOk = true;
        if (state.activeKnobCat === 'Modified Only') {
            catOk = row.classList.contains('dirty');
        }
        else if (state.activeKnobCat === 'Boot-Hard') {
            catOk = isHard;
        }
        else if (state.activeKnobCat !== 'All') {
            catOk = cat === state.activeKnobCat;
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
export function setSurfaceDown(reason) {
    state.surfaceDown = true;
    el('knob_err').textContent = reason;
    el('knob_err').style.display = 'block';
    el('apply').disabled = true;
    el('loop_set').disabled = true;
    el('realloc_btn').disabled = true;
    el('reload_knobs').disabled = false;
    el('knobs').textContent = 'settings unavailable — will retry on Reload';
}
export function currentVal(ctl) {
    const knob = ctl.dataset['knob'];
    const desc = state.loadedDescs[knob];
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
export function normLoaded(v) {
    if (typeof v === 'boolean') {
        return v ? 'true' : 'false';
    }
    return String(v !== null && v !== void 0 ? v : '');
}
export function inputDirty(ctl) {
    if (ctl.disabled) {
        return false;
    }
    const knob = ctl.dataset['knob'];
    const desc = state.loadedDescs[knob];
    if (desc !== undefined && desc.write_only) {
        return ctl.value.length > 0;
    }
    const cur = currentVal(ctl);
    const curS = typeof cur === 'boolean' ? (cur ? 'true' : 'false') : String(cur);
    const oldS = normLoaded(state.loadedVals[knob]);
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
export function refreshDirtyState() {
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
            const desc = state.loadedDescs[knob];
            const oldS = desc !== undefined && desc.write_only ? '(hidden)' : normLoaded(state.loadedVals[knob]);
            const newVal = currentVal(ctl);
            const newS = desc !== undefined && desc.write_only
                ? '(updated)'
                : (typeof newVal === 'boolean' ? (newVal ? 'true' : 'false') : String(newVal));
            diffs.push(knob + ': ' + oldS + ' → ' + newS);
        }
    });
    const btn = el('apply');
    btn.disabled = state.surfaceDown || changed === 0;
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
    if (state.activeKnobCat === 'Modified Only') {
        applyKnobFilters();
    }
}
export function resetToBootDefaults() {
    if (state.surfaceDown) {
        return;
    }
    let touched = 0;
    document.querySelectorAll('#knobs [data-knob]').forEach((ctl) => {
        if (ctl.disabled) {
            return;
        }
        const knob = ctl.dataset['knob'];
        const desc = state.loadedDescs[knob];
        if (desc !== undefined && desc.write_only) {
            if (ctl.value.length > 0) {
                ctl.value = '';
                touched++;
            }
            return;
        }
        const target = state.bootDefaultVals[knob] !== undefined ? state.bootDefaultVals[knob] : state.loadedVals[knob];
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
export function controlFor(knob, val, desc) {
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
export function buildHint(desc, val) {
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
export function syncCapacityInputs(snap) {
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
export async function loadKnobs() {
    var _a, _b;
    try {
        const snap = await reqJson('/admin/knobs', 'GET');
        state.surfaceDown = false;
        el('knob_err').style.display = 'none';
        el('loop_set').disabled = false;
        el('realloc_btn').disabled = false;
        el('epoch').textContent = String(snap.epoch);
        state.servedModelName = String(snap.served_name || 'engine-synthesis');
        syncCapacityInputs(snap);
        const grid = el('knobs');
        grid.textContent = '';
        state.loadedVals = {};
        state.loadedDescs = (_a = snap.descriptors) !== null && _a !== void 0 ? _a : {};
        const descKeys = Object.keys(state.loadedDescs);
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
            const ha = state.loadedDescs[a] !== undefined ? state.loadedDescs[a].hot : true;
            const hb = state.loadedDescs[b] !== undefined ? state.loadedDescs[b].hot : true;
            if (ha !== hb) {
                return ha ? -1 : 1;
            }
            return a < b ? -1 : (a > b ? 1 : 0);
        });
        for (const key of keys) {
            const desc = state.loadedDescs[key];
            const val = snap[key];
            if (val !== undefined) {
                state.loadedVals[key] = val;
                if (state.bootDefaultVals[key] === undefined) {
                    state.bootDefaultVals[key] = val;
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
        state.currentProfileStages = Boolean(snap['profile_stages']);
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
export function clearKnobErrors() {
    document.querySelectorAll('.kerr').forEach((s) => {
        s.style.display = 'none';
    });
    el('knob_err').style.display = 'none';
}
export function attributeKnob(message) {
    let m = /(?:invalid (?:integer|float) for|unknown knob:|requires restart:) ([a-z0-9_]+)/i.exec(message);
    if (m === null) {
        m = /^([a-z0-9_]+) out of range/i.exec(message);
    }
    if (m !== null && (state.loadedDescs[m[1]] !== undefined || state.loadedVals[m[1]] !== undefined)) {
        return m[1];
    }
    let best = '';
    const pool = Object.keys(state.loadedDescs).length > 0 ? state.loadedDescs : state.loadedVals;
    for (const key in pool) {
        if (key.length > best.length && message.indexOf(key) >= 0) {
            best = key;
        }
    }
    return best;
}
export async function applyKnobs() {
    if (state.surfaceDown) {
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
    const applyBtn = el('apply');
    applyBtn.disabled = true;
    let r;
    let txt = '';
    try {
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
    finally {
        if (!state.surfaceDown) {
            if (typeof updateApplyBtn === 'function')
                updateApplyBtn();
            else
                applyBtn.disabled = false;
        }
    }
}
export async function toggleProfileStages() {
    const btn = el('toggle_profile_stages');
    btn.disabled = true;
    const nextVal = !state.currentProfileStages;
    try {
        const r = await reqRaw('/admin/knobs', 'POST', JSON.stringify({ profile_stages: nextVal }));
        if (!r.ok) {
            const t = await r.text();
            logLine('toggle profile_stages failed: HTTP ' + r.status + ' ' + t.slice(0, 120));
            return;
        }
        state.currentProfileStages = nextVal;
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
export async function setLoop() {
    if (state.surfaceDown) {
        return;
    }
    const btn = el('loop_set');
    const n = el('loop_n').value;
    clearKnobErrors();
    btn.disabled = true;
    try {
        const r = await reqJson('/admin/loop_count', 'POST', JSON.stringify({ loop_count: Number(n) }));
        logLine('loop_passes = ' + r.loop_passes + ', epoch -> ' + r.epoch);
        el('epoch').textContent = String(r.epoch);
        await loadKnobs();
    }
    catch (e) {
        const msg = e && e.message ? e.message : String(e);
        const banner = el('knob_err');
        if (banner) {
            banner.textContent = 'loop_count failed: ' + msg;
            banner.style.display = 'block';
        }
        logLine('loop_count POST failed: ' + msg);
    }
    finally {
        if (!state.surfaceDown)
            btn.disabled = false;
    }
}
export async function reallocateCapacity() {
    var _a, _b, _c;
    if (state.surfaceDown) {
        return;
    }
    const btn = el('realloc_btn');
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
    btn.disabled = true;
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
    finally {
        if (!state.surfaceDown)
            btn.disabled = false;
    }
}
export async function clearPrefixKvCache() {
    if (state.surfaceDown)
        return;
    const btn = document.getElementById('clear_cache_btn');
    const statusEl = document.getElementById('realloc_status');
    if (btn)
        btn.disabled = true;
    if (statusEl)
        statusEl.textContent = 'clearing prefix/KV cache…';
    try {
        const r = await reqJson('/v1/cache/clear', 'POST', '{}');
        if (statusEl)
            statusEl.textContent = 'cache cleared' + (r && r.cleared !== undefined ? (' (' + String(r.cleared) + ')') : '');
        logLine('prefix/KV cache cleared');
        await pollAll();
    }
    catch (e) {
        const msg = e && e.message ? e.message : String(e);
        if (statusEl)
            statusEl.textContent = 'cache clear failed: ' + msg.slice(0, 120);
        logLine('cache clear failed: ' + msg);
    }
    finally {
        if (btn && !state.surfaceDown)
            btn.disabled = false;
    }
}
