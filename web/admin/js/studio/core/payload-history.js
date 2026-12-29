import { apiKey, copyToClipboardWithStatus, esvRecordHealthMeta, reqJson } from '../../core/api-sse.js';
import { state } from '../../store/state.js';
import { imgStudioAgentState, imgStudioGetOriginalSourceUri } from '../agent/agent-skills.js';
import { imgStudioAddCnUnit, imgStudioCanvasB64, imgStudioCnByName, imgStudioCnIsCompat, imgStudioCollectLoras, imgStudioNormCnControlMode, imgStudioNormCnSource, imgStudioReconcileCnUnitsForArch, imgStudioRenderCnUnits, imgStudioSanitizeRefName } from './controlnet.js';
import { applyImgStudioPreset, imgStudioActiveModelInfo, imgStudioAddLoraRow, imgStudioCloseModal, imgStudioFillSelect, imgStudioFormatModelLabel, imgStudioIntOr, IMG_STUDIO_MAX_GALLERY, imgStudioMkArchPill, imgStudioNormArch, imgStudioNumOr, imgStudioOpenModal, imgStudioPreprocDisplayLabel, imgStudioRecommendedForModel, imgStudioRefreshPromptMeta, imgStudioRenderEmbeddingPills, imgStudioSetStatus, imgStudioShowError, imgStudioShowMeta, imgStudioSnapToStride, imgStudioSyncRowSelects, imgStudioUpdateLoraCount, imgStudioUpdateTopBarAndCaps } from './core.js';
import { imgStudioExtraRefsPayload, imgStudioGetNamedRefsMap } from '../edit/prompt-assist.js';
import { imgStudioIdbSaveEntry } from '../pro/pro-pose-recipes.js';

export function imgStudioCollectCns(overrideImgB64, origImgB64) {
    const activeInfo = imgStudioActiveModelInfo();
    const out = [];
    state.imgStudioCnUnits.forEach((u) => {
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
            unitImg = overrideImgB64 || state.imgStudioLastOutputUri || imgStudioCanvasB64();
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
export function imgStudioActiveControlNetsPayload(includeCustomImg) {
    return state.imgStudioCnUnits
        .filter((u) => u && u.enabled && String(u.model || '').trim().length > 0 && !(Number(u.weight) <= 0))
        .map((u) => {
            const srcMode = imgStudioNormCnSource(u.source);
            const item = {
                enabled: true,
                model: String(u.model).trim(),
                preprocessor: u.preprocessor || 'none',
                weight: Number(u.weight),
                source: srcMode,
            };
            if (includeCustomImg && srcMode === 'custom' && u.image_b64)
                item.image_b64 = u.image_b64;
            return item;
        });
}
export function imgStudioFormatBytes(n) {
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
export function imgStudioSetMgmtError(msg) {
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
export function imgStudioSetMgmtStatus(msg) {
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
export function imgStudioAddLoraRowWithName(name) {
    imgStudioAddLoraRow(name);
    const drawer = document.getElementById('img_drawer_lora');
    if (drawer)
        drawer.open = true;
    imgStudioSetMgmtStatus('Added LoRA "' + name + '" to Run');
    imgStudioSetStatus('added LoRA: ' + name, undefined, false);
}
export function imgStudioAddCnRowWithName(name) {
    const unit = imgStudioAddCnUnit({ model: name });
    const card = document.querySelector('#img_cn_rows [data-unit-id="' + unit.id + '"]');
    if (card && typeof card.scrollIntoView === 'function') {
        card.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
}
export function imgStudioInsertEmbeddingTrigger(trigger) {
    const p = document.getElementById('img_prompt');
    if (p && trigger) {
        p.value = (p.value ? p.value.trimEnd() + ' ' : '') + '<' + trigger + '>';
        imgStudioRefreshPromptMeta();
        p.focus();
    }
}
export function imgStudioMkBtn(label, cls, onClick) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = cls;
    b.textContent = label;
    b.addEventListener('click', onClick);
    return b;
}
export function imgStudioMkTd(text, cls) {
    const td = document.createElement('td');
    if (cls)
        td.className = cls;
    if (text !== undefined)
        td.textContent = String(text);
    return td;
}
export async function imgStudioDeleteAsset(kind, name) {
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
export async function imgStudioLoadModelByName(name) {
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
    state.imgStudioLoadingResidency = true;
    imgStudioUpdateTopBarAndCaps();
    imgStudioSetStatus('loading...', 'Loading...', false);
    try {
        const r = await reqJson('/v1/image/models/load', 'POST', JSON.stringify({ model: name }));
        state.imgStudioLoadingResidency = false;
        const activeName = (r && (r.active_model || r.name)) ? String(r.active_model || r.name) : name;
        const activeArch = (r && r.arch) ? String(r.arch) : '';
        if (state.imgStudioAssets && typeof state.imgStudioAssets === 'object') {
            state.imgStudioAssets.active_model = activeName;
            if (activeArch)
                state.imgStudioAssets.active_arch = activeArch;
            if (Array.isArray(state.imgStudioAssets.models)) {
                state.imgStudioAssets.models.forEach((m) => {
                    if (m)
                        m.loaded = (m.name === activeName);
                });
            }
        }
        const modelSel = document.getElementById('img_model');
        if (modelSel && activeName && Array.from(modelSel.options).some((o) => o.value === activeName)) {
            if (modelSel.value !== activeName) {
                modelSel.value = activeName;
                applyImgStudioPreset(activeName, activeArch, false);
                imgStudioSyncRowSelects('img_lora_rows', 'lora-name', state.imgStudioLoras, '(no LoRAs)');
            }
        }
        imgStudioUpdateTopBarAndCaps();
        await imgStudioLoadCatalogs();
        imgStudioSetStatus('loaded (reused ' + (r.reused_components || 0) + ')', activeName + (activeArch ? (' (' + activeArch + ')') : ''), false);
        imgStudioSetMgmtStatus('loaded ' + activeName);
        imgStudioShowMeta({ action: 'load', status: r });
    }
    catch (e) {
        state.imgStudioLoadingResidency = false;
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
export async function imgStudioUnloadModelByName(name) {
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
        if (state.imgStudioAssets && typeof state.imgStudioAssets === 'object') {
            state.imgStudioAssets.active_model = '';
            state.imgStudioAssets.active_arch = '';
            if (Array.isArray(state.imgStudioAssets.models)) {
                state.imgStudioAssets.models.forEach((m) => {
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
export function imgStudioRenderAssetsTable() {
    const thead = document.getElementById('img_mgmt_thead');
    const tbody = document.getElementById('img_mgmt_tbody');
    if (!thead || !tbody)
        return;
    const setCount = (id, n) => { const c = document.getElementById(id); if (c)
        c.textContent = String(n); };
    setCount('img_cnt_model', (state.imgStudioAssets.models || []).length);
    setCount('img_cnt_lora', (state.imgStudioAssets.loras || []).length);
    setCount('img_cnt_embedding', (state.imgStudioAssets.embeddings || []).length);
    setCount('img_cnt_controlnet', (state.imgStudioAssets.controlnets || []).length);
    const diskEl = document.getElementById('img_mgmt_disk');
    if (diskEl)
        diskEl.textContent = 'Free disk: ' + imgStudioFormatBytes(state.imgStudioAssets.free_disk_bytes || 0);
    const vramEl = document.getElementById('img_mgmt_vram');
    if (vramEl) {
        vramEl.textContent = 'VRAM: ' + imgStudioFormatBytes(state.imgStudioAssets.resident_bytes || 0) + ' / ' + imgStudioFormatBytes(state.imgStudioAssets.budget_bytes || 0);
    }
    document.querySelectorAll('[data-asset-tab]').forEach((btn) => {
        if (btn.getAttribute('data-asset-tab') === state.imgStudioAssetTab)
            btn.classList.add('primary');
        else
            btn.classList.remove('primary');
    });
    thead.innerHTML = '';
    tbody.innerHTML = '';
    const hdrRow = document.createElement('tr');
    const cols = state.imgStudioAssetTab === 'model'
        ? ['Name', 'Arch', 'Size', 'Status', 'Actions']
        : state.imgStudioAssetTab === 'controlnet'
            ? ['Name', 'Arch', 'Size', 'Status', 'Actions']
            : state.imgStudioAssetTab === 'embedding'
                ? ['Trigger', 'Name', 'Size', 'Tokens', 'Actions']
                : ['Name', 'Arch', 'Size', 'Status', 'Actions'];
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
    if (state.imgStudioAssetTab === 'model') {
        const rows = state.imgStudioAssets.models || [];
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
    else if (state.imgStudioAssetTab === 'lora') {
        const rows = state.imgStudioAssets.loras || [];
        if (rows.length === 0) {
            addEmpty('No LoRAs installed.');
            return;
        }
        rows.forEach((l) => {
            const tr = document.createElement('tr');
            tr.appendChild(imgStudioMkTd(l.name));
            const archTd = document.createElement('td');
            archTd.appendChild(imgStudioMkArchPill(l.arch, l.name));
            tr.appendChild(archTd);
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
    else if (state.imgStudioAssetTab === 'embedding') {
        const rows = state.imgStudioAssets.embeddings || [];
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
        const rows = state.imgStudioAssets.controlnets || [];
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
export async function imgStudioUploadChunked(kind, file) {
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
    state.imgStudioUploadAbort = ctrl;
    state.imgStudioUploadCancelMeta = { kind: kind, filename: file.name, uploadId: uploadId };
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
            const headers = { 'Content-Type': 'application/octet-stream', 'X-Upload-Id': uploadId, 'X-ESV-Write': '1' };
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
        state.imgStudioDroppedFile = null;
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
            if (state.imgStudioUploadCancelMeta) {
                const cm = state.imgStudioUploadCancelMeta;
                const cancelUrl = '/v1/image/assets/upload?kind=' + encodeURIComponent(cm.kind)
                    + '&filename=' + encodeURIComponent(cm.filename)
                    + '&upload_id=' + encodeURIComponent(cm.uploadId);
                const cHdr = { 'X-Upload-Id': cm.uploadId, 'X-ESV-Write': '1' };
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
        state.imgStudioUploadAbort = null;
        state.imgStudioUploadCancelMeta = null;
        if (cancelBtn)
            cancelBtn.style.display = 'none';
        if (startBtn)
            startBtn.disabled = false;
    }
}
let imgEngineProbeInFlight = null;
async function imgStudioEnsureImageEngineEnabled() {
    if (typeof state.imageEngineEnabled === 'boolean') {
        return state.imageEngineEnabled;
    }
    if (imgEngineProbeInFlight !== null) {
        return imgEngineProbeInFlight;
    }
    imgEngineProbeInFlight = (async () => {
        try {
            const h = await reqJson('/health', 'GET');
            return esvRecordHealthMeta(h);
        }
        catch (_e) {
            return false;
        }
    })();
    try {
        return await imgEngineProbeInFlight;
    }
    finally {
        imgEngineProbeInFlight = null;
    }
}
export async function imgStudioLoadCatalogs() {
    const seq = ++state.imgStudioCatalogSeq;
    const imageReady = await imgStudioEnsureImageEngineEnabled();
    if (seq !== state.imgStudioCatalogSeq)
        return;
    if (!imageReady) {
        imgStudioSetStatus('image engine inactive', 'inactive', false);
        return;
    }
    try {
        const [aRes, pRes] = await Promise.all([
            reqJson('/v1/image/assets', 'GET'),
            reqJson('/v1/image/preprocessors', 'GET'),
        ]);
        if (seq !== state.imgStudioCatalogSeq)
            return;
        const modelSel = document.getElementById('img_model');
        const prevVal = modelSel ? String(modelSel.value || '') : '';
        state.imgStudioAssets = aRes || { models: [], loras: [], embeddings: [], controlnets: [], active_model: '', active_arch: '', resident_bytes: 0, budget_bytes: 0, free_disk_bytes: 0, dirs: {} };
        const models = ((state.imgStudioAssets.models) ? state.imgStudioAssets.models : []).map((m) => ({
            ...m,
            label: imgStudioFormatModelLabel(m),
        }));
        const loadedModel = (state.imgStudioAssets.active_model && String(state.imgStudioAssets.active_model).trim())
            || (((models.find((m) => m && m.loaded) || {}).name) || '');
        imgStudioFillSelect('img_model', models, '(no models)', 'name', 'label');
        if (modelSel && models.length > 0) {
            const hasPrev = !!prevVal && models.some((m) => m && m.name === prevVal);
            const hasLoaded = !!loadedModel && models.some((m) => m && m.name === loadedModel);
            let nextVal = prevVal;
            if (!state.imgStudioInitialPresetDone || !prevVal || !hasPrev) {
                nextVal = hasLoaded ? loadedModel : models[0].name;
            }
            const changed = nextVal !== prevVal;
            modelSel.value = nextVal;
            if (!state.imgStudioInitialPresetDone || changed) {
                const selOpt = modelSel.selectedOptions && modelSel.selectedOptions[0];
                const found = models.find((m) => m.name === modelSel.value);
                const arch = (selOpt && selOpt.dataset && selOpt.dataset.arch) || (found && found.arch) || '';
                applyImgStudioPreset(modelSel.value, arch, false);
                state.imgStudioInitialPresetDone = true;
                const infoNow = imgStudioActiveModelInfo();
                if (typeof imgStudioReconcileCnUnitsForArch === 'function')
                    imgStudioReconcileCnUnitsForArch(infoNow.arch);
            }
        }
        state.imgStudioLoras = (state.imgStudioAssets.loras) ? state.imgStudioAssets.loras : [];
        imgStudioSyncRowSelects('img_lora_rows', 'lora-name', state.imgStudioLoras, '(no LoRAs)');
        imgStudioUpdateLoraCount();
        const embs = ((state.imgStudioAssets.embeddings) ? state.imgStudioAssets.embeddings : []).map((e) => ({
            ...e,
            value: e.trigger || e.name || '',
        }));
        imgStudioFillSelect('img_emb_select', embs, '(none)', 'value', 'name');
        imgStudioRenderEmbeddingPills();
        state.imgStudioCns = (state.imgStudioAssets.controlnets) ? state.imgStudioAssets.controlnets : [];
        const preps = (pRes && pRes.preprocessors) ? pRes.preprocessors : [];
        if (preps.length > 0) {
            state.imgStudioPreprocessorsList = preps.map((p) => p.name).filter(Boolean);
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
            state.imgStudioPreprocessorsMeta = nextMeta;
            const prepsLabeled = preps.map((p) => ({
                ...p,
                label: imgStudioPreprocDisplayLabel(p.name),
            }));
            imgStudioFillSelect('img_preproc', prepsLabeled, 'none', 'name', 'label');
        }
        imgStudioRenderCnUnits();
        imgStudioRenderAssetsTable();
        imgStudioUpdateTopBarAndCaps();
        const active = (state.imgStudioAssets.active_model) ? state.imgStudioAssets.active_model + ' (' + (state.imgStudioAssets.active_arch || '') + ')' : 'Unloaded';
        imgStudioSetStatus('ready', active, false);
    }
    catch (e) {
        const msg = e && e.message ? e.message : String(e);
        imgStudioSetStatus('image engine inactive', 'inactive', true);
        imgStudioSetMgmtError(msg);
        imgStudioShowMeta({ error: msg, action: 'catalogs' });
    }
}
export function imgStudioBuildPayload(isEdit, opts) {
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
    if (state.imgStudioZones.length > 0) {
        payload.regional_zones = state.imgStudioZones.map((z) => ({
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
            { kind: val('img_stage_kind', 'hires_refine'), width: imgStudioSnapToStride(w * sc, rec.stride_px), height: imgStudioSnapToStride(h * sc, rec.stride_px), steps: imgStudioIntOr(val('img_stage_steps', '6'), 6), cfg_scale: cfg, denoise: imgStudioNumOr(val('img_stage_denoise', '0.45'), 0.45), sampler: payload.sampler, scheduler: payload.scheduler, upscale_factor: sc },
        ];
    }
    return payload;
}
export function imgStudioSafeMime(raw, fallback) {
    const m = String(raw || '').trim().toLowerCase();
    if (m === 'image/x-ms-bmp')
        return 'image/bmp';
    return (m === 'image/png' || m === 'image/jpeg' || m === 'image/webp' || m === 'image/bmp') ? m : fallback;
}
export function imgStudioSafeFmt(raw) {
    const f = String(raw || '').trim().toLowerCase();
    return (f === 'png' || f === 'jpg' || f === 'jpeg' || f === 'webp') ? f : 'png';
}
export function imgStudioSyncOutputButtons() {
    const hasOut = !!state.imgStudioLastOutputUri;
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
        upscaleBtn.disabled = !hasOut || state.imgStudioGenerating;
    if (refineBtn)
        refineBtn.disabled = !hasOut || state.imgStudioGenerating;
    if (ppRunBtn)
        ppRunBtn.disabled = !hasOut || state.imgStudioGenerating;
    if (favBtn) {
        const sel = state.imgStudioSelectedGalleryIdx >= 0 ? state.imgStudioGallery[state.imgStudioSelectedGalleryIdx] : null;
        favBtn.disabled = !sel;
        favBtn.textContent = (sel && sel.favorite) ? '★' : '☆';
    }
    if (tagsInput) {
        const sel = state.imgStudioSelectedGalleryIdx >= 0 ? state.imgStudioGallery[state.imgStudioSelectedGalleryIdx] : null;
        tagsInput.disabled = !sel;
        if (document.activeElement !== tagsInput)
            tagsInput.value = (sel && Array.isArray(sel.tags)) ? sel.tags.join(', ') : '';
    }
    if (abBtn)
        abBtn.disabled = state.imgStudioGallery.length < 2;
    if (zipBtn)
        zipBtn.disabled = state.imgStudioGallery.length === 0;
    if (seedBtn)
        seedBtn.disabled = state.imgStudioLastSeed === null;
    if (paramsBtn)
        paramsBtn.disabled = !state.imgStudioLastParams;
    if (lastSeedBtn)
        lastSeedBtn.disabled = state.imgStudioLastSeed === null;
    if (useOutCanvasBtn)
        useOutCanvasBtn.disabled = !hasOut;
}
export function imgStudioUpdateCompareView() {
    const outImg = document.getElementById('img_output');
    const wrap = document.getElementById('img_compare_wrap');
    const cmpBefore = document.getElementById('img_compare_before');
    const cmpAfter = document.getElementById('img_compare_after');
    const tagBefore = document.getElementById('img_compare_tag_before');
    const handle = document.getElementById('img_compare_handle');
    if (!wrap || !outImg)
        return;
    if (!state.imgStudioLastOutputUri || state.imgStudioCompareMode === 'off') {
        wrap.classList.remove('active');
        outImg.style.display = state.imgStudioLastOutputUri ? 'block' : 'none';
        return;
    }
    let beforeSrc = '';
    let label = 'Before';
    if (state.imgStudioCompareMode === 'canvas') {
        beforeSrc = (typeof imgStudioGetOriginalSourceUri === 'function' ? imgStudioGetOriginalSourceUri() : '') || imgStudioCanvasB64();
        label = 'Canvas';
    }
    else if (state.imgStudioCompareMode === 'control') {
        const cnWithMap = state.imgStudioCnUnits.find((u) => u.enabled && u.preview_b64);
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
        cmpAfter.src = state.imgStudioLastOutputUri;
    if (tagBefore)
        tagBefore.textContent = label;
    wrap.style.setProperty('--split', state.imgStudioCompareSplit + '%');
    if (handle)
        handle.setAttribute('aria-valuenow', String(Math.round(state.imgStudioCompareSplit)));
    outImg.style.display = 'none';
    wrap.classList.add('active');
}
export function imgStudioDisplayEntry(entry) {
    if (!entry)
        return;
    state.imgStudioLastOutputUri = entry.uri;
    state.imgStudioLastOutputB64 = entry.b64;
    state.imgStudioLastOutputMime = entry.mime;
    state.imgStudioLastSeed = entry.seed;
    state.imgStudioLastParams = entry.params;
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
export function imgStudioRenderGallery() {
    const strip = document.getElementById('img_gallery_strip');
    const countEl = document.getElementById('img_gallery_count');
    const clrBtn = document.getElementById('img_gallery_clear_btn');
    const q = String(state.imgStudioGallerySearch || '').trim().toLowerCase();
    const visibleItems = state.imgStudioGallery.map((entry, idx) => ({ entry: entry, idx: idx })).filter(({ entry }) => {
        if (state.imgStudioGalleryFavOnly && !entry.favorite)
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
        countEl.textContent = (q || state.imgStudioGalleryFavOnly ? (visibleItems.length + '/') : '') + state.imgStudioGallery.length + ' / ' + IMG_STUDIO_MAX_GALLERY;
    if (clrBtn)
        clrBtn.disabled = state.imgStudioGallery.length === 0;
    if (!strip)
        return;
    strip.innerHTML = '';
    if (visibleItems.length === 0) {
        const span = document.createElement('span');
        span.className = 'meta';
        span.style.gridColumn = '1 / -1';
        span.textContent = state.imgStudioGallery.length === 0
            ? (state.imgStudioGalleryPersist ? 'Session memory pin enabled (in-memory only, clears on reload).' : 'Stateless RAM-only history — clears on page reload.')
            : 'No gallery items match the current filter.';
        strip.appendChild(span);
        return;
    }
    visibleItems.forEach(({ entry, idx }) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'img-studio-gallery-item' + (idx === state.imgStudioSelectedGalleryIdx ? ' active' : '');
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
            state.imgStudioSelectedGalleryIdx = idx;
            imgStudioDisplayEntry(entry);
            imgStudioRenderGallery();
        });
        strip.appendChild(btn);
    });
}
export function imgStudioRenderResult(res, fmt, reqParams) {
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
        state.imgStudioGallery.unshift(entry);
        if (state.imgStudioGallery.length > IMG_STUDIO_MAX_GALLERY)
            state.imgStudioGallery.length = IMG_STUDIO_MAX_GALLERY;
        if (state.imgStudioGalleryPersist)
            imgStudioIdbSaveEntry(entry);
        state.imgStudioSelectedGalleryIdx = 0;
        imgStudioDisplayEntry(entry);
        imgStudioRenderGallery();
        imgStudioRenderCnUnits();
    }
    else {
        imgStudioShowMeta(metaObj);
    }
}
export function imgStudioCopyText(txt, statusLabel) {
    if (!txt)
        return;
    copyToClipboardWithStatus(txt).then((res) => {
        if (res && res.ok) {
            imgStudioSetStatus(statusLabel || ('copied (' + res.method + ')'), undefined, false);
        }
        else {
            const reason = res && res.reason ? res.reason : 'copy_rejected';
            imgStudioSetStatus('copy failed (' + reason + ')', undefined, true);
        }
    }).catch(() => {
        imgStudioSetStatus('copy failed (clipboard_error)', undefined, true);
    });
}
export function imgStudioOpenLightbox() {
    const lb = document.getElementById('img_lightbox');
    const lbImg = document.getElementById('img_lightbox_img');
    const lbMeta = document.getElementById('img_lightbox_meta');
    if (!lb || !lbImg || !state.imgStudioLastOutputUri)
        return;
    lbImg.src = state.imgStudioLastOutputUri;
    if (lbMeta) {
        const parts = [];
        if (state.imgStudioLastParams && state.imgStudioLastParams.model)
            parts.push(state.imgStudioLastParams.model);
        if (state.imgStudioLastParams && state.imgStudioLastParams.width && state.imgStudioLastParams.height)
            parts.push(state.imgStudioLastParams.width + '×' + state.imgStudioLastParams.height);
        if (state.imgStudioLastSeed !== null)
            parts.push('seed ' + state.imgStudioLastSeed);
        lbMeta.textContent = parts.join(' · ');
    }
    imgStudioOpenModal(lb, 'open', document.getElementById('img_lightbox_close'), imgStudioCloseLightbox);
}
export function imgStudioCloseLightbox() {
    const lb = document.getElementById('img_lightbox');
    imgStudioCloseModal(lb, 'open');
}
export function imgStudioSyncCanvasBlocker() {
    const blocker = document.getElementById('img_canvas_input_blocker');
    if (!blocker)
        return;
    const agentBusy = typeof imgStudioAgentState === 'object' && imgStudioAgentState !== null && !!imgStudioAgentState.running;
    const active = !!state.imgStudioGenerating || agentBusy;
    blocker.classList.toggle('active', active);
    blocker.setAttribute('aria-hidden', active ? 'false' : 'true');
}
export function imgStudioSetBusy(busy, label) {
    state.imgStudioGenerating = !!busy;
    imgStudioSyncCanvasBlocker();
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
