import { esvIsSurfaceVisible, reqJson } from '../../core/api-sse.js';
import { state } from '../../store/state.js';
import { imgStudioAgentAutoApplyEnabled, imgStudioAgentClearLocalUi, imgStudioAgentClosePreview, imgStudioAgentDataUri, imgStudioAgentDeleteSessionSkill, imgStudioAgentOpenPreview, imgStudioAgentRenderSkillsList, imgStudioAgentScrollLog, imgStudioAgentSetStatus, imgStudioAgentState, imgStudioAgentSyncBadge, imgStudioAgentUpdateToolGroupSummary, imgStudioAgentUpsertSessionSkill } from './agent-skills.js';
import { imgStudioAgentRun } from './agent-sse-chat.js';
import { imgStudioCaptureCanvasSnapshot, imgStudioInteractionLock, imgStudioPerformRedo, imgStudioPerformUndo, imgStudioPushUndo, imgStudioRefreshHistoryBrushSources, imgStudioResizeCanvasBuffers, imgStudioRestoreCanvasSnapshot, imgStudioStoreSnapshot, imgStudioSyncUndoButtons } from '../core/canvas-tools.js';
import { imgStudioAddCnUnit, imgStudioRenderCnUnits, imgStudioRenderMaskOverlay, imgStudioUpdateCnCount } from '../core/controlnet.js';
import { IMG_STUDIO_MAX_GALLERY, imgStudioRefreshPromptMeta, imgStudioRenderSelectionOverlay, imgStudioSyncArPills, imgStudioUpdateMaskBadge } from '../core/core.js';
import { imgStudioDisplayEntry, imgStudioRenderGallery } from '../core/payload-history.js';
import { imgStudioExecuteEditorOps } from '../edit/layers-exec.js';
import { imgStudioEnsureLayerShortIds, imgStudioFlattenLayersToCanvas } from '../edit/layers-render.js';
import { imgStudioCompositeLayersPreview, imgStudioEnsureLayers, imgStudioRenderLayersList } from '../pro/pro-helpers.js';
import { imgStudioIdbSaveEntry } from '../pro/pro-pose-recipes.js';

export function imgStudioAgentHandleToolStart(ev) {
    const logEl = document.getElementById('img_agent_chat_log');
    if (!logEl || !ev)
        return;
    const toolName = String(ev.tool || 'tool');
    const callId = String(ev.call_id || ('call_' + imgStudioAgentState.toolCards.size));
    const card = document.createElement('div');
    card.className = 'img-agent-tool-card running';
    card.dataset['toolName'] = toolName;
    const icon = document.createElement('span');
    icon.className = 'img-agent-tool-icon';
    const spinner = document.createElement('span');
    spinner.className = 'img-agent-spinner';
    icon.appendChild(spinner);
    const main = document.createElement('div');
    main.className = 'img-agent-tool-main';
    const title = document.createElement('div');
    title.className = 'img-agent-tool-title';
    title.textContent = toolName;
    const meta = document.createElement('div');
    meta.className = 'img-agent-tool-meta';
    const baseSummary = ev.summary ? String(ev.summary) : 'running…';
    const startedAt = Date.now();
    meta.textContent = baseSummary + ' · 0.0s';
    main.appendChild(title);
    main.appendChild(meta);
    card.appendChild(icon);
    card.appendChild(main);
    const prevEl = logEl.lastElementChild;
    if (prevEl && prevEl.classList.contains('img-agent-tool-group') && prevEl.dataset['toolName'] === toolName) {
        const body = prevEl.querySelector('.img-agent-tool-group-body');
        if (body) {
            body.appendChild(card);
            imgStudioAgentUpdateToolGroupSummary(card);
        }
        else {
            logEl.appendChild(card);
        }
    }
    else if (prevEl && prevEl.classList.contains('img-agent-tool-card') && prevEl.dataset['toolName'] === toolName) {
        const grp = document.createElement('details');
        grp.className = 'img-agent-tool-group';
        grp.dataset['toolName'] = toolName;
        grp.open = true;
        const sum = document.createElement('summary');
        const body = document.createElement('div');
        body.className = 'img-agent-tool-group-body';
        logEl.replaceChild(grp, prevEl);
        body.appendChild(prevEl);
        body.appendChild(card);
        grp.appendChild(sum);
        grp.appendChild(body);
        imgStudioAgentUpdateToolGroupSummary(card);
    }
    else {
        logEl.appendChild(card);
    }
    const timerId = setInterval(() => {
        if (!card.classList.contains('running')) {
            clearInterval(timerId);
            return;
        }
        if (document.hidden || !esvIsSurfaceVisible(card)) {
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
export function imgStudioAgentHandleToolResult(ev) {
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
    imgStudioAgentUpdateToolGroupSummary(rec.card);
    imgStudioAgentScrollLog();
}
export function imgStudioAgentRemoveStagedCard(layerId) {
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
export function imgStudioAgentAddStagedCard(ev) {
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
        canvas_rev: typeof state.imgStudioCanvasRev === 'number' ? state.imgStudioCanvasRev : 0,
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
        const queuedCommit = (state.imgStudioAgentApplyQueue || Promise.resolve()).then(() => imgStudioAgentCommit('accept', layerId, meta));
        state.imgStudioAgentApplyQueue = queuedCommit.catch(() => false);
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
export function imgStudioAgentRenderAskUser(ev) {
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
    let askSubmitting = false;
    const submitReply = async (replyText) => {
        const clean = String(replyText || '').trim();
        if (!clean || askSubmitting)
            return;
        askSubmitting = true;
        card.setAttribute('aria-busy', 'true');
        const controls = Array.from(card.querySelectorAll('button, input'));
        controls.forEach((ctrl) => { ctrl.disabled = true; });
        try {
            await imgStudioAgentRun({ userReply: clean });
        }
        catch (err) {
            imgStudioAgentSetStatus(String(err && err.message ? err.message : err), true);
        }
        finally {
            askSubmitting = false;
            if (card.isConnected) {
                card.removeAttribute('aria-busy');
                controls.forEach((ctrl) => { ctrl.disabled = false; });
            }
        }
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
            b.addEventListener('click', () => { void submitReply(label); });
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
        sendBtn.addEventListener('click', () => { void submitReply(inp.value); });
        inp.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') {
                e.preventDefault();
                void submitReply(inp.value);
            }
        });
        row.appendChild(inp);
        row.appendChild(sendBtn);
        card.appendChild(row);
    }
    logEl.appendChild(card);
    imgStudioAgentState.pendingAskEl = card;
    imgStudioAgentScrollLog(true);
    imgStudioAgentSyncBadge();
    const focusEl = card.querySelector('input[type="text"], button');
    if (focusEl && typeof focusEl.focus === 'function')
        focusEl.focus();
}
export function imgStudioAgentAddAcceptedLayer(meta, pngB64, reqSessionId, reqSeq) {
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
            state.imgStudioUserEditedSinceAgent = false;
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
            const shortId = 'L' + (state.imgStudioNextShortLayerId++);
            const label = (meta && meta.label) ? String(meta.label) : ('Agent ' + (meta && meta.layer_id ? String(meta.layer_id) : shortId));
            const newLayer = {
                id: 'layer_' + (state.imgStudioNextLayerId++),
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
            state.imgStudioLayers.push(newLayer);
            state.imgStudioActiveLayerId = newLayer.id;
            state.imgStudioCanvasRev++;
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
                    seed: (meta && meta.seed !== undefined && meta.seed !== null) ? meta.seed : state.imgStudioLastSeed,
                    meta: {
                        mode: 'agent',
                        layer_id: (meta && meta.layer_id) ? String(meta.layer_id) : shortId,
                        label: label,
                        width: outW,
                        height: outH,
                    },
                    params: state.imgStudioLastParams,
                    favorite: false,
                    tags: ['agent'],
                };
                if (Array.isArray(state.imgStudioGallery)) {
                    state.imgStudioGallery.unshift(agentEntry);
                    if (state.imgStudioGallery.length > IMG_STUDIO_MAX_GALLERY)
                        state.imgStudioGallery.length = IMG_STUDIO_MAX_GALLERY;
                    if (state.imgStudioGalleryPersist && typeof imgStudioIdbSaveEntry === 'function')
                        imgStudioIdbSaveEntry(agentEntry);
                    state.imgStudioSelectedGalleryIdx = 0;
                }
                imgStudioDisplayEntry(agentEntry);
                if (typeof imgStudioRenderGallery === 'function')
                    imgStudioRenderGallery();
            }
            if (typeof state.imgStudioAiEditChat === 'object' && state.imgStudioAiEditChat)
                state.imgStudioAiEditChat.latestOutputUri = uri;
            resolve(newLayer);
        };
        img.onerror = () => reject(new Error('Failed to decode accepted layer PNG'));
        img.src = uri;
    });
}
export async function imgStudioAgentCommit(action, layerId, meta) {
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
            const isMaskOrPreview = !!(meta && (meta.kind === 'mask' || meta.kind === 'preview'));
            const pngB64 = (resp && resp.png_b64) ? resp.png_b64 : (meta && meta.png_b64 ? meta.png_b64 : '');
            if (!isMaskOrPreview && !pngB64) {
                throw new Error('Commit response missing png_b64 for accepted layer');
            }
            const added = await imgStudioAgentAddAcceptedLayer(meta, pngB64, reqSessionId, reqSeq);
            if (imgStudioAgentState.sessionId !== reqSessionId || imgStudioAgentState.runSeq !== reqSeq) {
                return false;
            }
            imgStudioAgentRemoveStagedCard(layerId);
            imgStudioAgentSetStatus('accepted ' + String(layerId), false);
            return added !== null || isMaskOrPreview;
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
export function imgStudioAgentHandleUiAction(ev) {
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
            state.imgStudioUserEditedNegPrompt = true;
            summaryParts.push(negV === '' ? 'negative cleared' : 'negative');
        }
        if (summaryParts.length === 0)
            summaryParts.push('skipped');
    }
    else if (action === 'set_controlnet') {
        if (p.clear && Array.isArray(state.imgStudioCnUnits)) {
            state.imgStudioCnUnits = [];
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
                    : (Array.isArray(state.imgStudioCnUnits) && state.imgStudioCnUnits.length > 0 ? state.imgStudioCnUnits[state.imgStudioCnUnits.length - 1] : null);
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
                    const scanCn = Array.isArray(state.imgStudioCnUnits)
                        ? state.imgStudioCnUnits.find((u) => u && (u.preprocessor === 'lineart' || u.preprocessor === 'canny' || u.preprocessor === 'scribble' || u.preprocessor === 'threshold'))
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
                const want = (typeof p.active === 'boolean') ? p.active : (typeof p.enabled === 'boolean' ? p.enabled : !state.imgStudioBeforeCompareActive);
                if (want !== state.imgStudioBeforeCompareActive)
                    cmpBtn.click();
                summaryParts.push(want ? 'on' : 'off');
            }
            else if (modeMapped === 'off' && state.imgStudioBeforeCompareActive) {
                cmpBtn.click();
                summaryParts.push('off');
            }
        }
        else if (!hasMode) {
            summaryParts.push('unavailable');
        }
    }
    const enqueueAgentUiOp = (fn) => {
        const reqSessionId = imgStudioAgentState.sessionId;
        const reqSeq = imgStudioAgentState.runSeq;
        const prevQueue = (state.imgStudioAgentApplyQueue) ? state.imgStudioAgentApplyQueue : Promise.resolve();
        const nextQueue = prevQueue.then(() => {
            if (imgStudioAgentState.sessionId !== reqSessionId || imgStudioAgentState.runSeq !== reqSeq)
                return false;
            return imgStudioInteractionLock.whenIdle().then(() => {
                if (imgStudioAgentState.sessionId !== reqSessionId || imgStudioAgentState.runSeq !== reqSeq)
                    return false;
                return fn();
            });
        }).catch(() => false);
        if (typeof window !== 'undefined')
            state.imgStudioAgentApplyQueue = nextQueue;
        return nextQueue;
    };
    if (action === 'undo') {
        if (state.imgStudioUserEditedSinceAgent && !p.force) {
            summaryParts.push('refused: user has manual edits since last AI action');
        }
        else if (typeof imgStudioPerformUndo === 'function') {
            const rawSteps = (p.steps !== undefined && p.steps !== null) ? p.steps : ((p.count !== undefined && p.count !== null) ? p.count : 1);
            const stepsNum = Number(rawSteps);
            const steps = (Number.isFinite(stepsNum) && stepsNum >= 1) ? Math.min(20, Math.round(stepsNum)) : 1;
            enqueueAgentUiOp(() => {
                if (state.imgStudioUserEditedSinceAgent && !p.force)
                    return false;
                let applied = 0;
                for (let i = 0; i < steps; i++) {
                    if (!imgStudioPerformUndo())
                        break;
                    applied++;
                }
                if (applied > 0) {
                    state.imgStudioUserEditedSinceAgent = false;
                    if (typeof imgStudioCompositeLayersPreview === 'function')
                        imgStudioCompositeLayersPreview();
                    if (typeof imgStudioRenderLayersList === 'function')
                        imgStudioRenderLayersList();
                    if (typeof imgStudioSyncUndoButtons === 'function')
                        imgStudioSyncUndoButtons();
                }
                return applied > 0;
            });
            summaryParts.push(steps === 1 ? 'queued undo' : ('queued undo ' + steps + ' steps'));
        }
        else {
            summaryParts.push('unavailable');
        }
    }
    else if (action === 'redo') {
        if (state.imgStudioUserEditedSinceAgent && !p.force) {
            summaryParts.push('refused: user has manual edits since last AI action');
        }
        else if (typeof imgStudioPerformRedo === 'function') {
            const rawSteps = (p.steps !== undefined && p.steps !== null) ? p.steps : ((p.count !== undefined && p.count !== null) ? p.count : 1);
            const stepsNum = Number(rawSteps);
            const steps = (Number.isFinite(stepsNum) && stepsNum >= 1) ? Math.min(20, Math.round(stepsNum)) : 1;
            enqueueAgentUiOp(() => {
                if (state.imgStudioUserEditedSinceAgent && !p.force)
                    return false;
                let applied = 0;
                for (let i = 0; i < steps; i++) {
                    if (!imgStudioPerformRedo())
                        break;
                    applied++;
                }
                if (applied > 0) {
                    state.imgStudioUserEditedSinceAgent = false;
                    if (typeof imgStudioCompositeLayersPreview === 'function')
                        imgStudioCompositeLayersPreview();
                    if (typeof imgStudioRenderLayersList === 'function')
                        imgStudioRenderLayersList();
                    if (typeof imgStudioSyncUndoButtons === 'function')
                        imgStudioSyncUndoButtons();
                }
                return applied > 0;
            });
            summaryParts.push(steps === 1 ? 'queued redo' : ('queued redo ' + steps + ' steps'));
        }
        else {
            summaryParts.push('unavailable');
        }
    }
    else if (action === 'flatten') {
        if (typeof imgStudioFlattenLayersToCanvas === 'function') {
            enqueueAgentUiOp(() => {
                state.imgStudioAgentApplyingAction = true;
                try {
                    imgStudioFlattenLayersToCanvas();
                    state.imgStudioUserEditedSinceAgent = false;
                }
                finally {
                    state.imgStudioAgentApplyingAction = false;
                }
                return true;
            });
            summaryParts.push('queued flatten');
        }
        else {
            summaryParts.push('unavailable');
        }
    }
    else if (action === 'clear_mask') {
        enqueueAgentUiOp(() => {
            if (state.imgStudioMaskCtx && state.imgStudioMaskBuf)
                state.imgStudioMaskCtx.clearRect(0, 0, state.imgStudioMaskBuf.width, state.imgStudioMaskBuf.height);
            state.imgStudioAutoMaskApplied = false;
            state.imgStudioAutoSelectionApplied = false;
            state.imgStudioSelection = { active: false, coverage: 0, bbox: null, maskB64: '' };
            state.imgStudioMaskDirty = true;
            state.imgStudioUserEditedSinceAgent = false;
            if (typeof imgStudioRenderMaskOverlay === 'function') imgStudioRenderMaskOverlay();
            if (typeof imgStudioRenderSelectionOverlay === 'function') imgStudioRenderSelectionOverlay();
            if (typeof imgStudioUpdateMaskBadge === 'function') imgStudioUpdateMaskBadge();
            return true;
        });
        summaryParts.push('queued clear_mask');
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
            const prevQueue = (state.imgStudioAgentApplyQueue) ? state.imgStudioAgentApplyQueue : Promise.resolve();
            const queuedOps = prevQueue.then(() => {
                if (imgStudioAgentState.sessionId !== reqSessionId || imgStudioAgentState.runSeq !== reqSeq)
                    return false;
                return imgStudioInteractionLock.whenIdle().then(() => {
                    if (imgStudioAgentState.sessionId !== reqSessionId || imgStudioAgentState.runSeq !== reqSeq)
                        return false;
                    return imgStudioExecuteEditorOps(opsArr, { fromAgent: true, fromAiEdit: true, commitToCanvas: true });
                });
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
                state.imgStudioAgentApplyQueue = queuedOps;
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
        if (typeof imgStudioCaptureCanvasSnapshot !== 'function') {
            summaryParts.push('unavailable');
        }
        else {
            const name = sanitizeSnapName(p.name, 'snap_' + (state.imgStudioSnapshots.size + 1));
            enqueueAgentUiOp(() => {
                const snap = imgStudioCaptureCanvasSnapshot();
                if (!snap)
                    return false;
                imgStudioStoreSnapshot(name, snap);
                if (typeof imgStudioRefreshHistoryBrushSources === 'function')
                    imgStudioRefreshHistoryBrushSources();
                return true;
            });
            summaryParts.push('queued_save:' + name);
        }
    }
    else if (action === 'snapshot_restore') {
        const name = String(p.name || '').trim().replace(/[^a-zA-Z0-9._-]/g, '_').slice(0, 48);
        if (!name) {
            summaryParts.push('not_found:(empty)');
        }
        else if (typeof imgStudioRestoreCanvasSnapshot === 'function') {
            enqueueAgentUiOp(() => {
                const snap = state.imgStudioSnapshots.get(name);
                if (!snap)
                    return false;
                if (typeof imgStudioPushUndo === 'function')
                    imgStudioPushUndo({ fromAgent: true });
                imgStudioRestoreCanvasSnapshot(snap);
                state.imgStudioUserEditedSinceAgent = false;
                if (typeof imgStudioCompositeLayersPreview === 'function')
                    imgStudioCompositeLayersPreview();
                if (typeof imgStudioRenderLayersList === 'function')
                    imgStudioRenderLayersList();
                if (typeof imgStudioSyncUndoButtons === 'function')
                    imgStudioSyncUndoButtons();
                return true;
            });
            summaryParts.push('queued_restore:' + name);
        }
        else {
            summaryParts.push('unavailable');
        }
    }
    else if (action === 'snapshot_list') {
        summaryParts.push('snapshots:' + Array.from(state.imgStudioSnapshots.keys()).join(','));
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
