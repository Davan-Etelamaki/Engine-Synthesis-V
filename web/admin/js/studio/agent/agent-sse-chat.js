import { reqJson, reqRaw } from '../../core/api-sse.js';
import { state } from '../../store/state.js';
import { imgStudioAgentAddUserMsg, imgStudioAgentAutoApplyEnabled, imgStudioAgentClearLocalUi, imgStudioAgentClearToolTimers, imgStudioAgentClosePreview, imgStudioAgentDataUri, imgStudioAgentFailRunningTools, imgStudioAgentFlushTurnText, imgStudioAgentGetOrCreateAssistantMsg, imgStudioAgentGetOrCreateThinking, imgStudioAgentLoadSessionSkills, IMG_STUDIO_AGENT_MAX_REFS, imgStudioAgentQueueSteer, imgStudioAgentRecordHistory, imgStudioAgentRenderAttachments, imgStudioAgentResizeComposer, imgStudioAgentReturnPendingSteeringDrafts, imgStudioAgentScrollLog, imgStudioAgentSetStatus, imgStudioAgentShowPanel, imgStudioAgentState, imgStudioAgentSyncBadge, imgStudioGetOriginalSourceUri } from './agent-skills.js';
import { imgStudioAgentAddStagedCard, imgStudioAgentHandleToolResult, imgStudioAgentHandleToolStart, imgStudioAgentHandleUiAction, imgStudioAgentRenderAskUser } from './agent-ui-actions.js';
import { imgStudioActionWindow, imgStudioExportMaskB64, imgStudioLoadDataUrlOntoCanvas, imgStudioPushUndo } from '../core/canvas-tools.js';
import { imgStudioCanvasB64, imgStudioCanvasHasContent, imgStudioCollectLoras, imgStudioNormRefRegion, imgStudioReadyCompatCnNames, imgStudioRenderCnUnits, imgStudioRenderMaskOverlay, imgStudioUpdateCnCount } from '../core/controlnet.js';
import { imgStudioAbortActiveOps, imgStudioActiveAbortControllers, imgStudioActiveModelInfo, imgStudioBeginAbortableOp, imgStudioEndAbortableOp, imgStudioIntOr, imgStudioMaskHasContent, imgStudioPrepareAssistImageB64, imgStudioRecommendedForModel, imgStudioRenderSelectionOverlay, imgStudioSetStatus, imgStudioSetWorkflow, imgStudioShowError, imgStudioUpdateLoraCount } from '../core/core.js';
import { imgStudioActiveControlNetsPayload, imgStudioSetBusy, imgStudioSyncCanvasBlocker } from '../core/payload-history.js';
import { imgStudioAiEditChatHistoryPayload, imgStudioRenderAiEditChat, imgStudioRenderAiEditRefs, imgStudioResetAiEditChat } from '../edit/layers-compose.js';
import { imgStudioBuildLayerStackSummary, imgStudioEnsureLayerShortIds, imgStudioNormBlendKey } from '../edit/layers-render.js';
import { imgStudioApplyWorkflowPlanFromRes, imgStudioExtraRefsPayload, imgStudioFormatRegionTag, imgStudioFormatWorkflowPlanSummary, imgStudioNamedRefsPayload, imgStudioPushAiEditTurn, imgStudioRenderWorkflowPlan, imgStudioSyncExtraNamedRefs } from '../edit/prompt-assist.js';
import { imgStudioCompositeLayersPreview, imgStudioRenderLayersList } from '../pro/pro-helpers.js';

export function imgStudioAgentHandleEvent(eventName, payload) {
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
    else if (eventName === 'replay_reset') {
        imgStudioAgentFlushTurnText();
        imgStudioAgentClearToolTimers();
        imgStudioAgentState.lastEventSeq = 0;
        imgStudioAgentState.toolCards.clear();
        imgStudioAgentState.turnMsgEls.clear();
        imgStudioAgentState.turnThinkEls.clear();
        imgStudioAgentState.turnTextBuf.clear();
        if (typeof imgStudioCompositeLayersPreview === 'function')
            imgStudioCompositeLayersPreview();
        if (typeof imgStudioRenderLayersList === 'function')
            imgStudioRenderLayersList();
        imgStudioAgentSetStatus('Stream replay window expired — send a follow-up to continue', false);
        imgStudioAgentSyncBadge();
    }
    else if (eventName === 'done') {
        imgStudioAgentFlushTurnText();
        imgStudioAgentClearToolTimers();
        if (ev.session_id)
            imgStudioAgentState.sessionId = String(ev.session_id);
        let returnedSteerCount = 0;
        const rawReturned = Array.isArray(ev.returned_steering)
            ? ev.returned_steering
            : (typeof ev.returned_steering === 'string' && ev.returned_steering.trim() ? [ev.returned_steering] : []);
        if (rawReturned.length > 0) {
            const texts = rawReturned
                .map((it) => (typeof it === 'string' ? it : (it && typeof it === 'object' ? (it.message || it.text || '') : '')))
                .map((s) => String(s || '').trim())
                .filter((s) => s.length > 0);
            if (texts.length > 0) {
                returnedSteerCount = texts.length;
                const compEl = document.getElementById('img_agent_composer_input');
                if (compEl) {
                    const cur = String(compEl.value || '').trim();
                    const joined = texts.join('\n');
                    compEl.value = cur ? (joined + '\n' + cur) : joined;
                    if (typeof imgStudioAgentResizeComposer === 'function')
                        imgStudioAgentResizeComposer();
                }
                else if (Array.isArray(imgStudioAgentState.steeringQueue)) {
                    texts.forEach((t) => imgStudioAgentState.steeringQueue.push({ id: 'ret_' + Date.now() + '_' + Math.random().toString(36).slice(2, 6), text: t, sent: false, consumed: false }));
                }
            }
        }
        if (ev.status === 'waiting_user') {
            imgStudioAgentSetStatus('Waiting for your reply…', false);
        }
        else {
            const turnsUsed = ev.turns_used !== undefined ? String(ev.turns_used) : '?';
            const stagedCnt = ev.staged_count !== undefined ? String(ev.staged_count) : String(imgStudioAgentState.staged.length);
            const steerNote = returnedSteerCount > 0 ? (' · returned ' + returnedSteerCount + ' steering note(s)') : '';
            imgStudioAgentSetStatus((ev.status ? String(ev.status) : 'Ready') + ' (' + turnsUsed + ' turns, ' + stagedCnt + ' staged)' + steerNote, false);
        }
        imgStudioAgentSyncBadge();
    }
    else if (eventName === 'error') {
        imgStudioAgentFlushTurnText();
        imgStudioAgentFailRunningTools('interrupted');
        const code = ev.code ? '[' + String(ev.code) + '] ' : '';
        const msg = ev.message ? String(ev.message) : 'agent error';
        imgStudioAgentSetStatus(code + msg, true);
        const body = imgStudioAgentGetOrCreateAssistantMsg('err_' + Date.now() + '_' + (++state.imgStudioAgentErrSeq));
        if (body)
            body.textContent = code + msg;
        imgStudioAgentScrollLog();
    }
}
export async function imgStudioAgentParseSseStream(response, onEvent) {
    if (!response.body || typeof response.body.getReader !== 'function') {
        throw new Error('Streaming SSE body unavailable in this browser');
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let buffer = '';
    let curEvent = 'message';
    let curId = '';
    let curData = [];
    const dispatch = () => {
        if (curData.length === 0) {
            curEvent = 'message';
            curId = '';
            return;
        }
        const raw = curData.join('\n');
        const evt = curEvent;
        const idStr = curId;
        curEvent = 'message';
        curId = '';
        curData = [];
        let parsed = null;
        try {
            parsed = JSON.parse(raw);
        }
        catch (_e) {
            const snippet = raw.slice(0, 200);
            if (evt === 'done') {
                onEvent('error', { code: 'sse_parse_error', message: 'Malformed done event: ' + snippet, parse_error: true }, 0);
                return;
            }
            if (evt === 'error') {
                onEvent('error', { code: 'sse_parse_error', message: snippet || 'Malformed error event', parse_error: true }, 0);
                return;
            }
            parsed = { delta: raw, parse_error: true };
        }
        const idNum = idStr ? parseInt(idStr, 10) : NaN;
        const seqNum = (Number.isFinite(idNum) && idNum > 0)
            ? idNum
            : ((parsed && Number.isFinite(Number(parsed.seq)) && Number(parsed.seq) > 0) ? Math.floor(Number(parsed.seq)) : 0);
        onEvent(evt, parsed, seqNum);
    };
    const processLine = (rawLine) => {
        const line = rawLine.endsWith('\r') ? rawLine.slice(0, -1) : rawLine;
        if (line === '') {
            dispatch();
        }
        else if (line.startsWith(':')) {
            // SSE comment heartbeat
        }
        else if (line.startsWith('id:')) {
            curId = line.slice(3).trim();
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
export function imgStudioAgentLayersMeta() {
    if (!Array.isArray(state.imgStudioLayers) || state.imgStudioLayers.length === 0)
        return [];
    if (typeof imgStudioEnsureLayerShortIds === 'function')
        imgStudioEnsureLayerShortIds();
    const canvas = document.getElementById('img_canvas');
    const cw = (canvas && canvas.width > 0) ? Math.round(Number(canvas.width)) : 0;
    const ch = (canvas && canvas.height > 0) ? Math.round(Number(canvas.height)) : 0;
    const normBlend = typeof imgStudioNormBlendKey === 'function' ? imgStudioNormBlendKey : (v) => String(v || 'normal');
    return state.imgStudioLayers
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
            active: (l.id === state.imgStudioActiveLayerId),
            is_base: Boolean(l.isBase),
            is_base_mask: Boolean(l.isBaseMask),
            clip: Boolean(l.clip),
            has_mask: Boolean(l.maskCanvas || l.maskB64),
            agent_layer_id: l.agentLayerId ? String(l.agentLayerId).slice(0, 64) : '',
        }));
}
export async function imgStudioAgentRun(opts) {
    const o = (opts && typeof opts === 'object') ? opts : {};
    const isReconnect = !!o.reconnect;
    const userReply = typeof o.userReply === 'string' ? o.userReply.trim() : '';
    const explicitInstr = typeof o.instruction === 'string' ? o.instruction.trim() : '';
    const compEl = document.getElementById('img_agent_composer_input');
    const instruction = (userReply || isReconnect) ? '' : (explicitInstr || (compEl ? compEl.value.trim() : ''));
    if (!instruction && !userReply && !isReconnect) {
        imgStudioAgentShowPanel(true);
        imgStudioAgentSetStatus('Enter a message first', true);
        if (compEl)
            compEl.focus();
        return;
    }
    if (imgStudioAgentState.running && !userReply && !isReconnect) {
        await imgStudioAgentQueueSteer(instruction);
        return;
    }
    imgStudioActionWindow.flushBarrier();
    const preAwaitSeq = imgStudioAgentState.runSeq;
    imgStudioAgentState.running = true;
    if (state.imgStudioAgentApplyQueue) {
        try {
            await state.imgStudioAgentApplyQueue;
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
    if (state.imgStudioAiEditAbortController) {
        try { state.imgStudioAiEditAbortController.abort(); } catch (_e) { }
    }
    const aiAbort = typeof imgStudioBeginAbortableOp === 'function' ? imgStudioBeginAbortableOp() : (typeof AbortController !== 'undefined' ? new AbortController() : null);
    const mySeq = ++imgStudioAgentState.runSeq;
    state.imgStudioAiEditAbortController = aiAbort;
    imgStudioAgentState.activeAbort = aiAbort;
    imgStudioAgentState.running = true;
    imgStudioSyncCanvasBlocker();
    imgStudioAgentClearToolTimers();
    if (!isReconnect) {
        imgStudioAgentState.reconnectAttempts = 0;
        imgStudioAgentState.toolCards.clear();
        imgStudioAgentState.turnMsgEls.clear();
        imgStudioAgentState.turnThinkEls.clear();
        imgStudioAgentState.turnTextBuf.clear();
    }
    imgStudioAgentShowPanel(true);
    imgStudioAgentSyncBadge();
    const pendingAttachments = (!isReconnect && !o.skipAttachments && Array.isArray(imgStudioAgentState.attachments))
        ? imgStudioAgentState.attachments.slice(0, IMG_STUDIO_AGENT_MAX_REFS)
        : [];
    const referenceImagesPayload = pendingAttachments.map((att) => ({
        image_b64: att.dataUrl,
        label: att.name,
    }));
    if (!isReconnect && !o.skipAttachments && pendingAttachments.length > 0) {
        imgStudioAgentState.attachments = [];
        imgStudioAgentRenderAttachments();
    }
    if (!isReconnect) {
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
    }
    imgStudioAgentSetStatus(isReconnect ? ('Reconnecting from seq ' + imgStudioAgentState.lastEventSeq + '…') : 'Thinking…', false);
    const effortEl = document.getElementById('img_agent_reasoning_effort');
    const reasoningEffort = (effortEl && (effortEl.value === 'low' || effortEl.value === 'medium' || effortEl.value === 'high')) ? effortEl.value : 'medium';
    const info = typeof imgStudioActiveModelInfo === 'function' ? imgStudioActiveModelInfo() : { name: '' };
    const hasMask = typeof imgStudioMaskHasContent === 'function' ? imgStudioMaskHasContent() : false;
    const isFollowUp = isReconnect || !!userReply || (!!imgStudioAgentState.sessionId && !o.forceNewSession);
    const priorHistory = Array.isArray(imgStudioAgentState.chatHistory)
        ? imgStudioAgentState.chatHistory.slice(-20)
        : [];
    if (!imgStudioAgentState.originalGoal && !userReply && !isReconnect && instruction) {
        imgStudioAgentState.originalGoal = String(instruction).trim().slice(0, 2000);
    }
    if (!isReconnect) {
        imgStudioAgentRecordHistory('user', userReply || instruction);
    }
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
            const stagedNewerThanCanvas = typeof st.canvas_rev !== 'number' || typeof state.imgStudioCanvasRev !== 'number' || st.canvas_rev >= state.imgStudioCanvasRev;
            if (!autoApplyOn && stagedNewerThanCanvas) {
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
    body.loras = typeof imgStudioCollectLoras === 'function' ? imgStudioCollectLoras() : [];
    body.controlnets = typeof imgStudioActiveControlNetsPayload === 'function' ? imgStudioActiveControlNetsPayload(true) : [];
    body.undo_depth = Array.isArray(state.imgStudioUndoStack) ? state.imgStudioUndoStack.length : 0;
    body.redo_depth = Array.isArray(state.imgStudioRedoStack) ? state.imgStudioRedoStack.length : 0;
    const activeL = Array.isArray(state.imgStudioLayers) ? state.imgStudioLayers.find((l) => l && l.id === state.imgStudioActiveLayerId) : null;
    body.active_layer_id = (activeL && activeL.shortId) ? String(activeL.shortId) : (state.imgStudioActiveLayerId || '');
    body.client_skills = imgStudioAgentLoadSessionSkills();
    body.snapshot_names = state.imgStudioSnapshots instanceof Map ? Array.from(state.imgStudioSnapshots.keys()) : [];
    if (isReconnect && imgStudioAgentState.lastEventSeq > 0)
        body.since_seq = imgStudioAgentState.lastEventSeq;
    let shouldReconnect = false;
    let nextPendingSteer = '';
    let sawReplayReset = false;
    try {
        const resp = await reqRaw('/v1/image/agent/edit', 'POST', JSON.stringify(body), aiAbort ? aiAbort.signal : undefined);
        if (mySeq !== imgStudioAgentState.runSeq || imgStudioAgentState.activeAbort !== aiAbort)
            return;
        if (!resp.ok) {
            const txt = await resp.text();
            throw new Error('/v1/image/agent/edit -> HTTP ' + resp.status + ': ' + txt.slice(0, 400));
        }
        let sawTerminalEvent = false;
        await imgStudioAgentParseSseStream(resp, (evName, payload, seqNum) => {
            if (mySeq !== imgStudioAgentState.runSeq || imgStudioAgentState.activeAbort !== aiAbort)
                return;
            if (evName === 'replay_reset') {
                sawReplayReset = true;
                sawTerminalEvent = true;
                imgStudioAgentState.lastEventSeq = 0;
                imgStudioAgentHandleEvent(evName, payload);
                return;
            }
            if (seqNum > 0) {
                if (seqNum <= imgStudioAgentState.lastEventSeq)
                    return;
                imgStudioAgentState.lastEventSeq = seqNum;
            }
            if ((evName === 'done' || evName === 'error') && !(payload && payload.parse_error))
                sawTerminalEvent = true;
            imgStudioAgentHandleEvent(evName, payload);
        });
        if (mySeq !== imgStudioAgentState.runSeq || imgStudioAgentState.activeAbort !== aiAbort)
            return;
        if (!sawTerminalEvent) {
            if (!sawReplayReset && imgStudioAgentState.sessionId && imgStudioAgentState.lastEventSeq > 0 && imgStudioAgentState.reconnectAttempts < 2) {
                imgStudioAgentState.reconnectAttempts++;
                shouldReconnect = true;
            }
            else {
                throw new Error('Connection lost (server restarted or crashed mid-run).');
            }
        }
        else {
            imgStudioAgentState.reconnectAttempts = 0;
            const queuedLocal = Array.isArray(imgStudioAgentState.steeringQueue)
                ? imgStudioAgentState.steeringQueue.filter((it) => it && !it.consumed && String(it.text || '').trim().length > 0)
                : [];
            imgStudioAgentState.steeringQueue = [];
            if (queuedLocal.length > 0)
                nextPendingSteer = queuedLocal.map((it) => String(it.text || '').trim()).join('\n');
        }
    }
    catch (e) {
        if (mySeq !== imgStudioAgentState.runSeq)
            return;
        imgStudioAgentFlushTurnText();
        if (e && e.name === 'AbortError') {
            imgStudioAgentFailRunningTools('stopped');
            const retCnt = imgStudioAgentReturnPendingSteeringDrafts();
            imgStudioAgentSetStatus(retCnt > 0 ? ('Stopped — returned ' + retCnt + ' steering draft(s)') : 'Stopped', false);
        }
        else if (!sawReplayReset && imgStudioAgentState.sessionId && imgStudioAgentState.lastEventSeq > 0 && imgStudioAgentState.reconnectAttempts < 2) {
            imgStudioAgentState.reconnectAttempts++;
            shouldReconnect = true;
        }
        else {
            const msg = e && e.message ? e.message : String(e);
            imgStudioAgentFailRunningTools('interrupted');
            const retCnt = imgStudioAgentReturnPendingSteeringDrafts();
            imgStudioAgentSetStatus(retCnt > 0 ? (msg + ' (returned ' + retCnt + ' draft(s))') : msg, true);
            const body = imgStudioAgentGetOrCreateAssistantMsg('err_' + Date.now() + '_' + (++state.imgStudioAgentErrSeq));
            if (body)
                body.textContent = msg;
            imgStudioAgentScrollLog();
        }
    }
    finally {
        if (state.imgStudioAiEditAbortController === aiAbort)
            state.imgStudioAiEditAbortController = null;
        if (imgStudioAgentState.activeAbort === aiAbort) {
            imgStudioAgentState.activeAbort = null;
            imgStudioAgentState.running = false;
            imgStudioSyncCanvasBlocker();
            imgStudioAgentClearToolTimers();
        }
        if (typeof imgStudioEndAbortableOp === 'function')
            imgStudioEndAbortableOp(aiAbort);
        imgStudioAgentSyncBadge();
    }
    if (shouldReconnect && mySeq === imgStudioAgentState.runSeq) {
        const delayMs = 500 * Math.max(1, imgStudioAgentState.reconnectAttempts);
        setTimeout(() => {
            if (mySeq === imgStudioAgentState.runSeq && !imgStudioAgentState.running)
                imgStudioAgentRun({ reconnect: true });
        }, delayMs);
    }
    else if (nextPendingSteer && mySeq === imgStudioAgentState.runSeq) {
        imgStudioAgentRun({ userReply: nextPendingSteer });
    }
}
export async function imgStudioClearAiEdits(opts) {
    const o = opts && typeof opts === 'object' ? opts : {};
    imgStudioActionWindow.cancelScope('');
    const restoreOriginal = o.restoreOriginal !== false;
    const keepChat = !!o.keepChat;
    ++state.imgStudioAssistSeq;
    state.imgStudioBatchCancelled = true;
    state.imgStudioGridCancel = true;
    state.imgStudioBatchQueueCancel = true;
    const shouldInterrupt = !!(state.imgStudioGenerating || imgStudioActiveAbortControllers.size > 0);
    imgStudioAbortActiveOps();
    if (shouldInterrupt)
        reqJson('/sdapi/v1/interrupt', 'POST', '{}').catch(() => { });
    if (typeof imgStudioPushUndo === 'function')
        imgStudioPushUndo();
    if (typeof imgStudioSetBusy === 'function')
        imgStudioSetBusy(false);
    const origUri = imgStudioGetOriginalSourceUri();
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
    if (state.imgStudioMaskCtx && state.imgStudioMaskBuf)
        state.imgStudioMaskCtx.clearRect(0, 0, state.imgStudioMaskBuf.width, state.imgStudioMaskBuf.height);
    state.imgStudioAutoMaskApplied = false;
    state.imgStudioOutpaintApplied = false;
    state.imgStudioMaskDirty = true;
    state.imgStudioSelection = { active: false, coverage: 0, bbox: null, maskB64: '' };
    state.imgStudioAutoSelectionApplied = false;
    state.imgStudioPcSelImg = null;
    state.imgStudioPcSelImgSrc = '';
    state.imgStudioPcCropRect = null;
    state.imgStudioPcLassoPts = [];
    const invEl = document.getElementById('img_mask_invert_server');
    if (invEl)
        invEl.checked = false;
    if (typeof imgStudioRenderMaskOverlay === 'function')
        imgStudioRenderMaskOverlay();
    if (typeof imgStudioRenderSelectionOverlay === 'function')
        imgStudioRenderSelectionOverlay();
    if (Array.isArray(state.imgStudioLayers)) {
        state.imgStudioLayers = state.imgStudioLayers.filter((l) => !(l && l.aiGenerated));
        if (!state.imgStudioLayers.some((l) => l && l.id === state.imgStudioActiveLayerId))
            state.imgStudioActiveLayerId = 'layer_base';
        if (typeof imgStudioCompositeLayersPreview === 'function')
            imgStudioCompositeLayersPreview();
        if (typeof imgStudioRenderLayersList === 'function')
            imgStudioRenderLayersList();
    }
    if (Array.isArray(state.imgStudioCnUnits)) {
        state.imgStudioCnUnits = state.imgStudioCnUnits.filter((u) => !(u && u.auto_planned));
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
            imgStudioAgentClearLocalUi(true, { preserveRailTab: o.preserveRailTab !== false });
    }
    else {
        const agentAbort = imgStudioAgentState.activeAbort;
        imgStudioAgentState.runSeq++;
        imgStudioAgentState.activeAbort = null;
        imgStudioAgentState.running = false;
        imgStudioSyncCanvasBlocker();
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
        if (state.imgStudioAiEditChat) {
            if (typeof imgStudioAgentClosePreview === 'function')
                imgStudioAgentClosePreview();
            state.imgStudioAiEditChat.latestOutputUri = origUri || '';
            state.imgStudioAiEditChat.composedPreviewUri = '';
            state.imgStudioAiEditChat.lastComposeMeta = null;
            state.imgStudioAiEditChat.workflowPlan = [];
            state.imgStudioAiEditChat.currentStepIndex = 0;
            state.imgStudioAiEditChat.pendingPlan = null;
            if (typeof imgStudioRenderWorkflowPlan === 'function')
                imgStudioRenderWorkflowPlan();
            if (typeof imgStudioRenderAiEditRefs === 'function')
                imgStudioRenderAiEditRefs();
            if (typeof imgStudioRenderAiEditChat === 'function')
                imgStudioRenderAiEditChat();
        }
    }
    if (typeof window !== 'undefined')
        state.imgStudioAgentApplyQueue = Promise.resolve();
    const aiEditInput = document.getElementById('img_ai_edit_input');
    if (aiEditInput)
        aiEditInput.value = '';
    state.imgStudioAssistLastPlan = null;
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
export function imgStudioFormatAiEditTurnSummary(res, fallbackStatus, composeMeta) {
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
export async function imgStudioPlanAiEditWorkflowOnly() {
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
    if (state.imgStudioGenerating) {
        setInlineStatus('generation already running', true);
        return;
    }
    const inputText = instrEl ? String(instrEl.value || '').trim() : '';
    const isFollowUp = !!(state.imgStudioAiEditChat.active && (state.imgStudioAiEditChat.latestOutputUri || state.imgStudioAiEditChat.originalSourceUri));
    if (!inputText) {
        setInlineStatus(isFollowUp ? 'Enter revision feedback first' : 'Describe the workflow to plan first', true);
        if (instrEl)
            instrEl.focus();
        return;
    }
    const hasCanvas = imgStudioCanvasHasContent();
    if (!hasCanvas && !state.imgStudioLastOutputUri && !(isFollowUp && state.imgStudioAiEditChat.originalSourceUri)) {
        setInlineStatus('Drop or generate an image first', true);
        return;
    }
    const seq = ++state.imgStudioAssistSeq;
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
            const rawImg = hasCanvas ? imgStudioCanvasB64() : state.imgStudioLastOutputUri;
            originalImgB64 = await imgStudioPrepareAssistImageB64(rawImg);
            if (seq !== state.imgStudioAssistSeq)
                return;
            const preservedSavedRefs = Array.isArray(state.imgStudioAiEditChat.namedRefs)
                ? state.imgStudioAiEditChat.namedRefs.filter((nr) => nr && !nr.userAttached)
                : [];
            state.imgStudioAiEditChat = {
                active: true,
                round: 1,
                originalInstruction: inputText,
                originalPrompt: originalPrompt,
                originalSourceUri: originalImgB64,
                originalSourceManualRev: state.imgStudioManualEditRev,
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
            originalPrompt = state.imgStudioAiEditChat.originalPrompt;
            const liveOrig = (state.imgStudioAiEditChat.originalSourceUri && state.imgStudioAiEditChat.originalSourceManualRev === state.imgStudioManualEditRev) ? state.imgStudioAiEditChat.originalSourceUri : '';
            originalImgB64 = liveOrig || (await imgStudioPrepareAssistImageB64(imgStudioCanvasB64()));
            if (seq !== state.imgStudioAssistSeq)
                return;
            effectiveInstr = state.imgStudioAiEditChat.originalInstruction || inputText;
            userFeedback = inputText;
            state.imgStudioAiEditChat.pendingPlan = null;
            imgStudioPushAiEditTurn({ role: 'user', text: inputText, meta: 'Plan revision' });
        }
        imgStudioRenderAiEditRefs();
        imgStudioRenderAiEditChat();
        if (instrEl)
            instrEl.value = '';
        const info = imgStudioActiveModelInfo();
        const rec = imgStudioRecommendedForModel(info.name, info.rawArch || info.arch);
        const compatCns = imgStudioReadyCompatCnNames(info.arch);
        const availLoras = state.imgStudioLoras.map((l) => (l && l.name ? String(l.name) : '')).filter(Boolean);
        const wEl = document.getElementById('img_width');
        const hEl = document.getElementById('img_height');
        const hasMask = imgStudioMaskHasContent();
        const maskB64 = hasMask ? imgStudioExportMaskB64() : '';
        const extraRefs = imgStudioExtraRefsPayload();
        const namedRefs = imgStudioNamedRefsPayload(extraRefs.length);
        const planPayload = {
            action: 'plan_edit',
            instruction: effectiveInstr,
            chat_history: imgStudioAiEditChatHistoryPayload(state.imgStudioAiEditChat.turns),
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
            workflow_plan: state.imgStudioAiEditChat.workflowPlan,
            layer_stack: imgStudioBuildLayerStackSummary(state.imgStudioAiEditChat.round || 1),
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
        if (seq !== state.imgStudioAssistSeq)
            return;
        if (!r || r.ok === false) {
            const errMsg = (r && r.notes) ? String(r.notes) : 'assistant returned no workflow plan';
            setInlineStatus(errMsg, true);
            imgStudioPushAiEditTurn({ role: 'assistant', text: errMsg, meta: 'Plan error' });
            imgStudioRenderAiEditChat();
            return;
        }
        imgStudioApplyWorkflowPlanFromRes(r);
        state.imgStudioAiEditChat.pendingPlan = r;
        const planLines = imgStudioFormatWorkflowPlanSummary(state.imgStudioAiEditChat.workflowPlan);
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
        imgStudioPushAiEditTurn({ role: 'assistant', text: summary, meta: 'Plan ready' });
        imgStudioRenderWorkflowPlan();
        imgStudioRenderAiEditChat();
        setInlineStatus('workflow plan ready — review or click Run Planned Workflow', false);
    }
    catch (e) {
        if (seq !== state.imgStudioAssistSeq)
            return;
        const msg = e && e.message ? e.message : String(e);
        setInlineStatus('workflow planning failed', true);
        imgStudioShowError('Plan Workflow: ' + msg);
    }
    finally {
        if (seq === state.imgStudioAssistSeq)
            setAssistDisabled(false);
        imgStudioRenderAiEditChat();
    }
}
