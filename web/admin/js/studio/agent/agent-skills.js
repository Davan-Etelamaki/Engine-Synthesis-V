import { isNearBottom, reqJson, reqRaw } from '../../core/api-sse.js';
import { state } from '../../store/state.js';
import { imgStudioReadImageFileAsDataUrl } from '../core/controlnet.js';
import { imgStudioEndAbortableOp, imgStudioIsAllowedMime, imgStudioSafeDataUrl } from '../core/core.js';
import { imgStudioSyncCanvasBlocker } from '../core/payload-history.js';
import { esvPortalOverlay } from '../../tabs/overview.js';

// ---------- Agentic Image Edit Chat (POST /v1/image/agent/edit + /commit) ----------
export const IMG_STUDIO_AGENT_MAX_REFS = 8;
export const imgStudioAgentState = {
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
    lastEventSeq: 0,
    steeringQueue: [],
    reconnectAttempts: 0,
};
export const IMG_STUDIO_AGENT_CTX_KEY = 'esv_img_agent_ctx_v1';
export const IMG_STUDIO_AGENT_SKILLS_KEY = 'esv_img_agent_skills_v1';
export const imgStudioAgentSkillsCache = {
    base: [],
    server: [],
    loaded: false,
};
export function imgStudioAgentNormalizeSkill(raw) {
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
export function imgStudioAgentLoadSessionSkills() {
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
export function imgStudioAgentSaveSessionSkills(list) {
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
export function imgStudioAgentUpsertSessionSkill(raw) {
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
export function imgStudioAgentDeleteSessionSkill(skillId) {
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
export function imgStudioAgentSetSkillsStatus(text, isErr) {
    const el = document.getElementById('img_agent_skills_status');
    if (!el)
        return;
    el.textContent = text ? String(text) : '';
    el.classList.toggle('err', !!isErr);
}
export function imgStudioAgentClearSkillForm() {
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
export function imgStudioAgentFillSkillForm(skill, scope) {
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
export function imgStudioAgentRenderSkillsList() {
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
export async function imgStudioAgentFetchSkills() {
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
export async function imgStudioAgentDeleteServerSkill(skillId) {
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
export async function imgStudioAgentSaveSkillFromForm() {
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
export function imgStudioAgentLoadCtx() {
    // Chat history and originalGoal are strictly in-memory; purge any stale persisted key on load.
    try {
        if (typeof window !== 'undefined' && window.sessionStorage)
            window.sessionStorage.removeItem(IMG_STUDIO_AGENT_CTX_KEY);
    }
    catch (_e) { }
}
export function imgStudioAgentRecordHistory(role, text) {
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
export function imgStudioAgentFlushTurnText() {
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
export function imgStudioAgentDataUri(raw) {
    return imgStudioSafeDataUrl(raw);
}
export function imgStudioAgentSetStatus(text, isErr) {
    const elStatus = document.getElementById('img_agent_status');
    if (!elStatus)
        return;
    elStatus.textContent = text ? String(text) : 'Ready';
    elStatus.style.color = isErr ? '#fca5a5' : '';
}
export function imgStudioAgentAutoApplyEnabled() {
    const chk = document.getElementById('img_agent_auto_apply');
    return chk ? !!chk.checked : true;
}
export function imgStudioAgentResizeComposer() {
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
export function imgStudioSetRailTab(which) {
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
export function imgStudioAgentSetExpanded(expanded) {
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
export function imgStudioAgentShowPanel(show) {
    imgStudioSetRailTab(show ? 'agent' : 'controls');
}
export function imgStudioAgentSyncBadge() {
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
    if (sendBtn) {
        sendBtn.disabled = false;
        sendBtn.textContent = isRunning ? 'Steer' : 'Send';
        sendBtn.title = isRunning
            ? 'Send mid-run steering note (unsent drafts return to composer on Stop)'
            : 'Send message in the current agent chat thread';
    }
    const stopBtn = document.getElementById('img_agent_stop_btn');
    if (stopBtn)
        stopBtn.disabled = !isRunning;
}
export const ESV_MAX_QUEUED_DISPLAY = 3;
export function esvRenderQueuedMessages(containerEl, queue) {
    if (!containerEl)
        return { shown: 0, overflow: 0 };
    containerEl.textContent = '';
    const pending = Array.isArray(queue)
        ? queue.filter((it) => it && !it.consumed && String(it.text || '').trim().length > 0)
        : [];
    if (pending.length === 0) {
        containerEl.classList.remove('visible');
        return { shown: 0, overflow: 0 };
    }
    containerEl.classList.add('visible');
    const shown = pending.slice(0, ESV_MAX_QUEUED_DISPLAY);
    for (let i = 0; i < shown.length; i++) {
        const row = document.createElement('div');
        row.className = 'img-agent-queued-item';
        row.textContent = String(i + 1) + '. ' + String(shown[i].text).trim();
        containerEl.appendChild(row);
    }
    const overflow = Math.max(0, pending.length - ESV_MAX_QUEUED_DISPLAY);
    if (overflow > 0) {
        const more = document.createElement('div');
        more.className = 'img-agent-queued-more';
        more.textContent = '+' + String(overflow) + ' more queued';
        containerEl.appendChild(more);
    }
    return { shown: shown.length, overflow };
}
export function imgStudioAgentReturnPendingSteeringDrafts() {
    if (!Array.isArray(imgStudioAgentState.steeringQueue) || imgStudioAgentState.steeringQueue.length === 0) {
        esvRenderQueuedMessages(document.getElementById('img_agent_queued_display'), []);
        return 0;
    }
    const unconsumed = imgStudioAgentState.steeringQueue.filter((it) => it && !it.consumed && String(it.text || '').trim().length > 0);
    imgStudioAgentState.steeringQueue = [];
    esvRenderQueuedMessages(document.getElementById('img_agent_queued_display'), []);
    if (unconsumed.length === 0)
        return 0;
    const compEl = document.getElementById('img_agent_composer_input');
    if (compEl) {
        const returnedText = unconsumed.map((it) => String(it.text || '').trim()).join('\n');
        const cur = String(compEl.value || '').trim();
        compEl.value = cur ? (returnedText + '\n' + cur) : returnedText;
        imgStudioAgentResizeComposer();
    }
    return unconsumed.length;
}
export async function imgStudioAgentQueueSteer(rawText) {
    const clean = String(rawText || '').trim();
    if (!clean)
        return false;
    const entry = { id: 'steer_' + Date.now() + '_' + (imgStudioAgentState.steeringQueue.length + 1), text: clean, sent: false, consumed: false };
    imgStudioAgentState.steeringQueue.push(entry);
    esvRenderQueuedMessages(document.getElementById('img_agent_queued_display'), imgStudioAgentState.steeringQueue);
    const compEl = document.getElementById('img_agent_composer_input');
    if (compEl && compEl.value.trim() === clean) {
        compEl.value = '';
        imgStudioAgentResizeComposer();
    }
    const logEl = document.getElementById('img_agent_chat_log');
    if (logEl) {
        const chip = document.createElement('div');
        chip.className = 'img-agent-ui-action-chip';
        chip.textContent = 'Steering queued: ' + clean;
        logEl.appendChild(chip);
        imgStudioAgentScrollLog();
    }
    imgStudioAgentSetStatus('Steering queued (' + imgStudioAgentState.steeringQueue.length + ')', false);
    if (imgStudioAgentState.sessionId) {
        try {
            const resp = await reqRaw('/v1/image/agent/steer', 'POST', JSON.stringify({
                session_id: imgStudioAgentState.sessionId,
                message: clean,
            }));
            if (resp && resp.ok) {
                entry.sent = true;
                entry.consumed = true;
                esvRenderQueuedMessages(document.getElementById('img_agent_queued_display'), imgStudioAgentState.steeringQueue);
                imgStudioAgentSetStatus('Steering delivered to active run', false);
            }
        }
        catch (_e) {
            // Keep queued locally for automatic follow-up or draft-return on Stop.
        }
    }
    return true;
}
export function imgStudioAgentClearToolTimers() {
    imgStudioAgentState.toolCards.forEach((rec) => {
        if (rec && rec.timerId) {
            clearInterval(rec.timerId);
            rec.timerId = null;
        }
    });
}
export function imgStudioAgentFailRunningTools(reason) {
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
            imgStudioAgentUpdateToolGroupSummary(rec.card);
        }
    });
}
export function imgStudioGetOriginalSourceUri() {
    if (state.imgStudioAiEditChat && state.imgStudioAiEditChat.originalSourceUri)
        return String(state.imgStudioAiEditChat.originalSourceUri);
    if (typeof imgStudioAgentState === 'object' && imgStudioAgentState && imgStudioAgentState.originalImageB64)
        return typeof imgStudioAgentDataUri === 'function' ? imgStudioAgentDataUri(imgStudioAgentState.originalImageB64) : String(imgStudioAgentState.originalImageB64);
    return '';
}
export function imgStudioAgentStopRun() {
    const curAbort = imgStudioAgentState.activeAbort;
    imgStudioAgentState.runSeq++;
    imgStudioAgentState.activeAbort = null;
    imgStudioAgentState.running = false;
    imgStudioSyncCanvasBlocker();
    imgStudioAgentFlushTurnText();
    imgStudioAgentFailRunningTools('stopped');
    if (curAbort) {
        if (state.imgStudioAiEditAbortController === curAbort)
            state.imgStudioAiEditAbortController = null;
        try { curAbort.abort(); } catch (_e) { }
        if (typeof imgStudioEndAbortableOp === 'function')
            imgStudioEndAbortableOp(curAbort);
    }
    if (typeof reqJson === 'function')
        reqJson('/sdapi/v1/interrupt', 'POST', '{}').catch(() => { });
    const returnedCount = imgStudioAgentReturnPendingSteeringDrafts();
    imgStudioAgentSetStatus(returnedCount > 0 ? ('Stopped — returned ' + returnedCount + ' steering draft(s)') : 'Stopped', false);
    imgStudioAgentSyncBadge();
    const compEl = document.getElementById('img_agent_composer_input');
    if (compEl)
        compEl.focus();
}
export function imgStudioAgentScrollLog(force) {
    const logEl = document.getElementById('img_agent_chat_log');
    if (!logEl)
        return;
    if (force || isNearBottom(logEl, 64))
        logEl.scrollTop = logEl.scrollHeight;
}
export function imgStudioAgentOpenPreview(uri, caption) {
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
    if (overlay) {
        esvPortalOverlay(overlay);
        overlay.style.display = 'flex';
    }
}
export function imgStudioAgentClosePreview() {
    const overlay = document.getElementById('img_agent_preview_overlay');
    const img = document.getElementById('img_agent_preview_img');
    if (overlay)
        overlay.style.display = 'none';
    if (img)
        img.removeAttribute('src');
}
export function imgStudioAgentClearLocalUi(resetSession, opts) {
    const preserveRailTab = !!(opts && opts.preserveRailTab);
    if (resetSession) {
        const curAbort = imgStudioAgentState.activeAbort;
        imgStudioAgentState.runSeq++;
        imgStudioAgentState.activeAbort = null;
        imgStudioAgentState.running = false;
        imgStudioSyncCanvasBlocker();
        if (curAbort) {
            if (state.imgStudioAiEditAbortController === curAbort)
                state.imgStudioAiEditAbortController = null;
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
        state.imgStudioAgentApplyQueue = Promise.resolve();
    const stagedList = document.getElementById('img_agent_staged_list');
    if (stagedList)
        stagedList.innerHTML = '';
    if (resetSession) {
        imgStudioAgentState.sessionId = '';
        imgStudioAgentState.originalGoal = '';
        imgStudioAgentState.originalImageB64 = '';
        imgStudioAgentState.chatHistory = [];
        imgStudioAgentState.turnTextBuf.clear();
        imgStudioAgentState.lastEventSeq = 0;
        imgStudioAgentState.steeringQueue = [];
        imgStudioAgentState.reconnectAttempts = 0;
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
        if (!preserveRailTab)
            imgStudioAgentShowPanel(true);
    }
    imgStudioAgentSyncBadge();
}
export function imgStudioAgentRenderAttachments() {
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
export function imgStudioAgentRemoveAttachment(idx) {
    if (!Array.isArray(imgStudioAgentState.attachments))
        return;
    if (idx < 0 || idx >= imgStudioAgentState.attachments.length)
        return;
    imgStudioAgentState.attachments.splice(idx, 1);
    imgStudioAgentRenderAttachments();
}
export function imgStudioAgentAddAttachments(fileList) {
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
export function imgStudioAgentAddUserMsg(text, attachments) {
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
export function imgStudioAgentGetOrCreateThinking(turnKey) {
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
export function imgStudioAgentGetOrCreateAssistantMsg(turnKey) {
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
export function imgStudioAgentUpdateToolGroupSummary(cardEl) {
    if (!cardEl || !cardEl.parentElement || !cardEl.parentElement.classList.contains('img-agent-tool-group-body'))
        return;
    const grp = cardEl.parentElement.parentElement;
    if (!grp || !grp.classList.contains('img-agent-tool-group'))
        return;
    const sum = grp.querySelector('summary');
    if (!sum)
        return;
    const cards = Array.from(cardEl.parentElement.querySelectorAll('.img-agent-tool-card'));
    let running = 0;
    let ok = 0;
    let err = 0;
    for (const c of cards) {
        if (c.classList.contains('running'))
            running++;
        else if (c.classList.contains('ok'))
            ok++;
        else if (c.classList.contains('err'))
            err++;
    }
    const name = grp.dataset['toolName'] || 'tool';
    const parts = [name + ' ×' + String(cards.length)];
    if (running > 0)
        parts.push(String(running) + ' running');
    if (ok > 0)
        parts.push(String(ok) + ' ok');
    if (err > 0)
        parts.push(String(err) + ' err');
    sum.textContent = parts.join(' · ');
}
