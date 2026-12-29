import { CHATS_STORAGE_KEY, clampPct, copyToClipboard, el, esvIsSurfaceVisible, flashButtonLabel, fmtCompact, isNearBottom, logLine, reqRaw } from '../core/api-sse.js';
import { state } from '../store/state.js';
import { renderPendingAttachments } from './chat-attachments.js';
import { renderMarkdownInto } from './chat-markdown.js';

// ---------- Tab 2: Interactive Chat & Vision Playground (Level-2) ----------
export const CHAT_MAX_SESSIONS = 32;
export const CHAT_MAX_TURNS = 200;
export const CHAT_KEEP_INACTIVE_IMAGES_SESSIONS = 3;
let chatSessions = [];
let activeSessionId = '';
let activeChatStreamGen = 0;
export function trimChatTurnsInPlace(turns) {
    if (!Array.isArray(turns) || turns.length <= CHAT_MAX_TURNS) {
        return false;
    }
    const dropped = turns.splice(0, turns.length - CHAT_MAX_TURNS);
    for (const t of dropped) {
        if (t && Array.isArray(t.images)) {
            t.images.length = 0;
            t.images = undefined;
        }
    }
    return true;
}
export function enforceChatSessionLimits() {
    for (const s of chatSessions) {
        if (s && Array.isArray(s.turns)) {
            trimChatTurnsInPlace(s.turns);
        }
    }
    if (Array.isArray(state.chatHistory)) {
        trimChatTurnsInPlace(state.chatHistory);
    }
    while (chatSessions.length > CHAT_MAX_SESSIONS) {
        let victimIdx = -1;
        let oldestTs = Infinity;
        for (let i = 0; i < chatSessions.length; i++) {
            const s = chatSessions[i];
            if (!s || s.id === activeSessionId) {
                continue;
            }
            const ts = typeof s.updatedAt === 'number' ? s.updatedAt : 0;
            if (ts <= oldestTs) {
                oldestTs = ts;
                victimIdx = i;
            }
        }
        if (victimIdx < 0) {
            break;
        }
        const [evicted] = chatSessions.splice(victimIdx, 1);
        if (evicted && Array.isArray(evicted.turns)) {
            for (const t of evicted.turns) {
                if (t && Array.isArray(t.images)) {
                    t.images.length = 0;
                    t.images = undefined;
                }
            }
            evicted.turns.length = 0;
        }
    }
    const inactive = chatSessions
        .filter((s) => s && s.id !== activeSessionId)
        .sort((a, b) => (typeof b.updatedAt === 'number' ? b.updatedAt : 0) - (typeof a.updatedAt === 'number' ? a.updatedAt : 0));
    for (let i = CHAT_KEEP_INACTIVE_IMAGES_SESSIONS; i < inactive.length; i++) {
        const s = inactive[i];
        if (!s || !Array.isArray(s.turns)) {
            continue;
        }
        for (const t of s.turns) {
            if (t && Array.isArray(t.images) && t.images.length > 0) {
                t.images.length = 0;
                t.images = undefined;
            }
        }
    }
}
export function makeSessionId() {
    return 'chat_' + Date.now().toString(36) + '_' + Math.random().toString(36).slice(2, 7);
}
export function deriveTitleFromText(text) {
    const cleaned = text
        .replace(/\[Attached file:[^\]]*\]\s*```[\s\S]*?```/g, '')
        .replace(/\s+/g, ' ')
        .trim();
    if (cleaned.length === 0) {
        return 'Attachment Chat';
    }
    return cleaned.length > 44 ? cleaned.slice(0, 44) + '…' : cleaned;
}
export function getActiveSession() {
    for (const s of chatSessions) {
        if (s.id === activeSessionId) {
            return s;
        }
    }
    return null;
}
export function saveChatSessions() {
    const cur = getActiveSession();
    if (cur !== null) {
        cur.turns = state.chatHistory;
        const sysEl = document.getElementById('chat_system');
        if (sysEl !== null) {
            cur.systemPrompt = sysEl.value;
        }
    }
    enforceChatSessionLimits();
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
export function loadChatSessions() {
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
    state.chatHistory = chatSessions[0].turns;
    enforceChatSessionLimits();
    const sysEl = document.getElementById('chat_system');
    if (sysEl !== null) {
        sysEl.value = chatSessions[0].systemPrompt;
    }
    renderSessionList();
    renderAllChatMessages();
    updateContextFillBar();
}
export function createNewChat() {
    if (state.activeChatAbort !== null) {
        activeChatStreamGen++;
        state.activeChatAbort.abort();
        state.activeChatAbort = null;
        el('chat_send').disabled = false;
        el('chat_stop').disabled = true;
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
    state.chatHistory = fresh.turns;
    state.pendingImages = [];
    state.pendingDocs = [];
    renderPendingAttachments();
    saveChatSessions();
    renderSessionList();
    renderAllChatMessages();
    updateContextFillBar();
    el('chat_stream_state').textContent = 'ready';
}
export function selectChatSession(id) {
    if (id === activeSessionId) {
        return;
    }
    if (state.activeChatAbort !== null) {
        activeChatStreamGen++;
        state.activeChatAbort.abort();
        state.activeChatAbort = null;
        el('chat_send').disabled = false;
        el('chat_stop').disabled = true;
    }
    const target = chatSessions.find((s) => s.id === id);
    if (target === undefined) {
        return;
    }
    saveChatSessions();
    activeSessionId = target.id;
    state.chatHistory = target.turns;
    state.pendingImages = [];
    state.pendingDocs = [];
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
export function deleteChatSession(id) {
    const idx = chatSessions.findIndex((s) => s.id === id);
    if (idx < 0) {
        return;
    }
    if (id === activeSessionId && state.activeChatAbort !== null) {
        activeChatStreamGen++;
        state.activeChatAbort.abort();
        state.activeChatAbort = null;
        el('chat_send').disabled = false;
        el('chat_stop').disabled = true;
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
        state.chatHistory = fresh.turns;
    }
    else if (id === activeSessionId) {
        const next = chatSessions[Math.min(idx, chatSessions.length - 1)];
        activeSessionId = next.id;
        state.chatHistory = next.turns;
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
export function renderSessionList() {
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
export function estimateTextTokens(text) {
    return text.length > 0 ? Math.ceil(text.length / 4) : 0;
}
export function updateContextFillBar() {
    var _a, _b, _c, _f, _g, _h, _j;
    const bar = document.getElementById('chat_ctx_bar');
    const segKv = document.getElementById('chat_ctx_seg_kv');
    const segOut = document.getElementById('chat_ctx_seg_out');
    const ringArc = document.getElementById('chat_ctx_ring_arc');
    const wrap = document.getElementById('chat_ctx_wrap');
    const lbl = document.getElementById('chat_ctx_label');
    if (bar === null || lbl === null) {
        return;
    }
    const maxSeq = state.lastStatus !== null && typeof state.lastStatus.max_seq_len === 'number' && state.lastStatus.max_seq_len > 0
        ? state.lastStatus.max_seq_len
        : Number((_a = state.loadedVals['max_seq_len']) !== null && _a !== void 0 ? _a : 0);
    let promptToks = 0;
    let kvToks = 0;
    let outToks = 0;
    let usageIdx = -1;
    for (let i = state.chatHistory.length - 1; i >= 0; i--) {
        const t = state.chatHistory[i];
        const pt = Number((_b = t.promptTokens) !== null && _b !== void 0 ? _b : 0);
        const ct = Number((_c = t.completionTokens) !== null && _c !== void 0 ? _c : 0);
        if (t.role === 'assistant' && (pt > 0 || ct > 0)) {
            const cached = Number(t.cachedTokens || 0);
            kvToks = cached > 0 ? Math.min(pt, cached) : 0;
            promptToks = Math.max(0, pt - kvToks);
            outToks = Math.max(0, ct);
            usageIdx = i;
            break;
        }
    }
    if (usageIdx < 0) {
        const sysEl = document.getElementById('chat_system');
        if (sysEl !== null) {
            promptToks += estimateTextTokens(sysEl.value.trim());
        }
        for (const t of state.chatHistory) {
            promptToks += estimateTextTokens(t.text) + 4;
            kvToks += estimateTextTokens((_h = t.reasoning) !== null && _h !== void 0 ? _h : '');
            if (t.images !== undefined) {
                promptToks += t.images.length * 256;
            }
        }
    }
    else {
        for (let i = usageIdx + 1; i < state.chatHistory.length; i++) {
            const t = state.chatHistory[i];
            promptToks += estimateTextTokens(t.text) + 4;
            kvToks += estimateTextTokens((_j = t.reasoning) !== null && _j !== void 0 ? _j : '');
            if (t.images !== undefined) {
                promptToks += t.images.length * 256;
            }
        }
    }
    const usedToks = promptToks + kvToks + outToks;
    const srcTag = usageIdx >= 0 ? 'live usage' : 'est';
    const ringCirc = 56.55;
    if (maxSeq > 0) {
        const pct = clampPct((usedToks / maxSeq) * 100);
        const pPct = clampPct((promptToks / maxSeq) * 100);
        const kPct = Math.min(Math.max(0, pct - pPct), clampPct((kvToks / maxSeq) * 100));
        const oPct = Math.min(Math.max(0, pct - pPct - kPct), clampPct((outToks / maxSeq) * 100));
        const sev = pct >= 90 ? ' bad' : (pct >= 75 ? ' warn' : '');
        bar.style.width = pPct.toFixed(1) + '%';
        bar.className = 'ctx-fill' + sev;
        if (segKv !== null) {
            segKv.style.width = kPct.toFixed(1) + '%';
        }
        if (segOut !== null) {
            segOut.style.width = oPct.toFixed(1) + '%';
        }
        if (ringArc !== null) {
            ringArc.setAttribute('stroke-dashoffset', (ringCirc * (1 - pct / 100)).toFixed(2));
            ringArc.setAttribute('class', 'ctx-ring-arc' + sev);
        }
        lbl.textContent = fmtCompact(usedToks) + ' / ' + fmtCompact(maxSeq) + ' tok (' + pct.toFixed(0) + '%)';
        if (wrap !== null) {
            wrap.title = 'Context (' + srcTag + '): uncached=' + String(promptToks) + ' · cached=' + String(kvToks) + ' · out=' + String(outToks) + ' · max=' + String(maxSeq);
        }
    }
    else {
        bar.style.width = '0%';
        bar.className = 'ctx-fill';
        if (segKv !== null) {
            segKv.style.width = '0%';
        }
        if (segOut !== null) {
            segOut.style.width = '0%';
        }
        if (ringArc !== null) {
            ringArc.setAttribute('stroke-dashoffset', String(ringCirc));
            ringArc.setAttribute('class', 'ctx-ring-arc');
        }
        lbl.textContent = fmtCompact(usedToks) + ' / n/a tok';
        if (wrap !== null) {
            wrap.title = 'Context (' + srcTag + '): max_seq_len unavailable';
        }
    }
}
export function beginInlineEditUserTurn(turnIdx, bubble) {
    if (state.activeChatAbort !== null) {
        activeChatStreamGen++;
        state.activeChatAbort.abort();
        state.activeChatAbort = null;
        el('chat_send').disabled = false;
        el('chat_stop').disabled = true;
    }
    const turn = state.chatHistory[turnIdx];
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
        state.chatHistory.length = turnIdx + 1;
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
export function regenerateAssistantTurn(turnIdx) {
    if (state.activeChatAbort !== null) {
        activeChatStreamGen++;
        state.activeChatAbort.abort();
        state.activeChatAbort = null;
        el('chat_send').disabled = false;
        el('chat_stop').disabled = true;
    }
    if (turnIdx <= 0 || turnIdx >= state.chatHistory.length) {
        return;
    }
    state.chatHistory.length = turnIdx;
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
export function appendChatDom(turn, turnIdx, forceScroll) {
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
    roleLbl.textContent = turn.role === 'user' ? 'Operator' : state.servedModelName;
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
    const shouldScroll = forceScroll === true || isNearBottom(list);
    list.appendChild(wrap);
    if (shouldScroll) {
        list.scrollTop = list.scrollHeight;
    }
    return { thinkDetails, thinkSummary: summary, thinkBody, textBody, toolBox, statsBar };
}
export function renderAllChatMessages() {
    const list = el('chat_messages');
    list.textContent = '';
    if (state.chatHistory.length === 0) {
        list.innerHTML = '<div class="chat-empty">Send a message, drop an image (auto-downscaled &le;1280px), or attach a code/text document to test live SSE streaming, Markdown + HTML/SVG artifacts, <code>reasoning_content</code>, and multimodal vision.</div>';
        return;
    }
    for (let i = 0; i < state.chatHistory.length; i++) {
        appendChatDom(state.chatHistory[i], i);
    }
}
export function buildApiMessages() {
    const out = [];
    const sys = el('chat_system').value.trim();
    if (sys.length > 0) {
        out.push({ role: 'system', content: sys });
    }
    for (const turn of state.chatHistory) {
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
            const msg = { role: turn.role, content: turn.text };
            if (turn.role === 'assistant' && Array.isArray(turn.toolCalls) && turn.toolCalls.length > 0) {
                msg.tool_calls = turn.toolCalls.map((tc, idx) => {
                    const fn = (tc && tc.function && typeof tc.function === 'object') ? tc.function : null;
                    const fnName = fn ? String(fn.name || '') : String((tc && tc.name) || '');
                    const rawArgs = fn ? fn.arguments : (tc ? tc.arguments : '');
                    const fnArgs = typeof rawArgs === 'string' ? rawArgs : JSON.stringify(rawArgs || {});
                    return {
                        id: String((tc && tc.id) || ('call_' + idx)),
                        type: String((tc && tc.type) || 'function'),
                        function: { name: fnName, arguments: fnArgs },
                    };
                });
            }
            out.push(msg);
        }
    }
    return out;
}
export function splitInlineThink(raw) {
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
let activeChatStreamPromise = null;
export async function runAssistantStream() {
    var _a, _b;
    if (state.activeChatAbort !== null) {
        return;
    }
    let resolveStreamDone;
    const myDonePromise = new Promise((res) => { resolveStreamDone = res; });
    activeChatStreamPromise = myDonePromise;
    const asstTurn = { role: 'assistant', text: '', reasoning: '', toolCalls: [] };
    state.chatHistory.push(asstTurn);
    const trimmedOnAsst = trimChatTurnsInPlace(state.chatHistory);
    const asstIdx = state.chatHistory.length - 1;
    let dom;
    if (trimmedOnAsst) {
        renderAllChatMessages();
        const list = el('chat_messages');
        if (list && list.lastElementChild) {
            list.removeChild(list.lastElementChild);
        }
        dom = appendChatDom(asstTurn, asstIdx);
    }
    else {
        dom = appendChatDom(asstTurn, asstIdx);
    }
    dom.statsBar.textContent = 'streaming…';
    const sendBtn = el('chat_send');
    const stopBtn = el('chat_stop');
    const stLbl = el('chat_stream_state');
    sendBtn.disabled = true;
    stopBtn.disabled = false;
    stLbl.textContent = 'streaming…';
    const ac = new AbortController();
    const myGen = ++activeChatStreamGen;
    state.activeChatAbort = ac;
    const enableThinking = el('chat_think').checked;
    const temp = Number(el('chat_temp').value);
    const topP = Number(el('chat_top_p').value);
    const maxTok = Number(el('chat_max_tokens').value);
    const decodeModeEl = document.getElementById('chat_decode_mode');
    const reasoningEffortEl = document.getElementById('chat_reasoning_effort');
    const decodeMode = decodeModeEl !== null ? decodeModeEl.value : 'default';
    const reasoningEffort = reasoningEffortEl !== null ? reasoningEffortEl.value : 'low';
    const effectiveThinking = enableThinking && reasoningEffort !== 'none' && reasoningEffort !== 'off';
    const payload = {
        model: state.servedModelName,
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
    let cachedTokens = 0;
    let completionTokens = 0;
    let streamSpecAlpha = -1;
    let rawContent = '';
    let explicitReasoning = '';
    let thinkStartMs = 0;
    let thinkTimerId = 0;
    let thinkFrozen = false;
    const freezeThinkTimer = (verb) => {
        if (thinkTimerId !== 0) {
            clearInterval(thinkTimerId);
            thinkTimerId = 0;
        }
        if (thinkStartMs > 0 && !thinkFrozen && dom.thinkSummary) {
            thinkFrozen = true;
            const secs = ((performance.now() - thinkStartMs) / 1000).toFixed(1);
            dom.thinkSummary.textContent = (verb || 'Thought for ') + secs + 's';
        }
    };
    const toolMap = {};
    const syncAssistantDom = () => {
        const list = el('chat_messages');
        const shouldScroll = isNearBottom(list);
        const inline = splitInlineThink(rawContent);
        const fullThink = (explicitReasoning + (explicitReasoning && inline.think ? '\n' : '') + inline.think).trim();
        if (fullThink.length > 0) {
            dom.thinkDetails.style.display = 'block';
            dom.thinkBody.textContent = fullThink;
            if (thinkStartMs === 0 && !thinkFrozen && dom.thinkSummary) {
                thinkStartMs = performance.now();
                dom.thinkSummary.textContent = 'Thinking for 0.0s';
                thinkTimerId = setInterval(() => {
                    if (thinkFrozen) {
                        clearInterval(thinkTimerId);
                        thinkTimerId = 0;
                        return;
                    }
                    if (document.hidden || !esvIsSurfaceVisible(dom.thinkSummary)) {
                        return;
                    }
                    const elapsed = ((performance.now() - thinkStartMs) / 1000).toFixed(1);
                    dom.thinkSummary.textContent = 'Thinking for ' + elapsed + 's';
                }, 250);
            }
        }
        if (inline.answer.trim().length > 0 && thinkStartMs > 0 && !thinkFrozen) {
            freezeThinkTimer('Thought for ');
        }
        renderMarkdownInto(dom.textBody, inline.answer, { streaming: true });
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
        if (shouldScroll) {
            list.scrollTop = list.scrollHeight;
        }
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
                const pDetails = usage['prompt_tokens_details'];
                if (pDetails !== undefined && pDetails !== null && typeof pDetails['cached_tokens'] === 'number')
                    cachedTokens = pDetails['cached_tokens'];
                else if (typeof usage['cached_tokens'] === 'number')
                    cachedTokens = usage['cached_tokens'];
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
        freezeThinkTimer('Thought for ');
        asstTurn.text = inlineFinal.answer;
        renderMarkdownInto(dom.textBody, inlineFinal.answer);
        asstTurn.reasoning = (explicitReasoning + (explicitReasoning && inlineFinal.think ? '\n' : '') + inlineFinal.think).trim();
        const tcKeys = Object.keys(toolMap).map(Number).sort((a, b) => a - b);
        asstTurn.toolCalls = tcKeys.map((k) => {
            const t = toolMap[k];
            return {
                id: t.id || ('call_' + k),
                type: t.type || 'function',
                function: {
                    name: t.name || '',
                    arguments: typeof t.arguments === 'string' ? t.arguments : JSON.stringify(t.arguments || {}),
                },
            };
        });
        const tEnd = performance.now();
        const ttftMs = tFirstToken > 0 ? (tFirstToken - tStart) : (tEnd - tStart);
        const genSec = tFirstToken > 0 ? Math.max((tEnd - tFirstToken) / 1000, 0.001) : Math.max((tEnd - tStart) / 1000, 0.001);
        const outToks = completionTokens > 0 ? completionTokens : chunkCount;
        const tps = outToks / genSec;
        const rawAlpha = streamSpecAlpha >= 0
            ? streamSpecAlpha
            : (state.lastMetrics !== null ? ((_b = (_a = state.lastMetrics['es_draft_accept_rate']) !== null && _a !== void 0 ? _a : state.lastMetrics['es_draft_acc_rate']) !== null && _b !== void 0 ? _b : -1) : -1);
        const alphaNorm = rawAlpha >= 0 ? (rawAlpha <= 1.0 ? rawAlpha : rawAlpha / 100.0) : -1;
        const alphaStr = alphaNorm >= 0 ? 'spec α ' + alphaNorm.toFixed(2) : 'spec α N/A';
        asstTurn.promptTokens = promptTokens;
        asstTurn.cachedTokens = cachedTokens;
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
            freezeThinkTimer('Thinking stopped at ');
            asstTurn.statsText = 'aborted by operator';
            dom.statsBar.textContent = 'aborted by operator';
            if (state.activeChatAbort === ac && myGen === activeChatStreamGen)
                stLbl.textContent = 'aborted';
            logLine('chat stream aborted');
        }
        else {
            asstTurn.text = (asstTurn.text || '') + '\n[error: ' + String(e) + ']';
            asstTurn.statsText = 'failed';
            renderMarkdownInto(dom.textBody, asstTurn.text);
            dom.statsBar.textContent = 'failed';
            if (state.activeChatAbort === ac && myGen === activeChatStreamGen)
                stLbl.textContent = 'error';
            logLine('chat error: ' + String(e));
        }
    }
    finally {
        freezeThinkTimer('Thought for ');
        if (state.activeChatAbort === ac && myGen === activeChatStreamGen) {
            state.activeChatAbort = null;
            sendBtn.disabled = false;
            stopBtn.disabled = true;
        }
        if (activeChatStreamPromise === myDonePromise) {
            activeChatStreamPromise = null;
        }
        resolveStreamDone();
        const sess = getActiveSession();
        if (sess !== null) {
            sess.updatedAt = Date.now();
        }
        saveChatSessions();
        renderSessionList();
        updateContextFillBar();
    }
}
export async function sendChat() {
    if (state.activeChatAbort !== null) {
        return;
    }
    const inp = el('chat_input');
    const rawText = inp.value.trim();
    if (rawText.length === 0 && state.pendingImages.length === 0 && state.pendingDocs.length === 0) {
        return;
    }
    const imgs = state.pendingImages.slice();
    const docs = state.pendingDocs.slice();
    state.pendingImages = [];
    state.pendingDocs = [];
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
    state.chatHistory.push(userTurn);
    if (trimChatTurnsInPlace(state.chatHistory)) {
        renderAllChatMessages();
    }
    else {
        appendChatDom(userTurn, state.chatHistory.length - 1, true);
    }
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
export async function abortAndAwaitActiveChatStream() {
    const prev = activeChatStreamPromise;
    if (state.activeChatAbort !== null) {
        activeChatStreamGen++;
        state.activeChatAbort.abort();
        state.activeChatAbort = null;
    }
    if (prev !== null) {
        await prev;
    }
}
export async function interjectChat() {
    const inp = el('chat_input');
    const rawText = inp.value.trim();
    if (rawText.length === 0) {
        return;
    }
    inp.value = '';
    await abortAndAwaitActiveChatStream();
    const userTurn = { role: 'user', text: '[Interjection] ' + rawText };
    state.chatHistory.push(userTurn);
    if (trimChatTurnsInPlace(state.chatHistory)) {
        renderAllChatMessages();
    }
    else {
        appendChatDom(userTurn, state.chatHistory.length - 1, true);
    }
    saveChatSessions();
    renderSessionList();
    updateContextFillBar();
    await runAssistantStream();
}
export async function continueMidThink() {
    await abortAndAwaitActiveChatStream();
    if (state.chatHistory.length === 0) {
        return;
    }
    const userTurn = {
        role: 'user',
        text: 'Continue directly from where you stopped without repeating prior text.',
    };
    state.chatHistory.push(userTurn);
    if (trimChatTurnsInPlace(state.chatHistory)) {
        renderAllChatMessages();
    }
    else {
        appendChatDom(userTurn, state.chatHistory.length - 1, true);
    }
    saveChatSessions();
    renderSessionList();
    updateContextFillBar();
    await runAssistantStream();
}
export function clearChat() {
    if (state.activeChatAbort !== null) {
        activeChatStreamGen++;
        state.activeChatAbort.abort();
        state.activeChatAbort = null;
        el('chat_send').disabled = false;
        el('chat_stop').disabled = true;
    }
    state.chatHistory.length = 0;
    state.pendingImages = [];
    state.pendingDocs = [];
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
