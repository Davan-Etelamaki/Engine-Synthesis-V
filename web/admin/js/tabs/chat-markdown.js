import { copyToClipboard, el, flashButtonLabel, logLine } from '../core/api-sse.js';
import { state } from '../store/state.js';
import { imgStudioSanitizeSvg } from '../studio/edit/svg-sanitizer.js';

// ---------- Rich Markdown + Code Highlighting + Artifact Preview ----------
export function escapeHtml(s) {
    return s
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}
export const CODE_TOKEN_RE = /(\/\/[^\n]*|\/\*[\s\S]*?\*\/|#[^\n]*|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`|\b(?:const|let|var|function|return|if|else|for|while|switch|case|break|continue|async|await|import|export|from|type|interface|class|extends|new|try|catch|finally|throw|fn|pub|mut|struct|enum|match|defer|in|as|true|false|null|undefined|None|True|False|def|elif|with|yield|lambda|pass|raise|impl|trait|use|mod|unsafe|extern|void|int|float|double|char|bool|auto|static|inline|__global__|__device__|__shared__)\b|\b\d+(?:\.\d+)?(?:e[+-]?\d+)?\b)/g;
export const HTML_TOKEN_RE = /(<!--[\s\S]*?-->|<\/?[a-zA-Z][\w:-]*|\/?>|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')/g;
export function highlightCode(code, lang) {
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
export function formatMathLatex(tex) {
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
export function mdExtractHost(rawUrl) {
    try {
        const u = new URL(String(rawUrl || ''));
        return String(u.hostname || '').toLowerCase();
    }
    catch (_e) {
        return '';
    }
}
export function mdTextNamesDifferentHost(labelText, targetHost) {
    if (!targetHost)
        return false;
    const raw = String(labelText || '').trim();
    if (!raw)
        return false;
    const urlMatch = raw.match(/https?:\/\/([^\s/?#]+)/i);
    if (urlMatch && urlMatch[1]) {
        const claimed = mdExtractHost('https://' + urlMatch[1]);
        return !!(claimed && claimed !== targetHost);
    }
    const domMatch = raw.match(/\b([a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)+)\b/i);
    if (domMatch && domMatch[1]) {
        const claimed = mdExtractHost('https://' + domMatch[1]);
        return !!(claimed && claimed !== targetHost);
    }
    return false;
}
export function mdSlugId(text, usedIds) {
    const base = String(text || '')
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, '-')
        .replace(/^-+|-+$/g, '') || 'section';
    const prefixed = 'md-' + base;
    if (!usedIds)
        return prefixed;
    let cand = prefixed;
    let n = 2;
    while (usedIds.has(cand)) {
        cand = prefixed + '-' + String(n++);
    }
    usedIds.add(cand);
    return cand;
}
export function renderInlineMd(text) {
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
                    const inner = mp.slice(1, -1);
                    if (!/^\s|\s$/.test(inner) && !/^\d+(?:[.,]\d+)?(?:\s|$)/.test(inner)) {
                        out += '<span class="math math-inline">' + formatMathLatex(inner) + '</span>';
                        continue;
                    }
                }
            }
            let seg = escapeHtml(mp);
            const htmlTokens = [];
            const stashHtml = (h) => {
                const tok = '\u0000MDTOK' + htmlTokens.length + '\u0000';
                htmlTokens.push(h);
                return tok;
            };
            // Click-to-load gate for remote images (never auto-fetch untrusted remote URLs).
            seg = seg.replace(/!\[([^\]]*)\]\((https?:\/\/[^\s)]+)\)/g, (_m, altEsc, urlEsc) => {
                const rawUrl = urlEsc.replace(/&amp;/g, '&');
                const host = mdExtractHost(rawUrl) || 'remote';
                const label = altEsc ? (': ' + altEsc) : '';
                return stashHtml('<button type="button" class="sm md-remote-img-btn" data-md-remote-src="' + urlEsc + '" data-md-remote-alt="' + altEsc + '">Load remote image (' + escapeHtml(host) + ')' + label + '</button>');
            });
            // External links with host-mismatch suffixing against spoofing.
            seg = seg.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, (_m, labelEsc, urlEsc) => {
                const rawUrl = urlEsc.replace(/&amp;/g, '&');
                const targetHost = mdExtractHost(rawUrl);
                const plainLabel = labelEsc.replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"');
                const suffix = mdTextNamesDifferentHost(plainLabel, targetHost)
                    ? '<span class="md-link-host"> (' + escapeHtml(targetHost) + ')</span>'
                    : '';
                return stashHtml('<a href="' + urlEsc + '" target="_blank" rel="noopener noreferrer">' + labelEsc + '</a>' + suffix);
            });
            // Prefix fragment links with md- to avoid clobbering Admin UI DOM IDs.
            seg = seg.replace(/\[([^\]]+)\]\(#([A-Za-z0-9_-]+)\)/g, (_m, labelEsc, frag) => {
                const safeFrag = frag.startsWith('md-') ? frag : ('md-' + frag.toLowerCase());
                return stashHtml('<a href="#' + safeFrag + '">' + labelEsc + '</a>');
            });
            seg = seg.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
            seg = seg.replace(/~~([^~]+)~~/g, '<del>$1</del>');
            seg = seg.replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, '$1<em>$2</em>');
            if (htmlTokens.length > 0) {
                seg = seg.replace(/\u0000MDTOK(\d+)\u0000/g, (_m, idx) => htmlTokens[Number(idx)] || '');
            }
            out += seg;
        }
    }
    return out;
}
export function appendProseMd(container, text, usedHeadingIds) {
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
            h.id = mdSlugId(hm[2], usedHeadingIds);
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
export function isPreviewableArtifact(lang, code) {
    const l = lang.toLowerCase();
    if (l === 'html' || l === 'htm' || l === 'svg') {
        return true;
    }
    if (l === 'xml' && /<svg[\s>]/i.test(code)) {
        return true;
    }
    return false;
}
let artifactOpenSeq = 0;
let artifactOpenTimer = 0;
export function esvOpenPreviewWithTimeout(timeoutMs, openFn, onTimeout, onLateClose) {
    const seq = ++artifactOpenSeq;
    let settled = false;
    let timedOut = false;
    if (artifactOpenTimer !== 0) {
        clearTimeout(artifactOpenTimer);
        artifactOpenTimer = 0;
    }
    const deadline = Number.isFinite(timeoutMs) && timeoutMs > 0 ? timeoutMs : 4000;
    artifactOpenTimer = setTimeout(() => {
        if (seq !== artifactOpenSeq || settled)
            return;
        timedOut = true;
        artifactOpenTimer = 0;
        if (typeof onTimeout === 'function')
            onTimeout(seq);
    }, deadline);
    const finish = () => {
        if (seq !== artifactOpenSeq || timedOut) {
            if (typeof onLateClose === 'function')
                onLateClose(seq);
            return false;
        }
        settled = true;
        if (artifactOpenTimer !== 0) {
            clearTimeout(artifactOpenTimer);
            artifactOpenTimer = 0;
        }
        return true;
    };
    try {
        const ret = openFn(finish, () => seq === artifactOpenSeq && !timedOut);
        if (ret && typeof ret.then === 'function') {
            ret.then(() => { finish(); }, () => { finish(); });
        }
    }
    catch (_e) {
        finish();
    }
    return seq;
}
export function esvSplitStreamingMarkdown(rawMd, isStreaming) {
    const md = String(rawMd || '');
    if (!isStreaming || md.length === 0) {
        return { stable: md, tail: '', heldReason: '' };
    }
    const fenceMarker = /\n?```([a-zA-Z0-9_+-]*)/g;
    let fenceCount = 0;
    let lastOpenIdx = -1;
    let lastOpenLang = '';
    let fm = fenceMarker.exec(md);
    while (fm !== null) {
        if (fenceCount % 2 === 0) {
            lastOpenIdx = fm.index + (md.charAt(fm.index) === '\n' ? 1 : 0);
            lastOpenLang = String(fm[1] || '').toLowerCase();
        }
        fenceCount++;
        fm = fenceMarker.exec(md);
    }
    if (fenceCount % 2 === 1 && lastOpenIdx >= 0) {
        const transformable = ['svg', 'html', 'xml', 'mermaid', 'chart', 'vega'].includes(lastOpenLang);
        return {
            stable: md.slice(0, lastOpenIdx),
            tail: md.slice(lastOpenIdx),
            heldReason: transformable ? 'transformable_fence' : 'fence',
        };
    }
    const lastBreak = md.lastIndexOf('\n\n');
    const tailCand = lastBreak >= 0 ? md.slice(lastBreak + 2) : md;
    const tailLines = tailCand.split('\n');
    const hasTablePipe = tailLines.some((ln) => /^\s*\|.+\|\s*$/.test(ln));
    if (hasTablePipe && !tailCand.endsWith('\n\n')) {
        return {
            stable: lastBreak >= 0 ? md.slice(0, lastBreak + 2) : '',
            tail: tailCand,
            heldReason: 'table',
        };
    }
    if (lastBreak >= 0) {
        return {
            stable: md.slice(0, lastBreak + 2),
            tail: tailCand,
            heldReason: tailCand.length > 0 ? 'tail' : '',
        };
    }
    return { stable: md, tail: '', heldReason: '' };
}
export function openArtifactPreview(code, lang) {
    state.currentArtifactCode = code;
    state.currentArtifactLang = lang.toLowerCase() || 'html';
    const frame = el('artifact_frame');
    const titleEl = el('artifact_title');
    const layout = el('chat_layout');
    const toggleBtn = el('artifact_toggle');
    frame.setAttribute('sandbox', '');
    const isSvg = state.currentArtifactLang === 'svg'
        || (/^(?:\uFEFF|\s|<!--[\s\S]*?-->|<\?[\s\S]*?\?>|<!DOCTYPE[^>]*>)*<svg[\s>]/i.test(state.currentArtifactCode) && state.currentArtifactCode.toLowerCase().indexOf('<html') < 0);
    esvOpenPreviewWithTimeout(4000, (finish) => {
        if (typeof frame.addEventListener === 'function') {
            const onLoad = () => {
                if (typeof frame.removeEventListener === 'function')
                    frame.removeEventListener('load', onLoad);
                finish();
            };
            frame.addEventListener('load', onLoad);
        }
        if (isSvg) {
            titleEl.textContent = 'SVG Artifact Preview';
            const sanitized = imgStudioSanitizeSvg(state.currentArtifactCode);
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
            frame.srcdoc = '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'; img-src data:;">' + state.currentArtifactCode;
        }
        layout.classList.add('artifact-open');
        toggleBtn.style.display = 'inline-block';
        toggleBtn.textContent = 'Hide Preview';
    }, () => {
        titleEl.textContent = 'Preview timed out';
        logLine('artifact preview open timed out; cleaned up wait');
    }, () => {
        if (typeof frame.removeAttribute === 'function' && state.currentArtifactCode.length === 0)
            frame.removeAttribute('srcdoc');
    });
}
export function closeArtifactPreview() {
    artifactOpenSeq++;
    if (artifactOpenTimer !== 0) {
        clearTimeout(artifactOpenTimer);
        artifactOpenTimer = 0;
    }
    const layout = el('chat_layout');
    const toggleBtn = el('artifact_toggle');
    layout.classList.remove('artifact-open');
    if (state.currentArtifactCode.length > 0) {
        toggleBtn.style.display = 'inline-block';
        toggleBtn.textContent = 'Show Preview';
    }
}
export function renderMarkdownInto(container, md, opts) {
    container.textContent = '';
    container.className = 'md-body';
    if (md.length === 0) {
        return;
    }
    const isStreaming = !!(opts && opts.streaming);
    const split = esvSplitStreamingMarkdown(md, isStreaming);
    const stableMd = split.stable;
    const usedHeadingIds = new Set();
    // Parse fenced code blocks across the stable prefix only when streaming.
    const fenceRe = /```([a-zA-Z0-9_+-]*)\n([\s\S]*?)(?:```|$)/g;
    let lastIdx = 0;
    let m = fenceRe.exec(stableMd);
    while (m !== null) {
        if (m.index > lastIdx) {
            appendProseMd(container, stableMd.slice(lastIdx, m.index), usedHeadingIds);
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
        m = fenceRe.exec(stableMd);
    }
    if (lastIdx < stableMd.length) {
        appendProseMd(container, stableMd.slice(lastIdx), usedHeadingIds);
    }
    if (split.tail.length > 0) {
        const tailEl = document.createElement('pre');
        tailEl.className = 'md-streaming-tail';
        if (split.heldReason === 'table') {
            tailEl.setAttribute('data-held', 'table');
        }
        else if (split.heldReason === 'transformable_fence' || split.heldReason === 'fence') {
            tailEl.setAttribute('data-held', split.heldReason);
        }
        tailEl.textContent = split.tail;
        container.appendChild(tailEl);
    }
    // Wire click-to-load handlers for gated remote images.
    if (typeof container.querySelectorAll === 'function') {
        container.querySelectorAll('.md-remote-img-btn').forEach((btn) => {
            btn.addEventListener('click', () => {
                const src = String(btn.getAttribute('data-md-remote-src') || '').trim();
                if (!/^https?:\/\//i.test(src))
                    return;
                const img = document.createElement('img');
                img.src = src;
                img.alt = String(btn.getAttribute('data-md-remote-alt') || 'Remote image');
                img.referrerPolicy = 'no-referrer';
                img.loading = 'lazy';
                img.style.maxWidth = '100%';
                img.style.borderRadius = '6px';
                img.style.display = 'block';
                img.style.margin = '6px 0';
                btn.replaceWith(img);
            });
        });
    }
}
