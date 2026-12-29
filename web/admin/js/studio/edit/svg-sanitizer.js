import { imgStudioLoadImageEl } from './prompt-assist.js';

export const IMG_STUDIO_SVG_MAX_BYTES = 32768;
export const IMG_STUDIO_SVG_ALLOWED_TAGS = new Set([
    'svg', 'g', 'defs', 'path', 'rect', 'circle', 'ellipse', 'line',
    'polyline', 'polygon', 'text', 'tspan', 'lineargradient', 'radialgradient',
    'stop', 'clippath', 'mask', 'pattern', 'title', 'desc',
]);
export const IMG_STUDIO_SVG_FORBIDDEN_SUBSTRINGS = [
    '<script', '<foreignobject', '<iframe', '<object', '<embed', '<link',
    '<meta', '<style', '<base', '<form', '<input', '<audio', '<video',
    '<animate', '<set', '<image', '&#',
    '<!doctype', '<!entity', '<?', 'javascript:', 'vbscript:',
    'data:', 'http://', 'https://', 'file://',
    'ftp://', '//', '@import', 'expression(', 'xml:base',
];
export function imgStudioSanitizeSvg(rawSvg) {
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
                if (aName === 'style' && /@import|expression\s*\(|behavior\s*:/i.test(aValLow))
                    return 'Disallowed CSS construct in style attribute';
                if (/url\s*\(/i.test(aValLow)) {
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
export async function imgStudioRenderSvgToImage(safeSvg) {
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
