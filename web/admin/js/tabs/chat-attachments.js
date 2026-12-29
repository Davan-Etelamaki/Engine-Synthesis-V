import { DOC_EXT_RE, el, fmtCompact, logLine, MAX_IMAGE_EDGE } from '../core/api-sse.js';
import { state } from '../store/state.js';

// ---------- Client-Side Image Auto-Downscale & Document Attachments ----------
export function renderPendingAttachments() {
    const box = el('chat_thumbs');
    box.textContent = '';
    state.pendingImages.forEach((img, idx) => {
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
            state.pendingImages.splice(idx, 1);
            renderPendingAttachments();
        });
        wrap.appendChild(im);
        wrap.appendChild(rm);
        box.appendChild(wrap);
    });
    state.pendingDocs.forEach((doc, idx) => {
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
            state.pendingDocs.splice(idx, 1);
            renderPendingAttachments();
        });
        chip.appendChild(lbl);
        chip.appendChild(rm);
        box.appendChild(chip);
    });
}
export function downscaleImageFile(file) {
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
export function docLangFromName(name) {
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
export function ingestDroppedFiles(files) {
    const allowedImg = ['image/png', 'image/jpeg', 'image/bmp', 'image/gif'];
    for (let i = 0; i < files.length; i++) {
        const f = files[i];
        const isImg = allowedImg.indexOf(f.type) >= 0 || /\.(png|jpe?g|bmp|gif)$/i.test(f.name);
        if (isImg) {
            downscaleImageFile(f)
                .then((ci) => {
                state.pendingImages.push(ci);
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
                    state.pendingDocs.push({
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
