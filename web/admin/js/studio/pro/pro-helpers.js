import { state } from '../../store/state.js';
import { imgStudioGetOriginalSourceUri } from '../agent/agent-skills.js';
import { imgStudioActionWindow, imgStudioPushUndo } from '../core/canvas-tools.js';
import { imgStudioRenderMaskOverlay } from '../core/controlnet.js';
import { IMG_STUDIO_CHILD_ADJS, imgStudioIntOr, imgStudioSetStatus, imgStudioSyncCanvasCursor } from '../core/core.js';
import { imgStudioMkBtn } from '../core/payload-history.js';
import { imgStudioExecuteEditorOps } from '../edit/layers-exec.js';
import { IMG_STUDIO_BLEND_KEYS, imgStudioDrawStackToCtx, imgStudioEnsureLayerShortIds, imgStudioNormBlendKey, imgStudioSummarizeLayerOp } from '../edit/layers-render.js';

// ---------- Wave C Pro Studio Helpers ----------
export function imgStudioBase64ToBytes(b64) {
    const raw = String(b64 || '').replace(/^data:[^;]+;base64,/, '');
    let bin = '';
    try {
        bin = atob(raw);
    }
    catch (_e) {
        return new Uint8Array(0);
    }
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++)
        out[i] = bin.charCodeAt(i);
    return out;
}
export function imgStudioCrc32(bytes) {
    let crc = 0xFFFFFFFF;
    for (let i = 0; i < bytes.length; i++) {
        crc ^= bytes[i];
        for (let j = 0; j < 8; j++)
            crc = (crc >>> 1) ^ (0xEDB88320 & -(crc & 1));
    }
    return (crc ^ 0xFFFFFFFF) >>> 0;
}
export function imgStudioBuildZip(files) {
    const enc = typeof TextEncoder !== 'undefined' ? new TextEncoder() : null;
    const toUtf8 = (str) => {
        if (enc)
            return enc.encode(str);
        const a = new Uint8Array(str.length);
        for (let i = 0; i < str.length; i++)
            a[i] = str.charCodeAt(i) & 0xFF;
        return a;
    };
    const localParts = [];
    const centralParts = [];
    let offset = 0;
    const writeU16 = (view, pos, v) => view.setUint16(pos, v & 0xFFFF, true);
    const writeU32 = (view, pos, v) => view.setUint32(pos, v >>> 0, true);
    const usedNames = new Set();
    (files || []).forEach((f) => {
        const cleanParts = String(f.name || 'file.bin').replace(/\\/g, '/').replace(/[\x00-\x1f]/g, '').split('/').filter((seg) => seg && seg !== '.' && seg !== '..');
        let safeName = cleanParts.length > 0 ? cleanParts.join('/') : 'file.bin';
        if (usedNames.has(safeName)) {
            const dot = safeName.lastIndexOf('.');
            const stem = dot > 0 ? safeName.slice(0, dot) : safeName;
            const ext = dot > 0 ? safeName.slice(dot) : '';
            let n = 2;
            while (usedNames.has(stem + '_' + n + ext))
                n++;
            safeName = stem + '_' + n + ext;
        }
        usedNames.add(safeName);
        const nameBytes = toUtf8(safeName);
        const data = f.data instanceof Uint8Array ? f.data : new Uint8Array(f.data || 0);
        const crc = imgStudioCrc32(data);
        const lh = new Uint8Array(30 + nameBytes.length);
        const lv = new DataView(lh.buffer);
        writeU32(lv, 0, 0x04034B50);
        writeU16(lv, 4, 20);
        writeU16(lv, 6, 0x0800);
        writeU16(lv, 8, 0);
        writeU16(lv, 10, 0);
        writeU16(lv, 12, 0);
        writeU32(lv, 14, crc);
        writeU32(lv, 18, data.length);
        writeU32(lv, 22, data.length);
        writeU16(lv, 26, nameBytes.length);
        writeU16(lv, 28, 0);
        lh.set(nameBytes, 30);
        localParts.push(lh, data);
        const ch = new Uint8Array(46 + nameBytes.length);
        const cv = new DataView(ch.buffer);
        writeU32(cv, 0, 0x02014B50);
        writeU16(cv, 4, 20);
        writeU16(cv, 6, 20);
        writeU16(cv, 8, 0x0800);
        writeU16(cv, 10, 0);
        writeU16(cv, 12, 0);
        writeU16(cv, 14, 0);
        writeU32(cv, 16, crc);
        writeU32(cv, 20, data.length);
        writeU32(cv, 24, data.length);
        writeU16(cv, 28, nameBytes.length);
        writeU16(cv, 30, 0);
        writeU16(cv, 32, 0);
        writeU16(cv, 34, 0);
        writeU16(cv, 36, 0);
        writeU32(cv, 38, 0);
        writeU32(cv, 42, offset);
        ch.set(nameBytes, 46);
        centralParts.push(ch);
        offset += lh.length + data.length;
    });
    const cdSize = centralParts.reduce((s, p) => s + p.length, 0);
    const eocd = new Uint8Array(22);
    const ev = new DataView(eocd.buffer);
    writeU32(ev, 0, 0x06054B50);
    writeU16(ev, 4, 0);
    writeU16(ev, 6, 0);
    writeU16(ev, 8, files.length);
    writeU16(ev, 10, files.length);
    writeU32(ev, 12, cdSize);
    writeU32(ev, 16, offset);
    writeU16(ev, 20, 0);
    const total = offset + cdSize + eocd.length;
    const out = new Uint8Array(total);
    let pos = 0;
    localParts.forEach((p) => { out.set(p, pos); pos += p.length; });
    centralParts.forEach((p) => { out.set(p, pos); pos += p.length; });
    out.set(eocd, pos);
    return out;
}
export function imgStudioDownloadBlob(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
}
// C1: Viewport zoom/pan & minimap (CSS transform only — never alters canvas pixels)
export function imgStudioApplyViewTransform() {
    const stage = document.getElementById('img_canvas_stage');
    const badge = document.getElementById('img_view_zoom_badge');
    const vp = document.getElementById('img_canvas_viewport');
    state.imgStudioViewZoom = Math.max(0.25, Math.min(8.0, state.imgStudioViewZoom));
    if (Math.abs(state.imgStudioViewZoom - 1.0) < 0.005 && Math.abs(state.imgStudioViewPanX) < 0.5 && Math.abs(state.imgStudioViewPanY) < 0.5) {
        state.imgStudioViewZoom = 1.0;
        state.imgStudioViewPanX = 0;
        state.imgStudioViewPanY = 0;
    }
    if (stage) {
        stage.style.transform = 'translate(' + state.imgStudioViewPanX.toFixed(1) + 'px, ' + state.imgStudioViewPanY.toFixed(1) + 'px) scale(' + state.imgStudioViewZoom.toFixed(3) + ')';
    }
    if (badge)
        badge.textContent = Math.round(state.imgStudioViewZoom * 100) + '%';
    if (vp) {
        vp.classList.toggle('pan-ready', state.imgStudioSpaceHeld);
        vp.style.overflow = state.imgStudioViewZoom <= 1.01 ? 'auto' : 'hidden';
    }
    imgStudioSyncCanvasCursor();
    imgStudioRenderMinimap();
}
export function imgStudioResetViewZoom() {
    state.imgStudioViewZoom = 1.0;
    state.imgStudioViewPanX = 0;
    state.imgStudioViewPanY = 0;
    state.imgStudioCanvasZoom = 'fit';
    document.querySelectorAll('[data-canvas-zoom]').forEach((b) => {
        b.classList.toggle('active', b.getAttribute('data-canvas-zoom') === 'fit');
    });
    imgStudioApplyViewTransform();
}
export function imgStudioRenderMinimap() {
    const mm = document.getElementById('img_canvas_minimap');
    const canvas = document.getElementById('img_canvas');
    const vp = document.getElementById('img_canvas_viewport');
    if (!mm || !canvas || !vp)
        return;
    const show = state.imgStudioViewZoom > 1.01;
    mm.classList.toggle('visible', show);
    if (!show)
        return;
    const mctx = mm.getContext('2d');
    if (!mctx)
        return;
    const mw = mm.width;
    const mh = mm.height;
    mctx.fillStyle = '#070a10';
    mctx.fillRect(0, 0, mw, mh);
    const scale = Math.min(mw / canvas.width, mh / canvas.height);
    const dw = canvas.width * scale;
    const dh = canvas.height * scale;
    const ox = (mw - dw) / 2;
    const oy = (mh - dh) / 2;
    mctx.drawImage(canvas, ox, oy, dw, dh);
    const vpRect = vp.getBoundingClientRect();
    const cRect = canvas.getBoundingClientRect();
    if (cRect.width > 0 && cRect.height > 0) {
        const vx1 = Math.max(0, (vpRect.left - cRect.left) / cRect.width);
        const vy1 = Math.max(0, (vpRect.top - cRect.top) / cRect.height);
        const vx2 = Math.min(1, (vpRect.right - cRect.left) / cRect.width);
        const vy2 = Math.min(1, (vpRect.bottom - cRect.top) / cRect.height);
        mctx.strokeStyle = '#38bdf8';
        mctx.lineWidth = 1.5;
        mctx.strokeRect(ox + vx1 * dw, oy + vy1 * dh, Math.max(4, (vx2 - vx1) * dw), Math.max(4, (vy2 - vy1) * dh));
    }
}
// C2: Multi-layer composition stack
export function imgStudioEnsureLayers() {
    if (state.imgStudioLayers.length > 0)
        return;
    state.imgStudioLayers = [
        { id: 'layer_base', name: 'Background', type: 'raster', visible: true, opacity: 1.0, blend: 'normal', isBase: true, isBaseMask: false, canvas: null },
        { id: 'layer_mask', name: 'Inpaint Mask', type: 'mask', visible: true, opacity: 1.0, blend: 'normal', isBase: false, isBaseMask: true, canvas: null },
    ];
    state.imgStudioActiveLayerId = 'layer_base';
    state.imgStudioNextLayerId = 3;
}
export function imgStudioActiveLayer() {
    imgStudioEnsureLayers();
    return state.imgStudioLayers.find((l) => l.id === state.imgStudioActiveLayerId) || state.imgStudioLayers[0];
}
export function imgStudioAddLayer(type) {
    imgStudioEnsureLayers();
    if (typeof imgStudioPushUndo === 'function')
        imgStudioPushUndo();
    if (type === 'mask')
        state.imgStudioAutoSelectionApplied = false;
    const canvas = document.getElementById('img_canvas');
    const w = canvas ? canvas.width : 512;
    const h = canvas ? canvas.height : 512;
    const buf = document.createElement('canvas');
    buf.width = w;
    buf.height = h;
    const id = 'layer_' + (state.imgStudioNextLayerId++);
    const label = type === 'mask' ? ('Mask ' + (state.imgStudioNextLayerId - 1)) : (type === 'control' ? ('Control ' + (state.imgStudioNextLayerId - 1)) : ('Layer ' + (state.imgStudioNextLayerId - 1)));
    state.imgStudioLayers.push({ id: id, name: label, type: type, visible: true, opacity: 1.0, blend: 'normal', isBase: false, isBaseMask: false, canvas: buf });
    state.imgStudioActiveLayerId = id;
    imgStudioCompositeLayersPreview();
    imgStudioRenderLayersList();
}
export function imgStudioHasActiveChildAdjs(l) {
    if (!l || !Array.isArray(l.adjustments) || l.adjustments.length === 0)
        return false;
    return l.adjustments.some((a) => a && a.enabled !== false && Math.abs(Number(a.value || 0)) > 0.004);
}
export function imgStudioApplyChildAdjustmentsToCanvas(src, w, h, adjs) {
    const out = document.createElement('canvas');
    out.width = w;
    out.height = h;
    const octx = out.getContext('2d');
    if (!octx)
        return src;
    let bright = 1;
    let contrast = 1;
    let saturate = 1;
    let grain = 0;
    adjs.forEach((a) => {
        if (!a || a.enabled === false)
            return;
        const v = Number(a.value || 0);
        if (!Number.isFinite(v) || Math.abs(v) <= 0.004)
            return;
        if (a.type === 'exposure') {
            bright *= Math.max(0.1, Math.pow(2, v * 0.55));
        }
        else if (a.type === 'levels') {
            contrast *= Math.max(0.2, 1 + v * 0.65);
            bright *= Math.max(0.2, 1 + v * 0.12);
        }
        else if (a.type === 'clarity') {
            contrast *= Math.max(0.2, 1 + v * 0.45);
            saturate *= Math.max(0, 1 + v * 0.25);
        }
        else if (a.type === 'dehaze') {
            contrast *= Math.max(0.2, 1 + v * 0.5);
            bright *= Math.max(0.2, 1 - v * 0.08);
            saturate *= Math.max(0, 1 + v * 0.35);
        }
        else if (a.type === 'grain') {
            grain = Math.max(0, Math.min(1, grain + v));
        }
    });
    octx.save();
    octx.filter = 'brightness(' + bright.toFixed(3) + ') contrast(' + contrast.toFixed(3) + ') saturate(' + saturate.toFixed(3) + ')';
    octx.drawImage(src, 0, 0, w, h);
    octx.restore();
    if (grain > 0.005) {
        try {
            const imgData = octx.getImageData(0, 0, w, h);
            const px = imgData.data;
            const amp = grain * 42;
            let seed = 0x5f3759df;
            for (let i = 0; i < px.length; i += 4) {
                if (px[i + 3] === 0)
                    continue;
                seed = (seed * 1664525 + 1013904223) >>> 0;
                const n = ((seed / 4294967296) - 0.5) * 2 * amp;
                px[i] = Math.max(0, Math.min(255, px[i] + n));
                px[i + 1] = Math.max(0, Math.min(255, px[i + 1] + n));
                px[i + 2] = Math.max(0, Math.min(255, px[i + 2] + n));
            }
            octx.putImageData(imgData, 0, 0);
        }
        catch (_e) { }
    }
    return out;
}
export function imgStudioLayerAlphaToMask(layer) {
    if (!layer || !layer.canvas || layer.canvas.width <= 0 || layer.canvas.height <= 0)
        return false;
    const base = document.getElementById('img_canvas');
    const mw = (base && base.width > 0) ? base.width : layer.canvas.width;
    const mh = (base && base.height > 0) ? base.height : layer.canvas.height;
    if (typeof imgStudioPushUndo === 'function')
        imgStudioPushUndo();
    if (!state.imgStudioMaskBuf) {
        state.imgStudioMaskBuf = document.createElement('canvas');
        state.imgStudioMaskCtx = state.imgStudioMaskBuf.getContext('2d');
    }
    if (state.imgStudioMaskBuf.width !== mw || state.imgStudioMaskBuf.height !== mh) {
        state.imgStudioMaskBuf.width = mw;
        state.imgStudioMaskBuf.height = mh;
    }
    if (!state.imgStudioMaskCtx)
        return false;
    const tmp = document.createElement('canvas');
    tmp.width = mw;
    tmp.height = mh;
    const tctx = tmp.getContext('2d');
    if (!tctx)
        return false;
    tctx.clearRect(0, 0, mw, mh);
    tctx.drawImage(layer.canvas, 0, 0, mw, mh);
    const srcData = tctx.getImageData(0, 0, mw, mh);
    const dstData = state.imgStudioMaskCtx.createImageData(mw, mh);
    const sd = srcData.data;
    const dd = dstData.data;
    for (let i = 0; i < sd.length; i += 4) {
        const a = sd[i + 3];
        dd[i] = 255;
        dd[i + 1] = 255;
        dd[i + 2] = 255;
        dd[i + 3] = a;
    }
    state.imgStudioMaskCtx.putImageData(dstData, 0, 0);
    const baseMaskLayer = state.imgStudioLayers.find((x) => x && x.isBaseMask);
    if (baseMaskLayer)
        baseMaskLayer.visible = true;
    state.imgStudioAutoMaskApplied = false;
    state.imgStudioMaskDirty = true;
    imgStudioRenderMaskOverlay();
    if (typeof imgStudioSetStatus === 'function')
        imgStudioSetStatus('copied layer alpha to mask', undefined, false);
    return true;
}
export function imgStudioCompositeLayersPreview() {
    const pv = document.getElementById('img_layers_preview');
    const base = document.getElementById('img_canvas');
    if (!pv || !base)
        return;
    const ctx = pv.getContext('2d');
    if (!ctx)
        return;
    ctx.clearRect(0, 0, pv.width, pv.height);
    if (state.imgStudioBeforeCompareActive) {
        const origUri = imgStudioGetOriginalSourceUri();
        if (origUri && origUri.startsWith('data:image/')) {
            const img = new Image();
            img.onload = () => {
                if (!state.imgStudioBeforeCompareActive)
                    return;
                ctx.clearRect(0, 0, pv.width, pv.height);
                ctx.drawImage(img, 0, 0, pv.width, pv.height);
            };
            img.src = origUri;
        }
        return;
    }
    const extraVisible = state.imgStudioLayers.filter((l) => !l.isBase && l.type !== 'mask' && l.visible && (l.canvas || l.type === 'adjustment' || l.layerOp));
    const baseLayer = state.imgStudioLayers.find((l) => l.isBase);
    const baseHidden = !!(baseLayer && !baseLayer.visible);
    const anyAdj = state.imgStudioLayers.some((l) => l && l.visible && imgStudioHasActiveChildAdjs(l));
    if (extraVisible.length === 0 && !baseHidden && !anyAdj && (!baseLayer || (baseLayer.opacity >= 0.999 && baseLayer.blend === 'normal'))) {
        return;
    }
    imgStudioDrawStackToCtx(ctx, base, pv.width, pv.height);
}
export function imgStudioRenderLayersList() {
    imgStudioEnsureLayers();
    imgStudioEnsureLayerShortIds();
    const list = document.getElementById('img_layers_list');
    const cnt = document.getElementById('img_layers_count');
    if (cnt)
        cnt.textContent = String(state.imgStudioLayers.length);
    if (!list)
        return;
    list.innerHTML = '';
    for (let i = state.imgStudioLayers.length - 1; i >= 0; i--) {
        const l = state.imgStudioLayers[i];
        const row = document.createElement('div');
        row.className = 'img-studio-layer-row' + (l.id === state.imgStudioActiveLayerId ? ' active' : '');
        row.draggable = true;
        row.dataset['layerId'] = l.shortId || l.id;
        row.dataset['layerIndex'] = String(i);
        row.addEventListener('dragstart', (ev) => {
            if (ev.dataTransfer) {
                ev.dataTransfer.effectAllowed = 'move';
                ev.dataTransfer.setData('text/plain', String(l.shortId || l.id));
            }
            row.style.opacity = '0.5';
        });
        row.addEventListener('dragend', () => {
            row.style.opacity = '';
            list.querySelectorAll('.img-studio-layer-row.drag-over').forEach((el) => el.classList.remove('drag-over'));
        });
        row.addEventListener('dragover', (ev) => {
            ev.preventDefault();
            if (ev.dataTransfer)
                ev.dataTransfer.dropEffect = 'move';
            row.classList.add('drag-over');
        });
        row.addEventListener('dragleave', () => {
            row.classList.remove('drag-over');
        });
        row.addEventListener('drop', (ev) => {
            ev.preventDefault();
            row.classList.remove('drag-over');
            const draggedId = ev.dataTransfer ? ev.dataTransfer.getData('text/plain') : '';
            const targetIdx = parseInt(row.dataset['layerIndex'] || '-1', 10);
            if (draggedId && draggedId !== (l.shortId || l.id) && targetIdx >= 0) {
                imgStudioExecuteEditorOps([{ op: 'stack.reorder', layer: draggedId, to_index: targetIdx }]);
            }
        });
        const top = document.createElement('div');
        top.className = 'img-studio-layer-top';
        const eye = imgStudioMkBtn(l.visible ? '👁' : '◌', 'sm', () => {
            imgStudioExecuteEditorOps([{ op: 'stack.update', layer: l.shortId || l.id, vis: !l.visible }]);
        });
        eye.title = l.visible ? 'Hide layer' : 'Show layer';
        const thumb = document.createElement('canvas');
        thumb.className = 'img-studio-layer-thumb';
        thumb.width = 24;
        thumb.height = 24;
        const thumbCtx = thumb.getContext('2d');
        if (thumbCtx) {
            const srcCanvas = l.isBase
                ? document.getElementById('img_canvas')
                : (l.isBaseMask ? state.imgStudioMaskBuf : l.canvas);
            if (srcCanvas && srcCanvas.width > 0 && srcCanvas.height > 0) {
                const sc = Math.min(24 / srcCanvas.width, 24 / srcCanvas.height);
                const dw = Math.max(1, Math.round(srcCanvas.width * sc));
                const dh = Math.max(1, Math.round(srcCanvas.height * sc));
                thumbCtx.drawImage(srcCanvas, Math.round((24 - dw) / 2), Math.round((24 - dh) / 2), dw, dh);
            }
        }
        const idTag = document.createElement('span');
        idTag.className = 'img-studio-layer-id';
        idTag.textContent = l.shortId || ('L' + i);
        const nameEl = document.createElement('span');
        nameEl.className = 'img-studio-layer-name';
        nameEl.textContent = l.name;
        nameEl.title = 'Click to select · Double-click to rename';
        nameEl.addEventListener('click', () => {
            state.imgStudioActiveLayerId = l.id;
            if (typeof state.imgStudioSetCanvasMode === 'function')
                state.imgStudioSetCanvasMode(l.type === 'mask' ? 'mask' : 'sketch');
            imgStudioRenderLayersList();
        });
        nameEl.addEventListener('dblclick', (ev) => {
            ev.stopPropagation();
            const inp = document.createElement('input');
            inp.type = 'text';
            inp.value = l.name;
            inp.className = 'img-studio-layer-rename-input';
            inp.setAttribute('aria-label', 'Rename layer');
            inp.style.width = '100%';
            inp.style.fontSize = '11px';
            inp.style.padding = '1px 4px';
            let done = false;
            const commit = (save) => {
                if (done)
                    return;
                done = true;
                const next = inp.value.trim();
                if (save && next && next !== l.name) {
                    if (typeof imgStudioPushUndo === 'function')
                        imgStudioPushUndo();
                    l.name = next;
                }
                imgStudioRenderLayersList();
            };
            inp.addEventListener('keydown', (kev) => {
                if (kev.key === 'Enter') {
                    kev.preventDefault();
                    commit(true);
                }
                else if (kev.key === 'Escape') {
                    kev.preventDefault();
                    commit(false);
                }
            });
            inp.addEventListener('blur', () => commit(true));
            nameEl.replaceWith(inp);
            inp.focus();
            inp.select();
        });
        const typeTag = document.createElement('span');
        typeTag.className = 'img-studio-layer-type';
        typeTag.textContent = l.type;
        const clipBtn = document.createElement('button');
        clipBtn.type = 'button';
        clipBtn.className = 'img-studio-layer-clip' + (l.clip ? ' active' : '');
        clipBtn.textContent = '↳';
        clipBtn.title = l.clip ? 'Clipping mask active (click to toggle)' : 'Clip to layer below';
        clipBtn.disabled = !!(l.isBase || l.isBaseMask);
        clipBtn.addEventListener('click', () => {
            imgStudioExecuteEditorOps([{ op: 'stack.clip_mask', layer: l.shortId || l.id }]);
        });
        const dupBtn = imgStudioMkBtn('⧉', 'sm', () => {
            imgStudioExecuteEditorOps([{ op: 'stack.duplicate', layer: l.shortId || l.id }]);
        });
        dupBtn.title = 'Duplicate layer';
        const mergeBtn = imgStudioMkBtn('⤵', 'sm', () => {
            imgStudioExecuteEditorOps([{ op: 'stack.merge', layer: l.shortId || l.id }]);
        });
        mergeBtn.title = 'Merge down';
        let hasMergeTarget = false;
        if (!l.isBase && !l.isBaseMask) {
            for (let j = i - 1; j >= 0; j--) {
                if (state.imgStudioLayers[j] && !state.imgStudioLayers[j].isBaseMask) {
                    hasMergeTarget = true;
                    break;
                }
            }
        }
        mergeBtn.disabled = !hasMergeTarget;
        const upBtn = imgStudioMkBtn('↑', 'sm', () => {
            imgStudioExecuteEditorOps([{ op: 'stack.reorder', layer: l.shortId || l.id, direction: 'up' }]);
        });
        upBtn.title = 'Move layer up';
        upBtn.setAttribute('aria-label', 'Move layer up');
        upBtn.disabled = i === state.imgStudioLayers.length - 1;
        const dnBtn = imgStudioMkBtn('↓', 'sm', () => {
            imgStudioExecuteEditorOps([{ op: 'stack.reorder', layer: l.shortId || l.id, direction: 'down' }]);
        });
        dnBtn.title = 'Move layer down';
        dnBtn.setAttribute('aria-label', 'Move layer down');
        dnBtn.disabled = i === 0;
        const delBtn = imgStudioMkBtn('×', 'sm', () => {
            imgStudioExecuteEditorOps([{ op: 'stack.delete', layer: l.shortId || l.id }]);
        });
        delBtn.title = 'Delete layer';
        delBtn.setAttribute('aria-label', 'Delete layer');
        delBtn.disabled = !!(l.isBase || l.isBaseMask);
        top.append(eye, thumb, idTag, nameEl, typeTag, clipBtn);
        if (!l.isBase && !l.isBaseMask && l.type === 'raster' && l.canvas) {
            const alphaMaskBtn = imgStudioMkBtn('M', 'sm img-studio-layer-alpha-mask', () => {
                imgStudioLayerAlphaToMask(l);
            });
            alphaMaskBtn.title = 'Copy layer alpha to mask (Alpha\u2192Mask)';
            alphaMaskBtn.setAttribute('aria-label', 'Alpha\u2192Mask for ' + l.name);
            top.appendChild(alphaMaskBtn);
        }
        top.append(dupBtn, mergeBtn, upBtn, dnBtn, delBtn);
        const bot = document.createElement('div');
        bot.className = 'action-row';
        bot.style.gap = '6px';
        bot.style.alignItems = 'center';
        const opRng = document.createElement('input');
        opRng.type = 'range';
        opRng.min = '0';
        opRng.max = '100';
        opRng.value = String(Math.round(l.opacity * 100));
        opRng.title = 'Layer opacity';
        opRng.setAttribute('aria-label', 'Layer opacity for ' + l.name);
        opRng.style.flex = '1';
        opRng.style.accentColor = 'var(--acc)';
        const opTxt = document.createElement('span');
        opTxt.className = 'meta mono';
        opTxt.style.minWidth = '32px';
        opTxt.textContent = Math.round(l.opacity * 100) + '%';
        let opUndoPushed = false;
        const armOpUndo = () => {
            if (!opUndoPushed) {
                opUndoPushed = true;
                if (typeof imgStudioPushUndo === 'function')
                    imgStudioPushUndo();
            }
        };
        const resetOpUndo = () => { opUndoPushed = false; };
        opRng.addEventListener('pointerdown', armOpUndo);
        opRng.addEventListener('focus', armOpUndo);
        opRng.addEventListener('pointerup', resetOpUndo);
        opRng.addEventListener('change', resetOpUndo);
        opRng.addEventListener('blur', resetOpUndo);
        opRng.addEventListener('input', () => {
            armOpUndo();
            l.opacity = Math.max(0, Math.min(1, imgStudioIntOr(opRng.value, 0) / 100));
            opTxt.textContent = Math.round(l.opacity * 100) + '%';
            imgStudioActionWindow.push({
                kind: 'continuous',
                scope: 'layer_opacity:' + l.id,
                fn: () => {
                    if (l.type === 'mask')
                        imgStudioRenderMaskOverlay();
                    else
                        imgStudioCompositeLayersPreview();
                },
            });
        });
        const blendSel = document.createElement('select');
        blendSel.style.fontSize = '11px';
        blendSel.title = 'Layer blend mode';
        blendSel.setAttribute('aria-label', 'Blend mode for ' + l.name);
        IMG_STUDIO_BLEND_KEYS.forEach((b) => {
            const o = document.createElement('option');
            o.value = b;
            o.textContent = b;
            if (imgStudioNormBlendKey(l.blend) === b)
                o.selected = true;
            blendSel.appendChild(o);
        });
        blendSel.addEventListener('change', () => {
            if (typeof imgStudioPushUndo === 'function')
                imgStudioPushUndo();
            l.blend = imgStudioNormBlendKey(blendSel.value);
            imgStudioCompositeLayersPreview();
        });
        bot.append(opRng, opTxt, blendSel);
        if (l.type === 'raster' || l.isBase) {
            const addAdjBtn = imgStudioMkBtn('+ Adj', 'sm img-studio-layer-adj-add', () => {
                state.imgStudioAdjPickerOpenLayerId = (state.imgStudioAdjPickerOpenLayerId === l.id) ? '' : l.id;
                imgStudioRenderLayersList();
            });
            addAdjBtn.title = 'Add non-destructive child adjustment';
            addAdjBtn.setAttribute('aria-label', 'Add adjustment to ' + l.name);
            bot.appendChild(addAdjBtn);
        }
        row.append(top, bot);
        if (state.imgStudioAdjPickerOpenLayerId === l.id && (l.type === 'raster' || l.isBase)) {
            const picker = document.createElement('div');
            picker.className = 'img-studio-layer-adj-picker';
            if (!Array.isArray(l.adjustments))
                l.adjustments = [];
            IMG_STUDIO_CHILD_ADJS.forEach((def) => {
                const exists = l.adjustments.some((a) => a && a.type === def.key);
                const chip = imgStudioMkBtn(def.label, 'sm' + (exists ? ' active' : ''), () => {
                    if (typeof imgStudioPushUndo === 'function')
                        imgStudioPushUndo();
                    if (!Array.isArray(l.adjustments))
                        l.adjustments = [];
                    const idx = l.adjustments.findIndex((a) => a && a.type === def.key);
                    if (idx >= 0)
                        l.adjustments.splice(idx, 1);
                    else
                        l.adjustments.push({ type: def.key, enabled: true, value: def.def });
                    imgStudioCompositeLayersPreview();
                    imgStudioRenderLayersList();
                });
                picker.appendChild(chip);
            });
            row.appendChild(picker);
        }
        if (Array.isArray(l.adjustments) && l.adjustments.length > 0 && (l.type === 'raster' || l.isBase)) {
            const adjWrap = document.createElement('div');
            adjWrap.className = 'img-studio-layer-adj-children';
            l.adjustments.forEach((adj, adjIdx) => {
                const def = IMG_STUDIO_CHILD_ADJS.find((d) => d.key === (adj && adj.type)) || IMG_STUDIO_CHILD_ADJS[0];
                if (!adj)
                    return;
                const aRow = document.createElement('div');
                aRow.className = 'img-studio-layer-adj-row';
                const aChk = document.createElement('input');
                aChk.type = 'checkbox';
                aChk.checked = adj.enabled !== false;
                aChk.title = 'Toggle ' + def.label;
                aChk.setAttribute('aria-label', 'Toggle ' + def.label + ' on ' + l.name);
                aChk.addEventListener('change', () => {
                    if (typeof imgStudioPushUndo === 'function')
                        imgStudioPushUndo();
                    adj.enabled = aChk.checked;
                    imgStudioCompositeLayersPreview();
                });
                const aLbl = document.createElement('span');
                aLbl.style.minWidth = '50px';
                aLbl.textContent = def.label;
                const aRng = document.createElement('input');
                aRng.type = 'range';
                aRng.min = String(def.min);
                aRng.max = String(def.max);
                aRng.step = String(def.step);
                aRng.value = String(Number.isFinite(Number(adj.value)) ? Number(adj.value) : def.def);
                aRng.setAttribute('aria-label', def.label + ' amount for ' + l.name);
                const aVal = document.createElement('span');
                aVal.className = 'meta mono';
                aVal.style.minWidth = '34px';
                aVal.style.textAlign = 'right';
                aVal.textContent = Number(aRng.value).toFixed(2);
                let adjUndoArmed = false;
                aRng.addEventListener('pointerdown', () => {
                    if (!adjUndoArmed) {
                        adjUndoArmed = true;
                        if (typeof imgStudioPushUndo === 'function')
                            imgStudioPushUndo();
                    }
                });
                const resetAdjUndo = () => { adjUndoArmed = false; };
                aRng.addEventListener('pointerup', resetAdjUndo);
                aRng.addEventListener('change', resetAdjUndo);
                aRng.addEventListener('input', () => {
                    const nv = Number(aRng.value);
                    adj.value = Number.isFinite(nv) ? nv : def.def;
                    aVal.textContent = adj.value.toFixed(2);
                    imgStudioActionWindow.push({
                        kind: 'continuous',
                        scope: 'layer_adj:' + l.id + ':' + adj.type,
                        fn: () => { imgStudioCompositeLayersPreview(); },
                    });
                });
                const aRm = imgStudioMkBtn('×', 'sm', () => {
                    if (typeof imgStudioPushUndo === 'function')
                        imgStudioPushUndo();
                    l.adjustments.splice(adjIdx, 1);
                    imgStudioCompositeLayersPreview();
                    imgStudioRenderLayersList();
                });
                aRm.title = 'Remove ' + def.label;
                aRm.setAttribute('aria-label', 'Remove ' + def.label);
                aRow.append(aChk, aLbl, aRng, aVal, aRm);
                adjWrap.appendChild(aRow);
            });
            row.appendChild(adjWrap);
        }
        const hasStyles = Array.isArray(l.styles) && l.styles.length > 0;
        if (l.aiGenerated || l.clip || hasStyles || l.maskSummary || l.transformSummary || l.colorSummary) {
            const tags = document.createElement('div');
            tags.className = 'img-studio-layer-tags';
            const addTag = (txt, cls) => {
                if (!txt)
                    return;
                const sp = document.createElement('span');
                sp.className = cls || 'img-studio-layer-tag';
                sp.textContent = txt;
                tags.appendChild(sp);
            };
            if (l.aiGenerated)
                addTag('AI', 'img-studio-layer-tag ai');
            if (l.clip)
                addTag('clip', 'img-studio-layer-tag');
            if (hasStyles) {
                l.styles.forEach((st) => {
                    const nm = typeof st === 'string' ? st : String((st && (st.kind || st.type)) || 'style');
                    addTag(nm, 'img-studio-style-chip');
                });
            }
            if (l.maskSummary)
                addTag('Mask: ' + l.maskSummary, 'img-studio-layer-tag');
            if (l.transformSummary)
                addTag(l.transformSummary, 'img-studio-layer-tag');
            if (l.colorSummary)
                addTag(l.colorSummary, 'img-studio-layer-tag');
            row.appendChild(tags);
        }
        if (l.id === state.imgStudioActiveLayerId && l.type !== 'mask' && !l.isBaseMask) {
            if (!l.layerOp)
                l.layerOp = { kind: l.type === 'adjustment' ? 'adjustment' : 'ref', rotate_deg: 0, scale_x: 1, scale_y: 1, flip_h: false, flip_v: false, brightness: 0, contrast: 0, saturation: 0, hue_deg: 0, exposure: 0, gamma: 1 };
            const ed = document.createElement('div');
            ed.className = 'img-studio-layer-editor';
            const mkNum = (lblTxt, key, min, max, step, defVal) => {
                const lb = document.createElement('label');
                lb.textContent = lblTxt;
                const inp = document.createElement('input');
                inp.type = 'number';
                inp.min = String(min);
                inp.max = String(max);
                inp.step = String(step);
                const cur = l.layerOp[key];
                inp.value = String(Number.isFinite(Number(cur)) ? Number(cur) : defVal);
                inp.addEventListener('change', () => {
                    if (typeof imgStudioPushUndo === 'function')
                        imgStudioPushUndo();
                    const prevSx = Number.isFinite(Number(l.layerOp.scale_x)) ? Number(l.layerOp.scale_x) : 1;
                    const prevSy = Number.isFinite(Number(l.layerOp.scale_y)) ? Number(l.layerOp.scale_y) : 1;
                    const v = Number(inp.value);
                    l.layerOp[key] = Number.isFinite(v) ? v : defVal;
                    if (key === 'scale_x' && Math.abs(prevSy - prevSx) < 1e-4)
                        l.layerOp.scale_y = l.layerOp[key];
                    const s = imgStudioSummarizeLayerOp(l.layerOp);
                    l.transformSummary = s.transformSummary;
                    l.colorSummary = s.colorSummary;
                    imgStudioCompositeLayersPreview();
                    imgStudioRenderLayersList();
                });
                lb.appendChild(inp);
                return lb;
            };
            const mkChk = (lblTxt, key) => {
                const lb = document.createElement('label');
                lb.textContent = lblTxt;
                const inp = document.createElement('input');
                inp.type = 'checkbox';
                inp.checked = !!l.layerOp[key];
                inp.addEventListener('change', () => {
                    if (typeof imgStudioPushUndo === 'function')
                        imgStudioPushUndo();
                    l.layerOp[key] = inp.checked;
                    const s = imgStudioSummarizeLayerOp(l.layerOp);
                    l.transformSummary = s.transformSummary;
                    imgStudioCompositeLayersPreview();
                });
                lb.appendChild(inp);
                return lb;
            };
            ed.append(
                mkNum('Rotate°', 'rotate_deg', -180, 180, 1, 0),
                mkNum('Scale', 'scale_x', 0.1, 4, 0.05, 1),
                mkChk('Flip H', 'flip_h'),
                mkChk('Flip V', 'flip_v'),
                mkNum('Bright', 'brightness', -1, 1, 0.05, 0),
                mkNum('Contrast', 'contrast', -1, 1, 0.05, 0),
                mkNum('Saturate', 'saturation', -1, 1, 0.05, 0),
                mkNum('Hue°', 'hue_deg', -180, 180, 5, 0),
                mkNum('Exposure', 'exposure', -3, 3, 0.1, 0),
                mkNum('Gamma', 'gamma', 0.2, 3, 0.05, 1),
            );
            row.appendChild(ed);
        }
        list.appendChild(row);
    }
}
