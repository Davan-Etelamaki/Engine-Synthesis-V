import { state } from '../../store/state.js';
import { imgStudioCoalescedEvents, imgStudioInteractionLock, imgStudioPushUndo } from '../core/canvas-tools.js';
import { imgStudioRenderMaskOverlay } from '../core/controlnet.js';
import { imgStudioIntOr, imgStudioSetStatus, imgStudioSyncSliderPair, IMG_STUDIO_ZONE_COLORS } from '../core/core.js';
import { imgStudioDrawStackToCtx } from '../edit/layers-render.js';
import { imgStudioActiveLayer, imgStudioApplyViewTransform, imgStudioCompositeLayersPreview, imgStudioRenderMinimap } from './pro-helpers.js';
import { imgStudioNormalizeZone, imgStudioRenderZonesList, imgStudioRenderZonesOverlay } from './pro-pose-recipes.js';

export function wireStudioBrushEngine(sc) {
    const getPt = (ev) => {
        const rect = sc.canvas.getBoundingClientRect();
        return { x: (ev.clientX - rect.left) * (sc.canvas.width / rect.width), y: (ev.clientY - rect.top) * (sc.canvas.height / rect.height) };
    };
    const strokeOverlay = document.getElementById('img_stroke_overlay');
    const stCtx = strokeOverlay ? strokeOverlay.getContext('2d') : null;
    const shapeOverlay = document.getElementById('img_shape_overlay');
    const sCtx = shapeOverlay ? shapeOverlay.getContext('2d') : null;
    const clearStrokeOverlay = () => {
        if (stCtx && strokeOverlay)
            stCtx.clearRect(0, 0, strokeOverlay.width, strokeOverlay.height);
    };
    const stampHistoryDab = (tCtx, srcCanvas, x, y, r, opacity, hardness) => {
        if (!tCtx || !srcCanvas)
            return;
        const rad = Math.max(1, r);
        const dim = Math.max(2, Math.ceil(rad * 2) + 2);
        const dab = document.createElement('canvas');
        dab.width = dim;
        dab.height = dim;
        const dctx = dab.getContext('2d');
        if (!dctx)
            return;
        const ox = Math.floor(x - dim / 2);
        const oy = Math.floor(y - dim / 2);
        dctx.drawImage(srcCanvas, ox, oy, dim, dim, 0, 0, dim, dim);
        dctx.globalCompositeOperation = 'destination-in';
        const grad = dctx.createRadialGradient(dim / 2, dim / 2, rad * hardness * 0.85, dim / 2, dim / 2, rad);
        grad.addColorStop(0, 'rgba(0,0,0,' + opacity + ')');
        grad.addColorStop(1, 'rgba(0,0,0,0)');
        dctx.fillStyle = grad;
        dctx.fillRect(0, 0, dim, dim);
        tCtx.save();
        tCtx.globalCompositeOperation = 'source-over';
        tCtx.drawImage(dab, ox, oy);
        tCtx.restore();
    };
    const getBrushParams = () => {
        const bsEl = document.getElementById('img_brush_size');
        const opEl = document.getElementById('img_brush_opacity');
        const hdEl = document.getElementById('img_brush_hardness');
        const colEl = document.getElementById('img_brush_color');
        return {
            size: bsEl ? Math.max(1, imgStudioIntOr(bsEl.value, 8)) : 8,
            opacity: opEl ? Math.max(0.1, Math.min(1.0, imgStudioIntOr(opEl.value, 100) / 100)) : 1.0,
            hardness: hdEl ? Math.max(0, Math.min(1.0, imgStudioIntOr(hdEl.value, 100) / 100)) : 1.0,
            color: colEl ? colEl.value : '#111111',
        };
    };
    const hexToRgb = (hex) => {
        const h = String(hex || '#000000').replace('#', '');
        const v = h.length === 3 ? h.split('').map((c) => c + c).join('') : h.padEnd(6, '0');
        return [parseInt(v.slice(0, 2), 16) || 0, parseInt(v.slice(2, 4), 16) || 0, parseInt(v.slice(4, 6), 16) || 0];
    };
    const stampSoftDot = (tCtx, x, y, r, color, opacity, hardness, isErase) => {
        tCtx.save();
        tCtx.globalCompositeOperation = isErase ? 'destination-out' : 'source-over';
        const [cr, cg, cb] = hexToRgb(color);
        const grad = tCtx.createRadialGradient(x, y, r * hardness * 0.9, x, y, Math.max(1, r));
        grad.addColorStop(0, isErase ? ('rgba(0,0,0,' + opacity + ')') : ('rgba(' + cr + ',' + cg + ',' + cb + ',' + opacity + ')'));
        grad.addColorStop(1, isErase ? 'rgba(0,0,0,0)' : ('rgba(' + cr + ',' + cg + ',' + cb + ',0)'));
        tCtx.fillStyle = grad;
        tCtx.beginPath();
        tCtx.arc(x, y, Math.max(1, r), 0, Math.PI * 2);
        tCtx.fill();
        tCtx.restore();
    };
    const drawStroke = (a, b) => {
        const bp = getBrushParams();
        const activeL = imgStudioActiveLayer();
        const isMask = state.imgStudioCanvasMode === 'mask' || (activeL && activeL.type === 'mask');
        const useExtraLayer = !!(activeL && !activeL.isBase && !activeL.isBaseMask && activeL.canvas && (isMask ? activeL.type === 'mask' : activeL.type !== 'mask'));
        let tCtx = isMask ? state.imgStudioMaskCtx : sc.ctx;
        if (useExtraLayer) {
            tCtx = activeL.canvas.getContext('2d');
        }
        if (!tCtx)
            return;
        const isErase = state.imgStudioTool === 'erase';
        const col = isMask ? '#ff0000' : (isErase ? '#ffffff' : bp.color);
        if (bp.hardness < 0.99) {
            const dist = Math.hypot(b.x - a.x, b.y - a.y);
            const step = Math.max(1, bp.size * 0.25);
            const n = Math.max(1, Math.ceil(dist / step));
            for (let i = 0; i <= n; i++) {
                const t = i / n;
                stampSoftDot(tCtx, a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, bp.size / 2, col, bp.opacity, bp.hardness, isErase && (isMask || (activeL && !activeL.isBase)));
            }
        }
        else {
            tCtx.save();
            tCtx.globalAlpha = bp.opacity;
            tCtx.lineWidth = bp.size;
            tCtx.lineCap = 'round';
            tCtx.lineJoin = 'round';
            if (isMask) {
                tCtx.globalCompositeOperation = isErase ? 'destination-out' : 'source-over';
                tCtx.strokeStyle = '#ff0000';
            }
            else if (activeL && !activeL.isBase && isErase) {
                tCtx.globalCompositeOperation = 'destination-out';
                tCtx.strokeStyle = '#000000';
            }
            else {
                tCtx.strokeStyle = isErase ? '#ffffff' : bp.color;
            }
            tCtx.beginPath();
            tCtx.moveTo(a.x, a.y);
            tCtx.lineTo(b.x, b.y);
            tCtx.stroke();
            tCtx.restore();
        }
        if (isMask) {
            state.imgStudioAutoMaskApplied = false;
            state.imgStudioAutoSelectionApplied = false;
            if (!isErase && !state.imgStudioUserEditedStrength) {
                const st = document.getElementById('img_edit_strength');
                if (st) {
                    st.value = '0.85';
                    imgStudioSyncSliderPair('img_strength_range', 'img_edit_strength', true);
                }
            }
            if (!isErase && !state.imgStudioUserEditedFeather) {
                const mf = document.getElementById('img_mask_feather');
                const mfv = document.getElementById('img_mask_feather_val');
                if (mf)
                    mf.value = '8';
                if (mfv)
                    mfv.textContent = '8px';
            }
            if (isErase) {
                state.imgStudioMaskDirty = true;
            }
            else if (!useExtraLayer || activeL.visible) {
                state.imgStudioMaskDirty = false;
                state.imgStudioMaskHasContentCache = true;
            }
            imgStudioRenderMaskOverlay();
        }
        else {
            state.imgStudioManualEditRev++;
            state.imgStudioCanvasRev++;
            if (useExtraLayer) {
                imgStudioCompositeLayersPreview();
            }
            else if (state.imgStudioLayers.some((l) => !l.isBase && l.type !== 'mask' && l.visible)) {
                imgStudioCompositeLayersPreview();
            }
        }
        imgStudioRenderMinimap();
    };
    const drawShape = (tCtx, tool, a, b, isMask) => {
        const bp = getBrushParams();
        tCtx.save();
        tCtx.globalAlpha = bp.opacity;
        tCtx.lineWidth = bp.size;
        tCtx.lineCap = 'round';
        tCtx.lineJoin = 'round';
        tCtx.strokeStyle = isMask ? '#ff0000' : bp.color;
        tCtx.fillStyle = isMask ? '#ff0000' : bp.color;
        tCtx.beginPath();
        if (tool === 'line') {
            tCtx.moveTo(a.x, a.y);
            tCtx.lineTo(b.x, b.y);
            tCtx.stroke();
        }
        else if (tool === 'rect') {
            if (isMask)
                tCtx.fillRect(a.x, a.y, b.x - a.x, b.y - a.y);
            else
                tCtx.strokeRect(a.x, a.y, b.x - a.x, b.y - a.y);
        }
        else if (tool === 'ellipse') {
            const cx = (a.x + b.x) / 2;
            const cy = (a.y + b.y) / 2;
            const rx = Math.abs(b.x - a.x) / 2;
            const ry = Math.abs(b.y - a.y) / 2;
            tCtx.ellipse(cx, cy, Math.max(0.5, rx), Math.max(0.5, ry), 0, 0, Math.PI * 2);
            if (isMask)
                tCtx.fill();
            else
                tCtx.stroke();
        }
        tCtx.restore();
    };
    const getTolerance = () => {
        const tolEl = document.getElementById('img_wand_tolerance');
        return tolEl ? Math.max(0, Math.min(128, imgStudioIntOr(tolEl.value, 28))) : 28;
    };
    const renderLassoPreview = () => {
        if (!sCtx || !shapeOverlay)
            return;
        sCtx.clearRect(0, 0, shapeOverlay.width, shapeOverlay.height);
        if (state.imgStudioLassoPts.length === 0)
            return;
        sCtx.save();
        sCtx.strokeStyle = state.imgStudioCanvasMode === 'mask' ? '#fb7185' : '#38bdf8';
        sCtx.lineWidth = 2;
        sCtx.setLineDash([5, 4]);
        sCtx.beginPath();
        sCtx.moveTo(state.imgStudioLassoPts[0].x, state.imgStudioLassoPts[0].y);
        for (let i = 1; i < state.imgStudioLassoPts.length; i++)
            sCtx.lineTo(state.imgStudioLassoPts[i].x, state.imgStudioLassoPts[i].y);
        if (state.imgStudioLassoHoverPt)
            sCtx.lineTo(state.imgStudioLassoHoverPt.x, state.imgStudioLassoHoverPt.y);
        sCtx.stroke();
        sCtx.setLineDash([]);
        sCtx.fillStyle = '#ffffff';
        state.imgStudioLassoPts.forEach((p, idx) => {
            sCtx.beginPath();
            sCtx.arc(p.x, p.y, idx === 0 ? 5 : 3.5, 0, Math.PI * 2);
            sCtx.fill();
            sCtx.stroke();
        });
        sCtx.restore();
    };
    const closeLassoPolygon = () => {
        if (state.imgStudioLassoPts.length < 3) {
            state.imgStudioLassoPts = [];
            state.imgStudioLassoHoverPt = null;
            renderLassoPreview();
            return;
        }
        imgStudioPushUndo();
        const activeL = imgStudioActiveLayer();
        const isMask = state.imgStudioCanvasMode === 'mask' || (activeL && activeL.type === 'mask');
        let tCtx = isMask ? state.imgStudioMaskCtx : sc.ctx;
        if (activeL && !activeL.isBase && !activeL.isBaseMask && activeL.canvas && (isMask ? activeL.type === 'mask' : activeL.type !== 'mask'))
            tCtx = activeL.canvas.getContext('2d');
        if (tCtx) {
            const bp = getBrushParams();
            tCtx.save();
            tCtx.globalAlpha = isMask ? 1.0 : bp.opacity;
            tCtx.fillStyle = isMask ? '#ff0000' : bp.color;
            tCtx.beginPath();
            tCtx.moveTo(state.imgStudioLassoPts[0].x, state.imgStudioLassoPts[0].y);
            for (let i = 1; i < state.imgStudioLassoPts.length; i++)
                tCtx.lineTo(state.imgStudioLassoPts[i].x, state.imgStudioLassoPts[i].y);
            tCtx.closePath();
            tCtx.fill();
            tCtx.restore();
        }
        state.imgStudioLassoPts = [];
        state.imgStudioLassoHoverPt = null;
        renderLassoPreview();
        if (isMask) {
            state.imgStudioAutoMaskApplied = false;
            state.imgStudioAutoSelectionApplied = false;
            state.imgStudioMaskDirty = true;
            imgStudioRenderMaskOverlay();
            imgStudioSetStatus('lasso filled mask', undefined, false);
        }
        else {
            state.imgStudioManualEditRev++;
            state.imgStudioCanvasRev++;
            imgStudioCompositeLayersPreview();
            imgStudioSetStatus('lasso filled polygon', undefined, false);
        }
    };
    const wandSelectMaskAt = (pt) => {
        if (!sc.ctx || !state.imgStudioMaskCtx || !state.imgStudioMaskBuf)
            return;
        const activeL = imgStudioActiveLayer();
        const isExtraMask = !!(activeL && !activeL.isBaseMask && activeL.type === 'mask' && activeL.canvas);
        const destCanvas = isExtraMask ? activeL.canvas : state.imgStudioMaskBuf;
        const destCtx = isExtraMask ? activeL.canvas.getContext('2d') : state.imgStudioMaskCtx;
        if (!destCtx || !destCanvas)
            return;
        const w = sc.canvas.width;
        const h = sc.canvas.height;
        const sx = Math.max(0, Math.min(w - 1, Math.floor(pt.x)));
        const sy = Math.max(0, Math.min(h - 1, Math.floor(pt.y)));
        const flat = document.createElement('canvas');
        flat.width = w;
        flat.height = h;
        const fctx = flat.getContext('2d');
        if (!fctx)
            return;
        fctx.fillStyle = '#ffffff';
        fctx.fillRect(0, 0, w, h);
        const stackCvs = document.createElement('canvas');
        stackCvs.width = w;
        stackCvs.height = h;
        const sctx = stackCvs.getContext('2d');
        if (sctx) {
            imgStudioDrawStackToCtx(sctx, sc.canvas, w, h);
            fctx.drawImage(stackCvs, 0, 0);
        }
        const src = fctx.getImageData(0, 0, w, h).data;
        const mImg = destCtx.getImageData(0, 0, w, h);
        const md = mImg.data;
        const si = (sy * w + sx) * 4;
        const tr = src[si], tg = src[si + 1], tb = src[si + 2];
        const tol = getTolerance();
        const visited = new Uint8Array(w * h);
        const stack = new Int32Array(w * h);
        let sp = 0;
        const start = sy * w + sx;
        stack[sp++] = start;
        visited[start] = 1;
        let filled = 0;
        while (sp > 0) {
            const p = stack[--sp];
            const px = p % w;
            const py = (p - px) / w;
            const mi = p * 4;
            md[mi] = 255;
            md[mi + 1] = 0;
            md[mi + 2] = 0;
            md[mi + 3] = 255;
            filled++;
            if (px > 0 && !visited[p - 1]) {
                const ni = (p - 1) * 4;
                if (Math.abs(src[ni] - tr) <= tol && Math.abs(src[ni + 1] - tg) <= tol && Math.abs(src[ni + 2] - tb) <= tol) {
                    visited[p - 1] = 1;
                    stack[sp++] = p - 1;
                }
            }
            if (px < w - 1 && !visited[p + 1]) {
                const ni = (p + 1) * 4;
                if (Math.abs(src[ni] - tr) <= tol && Math.abs(src[ni + 1] - tg) <= tol && Math.abs(src[ni + 2] - tb) <= tol) {
                    visited[p + 1] = 1;
                    stack[sp++] = p + 1;
                }
            }
            if (py > 0 && !visited[p - w]) {
                const ni = (p - w) * 4;
                if (Math.abs(src[ni] - tr) <= tol && Math.abs(src[ni + 1] - tg) <= tol && Math.abs(src[ni + 2] - tb) <= tol) {
                    visited[p - w] = 1;
                    stack[sp++] = p - w;
                }
            }
            if (py < h - 1 && !visited[p + w]) {
                const ni = (p + w) * 4;
                if (Math.abs(src[ni] - tr) <= tol && Math.abs(src[ni + 1] - tg) <= tol && Math.abs(src[ni + 2] - tb) <= tol) {
                    visited[p + w] = 1;
                    stack[sp++] = p + w;
                }
            }
        }
        destCtx.putImageData(mImg, 0, 0);
        state.imgStudioAutoMaskApplied = false;
        state.imgStudioAutoSelectionApplied = false;
        state.imgStudioMaskDirty = true;
        imgStudioRenderMaskOverlay();
        sc.setCanvasMode('mask');
        imgStudioSetStatus('wand masked ' + filled + ' px (tol ' + tol + ')', undefined, false);
    };
    const floodFillAt = (pt) => {
        const activeL = imgStudioActiveLayer();
        const isMask = state.imgStudioCanvasMode === 'mask' || (activeL && activeL.type === 'mask');
        let targetCanvas = isMask ? state.imgStudioMaskBuf : sc.canvas;
        let tCtx = isMask ? state.imgStudioMaskCtx : sc.ctx;
        if (activeL && !activeL.isBase && !activeL.isBaseMask && activeL.canvas && (isMask ? activeL.type === 'mask' : activeL.type !== 'mask')) {
            targetCanvas = activeL.canvas;
            tCtx = activeL.canvas.getContext('2d');
        }
        if (!tCtx || !targetCanvas)
            return;
        const w = targetCanvas.width;
        const h = targetCanvas.height;
        const sx = Math.max(0, Math.min(w - 1, Math.floor(pt.x)));
        const sy = Math.max(0, Math.min(h - 1, Math.floor(pt.y)));
        const imgData = tCtx.getImageData(0, 0, w, h);
        const d = imgData.data;
        const bp = getBrushParams();
        const [nr, ng, nb] = isMask ? [255, 0, 0] : hexToRgb(bp.color);
        const na = isMask ? 255 : Math.round(bp.opacity * 255);
        const si = (sy * w + sx) * 4;
        const tr = d[si], tg = d[si + 1], tb = d[si + 2], ta = d[si + 3];
        if (tr === nr && tg === ng && tb === nb && ta === na)
            return;
        const tol = getTolerance();
        const visited = new Uint8Array(w * h);
        const stack = new Int32Array(w * h);
        let sp = 0;
        const start = sy * w + sx;
        stack[sp++] = start;
        visited[start] = 1;
        while (sp > 0) {
            const p = stack[--sp];
            const px = p % w;
            const py = (p - px) / w;
            const i = p * 4;
            d[i] = nr;
            d[i + 1] = ng;
            d[i + 2] = nb;
            d[i + 3] = na;
            if (px > 0 && !visited[p - 1]) {
                const ni = (p - 1) * 4;
                if (Math.abs(d[ni] - tr) <= tol && Math.abs(d[ni + 1] - tg) <= tol && Math.abs(d[ni + 2] - tb) <= tol && Math.abs(d[ni + 3] - ta) <= tol) {
                    visited[p - 1] = 1;
                    stack[sp++] = p - 1;
                }
            }
            if (px < w - 1 && !visited[p + 1]) {
                const ni = (p + 1) * 4;
                if (Math.abs(d[ni] - tr) <= tol && Math.abs(d[ni + 1] - tg) <= tol && Math.abs(d[ni + 2] - tb) <= tol && Math.abs(d[ni + 3] - ta) <= tol) {
                    visited[p + 1] = 1;
                    stack[sp++] = p + 1;
                }
            }
            if (py > 0 && !visited[p - w]) {
                const ni = (p - w) * 4;
                if (Math.abs(d[ni] - tr) <= tol && Math.abs(d[ni + 1] - tg) <= tol && Math.abs(d[ni + 2] - tb) <= tol && Math.abs(d[ni + 3] - ta) <= tol) {
                    visited[p - w] = 1;
                    stack[sp++] = p - w;
                }
            }
            if (py < h - 1 && !visited[p + w]) {
                const ni = (p + w) * 4;
                if (Math.abs(d[ni] - tr) <= tol && Math.abs(d[ni + 1] - tg) <= tol && Math.abs(d[ni + 2] - tb) <= tol && Math.abs(d[ni + 3] - ta) <= tol) {
                    visited[p + w] = 1;
                    stack[sp++] = p + w;
                }
            }
        }
        tCtx.putImageData(imgData, 0, 0);
        if (isMask) {
            state.imgStudioAutoMaskApplied = false;
            state.imgStudioAutoSelectionApplied = false;
            state.imgStudioMaskDirty = true;
            imgStudioRenderMaskOverlay();
        }
        else {
            state.imgStudioCanvasRev++;
            imgStudioCompositeLayersPreview();
        }
    };
    const morphMask = (radius, grow) => {
        const activeL = imgStudioActiveLayer();
        const isMask = state.imgStudioCanvasMode === 'mask' || (activeL && activeL.type === 'mask');
        const useExtraMask = !!(isMask && activeL && activeL.type === 'mask' && !activeL.isBaseMask && activeL.canvas);
        const targetCanvas = useExtraMask ? activeL.canvas : state.imgStudioMaskBuf;
        const targetCtx = useExtraMask ? activeL.canvas.getContext('2d') : state.imgStudioMaskCtx;
        if (!targetCanvas || !targetCtx)
            return;
        imgStudioPushUndo();
        const w = targetCanvas.width;
        const h = targetCanvas.height;
        const src = targetCtx.getImageData(0, 0, w, h);
        const sd = src.data;
        const tmp = new Uint8Array(w * h);
        for (let y = 0; y < h; y++) {
            const row = y * w;
            for (let x = 0; x < w; x++) {
                let acc = grow ? 0 : 255;
                const x0 = Math.max(0, x - radius);
                const x1 = Math.min(w - 1, x + radius);
                for (let nx = x0; nx <= x1; nx++) {
                    const a = sd[(row + nx) * 4 + 3];
                    if (grow) {
                        if (a > acc)
                            acc = a;
                    }
                    else {
                        if (a < acc)
                            acc = a;
                    }
                }
                tmp[row + x] = acc;
            }
        }
        const out = targetCtx.createImageData(w, h);
        const od = out.data;
        for (let x = 0; x < w; x++) {
            for (let y = 0; y < h; y++) {
                let acc = grow ? 0 : 255;
                const y0 = Math.max(0, y - radius);
                const y1 = Math.min(h - 1, y + radius);
                for (let ny = y0; ny <= y1; ny++) {
                    const a = tmp[ny * w + x];
                    if (grow) {
                        if (a > acc)
                            acc = a;
                    }
                    else {
                        if (a < acc)
                            acc = a;
                    }
                }
                const idx = (y * w + x) * 4;
                if (acc > 8) {
                    od[idx] = 255;
                    od[idx + 1] = 0;
                    od[idx + 2] = 0;
                    od[idx + 3] = acc;
                }
            }
        }
        targetCtx.putImageData(out, 0, 0);
        state.imgStudioAutoMaskApplied = false;
        state.imgStudioAutoSelectionApplied = false;
        state.imgStudioMaskDirty = true;
        imgStudioRenderMaskOverlay();
    };
    const setActiveTool = (tool) => {
        state.imgStudioTool = tool;
        let label = tool;
        document.querySelectorAll('[data-canvas-tool]').forEach((b) => {
            const isActive = b.getAttribute('data-canvas-tool') === tool;
            b.classList.toggle('active', isActive);
            if (isActive && b.textContent)
                label = b.textContent.trim();
        });
        const badge = document.getElementById('img_canvas_tools_badge');
        if (badge)
            badge.textContent = label;
        const chip = document.getElementById('img_active_tool_chip');
        if (chip)
            chip.textContent = label;
    };
    sc.canvas.addEventListener('pointerdown', (ev) => {
        if (ev.button === 1 || state.imgStudioSpaceHeld) {
            ev.preventDefault();
            state.imgStudioPanning = true;
            state.imgStudioPanStart = { x: ev.clientX, y: ev.clientY, px: state.imgStudioViewPanX, py: state.imgStudioViewPanY };
            const vp = document.getElementById('img_canvas_viewport');
            if (vp)
                vp.classList.add('panning');
            if (typeof sc.canvas.setPointerCapture === 'function') {
                try {
                    sc.canvas.setPointerCapture(ev.pointerId);
                }
                catch (_e) { }
            }
            return;
        }
        const pt = getPt(ev);
        const zoneToggle = document.getElementById('img_zones_draw_toggle');
        if (zoneToggle && zoneToggle.checked) {
            state.imgStudioZoneDrawing = true;
            state.imgStudioZoneStart = { x: Math.max(0, Math.min(1, pt.x / sc.canvas.width)), y: Math.max(0, Math.min(1, pt.y / sc.canvas.height)) };
            return;
        }
        if (state.imgStudioTool === 'lasso') {
            if (state.imgStudioLassoPts.length >= 3) {
                const f = state.imgStudioLassoPts[0];
                if (Math.hypot(pt.x - f.x, pt.y - f.y) <= Math.max(8, 12 / state.imgStudioViewZoom)) {
                    closeLassoPolygon();
                    return;
                }
            }
            state.imgStudioLassoPts.push(pt);
            state.imgStudioLassoHoverPt = pt;
            renderLassoPreview();
            return;
        }
        if (state.imgStudioTool === 'wand') {
            imgStudioPushUndo();
            wandSelectMaskAt(pt);
            return;
        }
        if (state.imgStudioTool === 'eyedropper') {
            if (sc.ctx) {
                const px = sc.ctx.getImageData(Math.max(0, Math.min(sc.canvas.width - 1, Math.floor(pt.x))), Math.max(0, Math.min(sc.canvas.height - 1, Math.floor(pt.y))), 1, 1).data;
                const hex = '#' + [px[0], px[1], px[2]].map((c) => c.toString(16).padStart(2, '0')).join('');
                const colEl = document.getElementById('img_brush_color');
                if (colEl)
                    colEl.value = hex;
                imgStudioSetStatus('picked ' + hex, undefined, false);
                setActiveTool('draw');
            }
            return;
        }
        imgStudioPushUndo();
        if (state.imgStudioTool === 'fill') {
            floodFillAt(pt);
            return;
        }
        state.imgStudioDrawing = true;
        imgStudioInteractionLock.begin('canvas_draw');
        state.imgStudioLastPt = pt;
        if (state.imgStudioTool === 'line' || state.imgStudioTool === 'rect' || state.imgStudioTool === 'ellipse') {
            state.imgStudioShapeStart = pt;
        }
        else {
            drawStroke(pt, { x: pt.x + 0.01, y: pt.y + 0.01 });
        }
        if (typeof sc.canvas.setPointerCapture === 'function') {
            try {
                sc.canvas.setPointerCapture(ev.pointerId);
            }
            catch (_e) { }
        }
    });
    sc.canvas.addEventListener('dblclick', () => {
        if (state.imgStudioTool === 'lasso' && state.imgStudioLassoPts.length >= 3)
            closeLassoPolygon();
    });
    sc.canvas.addEventListener('pointermove', (ev) => {
        if (state.imgStudioPanning && state.imgStudioPanStart) {
            state.imgStudioViewPanX = state.imgStudioPanStart.px + (ev.clientX - state.imgStudioPanStart.x);
            state.imgStudioViewPanY = state.imgStudioPanStart.py + (ev.clientY - state.imgStudioPanStart.y);
            imgStudioApplyViewTransform();
            return;
        }
        const pt = getPt(ev);
        if (state.imgStudioZoneDrawing && state.imgStudioZoneStart) {
            const curX = Math.max(0, Math.min(1, pt.x / sc.canvas.width));
            const curY = Math.max(0, Math.min(1, pt.y / sc.canvas.height));
            imgStudioRenderZonesOverlay({
                x1: Math.min(state.imgStudioZoneStart.x, curX),
                y1: Math.min(state.imgStudioZoneStart.y, curY),
                x2: Math.max(state.imgStudioZoneStart.x, curX),
                y2: Math.max(state.imgStudioZoneStart.y, curY),
            });
            return;
        }
        if (state.imgStudioTool === 'lasso' && state.imgStudioLassoPts.length > 0) {
            state.imgStudioLassoHoverPt = pt;
            renderLassoPreview();
            return;
        }
        if (!state.imgStudioDrawing)
            return;
        if (state.imgStudioShapeStart && sCtx && shapeOverlay) {
            const activeL = imgStudioActiveLayer();
            const isMask = state.imgStudioCanvasMode === 'mask' || (activeL && activeL.type === 'mask');
            sCtx.clearRect(0, 0, shapeOverlay.width, shapeOverlay.height);
            drawShape(sCtx, state.imgStudioTool, state.imgStudioShapeStart, pt, isMask);
            return;
        }
        if (!state.imgStudioLastPt)
            return;
        const coalesced = imgStudioCoalescedEvents(ev);
        for (let ci = 0; ci < coalesced.length; ci++) {
            const cpt = getPt(coalesced[ci]);
            drawStroke(state.imgStudioLastPt, cpt);
            state.imgStudioLastPt = cpt;
        }
    });
    const stopDraw = (ev) => {
        if (state.imgStudioPanning) {
            state.imgStudioPanning = false;
            state.imgStudioPanStart = null;
            const vp = document.getElementById('img_canvas_viewport');
            if (vp)
                vp.classList.remove('panning');
            imgStudioInteractionLock.end();
            return;
        }
        if (state.imgStudioZoneDrawing && state.imgStudioZoneStart) {
            const pt = ev ? getPt(ev) : null;
            state.imgStudioZoneDrawing = false;
            if (pt) {
                const curX = Math.max(0, Math.min(1, pt.x / sc.canvas.width));
                const curY = Math.max(0, Math.min(1, pt.y / sc.canvas.height));
                if (Math.abs(curX - state.imgStudioZoneStart.x) > 0.02 && Math.abs(curY - state.imgStudioZoneStart.y) > 0.02) {
                    const norm = imgStudioNormalizeZone({ x1: state.imgStudioZoneStart.x, y1: state.imgStudioZoneStart.y, x2: curX, y2: curY, prompt: '', weight: 1.0, feather: 0.05 });
                    norm.id = 'zone_' + (state.imgStudioNextZoneId++);
                    norm.color = IMG_STUDIO_ZONE_COLORS[(state.imgStudioNextZoneId - 2) % IMG_STUDIO_ZONE_COLORS.length];
                    state.imgStudioZones.push(norm);
                    imgStudioRenderZonesList();
                }
            }
            state.imgStudioZoneStart = null;
            imgStudioRenderZonesOverlay();
            imgStudioInteractionLock.end();
            return;
        }
        if (state.imgStudioDrawing && state.imgStudioShapeStart) {
            const pt = ev ? getPt(ev) : state.imgStudioLastPt;
            const activeL = imgStudioActiveLayer();
            const isMask = state.imgStudioCanvasMode === 'mask' || (activeL && activeL.type === 'mask');
            let tCtx = isMask ? state.imgStudioMaskCtx : sc.ctx;
            if (activeL && !activeL.isBase && !activeL.isBaseMask && activeL.canvas && (isMask ? activeL.type === 'mask' : activeL.type !== 'mask'))
                tCtx = activeL.canvas.getContext('2d');
            if (tCtx && pt) {
                drawShape(tCtx, state.imgStudioTool, state.imgStudioShapeStart, pt, isMask);
                if (isMask) {
                    state.imgStudioAutoMaskApplied = false;
                    state.imgStudioAutoSelectionApplied = false;
                    state.imgStudioMaskDirty = true;
                    imgStudioRenderMaskOverlay();
                }
                else {
                    state.imgStudioCanvasRev++;
                    imgStudioCompositeLayersPreview();
                }
            }
            if (sCtx && shapeOverlay)
                sCtx.clearRect(0, 0, shapeOverlay.width, shapeOverlay.height);
        }
        clearStrokeOverlay();
        state.imgStudioDrawing = false;
        state.imgStudioLastPt = null;
        state.imgStudioShapeStart = null;
        imgStudioInteractionLock.end();
    };
    sc.canvas.addEventListener('pointerup', stopDraw);
    sc.canvas.addEventListener('pointercancel', stopDraw);
    sc.canvas.addEventListener('pointerleave', stopDraw);
    // Photocraft Interactive Canvas Tool Dock & Contextual Options Bar
    const pcToolGroups = {
        sel_rect: ['select'],
        sel_ellipse: ['select'],
        sel_lasso: ['select'],
        sel_magnetic: ['select', 'magnetic'],
        sel_wand: ['select'],
        sel_color: ['select'],
        sel_subject: ['select'],
        pc_brush: ['paint'],
        pc_eraser: ['paint'],
        pc_clone: ['paint', 'clone'],
        pc_heal: ['paint', 'clone'],
        pc_spot_heal: ['paint'],
        pc_content_aware: ['select', 'content_aware'],
        pc_history_brush: ['paint', 'history_brush'],
        pc_dodge_burn: ['paint', 'dodge_burn'],
        pc_fill: ['paint', 'select'],
        pc_gradient: ['paint', 'gradient'],
        pc_text: ['paint', 'text'],
        pc_crop: ['crop'],
        pc_transform: ['transform'],
        pc_perspective: ['perspective'],
        pc_mesh_warp: ['mesh_warp'],
        pc_liquify: ['liquify'],
    };
    const pcToolLabels = {
        mask: 'Inpaint Mask',
        sel_rect: 'Select Rect',
        sel_ellipse: 'Select Ellipse',
        sel_lasso: 'Select Lasso',
        sel_magnetic: 'Magnetic Lasso',
        sel_wand: 'Magic Wand',
        sel_color: 'Color Range',
        sel_subject: 'Select Subject',
        pc_brush: 'Brush',
        pc_eraser: 'Eraser',
        pc_clone: 'Clone Stamp',
        pc_heal: 'Healing Brush',
        pc_spot_heal: 'Spot Heal',
        pc_content_aware: 'Content-Aware Fill',
        pc_history_brush: 'History Brush',
        pc_dodge_burn: 'Dodge / Burn',
        pc_fill: 'Bucket Fill',
        pc_gradient: 'Gradient',
        pc_text: 'Text',
        pc_crop: 'Crop',
        pc_transform: 'Transform',
        pc_perspective: 'Perspective',
        pc_mesh_warp: 'Mesh Warp',
        pc_liquify: 'Liquify',
    };
    sc.clearStrokeOverlay = clearStrokeOverlay;
    sc.closeLassoPolygon = closeLassoPolygon;
    sc.getPt = getPt;
    sc.hexToRgb = hexToRgb;
    sc.morphMask = morphMask;
    sc.pcToolGroups = pcToolGroups;
    sc.pcToolLabels = pcToolLabels;
    sc.renderLassoPreview = renderLassoPreview;
    sc.setActiveTool = setActiveTool;
    sc.stampHistoryDab = stampHistoryDab;
    sc.stCtx = stCtx;
    sc.strokeOverlay = strokeOverlay;
}
