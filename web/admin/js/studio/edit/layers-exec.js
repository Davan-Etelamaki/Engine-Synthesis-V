import { reqJson } from '../../core/api-sse.js';
import { state } from '../../store/state.js';
import { imgStudioActionWindow, imgStudioInteractionLock, imgStudioLoadDataUrlOntoCanvas, imgStudioPushUndo, imgStudioResizeCanvasBuffers, imgStudioSyncUndoButtons } from '../core/canvas-tools.js';
import { imgStudioCanvasB64, imgStudioNormRefRegion, imgStudioRenderMaskOverlay } from '../core/controlnet.js';
import { imgStudioBeginAbortableOp, imgStudioEndAbortableOp, imgStudioRenderSelectionOverlay, imgStudioSetStatus, imgStudioSyncArPills } from '../core/core.js';
import { imgStudioSafeMime } from '../core/payload-history.js';
import { imgStudioApplyExposureGamma, imgStudioAutoCutoutBgCanvas, imgStudioBuildLayerStackSummary, imgStudioCanvasBlendOp, imgStudioEnsureLayerShortIds, imgStudioFlattenPoints, imgStudioNormBlendKey, imgStudioRenderLayerOpToCtx, imgStudioResolveLayerByIdOrName, imgStudioShouldRouteToServer, imgStudioSummarizeLayerOp } from './layers-render.js';
import { imgStudioRenderSvgToImage, imgStudioSanitizeSvg } from './svg-sanitizer.js';
import { imgStudioCompositeLayersPreview, imgStudioEnsureLayers, imgStudioRenderLayersList } from '../pro/pro-helpers.js';

export async function imgStudioExecuteEditorOps(ops, opts) {
    const o = opts && typeof opts === 'object' ? opts : {};
    const out = { ok: true, appliedOps: [], skippedOps: [], lastLayerId: '', workingUri: String(o.targetUri || ''), serverUsed: false, error: '' };
    if (!Array.isArray(ops) || ops.length === 0)
        return out;
    if (typeof imgStudioEnsureLayers === 'function')
        imgStudioEnsureLayers();
    imgStudioEnsureLayerShortIds();
    const fromAgentOp = !!(o.fromAgent || o.fromAiEdit);
    imgStudioActionWindow.flushBarrier();
    if (fromAgentOp && imgStudioInteractionLock.active) {
        await imgStudioInteractionLock.whenIdle();
    }
    if (!o.skipUndo && typeof imgStudioPushUndo === 'function')
        imgStudioPushUndo({ fromAgent: fromAgentOp });
    if (fromAgentOp)
        state.imgStudioUserEditedSinceAgent = false;
    const base = document.getElementById('img_canvas');
    const bw = (base && base.width > 0) ? base.width : 512;
    const bh = (base && base.height > 0) ? base.height : 512;
    let lastId = state.imgStudioLayers.length > 0 ? (state.imgStudioLayers[state.imgStudioLayers.length - 1].shortId || '') : '';
    const serverBatch = [];
    let clientMutated = false;
    let dirtySinceServer = false;
    const resolveTarget = (raw) => {
        const refStr = String(raw || '').trim();
        if (refStr)
            return imgStudioResolveLayerByIdOrName(refStr, lastId);
        const active = state.imgStudioLayers.find((l) => l && l.id === state.imgStudioActiveLayerId);
        if (active)
            return active;
        return state.imgStudioLayers.find((l) => l && l.isBase) || state.imgStudioLayers[0] || null;
    };
    const ensureLayerCanvas = (layer) => {
        if (!layer)
            return null;
        if (layer.isBase && base)
            return base;
        if (!layer.canvas) {
            const c = document.createElement('canvas');
            c.width = bw;
            c.height = bh;
            layer.canvas = c;
        }
        return layer.canvas;
    };
    const flushServerBatch = async () => {
        if (serverBatch.length === 0)
            return false;
        const batch = serverBatch.splice(0, serverBatch.length);
        const srcUri = (dirtySinceServer && typeof imgStudioCanvasB64 === 'function')
            ? (imgStudioCanvasB64() || out.workingUri)
            : (out.workingUri || (typeof imgStudioCanvasB64 === 'function' ? imgStudioCanvasB64() : ''));
        if (srcUri && typeof reqJson === 'function') {
            const opAbort = (typeof imgStudioBeginAbortableOp === 'function') ? imgStudioBeginAbortableOp() : null;
            try {
                const resp = await reqJson('/v1/image/ops', 'POST', JSON.stringify({
                    image_b64: srcUri,
                    ops: batch,
                    selection_b64: (state.imgStudioSelection && state.imgStudioSelection.maskB64) ? state.imgStudioSelection.maskB64 : '',
                    layer_stack: imgStudioBuildLayerStackSummary(o.turn || 0),
                    selection: state.imgStudioSelection,
                }), opAbort ? opAbort.signal : undefined);
                const outB64 = (resp && resp.image_b64) || (resp && resp.data && resp.data[0] && resp.data[0].b64_json) || '';
                const hasNonSelOp = batch.some((bOp) => !String(bOp.op || bOp.type || '').trim().toLowerCase().startsWith('sel.'));
                const dimChanged = !!(resp && Number(resp.width) > 0 && Number(resp.height) > 0 && base && (Number(resp.width) !== base.width || Number(resp.height) !== base.height));
                const cropOp = batch.find((bOp) => String(bOp.op || bOp.type || '').trim().toLowerCase() === 'xform.crop') || null;
                const cropRectArg = (cropOp && cropOp.params && Number(cropOp.params.w) > 0 && Number(cropOp.params.h) > 0) ? cropOp.params : null;
                const hasSelOp = batch.some((bOp) => String(bOp.op || bOp.type || '').trim().toLowerCase().startsWith('sel.'));
                if (resp && (resp.selection_active !== undefined || resp.selection_b64 !== undefined)) {
                    state.imgStudioSelection = {
                        active: !!resp.selection_active,
                        coverage: Number(resp.selection_coverage || 0),
                        bbox: Array.isArray(resp.selection_bbox) ? resp.selection_bbox : null,
                        maskB64: String(resp.selection_b64 || ''),
                    };
                    state.imgStudioAutoSelectionApplied = !!(o.fromAiEdit && state.imgStudioSelection.active);
                    if (o.fromAiEdit && hasSelOp && state.imgStudioSelection.active && state.imgStudioSelection.maskB64) {
                        if (state.imgStudioMaskCtx && state.imgStudioMaskBuf)
                            state.imgStudioMaskCtx.clearRect(0, 0, state.imgStudioMaskBuf.width, state.imgStudioMaskBuf.height);
                        state.imgStudioAutoMaskApplied = true;
                        if (typeof imgStudioRenderMaskOverlay === 'function')
                            imgStudioRenderMaskOverlay();
                    }
                    state.imgStudioMaskDirty = true;
                    if (!state.imgStudioSelection.active) {
                        state.imgStudioPcSelImg = null;
                        state.imgStudioPcSelImgSrc = '';
                    }
                    if (typeof imgStudioRenderSelectionOverlay === 'function')
                        imgStudioRenderSelectionOverlay();
                }
                else if (resp && resp.selection && typeof resp.selection === 'object') {
                    state.imgStudioSelection = {
                        active: !!resp.selection.active,
                        coverage: Number(resp.selection.coverage || 0),
                        bbox: Array.isArray(resp.selection.bbox) ? resp.selection.bbox : null,
                        maskB64: String(resp.selection.maskB64 || resp.selection.selection_b64 || ''),
                    };
                    state.imgStudioAutoSelectionApplied = !!(o.fromAiEdit && state.imgStudioSelection.active);
                    if (o.fromAiEdit && hasSelOp && state.imgStudioSelection.active && state.imgStudioSelection.maskB64) {
                        if (state.imgStudioMaskCtx && state.imgStudioMaskBuf)
                            state.imgStudioMaskCtx.clearRect(0, 0, state.imgStudioMaskBuf.width, state.imgStudioMaskBuf.height);
                        state.imgStudioAutoMaskApplied = true;
                        if (typeof imgStudioRenderMaskOverlay === 'function')
                            imgStudioRenderMaskOverlay();
                    }
                    state.imgStudioMaskDirty = true;
                    if (typeof imgStudioRenderSelectionOverlay === 'function')
                        imgStudioRenderSelectionOverlay();
                }
                if (outB64) {
                    const nextUri = outB64.startsWith('data:') ? outB64 : ('data:' + imgStudioSafeMime(resp.mime_type, 'image/png') + ';base64,' + outB64);
                    out.workingUri = nextUri;
                    out.serverUsed = true;
                    dirtySinceServer = false;
                    batch.forEach((bOp) => {
                        const nm = String(bOp.op || bOp.type || '').toLowerCase();
                        out.appliedOps.push(nm);
                    });
                    if ((hasNonSelOp || dimChanged) && typeof imgStudioLoadDataUrlOntoCanvas === 'function' && (!o.fromAiEdit || o.commitToCanvas)) {
                        if (Array.isArray(state.imgStudioLayers)) {
                            state.imgStudioLayers = state.imgStudioLayers.filter((l) => !l || l.isBase || l.isBaseMask || l.type === 'mask' || l.visible === false);
                            if (!state.imgStudioLayers.some((l) => l && l.id === state.imgStudioActiveLayerId))
                                state.imgStudioActiveLayerId = 'layer_base';
                        }
                        await new Promise((resolve) => {
                            imgStudioLoadDataUrlOntoCanvas(nextUri, { preserveAiEditChat: true, preserveDims: !dimChanged, syncDims: dimChanged, cropRect: cropRectArg, preserveMask: !!cropRectArg, exactDims: !!cropRectArg, skipUndo: true, onLoaded: () => resolve(true), onError: () => resolve(false) });
                        });
                    }
                    if (!o.fromAiEdit && hasNonSelOp)
                        state.imgStudioManualEditRev++;
                }
                else if (hasNonSelOp) {
                    out.ok = false;
                    out.error = 'Server returned no image data';
                    out.skippedOps.push(out.error);
                }
                else if (dirtySinceServer && srcUri) {
                    out.workingUri = srcUri;
                }
            }
            catch (e) {
                if (e && e.name === 'AbortError') {
                    out.ok = false;
                    out.error = 'cancelled';
                    return true;
                }
                const httpStatus = (e && typeof e.status === 'number') ? e.status : 0;
                const errMsg = String((e && typeof e.message === 'string' && e.message) ? e.message : (e || 'Server op request failed')).slice(0, 400);
                // Fail closed on HTTP 4xx/5xx validation/execution errors and unless offline fallback is explicitly opted in.
                if (httpStatus >= 400 || !o.allowLocalFallback) {
                    out.ok = false;
                    out.error = errMsg;
                    batch.forEach((bOp) => {
                        const nm = String(bOp.op || bOp.type || 'op').toLowerCase();
                        out.skippedOps.push(nm + ': ' + (httpStatus >= 400 ? ('HTTP ' + httpStatus + ' ') : '') + errMsg);
                    });
                    if (typeof imgStudioSetStatus === 'function')
                        imgStudioSetStatus('Server op failed: ' + errMsg, undefined, true);
                    return true;
                }
                // Explicit offline-only fallback when /v1/image/ops is unreachable and opts.allowLocalFallback === true.
                let fallbackMutated = false;
                batch.forEach((bOp) => {
                    const nm = String(bOp.op || bOp.type || '').toLowerCase();
                    if (nm === 'style.set') {
                        const tgt = resolveTarget(bOp.layer || bOp.target);
                        if (tgt) {
                            tgt.styles = Array.isArray(tgt.styles) ? tgt.styles : [];
                            tgt.styles.push(String(bOp.style || bOp.kind || 'shadow'));
                            out.appliedOps.push('style.set(local)');
                        }
                    }
                    else if (nm === 'sel.subject' && base) {
                        const bctx = base.getContext('2d');
                        if (bctx && imgStudioAutoCutoutBgCanvas(bctx, base.width, base.height, bOp.tolerance)) {
                            fallbackMutated = true;
                            out.appliedOps.push('sel.subject(local)');
                        }
                        else {
                            out.skippedOps.push('sel.subject: /v1/image/ops unavailable');
                        }
                    }
                    else if (nm === 'tone.exposure' || nm === 'tone.gamma') {
                        const bctx = base ? base.getContext('2d') : null;
                        if (bctx) {
                            imgStudioApplyExposureGamma(bctx, base.width, base.height, Number(bOp.exposure || 0), Number(bOp.gamma || 1));
                            fallbackMutated = true;
                            out.appliedOps.push(nm + '(local)');
                        }
                        else {
                            out.skippedOps.push(nm + ': /v1/image/ops unavailable');
                        }
                    }
                    else if (nm === 'tone.levels') {
                        out.skippedOps.push('tone.levels: /v1/image/ops unavailable (no local levels fallback)');
                    }
                    else {
                        out.skippedOps.push(nm + ': /v1/image/ops unavailable');
                    }
                });
                if (fallbackMutated && typeof imgStudioCanvasB64 === 'function') {
                    out.workingUri = imgStudioCanvasB64() || out.workingUri;
                    dirtySinceServer = false;
                }
            }
            finally {
                if (typeof imgStudioEndAbortableOp === 'function')
                    imgStudioEndAbortableOp(opAbort);
            }
        }
        else {
            batch.forEach((bOp) => out.skippedOps.push(String(bOp.op || bOp.type || 'op') + ': no image/API available'));
        }
        return false;
    };
    for (let i = 0; i < ops.length; i++) {
        const rawOp = ops[i];
        if (!rawOp || typeof rawOp !== 'object') {
            out.skippedOps.push('editor_op #' + (i + 1) + ': invalid object');
            continue;
        }
        const opName = String(rawOp.op || rawOp.type || rawOp.kind || '').trim().toLowerCase();
        const rawParams = (rawOp.params && typeof rawOp.params === 'object' && !Array.isArray(rawOp.params)) ? rawOp.params : null;
        const rawArgs = (rawOp.args && typeof rawOp.args === 'object' && !Array.isArray(rawOp.args)) ? rawOp.args : null;
        const op = { ...(rawParams || {}), ...(rawArgs || {}), ...rawOp };
        delete op.args;
        if (op.layer === '$last')
            op.layer = lastId;
        if (op.target === '$last')
            op.target = lastId;
        if (!op.layer && op.target)
            op.layer = op.target;
        if (Array.isArray(op.points))
            op.points = imgStudioFlattenPoints(op.points);
        const routeToServer = imgStudioShouldRouteToServer(opName, op);
        if (routeToServer) {
            if (opName === 'xform.crop' && serverBatch.length > 0) {
                const aborted = await flushServerBatch();
                if (aborted)
                    return out;
            }
            serverBatch.push(op);
            if (opName === 'xform.crop') {
                const aborted = await flushServerBatch();
                if (aborted)
                    return out;
            }
            continue;
        }
        if (serverBatch.length > 0) {
            const aborted = await flushServerBatch();
            if (aborted)
                return out;
        }
        const prevAppliedCount = out.appliedOps.length;
        if (opName === 'stack.create') {
            const lKind = String(op.kind || op.layer_type || 'raster').trim().toLowerCase();
            const c = (lKind === 'adjustment') ? null : document.createElement('canvas');
            if (c) {
                c.width = bw;
                c.height = bh;
            }
            const shortId = 'L' + (state.imgStudioNextShortLayerId++);
            const newLayer = {
                id: 'layer_' + (state.imgStudioNextLayerId++),
                shortId: shortId,
                name: String(op.name || (lKind + ' ' + shortId)),
                type: (lKind === 'vector' || lKind === 'text') ? 'vector' : (lKind === 'svg' ? 'svg' : (lKind === 'adjustment' ? 'adjustment' : (lKind === 'mask' ? 'mask' : (lKind === 'control' ? 'control' : 'raster')))),
                kind: lKind,
                visible: op.vis !== undefined ? !!op.vis : (op.visible !== false),
                opacity: Number.isFinite(Number(op.opac !== undefined ? op.opac : op.opacity)) ? Math.max(0, Math.min(1, Number(op.opac !== undefined ? op.opac : op.opacity))) : 1.0,
                blend: imgStudioNormBlendKey(op.blend || op.blend_mode || 'normal'),
                clip: !!op.clip,
                styles: Array.isArray(op.styles) ? op.styles.slice() : [],
                aiGenerated: !!o.fromAiEdit,
                isBase: false,
                isBaseMask: false,
                canvas: c,
                layerOp: op.layerOp || null,
            };
            if (Number.isFinite(Number(op.index))) {
                const pos = Math.max(0, Math.min(state.imgStudioLayers.length, Math.round(Number(op.index))));
                state.imgStudioLayers.splice(pos, 0, newLayer);
            }
            else {
                state.imgStudioLayers.push(newLayer);
            }
            state.imgStudioActiveLayerId = newLayer.id;
            lastId = newLayer.shortId;
            clientMutated = true;
            out.appliedOps.push('stack.create(' + newLayer.shortId + ')');
        }
        else if (opName === 'stack.update') {
            const tgt = resolveTarget(op.layer || op.target || op.id);
            if (!tgt) {
                out.skippedOps.push('stack.update: target not found');
                continue;
            }
            if (op.name !== undefined) tgt.name = String(op.name);
            if (op.vis !== undefined) tgt.visible = !!op.vis;
            if (op.visible !== undefined) tgt.visible = !!op.visible;
            if (op.opac !== undefined && Number.isFinite(Number(op.opac))) tgt.opacity = Math.max(0, Math.min(1, Number(op.opac)));
            if (op.opacity !== undefined && Number.isFinite(Number(op.opacity))) tgt.opacity = Math.max(0, Math.min(1, Number(op.opacity)));
            if (op.blend !== undefined || op.blend_mode !== undefined) tgt.blend = imgStudioNormBlendKey(op.blend !== undefined ? op.blend : op.blend_mode);
            if (op.clip !== undefined) tgt.clip = !!op.clip;
            if (Array.isArray(op.styles)) tgt.styles = op.styles.slice();
            if (op.layerOp && typeof op.layerOp === 'object') tgt.layerOp = { ...(tgt.layerOp || {}), ...op.layerOp };
            lastId = tgt.shortId || tgt.id;
            clientMutated = true;
            out.appliedOps.push('stack.update(' + lastId + ')');
        }
        else if (opName === 'stack.delete') {
            const tgt = imgStudioResolveLayerByIdOrName(op.layer || op.target || op.id, lastId);
            if (!tgt || tgt.isBase || tgt.isBaseMask) {
                out.skippedOps.push('stack.delete: protected or missing layer');
                continue;
            }
            state.imgStudioLayers = state.imgStudioLayers.filter((l) => l && l.id !== tgt.id);
            if (state.imgStudioActiveLayerId === tgt.id)
                state.imgStudioActiveLayerId = 'layer_base';
            lastId = state.imgStudioLayers.length > 0 ? (state.imgStudioLayers[state.imgStudioLayers.length - 1].shortId || '') : '';
            clientMutated = true;
            out.appliedOps.push('stack.delete(' + (tgt.shortId || tgt.id) + ')');
        }
        else if (opName === 'stack.reorder') {
            const tgt = imgStudioResolveLayerByIdOrName(op.layer || op.target || op.id, lastId);
            const curIdx = tgt ? state.imgStudioLayers.indexOf(tgt) : -1;
            if (curIdx < 0) {
                out.skippedOps.push('stack.reorder: layer not found');
                continue;
            }
            let nextIdx = curIdx;
            if (Number.isFinite(Number(op.to_index)))
                nextIdx = Math.max(0, Math.min(state.imgStudioLayers.length - 1, Math.round(Number(op.to_index))));
            else if (String(op.direction || '').toLowerCase() === 'up')
                nextIdx = Math.min(state.imgStudioLayers.length - 1, curIdx + 1);
            else if (String(op.direction || '').toLowerCase() === 'down')
                nextIdx = Math.max(0, curIdx - 1);
            if (nextIdx !== curIdx) {
                state.imgStudioLayers.splice(curIdx, 1);
                state.imgStudioLayers.splice(nextIdx, 0, tgt);
            }
            lastId = tgt.shortId || tgt.id;
            clientMutated = true;
            out.appliedOps.push('stack.reorder(' + lastId + '->' + nextIdx + ')');
        }
        else if (opName === 'stack.duplicate') {
            const tgt = resolveTarget(op.layer || op.target || op.id);
            if (!tgt) {
                out.skippedOps.push('stack.duplicate: layer not found');
                continue;
            }
            const srcC = tgt.isBase ? base : tgt.canvas;
            let cloneC = null;
            if (srcC) {
                cloneC = document.createElement('canvas');
                cloneC.width = srcC.width || bw;
                cloneC.height = srcC.height || bh;
                const cc = cloneC.getContext('2d');
                if (cc)
                    cc.drawImage(srcC, 0, 0);
            }
            const shortId = 'L' + (state.imgStudioNextShortLayerId++);
            const dup = {
                ...tgt,
                id: 'layer_' + (state.imgStudioNextLayerId++),
                shortId: shortId,
                name: String(op.name || (tgt.name + ' Copy')),
                isBase: false,
                isBaseMask: false,
                canvas: cloneC,
                styles: Array.isArray(tgt.styles) ? tgt.styles.map((s) => (s && typeof s === 'object' ? { ...s } : s)) : [],
                layerOp: tgt.layerOp ? JSON.parse(JSON.stringify(tgt.layerOp)) : null,
            };
            const pos = state.imgStudioLayers.indexOf(tgt);
            state.imgStudioLayers.splice(pos >= 0 ? pos + 1 : state.imgStudioLayers.length, 0, dup);
            state.imgStudioActiveLayerId = dup.id;
            lastId = dup.shortId;
            clientMutated = true;
            out.appliedOps.push('stack.duplicate(' + dup.shortId + ')');
        }
        else if (opName === 'stack.merge') {
            const tgt = resolveTarget(op.layer || op.target || op.id);
            const curIdx = tgt ? state.imgStudioLayers.indexOf(tgt) : -1;
            let below = null;
            if (op.with) {
                const explicit = imgStudioResolveLayerByIdOrName(op.with, lastId);
                if (explicit && explicit !== tgt && !explicit.isBaseMask)
                    below = explicit;
            }
            if (!below) {
                let belowIdx = curIdx - 1;
                while (belowIdx >= 0 && state.imgStudioLayers[belowIdx] && state.imgStudioLayers[belowIdx].isBaseMask)
                    belowIdx--;
                below = belowIdx >= 0 ? state.imgStudioLayers[belowIdx] : null;
            }
            if (!tgt || !below || tgt.isBase || tgt.isBaseMask) {
                out.skippedOps.push('stack.merge: cannot merge target');
                continue;
            }
            const dstC = ensureLayerCanvas(below);
            const srcC = tgt.canvas;
            if (dstC && srcC) {
                const dctx = dstC.getContext('2d');
                if (dctx) {
                    dctx.save();
                    dctx.globalAlpha = Math.max(0, Math.min(1, tgt.opacity));
                    dctx.globalCompositeOperation = imgStudioCanvasBlendOp(tgt.blend);
                    dctx.drawImage(srcC, 0, 0, dstC.width, dstC.height);
                    dctx.restore();
                }
            }
            state.imgStudioLayers.splice(curIdx, 1);
            state.imgStudioActiveLayerId = below.id;
            lastId = below.shortId || below.id;
            clientMutated = true;
            out.appliedOps.push('stack.merge(' + lastId + ')');
        }
        else if (opName === 'stack.align') {
            const rawRef = String(op.layer || op.target || op.id || '').trim();
            let tgt = rawRef ? imgStudioResolveLayerByIdOrName(rawRef, lastId) : null;
            if (!tgt && !rawRef) {
                tgt = state.imgStudioLayers.find((l) => l && l.id === state.imgStudioActiveLayerId && !l.isBase && !l.isBaseMask) || null;
            }
            if (!tgt) {
                out.skippedOps.push('stack.align: target not found');
                continue;
            }
            const c = tgt.isBase ? base : tgt.canvas;
            const ctx = c ? c.getContext('2d') : null;
            if (!c || !ctx || c.width <= 0 || c.height <= 0) {
                out.skippedOps.push('stack.align: canvas unavailable');
                continue;
            }
            const ap = (op.params && typeof op.params === 'object') ? op.params : op;
            const rawH = String((op.h !== undefined ? op.h : (ap.h !== undefined ? ap.h : (op.horizontal !== undefined ? op.horizontal : ap.horizontal))) || '').trim().toLowerCase();
            const rawV = String((op.v !== undefined ? op.v : (ap.v !== undefined ? ap.v : (op.vertical !== undefined ? op.vertical : ap.vertical))) || '').trim().toLowerCase();
            const hAlign = (rawH === 'left' || rawH === 'center' || rawH === 'right') ? rawH : '';
            const vAlign = (rawV === 'top' || rawV === 'middle' || rawV === 'center' || rawV === 'bottom') ? (rawV === 'center' ? 'middle' : rawV) : '';
            if (!hAlign && !vAlign) {
                out.skippedOps.push('stack.align: missing h/v alignment');
                continue;
            }
            const cw = c.width;
            const ch = c.height;
            const rawMargin = op.margin !== undefined ? Number(op.margin) : (ap.margin !== undefined ? Number(ap.margin) : 0);
            const marginVal = (Number.isFinite(rawMargin) && rawMargin > 0) ? rawMargin : 0;
            const marginX = marginVal > 1 ? Math.min(Math.floor(cw * 0.4), Math.round(marginVal)) : Math.round(Math.min(0.4, marginVal) * cw);
            const marginY = marginVal > 1 ? Math.min(Math.floor(ch * 0.4), Math.round(marginVal)) : Math.round(Math.min(0.4, marginVal) * ch);
            const imgData = ctx.getImageData(0, 0, cw, ch);
            const px = imgData.data;
            let minX = cw;
            let minY = ch;
            let maxX = -1;
            let maxY = -1;
            for (let py = 0; py < ch; py++) {
                const rowOff = py * cw * 4;
                for (let pxIdx = 0; pxIdx < cw; pxIdx++) {
                    if (px[rowOff + pxIdx * 4 + 3] > 8) {
                        if (pxIdx < minX) minX = pxIdx;
                        if (pxIdx > maxX) maxX = pxIdx;
                        if (py < minY) minY = py;
                        if (py > maxY) maxY = py;
                    }
                }
            }
            if (maxX < minX || maxY < minY) {
                out.skippedOps.push('stack.align: layer is empty');
                continue;
            }
            const boxW = maxX - minX + 1;
            const boxH = maxY - minY + 1;
            let dstX = minX;
            let dstY = minY;
            if (hAlign === 'left')
                dstX = marginX;
            else if (hAlign === 'center')
                dstX = Math.round((cw - boxW) / 2);
            else if (hAlign === 'right')
                dstX = cw - marginX - boxW;
            if (vAlign === 'top')
                dstY = marginY;
            else if (vAlign === 'middle')
                dstY = Math.round((ch - boxH) / 2);
            else if (vAlign === 'bottom')
                dstY = ch - marginY - boxH;
            const dx = Math.round(dstX - minX);
            const dy = Math.round(dstY - minY);
            if (dx !== 0 || dy !== 0) {
                const tmp = document.createElement('canvas');
                tmp.width = cw;
                tmp.height = ch;
                const tc = tmp.getContext('2d');
                if (tc) {
                    tc.drawImage(c, 0, 0);
                    ctx.clearRect(0, 0, cw, ch);
                    ctx.drawImage(tmp, dx, dy);
                }
                if (tgt.layerOp && tgt.layerOp.dst_region) {
                    const clamp01 = (v) => Math.max(0, Math.min(1, v));
                    tgt.layerOp.dst_region = {
                        x1: clamp01((minX + dx) / cw),
                        y1: clamp01((minY + dy) / ch),
                        x2: clamp01((maxX + 1 + dx) / cw),
                        y2: clamp01((maxY + 1 + dy) / ch),
                    };
                }
            }
            lastId = tgt.shortId || tgt.id;
            clientMutated = true;
            out.appliedOps.push('stack.align(' + lastId + (hAlign ? ':' + hAlign : '') + (vAlign ? ':' + vAlign : '') + ')');
        }
        else if (opName === 'stack.clip_mask') {
            const tgt = resolveTarget(op.layer || op.target || op.id);
            if (!tgt || tgt.isBase || tgt.isBaseMask) {
                out.skippedOps.push('stack.clip_mask: invalid target');
                continue;
            }
            const clipVal = op.clip !== undefined ? op.clip : op.on;
            tgt.clip = clipVal !== undefined ? !!clipVal : !tgt.clip;
            lastId = tgt.shortId || tgt.id;
            clientMutated = true;
            out.appliedOps.push('stack.clip_mask(' + lastId + '=' + tgt.clip + ')');
        }
        else if (opName === 'stack.mask_attach') {
            const tgt = resolveTarget(op.layer || op.target || op.id);
            if (!tgt) {
                out.skippedOps.push('stack.mask_attach: target not found');
                continue;
            }
            const mw = (tgt.canvas && tgt.canvas.width > 0) ? tgt.canvas.width : bw;
            const mh = (tgt.canvas && tgt.canvas.height > 0) ? tgt.canvas.height : bh;
            const mc = document.createElement('canvas');
            mc.width = mw;
            mc.height = mh;
            const mctx = mc.getContext('2d');
            let maskPopulated = false;
            const featherPx = Math.max(0, Math.min(64, Number(op.feather || 0)));
            const invertMask = !!op.invert;
            if (mctx) {
                if (featherPx > 0)
                    mctx.filter = 'blur(' + featherPx + 'px)';
                if (Array.isArray(op.mask_shapes) && op.mask_shapes.length > 0) {
                    mctx.fillStyle = '#ffffff';
                    op.mask_shapes.forEach((sh) => {
                        if (!sh || typeof sh !== 'object')
                            return;
                        const kind = String(sh.type || sh.kind || 'rect').toLowerCase();
                        mctx.beginPath();
                        if (kind === 'circle' || kind === 'ellipse') {
                            const cx = Number(sh.cx !== undefined ? sh.cx : ((Number(sh.x1 || 0) + Number(sh.x2 || 1)) / 2)) * mw;
                            const cy = Number(sh.cy !== undefined ? sh.cy : ((Number(sh.y1 || 0) + Number(sh.y2 || 1)) / 2)) * mh;
                            const rx = Number(sh.rx !== undefined ? sh.rx : (sh.r !== undefined ? sh.r : Math.abs(Number(sh.x2 || 1) - Number(sh.x1 || 0)) / 2)) * mw;
                            const ry = Number(sh.ry !== undefined ? sh.ry : (sh.r !== undefined ? sh.r : Math.abs(Number(sh.y2 || 1) - Number(sh.y1 || 0)) / 2)) * mh;
                            mctx.ellipse(cx, cy, Math.max(1, rx), Math.max(1, ry), 0, 0, Math.PI * 2);
                            mctx.fill();
                            maskPopulated = true;
                        }
                        else if ((kind === 'polygon' || kind === 'lasso') && Array.isArray(sh.points) && sh.points.length >= 6) {
                            const pts = imgStudioFlattenPoints(sh.points);
                            mctx.moveTo(Number(pts[0]) * mw, Number(pts[1]) * mh);
                            for (let pi = 2; pi + 1 < pts.length; pi += 2)
                                mctx.lineTo(Number(pts[pi]) * mw, Number(pts[pi + 1]) * mh);
                            mctx.closePath();
                            mctx.fill();
                            maskPopulated = true;
                        }
                        else {
                            const x1 = Number(sh.x1 !== undefined ? sh.x1 : (sh.x || 0)) * mw;
                            const y1 = Number(sh.y1 !== undefined ? sh.y1 : (sh.y || 0)) * mh;
                            const rw = (sh.x2 !== undefined ? (Number(sh.x2) - Number(sh.x1 || 0)) : Number(sh.w || sh.width || 1)) * mw;
                            const rh = (sh.y2 !== undefined ? (Number(sh.y2) - Number(sh.y1 || 0)) : Number(sh.h || sh.height || 1)) * mh;
                            mctx.fillRect(x1, y1, rw, rh);
                            maskPopulated = true;
                        }
                    });
                }
                else {
                    const rawMaskB64 = String(op.mask_b64 || (state.imgStudioSelection && state.imgStudioSelection.maskB64) || '').trim();
                    if (rawMaskB64) {
                        const maskUri = rawMaskB64.startsWith('data:') ? rawMaskB64 : ('data:image/png;base64,' + rawMaskB64);
                        const decoded = await new Promise((resolve) => {
                            const im = new Image();
                            im.onload = () => resolve(im);
                            im.onerror = () => resolve(null);
                            im.src = maskUri;
                        });
                        if (decoded) {
                            mctx.drawImage(decoded, 0, 0, mw, mh);
                            mctx.filter = 'none';
                            const imgd = mctx.getImageData(0, 0, mw, mh);
                            const d = imgd.data;
                            let hasTransp = false;
                            for (let pi = 3; pi < d.length; pi += 4) {
                                if (d[pi] < 250) {
                                    hasTransp = true;
                                    break;
                                }
                            }
                            if (!hasTransp) {
                                for (let pi = 0; pi < d.length; pi += 4) {
                                    const lum = Math.round(0.2126 * d[pi] + 0.7152 * d[pi + 1] + 0.0722 * d[pi + 2]);
                                    d[pi] = 255;
                                    d[pi + 1] = 255;
                                    d[pi + 2] = 255;
                                    d[pi + 3] = lum;
                                }
                                mctx.putImageData(imgd, 0, 0);
                            }
                            maskPopulated = true;
                        }
                    }
                    else if (op.region) {
                        const reg = imgStudioNormRefRegion(op.region);
                        if (reg) {
                            mctx.fillStyle = '#ffffff';
                            mctx.fillRect(reg.x1 * mw, reg.y1 * mh, (reg.x2 - reg.x1) * mw, (reg.y2 - reg.y1) * mh);
                            maskPopulated = true;
                        }
                    }
                }
                mctx.filter = 'none';
                if (maskPopulated && invertMask) {
                    const imgd = mctx.getImageData(0, 0, mw, mh);
                    const d = imgd.data;
                    for (let pi = 0; pi < d.length; pi += 4) {
                        d[pi] = 255;
                        d[pi + 1] = 255;
                        d[pi + 2] = 255;
                        d[pi + 3] = 255 - d[pi + 3];
                    }
                    mctx.putImageData(imgd, 0, 0);
                }
            }
            if (maskPopulated) {
                tgt.maskCanvas = mc;
                tgt.maskB64 = mc.toDataURL('image/png');
            }
            tgt.layerOp = tgt.layerOp || {};
            if (Array.isArray(op.mask_shapes))
                tgt.layerOp.mask_shapes = op.mask_shapes.slice();
            if (op.region)
                tgt.layerOp.dst_region = imgStudioNormRefRegion(op.region) || tgt.layerOp.dst_region;
            const sums = imgStudioSummarizeLayerOp(tgt.layerOp);
            tgt.maskSummary = sums.maskSummary || 'attached';
            lastId = tgt.shortId || tgt.id;
            clientMutated = true;
            out.appliedOps.push('stack.mask_attach(' + lastId + ')');
        }
        else if (opName === 'style.clear') {
            const tgt = resolveTarget(op.layer || op.target || op.id);
            if (!tgt) {
                out.skippedOps.push('style.clear: target not found');
                continue;
            }
            tgt.styles = [];
            lastId = tgt.shortId || tgt.id;
            clientMutated = true;
            out.appliedOps.push('style.clear(' + lastId + ')');
        }
        else if (opName === 'draw.text') {
            const tgt = resolveTarget(op.layer || op.target || op.id);
            const c = ensureLayerCanvas(tgt);
            const ctx = c ? c.getContext('2d') : null;
            if (!ctx) {
                out.skippedOps.push('draw.text: canvas unavailable');
                continue;
            }
            const cw = c.width || bw;
            const ch = c.height || bh;
            const fs = Math.max(8, Math.min(256, Number(op.font_size || 32)));
            const ff = String(op.font_family || 'sans-serif');
            const x = (Number.isFinite(Number(op.x)) ? Number(op.x) : 0.1) * cw;
            const y = (Number.isFinite(Number(op.y)) ? Number(op.y) : 0.1) * ch;
            const maxW = Number.isFinite(Number(op.max_width)) ? Number(op.max_width) * cw : (cw - x - 16);
            const words = String(op.text || '').split(/\s+/);
            const lines = [];
            let curLine = '';
            ctx.save();
            ctx.font = fs + 'px ' + ff;
            ctx.textBaseline = 'top';
            words.forEach((word) => {
                const probe = curLine ? (curLine + ' ' + word) : word;
                if (maxW > 0 && curLine && typeof ctx.measureText === 'function' && ctx.measureText(probe).width > maxW) {
                    lines.push(curLine);
                    curLine = word;
                }
                else {
                    curLine = probe;
                }
            });
            if (curLine) lines.push(curLine);
            if (op.shadow_blur) {
                ctx.shadowColor = String(op.shadow_color || 'rgba(0,0,0,0.65)');
                ctx.shadowBlur = Math.max(0, Number(op.shadow_blur));
                ctx.shadowOffsetX = Number(op.shadow_dx || 0);
                ctx.shadowOffsetY = Number(op.shadow_dy || 3);
            }
            const lh = Math.round(fs * Number(op.line_height || 1.25));
            lines.forEach((ln, li) => {
                if (op.stroke) {
                    ctx.strokeStyle = String(op.stroke);
                    ctx.lineWidth = Math.max(1, Number(op.stroke_width || 2));
                    ctx.strokeText(ln, x, y + li * lh);
                }
                ctx.fillStyle = String(op.fill || op.color || '#ffffff');
                ctx.fillText(ln, x, y + li * lh);
            });
            ctx.restore();
            lastId = tgt.shortId || tgt.id;
            clientMutated = true;
            out.appliedOps.push('draw.text(' + lastId + ')');
        }
        else if (opName === 'draw.gradient' && !imgStudioShouldRouteToServer(opName, op)) {
            const tgt = resolveTarget(op.layer || op.target || op.id);
            const c = ensureLayerCanvas(tgt);
            const ctx = c ? c.getContext('2d') : null;
            if (!ctx) {
                out.skippedOps.push('draw.gradient: canvas unavailable');
                continue;
            }
            const cw = c.width || bw;
            const ch = c.height || bh;
            const isRadial = String(op.gradient_type || '').toLowerCase() === 'radial';
            const grad = isRadial && typeof ctx.createRadialGradient === 'function'
                ? ctx.createRadialGradient(cw / 2, ch / 2, 0, cw / 2, ch / 2, Math.max(cw, ch) * 0.6)
                : (typeof ctx.createLinearGradient === 'function'
                    ? ctx.createLinearGradient(0, 0, op.horizontal ? cw : 0, op.horizontal ? 0 : ch)
                    : null);
            if (grad) {
                const stops = Array.isArray(op.stops) && op.stops.length > 0
                    ? op.stops
                    : [{ pos: 0, color: String(op.from || 'rgba(0,0,0,0)') }, { pos: 1, color: String(op.to || 'rgba(0,0,0,0.65)') }];
                stops.forEach((st) => grad.addColorStop(Math.max(0, Math.min(1, Number(st.pos || 0))), String(st.color || '#000')));
                ctx.save();
                ctx.globalAlpha = Number.isFinite(Number(op.opacity)) ? Math.max(0, Math.min(1, Number(op.opacity))) : 1;
                ctx.fillStyle = grad;
                ctx.fillRect(0, 0, cw, ch);
                ctx.restore();
            }
            lastId = tgt.shortId || tgt.id;
            clientMutated = true;
            out.appliedOps.push('draw.gradient(' + lastId + ')');
        }
        else if ((opName === 'draw.stroke' && !imgStudioShouldRouteToServer(opName, op)) || opName === 'vector') {
            const tgt = resolveTarget(op.layer || op.target || op.id);
            const c = ensureLayerCanvas(tgt);
            const ctx = c ? c.getContext('2d') : null;
            if (!ctx) {
                out.skippedOps.push(opName + ': canvas unavailable');
                continue;
            }
            const shapes = Array.isArray(op.shapes) ? op.shapes : (Array.isArray(op.points) ? [{ type: 'polyline', points: op.points, stroke: op.stroke || op.color || '#38bdf8', stroke_width: op.stroke_width || 4 }] : []);
            imgStudioRenderLayerOpToCtx(ctx, { ...op, kind: 'vector', shapes: shapes }, c.width || bw, c.height || bh, null, null);
            lastId = tgt.shortId || tgt.id;
            clientMutated = true;
            out.appliedOps.push(opName + '(' + lastId + ')');
        }
        else if (opName === 'svg') {
            const san = imgStudioSanitizeSvg(op.svg || op.svg_markup || '');
            if (!san.ok) {
                out.skippedOps.push('svg: ' + san.error);
                continue;
            }
            const tgt = resolveTarget(op.layer || op.target || op.id);
            const c = ensureLayerCanvas(tgt);
            const ctx = c ? c.getContext('2d') : null;
            if (!ctx) {
                out.skippedOps.push('svg: canvas unavailable');
                continue;
            }
            const svgImg = await imgStudioRenderSvgToImage(san.svg);
            imgStudioRenderLayerOpToCtx(ctx, { ...op, kind: 'svg', svg: san.svg }, c.width || bw, c.height || bh, null, svgImg);
            lastId = tgt.shortId || tgt.id;
            clientMutated = true;
            out.appliedOps.push('svg(' + lastId + ')');
        }
        else if (opName === 'xform.crop' && !imgStudioShouldRouteToServer(opName, op)) {
            let reg = imgStudioNormRefRegion(op.region || op.dst_region);
            if (!reg && op.params && typeof op.params === 'object') {
                const p = op.params;
                const px = Number(p.x);
                const py = Number(p.y);
                const pw = Number(p.w);
                const ph = Number(p.h);
                if (Number.isFinite(px) && Number.isFinite(py) && Number.isFinite(pw) && Number.isFinite(ph) && pw > 0 && ph > 0)
                    reg = imgStudioNormRefRegion([px, py, px + pw, py + ph]);
            }
            if (!reg || !base) {
                out.skippedOps.push('xform.crop: invalid region');
                continue;
            }
            const sx = Math.round(reg.x1 * base.width);
            const sy = Math.round(reg.y1 * base.height);
            const sw = Math.max(16, Math.round((reg.x2 - reg.x1) * base.width));
            const sh = Math.max(16, Math.round((reg.y2 - reg.y1) * base.height));
            const tmp = document.createElement('canvas');
            tmp.width = sw;
            tmp.height = sh;
            const tc = tmp.getContext('2d');
            if (tc) {
                tc.drawImage(base, sx, sy, sw, sh, 0, 0, sw, sh);
                imgStudioResizeCanvasBuffers(sw, sh, { x: reg.x1, y: reg.y1, w: reg.x2 - reg.x1, h: reg.y2 - reg.y1 });
                const wEl = document.getElementById('img_width');
                const hEl = document.getElementById('img_height');
                if (wEl)
                    wEl.value = String(sw);
                if (hEl)
                    hEl.value = String(sh);
                if (typeof imgStudioSyncArPills === 'function')
                    imgStudioSyncArPills();
                const bc = base.getContext('2d');
                if (bc) {
                    bc.clearRect(0, 0, sw, sh);
                    bc.drawImage(tmp, 0, 0);
                }
            }
            clientMutated = true;
            out.appliedOps.push('xform.crop(' + sw + 'x' + sh + ')');
        }
        else if (opName === 'xform.basic' && !imgStudioShouldRouteToServer(opName, op)) {
            const tgt = resolveTarget(op.layer || op.target || op.id);
            const c = ensureLayerCanvas(tgt);
            const ctx = c ? c.getContext('2d') : null;
            if (!ctx) {
                out.skippedOps.push('xform.basic: canvas unavailable');
                continue;
            }
            const tmp = document.createElement('canvas');
            tmp.width = c.width;
            tmp.height = c.height;
            const tc = tmp.getContext('2d');
            if (tc) tc.drawImage(c, 0, 0);
            const p = op.params && typeof op.params === 'object' ? op.params : op;
            const mode = String(op.mode || op.action || '').toLowerCase();
            const flipH = mode === 'flip_h' || Number(p.flip_h || 0) !== 0;
            const flipV = mode === 'flip_v' || Number(p.flip_v || 0) !== 0;
            const deg = mode === 'rot_cw' ? 90 : (mode === 'rot_ccw' ? -90 : Number(p.rotate_deg || 0));
            const sx = Number.isFinite(Number(p.scale_x !== undefined ? p.scale_x : p.scale)) ? Number(p.scale_x !== undefined ? p.scale_x : p.scale) : 1;
            const sy = Number.isFinite(Number(p.scale_y !== undefined ? p.scale_y : p.scale)) ? Number(p.scale_y !== undefined ? p.scale_y : p.scale) : 1;
            const skX = Math.tan((Number(p.skew_x || 0)) * Math.PI / 180);
            const skY = Math.tan((Number(p.skew_y || 0)) * Math.PI / 180);
            ctx.save();
            ctx.clearRect(0, 0, c.width, c.height);
            ctx.translate(c.width / 2, c.height / 2);
            if (deg) ctx.rotate(deg * Math.PI / 180);
            if (skX || skY) ctx.transform(1, skY, skX, 1, 0, 0);
            ctx.scale(flipH ? -sx : sx, flipV ? -sy : sy);
            ctx.translate(-c.width / 2, -c.height / 2);
            ctx.drawImage(tmp, 0, 0);
            ctx.restore();
            const affectsAll = op.layer === 'all' || op.target === 'all';
            if (tgt && (tgt.isBase || affectsAll) && state.imgStudioMaskCtx && state.imgStudioMaskBuf) {
                const mTmp = document.createElement('canvas');
                mTmp.width = state.imgStudioMaskBuf.width;
                mTmp.height = state.imgStudioMaskBuf.height;
                const mtc = mTmp.getContext('2d');
                if (mtc) {
                    mtc.drawImage(state.imgStudioMaskBuf, 0, 0);
                    state.imgStudioMaskCtx.save();
                    state.imgStudioMaskCtx.clearRect(0, 0, state.imgStudioMaskBuf.width, state.imgStudioMaskBuf.height);
                    state.imgStudioMaskCtx.translate(state.imgStudioMaskBuf.width / 2, state.imgStudioMaskBuf.height / 2);
                    if (deg) state.imgStudioMaskCtx.rotate(deg * Math.PI / 180);
                    if (skX || skY) state.imgStudioMaskCtx.transform(1, skY, skX, 1, 0, 0);
                    state.imgStudioMaskCtx.scale(flipH ? -sx : sx, flipV ? -sy : sy);
                    state.imgStudioMaskCtx.translate(-state.imgStudioMaskBuf.width / 2, -state.imgStudioMaskBuf.height / 2);
                    state.imgStudioMaskCtx.drawImage(mTmp, 0, 0);
                    state.imgStudioMaskCtx.restore();
                    state.imgStudioMaskDirty = true;
                    if (typeof imgStudioRenderMaskOverlay === 'function')
                        imgStudioRenderMaskOverlay();
                }
            }
            lastId = tgt.shortId || tgt.id;
            clientMutated = true;
            out.appliedOps.push('xform.basic(' + (mode || 'affine') + ')');
        }
        else {
            out.skippedOps.push('unknown editor_op "' + (opName || '(empty)') + '"');
        }
        if (out.appliedOps.length > prevAppliedCount && clientMutated)
            dirtySinceServer = true;
    }
    if (serverBatch.length > 0) {
        const aborted = await flushServerBatch();
        if (aborted)
            return out;
    }
    if (dirtySinceServer && typeof imgStudioCanvasB64 === 'function')
        out.workingUri = imgStudioCanvasB64() || out.workingUri;
    if (!o.fromAiEdit && clientMutated)
        state.imgStudioManualEditRev++;
    out.lastLayerId = lastId;
    state.imgStudioCanvasRev++;
    if (typeof imgStudioCompositeLayersPreview === 'function')
        imgStudioCompositeLayersPreview();
    if (typeof imgStudioRenderLayersList === 'function')
        imgStudioRenderLayersList();
    if (typeof imgStudioRenderMaskOverlay === 'function')
        imgStudioRenderMaskOverlay();
    if (typeof imgStudioSyncUndoButtons === 'function')
        imgStudioSyncUndoButtons();
    return out;
}
