import { state } from '../../store/state.js';
import { imgStudioGetOriginalSourceUri } from '../agent/agent-skills.js';
import { imgStudioTraceRoundedMaskRect } from '../core/canvas-tools.js';
import { imgStudioNormRefRegion, imgStudioReadImageFileAsDataUrl, imgStudioRenderCnUnits, imgStudioRenderMaskOverlay, imgStudioSanitizeRefName } from '../core/controlnet.js';
import { imgStudioIntOr, imgStudioResetUserEditedFlags, imgStudioSafeDataUrl, imgStudioSetStatus } from '../core/core.js';
import { imgStudioFindLayerById, imgStudioIsNonFullCrop, imgStudioNormBlendKey, imgStudioRemapMaskShapesToCrop, imgStudioRenderLayerOpToCtx, imgStudioSummarizeLayerOp, imgStudioTraceMaskShape } from './layers-render.js';
import { imgStudioCropRegionDataUrl, imgStudioFormatRegionTag, imgStudioLoadImageEl, IMG_STUDIO_MAX_EXTRA_REFS, imgStudioRenderWorkflowPlan, imgStudioSyncExtraNamedRefs, imgStudioUpsertNamedRef } from './prompt-assist.js';
import { imgStudioRenderSvgToImage, imgStudioSanitizeSvg } from './svg-sanitizer.js';
import { imgStudioCompositeLayersPreview, imgStudioEnsureLayers, imgStudioRenderLayersList } from '../pro/pro-helpers.js';
import { esvPortalOverlay } from '../../tabs/overview.js';

export async function imgStudioComposeReferenceCanvas(baseUri, ops, namedRefsMap, extraLayers) {
    const emptyRes = {
        dataUrl: String(baseUri || ''),
        protectedRegions: [],
        harmonizeRegions: [],
        appliedOps: [],
        skippedOps: [],
        createdLayers: [],
    };
    const merged = [];
    if (Array.isArray(ops))
        ops.forEach((o, i) => merged.push({ op: o, idx: i, z: Number.isFinite(Number(o && o.z_index)) ? Number(o.z_index) : i }));
    if (Array.isArray(extraLayers))
        extraLayers.forEach((o, i) => merged.push({ op: o, idx: merged.length + i, z: Number.isFinite(Number(o && o.z_index)) ? Number(o.z_index) : (merged.length + i) }));
    if (!baseUri || merged.length === 0)
        return emptyRes;
    merged.sort((a, b) => (a.z !== b.z) ? (a.z - b.z) : (a.idx - b.idx));
    const baseIm = await imgStudioLoadImageEl(baseUri);
    const bw = baseIm.naturalWidth || baseIm.width || 0;
    const bh = baseIm.naturalHeight || baseIm.height || 0;
    if (bw <= 0 || bh <= 0) {
        emptyRes.skippedOps.push('base image has 0x0 dimensions');
        return emptyRes;
    }
    const out = document.createElement('canvas');
    out.width = bw;
    out.height = bh;
    const ctx = out.getContext('2d');
    if (!ctx) {
        emptyRes.skippedOps.push('2d canvas context unavailable');
        return emptyRes;
    }
    ctx.drawImage(baseIm, 0, 0, bw, bh);
    const refs = (namedRefsMap && typeof namedRefsMap === 'object') ? namedRefsMap : {};
    const protectedRegions = [];
    const harmonizeRegions = [];
    const appliedOps = [];
    const skippedOps = [];
    const createdLayers = [];
    const limited = merged.slice(0, 12);
    if (merged.length > 12)
        skippedOps.push((merged.length - 12) + ' extra layer(s) exceeded max 12');
    for (let idx = 0; idx < limited.length; idx++) {
        const op = limited[idx].op;
        const tag = 'op #' + (idx + 1);
        if (!op || typeof op !== 'object') {
            skippedOps.push(tag + ': invalid op object');
            continue;
        }
        const kind = String(op.kind || (op.ref ? 'ref' : (op.svg ? 'svg' : (Array.isArray(op.shapes) ? 'vector' : 'ref')))).trim().toLowerCase();
        let srcIm = null;
        let safeSvgImg = null;
        let srcReg = null;
        let refEntry = null;
        let rawRef = String(op.ref || '').trim();
        const hasDstRegInput = op.dst_region !== undefined && op.dst_region !== null;
        const explicitDstReg = hasDstRegInput ? imgStudioNormRefRegion(op.dst_region) : null;
        if (hasDstRegInput && !explicitDstReg) {
            skippedOps.push(tag + ' (' + (rawRef || kind) + '): invalid dst_region (must be normalized 0..1)');
            continue;
        }
        let maskCropReg = null;
        if (kind === 'ref' || kind === 'image') {
            const refLow = rawRef.toLowerCase();
            let srcUri = '';
            const isBaseAlias = refLow === 'original' || refLow === 'latest' || refLow === 'input' || refLow === 'current' || refLow === 'base' || refLow === 'l0' || refLow === 'layer_base';
            if (refLow === 'original')
                srcUri = refs.__original || baseUri;
            else if (refLow === 'latest' || refLow === 'input' || refLow === 'current' || refLow === 'base' || refLow === 'l0' || refLow === 'layer_base')
                srcUri = refs.__latest || baseUri;
            else if (rawRef) {
                refEntry = refs[imgStudioSanitizeRefName(rawRef)] || null;
                if (refEntry) {
                    srcUri = refEntry.fullUri || refEntry.uri || '';
                }
                else if (/^l\d+$/.test(refLow) && typeof imgStudioFindLayerById === 'function') {
                    const matchedLayer = imgStudioFindLayerById(rawRef, '');
                    if (matchedLayer) {
                        if (matchedLayer.isBase || matchedLayer.id === 'layer_base')
                            srcUri = refs.__latest || baseUri;
                        else if (matchedLayer.canvas && typeof matchedLayer.canvas.toDataURL === 'function')
                            srcUri = matchedLayer.canvas.toDataURL('image/png');
                    }
                }
            }
            if (!srcUri) {
                skippedOps.push(tag + ': unknown ref "' + (rawRef || '(empty)') + '"');
                continue;
            }
            const hasSrcRegInput = op.src_region !== undefined && op.src_region !== null;
            srcReg = hasSrcRegInput ? imgStudioNormRefRegion(op.src_region) : null;
            if (hasSrcRegInput && !srcReg) {
                skippedOps.push(tag + ' (' + rawRef + '): invalid src_region (must be normalized 0..1)');
                continue;
            }
            const storedReg = (refEntry && refEntry.region) ? imgStudioNormRefRegion(refEntry.region) : null;
            // Default base-image alias ops with a non-full dst_region and no src_region to extract that exact region in place.
            if (!srcReg && !storedReg && isBaseAlias && imgStudioIsNonFullCrop(explicitDstReg)) {
                srcReg = explicitDstReg;
            }
            const hasMaskShapes = Array.isArray(op.mask_shapes) && op.mask_shapes.length > 0;
            if (!srcReg && !explicitDstReg && !storedReg && !hasMaskShapes && refEntry && refEntry.userAttached) {
                skippedOps.push(tag + ' (' + rawRef + '): missing src_region/dst_region (refused full-canvas overwrite)');
                continue;
            }
            let drawUri = srcUri;
            if (srcReg) {
                drawUri = await imgStudioCropRegionDataUrl(srcUri, srcReg);
                maskCropReg = srcReg;
            }
            else if (refEntry && refEntry.uri) {
                drawUri = refEntry.uri;
                if (storedReg && refEntry.fullUri && refEntry.uri !== refEntry.fullUri)
                    maskCropReg = storedReg;
            }
            srcIm = await imgStudioLoadImageEl(drawUri);
        }
        else if (kind === 'svg') {
            const san = imgStudioSanitizeSvg(op.svg || op.svg_markup || '');
            if (!san.ok) {
                skippedOps.push(tag + ' (svg): ' + san.error);
                continue;
            }
            safeSvgImg = await imgStudioRenderSvgToImage(san.svg);
            if (!rawRef)
                rawRef = 'svg';
        }
        else if (kind === 'vector' || kind === 'text') {
            if (!Array.isArray(op.shapes) || op.shapes.length === 0) {
                skippedOps.push(tag + ' (' + kind + '): missing shapes[]');
                continue;
            }
            if (!rawRef)
                rawRef = kind;
        }
        else if (kind === 'adjustment') {
            if (!rawRef)
                rawRef = 'adjust';
        }
        else {
            skippedOps.push(tag + ': unsupported layer kind "' + kind + '"');
            continue;
        }
        const storedReg = (refEntry && refEntry.region) ? imgStudioNormRefRegion(refEntry.region) : null;
        const dstReg = explicitDstReg || srcReg || storedReg || { x1: 0, y1: 0, x2: 1, y2: 1 };
        // Remap full-image [0..1] mask_shapes into crop-local [0..1] space without mutating op.mask_shapes.
        const renderMaskShapes = (maskCropReg && Array.isArray(op.mask_shapes) && op.mask_shapes.length > 0)
            ? imgStudioRemapMaskShapesToCrop(op.mask_shapes, maskCropReg)
            : op.mask_shapes;
        const normOp = { ...op, kind: kind, dst_region: dstReg, mask_shapes: renderMaskShapes };
        const layerCanvas = imgStudioRenderLayerOpToCtx(ctx, normOp, bw, bh, srcIm, safeSvgImg);
        if (!layerCanvas) {
            skippedOps.push(tag + ' (' + (rawRef || kind) + '): render failed');
            continue;
        }
        const blendKey = imgStudioNormBlendKey(op.blend_mode || op.blend || 'normal');
        const opacity = Math.max(0, Math.min(1, Number.isFinite(Number(op.opacity)) ? Number(op.opacity) : 1.0));
        const isProtected = op.protect === true;
        if (kind !== 'adjustment') {
            if (isProtected)
                protectedRegions.push(dstReg);
            else
                harmonizeRegions.push(dstReg);
        }
        const sums = imgStudioSummarizeLayerOp(op);
        const layerEntry = {
            id: 'layer_ai_' + (state.imgStudioNextLayerId++),
            name: String(op.name || (kind === 'ref' ? ('AI Ref: ' + rawRef) : ('AI ' + kind + ' #' + (idx + 1)))),
            type: kind === 'vector' || kind === 'text' ? 'vector' : (kind === 'svg' ? 'svg' : (kind === 'adjustment' ? 'adjustment' : 'raster')),
            kind: kind,
            visible: op.visible !== false,
            opacity: opacity,
            blend: blendKey,
            isBase: false,
            isBaseMask: false,
            aiGenerated: true,
            canvas: layerCanvas,
            maskSummary: sums.maskSummary,
            transformSummary: sums.transformSummary,
            colorSummary: sums.colorSummary,
            layerOp: normOp,
        };
        createdLayers.push(layerEntry);
        appliedOps.push({
            ref: rawRef || kind,
            kind: kind,
            src_region: srcReg,
            dst_region: dstReg,
            mask_shapes: Array.isArray(op.mask_shapes) ? op.mask_shapes : null,
            cutout_bg: op.cutout_bg === true,
            blend_mode: blendKey,
            protect: isProtected,
            opacity: opacity,
            feather: Number.isFinite(Number(op.feather)) ? Math.round(Number(op.feather)) : 16,
        });
    }
    if (createdLayers.length > 0 && Array.isArray(state.imgStudioLayers)) {
        if (typeof imgStudioEnsureLayers === 'function')
            imgStudioEnsureLayers();
        state.imgStudioLayers = state.imgStudioLayers.filter((l) => !(l && l.aiGenerated));
        createdLayers.forEach((l) => state.imgStudioLayers.push(l));
        const layersDrawer = document.getElementById('img_drawer_layers');
        if (layersDrawer)
            layersDrawer.open = true;
        if (typeof imgStudioCompositeLayersPreview === 'function')
            imgStudioCompositeLayersPreview();
        if (typeof imgStudioRenderLayersList === 'function')
            imgStudioRenderLayersList();
    }
    return {
        dataUrl: appliedOps.length > 0 ? out.toDataURL('image/png') : String(baseUri || ''),
        protectedRegions: protectedRegions,
        harmonizeRegions: harmonizeRegions,
        appliedOps: appliedOps,
        skippedOps: skippedOps,
        createdLayers: createdLayers,
    };
}
export function imgStudioUnionHarmonizeMaskRegions(harmonizeRegions) {
    if (!Array.isArray(harmonizeRegions) || harmonizeRegions.length === 0)
        return 0;
    const canvas = document.getElementById('img_canvas');
    const iw = (canvas && canvas.width > 0) ? canvas.width : (state.imgStudioMaskBuf ? state.imgStudioMaskBuf.width : 0);
    const ih = (canvas && canvas.height > 0) ? canvas.height : (state.imgStudioMaskBuf ? state.imgStudioMaskBuf.height : 0);
    if (iw <= 0 || ih <= 0)
        return 0;
    if (!state.imgStudioMaskBuf) {
        state.imgStudioMaskBuf = document.createElement('canvas');
        state.imgStudioMaskCtx = state.imgStudioMaskBuf.getContext('2d');
    }
    if (state.imgStudioMaskBuf.width !== iw || state.imgStudioMaskBuf.height !== ih) {
        state.imgStudioMaskBuf.width = iw;
        state.imgStudioMaskBuf.height = ih;
        if (state.imgStudioMaskCtx) {
            state.imgStudioMaskCtx.lineCap = 'round';
            state.imgStudioMaskCtx.lineJoin = 'round';
        }
    }
    if (!state.imgStudioMaskCtx)
        return 0;
    const mfEl = document.getElementById('img_mask_feather');
    const serverFeatherVal = mfEl ? imgStudioIntOr(mfEl.value, 0) : 0;
    let count = 0;
    state.imgStudioMaskCtx.save();
    state.imgStudioMaskCtx.globalCompositeOperation = 'source-over';
    state.imgStudioMaskCtx.fillStyle = '#ffffff';
    harmonizeRegions.forEach((raw) => {
        const reg = imgStudioNormRefRegion(raw);
        if (!reg)
            return;
        const x = Math.max(0, reg.x1 * iw);
        const y = Math.max(0, reg.y1 * ih);
        const w = Math.max(1, Math.min(iw - x, (reg.x2 - reg.x1) * iw));
        const h = Math.max(1, Math.min(ih - y, (reg.y2 - reg.y1) * ih));
        if (serverFeatherVal <= 0) {
            const pad = Math.min(18, Math.max(4, Math.min(w, h) * 0.08));
            for (let step = 3; step >= 1; step--) {
                const ex = pad * (step / 3);
                const px = Math.max(0, x - ex);
                const py = Math.max(0, y - ex);
                const pw = Math.min(iw, x + w + ex) - px;
                const ph = Math.min(ih, y + h + ex) - py;
                state.imgStudioMaskCtx.globalAlpha = 0.24 / step;
                imgStudioTraceRoundedMaskRect(state.imgStudioMaskCtx, px, py, pw, ph, Math.min(pw, ph) * 0.18);
                state.imgStudioMaskCtx.fill();
            }
        }
        state.imgStudioMaskCtx.globalAlpha = 1.0;
        imgStudioTraceRoundedMaskRect(state.imgStudioMaskCtx, x, y, w, h, Math.min(w, h) * 0.18);
        state.imgStudioMaskCtx.fill();
        count++;
    });
    state.imgStudioMaskCtx.restore();
    if (count > 0) {
        const baseMaskLayer = Array.isArray(state.imgStudioLayers) ? state.imgStudioLayers.find((l) => l && l.isBaseMask) : null;
        if (baseMaskLayer)
            baseMaskLayer.visible = true;
        state.imgStudioAutoMaskApplied = true;
        state.imgStudioMaskDirty = true;
        imgStudioRenderMaskOverlay();
    }
    return count;
}
export function imgStudioSubtractProtectedMaskRegions(protectedRegions) {
    if (!Array.isArray(protectedRegions) || protectedRegions.length === 0)
        return 0;
    if (!state.imgStudioMaskCtx || !state.imgStudioMaskBuf || state.imgStudioMaskBuf.width <= 0 || state.imgStudioMaskBuf.height <= 0)
        return 0;
    const mw = state.imgStudioMaskBuf.width;
    const mh = state.imgStudioMaskBuf.height;
    let count = 0;
    state.imgStudioMaskCtx.save();
    state.imgStudioMaskCtx.globalCompositeOperation = 'destination-out';
    state.imgStudioMaskCtx.fillStyle = '#ffffff';
    protectedRegions.forEach((raw) => {
        const reg = imgStudioNormRefRegion(raw);
        if (!reg)
            return;
        const x = Math.max(0, Math.round(reg.x1 * mw));
        const y = Math.max(0, Math.round(reg.y1 * mh));
        const w = Math.max(1, Math.min(mw - x, Math.round((reg.x2 - reg.x1) * mw)));
        const h = Math.max(1, Math.min(mh - y, Math.round((reg.y2 - reg.y1) * mh)));
        state.imgStudioMaskCtx.fillRect(x, y, w, h);
        count++;
    });
    state.imgStudioMaskCtx.restore();
    if (count > 0) {
        state.imgStudioMaskDirty = true;
        imgStudioRenderMaskOverlay();
    }
    return count;
}
export function imgStudioRecordAiEditIteration(uri, roundNum, passNum) {
    if (!uri)
        return;
    if (!Array.isArray(state.imgStudioAiEditChat.iterations))
        state.imgStudioAiEditChat.iterations = [];
    const last = state.imgStudioAiEditChat.iterations[state.imgStudioAiEditChat.iterations.length - 1];
    if (last && last.uri === uri)
        return;
    state.imgStudioAiEditChat.iterations.push({
        uri: uri,
        round: roundNum,
        pass: passNum,
        label: 'R' + roundNum + 'P' + passNum,
    });
    if (state.imgStudioAiEditChat.iterations.length > 8)
        state.imgStudioAiEditChat.iterations = state.imgStudioAiEditChat.iterations.slice(-8);
}
export function imgStudioDrawRefMaskOverlay(ovCanvas, region, maskShapes) {
    if (!ovCanvas)
        return;
    const w = ovCanvas.width || 48;
    const h = ovCanvas.height || 48;
    const ctx = ovCanvas.getContext('2d');
    if (!ctx)
        return;
    ctx.clearRect(0, 0, w, h);
    const hasShapes = Array.isArray(maskShapes) && maskShapes.length > 0;
    const reg = region ? imgStudioNormRefRegion(region) : null;
    if (!hasShapes && !reg)
        return;
    // Dim masked-out area, then punch out the kept cutout region/shapes cleanly.
    ctx.save();
    ctx.fillStyle = 'rgba(2, 6, 23, 0.62)';
    ctx.fillRect(0, 0, w, h);
    ctx.globalCompositeOperation = 'destination-out';
    ctx.fillStyle = '#ffffff';
    if (hasShapes) {
        maskShapes.forEach((sh) => {
            if (imgStudioTraceMaskShape(ctx, sh, w, h) === true)
                ctx.fill();
        });
    }
    else if (reg) {
        ctx.fillRect(reg.x1 * w, reg.y1 * h, Math.max(1, (reg.x2 - reg.x1) * w), Math.max(1, (reg.y2 - reg.y1) * h));
    }
    ctx.restore();
    // Draw bright cyan outline around the kept cutout / selected region.
    ctx.save();
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.95)';
    ctx.lineWidth = Math.max(1.25, Math.min(3, w / 48));
    if (hasShapes) {
        maskShapes.forEach((sh) => {
            if (imgStudioTraceMaskShape(ctx, sh, w, h) === true)
                ctx.stroke();
        });
    }
    else if (reg) {
        ctx.strokeRect(reg.x1 * w + 0.5, reg.y1 * h + 0.5, Math.max(1, (reg.x2 - reg.x1) * w - 1), Math.max(1, (reg.y2 - reg.y1) * h - 1));
    }
    ctx.restore();
}
export function imgStudioOpenRefPreviewModal(name, srcUri, region, maskShapes, metaText) {
    const modal = document.getElementById('img_ref_preview_modal');
    if (!modal) {
        const outImg = document.getElementById('img_output');
        if (outImg) {
            outImg.src = srcUri;
            outImg.style.display = 'block';
        }
        return;
    }
    const title = document.getElementById('img_ref_preview_title');
    const meta = document.getElementById('img_ref_preview_meta');
    const img = document.getElementById('img_ref_preview_img');
    const ov = document.getElementById('img_ref_preview_mask_canvas');
    if (title)
        title.textContent = name || 'Reference Preview';
    if (meta)
        meta.textContent = metaText || '';
    if (img) {
        img.onload = () => {
            if (ov) {
                ov.width = img.naturalWidth || 320;
                ov.height = img.naturalHeight || 320;
                imgStudioDrawRefMaskOverlay(ov, region, maskShapes);
            }
        };
        img.src = imgStudioSafeDataUrl(srcUri);
    }
    esvPortalOverlay(modal);
    modal.classList.add('open');
}
export function imgStudioFindComposeMaskForRef(refName) {
    const cm = state.imgStudioAiEditChat && state.imgStudioAiEditChat.lastComposeMeta;
    const ops = (cm && Array.isArray(cm.appliedOps)) ? cm.appliedOps : [];
    const target = String(refName || '').trim().toLowerCase();
    for (let i = ops.length - 1; i >= 0; i--) {
        const op = ops[i];
        if (op && String(op.ref || '').trim().toLowerCase() === target) {
            if ((Array.isArray(op.mask_shapes) && op.mask_shapes.length > 0) || op.src_region || op.cutout_bg === true)
                return { src_region: op.src_region || null, mask_shapes: op.mask_shapes || null, cutout_bg: op.cutout_bg === true };
        }
    }
    return null;
}
export function imgStudioRenderAiEditRefs() {
    imgStudioSyncExtraNamedRefs();
    const listEl = document.getElementById('img_ai_edit_refs_list');
    const hintEl = document.getElementById('img_ai_edit_refs_hint');
    const savedRefs = state.imgStudioAiEditChat.namedRefs.filter((nr) => nr && !nr.userAttached);
    if (hintEl) {
        const parts = [];
        if (state.imgStudioExtraRefs.length > 0)
            parts.push(state.imgStudioExtraRefs.length + '/' + IMG_STUDIO_MAX_EXTRA_REFS + ' uploads');
        if (savedRefs.length > 0)
            parts.push(savedRefs.length + ' saved');
        hintEl.textContent = parts.join(' · ');
    }
    if (!listEl)
        return;
    listEl.innerHTML = '';
    if (state.imgStudioAiEditChat.originalSourceUri) {
        const chip = document.createElement('div');
        chip.className = 'img-studio-ai-ref-chip orig';
        chip.title = 'Session original source image';
        const img = document.createElement('img');
        img.className = 'img-studio-ai-ref-thumb';
        img.alt = 'Original source';
        img.src = imgStudioSafeDataUrl(state.imgStudioAiEditChat.originalSourceUri);
        const lbl = document.createElement('span');
        lbl.className = 'img-studio-ai-ref-lbl';
        lbl.textContent = 'Original';
        chip.append(img, lbl);
        listEl.appendChild(chip);
    }
    if (state.imgStudioAiEditChat.composedPreviewUri) {
        const chip = document.createElement('div');
        chip.className = 'img-studio-ai-ref-chip composed';
        chip.title = 'Click to preview the latest composed reference canvas';
        const img = document.createElement('img');
        img.className = 'img-studio-ai-ref-thumb';
        img.alt = 'Composed canvas';
        img.src = imgStudioSafeDataUrl(state.imgStudioAiEditChat.composedPreviewUri);
        const lbl = document.createElement('span');
        lbl.className = 'img-studio-ai-ref-lbl';
        lbl.textContent = 'Composed';
        chip.append(img, lbl);
        chip.addEventListener('click', () => {
            const outImg = document.getElementById('img_output');
            if (outImg) {
                outImg.src = state.imgStudioAiEditChat.composedPreviewUri;
                outImg.style.display = 'block';
            }
            imgStudioSetStatus('previewing composed reference canvas', undefined, false);
        });
        listEl.appendChild(chip);
    }
    const iters = Array.isArray(state.imgStudioAiEditChat.iterations) ? state.imgStudioAiEditChat.iterations : [];
    iters.forEach((it) => {
        if (!it || !it.uri)
            return;
        const chip = document.createElement('div');
        chip.className = 'img-studio-ai-ref-chip iter' + (it.uri === state.imgStudioAiEditChat.latestOutputUri ? ' active' : '');
        chip.title = 'Click to use ' + it.label + ' as active output base for follow-up';
        const img = document.createElement('img');
        img.className = 'img-studio-ai-ref-thumb';
        img.alt = it.label;
        img.src = imgStudioSafeDataUrl(it.uri);
        const lbl = document.createElement('span');
        lbl.className = 'img-studio-ai-ref-lbl';
        lbl.textContent = it.label;
        const saveBtn = document.createElement('button');
        saveBtn.type = 'button';
        saveBtn.className = 'img-studio-ai-ref-save';
        saveBtn.textContent = 'Save';
        saveBtn.title = 'Save ' + it.label + ' as a named reference';
        saveBtn.addEventListener('click', (ev) => {
            ev.stopPropagation();
            const defName = 'iter_' + String(it.label || 'out').toLowerCase();
            const raw = (typeof window !== 'undefined' && typeof window.prompt === 'function')
                ? window.prompt('Reference name (letters, numbers, _, -):', defName)
                : defName;
            if (raw === null)
                return;
            const clean = imgStudioSanitizeRefName(raw) || defName;
            imgStudioUpsertNamedRef({ name: clean, uri: it.uri, fullUri: it.uri, region: null, note: 'Saved from ' + it.label, pass: it.pass || 0, userAttached: false });
            imgStudioRenderAiEditRefs();
            if (typeof imgStudioRenderCnUnits === 'function')
                imgStudioRenderCnUnits();
            imgStudioSetStatus('saved ref "' + clean + '"', undefined, false);
        });
        chip.addEventListener('click', () => {
            state.imgStudioAiEditChat.latestOutputUri = it.uri;
            const outImg = document.getElementById('img_output');
            if (outImg) {
                outImg.src = it.uri;
                outImg.style.display = 'block';
            }
            imgStudioRenderAiEditRefs();
            imgStudioRenderAiEditChat();
            imgStudioSetStatus('selected ' + it.label + ' as follow-up base', undefined, false);
        });
        chip.append(img, lbl, saveBtn);
        listEl.appendChild(chip);
    });
    savedRefs.forEach((nr) => {
        const chip = document.createElement('div');
        const opMask = imgStudioFindComposeMaskForRef(nr.name);
        const effRegion = (opMask && opMask.src_region) || nr.region || null;
        const effShapes = (opMask && opMask.mask_shapes) || null;
        const hasOverlay = !!(effRegion || (Array.isArray(effShapes) && effShapes.length > 0));
        chip.className = 'img-studio-ai-ref-chip saved' + (hasOverlay ? ' masked' : '');
        chip.title = (nr.note ? (nr.name + ' — ' + nr.note) : nr.name) + ' (click to preview)';
        const thumbWrap = document.createElement('span');
        thumbWrap.className = 'img-studio-ai-ref-thumb-wrap';
        const img = document.createElement('img');
        img.className = 'img-studio-ai-ref-thumb';
        img.alt = nr.name;
        img.src = imgStudioSafeDataUrl(nr.uri || nr.fullUri);
        thumbWrap.appendChild(img);
        if (hasOverlay) {
            const ov = document.createElement('canvas');
            ov.className = 'img-studio-ai-ref-mask-ov';
            ov.width = 48;
            ov.height = 48;
            imgStudioDrawRefMaskOverlay(ov, effRegion, effShapes);
            thumbWrap.appendChild(ov);
        }
        const lbl = document.createElement('span');
        lbl.className = 'img-studio-ai-ref-lbl';
        lbl.textContent = nr.name;
        chip.append(thumbWrap, lbl);
        if ((Array.isArray(effShapes) && effShapes.length > 0) || (opMask && opMask.cutout_bg === true)) {
            const bdg = document.createElement('span');
            bdg.className = 'img-studio-ai-ref-badge';
            bdg.textContent = 'Cutout';
            chip.appendChild(bdg);
        }
        else if (effRegion) {
            const bdg = document.createElement('span');
            bdg.className = 'img-studio-ai-ref-badge';
            bdg.textContent = 'Masked';
            chip.appendChild(bdg);
        }
        const rm = document.createElement('button');
        rm.type = 'button';
        rm.className = 'img-studio-ai-ref-rm';
        rm.textContent = '×';
        rm.title = 'Remove named reference';
        rm.addEventListener('click', (ev) => {
            ev.stopPropagation();
            state.imgStudioAiEditChat.namedRefs = state.imgStudioAiEditChat.namedRefs.filter((x) => !(x && x.name === nr.name && !x.userAttached));
            imgStudioRenderAiEditRefs();
            if (typeof imgStudioRenderCnUnits === 'function')
                imgStudioRenderCnUnits();
        });
        chip.addEventListener('click', () => {
            const previewUri = (hasOverlay && nr.fullUri) ? nr.fullUri : (nr.uri || nr.fullUri);
            if (hasOverlay) {
                const desc = (Array.isArray(effShapes) && effShapes.length > 0 ? (effShapes.length + ' cutout shape(s)') : ('Region ' + imgStudioFormatRegionTag(effRegion)));
                imgStudioOpenRefPreviewModal(nr.name, previewUri, effRegion, effShapes, nr.note ? (nr.note + ' · ' + desc) : desc);
            }
            else {
                const outImg = document.getElementById('img_output');
                if (outImg) {
                    outImg.src = previewUri;
                    outImg.style.display = 'block';
                }
            }
            imgStudioSetStatus('previewing ref "' + nr.name + '"', undefined, false);
        });
        chip.appendChild(rm);
        listEl.appendChild(chip);
    });
    state.imgStudioExtraRefs.slice(0, IMG_STUDIO_MAX_EXTRA_REFS).forEach((r, idx) => {
        const refId = 'ref_' + (idx + 1);
        const opMask = imgStudioFindComposeMaskForRef(refId);
        const effRegion = (opMask && opMask.src_region) || null;
        const effShapes = (opMask && opMask.mask_shapes) || null;
        const hasOverlay = !!(effRegion || (Array.isArray(effShapes) && effShapes.length > 0));
        const chip = document.createElement('div');
        chip.className = 'img-studio-ai-ref-chip' + (hasOverlay ? ' masked' : '');
        chip.title = refId + (r.name ? (': ' + r.name) : '') + (hasOverlay ? ' (click to preview mask)' : '');
        const thumbWrap = document.createElement('span');
        thumbWrap.className = 'img-studio-ai-ref-thumb-wrap';
        const img = document.createElement('img');
        img.className = 'img-studio-ai-ref-thumb';
        img.alt = r.name || refId;
        img.src = imgStudioSafeDataUrl(r.dataUrl);
        thumbWrap.appendChild(img);
        if (hasOverlay) {
            const ov = document.createElement('canvas');
            ov.className = 'img-studio-ai-ref-mask-ov';
            ov.width = 48;
            ov.height = 48;
            imgStudioDrawRefMaskOverlay(ov, effRegion, effShapes);
            thumbWrap.appendChild(ov);
        }
        const lbl = document.createElement('span');
        lbl.className = 'img-studio-ai-ref-lbl';
        lbl.textContent = refId;
        chip.append(thumbWrap, lbl);
        if (hasOverlay || (opMask && opMask.cutout_bg === true)) {
            const bdg = document.createElement('span');
            bdg.className = 'img-studio-ai-ref-badge';
            bdg.textContent = ((Array.isArray(effShapes) && effShapes.length > 0) || (opMask && opMask.cutout_bg === true)) ? 'Cutout' : 'Masked';
            chip.appendChild(bdg);
        }
        chip.addEventListener('click', () => {
            if (hasOverlay) {
                const desc = (Array.isArray(effShapes) && effShapes.length > 0 ? (effShapes.length + ' cutout shape(s)') : ('Region ' + imgStudioFormatRegionTag(effRegion)));
                imgStudioOpenRefPreviewModal(refId + (r.name ? (' · ' + r.name) : ''), r.dataUrl, effRegion, effShapes, desc);
            }
        });
        const rm = document.createElement('button');
        rm.type = 'button';
        rm.className = 'img-studio-ai-ref-rm';
        rm.textContent = '×';
        rm.title = 'Remove reference';
        rm.addEventListener('click', (ev) => {
            ev.stopPropagation();
            state.imgStudioExtraRefs = state.imgStudioExtraRefs.filter((x) => x.id !== r.id);
            imgStudioRenderAiEditRefs();
            if (typeof imgStudioRenderCnUnits === 'function')
                imgStudioRenderCnUnits();
        });
        chip.appendChild(rm);
        listEl.appendChild(chip);
    });
}
export function imgStudioAddExtraRefFiles(fileList) {
    const files = Array.from(fileList || []);
    const remaining = IMG_STUDIO_MAX_EXTRA_REFS - state.imgStudioExtraRefs.length;
    if (remaining <= 0) {
        imgStudioSetStatus('max ' + IMG_STUDIO_MAX_EXTRA_REFS + ' reference images reached', undefined, true);
        return;
    }
    const batch = files.slice(0, remaining);
    if (files.length > remaining)
        imgStudioSetStatus('attached first ' + remaining + ' reference(s) (max ' + IMG_STUDIO_MAX_EXTRA_REFS + ')', undefined, false);
    batch.forEach((f) => {
        imgStudioReadImageFileAsDataUrl(f, (dataUrl) => {
            if (state.imgStudioExtraRefs.length >= IMG_STUDIO_MAX_EXTRA_REFS)
                return;
            state.imgStudioExtraRefs.push({
                id: state.imgStudioNextExtraRefId++,
                name: String(f.name || ('Ref ' + state.imgStudioNextExtraRefId)),
                dataUrl: dataUrl,
            });
            imgStudioRenderAiEditRefs();
            if (typeof imgStudioRenderCnUnits === 'function')
                imgStudioRenderCnUnits();
        });
    });
}
export function imgStudioAiEditChatHistoryPayload(turns) {
    const src = Array.isArray(turns) ? turns : [];
    return src.slice(-32)
        .filter((t) => t && (t.role === 'user' || t.role === 'assistant') && typeof t.text === 'string' && t.text.trim())
        .map((t) => ({ role: t.role, text: t.text.trim() }));
}
export function imgStudioRenderAiEditChat() {
    const logEl = document.getElementById('img_ai_edit_chat_log');
    if (logEl) {
        logEl.innerHTML = '';
        state.imgStudioAiEditChat.turns.forEach((t) => {
            if (!t || !t.text)
                return;
            const role = t.role === 'user' ? 'user' : 'assistant';
            const msg = document.createElement('div');
            msg.className = 'img-studio-ai-chat-msg ' + role;
            const head = document.createElement('div');
            head.className = 'img-studio-ai-chat-head';
            const who = document.createElement('span');
            who.textContent = role === 'user' ? 'You' : 'AI Edit';
            head.appendChild(who);
            if (t.meta) {
                const meta = document.createElement('span');
                meta.textContent = String(t.meta);
                head.appendChild(meta);
            }
            const body = document.createElement('div');
            body.className = 'img-studio-ai-chat-body';
            body.textContent = String(t.text);
            msg.appendChild(head);
            msg.appendChild(body);
            logEl.appendChild(msg);
        });
        logEl.scrollTop = logEl.scrollHeight;
    }
    const badge = document.getElementById('img_ai_edit_round_badge');
    const resetBtn = document.getElementById('img_ai_edit_chat_reset_btn');
    const restoreOrigBtn = document.getElementById('img_ai_edit_restore_orig_btn');
    const runBtn = document.getElementById('img_ai_edit_run_btn');
    if (badge) {
        if (state.imgStudioAiEditChat.active && state.imgStudioAiEditChat.round > 0) {
            badge.textContent = 'Round ' + state.imgStudioAiEditChat.round;
            badge.style.display = 'inline-flex';
        }
        else {
            badge.textContent = '';
            badge.style.display = 'none';
        }
    }
    const savedRefsNow = Array.isArray(state.imgStudioAiEditChat.namedRefs)
        ? state.imgStudioAiEditChat.namedRefs.filter((nr) => nr && !nr.userAttached)
        : [];
    const aiLayersNow = Array.isArray(state.imgStudioLayers)
        ? state.imgStudioLayers.filter((l) => l && l.aiGenerated)
        : [];
    if (restoreOrigBtn) {
        restoreOrigBtn.style.display = imgStudioGetOriginalSourceUri() ? 'inline-flex' : 'none';
    }
    if (resetBtn) {
        const hasAnyAiState = state.imgStudioAiEditChat.active
            || state.imgStudioAiEditChat.turns.length > 0
            || (Array.isArray(state.imgStudioAiEditChat.workflowPlan) && state.imgStudioAiEditChat.workflowPlan.length > 0)
            || savedRefsNow.length > 0
            || state.imgStudioAutoMaskApplied
            || aiLayersNow.length > 0;
        resetBtn.style.display = hasAnyAiState ? 'inline-flex' : 'none';
    }
    if (runBtn) {
        if (state.imgStudioAiEditChat.pendingPlan)
            runBtn.textContent = 'Run Planned Workflow';
        else if (state.imgStudioAiEditChat.active && state.imgStudioAiEditChat.latestOutputUri)
            runBtn.textContent = 'Send Follow-up';
        else
            runBtn.textContent = 'AI Edit';
    }
}
export function imgStudioResetAiEditChat() {
    state.imgStudioAiEditChat = {
        active: false,
        round: 0,
        originalInstruction: '',
        originalPrompt: '',
        originalSourceUri: '',
        originalSourceManualRev: 0,
        latestOutputUri: '',
        composedPreviewUri: '',
        lastComposeMeta: null,
        iterations: [],
        namedRefs: [],
        workflowPlan: [],
        currentStepIndex: 0,
        pendingPlan: null,
        turns: [],
    };
    imgStudioResetUserEditedFlags();
    imgStudioSyncExtraNamedRefs();
    imgStudioRenderWorkflowPlan();
    imgStudioRenderAiEditRefs();
    imgStudioRenderAiEditChat();
    if (typeof imgStudioRenderCnUnits === 'function')
        imgStudioRenderCnUnits();
}
