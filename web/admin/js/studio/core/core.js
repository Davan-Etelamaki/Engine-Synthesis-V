import { state } from '../../store/state.js';
import { imgStudioCanvasHasContent } from './controlnet.js';
import { imgStudioFormatBytes, imgStudioInsertEmbeddingTrigger, imgStudioSafeFmt } from './payload-history.js';
import { imgStudioScheduleTokenCount, imgStudioUpdateTiledBadge, imgStudioUpdateWildcardPreview } from '../pro/pro-pose-recipes.js';
import { esvPortalOverlay } from '../../tabs/overview.js';

// ---------- stateless Image Studio ----------
export const IMG_STUDIO_MAX_UNDO = 25;
export const IMG_STUDIO_MAX_UNDO_BYTES = 128 * 1024 * 1024;
export function imgStudioPcToolCursor(tool) {
    if (tool === 'pc_clone' || tool === 'pc_heal')
        return 'copy';
    if (tool === 'pc_text')
        return 'text';
    if (tool === 'pc_perspective' || tool === 'pc_liquify' || tool === 'pc_transform')
        return 'move';
    if (tool && tool !== 'mask')
        return 'crosshair';
    return '';
}
export function imgStudioSyncCanvasCursor() {
    const canvas = document.getElementById('img_canvas');
    if (!canvas)
        return;
    if (typeof state.imgStudioPanning !== 'undefined' && state.imgStudioPanning)
        canvas.style.cursor = 'grabbing';
    else if (typeof state.imgStudioSpaceHeld !== 'undefined' && state.imgStudioSpaceHeld)
        canvas.style.cursor = 'grab';
    else
        canvas.style.cursor = imgStudioPcToolCursor(state.imgStudioPcTool);
}
export function imgStudioRenderSelectionOverlay(previewFn) {
    const shapeOverlay = document.getElementById('img_shape_overlay');
    if (!shapeOverlay)
        return;
    const sCtx = shapeOverlay.getContext('2d');
    if (!sCtx)
        return;
    const ow = shapeOverlay.width || 512;
    const oh = shapeOverlay.height || 512;
    sCtx.clearRect(0, 0, ow, oh);
    const sel = state.imgStudioSelection;
    if (sel && sel.active) {
        if (sel.maskB64) {
            const wantSrc = sel.maskB64.startsWith('data:') ? sel.maskB64 : ('data:image/png;base64,' + sel.maskB64);
            if (state.imgStudioPcSelImg && state.imgStudioPcSelImgSrc === wantSrc && state.imgStudioPcSelImg.complete && state.imgStudioPcSelImg.naturalWidth > 0) {
                sCtx.save();
                sCtx.globalAlpha = 0.24;
                sCtx.drawImage(state.imgStudioPcSelImg, 0, 0, ow, oh);
                sCtx.restore();
            }
            else if (typeof Image !== 'undefined' && state.imgStudioPcSelImgSrc !== wantSrc) {
                state.imgStudioPcSelImgSrc = wantSrc;
                const im = new Image();
                im.onload = () => {
                    if (state.imgStudioPcSelImgSrc === wantSrc) {
                        state.imgStudioPcSelImg = im;
                        imgStudioRenderSelectionOverlay();
                    }
                };
                im.src = wantSrc;
            }
        }
        if (Array.isArray(sel.bbox) && sel.bbox.length === 4) {
            const bx = Number(sel.bbox[0] || 0);
            const by = Number(sel.bbox[1] || 0);
            const bw = Number(sel.bbox[2] || 0);
            const bh = Number(sel.bbox[3] || 0);
            const isNorm = bx <= 1 && by <= 1 && bw <= 1 && bh <= 1;
            const x = isNorm ? bx * ow : bx;
            const y = isNorm ? by * oh : by;
            const w = Math.max(1, isNorm ? bw * ow : bw);
            const h = Math.max(1, isNorm ? bh * oh : bh);
            sCtx.save();
            sCtx.strokeStyle = 'rgba(56, 189, 248, 0.95)';
            sCtx.lineWidth = Math.max(1.5, Math.min(ow, oh) / 360);
            if (typeof sCtx.setLineDash === 'function')
                sCtx.setLineDash([6, 4]);
            sCtx.strokeRect(x, y, w, h);
            sCtx.restore();
        }
    }
    if (typeof previewFn === 'function')
        previewFn(sCtx, ow, oh);
}
export const IMG_STUDIO_MAX_GALLERY = 24;
export const IMG_STUDIO_ASSIST_MAX_B64_BYTES = 6 * 1024 * 1024;
export const IMG_STUDIO_ALLOWED_MIMES = ['image/png', 'image/jpeg', 'image/webp', 'image/bmp', 'image/x-ms-bmp'];
export const IMG_STUDIO_PREPROC_LABELS = {
    xdog: 'XDoG (Sketch Contours)',
};
export const IMG_STUDIO_CHILD_ADJS = [
    { key: 'exposure', label: 'Exposure', min: -2, max: 2, step: 0.05, def: 0 },
    { key: 'levels', label: 'Levels', min: -1, max: 1, step: 0.05, def: 0 },
    { key: 'clarity', label: 'Clarity', min: -1, max: 1, step: 0.05, def: 0 },
    { key: 'dehaze', label: 'Dehaze', min: -1, max: 1, step: 0.05, def: 0 },
    { key: 'grain', label: 'Grain', min: 0, max: 1, step: 0.05, def: 0 },
];
export function imgStudioPreprocDisplayLabel(pName) {
    const k = String(pName || '').trim().toLowerCase();
    return IMG_STUDIO_PREPROC_LABELS[k] || String(pName || '');
}
export const IMG_STUDIO_NEURAL_PREPROCS = ['depth', 'normal', 'openpose', 'seg'];
export const IMG_STUDIO_MAX_SNAPSHOTS = 12;
export const IMG_STUDIO_MAX_SNAPSHOT_BYTES = 160 * 1024 * 1024;
export const imgStudioActiveAbortControllers = new Set();
export function imgStudioBeginAbortableOp() {
    if (typeof AbortController === 'undefined')
        return null;
    const ac = new AbortController();
    imgStudioActiveAbortControllers.add(ac);
    return ac;
}
export function imgStudioEndAbortableOp(ac) {
    if (ac)
        imgStudioActiveAbortControllers.delete(ac);
}
export function imgStudioAbortActiveOps() {
    imgStudioActiveAbortControllers.forEach((ac) => {
        try { ac.abort(); } catch (_e) { }
    });
    imgStudioActiveAbortControllers.clear();
    if (state.imgStudioAiEditAbortController) {
        try { state.imgStudioAiEditAbortController.abort(); } catch (_e) { }
    }
}
let imgStudioModalPrevFocus = null;
export function imgStudioResetUserEditedFlags() {
    state.imgStudioUserEditedStrength = false;
    state.imgStudioUserEditedFeather = false;
    state.imgStudioUserEditedDims = false;
    state.imgStudioUserEditedSteps = false;
    state.imgStudioUserEditedCfg = false;
    state.imgStudioUserEditedSampler = false;
    state.imgStudioUserEditedScheduler = false;
    state.imgStudioUserEditedNegPrompt = false;
    state.imgStudioUserEditedClipSkip = false;
    state.imgStudioUserEditedGuidanceMode = false;
}
// Wave C Pro Studio state
export const IMG_STUDIO_RECIPES_KEY = 'esv_studio_recipes_v1';
export const IMG_STUDIO_IDB_NAME = 'esv_studio_gallery_v1';
export const IMG_STUDIO_IDB_STORE = 'entries';
export const IMG_STUDIO_ZONE_COLORS = ['#38bdf8', '#f59e0b', '#10b981', '#a78bfa', '#f43f5e', '#2dd4bf'];
export const IMG_STUDIO_AC_TAGS = [
    { val: '85mm lens', cat: 'lens' },
    { val: '35mm film grain', cat: 'lens' },
    { val: '50mm prime', cat: 'lens' },
    { val: 'wide angle lens', cat: 'lens' },
    { val: 'macro lens', cat: 'lens' },
    { val: 'shallow depth of field', cat: 'camera' },
    { val: 'low angle shot', cat: 'camera' },
    { val: 'overhead flat lay', cat: 'camera' },
    { val: 'dutch angle', cat: 'camera' },
    { val: 'golden hour lighting', cat: 'light' },
    { val: 'rim lighting', cat: 'light' },
    { val: 'volumetric light', cat: 'light' },
    { val: 'soft diffused studio light', cat: 'light' },
    { val: 'dramatic chiaroscuro', cat: 'light' },
    { val: 'neon backlight', cat: 'light' },
    { val: 'high contrast monochrome', cat: 'style' },
    { val: 'sharp focus', cat: 'detail' },
    { val: 'intricate fine texture', cat: 'detail' },
    { val: 'balanced rule of thirds', cat: 'comp' },
    { val: 'cinematic color grading', cat: 'color' },
];
let imgStudioIdbHandle = null;
export function imgStudioRecommendedPreset(modelName, arch) {
    const nameL = String(modelName || '').toLowerCase();
    let archL = String(arch || '').trim().toLowerCase();
    const hasKw = (kws) => kws.some((k) => nameL.includes(k));
    if (!archL || archL === 'unknown') {
        if (hasKw(['sdxl']))
            archL = 'sdxl';
        else if (hasKw(['sd15', 'sd1.5', 'sd-1.5', 'sd_15']))
            archL = 'sd15';
        else if (hasKw(['sd35', 'sd3.5', 'sd-3.5', 'sd_35']))
            archL = 'sd35';
        else if (hasKw(['flux3', 'klein']))
            archL = 'flux3_klein';
        else if (hasKw(['flux']))
            archL = 'flux1';
        else if (hasKw(['qwen_image_v1', 'qwen-image-v1']))
            archL = 'qwen_image_v1';
        else if (hasKw(['qwen']))
            archL = 'qwen_image_21';
    }
    if (archL === 'qwen_image_21' || archL === 'qwen_image_v1') {
        if (hasKw(['turbo', 'lightning']))
            return { width: 1024, height: 1024, steps: 8, cfg: 1.0, sampler: 'euler', scheduler: 'flow_match_turbo' };
        return { width: 1024, height: 1024, steps: 28, cfg: 4.0, sampler: 'euler', scheduler: 'flow_match' };
    }
    if (archL === 'sd15') {
        if (hasKw(['hyper', 'lightning', 'turbo', 'lcm']))
            return { width: 512, height: 512, steps: 8, cfg: 2.0, sampler: 'dpmpp_2m', scheduler: 'karras' };
        return { width: 512, height: 512, steps: 20, cfg: 7.0, sampler: 'dpmpp_2m', scheduler: 'karras' };
    }
    if (archL === 'sdxl') {
        if (hasKw(['lightning', 'turbo', 'hyper', 'lcm']))
            return { width: 1024, height: 1024, steps: 6, cfg: 2.0, sampler: 'dpmpp_2m', scheduler: 'karras' };
        return { width: 1024, height: 1024, steps: 25, cfg: 7.0, sampler: 'dpmpp_2m', scheduler: 'karras' };
    }
    if (archL === 'flux1') {
        if (hasKw(['schnell', 'turbo']))
            return { width: 1024, height: 1024, steps: 4, cfg: 1.0, sampler: 'euler', scheduler: 'flow_match' };
        return { width: 1024, height: 1024, steps: 20, cfg: 3.5, sampler: 'euler', scheduler: 'flow_match' };
    }
    if (archL === 'flux3_klein') {
        return { width: 1024, height: 1024, steps: 4, cfg: 1.0, sampler: 'euler', scheduler: 'flow_map_klein' };
    }
    if (archL === 'sd35') {
        if (hasKw(['turbo']))
            return { width: 1024, height: 1024, steps: 4, cfg: 1.0, sampler: 'euler', scheduler: 'flow_match' };
        return { width: 1024, height: 1024, steps: 28, cfg: 4.5, sampler: 'euler', scheduler: 'flow_match' };
    }
    return { width: 1024, height: 1024, steps: 8, cfg: 1.0, sampler: 'euler', scheduler: 'flow_match_turbo' };
}
export function imgStudioNormArch(raw, nameFallback) {
    const a = String(raw || '').trim().toLowerCase();
    if (a && a !== 'unknown') {
        if (a === 'sd15' || a === 'sd1.5' || a === 'sd-1.5' || a === 'sd_15')
            return 'sd15';
        if (a === 'sdxl')
            return 'sdxl';
        if (a === 'qwen_image_21' || a === 'qwen21' || a === 'qwen_21' || a === 'qwen2.1')
            return 'qwen_image_21';
        if (a === 'qwen_image_v1' || a === 'qwenv1' || a === 'qwen_v1')
            return 'qwen_image_v1';
        if (a === 'flux3_klein' || a === 'flux3' || a === 'klein')
            return 'flux3_klein';
        if (a === 'flux1' || a === 'flux')
            return 'flux1';
        if (a === 'sd35' || a === 'sd3.5' || a === 'sd-3.5' || a === 'sd_35')
            return 'sd35';
        return a;
    }
    const n = String(nameFallback || '').toLowerCase();
    if (!n)
        return 'unknown';
    if (n.includes('sdxl'))
        return 'sdxl';
    if (n.includes('sd15') || n.includes('sd1.5') || n.includes('sd-1.5') || n.includes('sd_15'))
        return 'sd15';
    if (n.includes('sd35') || n.includes('sd3.5') || n.includes('sd-3.5') || n.includes('sd_35'))
        return 'sd35';
    if (n.includes('flux3') || n.includes('klein'))
        return 'flux3_klein';
    if (n.includes('flux'))
        return 'flux1';
    if (n.includes('qwen_image_v1') || n.includes('qwen-image-v1'))
        return 'qwen_image_v1';
    if (n.includes('qwen'))
        return 'qwen_image_21';
    return 'unknown';
}
export function imgStudioArchLabel(raw, nameFallback) {
    const k = imgStudioNormArch(raw, nameFallback);
    if (k === 'sd15')
        return 'SD 1.5';
    if (k === 'sdxl')
        return 'SDXL';
    if (k === 'qwen_image_21')
        return 'Qwen 2.1';
    if (k === 'qwen_image_v1')
        return 'Qwen v1';
    if (k === 'flux1')
        return 'FLUX 1';
    if (k === 'flux3_klein')
        return 'FLUX 3';
    if (k === 'sd35')
        return 'SD 3.5';
    return k && k !== 'unknown' ? k : 'Unknown';
}
export function imgStudioMkArchPill(arch, nameFallback) {
    const norm = imgStudioNormArch(arch, nameFallback);
    const span = document.createElement('span');
    span.className = 'img-studio-arch arch-' + norm.replace(/[^a-z0-9_]/g, '');
    span.textContent = imgStudioArchLabel(arch, nameFallback);
    return span;
}
export function imgStudioSnapToStride(val, stride) {
    const s = Math.max(1, imgStudioIntOr(stride, 16));
    const snapped = Math.round(val / s) * s;
    return Math.min(4096, Math.max(64, snapped));
}
export function imgStudioRecommendedForModel(modelName, arch) {
    const allModels = (state.imgStudioAssets && state.imgStudioAssets.models) ? state.imgStudioAssets.models : [];
    const found = allModels.find((m) => m.name === modelName) || null;
    const rawArch = arch || (found && found.arch) || '';
    const normArch = imgStudioNormArch(rawArch, modelName);
    const fb = imgStudioRecommendedPreset(modelName, rawArch || normArch);
    const srv = (found && found.recommended && typeof found.recommended === 'object') ? found.recommended : null;
    const isSd15 = normArch === 'sd15';
    const isSdxl = normArch === 'sdxl';
    const isFlux3 = normArch === 'flux3_klein';
    const defaultScheds = isSd15 || isSdxl
        ? ['karras', 'ddim']
        : isFlux3
            ? ['flow_map_klein', 'flow_match']
            : ['flow_match', 'flow_match_turbo'];
    const basePx = (srv && imgStudioIntOr(srv.native_base_px, 0) > 0)
        ? imgStudioIntOr(srv.native_base_px, 1024)
        : (isSd15 ? 512 : 1024);
    const maxRecPx = (srv && imgStudioIntOr(srv.max_recommended_px, 0) > 0)
        ? imgStudioIntOr(srv.max_recommended_px, basePx)
        : (isSd15 ? 768 : 1536);
    const stridePx = (srv && imgStudioIntOr(srv.stride_px, 0) > 0)
        ? imgStudioIntOr(srv.stride_px, 16)
        : ((isSd15 || isSdxl) ? 64 : 16);
    const validScheds = (srv && Array.isArray(srv.valid_schedulers) && srv.valid_schedulers.length > 0)
        ? srv.valid_schedulers.map((x) => String(x))
        : defaultScheds;
    const cfgVal = (srv && srv.cfg_scale !== undefined && srv.cfg_scale !== null)
        ? imgStudioNumOr(srv.cfg_scale, fb.cfg)
        : fb.cfg;
    return {
        width: (srv && imgStudioIntOr(srv.width, 0) > 0) ? imgStudioIntOr(srv.width, fb.width) : fb.width,
        height: (srv && imgStudioIntOr(srv.height, 0) > 0) ? imgStudioIntOr(srv.height, fb.height) : fb.height,
        steps: (srv && imgStudioIntOr(srv.steps, 0) > 0) ? imgStudioIntOr(srv.steps, fb.steps) : fb.steps,
        cfg_scale: cfgVal,
        cfg: cfgVal,
        sampler: (srv && srv.sampler) ? String(srv.sampler) : fb.sampler,
        scheduler: (srv && srv.scheduler) ? String(srv.scheduler) : fb.scheduler,
        is_distilled: (srv && srv.is_distilled !== undefined) ? !!srv.is_distilled : (cfgVal <= 2.0),
        native_base_px: basePx,
        max_recommended_px: maxRecPx,
        stride_px: stridePx,
        valid_schedulers: validScheds,
        supports_clip_skip: (srv && srv.supports_clip_skip !== undefined) ? !!srv.supports_clip_skip : (isSd15 || isSdxl),
    };
}
export function imgStudioBaseResForArch(arch) {
    const info = imgStudioActiveModelInfo();
    if (!arch || imgStudioNormArch(arch) === info.arch) {
        return imgStudioRecommendedForModel(info.name, info.rawArch || info.arch).native_base_px;
    }
    return imgStudioNormArch(arch) === 'sd15' ? 512 : 1024;
}
export function imgStudioArDims(ar, arch) {
    const is512 = imgStudioBaseResForArch(arch) <= 512;
    const table512 = {
        '1:1': [512, 512],
        '4:3': [640, 480],
        '3:4': [480, 640],
        '16:9': [704, 384],
        '9:16': [384, 704],
    };
    const table1024 = {
        '1:1': [1024, 1024],
        '4:3': [1152, 864],
        '3:4': [864, 1152],
        '16:9': [1344, 768],
        '9:16': [768, 1344],
    };
    const pair = (is512 ? table512 : table1024)[ar] || (is512 ? [512, 512] : [1024, 1024]);
    return { width: pair[0], height: pair[1] };
}
export function imgStudioActiveModelInfo() {
    const modelSel = document.getElementById('img_model');
    const selectedName = modelSel ? modelSel.value : '';
    const allModels = (state.imgStudioAssets && state.imgStudioAssets.models) ? state.imgStudioAssets.models : [];
    const found = allModels.find((m) => m.name === selectedName) || null;
    const selOpt = modelSel && modelSel.selectedOptions && modelSel.selectedOptions[0];
    const rawArch = (found && found.arch) || (selOpt && selOpt.dataset && selOpt.dataset.arch) || (selectedName === state.imgStudioAssets.active_model ? state.imgStudioAssets.active_arch : '') || '';
    const normArch = imgStudioNormArch(rawArch, selectedName);
    return {
        name: selectedName,
        rawArch: rawArch,
        arch: normArch,
        loaded: found ? !!found.loaded : (selectedName && selectedName === state.imgStudioAssets.active_model),
        supports_rgba: found ? !!found.supports_rgba : false,
        recommended: found && found.recommended ? found.recommended : null,
    };
}
export function imgStudioIsAllowedMime(raw) {
    const m = String(raw || '').trim().toLowerCase();
    return IMG_STUDIO_ALLOWED_MIMES.includes(m);
}
export function imgStudioSafeDataUrl(raw) {
    const s = String(raw || '').trim();
    if (!s)
        return '';
    const m = /^data:(image\/(?:png|jpeg|webp|bmp|x-ms-bmp));base64,/i.exec(s);
    if (m)
        return s;
    if (s.startsWith('data:'))
        return '';
    return 'data:image/png;base64,' + s;
}
export function imgStudioMimeToExt(mime, fallbackFmt) {
    const m = String(mime || '').trim().toLowerCase();
    if (m === 'image/jpeg')
        return 'jpg';
    if (m === 'image/webp')
        return 'webp';
    if (m === 'image/bmp' || m === 'image/x-ms-bmp')
        return 'bmp';
    if (m === 'image/png')
        return 'png';
    return imgStudioSafeFmt(fallbackFmt);
}
export function imgStudioChunkSizeForArch(arch) {
    const a = String(arch || '').trim().toLowerCase();
    return ['flux1', 'flux2', 'flux3_klein', 'sd35', 'qwen_image_21', 'qwen_image_v1'].includes(a) ? 512 : 75;
}
export function imgStudioRefreshPromptMeta() {
    imgStudioUpdateWildcardPreview();
    imgStudioScheduleTokenCount();
}
export function imgStudioPostprocPayload(imageB64) {
    return {
        image_b64: imageB64,
        resampler: (document.getElementById('img_pp_resampler') || {}).value || 'lanczos3',
        scale: imgStudioNumOr((document.getElementById('img_pp_scale') || {}).value, 1),
        auto_levels: !!(document.getElementById('img_pp_auto_levels') || {}).checked,
        gamma: imgStudioNumOr((document.getElementById('img_pp_gamma') || {}).value, 1.0),
        sharpen_amount: imgStudioNumOr((document.getElementById('img_pp_sharpen') || {}).value, 0),
        cutout_bg: !!(document.getElementById('img_pp_cutout') || {}).checked,
    };
}
export async function imgStudioPrepareAssistImageB64(dataUrl) {
    const s = String(dataUrl || '');
    if (!s || s.length <= IMG_STUDIO_ASSIST_MAX_B64_BYTES)
        return s;
    const im = new Image();
    await new Promise((res, rej) => { im.onload = res; im.onerror = () => rej(new Error('failed to decode image for downscale')); im.src = s; });
    const iw = im.naturalWidth || im.width || 512;
    const ih = im.naturalHeight || im.height || 512;
    let maxSide = Math.min(1536, Math.max(iw, ih));
    let quality = 0.88;
    for (let attempt = 0; attempt < 5; attempt++) {
        const sc = Math.min(1, maxSide / Math.max(iw, ih));
        const cw = Math.max(64, Math.round(iw * sc));
        const ch = Math.max(64, Math.round(ih * sc));
        const c = document.createElement('canvas');
        c.width = cw;
        c.height = ch;
        const cx = c.getContext('2d');
        if (!cx)
            throw new Error('canvas context unavailable for downscale');
        cx.fillStyle = '#ffffff';
        cx.fillRect(0, 0, cw, ch);
        cx.drawImage(im, 0, 0, cw, ch);
        const out = c.toDataURL('image/jpeg', quality);
        if (out.length <= IMG_STUDIO_ASSIST_MAX_B64_BYTES)
            return out;
        maxSide = Math.max(512, Math.round(maxSide * 0.78));
        quality = Math.max(0.6, quality - 0.08);
    }
    throw new Error('image exceeds 6 MiB Prompt Assist limit after downscaling');
}
export function imgStudioModalFocusable(modal) {
    if (!modal)
        return [];
    return Array.from(modal.querySelectorAll('button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])')).filter((el) => el.offsetParent !== null);
}
export function imgStudioOpenModal(modal, openClass, focusEl, closeFn) {
    if (!modal)
        return;
    esvPortalOverlay(modal);
    if (!state.imgStudioActiveModal)
        imgStudioModalPrevFocus = document.activeElement;
    state.imgStudioActiveModal = modal;
    state.imgStudioActiveModalClose = typeof closeFn === 'function' ? closeFn : null;
    modal.classList.add(openClass);
    const target = focusEl || imgStudioModalFocusable(modal)[0];
    if (target && typeof target.focus === 'function')
        target.focus();
}
export function imgStudioCloseModal(modal, openClass) {
    if (!modal)
        return;
    const wasOpen = modal.classList.contains(openClass);
    modal.classList.remove(openClass);
    if (state.imgStudioActiveModal === modal) {
        state.imgStudioActiveModal = null;
        state.imgStudioActiveModalClose = null;
    }
    if (wasOpen && imgStudioModalPrevFocus && typeof imgStudioModalPrevFocus.focus === 'function') {
        const prev = imgStudioModalPrevFocus;
        imgStudioModalPrevFocus = null;
        try { prev.focus(); } catch (_e) { }
    }
}
export function imgStudioMaskHasContent() {
    if (!state.imgStudioMaskDirty)
        return state.imgStudioMaskHasContentCache;
    state.imgStudioMaskDirty = false;
    const baseMaskLayer = state.imgStudioLayers.find((l) => l.isBaseMask);
    const checkBuf = (buf) => {
        if (!buf)
            return false;
        const c = buf.getContext('2d');
        if (!c)
            return false;
        const data = c.getImageData(0, 0, buf.width, buf.height).data;
        for (let i = 3; i < data.length; i += 4) {
            if (data[i] > 8)
                return true;
        }
        return false;
    };
    let found = !!(state.imgStudioMaskBuf && state.imgStudioMaskCtx && (!baseMaskLayer || baseMaskLayer.visible) && checkBuf(state.imgStudioMaskBuf));
    if (!found) {
        for (const l of state.imgStudioLayers) {
            if (!l.isBaseMask && l.type === 'mask' && l.visible && l.canvas && checkBuf(l.canvas)) {
                found = true;
                break;
            }
        }
    }
    if (!found && state.imgStudioSelection && state.imgStudioSelection.active && state.imgStudioSelection.maskB64) {
        found = true;
    }
    state.imgStudioMaskHasContentCache = found;
    return found;
}
export function imgStudioHasManualMask() {
    const baseMaskLayer = state.imgStudioLayers.find((l) => l.isBaseMask);
    const checkBuf = (buf) => {
        if (!buf)
            return false;
        const c = buf.getContext('2d');
        if (!c)
            return false;
        const data = c.getImageData(0, 0, buf.width, buf.height).data;
        for (let i = 3; i < data.length; i += 4) {
            if (data[i] > 8)
                return true;
        }
        return false;
    };
    if (!state.imgStudioAutoMaskApplied && state.imgStudioMaskBuf && state.imgStudioMaskCtx && (!baseMaskLayer || baseMaskLayer.visible) && checkBuf(state.imgStudioMaskBuf))
        return true;
    for (const l of state.imgStudioLayers) {
        if (!l.isBaseMask && l.type === 'mask' && l.visible && l.canvas && checkBuf(l.canvas))
            return true;
    }
    if (!state.imgStudioAutoSelectionApplied && state.imgStudioSelection && state.imgStudioSelection.active && state.imgStudioSelection.maskB64)
        return true;
    return false;
}
export function imgStudioMaskTouchesEdge() {
    if (state.imgStudioOutpaintApplied)
        return true;
    if (!state.imgStudioMaskBuf || !state.imgStudioMaskCtx)
        return false;
    const w = state.imgStudioMaskBuf.width;
    const h = state.imgStudioMaskBuf.height;
    if (w <= 0 || h <= 0)
        return false;
    try {
        const d = state.imgStudioMaskCtx.getImageData(0, 0, w, h).data;
        const isOn = (x, y) => {
            const idx = (y * w + x) * 4;
            return d[idx + 3] > 16 && (d[idx] > 16 || d[idx + 1] > 16 || d[idx + 2] > 16);
        };
        const stepX = Math.max(1, Math.floor(w / 128));
        const stepY = Math.max(1, Math.floor(h / 128));
        for (let x = 0; x < w; x += stepX) {
            if (isOn(x, 0) || isOn(x, h - 1))
                return true;
        }
        for (let y = 0; y < h; y += stepY) {
            if (isOn(0, y) || isOn(w - 1, y))
                return true;
        }
    }
    catch (_e) { }
    return false;
}
export function imgStudioRecommendInpaintMode() {
    if (!imgStudioMaskHasContent())
        return { mode: '', fill: 'original', cls: '' };
    if (state.imgStudioOutpaintApplied || imgStudioMaskTouchesEdge())
        return { mode: 'Expand', fill: 'fill_blur', cls: 'is-expand' };
    const stEl = document.getElementById('img_edit_strength');
    const strength = imgStudioNumOr(stEl ? stEl.value : '0.75', 0.75);
    if (strength < 0.75)
        return { mode: 'Refine', fill: 'original', cls: 'is-refine' };
    return { mode: 'Fill', fill: 'fill_blur', cls: 'is-fill' };
}
export function imgStudioResolveInpaintFill(rawFill) {
    const f = String(rawFill || 'original').trim().toLowerCase();
    if (f === 'auto')
        return imgStudioRecommendInpaintMode().fill;
    return rawFill || 'original';
}
export function imgStudioUpdateInpaintModeBadge() {
    const badge = document.getElementById('img_inpaint_mode_badge');
    if (!badge)
        return;
    const rec = imgStudioRecommendInpaintMode();
    badge.classList.remove('active', 'is-expand', 'is-refine', 'is-fill');
    if (!rec.mode) {
        badge.textContent = '';
        return;
    }
    badge.textContent = rec.mode;
    badge.classList.add('active', rec.cls);
}
export function imgStudioUpdateMaskBadge() {
    const b = document.getElementById('img_mask_state_badge');
    if (!b)
        return;
    const has = imgStudioMaskHasContent();
    b.textContent = has ? (state.imgStudioOutpaintApplied ? 'outpaint' : 'masked') : 'empty';
    b.classList.toggle('active', has);
    imgStudioUpdateInpaintModeBadge();
}
export function imgStudioGcd(a, b) {
    let x = Math.abs(Math.round(a));
    let y = Math.abs(Math.round(b));
    while (y) {
        const t = y;
        y = x % y;
        x = t;
    }
    return x || 1;
}
export function imgStudioFormatAspect(w, h) {
    if (w <= 0 || h <= 0)
        return '—';
    const g = imgStudioGcd(w, h);
    const rw = Math.round(w / g);
    const rh = Math.round(h / g);
    if (rw <= 21 && rh <= 21)
        return rw + ':' + rh;
    return (w / h).toFixed(2) + ':1';
}
export function imgStudioUpdateStageTargetRes() {
    const el = document.getElementById('img_stage_target_res');
    if (!el)
        return;
    const wEl = document.getElementById('img_width');
    const hEl = document.getElementById('img_height');
    const scEl = document.getElementById('img_stage_scale');
    const w = wEl ? imgStudioIntOr(wEl.value, 1024) : 1024;
    const h = hEl ? imgStudioIntOr(hEl.value, 1024) : 1024;
    const sc = scEl ? imgStudioNumOr(scEl.value, 1.5) : 1.5;
    const info = imgStudioActiveModelInfo();
    const rec = imgStudioRecommendedForModel(info.name, info.rawArch || info.arch);
    const tw = imgStudioSnapToStride(w * sc, rec.stride_px);
    const th = imgStudioSnapToStride(h * sc, rec.stride_px);
    el.textContent = w + '×' + h + ' → ' + tw + '×' + th + ' (' + sc.toFixed(2).replace(/\.00$/, '') + '×)';
}
export function imgStudioUpdateDimsAndTips() {
    const info = imgStudioActiveModelInfo();
    const rec = imgStudioRecommendedForModel(info.name, info.rawArch || info.arch);
    const wEl = document.getElementById('img_width');
    const hEl = document.getElementById('img_height');
    const w = wEl ? imgStudioIntOr(wEl.value, rec.width) : rec.width;
    const h = hEl ? imgStudioIntOr(hEl.value, rec.height) : rec.height;
    const chip = document.getElementById('img_dims_info_chip');
    if (chip) {
        const mp = ((w * h) / 1000000).toFixed(2);
        chip.textContent = w + '×' + h + ' · ' + imgStudioFormatAspect(w, h) + ' · ' + mp + ' MP';
    }
    const tip = document.getElementById('img_highres_tip');
    if (tip) {
        if (Math.max(w, h) > rec.max_recommended_px) {
            tip.textContent = 'High-res tip: ' + Math.max(w, h) + 'px exceeds ' + imgStudioArchLabel(info.arch, info.name) + ' recommended max (' + rec.max_recommended_px + 'px). Consider lowering base size and enabling Hires Refine.';
            tip.classList.add('visible');
        }
        else {
            tip.textContent = '';
            tip.classList.remove('visible');
        }
    }
    const cfgEl = document.getElementById('img_cfg');
    const cfg = cfgEl ? imgStudioNumOr(cfgEl.value, 1.0) : 1.0;
    const negPill = document.getElementById('img_neg_inactive_pill');
    const guidPill = document.getElementById('img_guidance_inactive_pill');
    if (negPill)
        negPill.classList.toggle('visible', cfg <= 1.0);
    if (guidPill)
        guidPill.classList.toggle('visible', cfg <= 1.0);
    const negEl = document.getElementById('img_neg_prompt');
    const negField = negEl ? negEl.closest('.img-studio-neg-field') : null;
    if (negField)
        negField.classList.toggle('img-neg-dim', cfg <= 1.0);
    imgStudioUpdateStageTargetRes();
    imgStudioUpdateGenSettingsSummary();
}
export function imgStudioUpdateGenSettingsSummary() {
    const el = document.getElementById('img_gen_settings_summary');
    if (!el)
        return;
    const stepsEl = document.getElementById('img_steps');
    const cfgEl = document.getElementById('img_cfg');
    const samplerEl = document.getElementById('img_sampler');
    const steps = stepsEl ? imgStudioIntOr(stepsEl.value, 8) : 8;
    const cfgRaw = cfgEl ? imgStudioNumOr(cfgEl.value, 1.0) : 1.0;
    const cfgTxt = Number.isInteger(cfgRaw) ? cfgRaw.toFixed(1) : String(cfgRaw);
    let samplerTxt = 'Euler';
    if (samplerEl && samplerEl.selectedOptions && samplerEl.selectedOptions.length > 0) {
        samplerTxt = (samplerEl.selectedOptions[0].textContent || samplerEl.value || 'Euler').trim();
    }
    el.textContent = steps + ' steps · CFG ' + cfgTxt + ' · ' + samplerTxt;
}
export function imgStudioUpdateSchedulerOptions() {
    const sel = document.getElementById('img_scheduler');
    if (!sel)
        return;
    const info = imgStudioActiveModelInfo();
    const rec = imgStudioRecommendedForModel(info.name, info.rawArch || info.arch);
    const valid = rec.valid_schedulers || [];
    Array.from(sel.options).forEach((opt) => {
        const ok = valid.length === 0 || valid.includes(opt.value);
        opt.disabled = !ok;
    });
    if (valid.length > 0 && !valid.includes(sel.value)) {
        sel.value = valid.includes(rec.scheduler) ? rec.scheduler : valid[0];
    }
}
export function imgStudioUpdateCtaLabel() {
    const genBtn = document.getElementById('img_gen_btn');
    if (!genBtn)
        return;
    const enabledCns = state.imgStudioCnUnits.filter((u) => u.enabled && u.model).length;
    const cnSuffix = enabledCns > 0 ? (' + ' + enabledCns + ' ControlNet' + (enabledCns === 1 ? '' : 's')) : '';
    if (state.imgStudioWorkflow === 'img2img') {
        genBtn.textContent = 'Edit Image' + cnSuffix;
    }
    else if (state.imgStudioWorkflow === 'inpaint') {
        if (state.imgStudioOutpaintApplied)
            genBtn.textContent = 'Outpaint Canvas' + cnSuffix;
        else if (imgStudioMaskHasContent())
            genBtn.textContent = 'Inpaint Masked Region' + cnSuffix;
        else
            genBtn.textContent = 'Inpaint / Edit Image' + cnSuffix;
    }
    else {
        genBtn.textContent = 'Generate' + cnSuffix;
    }
}
export function imgStudioSetWorkflow(wf) {
    const allowed = ['txt2img', 'img2img', 'inpaint', 'grid', 'batch', 'pnginfo', 'assets'];
    state.imgStudioWorkflow = allowed.includes(wf) ? wf : 'txt2img';
    const tab = document.getElementById('tab-image');
    if (tab) {
        allowed.forEach((k) => tab.classList.remove('img-wf-' + k));
        tab.classList.add('img-wf-' + state.imgStudioWorkflow);
    }
    document.querySelectorAll('.img-studio-wf-tab').forEach((btn) => {
        const active = btn.getAttribute('data-img-workflow') === state.imgStudioWorkflow;
        btn.classList.toggle('active', active);
        btn.setAttribute('aria-selected', active ? 'true' : 'false');
    });
    const canvasPanel = document.getElementById('img_canvas_panel');
    const toggleBtn = document.getElementById('img_canvas_toggle_btn');
    const canvasCollapsedInTxt = state.imgStudioWorkflow === 'txt2img' && !state.imgStudioCanvasExpandedInTxt2Img && state.imgStudioCnUnits.length === 0;
    if (tab) {
        tab.classList.toggle('img-txt2img-canvas-open', state.imgStudioWorkflow === 'txt2img' && !canvasCollapsedInTxt);
    }
    if (canvasPanel) {
        if (canvasCollapsedInTxt) {
            canvasPanel.classList.add('img-canvas-collapsed');
            if (toggleBtn)
                toggleBtn.textContent = 'Show Canvas';
        }
        else {
            canvasPanel.classList.remove('img-canvas-collapsed');
            if (toggleBtn)
                toggleBtn.textContent = 'Hide Canvas';
        }
    }
    if (state.imgStudioWorkflow === 'inpaint') {
        const modeMask = document.getElementById('img_mode_mask');
        if (modeMask)
            modeMask.click();
    }
    else if (state.imgStudioWorkflow === 'img2img') {
        const modeSketch = document.getElementById('img_mode_sketch');
        if (modeSketch)
            modeSketch.click();
    }
    const genDrawer = document.getElementById('img_drawer_gen_settings');
    if (genDrawer && (state.imgStudioWorkflow === 'img2img' || state.imgStudioWorkflow === 'inpaint')) {
        genDrawer.open = true;
    }
    const isTxt2Img = state.imgStudioWorkflow === 'txt2img';
    const sbChk = document.getElementById('img_soft_blend');
    const sbNote = document.getElementById('img_soft_blend_note');
    if (sbChk) {
        sbChk.disabled = isTxt2Img;
        if (isTxt2Img)
            sbChk.checked = false;
    }
    if (sbNote)
        sbNote.textContent = isTxt2Img ? '(img2img / inpaint only)' : '';
    const tuIds = ['img_tiled_enable', 'img_tiled_scale', 'img_tiled_tile_size', 'img_tiled_overlap', 'img_tiled_denoise'];
    tuIds.forEach((id) => {
        const el = document.getElementById(id);
        if (el) {
            el.disabled = isTxt2Img;
            if (isTxt2Img && id === 'img_tiled_enable')
                el.checked = false;
        }
    });
    const tuNote = document.getElementById('img_tiled_note');
    if (tuNote)
        tuNote.textContent = isTxt2Img ? '(img2img / inpaint only)' : '';
    const editBtn = document.getElementById('img_edit_btn');
    if (editBtn)
        editBtn.style.display = isTxt2Img ? '' : 'none';
    if (typeof imgStudioUpdateTiledBadge === 'function')
        imgStudioUpdateTiledBadge();
    imgStudioUpdateCtaLabel();
}
export function imgStudioSyncArPills() {
    const wEl = document.getElementById('img_width');
    const hEl = document.getElementById('img_height');
    const w = wEl ? imgStudioIntOr(wEl.value, 0) : 0;
    const h = hEl ? imgStudioIntOr(hEl.value, 0) : 0;
    const ratio = (w > 0 && h > 0) ? (w / h) : 0;
    const targets = { '1:1': 1, '4:3': 4 / 3, '3:4': 3 / 4, '16:9': 16 / 9, '9:16': 9 / 16 };
    let matched = '';
    if (ratio > 0) {
        Object.keys(targets).forEach((k) => {
            if (!matched && Math.abs(ratio - targets[k]) < 0.08)
                matched = k;
        });
    }
    document.querySelectorAll('#img_ar_pills [data-ar]').forEach((btn) => {
        if (btn.getAttribute('data-ar') === matched)
            btn.classList.add('active');
        else
            btn.classList.remove('active');
    });
    imgStudioUpdateDimsAndTips();
}
export function imgStudioSyncSliderPair(rangeId, numId, clampRange) {
    const r = document.getElementById(rangeId);
    const n = document.getElementById(numId);
    if (!r || !n)
        return;
    const val = parseFloat(n.value);
    if (!Number.isFinite(val))
        return;
    const min = parseFloat(r.min);
    const max = parseFloat(r.max);
    r.value = String(clampRange ? Math.min(max, Math.max(min, val)) : val);
}
export function imgStudioUpdateTopBarAndCaps() {
    const info = imgStudioActiveModelInfo();
    const rec = imgStudioRecommendedForModel(info.name, info.rawArch || info.arch);
    const archBadge = document.getElementById('img_arch_badge');
    if (archBadge) {
        archBadge.className = 'img-studio-arch arch-' + info.arch.replace(/[^a-z0-9_]/g, '');
        archBadge.textContent = info.name ? imgStudioArchLabel(info.arch, info.name) : 'No Model';
    }
    const baseLabel = document.getElementById('img_ar_base_label');
    if (baseLabel) {
        baseLabel.textContent = rec.native_base_px + 'px base · stride ' + rec.stride_px;
    }
    const presetPill = document.getElementById('img_preset_pill');
    if (presetPill) {
        if (info.name) {
            presetPill.textContent = 'Preset: ' + imgStudioArchLabel(info.arch, info.name) + ' · ' + rec.width + '×' + rec.height + ' · ' + rec.steps + 's · CFG ' + rec.cfg_scale;
        }
        else {
            presetPill.textContent = 'Preset: —';
        }
    }
    imgStudioUpdateGenSettingsSummary();
    const resBadge = document.getElementById('img_residency_badge');
    if (resBadge) {
        const selectedModel = info.name ? String(info.name).trim() : '';
        const activeModel = state.imgStudioAssets.active_model ? String(state.imgStudioAssets.active_model).trim() : '';
        if (state.imgStudioLoadingResidency) {
            resBadge.className = 'pill img-studio-badge-loading';
            resBadge.textContent = 'Loading...';
            resBadge.title = 'Loading diffusion model into VRAM';
        }
        else if (activeModel && (!selectedModel || selectedModel === activeModel)) {
            resBadge.className = 'pill img-studio-badge-loaded';
            resBadge.textContent = 'Loaded';
            resBadge.title = activeModel + (state.imgStudioAssets.active_arch ? ' (' + state.imgStudioAssets.active_arch + ')' : '');
        }
        else if (activeModel) {
            resBadge.className = 'pill img-studio-badge-loading';
            const shortActive = activeModel.length > 18 ? (activeModel.slice(0, 16) + '…') : activeModel;
            resBadge.textContent = 'Loaded: ' + shortActive;
            resBadge.title = 'VRAM holds ' + activeModel + ' (selected model ' + selectedModel + ' is not loaded)';
        }
        else {
            resBadge.className = 'pill img-studio-badge-unloaded';
            resBadge.textContent = 'Unloaded';
            resBadge.title = 'No diffusion model currently loaded in VRAM';
        }
    }
    const vramTxt = 'VRAM: ' + imgStudioFormatBytes(state.imgStudioAssets.resident_bytes || 0) + ' / ' + imgStudioFormatBytes(state.imgStudioAssets.budget_bytes || 0);
    const diskTxt = 'Disk: ' + imgStudioFormatBytes(state.imgStudioAssets.free_disk_bytes || 0);
    const topVram = document.getElementById('img_top_vram');
    if (topVram)
        topVram.textContent = vramTxt;
    const topDisk = document.getElementById('img_top_disk');
    if (topDisk)
        topDisk.textContent = diskTxt;
    const rgbaWrap = document.getElementById('img_rgba_wrap');
    const rgbaChk = document.getElementById('img_transparent');
    const rgbaNote = document.getElementById('img_rgba_note');
    const fmtSel = document.getElementById('img_format');
    const fmtVal = fmtSel ? String(fmtSel.value || 'png').toLowerCase() : 'png';
    if (rgbaChk) {
        const modelRgba = info.name ? info.supports_rgba : false;
        const allowRgba = modelRgba && fmtVal !== 'jpeg';
        rgbaChk.disabled = !allowRgba;
        if (!allowRgba)
            rgbaChk.checked = false;
        if (rgbaWrap) {
            rgbaWrap.classList.toggle('disabled', !allowRgba);
        }
        if (rgbaNote) {
            rgbaNote.textContent = !info.name ? 'Select a model' : (!modelRgba ? 'Unsupported by model' : (fmtVal === 'jpeg' ? 'Disabled for JPEG output' : 'Supported (PNG/WebP)'));
        }
    }
    const clipInput = document.getElementById('img_clip_skip');
    const clipWrap = document.getElementById('img_clip_skip_wrap');
    if (clipInput) {
        clipInput.disabled = !rec.supports_clip_skip;
        if (!rec.supports_clip_skip)
            clipInput.value = '0';
        clipInput.title = rec.supports_clip_skip ? 'CLIP layers to skip' : 'Not supported by ' + imgStudioArchLabel(info.arch, info.name);
    }
    if (clipWrap)
        clipWrap.style.opacity = rec.supports_clip_skip ? '1' : '0.45';
    imgStudioUpdateSchedulerOptions();
    imgStudioSyncArPills();
    imgStudioUpdateCtaLabel();
    if (typeof imgStudioSyncRowSelects === 'function')
        imgStudioSyncRowSelects('img_lora_rows', 'lora-name', state.imgStudioLoras, '(no LoRAs)');
}
export function applyImgStudioPreset(modelName, arch, preserveAspect, forceDims) {
    const p = imgStudioRecommendedForModel(modelName, arch);
    const setVal = (id, v) => {
        const el = document.getElementById(id);
        if (el)
            el.value = String(v);
    };
    if (forceDims || !state.imgStudioUserEditedDims) {
        let nextW = p.width;
        let nextH = p.height;
        const isEditWf = state.imgStudioWorkflow === 'img2img' || state.imgStudioWorkflow === 'inpaint';
        const canvasEl = document.getElementById('img_canvas');
        const keepCanvasAspect = !forceDims && isEditWf && canvasEl && canvasEl.width > 0 && canvasEl.height > 0
            && (typeof imgStudioCanvasHasContent === 'function' ? imgStudioCanvasHasContent() : true);
        if (keepCanvasAspect || preserveAspect) {
            let ratio = 1;
            if (keepCanvasAspect) {
                ratio = canvasEl.width / canvasEl.height;
            }
            else {
                const wEl = document.getElementById('img_width');
                const hEl = document.getElementById('img_height');
                const oldW = wEl ? imgStudioIntOr(wEl.value, p.width) : p.width;
                const oldH = hEl ? imgStudioIntOr(hEl.value, p.height) : p.height;
                ratio = (oldW > 0 && oldH > 0) ? (oldW / oldH) : 1;
            }
            if (Math.abs(ratio - 1) > 0.04) {
                const area = p.native_base_px * p.native_base_px;
                nextW = imgStudioSnapToStride(Math.sqrt(area * ratio), p.stride_px);
                nextH = imgStudioSnapToStride(Math.sqrt(area / ratio), p.stride_px);
            }
        }
        setVal('img_width', nextW);
        setVal('img_height', nextH);
    }
    if (forceDims || !state.imgStudioUserEditedSteps)
        setVal('img_steps', p.steps);
    if (forceDims || !state.imgStudioUserEditedCfg)
        setVal('img_cfg', p.cfg_scale);
    if (forceDims || !state.imgStudioUserEditedSampler)
        setVal('img_sampler', p.sampler);
    if (forceDims || !state.imgStudioUserEditedScheduler)
        setVal('img_scheduler', p.scheduler);
    imgStudioSyncSliderPair('img_steps_range', 'img_steps', true);
    imgStudioSyncSliderPair('img_cfg_range', 'img_cfg', true);
    imgStudioUpdateTopBarAndCaps();
}
export function imgStudioMatchCanvasSize(opts) {
    const o = opts && typeof opts === 'object' ? opts : {};
    const markEdited = o.markEdited !== undefined ? !!o.markEdited : true;
    const silent = !!o.silent;
    const canvas = document.getElementById('img_canvas');
    if (!canvas || canvas.width <= 0 || canvas.height <= 0)
        return;
    const info = imgStudioActiveModelInfo();
    const rec = imgStudioRecommendedForModel(info.name, info.rawArch || info.arch);
    const ratio = canvas.width / canvas.height;
    const area = rec.native_base_px * rec.native_base_px;
    const w = imgStudioSnapToStride(Math.sqrt(area * ratio), rec.stride_px);
    const h = imgStudioSnapToStride(Math.sqrt(area / ratio), rec.stride_px);
    const wEl = document.getElementById('img_width');
    const hEl = document.getElementById('img_height');
    if (wEl)
        wEl.value = String(w);
    if (hEl)
        hEl.value = String(h);
    if (markEdited)
        state.imgStudioUserEditedDims = true;
    imgStudioSyncArPills();
    if (!silent)
        imgStudioSetStatus('matched canvas size: ' + w + '×' + h, undefined, false);
}
export function imgStudioFillSelect(id, items, emptyLabel, valueKey, labelKey) {
    const sel = document.getElementById(id);
    if (!sel)
        return;
    const prev = sel.value;
    sel.innerHTML = '';
    if (!items || items.length === 0) {
        const opt = document.createElement('option');
        opt.value = '';
        opt.textContent = emptyLabel;
        sel.appendChild(opt);
        return;
    }
    items.forEach((it) => {
        const opt = document.createElement('option');
        opt.value = String(it[valueKey] || '');
        opt.textContent = String(it[labelKey] || it[valueKey] || '');
        if (it && it.arch)
            opt.dataset.arch = String(it.arch);
        sel.appendChild(opt);
    });
    if (prev && Array.from(sel.options).some((o) => o.value === prev)) {
        sel.value = prev;
    }
}
export function imgStudioNumOr(raw, fb) {
    const n = parseFloat(raw);
    return Number.isFinite(n) ? n : fb;
}
export function imgStudioIntOr(raw, fb) {
    const n = parseInt(raw, 10);
    return Number.isFinite(n) ? n : fb;
}
export function imgStudioFormatModelLabel(m) {
    if (!m || !m.name)
        return '';
    const tags = [];
    if (m.arch && m.arch !== 'unknown')
        tags.push(imgStudioArchLabel(m.arch, m.name));
    if (m.supports_rgba)
        tags.push('RGBA');
    if (m.loaded)
        tags.push('● Loaded');
    return tags.length > 0 ? m.name + '  —  ' + tags.join(' · ') : m.name;
}
export function imgStudioShowMeta(obj) {
    const meta = document.getElementById('img_meta_out');
    if (meta) {
        meta.textContent = typeof obj === 'string' ? obj : JSON.stringify(obj, null, 2);
    }
}
export function imgStudioParseError(raw) {
    const s = String(raw || '').trim();
    const bracketMatch = s.match(/\[([a-zA-Z0-9_.-]+)\]\s*([\s\S]*)/);
    if (bracketMatch) {
        return { code: bracketMatch[1], message: bracketMatch[2].trim() || s };
    }
    try {
        const j = JSON.parse(s);
        if (j && j.error && typeof j.error.message === 'string') {
            return { code: j.error.code || '', message: j.error.message };
        }
    }
    catch (_e) { }
    return { code: '', message: s || 'Unknown error' };
}
export function imgStudioShowError(raw) {
    const banner = document.getElementById('img_error_banner');
    const codeEl = document.getElementById('img_error_code');
    const msgEl = document.getElementById('img_error_msg');
    if (!banner || !msgEl)
        return;
    if (!raw) {
        banner.classList.remove('visible');
        if (codeEl) {
            codeEl.style.display = 'none';
            codeEl.textContent = '';
        }
        msgEl.textContent = '';
        return;
    }
    const parsed = imgStudioParseError(raw);
    if (codeEl) {
        if (parsed.code) {
            codeEl.textContent = parsed.code;
            codeEl.style.display = 'inline-block';
        }
        else {
            codeEl.style.display = 'none';
            codeEl.textContent = '';
        }
    }
    msgEl.textContent = parsed.message;
    banner.classList.add('visible');
}
export function imgStudioBuildLoraSelectOptions(sel, selectedName) {
    if (!sel)
        return;
    const prev = selectedName !== undefined ? String(selectedName || '') : String(sel.value || '');
    sel.innerHTML = '';
    const list = (Array.isArray(state.imgStudioLoras) && state.imgStudioLoras.length > 0) ? state.imgStudioLoras : [];
    if (list.length === 0) {
        const o = document.createElement('option');
        o.value = '';
        o.textContent = '(no LoRAs)';
        sel.appendChild(o);
        return;
    }
    const activeInfo = typeof imgStudioActiveModelInfo === 'function' ? imgStudioActiveModelInfo() : { arch: '' };
    const activeArch = activeInfo && activeInfo.arch ? String(activeInfo.arch) : '';
    const compat = [];
    const other = [];
    list.forEach((l) => {
        if (!l || !l.name)
            return;
        const lArch = l.arch ? imgStudioNormArch(l.arch, l.name) : '';
        if (!activeArch || !lArch || lArch === 'unknown' || lArch === activeArch)
            compat.push(l);
        else
            other.push(l);
    });
    const appendItems = (parent, items) => {
        items.forEach((l) => {
            const o = document.createElement('option');
            o.value = l.name;
            o.textContent = l.arch ? (l.name + ' [' + imgStudioArchLabel(l.arch, l.name) + ']') : l.name;
            if (l.arch)
                o.dataset['arch'] = imgStudioNormArch(l.arch, l.name);
            parent.appendChild(o);
        });
    };
    if (other.length > 0 && activeArch) {
        if (compat.length > 0) {
            const g1 = document.createElement('optgroup');
            g1.label = 'Compatible (' + imgStudioArchLabel(activeArch) + ')';
            appendItems(g1, compat);
            sel.appendChild(g1);
        }
        const g2 = document.createElement('optgroup');
        g2.label = 'Other Architectures';
        appendItems(g2, other);
        sel.appendChild(g2);
    }
    else {
        appendItems(sel, compat.concat(other));
    }
    if (prev && Array.from(sel.options).some((o) => o.value === prev))
        sel.value = prev;
}
export function imgStudioSyncLoraRowWarn(row) {
    if (!row)
        return;
    const sel = row.querySelector('[data-role="lora-name"]');
    const warnEl = row.querySelector('[data-role="lora-warn"]');
    if (!sel || !warnEl)
        return;
    const activeArch = typeof imgStudioActiveModelInfo === 'function' ? String(imgStudioActiveModelInfo().arch || '') : '';
    const found = (Array.isArray(state.imgStudioLoras) ? state.imgStudioLoras : []).find((l) => l && l.name === sel.value);
    const lArch = found && found.arch ? imgStudioNormArch(found.arch, found.name) : '';
    if (activeArch && lArch && lArch !== 'unknown' && lArch !== activeArch) {
        warnEl.textContent = 'Arch mismatch: LoRA is ' + imgStudioArchLabel(lArch, found.name) + ', model is ' + imgStudioArchLabel(activeArch);
        warnEl.style.display = 'block';
    }
    else {
        warnEl.textContent = '';
        warnEl.style.display = 'none';
    }
}
export function imgStudioSyncRowSelects(hostId, role, items, emptyLabel) {
    if (hostId === 'img_lora_rows' && role === 'lora-name') {
        document.querySelectorAll('#img_lora_rows .img-studio-lora-row').forEach((row) => {
            const sel = row.querySelector('select[data-role="lora-name"]');
            if (sel)
                imgStudioBuildLoraSelectOptions(sel);
            imgStudioSyncLoraRowWarn(row);
        });
        return;
    }
    const list = (items && items.length) ? items : [{ name: '', label: emptyLabel }];
    document.querySelectorAll('#' + hostId + ' select[data-role="' + role + '"]').forEach((sel) => {
        const prev = sel.value;
        sel.innerHTML = '';
        list.forEach((it) => {
            const o = document.createElement('option');
            o.value = it.name || '';
            o.textContent = it.label || it.name || emptyLabel;
            sel.appendChild(o);
        });
        if (prev && Array.from(sel.options).some((o) => o.value === prev)) {
            sel.value = prev;
        }
    });
}
export function imgStudioSetStatus(msg, badge, isError) {
    const st = document.getElementById('img_status_txt');
    if (st) {
        st.textContent = msg;
        st.style.color = isError ? 'var(--bad)' : '';
    }
    if (badge !== undefined) {
        const b = document.getElementById('img_residency_badge');
        if (b) {
            const bl = String(badge || '').toLowerCase();
            if (bl.includes('loading')) {
                b.className = 'pill img-studio-badge-loading';
                b.textContent = 'Loading...';
            }
            else if (bl === 'inactive' || bl === 'error') {
                b.className = 'pill img-studio-badge-error';
                b.textContent = badge;
            }
            else if (bl === 'unloaded' || !bl) {
                b.className = 'pill img-studio-badge-unloaded';
                b.textContent = 'Unloaded';
            }
            else {
                const info = typeof imgStudioActiveModelInfo === 'function' ? imgStudioActiveModelInfo() : { name: '' };
                const activeModel = (state.imgStudioAssets && state.imgStudioAssets.active_model) ? String(state.imgStudioAssets.active_model).trim() : '';
                if (activeModel && info && info.name && info.name !== activeModel) {
                    b.className = 'pill img-studio-badge-loading';
                    const shortActive = activeModel.length > 18 ? (activeModel.slice(0, 16) + '…') : activeModel;
                    b.textContent = 'Loaded: ' + shortActive;
                    b.title = 'VRAM holds ' + activeModel + ' (selected model ' + info.name + ' is not loaded)';
                }
                else {
                    b.className = 'pill img-studio-badge-loaded';
                    b.textContent = 'Loaded';
                    b.title = badge;
                }
            }
        }
    }
}
export function imgStudioUpdateLoraCount() {
    const badge = document.getElementById('img_lora_count');
    if (!badge)
        return;
    const rows = document.querySelectorAll('#img_lora_rows .img-studio-lora-row');
    const active = Array.from(rows).filter((row) => {
        const chk = row.querySelector('[data-role="lora-enabled"]');
        const sel = row.querySelector('[data-role="lora-name"]');
        return (!chk || chk.checked) && sel && sel.value;
    }).length;
    badge.textContent = rows.length > 0 ? (active + '/' + rows.length) : '0';
    if (active > 0)
        badge.classList.add('active');
    else
        badge.classList.remove('active');
}
export function imgStudioUpdateStageBadge() {
    const badge = document.getElementById('img_stage_badge');
    const chk = document.getElementById('img_stage_enable');
    if (!badge || !chk)
        return;
    badge.textContent = chk.checked ? 'on' : 'off';
    if (chk.checked)
        badge.classList.add('active');
    else
        badge.classList.remove('active');
}
export function imgStudioAddLoraRow(initialName) {
    const host = document.getElementById('img_lora_rows');
    if (!host)
        return;
    const row = document.createElement('div');
    row.className = 'img-studio-lora-row';
    const en = document.createElement('input');
    en.type = 'checkbox';
    en.checked = true;
    en.title = 'Enable / disable LoRA';
    en.dataset['role'] = 'lora-enabled';
    const sel = document.createElement('select');
    sel.dataset['role'] = 'lora-name';
    sel.style.minWidth = '0';
    sel.style.width = '100%';
    imgStudioBuildLoraSelectOptions(sel, initialName || '');
    const rm = document.createElement('button');
    rm.type = 'button';
    rm.className = 'sm';
    rm.textContent = '×';
    rm.title = 'Remove LoRA';
    rm.addEventListener('click', () => {
        row.remove();
        imgStudioUpdateLoraCount();
    });
    const ctrls = document.createElement('div');
    ctrls.className = 'img-studio-lora-controls';
    const wLbl = document.createElement('span');
    wLbl.textContent = 'Wt';
    const wSlider = document.createElement('input');
    wSlider.type = 'range';
    wSlider.min = '-1.0';
    wSlider.max = '2.0';
    wSlider.step = '0.05';
    wSlider.value = '1.0';
    const w = document.createElement('input');
    w.type = 'number';
    w.min = '-1.0';
    w.max = '2.0';
    w.step = '0.05';
    w.value = '1.0';
    w.style.width = '54px';
    w.dataset['role'] = 'lora-weight';
    wSlider.addEventListener('input', () => { w.value = wSlider.value; });
    w.addEventListener('input', () => {
        const v = imgStudioNumOr(w.value, 1.0);
        wSlider.value = String(Math.min(2.0, Math.max(-1.0, v)));
    });
    const s0Lbl = document.createElement('span');
    s0Lbl.textContent = 'From';
    const s0 = document.createElement('input');
    s0.type = 'number';
    s0.step = '0.05';
    s0.min = '0';
    s0.max = '1';
    s0.value = '0.0';
    s0.style.width = '48px';
    s0.dataset['role'] = 'lora-start';
    const s1Lbl = document.createElement('span');
    s1Lbl.textContent = 'To';
    const s1 = document.createElement('input');
    s1.type = 'number';
    s1.step = '0.05';
    s1.min = '0';
    s1.max = '1';
    s1.value = '1.0';
    s1.style.width = '48px';
    s1.dataset['role'] = 'lora-end';
    const warnEl = document.createElement('div');
    warnEl.dataset['role'] = 'lora-warn';
    warnEl.className = 'img-studio-cn-warn';
    warnEl.style.display = 'none';
    warnEl.style.gridColumn = '1 / -1';
    en.addEventListener('change', () => {
        row.style.opacity = en.checked ? '1' : '0.55';
        imgStudioUpdateLoraCount();
    });
    sel.addEventListener('change', () => {
        imgStudioSyncLoraRowWarn(row);
        imgStudioUpdateLoraCount();
    });
    ctrls.append(wLbl, wSlider, w, s0Lbl, s0, s1Lbl, s1);
    row.append(en, sel, rm, ctrls, warnEl);
    host.appendChild(row);
    imgStudioSyncLoraRowWarn(row);
    imgStudioUpdateLoraCount();
}
export function imgStudioRenderEmbeddingPills() {
    const host = document.getElementById('img_emb_pills');
    if (!host)
        return;
    host.innerHTML = '';
    const list = (state.imgStudioAssets && Array.isArray(state.imgStudioAssets.embeddings)) ? state.imgStudioAssets.embeddings : [];
    if (list.length === 0) {
        const span = document.createElement('span');
        span.className = 'meta';
        span.textContent = 'No embeddings installed';
        host.appendChild(span);
        return;
    }
    list.slice(0, 16).forEach((e) => {
        const trig = e.trigger || e.name || '';
        if (!trig)
            return;
        const b = document.createElement('button');
        b.type = 'button';
        b.className = 'img-studio-mini-pill';
        b.textContent = '<' + trig + '>';
        b.title = 'Insert ' + (e.name || trig) + ' into prompt';
        b.addEventListener('click', () => imgStudioInsertEmbeddingTrigger(trig));
        host.appendChild(b);
    });
}
