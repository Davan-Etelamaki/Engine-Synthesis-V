import { state } from '../../store/state.js';
import { imgStudioRunAutoAiEdit, imgStudioRunPromptAssist } from '../agent/agent-auto-edit.js';
import { imgStudioAgentAddAttachments, imgStudioAgentClearLocalUi, imgStudioAgentClearSkillForm, imgStudioAgentClosePreview, imgStudioAgentFetchSkills, imgStudioAgentQueueSteer, imgStudioAgentRenderSkillsList, imgStudioAgentResizeComposer, imgStudioAgentSaveSkillFromForm, imgStudioAgentSetExpanded, imgStudioAgentShowPanel, imgStudioAgentSkillsCache, imgStudioAgentState, imgStudioAgentStopRun, imgStudioSetRailTab } from '../agent/agent-skills.js';
import { imgStudioAgentRun, imgStudioClearAiEdits, imgStudioPlanAiEditWorkflowOnly } from '../agent/agent-sse-chat.js';
import { imgStudioAgentCommit } from '../agent/agent-ui-actions.js';
import { imgStudioLoadDataUrlOntoCanvas, imgStudioPerformRedo, imgStudioPerformUndo, imgStudioPushUndo, imgStudioResizeCanvasBuffers } from '../core/canvas-tools.js';
import { imgStudioAddCnUnit, imgStudioAutoMatchControlNets, imgStudioPickBestCnForPreproc, imgStudioReadImageFileAsDataUrl, imgStudioRenderMaskOverlay } from '../core/controlnet.js';
import { applyImgStudioPreset, imgStudioActiveModelInfo, imgStudioAddLoraRow, imgStudioArDims, imgStudioIntOr, imgStudioIsAllowedMime, imgStudioMatchCanvasSize, imgStudioNumOr, imgStudioRecommendedForModel, imgStudioRefreshPromptMeta, imgStudioResetUserEditedFlags, imgStudioSetStatus, imgStudioSetWorkflow, imgStudioShowError, imgStudioSyncArPills, imgStudioSyncSliderPair, imgStudioUpdateDimsAndTips, imgStudioUpdateGenSettingsSummary, imgStudioUpdateInpaintModeBadge, imgStudioUpdateStageBadge, imgStudioUpdateStageTargetRes } from '../core/core.js';
import { imgStudioCloseLightbox, imgStudioCopyText, imgStudioInsertEmbeddingTrigger, imgStudioOpenLightbox, imgStudioRenderGallery, imgStudioSyncOutputButtons, imgStudioUpdateCompareView } from '../core/payload-history.js';
import { imgStudioAddExtraRefFiles, imgStudioResetAiEditChat } from '../edit/layers-compose.js';
import { imgStudioApplyEditPlan } from '../edit/prompt-assist.js';
import { imgStudioActiveLayer, imgStudioCompositeLayersPreview } from './pro-helpers.js';
import { imgStudioSessionGallery } from './pro-pose-recipes.js';

export function wireStudioCanvasControls(sc) {
    // Transform bar (Rotate 90 CCW/CW, Flip H/V, Crop to Target WxH)
    const transformBoth = (newW, newH, drawFn) => {
        imgStudioPushUndo();
        const bTmp = document.createElement('canvas');
        bTmp.width = sc.canvas.width;
        bTmp.height = sc.canvas.height;
        const bt = bTmp.getContext('2d');
        if (bt)
            bt.drawImage(sc.canvas, 0, 0);
        const mTmp = document.createElement('canvas');
        mTmp.width = state.imgStudioMaskBuf.width;
        mTmp.height = state.imgStudioMaskBuf.height;
        const mt = mTmp.getContext('2d');
        if (mt)
            mt.drawImage(state.imgStudioMaskBuf, 0, 0);
        const extraSnaps = state.imgStudioLayers
            .filter((l) => l && !l.isBase && !l.isBaseMask && l.canvas)
            .map((l) => {
                const lTmp = document.createElement('canvas');
                lTmp.width = l.canvas.width;
                lTmp.height = l.canvas.height;
                const lt = lTmp.getContext('2d');
                if (lt)
                    lt.drawImage(l.canvas, 0, 0);
                return { layer: l, tmp: lTmp };
            });
        imgStudioResizeCanvasBuffers(newW, newH);
        const nCtx = sc.canvas.getContext('2d');
        if (nCtx)
            drawFn(nCtx, bTmp, newW, newH);
        if (state.imgStudioMaskCtx) {
            state.imgStudioMaskCtx.clearRect(0, 0, newW, newH);
            drawFn(state.imgStudioMaskCtx, mTmp, newW, newH);
            imgStudioRenderMaskOverlay();
        }
        extraSnaps.forEach((es) => {
            es.layer.canvas.width = newW;
            es.layer.canvas.height = newH;
            const lCtx = es.layer.canvas.getContext('2d');
            if (lCtx) {
                lCtx.clearRect(0, 0, newW, newH);
                drawFn(lCtx, es.tmp, newW, newH);
            }
        });
        state.imgStudioCanvasRev++;
        if (typeof imgStudioCompositeLayersPreview === 'function')
            imgStudioCompositeLayersPreview();
        imgStudioUpdateCompareView();
    };
    const rotCcw = document.getElementById('img_tf_rot_ccw');
    if (rotCcw)
        rotCcw.addEventListener('click', () => transformBoth(sc.canvas.height, sc.canvas.width, (c, src, nw) => { c.save(); c.translate(0, src.width); c.rotate(-Math.PI / 2); c.drawImage(src, 0, 0); c.restore(); }));
    const rotCw = document.getElementById('img_tf_rot_cw');
    if (rotCw)
        rotCw.addEventListener('click', () => transformBoth(sc.canvas.height, sc.canvas.width, (c, src, nw) => { c.save(); c.translate(nw, 0); c.rotate(Math.PI / 2); c.drawImage(src, 0, 0); c.restore(); }));
    const flipH = document.getElementById('img_tf_flip_h');
    if (flipH)
        flipH.addEventListener('click', () => transformBoth(sc.canvas.width, sc.canvas.height, (c, src, nw) => { c.save(); c.translate(nw, 0); c.scale(-1, 1); c.drawImage(src, 0, 0); c.restore(); }));
    const flipV = document.getElementById('img_tf_flip_v');
    if (flipV)
        flipV.addEventListener('click', () => transformBoth(sc.canvas.width, sc.canvas.height, (c, src, _nw, nh) => { c.save(); c.translate(0, nh); c.scale(1, -1); c.drawImage(src, 0, 0); c.restore(); }));
    const cropBtn = document.getElementById('img_tf_crop_target');
    if (cropBtn)
        cropBtn.addEventListener('click', () => {
            const tw = imgStudioIntOr((document.getElementById('img_width') || {}).value, sc.canvas.width);
            const th = imgStudioIntOr((document.getElementById('img_height') || {}).value, sc.canvas.height);
            if (tw <= 0 || th <= 0)
                return;
            const targetAr = tw / th;
            const curAr = sc.canvas.width / sc.canvas.height;
            let sx = 0, sy = 0, sw = sc.canvas.width, sh = sc.canvas.height;
            if (curAr > targetAr) {
                sw = Math.max(16, Math.round(sh * targetAr));
                sx = Math.round((sc.canvas.width - sw) / 2);
            }
            else if (curAr < targetAr) {
                sh = Math.max(16, Math.round(sw / targetAr));
                sy = Math.round((sc.canvas.height - sh) / 2);
            }
            transformBoth(sw, sh, (c, src) => c.drawImage(src, sx, sy, sw, sh, 0, 0, sw, sh));
            imgStudioSetStatus('cropped canvas to ' + sw + '×' + sh, undefined, false);
        });
    const padTargetBtn = document.getElementById('img_tf_pad_target');
    if (padTargetBtn)
        padTargetBtn.addEventListener('click', () => {
            const cw = sc.canvas.width;
            const ch = sc.canvas.height;
            const tw = Math.max(16, imgStudioIntOr((document.getElementById('img_width') || {}).value, cw));
            const th = Math.max(16, imgStudioIntOr((document.getElementById('img_height') || {}).value, ch));
            if (cw <= 0 || ch <= 0 || tw <= 0 || th <= 0)
                return;
            const sc = Math.min(tw / cw, th / ch);
            const rw = Math.max(1, Math.min(tw, Math.round(cw * sc)));
            const rh = Math.max(1, Math.min(th, Math.round(ch * sc)));
            const ox = Math.round((tw - rw) / 2);
            const oy = Math.round((th - rh) / 2);
            transformBoth(tw, th, (c, src) => {
                c.clearRect(0, 0, tw, th);
                c.drawImage(src, 0, 0, src.width, src.height, ox, oy, rw, rh);
            });
            const nCtx = sc.canvas.getContext('2d');
            if (nCtx) {
                const px = nCtx.getImageData(0, 0, tw, th).data;
                let hasAlpha = false;
                for (let i = 3; i < px.length; i += 4) {
                    if (px[i] < 245) {
                        hasAlpha = true;
                        break;
                    }
                }
                if (hasAlpha) {
                    state.imgStudioSourceAlphaMask = new Uint8Array(tw * th);
                    state.imgStudioSourceAlphaW = tw;
                    state.imgStudioSourceAlphaH = th;
                    for (let i = 0; i < tw * th; i++) {
                        state.imgStudioSourceAlphaMask[i] = px[i * 4 + 3] < 245 ? 255 : 0;
                    }
                }
                else {
                    state.imgStudioSourceAlphaMask = null;
                    state.imgStudioSourceAlphaW = 0;
                    state.imgStudioSourceAlphaH = 0;
                }
            }
            imgStudioSetStatus('padded canvas to ' + tw + '×' + th + ' (transparent margins)', undefined, false);
        });
    // Outpaint / Expand Canvas (edge-mirror fill + auto-paint border mask)
    const outpaintBtn = document.getElementById('img_outpaint_apply_btn');
    if (outpaintBtn)
        outpaintBtn.addEventListener('click', () => {
            const padT = Math.max(0, Math.min(512, imgStudioIntOr((document.getElementById('img_outpaint_top') || {}).value, 0)));
            const padB = Math.max(0, Math.min(512, imgStudioIntOr((document.getElementById('img_outpaint_bottom') || {}).value, 0)));
            const padL = Math.max(0, Math.min(512, imgStudioIntOr((document.getElementById('img_outpaint_left') || {}).value, 0)));
            const padR = Math.max(0, Math.min(512, imgStudioIntOr((document.getElementById('img_outpaint_right') || {}).value, 0)));
            if (padT + padB + padL + padR <= 0)
                return;
            imgStudioPushUndo();
            const ow = sc.canvas.width;
            const oh = sc.canvas.height;
            const nw = ow + padL + padR;
            const nh = oh + padT + padB;
            const bTmp = document.createElement('canvas');
            bTmp.width = ow;
            bTmp.height = oh;
            bTmp.getContext('2d').drawImage(sc.canvas, 0, 0);
            const mTmp = document.createElement('canvas');
            mTmp.width = ow;
            mTmp.height = oh;
            mTmp.getContext('2d').drawImage(state.imgStudioMaskBuf, 0, 0);
            imgStudioResizeCanvasBuffers(nw, nh, null, { x: padL, y: padT });
            const wEl = document.getElementById('img_width');
            const hEl = document.getElementById('img_height');
            if (wEl)
                wEl.value = String(nw);
            if (hEl)
                hEl.value = String(nh);
            if (typeof imgStudioSyncArPills === 'function')
                imgStudioSyncArPills();
            const nc = sc.canvas.getContext('2d');
            if (nc) {
                nc.fillStyle = '#ffffff';
                nc.fillRect(0, 0, nw, nh);
                // Center original
                nc.drawImage(bTmp, padL, padT);
                // Edge-mirror strips (top, bottom, left, right)
                if (padT > 0) {
                    nc.save();
                    nc.translate(padL, padT);
                    nc.scale(1, -1);
                    nc.drawImage(bTmp, 0, 0, ow, Math.min(oh, padT), 0, 0, ow, padT);
                    nc.restore();
                }
                if (padB > 0) {
                    nc.save();
                    nc.translate(padL, padT + oh);
                    nc.scale(1, -1);
                    nc.drawImage(bTmp, 0, Math.max(0, oh - padB), ow, Math.min(oh, padB), 0, -padB, ow, padB);
                    nc.restore();
                }
                if (padL > 0) {
                    nc.save();
                    nc.translate(padL, padT);
                    nc.scale(-1, 1);
                    nc.drawImage(bTmp, 0, 0, Math.min(ow, padL), oh, 0, 0, padL, oh);
                    nc.restore();
                }
                if (padR > 0) {
                    nc.save();
                    nc.translate(padL + ow, padT);
                    nc.scale(-1, 1);
                    nc.drawImage(bTmp, Math.max(0, ow - padR), 0, Math.min(ow, padR), oh, -padR, 0, padR, oh);
                    nc.restore();
                }
                // Fill corners by clamping nearest mirrored edge
                if (padT > 0 && padL > 0)
                    nc.drawImage(bTmp, 0, 0, 1, 1, 0, 0, padL, padT);
                if (padT > 0 && padR > 0)
                    nc.drawImage(bTmp, ow - 1, 0, 1, 1, padL + ow, 0, padR, padT);
                if (padB > 0 && padL > 0)
                    nc.drawImage(bTmp, 0, oh - 1, 1, 1, 0, padT + oh, padL, padB);
                if (padB > 0 && padR > 0)
                    nc.drawImage(bTmp, ow - 1, oh - 1, 1, 1, padL + ow, padT + oh, padR, padB);
            }
            if (state.imgStudioMaskCtx) {
                state.imgStudioMaskCtx.clearRect(0, 0, nw, nh);
                state.imgStudioMaskCtx.fillStyle = '#ff0000';
                if (padT > 0)
                    state.imgStudioMaskCtx.fillRect(0, 0, nw, padT);
                if (padB > 0)
                    state.imgStudioMaskCtx.fillRect(0, padT + oh, nw, padB);
                if (padL > 0)
                    state.imgStudioMaskCtx.fillRect(0, padT, padL, oh);
                if (padR > 0)
                    state.imgStudioMaskCtx.fillRect(padL + ow, padT, padR, oh);
                state.imgStudioMaskCtx.drawImage(mTmp, padL, padT);
            }
            state.imgStudioOutpaintApplied = true;
            state.imgStudioAutoMaskApplied = false;
            if (!state.imgStudioUserEditedStrength) {
                const st = document.getElementById('img_edit_strength');
                if (st) {
                    st.value = '0.95';
                    imgStudioSyncSliderPair('img_strength_range', 'img_edit_strength', true);
                }
            }
            if (!state.imgStudioUserEditedFeather) {
                const mf = document.getElementById('img_mask_feather');
                const mfv = document.getElementById('img_mask_feather_val');
                if (mf)
                    mf.value = '12';
                if (mfv)
                    mfv.textContent = '12px';
            }
            imgStudioRenderMaskOverlay();
            sc.setCanvasMode('mask');
            imgStudioUpdateCompareView();
            imgStudioSetStatus('outpaint canvas ' + nw + '×' + nh + ' (border masked)', undefined, false);
        });
    // Color & Tone Adjustments (non-destructive CSS preview + Apply / Reset)
    const toneIds = ['img_tone_brightness', 'img_tone_contrast', 'img_tone_saturation', 'img_tone_hue', 'img_tone_blur', 'img_tone_sharpen', 'img_tone_invert', 'img_tone_grayscale'];
    const buildToneFilter = () => {
        const b = imgStudioNumOr((document.getElementById('img_tone_brightness') || {}).value, 100);
        const c = imgStudioNumOr((document.getElementById('img_tone_contrast') || {}).value, 100);
        const s = imgStudioNumOr((document.getElementById('img_tone_saturation') || {}).value, 100);
        const h = imgStudioNumOr((document.getElementById('img_tone_hue') || {}).value, 0);
        const bl = imgStudioNumOr((document.getElementById('img_tone_blur') || {}).value, 0);
        const inv = !!(document.getElementById('img_tone_invert') || {}).checked;
        const gs = !!(document.getElementById('img_tone_grayscale') || {}).checked;
        const parts = [];
        if (b !== 100)
            parts.push('brightness(' + b + '%)');
        if (c !== 100)
            parts.push('contrast(' + c + '%)');
        if (s !== 100)
            parts.push('saturate(' + s + '%)');
        if (h !== 0)
            parts.push('hue-rotate(' + h + 'deg)');
        if (bl > 0)
            parts.push('blur(' + bl + 'px)');
        if (inv)
            parts.push('invert(100%)');
        if (gs)
            parts.push('grayscale(100%)');
        return parts.length > 0 ? parts.join(' ') : 'none';
    };
    const syncTonePreview = () => {
        const mapVal = [
            ['img_tone_brightness', 'img_tone_brightness_val', '%'],
            ['img_tone_contrast', 'img_tone_contrast_val', '%'],
            ['img_tone_saturation', 'img_tone_saturation_val', '%'],
            ['img_tone_hue', 'img_tone_hue_val', '°'],
            ['img_tone_blur', 'img_tone_blur_val', 'px'],
            ['img_tone_sharpen', 'img_tone_sharpen_val', '%'],
        ];
        mapVal.forEach(([id, vid, unit]) => {
            const el = document.getElementById(id);
            const vEl = document.getElementById(vid);
            if (el && vEl)
                vEl.textContent = el.value + unit;
        });
        sc.canvas.style.filter = buildToneFilter();
    };
    const resetTone = () => {
        const set = (id, v) => { const el = document.getElementById(id); if (el)
            el.value = String(v); };
        set('img_tone_brightness', 100);
        set('img_tone_contrast', 100);
        set('img_tone_saturation', 100);
        set('img_tone_hue', 0);
        set('img_tone_blur', 0);
        set('img_tone_sharpen', 0);
        ['img_tone_invert', 'img_tone_grayscale'].forEach((id) => { const el = document.getElementById(id); if (el)
            el.checked = false; });
        syncTonePreview();
    };
    toneIds.forEach((id) => {
        const el = document.getElementById(id);
        if (el)
            el.addEventListener(el.type === 'checkbox' ? 'change' : 'input', syncTonePreview);
    });
    const toneResetBtn = document.getElementById('img_tone_reset_btn');
    if (toneResetBtn)
        toneResetBtn.addEventListener('click', resetTone);
    const toneApplyBtn = document.getElementById('img_tone_apply_btn');
    if (toneApplyBtn)
        toneApplyBtn.addEventListener('click', () => {
            if (!sc.ctx)
                return;
            imgStudioPushUndo();
            const fStr = buildToneFilter();
            const sharpPct = imgStudioNumOr((document.getElementById('img_tone_sharpen') || {}).value, 0);
            const tmp = document.createElement('canvas');
            tmp.width = sc.canvas.width;
            tmp.height = sc.canvas.height;
            const tc = tmp.getContext('2d');
            if (tc) {
                tc.filter = fStr;
                tc.drawImage(sc.canvas, 0, 0);
                sc.ctx.filter = 'none';
                sc.ctx.clearRect(0, 0, sc.canvas.width, sc.canvas.height);
                sc.ctx.drawImage(tmp, 0, 0);
            }
            if (sharpPct > 0) {
                const a = Math.min(1, sharpPct / 100) * 0.8;
                const w = sc.canvas.width;
                const h = sc.canvas.height;
                const src = sc.ctx.getImageData(0, 0, w, h);
                const sd = src.data;
                const dst = sc.ctx.createImageData(w, h);
                const dd = dst.data;
                for (let y = 0; y < h; y++) {
                    for (let x = 0; x < w; x++) {
                        const i = (y * w + x) * 4;
                        if (x === 0 || y === 0 || x === w - 1 || y === h - 1) {
                            dd[i] = sd[i];
                            dd[i + 1] = sd[i + 1];
                            dd[i + 2] = sd[i + 2];
                            dd[i + 3] = sd[i + 3];
                            continue;
                        }
                        for (let c = 0; c < 3; c++) {
                            const center = sd[i + c];
                            const lap = center * (1 + 4 * a) - a * (sd[i - 4 + c] + sd[i + 4 + c] + sd[i - w * 4 + c] + sd[i + w * 4 + c]);
                            dd[i + c] = Math.max(0, Math.min(255, Math.round(lap)));
                        }
                        dd[i + 3] = sd[i + 3];
                    }
                }
                sc.ctx.putImageData(dst, 0, 0);
            }
            resetTone();
            imgStudioUpdateCompareView();
            imgStudioSetStatus('tone adjustments applied', undefined, false);
        });
    // Full Mask / Inpaint Controls
    const mPaintBtn = document.getElementById('img_mask_paint_btn');
    if (mPaintBtn)
        mPaintBtn.addEventListener('click', () => { sc.setCanvasMode('mask'); sc.setActiveTool('draw'); });
    const mEraseBtn = document.getElementById('img_mask_erase_btn');
    if (mEraseBtn)
        mEraseBtn.addEventListener('click', () => { sc.setCanvasMode('mask'); sc.setActiveTool('erase'); });
    const mInvertBtn = document.getElementById('img_mask_invert_btn');
    if (mInvertBtn)
        mInvertBtn.addEventListener('click', () => {
            if (!state.imgStudioMaskBuf || !state.imgStudioMaskCtx)
                return;
            imgStudioPushUndo();
            const w = state.imgStudioMaskBuf.width;
            const h = state.imgStudioMaskBuf.height;
            const imd = state.imgStudioMaskCtx.getImageData(0, 0, w, h);
            const d = imd.data;
            for (let i = 0; i < d.length; i += 4) {
                if (d[i + 3] > 8) {
                    d[i + 3] = 0;
                }
                else {
                    d[i] = 255;
                    d[i + 1] = 0;
                    d[i + 2] = 0;
                    d[i + 3] = 255;
                }
            }
            state.imgStudioMaskCtx.putImageData(imd, 0, 0);
            state.imgStudioAutoMaskApplied = false;
            state.imgStudioMaskDirty = true;
            imgStudioRenderMaskOverlay();
        });
    const mGrowBtn = document.getElementById('img_mask_grow_btn');
    if (mGrowBtn)
        mGrowBtn.addEventListener('click', () => sc.morphMask(8, true));
    const mShrinkBtn = document.getElementById('img_mask_shrink_btn');
    if (mShrinkBtn)
        mShrinkBtn.addEventListener('click', () => sc.morphMask(8, false));
    const mFillBtn = document.getElementById('img_mask_fill_btn');
    if (mFillBtn)
        mFillBtn.addEventListener('click', () => {
            if (!state.imgStudioMaskBuf || !state.imgStudioMaskCtx)
                return;
            imgStudioPushUndo();
            state.imgStudioMaskCtx.fillStyle = '#ff0000';
            state.imgStudioMaskCtx.fillRect(0, 0, state.imgStudioMaskBuf.width, state.imgStudioMaskBuf.height);
            state.imgStudioAutoMaskApplied = false;
            state.imgStudioMaskDirty = true;
            imgStudioRenderMaskOverlay();
        });
    const mClearBtn = document.getElementById('img_mask_clear_btn');
    if (mClearBtn)
        mClearBtn.addEventListener('click', () => {
            if (!state.imgStudioMaskBuf || !state.imgStudioMaskCtx)
                return;
            imgStudioPushUndo();
            state.imgStudioMaskCtx.clearRect(0, 0, state.imgStudioMaskBuf.width, state.imgStudioMaskBuf.height);
            state.imgStudioOutpaintApplied = false;
            state.imgStudioAutoMaskApplied = false;
            state.imgStudioMaskDirty = true;
            imgStudioRenderMaskOverlay();
        });
    const mAlphaBtn = document.getElementById('img_mask_alpha_btn');
    if (mAlphaBtn)
        mAlphaBtn.addEventListener('click', () => {
            if (!state.imgStudioMaskBuf || !state.imgStudioMaskCtx)
                return;
            if (!state.imgStudioSourceAlphaMask || state.imgStudioSourceAlphaW !== state.imgStudioMaskBuf.width || state.imgStudioSourceAlphaH !== state.imgStudioMaskBuf.height) {
                imgStudioSetStatus('no transparent pixels detected in loaded image', undefined, false);
                return;
            }
            imgStudioPushUndo();
            const w = state.imgStudioMaskBuf.width;
            const h = state.imgStudioMaskBuf.height;
            const imd = state.imgStudioMaskCtx.createImageData(w, h);
            const d = imd.data;
            let count = 0;
            for (let i = 0; i < w * h; i++) {
                if (state.imgStudioSourceAlphaMask[i] > 0) {
                    const p = i * 4;
                    d[p] = 255;
                    d[p + 1] = 0;
                    d[p + 2] = 0;
                    d[p + 3] = 255;
                    count++;
                }
            }
            state.imgStudioMaskCtx.putImageData(imd, 0, 0);
            state.imgStudioAutoMaskApplied = false;
            state.imgStudioMaskDirty = true;
            sc.setCanvasMode('mask');
            imgStudioRenderMaskOverlay();
            imgStudioSetStatus('auto-masked ' + count + ' transparent pixels', undefined, false);
        });
    const mFeather = document.getElementById('img_mask_feather');
    const mFeatherVal = document.getElementById('img_mask_feather_val');
    if (mFeather && mFeatherVal) {
        mFeather.addEventListener('input', () => {
            state.imgStudioUserEditedFeather = true;
            mFeatherVal.textContent = mFeather.value + 'px';
            imgStudioRenderMaskOverlay();
        });
    }
    const mExpand = document.getElementById('img_mask_expand');
    const mExpandVal = document.getElementById('img_mask_expand_val');
    if (mExpand && mExpandVal) {
        mExpand.addEventListener('input', () => {
            mExpandVal.textContent = mExpand.value + 'px';
            imgStudioRenderMaskOverlay();
        });
    }
    const mOpacity = document.getElementById('img_mask_opacity');
    const mOpacityVal = document.getElementById('img_mask_opacity_val');
    if (mOpacity && mOpacityVal) {
        mOpacity.addEventListener('input', () => {
            state.imgStudioMaskOpacity = Math.max(0.2, Math.min(0.9, (parseInt(mOpacity.value, 10) || 55) / 100));
            mOpacityVal.textContent = mOpacity.value + '%';
            imgStudioRenderMaskOverlay();
        });
    }
    ['img_canvas_undo', 'img_undo_btn'].forEach((id) => {
        const b = document.getElementById(id);
        if (b)
            b.addEventListener('click', () => { imgStudioPerformUndo(); });
    });
    ['img_canvas_redo', 'img_redo_btn'].forEach((id) => {
        const b = document.getElementById(id);
        if (b)
            b.addEventListener('click', () => { imgStudioPerformRedo(); });
    });
    const clrBtn = document.getElementById('img_canvas_clear');
    if (clrBtn) {
        clrBtn.addEventListener('click', () => {
            imgStudioPushUndo();
            const activeL = imgStudioActiveLayer();
            if (activeL && !activeL.isBase && !activeL.isBaseMask && activeL.canvas) {
                const lc = activeL.canvas.getContext('2d');
                if (lc)
                    lc.clearRect(0, 0, activeL.canvas.width, activeL.canvas.height);
                if (activeL.type === 'mask') {
                    state.imgStudioAutoMaskApplied = false;
                    state.imgStudioOutpaintApplied = false;
                    state.imgStudioMaskDirty = true;
                    imgStudioRenderMaskOverlay();
                }
                else {
                    state.imgStudioCanvasRev++;
                    imgStudioCompositeLayersPreview();
                }
            }
            else if (state.imgStudioCanvasMode === 'mask') {
                if (state.imgStudioMaskCtx) {
                    state.imgStudioMaskCtx.clearRect(0, 0, state.imgStudioMaskBuf.width, state.imgStudioMaskBuf.height);
                    state.imgStudioAutoMaskApplied = false;
                    state.imgStudioOutpaintApplied = false;
                    state.imgStudioMaskDirty = true;
                    imgStudioRenderMaskOverlay();
                }
            }
            else if (sc.ctx) {
                sc.ctx.fillStyle = '#ffffff';
                sc.ctx.fillRect(0, 0, sc.canvas.width, sc.canvas.height);
                state.imgStudioManualEditRev++;
                state.imgStudioCanvasRev++;
                imgStudioCompositeLayersPreview();
            }
        });
    }
    const up = document.getElementById('img_file_upload');
    if (up) {
        up.addEventListener('change', () => {
            const f = up.files && up.files[0];
            if (f) {
                imgStudioReadImageFileAsDataUrl(f, (dataUrl) => {
                    imgStudioLoadDataUrlOntoCanvas(dataUrl);
                    up.value = '';
                });
            }
        });
    }
    const stage = document.getElementById('img_canvas_stage');
    if (stage) {
        stage.addEventListener('dragover', (ev) => {
            ev.preventDefault();
            stage.classList.add('drag-over');
        });
        stage.addEventListener('dragleave', () => stage.classList.remove('drag-over'));
        stage.addEventListener('drop', (ev) => {
            ev.preventDefault();
            stage.classList.remove('drag-over');
            const f = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];
            if (f)
                imgStudioReadImageFileAsDataUrl(f, imgStudioLoadDataUrlOntoCanvas);
        });
    }
    const outFrameDrop = document.getElementById('img_out_frame');
    if (outFrameDrop) {
        outFrameDrop.addEventListener('dragover', (ev) => {
            if (ev.dataTransfer && ev.dataTransfer.types && Array.from(ev.dataTransfer.types).includes('Files')) {
                ev.preventDefault();
                outFrameDrop.classList.add('drag-over');
            }
        });
        outFrameDrop.addEventListener('dragleave', () => outFrameDrop.classList.remove('drag-over'));
        outFrameDrop.addEventListener('drop', (ev) => {
            const f = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];
            outFrameDrop.classList.remove('drag-over');
            if (f && (!f.type || imgStudioIsAllowedMime(f.type))) {
                ev.preventDefault();
                imgStudioReadImageFileAsDataUrl(f, imgStudioLoadDataUrlOntoCanvas);
            }
        });
    }
    document.addEventListener('paste', (ev) => {
        if (ev.target && ev.target.closest && ev.target.closest('#img_agent_panel'))
            return;
        const tab = document.getElementById('tab-image');
        if (!tab || !tab.classList.contains('active'))
            return;
        const items = ev.clipboardData && ev.clipboardData.items;
        if (!items)
            return;
        for (let i = 0; i < items.length; i++) {
            const it = items[i];
            if (it.type && imgStudioIsAllowedMime(it.type)) {
                const f = it.getAsFile();
                if (f) {
                    ev.preventDefault();
                    imgStudioReadImageFileAsDataUrl(f, imgStudioLoadDataUrlOntoCanvas);
                    imgStudioSetStatus('pasted image to canvas', undefined, false);
                    return;
                }
            }
        }
    });
    const pasteBtn = document.getElementById('img_canvas_paste_btn');
    if (pasteBtn) {
        pasteBtn.addEventListener('click', async () => {
            if (!navigator.clipboard || typeof navigator.clipboard.read !== 'function') {
                imgStudioSetStatus('use Ctrl+V to paste image', undefined, false);
                return;
            }
            try {
                const items = await navigator.clipboard.read();
                for (const item of items) {
                    const imgType = item.types.find((t) => imgStudioIsAllowedMime(t));
                    if (imgType) {
                        const blob = await item.getType(imgType);
                        imgStudioReadImageFileAsDataUrl(blob, imgStudioLoadDataUrlOntoCanvas);
                        imgStudioSetStatus('pasted image to canvas', undefined, false);
                        return;
                    }
                }
                imgStudioSetStatus('no image in clipboard', undefined, false);
            }
            catch (_e) {
                imgStudioSetStatus('use Ctrl+V to paste image', undefined, false);
            }
        });
    }
    const useOutCanvasBtn = document.getElementById('img_canvas_use_out_btn');
    if (useOutCanvasBtn) {
        useOutCanvasBtn.addEventListener('click', () => {
            if (state.imgStudioLastOutputUri)
                imgStudioLoadDataUrlOntoCanvas(state.imgStudioLastOutputUri);
        });
    }
    // Synced range + numeric inputs
    const bindPair = (rangeId, numId, onUser) => {
        const r = document.getElementById(rangeId);
        const n = document.getElementById(numId);
        if (!r || !n)
            return;
        r.addEventListener('input', () => {
            n.value = r.value;
            if (onUser)
                onUser();
        });
        n.addEventListener('input', () => {
            imgStudioSyncSliderPair(rangeId, numId, true);
            if (onUser)
                onUser();
        });
    };
    bindPair('img_steps_range', 'img_steps', () => { state.imgStudioUserEditedSteps = true; imgStudioUpdateGenSettingsSummary(); });
    bindPair('img_cfg_range', 'img_cfg', () => { state.imgStudioUserEditedCfg = true; imgStudioUpdateDimsAndTips(); });
    bindPair('img_strength_range', 'img_edit_strength', () => { state.imgStudioUserEditedStrength = true; imgStudioUpdateInpaintModeBadge(); });
    bindPair('img_stage_denoise_range', 'img_stage_denoise');
    const stageScaleEl = document.getElementById('img_stage_scale');
    if (stageScaleEl)
        stageScaleEl.addEventListener('input', imgStudioUpdateStageTargetRes);
    // Track explicit user edits on clip_skip and guidance_mode so AI Edit plans never clobber them.
    const clipSkipEl = document.getElementById('img_clip_skip');
    if (clipSkipEl) {
        clipSkipEl.addEventListener('input', () => { state.imgStudioUserEditedClipSkip = true; });
        clipSkipEl.addEventListener('change', () => { state.imgStudioUserEditedClipSkip = true; });
    }
    const guidanceModeEl = document.getElementById('img_guidance_mode');
    if (guidanceModeEl) {
        guidanceModeEl.addEventListener('change', () => { state.imgStudioUserEditedGuidanceMode = true; });
    }
    // Workflow Sub-Tabs
    document.querySelectorAll('.img-studio-wf-tab').forEach((btn) => {
        btn.addEventListener('click', () => imgStudioSetWorkflow(btn.getAttribute('data-img-workflow') || 'txt2img'));
    });
    // Sampler <-> Scheduler Coupling
    const samplerSel = document.getElementById('img_sampler');
    const schedSel = document.getElementById('img_scheduler');
    if (samplerSel && schedSel) {
        samplerSel.addEventListener('change', () => {
            state.imgStudioUserEditedSampler = true;
            const info = imgStudioActiveModelInfo();
            const rec = imgStudioRecommendedForModel(info.name, info.rawArch || info.arch);
            const valid = rec.valid_schedulers || [];
            if (!state.imgStudioUserEditedScheduler) {
                if (samplerSel.value === 'ddim' && valid.includes('ddim')) {
                    schedSel.value = 'ddim';
                }
                else if (['dpmpp_2m', 'dpmpp_2m_sde', 'unipc'].includes(samplerSel.value) && (info.arch === 'sd15' || info.arch === 'sdxl') && valid.includes('karras')) {
                    schedSel.value = 'karras';
                }
            }
            imgStudioUpdateGenSettingsSummary();
        });
        schedSel.addEventListener('change', () => { state.imgStudioUserEditedScheduler = true; });
    }
    else if (samplerSel) {
        samplerSel.addEventListener('change', () => { state.imgStudioUserEditedSampler = true; });
    }
    else if (schedSel) {
        schedSel.addEventListener('change', () => { state.imgStudioUserEditedScheduler = true; });
    }
    // Style preset chips
    document.querySelectorAll('[data-style-chip]').forEach((btn) => {
        btn.addEventListener('click', () => {
            const snippet = btn.getAttribute('data-style-chip') || '';
            const ta = document.getElementById('img_prompt');
            if (!ta || !snippet)
                return;
            if (!ta.value.toLowerCase().includes(snippet.toLowerCase())) {
                ta.value = ta.value.trim() ? (ta.value.trim().replace(/,+$/, '') + ', ' + snippet) : snippet;
                imgStudioRefreshPromptMeta();
                ta.focus();
            }
        });
    });
    // Prompt Assist Bar
    const wireAssist = (id, fn) => { const el = document.getElementById(id); if (el)
        el.addEventListener('click', fn); };
    wireAssist('img_assist_enhance_btn', () => imgStudioRunPromptAssist('enhance'));
    wireAssist('img_assist_neg_btn', () => imgStudioRunPromptAssist('negative'));
    wireAssist('img_assist_vars_btn', () => imgStudioRunPromptAssist('variations'));
    wireAssist('img_assist_desc_canvas_btn', () => imgStudioRunPromptAssist('describe', 'canvas'));
    wireAssist('img_assist_desc_out_btn', () => imgStudioRunPromptAssist('describe', 'output'));
    wireAssist('img_assist_plan_btn', () => imgStudioRunPromptAssist('plan_edit', state.imgStudioLastOutputUri ? 'output' : 'canvas'));
    wireAssist('img_ai_edit_plan_only_btn', imgStudioPlanAiEditWorkflowOnly);
    wireAssist('img_agent_chat_run_btn', () => {
        const aiInp = document.getElementById('img_ai_edit_input');
        const instr = aiInp ? aiInp.value.trim() : '';
        imgStudioAgentRun(instr ? { instruction: instr } : {});
    });
    wireAssist('img_agent_send_btn', () => { imgStudioAgentRun({}); });
    wireAssist('img_agent_stop_btn', imgStudioAgentStopRun);
    wireAssist('img_agent_new_chat_btn', () => {
        imgStudioAgentClearLocalUi(true);
        const compEl = document.getElementById('img_agent_composer_input');
        if (compEl) {
            compEl.value = '';
            imgStudioAgentResizeComposer();
            compEl.focus();
        }
    });
    const toggleAgentExpand = () => {
        const tab = document.getElementById('tab-image');
        const nextExp = !(tab && tab.classList.contains('img-agent-expanded'));
        imgStudioAgentSetExpanded(nextExp);
    };
    wireAssist('img_agent_expand_btn', toggleAgentExpand);
    wireAssist('img_agent_layout_toggle_btn', toggleAgentExpand);
    wireAssist('img_agent_show_btn', () => { imgStudioAgentShowPanel(true); });
    wireAssist('img_rail_tab_agent', () => { imgStudioSetRailTab('agent'); });
    wireAssist('img_rail_tab_controls', () => { imgStudioSetRailTab('controls'); });
    imgStudioSetRailTab('agent');
    const agentComposerEl = document.getElementById('img_agent_composer_input');
    if (agentComposerEl) {
        agentComposerEl.addEventListener('input', imgStudioAgentResizeComposer);
        agentComposerEl.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                if (imgStudioAgentState.running) {
                    const txt = agentComposerEl.value.trim();
                    if (txt)
                        imgStudioAgentQueueSteer(txt);
                    return;
                }
                imgStudioAgentRun({});
            }
        });
        agentComposerEl.addEventListener('paste', (ev) => {
            const items = ev.clipboardData && ev.clipboardData.items;
            if (!items)
                return;
            const imgFiles = [];
            for (let i = 0; i < items.length; i++) {
                const it = items[i];
                if (it && it.kind === 'file') {
                    const f = it.getAsFile();
                    if (f && (imgStudioIsAllowedMime(f.type) || (!f.type && /\.bmp$/i.test(String(f.name || '')))))
                        imgFiles.push(f);
                }
            }
            if (imgFiles.length > 0) {
                ev.preventDefault();
                ev.stopPropagation();
                imgStudioAgentAddAttachments(imgFiles);
            }
        });
    }
    const agentSkillsPanel = document.getElementById('img_agent_skills_panel');
    const agentSkillsRefreshBtn = document.getElementById('img_agent_skills_refresh_btn');
    if (agentSkillsRefreshBtn) {
        agentSkillsRefreshBtn.addEventListener('click', (ev) => {
            ev.preventDefault();
            ev.stopPropagation();
            imgStudioAgentFetchSkills();
        });
    }
    wireAssist('img_skill_save_btn', imgStudioAgentSaveSkillFromForm);
    wireAssist('img_skill_clear_btn', imgStudioAgentClearSkillForm);
    if (agentSkillsPanel) {
        agentSkillsPanel.addEventListener('toggle', () => {
            if (agentSkillsPanel.open && !imgStudioAgentSkillsCache.loaded)
                imgStudioAgentFetchSkills();
        });
    }
    imgStudioAgentRenderSkillsList();
    const agentAttachBtn = document.getElementById('img_agent_attach_btn');
    const agentRefFileInp = document.getElementById('img_agent_ref_file');
    if (agentAttachBtn && agentRefFileInp) {
        agentAttachBtn.addEventListener('click', () => agentRefFileInp.click());
        agentRefFileInp.addEventListener('change', () => {
            if (agentRefFileInp.files && agentRefFileInp.files.length > 0)
                imgStudioAgentAddAttachments(agentRefFileInp.files);
            agentRefFileInp.value = '';
        });
    }
    const agentPanelDrop = document.getElementById('img_agent_panel');
    if (agentPanelDrop) {
        const composerBox = agentPanelDrop.querySelector('.img-agent-composer');
        const setDragOver = (on) => {
            if (composerBox)
                composerBox.classList.toggle('drag-over', !!on);
            else
                agentPanelDrop.classList.toggle('drag-over', !!on);
        };
        agentPanelDrop.addEventListener('dragover', (ev) => {
            if (ev.dataTransfer && ev.dataTransfer.types && Array.from(ev.dataTransfer.types).includes('Files')) {
                ev.preventDefault();
                setDragOver(true);
            }
        });
        agentPanelDrop.addEventListener('dragleave', (ev) => {
            if (!ev.relatedTarget || !agentPanelDrop.contains(ev.relatedTarget))
                setDragOver(false);
        });
        agentPanelDrop.addEventListener('drop', (ev) => {
            const files = ev.dataTransfer && ev.dataTransfer.files ? Array.from(ev.dataTransfer.files) : [];
            setDragOver(false);
            if (files.length > 0) {
                ev.preventDefault();
                ev.stopPropagation();
                imgStudioAgentAddAttachments(files);
            }
        });
    }
    wireAssist('img_agent_revert_all_btn', () => { imgStudioAgentCommit('revert', '', null); });
    wireAssist('img_agent_hide_btn', () => { imgStudioAgentShowPanel(false); });
    wireAssist('img_agent_preview_close_btn', imgStudioAgentClosePreview);
    const agentPreviewOverlay = document.getElementById('img_agent_preview_overlay');
    if (agentPreviewOverlay) {
        agentPreviewOverlay.addEventListener('click', (e) => {
            if (e.target === agentPreviewOverlay)
                imgStudioAgentClosePreview();
        });
    }
    wireAssist('img_ai_edit_run_btn', imgStudioRunAutoAiEdit);
    const addRefBtn = document.getElementById('img_ai_edit_add_ref_btn');
    const refFileInp = document.getElementById('img_ai_edit_ref_file');
    if (addRefBtn && refFileInp) {
        addRefBtn.addEventListener('click', () => refFileInp.click());
        refFileInp.addEventListener('change', () => {
            if (refFileInp.files && refFileInp.files.length > 0)
                imgStudioAddExtraRefFiles(refFileInp.files);
            refFileInp.value = '';
        });
    }
    wireAssist('img_ai_edit_clear_btn', () => { imgStudioClearAiEdits({ restoreOriginal: true, preserveRailTab: true }); });
    wireAssist('img_ai_edit_restore_orig_btn', () => { imgStudioClearAiEdits({ restoreOriginal: true, keepChat: true }); });
    wireAssist('img_ai_edit_chat_reset_btn', () => {
        imgStudioResetAiEditChat();
        const inputEl = document.getElementById('img_ai_edit_input');
        if (inputEl)
            inputEl.value = '';
        const statusEl = document.getElementById('img_ai_edit_status');
        if (statusEl) {
            statusEl.textContent = '';
            statusEl.style.color = '';
        }
        if (inputEl)
            inputEl.focus();
    });
    const aiEditInputEl = document.getElementById('img_ai_edit_input');
    if (aiEditInputEl) {
        aiEditInputEl.addEventListener('keydown', (e) => {
            if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
                e.preventDefault();
                imgStudioRunAutoAiEdit();
            }
        });
    }
    wireAssist('img_assist_apply_plan_btn', imgStudioApplyEditPlan);
    wireAssist('img_assist_dismiss_plan_btn', () => {
        const card = document.getElementById('img_assist_plan_card');
        if (card)
            card.classList.remove('visible');
    });
    wireAssist('img_assist_undo_btn', () => {
        const ta = document.getElementById('img_prompt');
        if (ta && state.imgStudioAssistPrevPrompt) {
            ta.value = state.imgStudioAssistPrevPrompt;
            state.imgStudioAssistPrevPrompt = '';
            imgStudioRefreshPromptMeta();
            const uBtn = document.getElementById('img_assist_undo_btn');
            if (uBtn)
                uBtn.style.display = 'none';
        }
    });
    // Match Canvas Size button
    const matchCanvasBtn = document.getElementById('img_match_canvas_btn');
    if (matchCanvasBtn)
        matchCanvasBtn.addEventListener('click', imgStudioMatchCanvasSize);
    // Aspect ratio pills & dimension swap
    document.querySelectorAll('#img_ar_pills [data-ar]').forEach((btn) => {
        btn.addEventListener('click', () => {
            const ar = btn.getAttribute('data-ar');
            const info = imgStudioActiveModelInfo();
            const d = imgStudioArDims(ar, info.arch);
            const wEl = document.getElementById('img_width');
            const hEl = document.getElementById('img_height');
            if (wEl)
                wEl.value = String(d.width);
            if (hEl)
                hEl.value = String(d.height);
            state.imgStudioUserEditedDims = true;
            imgStudioSyncArPills();
        });
    });
    const wInput = document.getElementById('img_width');
    const hInput = document.getElementById('img_height');
    const onDimEdited = () => {
        state.imgStudioUserEditedDims = true;
        imgStudioSyncArPills();
    };
    if (wInput) {
        wInput.addEventListener('input', onDimEdited);
        wInput.addEventListener('change', onDimEdited);
    }
    if (hInput) {
        hInput.addEventListener('input', onDimEdited);
        hInput.addEventListener('change', onDimEdited);
    }
    const swapBtn = document.getElementById('img_swap_dims_btn');
    if (swapBtn && wInput && hInput) {
        swapBtn.addEventListener('click', () => {
            const tmp = wInput.value;
            wInput.value = hInput.value;
            hInput.value = tmp;
            state.imgStudioUserEditedDims = true;
            imgStudioSyncArPills();
        });
    }
    // Seed buttons
    const seedLockBtn = document.getElementById('img_seed_lock_toggle');
    const syncSeedLockUI = () => {
        if (!seedLockBtn)
            return;
        seedLockBtn.classList.toggle('active', state.imgStudioSeedLocked);
        seedLockBtn.setAttribute('aria-pressed', state.imgStudioSeedLocked ? 'true' : 'false');
        seedLockBtn.textContent = state.imgStudioSeedLocked ? '\uD83D\uDD12' : '\uD83D\uDD13';
        seedLockBtn.title = state.imgStudioSeedLocked
            ? 'Seed locked (click to unlock)'
            : 'Lock current seed across edits and regenerations';
    };
    if (seedLockBtn) {
        syncSeedLockUI();
        seedLockBtn.addEventListener('click', () => {
            state.imgStudioSeedLocked = !state.imgStudioSeedLocked;
            if (state.imgStudioSeedLocked) {
                const s = document.getElementById('img_seed');
                if (s) {
                    const cur = imgStudioIntOr(s.value, -1);
                    if (cur < 0) {
                        const pin = (state.imgStudioLastSeed !== null && state.imgStudioLastSeed >= 0)
                            ? state.imgStudioLastSeed
                            : Math.floor(Math.random() * 2147483000);
                        s.value = String(pin);
                    }
                }
            }
            syncSeedLockUI();
            imgStudioSetStatus(state.imgStudioSeedLocked ? 'seed locked' : 'seed unlocked', undefined, false);
        });
    }
    const seedRandBtn = document.getElementById('img_seed_random_btn');
    if (seedRandBtn) {
        seedRandBtn.addEventListener('click', () => {
            const s = document.getElementById('img_seed');
            if (s)
                s.value = '-1';
            if (state.imgStudioSeedLocked) {
                state.imgStudioSeedLocked = false;
                syncSeedLockUI();
            }
        });
    }
    const seedLastBtn = document.getElementById('img_seed_last_btn');
    if (seedLastBtn) {
        seedLastBtn.addEventListener('click', () => {
            const s = document.getElementById('img_seed');
            if (s && state.imgStudioLastSeed !== null)
                s.value = String(state.imgStudioLastSeed);
        });
    }
    const inpaintFillSel = document.getElementById('img_inpaint_fill');
    if (inpaintFillSel)
        inpaintFillSel.addEventListener('change', imgStudioUpdateInpaintModeBadge);
    // Reset defaults
    const resetBtn = document.getElementById('img_reset_defaults_btn');
    if (resetBtn) {
        resetBtn.addEventListener('click', () => {
            const info = imgStudioActiveModelInfo();
            imgStudioResetUserEditedFlags();
            applyImgStudioPreset(info.name, info.rawArch || info.arch, false, true);
            imgStudioSetStatus('reset to defaults', undefined, false);
        });
    }
    // Stage badge toggle
    const stageChk = document.getElementById('img_stage_enable');
    if (stageChk)
        stageChk.addEventListener('change', imgStudioUpdateStageBadge);
    // Quick canvas preprocessor Canny / Threshold toggle
    const preSel = document.getElementById('img_preproc');
    const preCannyRow = document.getElementById('img_preproc_canny_row');
    const preThreshRow = document.getElementById('img_preproc_thresh_row');
    const syncQuickCanny = () => {
        if (preCannyRow && preSel)
            preCannyRow.style.display = preSel.value === 'canny' ? 'flex' : 'none';
        if (preThreshRow && preSel)
            preThreshRow.style.display = preSel.value === 'threshold' ? 'flex' : 'none';
    };
    if (preSel) {
        preSel.addEventListener('change', syncQuickCanny);
        syncQuickCanny();
    }
    const qLow = document.getElementById('img_preproc_low');
    const qLowV = document.getElementById('img_preproc_low_val');
    if (qLow && qLowV)
        qLow.addEventListener('input', () => { qLowV.textContent = qLow.value; });
    const qHigh = document.getElementById('img_preproc_high');
    const qHighV = document.getElementById('img_preproc_high_val');
    if (qHigh && qHighV)
        qHigh.addEventListener('input', () => { qHighV.textContent = qHigh.value; });
    const qThresh = document.getElementById('img_preproc_thresh');
    const qThreshV = document.getElementById('img_preproc_thresh_val');
    if (qThresh && qThreshV)
        qThresh.addEventListener('input', () => { qThreshV.textContent = qThresh.value; });
    const loraAdd = document.getElementById('img_lora_add_btn');
    if (loraAdd)
        loraAdd.addEventListener('click', () => imgStudioAddLoraRow(''));
    const cnAdd = document.getElementById('img_cn_add_btn');
    if (cnAdd)
        cnAdd.addEventListener('click', () => imgStudioAddCnUnit({}));
    const cnEmptyAdd = document.getElementById('img_cn_empty_add_btn');
    if (cnEmptyAdd)
        cnEmptyAdd.addEventListener('click', () => imgStudioAddCnUnit({}));
    const cnAutoMatchBtn = document.getElementById('img_cn_automatch_btn');
    if (cnAutoMatchBtn)
        cnAutoMatchBtn.addEventListener('click', imgStudioAutoMatchControlNets);
    document.querySelectorAll('[data-cn-quick]').forEach((btn) => {
        btn.addEventListener('click', () => {
            const key = btn.getAttribute('data-cn-quick') || 'canny';
            const pre = key === 'inpaint' ? 'none' : key;
            const info = imgStudioActiveModelInfo();
            const bestModel = imgStudioPickBestCnForPreproc(key, info.arch);
            imgStudioAddCnUnit({ model: bestModel, preprocessor: pre });
            imgStudioSetStatus('added ' + key + ' ControlNet unit', undefined, false);
        });
    });
    const embBtn = document.getElementById('img_emb_insert_btn');
    if (embBtn) {
        embBtn.addEventListener('click', () => {
            const s = document.getElementById('img_emb_select');
            if (s && s.value)
                imgStudioInsertEmbeddingTrigger(s.value);
        });
    }
    const errDismiss = document.getElementById('img_error_dismiss_btn');
    if (errDismiss)
        errDismiss.addEventListener('click', () => imgStudioShowError(''));
    // Output actions & Lightbox
    const outImg = document.getElementById('img_output');
    if (outImg)
        outImg.addEventListener('click', imgStudioOpenLightbox);
    const lb = document.getElementById('img_lightbox');
    const lbClose = document.getElementById('img_lightbox_close');
    if (lbClose)
        lbClose.addEventListener('click', imgStudioCloseLightbox);
    if (lb) {
        lb.addEventListener('click', (ev) => {
            if (ev.target === lb)
                imgStudioCloseLightbox();
        });
    }
    document.addEventListener('keydown', (ev) => {
        if (ev.key === 'Escape')
            imgStudioCloseLightbox();
    });
    const sendCanvasBtn = document.getElementById('img_out_send_canvas_btn');
    if (sendCanvasBtn) {
        sendCanvasBtn.addEventListener('click', () => {
            if (state.imgStudioLastOutputUri) {
                imgStudioLoadDataUrlOntoCanvas(state.imgStudioLastOutputUri);
                imgStudioSetStatus('sent output to canvas', undefined, false);
            }
        });
    }
    const useOutCnBtn = document.getElementById('img_out_use_cn_btn');
    if (useOutCnBtn) {
        useOutCnBtn.addEventListener('click', () => {
            if (!state.imgStudioLastOutputUri)
                return;
            const unit = imgStudioAddCnUnit({ image_b64: state.imgStudioLastOutputUri });
            const card = document.querySelector('#img_cn_rows [data-unit-id="' + unit.id + '"]');
            if (card && typeof card.scrollIntoView === 'function')
                card.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
            imgStudioSetStatus('added output to ControlNet stack', undefined, false);
        });
    }
    const copySeedBtn = document.getElementById('img_out_copy_seed_btn');
    if (copySeedBtn) {
        copySeedBtn.addEventListener('click', () => {
            if (state.imgStudioLastSeed !== null)
                imgStudioCopyText(String(state.imgStudioLastSeed), 'seed copied');
        });
    }
    const copyParamsBtn = document.getElementById('img_out_copy_params_btn');
    if (copyParamsBtn) {
        copyParamsBtn.addEventListener('click', () => {
            if (state.imgStudioLastParams)
                imgStudioCopyText(JSON.stringify(state.imgStudioLastParams, null, 2), 'params JSON copied');
        });
    }
    const galleryClrBtn = document.getElementById('img_gallery_clear_btn');
    if (galleryClrBtn) {
        galleryClrBtn.addEventListener('click', () => {
            state.imgStudioGallery = [];
            imgStudioSessionGallery.clear();
            state.imgStudioSelectedGalleryIdx = -1;
            state.imgStudioLastOutputUri = '';
            state.imgStudioLastOutputB64 = '';
            state.imgStudioLastParams = null;
            state.imgStudioLastSeed = null;
            const outImgEl = document.getElementById('img_output');
            const emptyEl = document.getElementById('img_output_empty');
            const dlEl = document.getElementById('img_download_link');
            const dimsEl = document.getElementById('img_out_dims_meta');
            const metaEl = document.getElementById('img_meta_out');
            if (outImgEl) {
                outImgEl.removeAttribute('src');
                outImgEl.style.display = 'none';
            }
            if (emptyEl)
                emptyEl.style.display = '';
            if (dlEl) {
                dlEl.removeAttribute('href');
                dlEl.style.display = 'none';
            }
            if (dimsEl)
                dimsEl.textContent = '—';
            if (metaEl)
                metaEl.textContent = 'No generation yet.';
            imgStudioUpdateCompareView();
            imgStudioSyncOutputButtons();
            imgStudioRenderGallery();
        });
    }
    sc.clrBtn = clrBtn;
    sc.preSel = preSel;
    sc.qHigh = qHigh;
    sc.qLow = qLow;
    sc.qThresh = qThresh;
    sc.wireAssist = wireAssist;
}
