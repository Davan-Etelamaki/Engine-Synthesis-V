import { reqJson } from '../../core/api-sse.js';
import { state } from '../../store/state.js';
import { imgStudioApplyRegionsToMask } from '../core/canvas-tools.js';
import { imgStudioAddCnUnit, imgStudioCnByName, imgStudioCnImpliedPreproc, imgStudioCnIsCompat, imgStudioNormCnControlMode, imgStudioNormCnSource, imgStudioNormRefRegion, imgStudioPickBestCnForPreproc, imgStudioPreprocIsReady, imgStudioReconcileCnUnitsForArch, imgStudioRenderCnUnits, imgStudioRenderMaskOverlay, imgStudioSanitizeRefName, imgStudioUpdateCnCount } from '../core/controlnet.js';
import { imgStudioActiveModelInfo, imgStudioAddLoraRow, imgStudioArchLabel, imgStudioHasManualMask, imgStudioIntOr, imgStudioNormArch, imgStudioNumOr, imgStudioRecommendedForModel, imgStudioRefreshPromptMeta, imgStudioSetStatus, imgStudioSetWorkflow, imgStudioSyncSliderPair, imgStudioUpdateCtaLabel, imgStudioUpdateDimsAndTips, imgStudioUpdateGenSettingsSummary, imgStudioUpdateLoraCount, imgStudioUpdateSchedulerOptions } from '../core/core.js';
import { imgStudioRenderAiEditRefs } from './layers-compose.js';
import { imgStudioApplyMaskShapesToMask } from './layers-render.js';

// ---------- Prompt Productivity & Assist ----------
export function imgStudioExpandWildcards(text, seedVal) {
    let s = String(text || '');
    let rngState = (imgStudioIntOr(seedVal, 0) >>> 0) || 1;
    const nextRand = () => {
        rngState = (rngState + 0x6D2B79F5) >>> 0;
        let t = Math.imul(rngState ^ (rngState >>> 15), 1 | rngState);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    const re = /\{([^{}]+)\}/;
    let guard = 0;
    while (re.test(s) && guard < 32) {
        s = s.replace(re, (_m, inner) => {
            const opts = String(inner).split('|');
            if (opts.length <= 1)
                return opts[0] || '';
            const idx = Math.floor(nextRand() * opts.length);
            return opts[idx] !== undefined ? opts[idx] : opts[0];
        });
        guard++;
    }
    return s;
}
export function imgStudioAdjustEmphasis(ta, delta) {
    if (!ta)
        return;
    const val = ta.value;
    let start = ta.selectionStart;
    let end = ta.selectionEnd;
    if (start === end) {
        let l = start;
        let r = end;
        while (l > 0 && !/[\s,]/.test(val[l - 1]))
            l--;
        while (r < val.length && !/[\s,]/.test(val[r]))
            r++;
        start = l;
        end = r;
    }
    const sel = val.slice(start, end);
    if (!sel.trim())
        return;
    const trimmed = sel.trim();
    const lead = sel.slice(0, sel.indexOf(trimmed));
    const trail = sel.slice(sel.indexOf(trimmed) + trimmed.length);
    let replacement = '';
    const m = trimmed.match(/^\((.+):([0-9]+(?:\.[0-9]+)?)\)$/);
    if (m) {
        const inner = m[1];
        const nextW = Math.round((parseFloat(m[2]) + delta) * 10) / 10;
        const clamped = Math.max(0.1, Math.min(2.0, nextW));
        replacement = Math.abs(clamped - 1.0) < 0.001 ? inner : ('(' + inner + ':' + clamped.toFixed(1) + ')');
    }
    else {
        const nextW = Math.round((1.0 + delta) * 10) / 10;
        replacement = '(' + trimmed + ':' + Math.max(0.1, Math.min(2.0, nextW)).toFixed(1) + ')';
    }
    ta.value = val.slice(0, start) + lead + replacement + trail + val.slice(end);
    const ns = start + lead.length;
    ta.selectionStart = ns;
    ta.selectionEnd = ns + replacement.length;
}
export async function imgStudioCheckPromptAssistStatus() {
    const chip = document.getElementById('img_assist_status_chip');
    try {
        const st = await reqJson('/v1/image/prompt-assist/status', 'GET');
        state.imgStudioAssistStatus = {
            configured: !!(st && st.configured),
            model: (st && st.model) ? String(st.model) : '',
            supports_vision: !!(st && st.supports_vision),
        };
    }
    catch (_e) {
        state.imgStudioAssistStatus = { configured: false, model: '', supports_vision: false };
    }
    if (chip) {
        if (state.imgStudioAssistStatus.configured) {
            chip.className = 'img-studio-assist-chip online';
            chip.textContent = 'Assistant: ' + (state.imgStudioAssistStatus.model || 'ready') + (state.imgStudioAssistStatus.supports_vision ? ' · vision' : '');
        }
        else {
            chip.className = 'img-studio-assist-chip';
            chip.textContent = 'Assistant: unconfigured';
        }
    }
}
export function imgStudioRenderAssistVariations(variations) {
    const box = document.getElementById('img_assist_variations');
    if (!box)
        return;
    box.innerHTML = '';
    if (!Array.isArray(variations) || variations.length === 0) {
        box.style.display = 'none';
        return;
    }
    variations.slice(0, 3).forEach((v, idx) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'img-studio-var-chip';
        btn.textContent = 'Var ' + (idx + 1) + ': ' + String(v);
        btn.addEventListener('click', () => {
            const ta = document.getElementById('img_prompt');
            if (ta) {
                state.imgStudioAssistPrevPrompt = ta.value;
                ta.value = String(v);
                imgStudioRefreshPromptMeta();
                const uBtn = document.getElementById('img_assist_undo_btn');
                if (uBtn)
                    uBtn.style.display = 'inline-flex';
            }
            box.style.display = 'none';
            imgStudioSetStatus('applied variation #' + (idx + 1), undefined, false);
        });
        box.appendChild(btn);
    });
    box.style.display = 'flex';
}
export function imgStudioApplyEditPlan() {
    const plan = state.imgStudioAssistLastPlan;
    if (!plan)
        return;
    const setNum = (id, rangeId, val) => {
        const el = document.getElementById(id);
        if (el && Number.isFinite(Number(val))) {
            el.value = String(val);
            if (rangeId)
                imgStudioSyncSliderPair(rangeId, id, true);
        }
    };
    if (plan.prompt) {
        const ta = document.getElementById('img_prompt');
        if (ta) {
            state.imgStudioAssistPrevPrompt = ta.value;
            ta.value = String(plan.prompt);
            imgStudioRefreshPromptMeta();
            const uBtn = document.getElementById('img_assist_undo_btn');
            if (uBtn)
                uBtn.style.display = 'inline-flex';
        }
    }
    if (plan.negative_prompt && !state.imgStudioUserEditedNegPrompt) {
        const nta = document.getElementById('img_neg_prompt');
        if (nta)
            nta.value = String(plan.negative_prompt);
    }
    const info = imgStudioActiveModelInfo();
    const rec = imgStudioRecommendedForModel(info.name, info.rawArch || info.arch);
    const sp = plan.suggested_params && typeof plan.suggested_params === 'object' ? plan.suggested_params : {};
    if (sp.strength !== undefined && !state.imgStudioUserEditedStrength) {
        setNum('img_edit_strength', 'img_strength_range', sp.strength);
    }
    let appliedCfg = sp.cfg_scale;
    let appliedSteps = sp.steps;
    if (rec.is_distilled && info.arch === 'qwen_image_21') {
        if (!state.imgStudioUserEditedCfg)
            appliedCfg = 1.0;
    }
    else if (!rec.is_distilled && (info.arch === 'sd15' || info.arch === 'sdxl')) {
        if (appliedCfg === undefined || appliedCfg === null || !Number.isFinite(Number(appliedCfg)) || Number(appliedCfg) < 3.0)
            appliedCfg = rec.cfg_scale;
        if (appliedSteps === undefined || appliedSteps === null || !Number.isFinite(Number(appliedSteps)) || Number(appliedSteps) < 12)
            appliedSteps = rec.steps;
    }
    if (!state.imgStudioUserEditedCfg && appliedCfg !== undefined && appliedCfg !== null && Number.isFinite(Number(appliedCfg)))
        setNum('img_cfg', 'img_cfg_range', appliedCfg);
    if (!state.imgStudioUserEditedSteps && appliedSteps !== undefined && appliedSteps !== null && Number.isFinite(Number(appliedSteps)))
        setNum('img_steps', 'img_steps_range', appliedSteps);
    let appliedClipSkip = null;
    if (!state.imgStudioUserEditedClipSkip && rec.supports_clip_skip && sp.clip_skip !== undefined && sp.clip_skip !== null && Number.isFinite(Number(sp.clip_skip))) {
        const clipEl = document.getElementById('img_clip_skip');
        if (clipEl) {
            const clampedClip = Math.max(0, Math.min(12, Math.round(Number(sp.clip_skip))));
            clipEl.value = String(clampedClip);
            appliedClipSkip = clampedClip;
        }
    }
    if (typeof imgStudioUpdateSchedulerOptions === 'function')
        imgStudioUpdateSchedulerOptions();
    const validScheds = Array.isArray(rec.valid_schedulers)
        ? rec.valid_schedulers.map((x) => String(x).trim().toLowerCase())
        : [];
    const selectMatchOpt = (selId, rawVal, allowDisabled, allowedVals) => {
        const sel = document.getElementById(selId);
        if (!sel || !rawVal)
            return false;
        const rawLow = String(rawVal).trim().toLowerCase();
        const target = rawLow.replace(/[\s-]+/g, '_');
        const hit = Array.from(sel.options).find((o) => {
            if (!allowDisabled && o.disabled)
                return false;
            const ov = String(o.value || '').trim().toLowerCase();
            if (Array.isArray(allowedVals) && allowedVals.length > 0 && !allowedVals.includes(ov))
                return false;
            return ov === target || ov === rawLow;
        });
        if (hit) {
            sel.value = hit.value;
            return true;
        }
        return false;
    };
    const normGuidanceMode = (raw) => {
        const k = String(raw || '').trim().toLowerCase().replace(/[\s-]+/g, '_');
        if (k === 'standard' || k === 'cfg_rescale')
            return 'cfg';
        if (k === 'cfg_zero' || k === 'cfg-zero-star')
            return 'cfg_zero_star';
        return k;
    };
    let appliedGuidanceMode = '';
    if (!state.imgStudioUserEditedGuidanceMode && sp.guidance_mode && selectMatchOpt('img_guidance_mode', normGuidanceMode(sp.guidance_mode), false, null)) {
        const gmEl = document.getElementById('img_guidance_mode');
        appliedGuidanceMode = gmEl ? String(gmEl.value || '') : '';
    }
    if (!state.imgStudioUserEditedSampler && sp.sampler)
        selectMatchOpt('img_sampler', sp.sampler, true, null);
    const schedSel = document.getElementById('img_scheduler');
    if (!state.imgStudioUserEditedScheduler) {
        const matchedSched = sp.scheduler ? selectMatchOpt('img_scheduler', sp.scheduler, false, validScheds) : false;
        if (schedSel && !matchedSched) {
            if (!selectMatchOpt('img_scheduler', rec.scheduler, false, validScheds)) {
                const firstValid = Array.from(schedSel.options).find((o) => {
                    if (o.disabled)
                        return false;
                    const ov = String(o.value || '').trim().toLowerCase();
                    return validScheds.length === 0 || validScheds.includes(ov);
                });
                if (firstValid)
                    schedSel.value = firstValid.value;
            }
        }
    }
    const userHasManualMask = imgStudioHasManualMask();
    const editModeLow = String(plan.edit_mode || '').trim().toLowerCase();
    const mp = plan.mask_params && typeof plan.mask_params === 'object' ? plan.mask_params : null;
    if (mp) {
        if (!state.imgStudioUserEditedFeather && mp.feather !== undefined && mp.feather !== null && Number.isFinite(Number(mp.feather))) {
            const fv = Math.max(0, Math.min(32, Math.round(Number(mp.feather))));
            const mf = document.getElementById('img_mask_feather');
            const mfv = document.getElementById('img_mask_feather_val');
            if (mf)
                mf.value = String(fv);
            if (mfv)
                mfv.textContent = fv + 'px';
        }
        if (mp.expand !== undefined && mp.expand !== null && Number.isFinite(Number(mp.expand))) {
            const ev = Math.max(-32, Math.min(32, Math.round(Number(mp.expand))));
            const me = document.getElementById('img_mask_expand');
            const mev = document.getElementById('img_mask_expand_val');
            if (me)
                me.value = String(ev);
            if (mev)
                mev.textContent = ev + 'px';
        }
        if (!userHasManualMask && mp.invert_mask !== undefined) {
            const mi = document.getElementById('img_mask_invert_server');
            if (mi)
                mi.checked = !!mp.invert_mask;
        }
        else if (!userHasManualMask && mp.invert_mask === undefined && (editModeLow === 'inpaint' || editModeLow === 'img2img')) {
            const mi = document.getElementById('img_mask_invert_server');
            if (mi)
                mi.checked = false;
        }
        if (mp.inpaint_fill) {
            const fillKey = String(mp.inpaint_fill).trim().toLowerCase().replace(/[\s-]+/g, '_');
            const normFill = (fillKey === 'fill' || fillKey === 'blur')
                ? 'fill_blur'
                : (fillKey === 'noise' ? 'latent_noise' : fillKey);
            selectMatchOpt('img_inpaint_fill', normFill, false, null);
        }
        else if (!userHasManualMask && editModeLow === 'inpaint') {
            selectMatchOpt('img_inpaint_fill', 'original', false, null);
        }
        if (mp.inpaint_full_res !== undefined) {
            const fr = document.getElementById('img_inpaint_full_res');
            if (fr)
                fr.value = mp.inpaint_full_res ? '1' : '0';
        }
        else if (!userHasManualMask && editModeLow === 'inpaint') {
            const fr = document.getElementById('img_inpaint_full_res');
            if (fr)
                fr.value = '0';
        }
        if (mp.inpaint_full_res_padding !== undefined && mp.inpaint_full_res_padding !== null && Number.isFinite(Number(mp.inpaint_full_res_padding))) {
            const pv = Math.max(0, Math.min(256, Math.round(Number(mp.inpaint_full_res_padding))));
            const padEl = document.getElementById('img_inpaint_padding');
            if (padEl)
                padEl.value = String(pv);
        }
    }
    else if (!userHasManualMask && editModeLow === 'inpaint') {
        const mi = document.getElementById('img_mask_invert_server');
        if (mi)
            mi.checked = false;
        selectMatchOpt('img_inpaint_fill', 'original', false, null);
        const fr = document.getElementById('img_inpaint_full_res');
        if (fr)
            fr.value = '0';
    }
    else if (!userHasManualMask && editModeLow === 'img2img') {
        const mi = document.getElementById('img_mask_invert_server');
        if (mi)
            mi.checked = false;
    }
    let aiMaskRegionCount = 0;
    let maskCanvasMissingWarn = false;
    const rawPlanRegions = Array.isArray(plan.regions) ? plan.regions : [];
    const localizedPlanRegions = rawPlanRegions.filter((rg) => {
        const nr = imgStudioNormRefRegion(rg);
        return nr ? ((nr.x2 - nr.x1) * (nr.y2 - nr.y1) < 0.95) : false;
    });
    const rawPlanMaskShapes = Array.isArray(plan.mask_shapes) ? plan.mask_shapes : [];
    const planMaskShapes = rawPlanMaskShapes.filter((sh) => {
        if (!sh || typeof sh !== 'object')
            return false;
        const st = String(sh.type || sh.shape || 'rect').trim().toLowerCase();
        const num = (v, fb) => Number.isFinite(Number(v)) ? Number(v) : fb;
        if (st === 'ellipse' || st === 'circle') {
            const rx = Math.max(0, Math.min(0.5, sh.rx !== undefined ? num(sh.rx, num(sh.r, 0.25)) : (num(sh.w, 0.5) / 2)));
            const ry = Math.max(0, Math.min(0.5, sh.ry !== undefined ? num(sh.ry, num(sh.r, 0.25)) : (num(sh.h, 0.5) / 2)));
            if (rx <= 0 || ry <= 0)
                return false;
            if ((Math.PI * rx * ry) >= 0.70 || (2 * rx) * (2 * ry) >= 0.90)
                return false;
        }
        else if (st === 'polygon' && Array.isArray(sh.points) && sh.points.length >= 3) {
            let sum = 0;
            for (let i = 0; i < sh.points.length; i++) {
                const p0 = sh.points[i];
                const p1 = sh.points[(i + 1) % sh.points.length];
                const x0 = Array.isArray(p0) ? num(p0[0], 0) : num(p0 && p0.x, 0);
                const y0 = Array.isArray(p0) ? num(p0[1], 0) : num(p0 && p0.y, 0);
                const x1 = Array.isArray(p1) ? num(p1[0], 0) : num(p1 && p1.x, 0);
                const y1 = Array.isArray(p1) ? num(p1[1], 0) : num(p1 && p1.y, 0);
                sum += x0 * y1 - x1 * y0;
            }
            if (Math.abs(sum) * 0.5 >= 0.85)
                return false;
        }
        else if ((st === 'rect' || st === 'round_rect') && localizedPlanRegions.length > 0) {
            const x1 = (sh.x1 !== undefined && sh.x2 !== undefined) ? num(sh.x1, 0) : num(sh.x, 0);
            const y1 = (sh.x1 !== undefined && sh.x2 !== undefined) ? num(sh.y1, 0) : num(sh.y, 0);
            const x2 = (sh.x1 !== undefined && sh.x2 !== undefined) ? num(sh.x2, 1) : (x1 + num(sh.w, num(sh.width, 1)));
            const y2 = (sh.x1 !== undefined && sh.x2 !== undefined) ? num(sh.y2, 1) : (y1 + num(sh.h, num(sh.height, 1)));
            if (Math.abs(x2 - x1) * Math.abs(y2 - y1) >= 0.95)
                return false;
        }
        return true;
    });
    const planRegions = (localizedPlanRegions.length > 0 || rawPlanMaskShapes.length > 0)
        ? localizedPlanRegions
        : rawPlanRegions;
    if (!userHasManualMask && (planRegions.length > 0 || planMaskShapes.length > 0)) {
        const mainCanvas = document.getElementById('img_canvas');
        if (!mainCanvas || mainCanvas.width <= 0 || mainCanvas.height <= 0) {
            maskCanvasMissingWarn = true;
        }
        else {
            const mfEl = document.getElementById('img_mask_feather');
            const serverFeatherVal = mfEl
                ? imgStudioIntOr(mfEl.value, 0)
                : ((mp && mp.feather !== undefined && Number.isFinite(Number(mp.feather))) ? Math.round(Number(mp.feather)) : 0);
            const featherOpt = (mp && mp.feather !== undefined && Number.isFinite(Number(mp.feather))) ? Number(mp.feather) : undefined;
            const applyOpts = { serverFeatherActive: serverFeatherVal > 0 };
            if (featherOpt !== undefined)
                applyOpts.featherPx = featherOpt;
            if (planMaskShapes.length > 0 && typeof imgStudioApplyMaskShapesToMask === 'function') {
                // Keep invert: false here because #img_mask_invert_server handles server-side inversion.
                aiMaskRegionCount += imgStudioApplyMaskShapesToMask(planMaskShapes, {
                    ...applyOpts,
                    append: false,
                    invert: false,
                });
            }
            if (aiMaskRegionCount === 0 && planRegions.length > 0)
                aiMaskRegionCount += imgStudioApplyRegionsToMask(planRegions, applyOpts);
            if (aiMaskRegionCount > 0) {
                imgStudioSetWorkflow('inpaint');
            }
        }
    }
    else if (!userHasManualMask && state.imgStudioAutoMaskApplied && planRegions.length === 0 && planMaskShapes.length === 0 && editModeLow === 'img2img') {
        if (state.imgStudioMaskCtx && state.imgStudioMaskBuf)
            state.imgStudioMaskCtx.clearRect(0, 0, state.imgStudioMaskBuf.width, state.imgStudioMaskBuf.height);
        state.imgStudioAutoMaskApplied = false;
        state.imgStudioMaskDirty = true;
        if (!(mp && mp.invert_mask !== undefined)) {
            const mi = document.getElementById('img_mask_invert_server');
            if (mi)
                mi.checked = false;
        }
        imgStudioRenderMaskOverlay();
        imgStudioSetWorkflow('img2img');
    }
    else if (!userHasManualMask && state.imgStudioAutoMaskApplied && (editModeLow === 'inpaint' || editModeLow === 'composite')) {
        imgStudioSetWorkflow('inpaint');
    }
    imgStudioReconcileCnUnitsForArch(info.arch);
    let skippedIncompatCn = false;
    const appliedCnPres = [];
    const rawCnList = Array.isArray(plan.suggested_controlnets)
        ? plan.suggested_controlnets
        : (plan.suggested_controlnet && typeof plan.suggested_controlnet === 'object' ? [plan.suggested_controlnet] : []);
    let disabledAnyCn = false;
    state.imgStudioCnUnits.forEach((u) => {
        if (u.auto_planned && u.enabled) {
            u.enabled = false;
            disabledAnyCn = true;
        }
    });
    if (rawCnList.length === 0) {
        if (disabledAnyCn) {
            imgStudioRenderCnUnits();
            imgStudioUpdateCnCount();
        }
    }
    else {
        const usedUnits = new Set();
        rawCnList.forEach((sc) => {
            if (!sc || typeof sc !== 'object')
                return;
            let pre = String(sc.preprocessor || '').trim().toLowerCase();
            if (pre === 'none') {
                state.imgStudioCnUnits.forEach((u) => {
                    if (u.auto_planned && u.enabled) {
                        u.enabled = false;
                        disabledAnyCn = true;
                    }
                });
                return;
            }
            if (!pre || appliedCnPres.length >= 2)
                return;
            let modelName = '';
            if (!imgStudioPreprocIsReady(pre)) {
                skippedIncompatCn = true;
                return;
            }
            if (appliedCnPres.includes(pre))
                return;
            if (sc.model) {
                const scEntry = imgStudioCnByName(sc.model);
                const scArch = scEntry ? imgStudioNormArch(scEntry.arch, scEntry.name) : 'unknown';
                if (scEntry && imgStudioCnIsCompat(scArch, info.arch) === 'compatible') {
                    modelName = scEntry.name;
                }
            }
            if (!modelName) {
                modelName = imgStudioPickBestCnForPreproc(pre, info.arch);
            }
            const implied = imgStudioCnImpliedPreproc(modelName);
            if (implied && !imgStudioPreprocIsReady(implied)) {
                modelName = imgStudioPickBestCnForPreproc(pre, info.arch);
                const retryImplied = imgStudioCnImpliedPreproc(modelName);
                if (retryImplied && !imgStudioPreprocIsReady(retryImplied))
                    modelName = '';
            }
            const existing = state.imgStudioCnUnits.find((u) => u.preprocessor === pre && !usedUnits.has(u));
            if (modelName) {
                const weight = Number.isFinite(Number(sc.weight)) ? Math.max(0, Math.min(2, Number(sc.weight))) : 0.8;
                const gStart = Number.isFinite(Number(sc.guidance_start)) ? Math.max(0, Math.min(1, Number(sc.guidance_start))) : 0.0;
                const gEnd = Number.isFinite(Number(sc.guidance_end)) ? Math.max(0, Math.min(1, Number(sc.guidance_end))) : 1.0;
                const cMode = imgStudioNormCnControlMode(sc.control_mode);
                const cSource = imgStudioNormCnSource(sc.source);
                if (existing) {
                    const sourceChanged = imgStudioNormCnSource(existing.source) !== cSource;
                    existing.enabled = true;
                    existing.model = modelName;
                    existing.weight = weight;
                    existing.guidance_start = gStart;
                    existing.guidance_end = gEnd;
                    existing.control_mode = cMode;
                    existing.source = cSource;
                    if (existing.auto_planned || sourceChanged) {
                        existing.image_b64 = '';
                        existing.preview_b64 = '';
                    }
                    usedUnits.add(existing);
                }
                else {
                    const created = imgStudioAddCnUnit({
                        model: modelName,
                        preprocessor: pre,
                        weight: weight,
                        guidance_start: gStart,
                        guidance_end: gEnd,
                        control_mode: cMode,
                        source: cSource,
                        image_b64: '',
                    });
                    if (created) {
                        created.auto_planned = true;
                        created.image_b64 = '';
                        usedUnits.add(created);
                    }
                }
                appliedCnPres.push(pre);
            }
            else {
                skippedIncompatCn = true;
                if (existing && existing.enabled)
                    existing.enabled = false;
            }
        });
        imgStudioRenderCnUnits();
        imgStudioUpdateCnCount();
    }
    const appliedLoras = [];
    const suggestedLoras = Array.isArray(plan.suggested_loras) ? plan.suggested_loras : [];
    const loraHost = document.getElementById('img_lora_rows');
    if (loraHost) {
        let loraChanged = false;
        Array.from(loraHost.querySelectorAll('.img-studio-lora-row')).forEach((row) => {
            if (row.dataset && row.dataset['autoPlanned'] === '1') {
                const en = row.querySelector('[data-role="lora-enabled"]');
                if (en && en.checked) {
                    en.checked = false;
                    row.style.opacity = '0.55';
                    loraChanged = true;
                }
            }
        });
        if (suggestedLoras.length > 0) {
            const installedSet = new Set((Array.isArray(state.imgStudioLoras) ? state.imgStudioLoras : [])
                .map((l) => (l && l.name ? String(l.name) : ''))
                .filter(Boolean));
            const seenLoraNames = new Set();
            suggestedLoras.forEach((sl) => {
                if (!sl || typeof sl !== 'object')
                    return;
                const lName = String(sl.name || '').trim();
                if (!lName || seenLoraNames.has(lName) || !installedSet.has(lName))
                    return;
                seenLoraNames.add(lName);
                const hasW = sl.weight !== undefined && sl.weight !== null && String(sl.weight).trim() !== '';
                const rawW = hasW ? Number(sl.weight) : NaN;
                const w = Number.isFinite(rawW) ? Math.max(0, Math.min(2, rawW)) : 0.7;
                const rowsNow = Array.from(loraHost.querySelectorAll('.img-studio-lora-row'));
                let targetRow = rowsNow.find((row) => {
                    const sel = row.querySelector('[data-role="lora-name"]');
                    return sel && sel.value === lName;
                });
                if (!targetRow) {
                    imgStudioAddLoraRow(lName);
                    const rowsAfter = Array.from(loraHost.querySelectorAll('.img-studio-lora-row'));
                    targetRow = rowsAfter[rowsAfter.length - 1];
                    if (targetRow && targetRow.dataset)
                        targetRow.dataset['autoPlanned'] = '1';
                }
                if (targetRow) {
                    const en = targetRow.querySelector('[data-role="lora-enabled"]');
                    if (en) {
                        en.checked = true;
                        targetRow.style.opacity = '1';
                    }
                    const wInp = targetRow.querySelector('[data-role="lora-weight"]');
                    if (wInp) {
                        wInp.value = String(w);
                        wInp.dispatchEvent(new Event('input'));
                    }
                    appliedLoras.push(lName);
                    loraChanged = true;
                }
            });
        }
        if (loraChanged)
            imgStudioUpdateLoraCount();
    }
    imgStudioUpdateGenSettingsSummary();
    imgStudioUpdateDimsAndTips();
    imgStudioUpdateCtaLabel();
    const archLbl = imgStudioArchLabel(info.arch, info.name);
    const stepsEl = document.getElementById('img_steps');
    const cfgEl = document.getElementById('img_cfg');
    const strEl = document.getElementById('img_edit_strength');
    const invEl = document.getElementById('img_mask_invert_server');
    const isInv = !!(invEl && invEl.checked);
    const summaryParts = [];
    const finalSteps = (stepsEl && stepsEl.value !== '')
        ? imgStudioIntOr(stepsEl.value, rec.steps)
        : (Number.isFinite(Number(appliedSteps)) ? Math.round(Number(appliedSteps)) : rec.steps);
    if (Number.isFinite(finalSteps) && finalSteps > 0)
        summaryParts.push(finalSteps + ' steps');
    const finalCfg = (cfgEl && cfgEl.value !== '')
        ? imgStudioNumOr(cfgEl.value, rec.cfg_scale)
        : (Number.isFinite(Number(appliedCfg)) ? Number(appliedCfg) : rec.cfg_scale);
    if (Number.isFinite(finalCfg))
        summaryParts.push('CFG ' + (Number.isInteger(finalCfg) ? String(finalCfg) : finalCfg.toFixed(1).replace(/\.0$/, '')));
    if (strEl && strEl.value !== '' && Number.isFinite(Number(strEl.value)))
        summaryParts.push('str ' + Number(strEl.value).toFixed(2));
    else if (sp.strength !== undefined && Number.isFinite(Number(sp.strength)))
        summaryParts.push('str ' + Number(sp.strength).toFixed(2));
    if (appliedClipSkip !== null && appliedClipSkip > 0)
        summaryParts.push('clip ' + appliedClipSkip);
    if (appliedGuidanceMode && appliedGuidanceMode !== 'cfg')
        summaryParts.push(appliedGuidanceMode);
    if (aiMaskRegionCount > 0)
        summaryParts.push('AI mask (' + aiMaskRegionCount + ' region' + (aiMaskRegionCount === 1 ? '' : 's') + (isInv ? ', inv' : '') + ')');
    else if (userHasManualMask)
        summaryParts.push('manual mask' + (isInv ? ' (inv)' : ''));
    if (appliedCnPres.length > 0)
        summaryParts.push('CN ' + appliedCnPres.join('+'));
    else if (skippedIncompatCn)
        summaryParts.push('CN skipped');
    if (appliedLoras.length > 0)
        summaryParts.push('LoRA ' + appliedLoras.join('+'));
    if (maskCanvasMissingWarn)
        summaryParts.push('mask skipped (canvas 0×0)');
    const aiStatusEl = document.getElementById('img_ai_edit_status');
    const wfLabel = state.imgStudioWorkflow === 'inpaint' ? 'inpaint' : 'edit';
    if (aiStatusEl) {
        aiStatusEl.textContent = archLbl + ' ' + wfLabel + (summaryParts.length ? (': ' + summaryParts.join(' · ')) : '');
        aiStatusEl.style.color = maskCanvasMissingWarn ? '#fca5a5' : '';
    }
    const card = document.getElementById('img_assist_plan_card');
    if (card)
        card.classList.remove('visible');
    if (maskCanvasMissingWarn)
        imgStudioSetStatus('Cannot apply AI mask: canvas is 0×0', undefined, true);
    else
        imgStudioSetStatus(skippedIncompatCn ? 'applied edit plan (skipped incompatible ControlNet)' : 'applied edit plan', undefined, false);
}
export function imgStudioFormatPassHistory(entries, maxBytes) {
    const limit = (Number.isFinite(Number(maxBytes)) && Number(maxBytes) > 0) ? Math.floor(Number(maxBytes)) : 1800;
    if (!Array.isArray(entries) || entries.length === 0)
        return '';
    const enc = (typeof TextEncoder !== 'undefined') ? new TextEncoder() : null;
    const utf8Len = (s) => {
        if (enc)
            return enc.encode(s).length;
        let n = 0;
        for (let i = 0; i < s.length; i++) {
            const c = s.charCodeAt(i);
            if (c < 0x80)
                n += 1;
            else if (c < 0x800)
                n += 2;
            else if (c >= 0xd800 && c <= 0xdbff && i + 1 < s.length) {
                n += 4;
                i++;
            }
            else
                n += 3;
        }
        return n;
    };
    const truncateUtf8 = (s, maxB) => {
        if (utf8Len(s) <= maxB)
            return s;
        const suffix = '...';
        if (maxB < utf8Len(suffix)) {
            let out = '';
            let used = 0;
            for (const ch of s) {
                const b = utf8Len(ch);
                if (used + b > maxB)
                    break;
                out += ch;
                used += b;
            }
            return out;
        }
        const target = maxB - utf8Len(suffix);
        let out = '';
        let used = 0;
        for (const ch of s) {
            const b = utf8Len(ch);
            if (used + b > target)
                break;
            out += ch;
            used += b;
        }
        return out + suffix;
    };
    const parts = entries.map((e, idx) => {
        if (!e || typeof e !== 'object')
            return '';
        const pNum = Number.isFinite(Number(e.pass)) ? Math.round(Number(e.pass)) : (idx + 1);
        let rawText = String(e.summary || e.prompt || '').replace(/\s+/g, ' ').trim();
        if (rawText.length > 400) {
            let capped = '';
            for (const ch of rawText) {
                if (capped.length + ch.length > 397)
                    break;
                capped += ch;
            }
            rawText = capped + '...';
        }
        return rawText ? ('Pass ' + pNum + ': ' + rawText) : ('Pass ' + pNum);
    }).filter(Boolean);
    if (parts.length === 0)
        return '';
    const sep = ' | ';
    const full = parts.join(sep);
    if (utf8Len(full) <= limit)
        return full;
    const kept = [];
    let usedBytes = 0;
    const sepBytes = utf8Len(sep);
    for (let i = parts.length - 1; i >= 0; i--) {
        const p = parts[i];
        const addBytes = utf8Len(p) + (kept.length > 0 ? sepBytes : 0);
        if (usedBytes + addBytes > limit)
            break;
        kept.unshift(p);
        usedBytes += addBytes;
    }
    if (kept.length > 0)
        return kept.join(sep);
    return truncateUtf8(parts[parts.length - 1], limit);
}
export const IMG_STUDIO_MAX_EXTRA_REFS = 4;
export const IMG_STUDIO_MAX_NAMED_REFS = 12;
export const IMG_STUDIO_AI_EDIT_MAX_TURNS = 50;
export function imgStudioPushAiEditTurn(turn) {
    if (!Array.isArray(state.imgStudioAiEditChat.turns))
        state.imgStudioAiEditChat.turns = [];
    state.imgStudioAiEditChat.turns.push(turn);
    if (state.imgStudioAiEditChat.turns.length > IMG_STUDIO_AI_EDIT_MAX_TURNS) {
        state.imgStudioAiEditChat.turns.splice(0, state.imgStudioAiEditChat.turns.length - IMG_STUDIO_AI_EDIT_MAX_TURNS);
    }
}
export function imgStudioNormWorkflowPlan(raw) {
    if (!Array.isArray(raw))
        return [];
    const allowedStatus = ['pending', 'active', 'done', 'skipped', 'failed'];
    return raw.slice(0, 12).map((s, idx) => {
        if (!s || typeof s !== 'object')
            return null;
        const stLow = String(s.status || 'pending').trim().toLowerCase();
        return {
            step: (Number.isFinite(Number(s.step)) && Number(s.step) > 0) ? Math.round(Number(s.step)) : (idx + 1),
            title: String(s.title || ('Step ' + (idx + 1))).trim().slice(0, 120),
            goal: String(s.goal || '').trim().slice(0, 240),
            edit_mode: String(s.edit_mode || '').trim().toLowerCase().slice(0, 32),
            base_image: String(s.base_image || '').trim().slice(0, 48),
            save_as: String(s.save_as || '').trim().slice(0, 48),
            status: allowedStatus.includes(stLow) ? stLow : 'pending',
        };
    }).filter(Boolean);
}
export function imgStudioApplyWorkflowPlanFromRes(res) {
    if (!res || !Array.isArray(res.workflow_plan))
        return false;
    state.imgStudioAiEditChat.workflowPlan = imgStudioNormWorkflowPlan(res.workflow_plan);
    const activeIdx = state.imgStudioAiEditChat.workflowPlan.findIndex((s) => s.status === 'active');
    if (activeIdx >= 0) {
        state.imgStudioAiEditChat.currentStepIndex = activeIdx;
    }
    else if (Number.isFinite(Number(res.current_step_index)) && Number(res.current_step_index) >= 0) {
        state.imgStudioAiEditChat.currentStepIndex = Math.min(Math.max(0, state.imgStudioAiEditChat.workflowPlan.length - 1), Math.round(Number(res.current_step_index)));
    }
    else {
        const pendIdx = state.imgStudioAiEditChat.workflowPlan.findIndex((s) => s.status === 'pending');
        state.imgStudioAiEditChat.currentStepIndex = pendIdx >= 0 ? pendIdx : Math.max(0, state.imgStudioAiEditChat.workflowPlan.length - 1);
    }
    imgStudioRenderWorkflowPlan();
    return true;
}
export function imgStudioSaveWorkflowStepRef(uri, passIdx) {
    if (!uri || !Array.isArray(state.imgStudioAiEditChat.workflowPlan))
        return false;
    const idx = Number.isFinite(Number(state.imgStudioAiEditChat.currentStepIndex))
        ? Math.round(Number(state.imgStudioAiEditChat.currentStepIndex))
        : -1;
    const step = (idx >= 0 && idx < state.imgStudioAiEditChat.workflowPlan.length)
        ? state.imgStudioAiEditChat.workflowPlan[idx]
        : state.imgStudioAiEditChat.workflowPlan.find((s) => s && s.status === 'active');
    if (!step || !step.save_as)
        return false;
    const nm = imgStudioSanitizeRefName(step.save_as);
    if (!nm)
        return false;
    const saved = imgStudioUpsertNamedRef({
        name: nm,
        uri: uri,
        fullUri: uri,
        region: null,
        note: step.title ? ('Step ' + step.step + ': ' + step.title) : ('Step ' + step.step),
        pass: Number.isFinite(Number(passIdx)) ? Math.round(Number(passIdx)) : 0,
        userAttached: false,
    });
    if (saved) {
        imgStudioRenderAiEditRefs();
        if (typeof imgStudioRenderCnUnits === 'function')
            imgStudioRenderCnUnits();
        return true;
    }
    return false;
}
export function imgStudioAdvanceWorkflowStep() {
    const steps = Array.isArray(state.imgStudioAiEditChat.workflowPlan) ? state.imgStudioAiEditChat.workflowPlan : [];
    if (steps.length === 0)
        return false;
    let curIdx = Number.isFinite(Number(state.imgStudioAiEditChat.currentStepIndex))
        ? Math.round(Number(state.imgStudioAiEditChat.currentStepIndex))
        : -1;
    if (curIdx < 0 || curIdx >= steps.length)
        curIdx = steps.findIndex((s) => s && s.status === 'active');
    if (curIdx < 0 || curIdx >= steps.length)
        return false;
    steps[curIdx].status = 'done';
    let nextIdx = -1;
    for (let i = curIdx + 1; i < steps.length; i++) {
        if (steps[i] && steps[i].status === 'pending') {
            nextIdx = i;
            break;
        }
    }
    if (nextIdx < 0)
        nextIdx = steps.findIndex((s) => s && s.status === 'pending');
    if (nextIdx >= 0) {
        steps[nextIdx].status = 'active';
        state.imgStudioAiEditChat.currentStepIndex = nextIdx;
    }
    imgStudioRenderWorkflowPlan();
    return true;
}
export function imgStudioRenderWorkflowPlan() {
    const host = document.getElementById('img_ai_edit_workflow_plan');
    if (!host)
        return;
    host.innerHTML = '';
    const steps = Array.isArray(state.imgStudioAiEditChat.workflowPlan) ? state.imgStudioAiEditChat.workflowPlan : [];
    if (steps.length === 0)
        return;
    const head = document.createElement('div');
    head.className = 'img-studio-wf-plan-head';
    const doneCnt = steps.filter((s) => s.status === 'done' || s.status === 'skipped').length;
    head.textContent = 'Workflow Plan (' + doneCnt + '/' + steps.length + ')';
    host.appendChild(head);
    steps.forEach((s) => {
        const row = document.createElement('div');
        row.className = 'img-studio-wf-step ' + s.status;
        const dot = document.createElement('span');
        dot.className = 'img-studio-wf-dot';
        dot.title = s.status;
        const body = document.createElement('div');
        body.className = 'img-studio-wf-step-body';
        const title = document.createElement('div');
        title.className = 'img-studio-wf-step-title';
        title.textContent = s.step + '. ' + s.title;
        body.appendChild(title);
        if (s.goal) {
            const goal = document.createElement('div');
            goal.className = 'img-studio-wf-step-goal';
            goal.textContent = s.goal;
            body.appendChild(goal);
        }
        const tags = [];
        tags.push(s.status);
        if (s.edit_mode)
            tags.push(s.edit_mode);
        if (s.base_image)
            tags.push('base:' + s.base_image);
        if (s.save_as)
            tags.push('save:' + s.save_as);
        const tagRow = document.createElement('div');
        tagRow.className = 'img-studio-wf-step-tags';
        tags.forEach((tg) => {
            const sp = document.createElement('span');
            sp.className = 'img-studio-wf-tag';
            sp.textContent = tg;
            tagRow.appendChild(sp);
        });
        body.appendChild(tagRow);
        row.append(dot, body);
        host.appendChild(row);
    });
}
export function imgStudioFormatWorkflowPlanSummary(steps) {
    if (!Array.isArray(steps) || steps.length === 0)
        return '';
    return steps.map((s) => s.step + '. ' + s.title + (s.goal ? (' — ' + s.goal) : '')).join('\n');
}
export function imgStudioExtraRefsPayload() {
    return state.imgStudioExtraRefs
        .filter((r) => r && typeof r.dataUrl === 'string' && r.dataUrl)
        .slice(0, IMG_STUDIO_MAX_EXTRA_REFS)
        .map((r) => r.dataUrl);
}
export function imgStudioSyncExtraNamedRefs() {
    if (!Array.isArray(state.imgStudioAiEditChat.namedRefs))
        state.imgStudioAiEditChat.namedRefs = [];
    const kept = state.imgStudioAiEditChat.namedRefs.filter((r) => r && !r.userAttached);
    const mirrored = state.imgStudioExtraRefs
        .filter((r) => r && typeof r.dataUrl === 'string' && r.dataUrl)
        .slice(0, IMG_STUDIO_MAX_EXTRA_REFS)
        .map((r, idx) => ({
            name: 'ref_' + (idx + 1),
            uri: r.dataUrl,
            fullUri: r.dataUrl,
            region: null,
            note: r.name ? String(r.name) : ('User reference #' + (idx + 1)),
            pass: 0,
            userAttached: true,
        }));
    const combined = kept.concat(mirrored);
    const evictedCount = combined.length > IMG_STUDIO_MAX_NAMED_REFS ? (combined.length - IMG_STUDIO_MAX_NAMED_REFS) : 0;
    if (evictedCount > 0) {
        const evictedNames = combined.slice(0, evictedCount).map((r) => (r && r.name) ? r.name : '?').join(', ');
        if (typeof imgStudioSetStatus === 'function')
            imgStudioSetStatus('named ref limit (' + IMG_STUDIO_MAX_NAMED_REFS + '): evicted ' + evictedNames, undefined, true);
    }
    state.imgStudioAiEditChat.namedRefs = combined.slice(-IMG_STUDIO_MAX_NAMED_REFS);
}
export function imgStudioGetNamedRefsMap() {
    imgStudioSyncExtraNamedRefs();
    const map = {};
    state.imgStudioAiEditChat.namedRefs.forEach((nr) => {
        if (nr && nr.name)
            map[nr.name] = nr;
    });
    return map;
}
export function imgStudioUpsertNamedRef(entry) {
    if (!entry || typeof entry !== 'object')
        return null;
    const name = imgStudioSanitizeRefName(entry.name);
    if (!name || (!entry.uri && !entry.fullUri))
        return null;
    if (!Array.isArray(state.imgStudioAiEditChat.namedRefs))
        state.imgStudioAiEditChat.namedRefs = [];
    const normEntry = {
        name: name,
        uri: String(entry.uri || entry.fullUri || ''),
        fullUri: String(entry.fullUri || entry.uri || ''),
        region: imgStudioNormRefRegion(entry.region),
        note: entry.note ? String(entry.note).slice(0, 200) : '',
        pass: Number.isFinite(Number(entry.pass)) ? Math.round(Number(entry.pass)) : 0,
        userAttached: !!entry.userAttached,
    };
    const idx = state.imgStudioAiEditChat.namedRefs.findIndex((x) => x && x.name === name);
    if (idx >= 0) {
        state.imgStudioAiEditChat.namedRefs[idx] = normEntry;
    }
    else {
        if (state.imgStudioAiEditChat.namedRefs.length >= IMG_STUDIO_MAX_NAMED_REFS) {
            const evictIdx = state.imgStudioAiEditChat.namedRefs.findIndex((x) => x && !x.userAttached);
            if (evictIdx >= 0)
                state.imgStudioAiEditChat.namedRefs.splice(evictIdx, 1);
            else
                return null;
        }
        state.imgStudioAiEditChat.namedRefs.push(normEntry);
    }
    return normEntry;
}
export function imgStudioNamedRefsPayload(extraCount) {
    imgStudioSyncExtraNamedRefs();
    const usedExtra = Number.isFinite(Number(extraCount)) ? Math.max(0, Math.round(Number(extraCount))) : 0;
    let imgBudget = Math.max(0, IMG_STUDIO_MAX_EXTRA_REFS - usedExtra);
    return state.imgStudioAiEditChat.namedRefs.slice(0, IMG_STUDIO_MAX_NAMED_REFS).map((nr) => {
        const item = { name: nr.name, note: nr.note || '' };
        const hasFullUri = !!nr.fullUri;
        if (nr.region && (hasFullUri || !nr.uri))
            item.region = nr.region;
        if (!nr.userAttached && imgBudget > 0 && (nr.fullUri || nr.uri)) {
            item.image_b64 = nr.fullUri || nr.uri;
            imgBudget--;
        }
        return item;
    });
}
export function imgStudioLoadImageEl(dataUrl, timeoutMs) {
    const limitMs = (Number.isFinite(Number(timeoutMs)) && Number(timeoutMs) > 0) ? Number(timeoutMs) : 10000;
    return new Promise((resolve, reject) => {
        const im = new Image();
        let settled = false;
        const timeoutId = setTimeout(() => {
            if (settled)
                return;
            settled = true;
            im.onload = null;
            im.onerror = null;
            reject(new Error('timed out loading reference image'));
        }, limitMs);
        im.onload = () => {
            if (settled)
                return;
            settled = true;
            clearTimeout(timeoutId);
            resolve(im);
        };
        im.onerror = () => {
            if (settled)
                return;
            settled = true;
            clearTimeout(timeoutId);
            reject(new Error('failed to load reference image'));
        };
        im.src = dataUrl;
    });
}
export async function imgStudioCropRegionDataUrl(dataUrl, region) {
    const reg = imgStudioNormRefRegion(region);
    if (!dataUrl || !reg)
        return String(dataUrl || '');
    const im = await imgStudioLoadImageEl(dataUrl);
    const iw = im.naturalWidth || im.width || 0;
    const ih = im.naturalHeight || im.height || 0;
    if (iw <= 0 || ih <= 0)
        return String(dataUrl || '');
    const sx = Math.max(0, Math.min(iw - 1, Math.round(reg.x1 * iw)));
    const sy = Math.max(0, Math.min(ih - 1, Math.round(reg.y1 * ih)));
    const sw = Math.max(1, Math.min(iw - sx, Math.round((reg.x2 - reg.x1) * iw)));
    const sh = Math.max(1, Math.min(ih - sy, Math.round((reg.y2 - reg.y1) * ih)));
    const c = document.createElement('canvas');
    c.width = sw;
    c.height = sh;
    const ctx = c.getContext('2d');
    if (!ctx)
        return String(dataUrl || '');
    ctx.drawImage(im, sx, sy, sw, sh, 0, 0, sw, sh);
    return c.toDataURL('image/png');
}
export function imgStudioFormatRegionTag(reg) {
    if (!reg)
        return '';
    return '[' + reg.x1.toFixed(2) + ',' + reg.y1.toFixed(2) + ',' + reg.x2.toFixed(2) + ',' + reg.y2.toFixed(2) + ']';
}
