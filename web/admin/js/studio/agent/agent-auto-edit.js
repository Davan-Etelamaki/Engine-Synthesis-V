import { reqJson } from '../../core/api-sse.js';
import { state } from '../../store/state.js';
import { imgStudioFormatAiEditTurnSummary } from './agent-sse-chat.js';
import { imgStudioExportMaskB64, imgStudioLoadDataUrlOntoCanvas } from '../core/canvas-tools.js';
import { imgStudioCanvasB64, imgStudioCanvasHasContent, imgStudioNormRefRegion, imgStudioReadyCompatCnNames, imgStudioReconcileCnUnitsForArch, imgStudioRenderCnUnits, imgStudioRenderMaskOverlay, imgStudioSanitizeRefName } from '../core/controlnet.js';
import { imgStudioActiveModelInfo, imgStudioHasManualMask, imgStudioIntOr, imgStudioMaskHasContent, IMG_STUDIO_MAX_GALLERY, imgStudioPrepareAssistImageB64, imgStudioRecommendedForModel, imgStudioRefreshPromptMeta, imgStudioSetStatus, imgStudioSetWorkflow, imgStudioShowError, imgStudioUpdateCtaLabel } from '../core/core.js';
import { imgStudioActiveControlNetsPayload, imgStudioRenderGallery, imgStudioSyncOutputButtons } from '../core/payload-history.js';
import { imgStudioAiEditChatHistoryPayload, imgStudioComposeReferenceCanvas, imgStudioRecordAiEditIteration, imgStudioRenderAiEditChat, imgStudioRenderAiEditRefs, imgStudioSubtractProtectedMaskRegions, imgStudioUnionHarmonizeMaskRegions } from '../edit/layers-compose.js';
import { imgStudioExecuteEditorOps } from '../edit/layers-exec.js';
import { imgStudioBuildLayerStackSummary } from '../edit/layers-render.js';
import { imgStudioAdvanceWorkflowStep, imgStudioApplyEditPlan, imgStudioApplyWorkflowPlanFromRes, imgStudioCropRegionDataUrl, imgStudioExtraRefsPayload, imgStudioFormatPassHistory, imgStudioGetNamedRefsMap, imgStudioNamedRefsPayload, imgStudioPushAiEditTurn, imgStudioRenderAssistVariations, imgStudioSaveWorkflowStepRef, imgStudioSyncExtraNamedRefs, imgStudioUpsertNamedRef } from '../edit/prompt-assist.js';
import { imgStudioIdbSaveEntry } from '../pro/pro-pose-recipes.js';

export async function imgStudioRunAutoAiEdit() {
    const instrEl = document.getElementById('img_ai_edit_input');
    const statusEl = document.getElementById('img_ai_edit_status');
    const passesEl = document.getElementById('img_ai_edit_passes');
    const refinePrevEl = document.getElementById('img_ai_edit_refine_prev');
    const refinePrev = refinePrevEl ? !!refinePrevEl.checked : true;
    const rawPasses = passesEl ? imgStudioIntOr(passesEl.value, 8) : 8;
    const maxPasses = Math.max(1, Math.min(50, rawPasses));
    const setInlineStatus = (txt, isErr) => {
        if (statusEl) {
            statusEl.textContent = txt || '';
            statusEl.style.color = isErr ? '#fca5a5' : '';
        }
        if (txt)
            imgStudioSetStatus(txt, undefined, !!isErr);
    };
    if (state.imgStudioGenerating) {
        setInlineStatus('generation already running', true);
        return;
    }
    const inputText = instrEl ? String(instrEl.value || '').trim() : '';
    const hasPendingPlan = !!state.imgStudioAiEditChat.pendingPlan;
    const usePendingPlan = hasPendingPlan && !inputText;
    const isFollowUp = !usePendingPlan && !!(state.imgStudioAiEditChat.active && state.imgStudioAiEditChat.latestOutputUri);
    if (!inputText && !usePendingPlan) {
        setInlineStatus(isFollowUp ? 'Enter follow-up feedback first' : 'Describe the change first', true);
        if (instrEl)
            instrEl.focus();
        return;
    }
    const hasCanvas = imgStudioCanvasHasContent();
    if (!hasCanvas && !state.imgStudioLastOutputUri && !((isFollowUp || usePendingPlan) && state.imgStudioAiEditChat.originalSourceUri)) {
        setInlineStatus('Drop or generate an image first', true);
        return;
    }
    const seq = ++state.imgStudioAssistSeq;
    const assistBtnIds = ['img_assist_enhance_btn', 'img_assist_neg_btn', 'img_assist_vars_btn', 'img_assist_desc_canvas_btn', 'img_assist_desc_out_btn', 'img_assist_plan_btn', 'img_ai_edit_plan_only_btn', 'img_ai_edit_run_btn', 'img_ai_edit_chat_reset_btn'];
    const setAssistDisabled = (dis) => assistBtnIds.forEach((id) => {
        const b = document.getElementById(id);
        if (b)
            b.disabled = dis;
    });
    const loadUriOntoCanvas = (uri, restoreMask) => new Promise((resolve, reject) => {
        imgStudioLoadDataUrlOntoCanvas(uri, {
            preserveAiEditChat: true,
            onLoaded: () => {
                if (restoreMask && state.imgStudioMaskCtx && state.imgStudioMaskBuf) {
                    if (restoreMask.width === state.imgStudioMaskBuf.width && restoreMask.height === state.imgStudioMaskBuf.height && restoreMask.data) {
                        state.imgStudioMaskCtx.putImageData(restoreMask, 0, 0);
                        state.imgStudioAutoMaskApplied = false;
                        state.imgStudioMaskDirty = true;
                        imgStudioRenderMaskOverlay();
                    }
                    else if (restoreMask.width > 0 && restoreMask.height > 0) {
                        const off = document.createElement('canvas');
                        off.width = restoreMask.width;
                        off.height = restoreMask.height;
                        const octx = off.getContext('2d');
                        if (octx) {
                            if (restoreMask.data)
                                octx.putImageData(restoreMask, 0, 0);
                            else
                                octx.drawImage(restoreMask, 0, 0, restoreMask.width, restoreMask.height);
                            state.imgStudioMaskCtx.clearRect(0, 0, state.imgStudioMaskBuf.width, state.imgStudioMaskBuf.height);
                            state.imgStudioMaskCtx.drawImage(off, 0, 0, state.imgStudioMaskBuf.width, state.imgStudioMaskBuf.height);
                            state.imgStudioAutoMaskApplied = false;
                            state.imgStudioMaskDirty = true;
                            imgStudioRenderMaskOverlay();
                        }
                    }
                }
                resolve(true);
            },
            onError: (msg) => reject(new Error(msg || 'failed to load output onto canvas')),
        });
    });
    const readAssistCtx = () => {
        const info = imgStudioActiveModelInfo();
        const rec = imgStudioRecommendedForModel(info.name, info.rawArch || info.arch);
        const compatCns = imgStudioReadyCompatCnNames(info.arch);
        const availLoras = state.imgStudioLoras.map((l) => (l && l.name ? String(l.name) : '')).filter(Boolean);
        const wEl = document.getElementById('img_width');
        const hEl = document.getElementById('img_height');
        const width = wEl ? imgStudioIntOr(wEl.value, rec.width) : rec.width;
        const height = hEl ? imgStudioIntOr(hEl.value, rec.height) : rec.height;
        return { info, rec, compatCns, availLoras, width, height };
    };
    const applyPlanAndWorkflow = (plan) => {
        state.imgStudioAssistLastPlan = plan;
        imgStudioApplyEditPlan();
        const summary = (statusEl && statusEl.textContent) ? statusEl.textContent : '';
        if (imgStudioMaskHasContent()) {
            imgStudioSetWorkflow('inpaint');
        }
        else {
            imgStudioSetWorkflow('img2img');
        }
        imgStudioUpdateCtaLabel();
        return summary;
    };
    const appendAssistantTurn = (res, fallbackText, metaTag, composeMeta) => {
        imgStudioPushAiEditTurn({
            role: 'assistant',
            text: imgStudioFormatAiEditTurnSummary(res, fallbackText, composeMeta),
            meta: metaTag || ('Round ' + state.imgStudioAiEditChat.round),
        });
        imgStudioRenderAiEditChat();
    };
    setAssistDisabled(true);
    imgStudioShowError('');
    state.imgStudioBatchCancelled = false;
    state.imgStudioLastGenError = false;
    let roundNum = 1;
    let appendedAssistantTurn = false;
    let aiAbort = null;
    try {
        const origPromptEl = document.getElementById('img_prompt');
        const origNegEl = document.getElementById('img_neg_prompt');
        const curPromptVal = origPromptEl ? String(origPromptEl.value || '') : '';
        const curNegVal = origNegEl ? String(origNegEl.value || '') : '';
        let userHasManualMask = imgStudioMaskHasContent() && !state.imgStudioAutoMaskApplied;
        let savedManualMask = null;
        if (userHasManualMask && state.imgStudioMaskCtx && state.imgStudioMaskBuf) {
            try {
                savedManualMask = state.imgStudioMaskCtx.getImageData(0, 0, state.imgStudioMaskBuf.width, state.imgStudioMaskBuf.height);
            }
            catch (_e) {
                savedManualMask = null;
                if (state.imgStudioMaskBuf.width > 0 && state.imgStudioMaskBuf.height > 0) {
                    const off = document.createElement('canvas');
                    off.width = state.imgStudioMaskBuf.width;
                    off.height = state.imgStudioMaskBuf.height;
                    const octx = off.getContext('2d');
                    if (octx) {
                        octx.drawImage(state.imgStudioMaskBuf, 0, 0);
                        savedManualMask = off;
                    }
                }
            }
        }
        let originalPrompt = curPromptVal;
        let originalImgB64 = '';
        let effectiveInstr = inputText;
        let userFeedback = '';
        let pass1WorkingUri = '';
        let pass1WorkingB64 = '';
        let precomputedPass1Plan = null;
        if (usePendingPlan) {
            precomputedPass1Plan = state.imgStudioAiEditChat.pendingPlan;
            state.imgStudioAiEditChat.pendingPlan = null;
            roundNum = state.imgStudioAiEditChat.round || 1;
            originalPrompt = state.imgStudioAiEditChat.originalPrompt;
            effectiveInstr = state.imgStudioAiEditChat.originalInstruction || '';
            const liveOrigPlan = (state.imgStudioAiEditChat.originalSourceUri && state.imgStudioAiEditChat.originalSourceManualRev === state.imgStudioManualEditRev) ? state.imgStudioAiEditChat.originalSourceUri : '';
            originalImgB64 = liveOrigPlan || (await imgStudioPrepareAssistImageB64(imgStudioCanvasB64()));
            if (seq !== state.imgStudioAssistSeq || state.imgStudioBatchCancelled) {
                if (state.imgStudioBatchCancelled && seq === state.imgStudioAssistSeq)
                    setInlineStatus('AI Edit cancelled (pass 1/' + maxPasses + ')', false);
                return;
            }
        }
        else if (!isFollowUp) {
            if (hasPendingPlan)
                state.imgStudioAiEditChat.pendingPlan = null;
            const shouldPromoteLastOutput = !hasCanvas && !!state.imgStudioLastOutputUri;
            let rawImg = '';
            if (shouldPromoteLastOutput) {
                setInlineStatus('loading last output...', false);
                await loadUriOntoCanvas(state.imgStudioLastOutputUri, userHasManualMask ? savedManualMask : null);
                if (seq !== state.imgStudioAssistSeq)
                    return;
                rawImg = imgStudioCanvasB64() || state.imgStudioLastOutputUri;
            }
            else {
                rawImg = imgStudioCanvasB64();
            }
            originalImgB64 = await imgStudioPrepareAssistImageB64(rawImg);
            if (seq !== state.imgStudioAssistSeq || state.imgStudioBatchCancelled) {
                if (state.imgStudioBatchCancelled && seq === state.imgStudioAssistSeq)
                    setInlineStatus('AI Edit cancelled (pass 1/' + maxPasses + ')', false);
                return;
            }
            if (hasPendingPlan && inputText) {
                roundNum = state.imgStudioAiEditChat.round || 1;
                originalPrompt = state.imgStudioAiEditChat.originalPrompt;
                effectiveInstr = state.imgStudioAiEditChat.originalInstruction || inputText;
                userFeedback = inputText;
                imgStudioPushAiEditTurn({ role: 'user', text: inputText, meta: 'Plan revision' });
            }
            else {
                roundNum = 1;
                const preservedSavedRefs = Array.isArray(state.imgStudioAiEditChat.namedRefs)
                    ? state.imgStudioAiEditChat.namedRefs.filter((nr) => nr && !nr.userAttached)
                    : [];
                state.imgStudioAiEditChat = {
                    active: true,
                    round: roundNum,
                    originalInstruction: inputText,
                    originalPrompt: originalPrompt,
                    originalSourceUri: originalImgB64,
                    originalSourceManualRev: state.imgStudioManualEditRev,
                    latestOutputUri: '',
                    composedPreviewUri: '',
                    lastComposeMeta: null,
                    iterations: [],
                    namedRefs: preservedSavedRefs,
                    workflowPlan: [],
                    currentStepIndex: 0,
                    pendingPlan: null,
                    turns: [{ role: 'user', text: inputText, meta: 'Round ' + roundNum }],
                };
            }
            imgStudioSyncExtraNamedRefs();
        }
        else {
            if (hasPendingPlan)
                state.imgStudioAiEditChat.pendingPlan = null;
            roundNum = state.imgStudioAiEditChat.round + 1;
            originalPrompt = state.imgStudioAiEditChat.originalPrompt;
            const liveOrigFollow = (state.imgStudioAiEditChat.originalSourceUri && state.imgStudioAiEditChat.originalSourceManualRev === state.imgStudioManualEditRev) ? state.imgStudioAiEditChat.originalSourceUri : '';
            originalImgB64 = liveOrigFollow || (await imgStudioPrepareAssistImageB64(imgStudioCanvasB64()));
            if (seq !== state.imgStudioAssistSeq || state.imgStudioBatchCancelled) {
                if (state.imgStudioBatchCancelled && seq === state.imgStudioAssistSeq)
                    setInlineStatus('AI Edit cancelled (pass 1/' + maxPasses + ')', false);
                return;
            }
            effectiveInstr = state.imgStudioAiEditChat.originalInstruction || inputText;
            userFeedback = inputText;
            if (refinePrev) {
                pass1WorkingUri = state.imgStudioAiEditChat.latestOutputUri;
                pass1WorkingB64 = await imgStudioPrepareAssistImageB64(pass1WorkingUri);
                if (seq !== state.imgStudioAssistSeq || state.imgStudioBatchCancelled) {
                    if (state.imgStudioBatchCancelled && seq === state.imgStudioAssistSeq)
                        setInlineStatus('AI Edit cancelled (pass 1/' + maxPasses + ')', false);
                    return;
                }
            }
            state.imgStudioAiEditChat.round = roundNum;
            imgStudioPushAiEditTurn({
                role: 'user',
                text: inputText,
                meta: 'Round ' + roundNum + (refinePrev ? ' · refine' : ' · retry'),
            });
        }
        imgStudioRenderAiEditRefs();
        imgStudioRenderAiEditChat();
        if (instrEl)
            instrEl.value = '';
        const hasManualMask1 = imgStudioHasManualMask();
        const hasActiveMask1 = imgStudioMaskHasContent();
        const activeMaskB641 = hasActiveMask1 ? imgStudioExportMaskB64() : '';
        const activeCns1 = imgStudioActiveControlNetsPayload();
        const extraRefs1 = imgStudioExtraRefsPayload();
        const namedRefs1 = imgStudioNamedRefsPayload(extraRefs1.length);
        const passHistory = [];
        const ctx1 = readAssistCtx();
        const useReviewForPass1 = isFollowUp && refinePrev;
        setInlineStatus(useReviewForPass1 ? 'reviewing feedback...' : 'planning edit...', false);
        const pass1Payload = useReviewForPass1 ? {
            action: 'review_edit',
            instruction: effectiveInstr,
            user_feedback: userFeedback,
            chat_history: imgStudioAiEditChatHistoryPayload(state.imgStudioAiEditChat.turns),
            original_prompt: originalPrompt,
            prompt: curPromptVal,
            negative_prompt: curNegVal,
            image_b64: pass1WorkingB64,
            original_image_b64: originalImgB64,
            pass_index: 1,
            max_passes: maxPasses,
            history: '',
            model: ctx1.info.name,
            arch: ctx1.info.rawArch || ctx1.info.arch,
            has_mask: hasManualMask1,
            auto_mask_active: !hasManualMask1 && hasActiveMask1,
            available_controlnets: ctx1.compatCns,
            active_controlnets: activeCns1,
            available_loras: ctx1.availLoras,
            workflow_plan: state.imgStudioAiEditChat.workflowPlan,
            current_step_index: state.imgStudioAiEditChat.currentStepIndex,
            layer_stack: imgStudioBuildLayerStackSummary(roundNum),
            width: ctx1.width,
            height: ctx1.height,
        } : {
            action: 'plan_edit',
            instruction: effectiveInstr,
            chat_history: imgStudioAiEditChatHistoryPayload(state.imgStudioAiEditChat.turns),
            original_prompt: originalPrompt,
            prompt: originalPrompt,
            negative_prompt: curNegVal,
            image_b64: originalImgB64,
            model: ctx1.info.name,
            arch: ctx1.info.rawArch || ctx1.info.arch,
            has_mask: hasManualMask1,
            auto_mask_active: !hasManualMask1 && hasActiveMask1,
            available_controlnets: ctx1.compatCns,
            active_controlnets: activeCns1,
            available_loras: ctx1.availLoras,
            workflow_plan: state.imgStudioAiEditChat.workflowPlan,
            current_step_index: state.imgStudioAiEditChat.currentStepIndex,
            layer_stack: imgStudioBuildLayerStackSummary(roundNum),
            width: ctx1.width,
            height: ctx1.height,
        };
        if (activeMaskB641)
            pass1Payload.mask_b64 = activeMaskB641;
        if (extraRefs1.length > 0)
            pass1Payload.reference_images_b64 = extraRefs1;
        if (namedRefs1.length > 0)
            pass1Payload.named_references = namedRefs1;
        if (!useReviewForPass1 && userFeedback)
            pass1Payload.user_feedback = userFeedback;
        aiAbort = (typeof AbortController !== 'undefined') ? new AbortController() : null;
        state.imgStudioAiEditAbortController = aiAbort;
        const aiSignal = aiAbort ? aiAbort.signal : undefined;
        const r = precomputedPass1Plan
            ? precomputedPass1Plan
            : await reqJson('/v1/image/prompt-assist', 'POST', JSON.stringify(pass1Payload), aiSignal);
        if (seq !== state.imgStudioAssistSeq || state.imgStudioBatchCancelled) {
            if (state.imgStudioBatchCancelled && seq === state.imgStudioAssistSeq)
                setInlineStatus('AI Edit cancelled (pass 1/' + maxPasses + ')', false);
            return;
        }
        if (!r || r.ok === false) {
            const errMsg = (r && r.notes) ? String(r.notes) : 'assistant returned no edit plan';
            setInlineStatus(errMsg, true);
            appendAssistantTurn(r, errMsg, 'Round ' + roundNum + ' · error');
            appendedAssistantTurn = true;
            return;
        }
        imgStudioApplyWorkflowPlanFromRes(r);
        let lastRes = r;
        let lastSatisfied = !!(useReviewForPass1 && r.satisfied === true);
        const editModeMeta = (res) => (res && res.edit_mode ? (' · ' + String(res.edit_mode)) : '');
        const processRefOpsAndCompose = async (res, defaultWorkingUri, passIdx, avoidStaleLatest) => {
            let workingUri = defaultWorkingUri || '';
            let protectedRegions = [];
            let harmonizeRegions = [];
            const meta = {
                baseLabel: '',
                savedRefs: [],
                appliedOps: [],
                editorOps: [],
                skippedOps: [],
            };
            const latestCandidate = avoidStaleLatest
                ? (defaultWorkingUri || originalImgB64)
                : (state.imgStudioLastOutputUri || defaultWorkingUri || originalImgB64);
            if (res && Array.isArray(res.save_references) && res.save_references.length > 0) {
                const curMap = imgStudioGetNamedRefsMap();
                let savedAny = false;
                for (const sr of res.save_references.slice(0, 4)) {
                    if (!sr || typeof sr !== 'object')
                        continue;
                    const nm = imgStudioSanitizeRefName(sr.name);
                    if (!nm) {
                        meta.skippedOps.push('save_ref: empty/invalid name');
                        continue;
                    }
                    const srcKey = String(sr.source || 'latest').trim();
                    const srcLow = srcKey.toLowerCase();
                    let fullUri = '';
                    if (srcLow === 'original')
                        fullUri = originalImgB64;
                    else if (srcLow === 'latest')
                        fullUri = latestCandidate;
                    else {
                        const found = curMap[imgStudioSanitizeRefName(srcKey)];
                        fullUri = found ? (found.fullUri || found.uri || '') : '';
                    }
                    if (!fullUri) {
                        meta.skippedOps.push('save_ref "' + nm + '": unknown source "' + srcKey + '"');
                        continue;
                    }
                    const hasRegInput = sr.region !== undefined && sr.region !== null;
                    const reg = hasRegInput ? imgStudioNormRefRegion(sr.region) : null;
                    if (hasRegInput && !reg)
                        meta.skippedOps.push('save_ref "' + nm + '": invalid region (saved full image)');
                    const croppedUri = reg ? await imgStudioCropRegionDataUrl(fullUri, reg) : fullUri;
                    const saved = imgStudioUpsertNamedRef({
                        name: nm,
                        uri: croppedUri,
                        fullUri: fullUri,
                        region: reg,
                        note: sr.note ? String(sr.note) : '',
                        pass: passIdx,
                        userAttached: false,
                    });
                    if (saved) {
                        curMap[saved.name] = saved;
                        meta.savedRefs.push(saved.name + (reg ? ' (crop)' : ''));
                        savedAny = true;
                    }
                }
                if (savedAny) {
                    imgStudioRenderAiEditRefs();
                    if (typeof imgStudioRenderCnUnits === 'function')
                        imgStudioRenderCnUnits();
                }
            }
            const refsMap = imgStudioGetNamedRefsMap();
            refsMap.__original = originalImgB64;
            refsMap.__latest = latestCandidate;
            let baseUri = defaultWorkingUri || originalImgB64;
            if (res && res.base_image) {
                const biRaw = String(res.base_image).trim();
                const biLow = biRaw.toLowerCase();
                if (biLow === 'original') {
                    baseUri = originalImgB64;
                    meta.baseLabel = 'original';
                }
                else if (biLow === 'latest') {
                    baseUri = latestCandidate;
                    meta.baseLabel = 'latest';
                }
                else {
                    const foundBase = refsMap[imgStudioSanitizeRefName(biRaw)];
                    if (foundBase && (foundBase.fullUri || foundBase.uri)) {
                        baseUri = foundBase.fullUri || foundBase.uri;
                        meta.baseLabel = biRaw;
                    }
                    else {
                        meta.skippedOps.push('unknown base_image "' + biRaw + '" (kept default base)');
                        meta.baseLabel = 'default (missing "' + biRaw + '")';
                    }
                }
                workingUri = baseUri;
            }
            const hasCompOps = res && Array.isArray(res.composite_ops) && res.composite_ops.length > 0;
            const hasExtraLayers = res && Array.isArray(res.layers) && res.layers.length > 0;
            if ((hasCompOps || hasExtraLayers) && baseUri) {
                const composed = await imgStudioComposeReferenceCanvas(baseUri, res.composite_ops || [], refsMap, res.layers || []);
                workingUri = composed.dataUrl;
                protectedRegions = composed.protectedRegions;
                harmonizeRegions = composed.harmonizeRegions;
                meta.appliedOps = composed.appliedOps;
                if (composed.skippedOps.length > 0)
                    meta.skippedOps.push(...composed.skippedOps);
                if (composed.appliedOps.length > 0) {
                    state.imgStudioAiEditChat.composedPreviewUri = composed.dataUrl;
                    state.imgStudioAiEditChat.lastComposeMeta = meta;
                    imgStudioRenderAiEditRefs();
                }
            }
            else if ((hasCompOps || hasExtraLayers) && !baseUri) {
                meta.skippedOps.push('composite_ops skipped: no base image available');
            }
            if (res && Array.isArray(res.editor_ops) && res.editor_ops.length > 0 && typeof imgStudioExecuteEditorOps === 'function') {
                const edRes = await imgStudioExecuteEditorOps(res.editor_ops, { targetUri: workingUri || baseUri, fromAiEdit: true, commitToCanvas: !!(res && res.skip_diffusion === true), turn: passIdx });
                if (edRes.workingUri)
                    workingUri = edRes.workingUri;
                if (edRes.appliedOps.length > 0) {
                    meta.editorOps.push(...edRes.appliedOps);
                    meta.appliedOps.push(...edRes.appliedOps.map((lbl) => ({ ref: lbl, kind: 'editor_op', protect: false })));
                    state.imgStudioAiEditChat.composedPreviewUri = workingUri;
                    state.imgStudioAiEditChat.lastComposeMeta = meta;
                    imgStudioRenderAiEditRefs();
                }
                if (edRes.skippedOps.length > 0)
                    meta.skippedOps.push(...edRes.skippedOps);
            }
            return { workingUri: workingUri, protectedRegions: protectedRegions, harmonizeRegions: harmonizeRegions, meta: meta };
        };
        const applyMaskAndWorkflowForComp = (comp, planObj) => {
            const summary = applyPlanAndWorkflow(planObj);
            let maskChanged = false;
            if (comp && Array.isArray(comp.harmonizeRegions) && comp.harmonizeRegions.length > 0 && !userHasManualMask) {
                if (imgStudioUnionHarmonizeMaskRegions(comp.harmonizeRegions) > 0)
                    maskChanged = true;
            }
            if (comp && Array.isArray(comp.protectedRegions) && comp.protectedRegions.length > 0) {
                if (imgStudioSubtractProtectedMaskRegions(comp.protectedRegions) > 0)
                    maskChanged = true;
            }
            if (maskChanged || (comp && comp.harmonizeRegions && comp.harmonizeRegions.length > 0) || (comp && comp.protectedRegions && comp.protectedRegions.length > 0)) {
                if (imgStudioMaskHasContent())
                    imgStudioSetWorkflow('inpaint');
                else
                    imgStudioSetWorkflow('img2img');
                imgStudioUpdateCtaLabel();
            }
            return summary;
        };
        if (useReviewForPass1 && r.satisfied === true) {
            const satComp = await processRefOpsAndCompose(r, pass1WorkingUri, 1, false);
            setInlineStatus('AI Edit done (round ' + roundNum + ' · satisfied)', false);
            appendAssistantTurn(r, 'No further edits requested.', 'Round ' + roundNum + editModeMeta(r) + ' · satisfied', satComp.meta);
            appendedAssistantTurn = true;
            return;
        }
        const pass1Comp = await processRefOpsAndCompose(r, useReviewForPass1 ? pass1WorkingUri : '', 1, usePendingPlan);
        let plannedStatus = '';
        if (r.skip_diffusion !== true) {
            plannedStatus = applyMaskAndWorkflowForComp(pass1Comp, r);
            passHistory.push({ pass: 1, prompt: r.prompt ? String(r.prompt) : '', summary: plannedStatus });
            if (maxPasses > 1)
                setInlineStatus('Round ' + roundNum + ' · Pass 1/' + maxPasses + ': ' + (plannedStatus || 'running...'), false);
            else
                setInlineStatus(plannedStatus ? (plannedStatus + ' · running...') : 'running planned edit...', false);
        }
        if (typeof state.imgStudioGenerate !== 'function') {
            if (maxPasses === 1 && statusEl && statusEl.textContent && statusEl.textContent.endsWith(' · running...'))
                statusEl.textContent = statusEl.textContent.slice(0, -' · running...'.length);
            appendAssistantTurn(r, plannedStatus, 'Round ' + roundNum + editModeMeta(r), pass1Comp.meta);
            appendedAssistantTurn = true;
            return;
        }
        const showIntermediateComposedPreview = (workingUri, baselineUri) => {
            if (!workingUri || workingUri === baselineUri)
                return;
            const outImg = document.getElementById('img_output');
            if (outImg) {
                outImg.src = workingUri;
                outImg.style.display = 'block';
            }
            const emptyOut = document.getElementById('img_output_empty');
            if (emptyOut)
                emptyOut.style.display = 'none';
            const canvasPanel = document.getElementById('img_canvas_panel');
            if (canvasPanel)
                canvasPanel.classList.remove('img-canvas-collapsed');
            const toggleBtn = document.getElementById('img_canvas_toggle_btn');
            if (toggleBtn)
                toggleBtn.textContent = 'Hide Canvas';
            state.imgStudioCanvasExpandedInTxt2Img = true;
        };
        const promoteCompositeOnlyOutput = (resObj, compObj, passNum) => {
            state.imgStudioLastOutputUri = compObj.workingUri;
            state.imgStudioAiEditChat.latestOutputUri = compObj.workingUri;
            const outImg = document.getElementById('img_output');
            if (outImg) {
                outImg.src = compObj.workingUri;
                outImg.style.display = 'block';
            }
            const emptyOut = document.getElementById('img_output_empty');
            if (emptyOut)
                emptyOut.style.display = 'none';
            const canvasPanel = document.getElementById('img_canvas_panel');
            if (canvasPanel)
                canvasPanel.classList.remove('img-canvas-collapsed');
            const toggleBtn = document.getElementById('img_canvas_toggle_btn');
            if (toggleBtn)
                toggleBtn.textContent = 'Hide Canvas';
            state.imgStudioCanvasExpandedInTxt2Img = true;
            const b64Part = compObj.workingUri.includes(',') ? compObj.workingUri.split(',')[1] : '';
            const compEntry = {
                id: Date.now() + '_' + Math.random().toString(36).slice(2, 8),
                uri: compObj.workingUri,
                b64: b64Part,
                mime: 'image/png',
                fmt: 'png',
                seed: null,
                meta: { mode: 'composite', skip_diffusion: true, layers: compObj.meta.appliedOps.length },
                params: { prompt: String((resObj && resObj.prompt) || originalPrompt), mode: 'composite' },
                favorite: false,
                tags: ['composite'],
                created_at: Date.now(),
            };
            if (Array.isArray(state.imgStudioGallery)) {
                state.imgStudioGallery.unshift(compEntry);
                if (typeof IMG_STUDIO_MAX_GALLERY !== 'undefined' && state.imgStudioGallery.length > IMG_STUDIO_MAX_GALLERY)
                    state.imgStudioGallery.length = IMG_STUDIO_MAX_GALLERY;
                if (typeof state.imgStudioGalleryPersist !== 'undefined' && state.imgStudioGalleryPersist && typeof imgStudioIdbSaveEntry === 'function')
                    imgStudioIdbSaveEntry(compEntry);
                state.imgStudioSelectedGalleryIdx = 0;
                if (typeof imgStudioRenderGallery === 'function')
                    imgStudioRenderGallery();
            }
            imgStudioRecordAiEditIteration(compObj.workingUri, roundNum, passNum);
            imgStudioSaveWorkflowStepRef(compObj.workingUri, passNum);
            imgStudioAdvanceWorkflowStep();
            imgStudioRenderAiEditRefs();
            if (typeof imgStudioSyncOutputButtons === 'function')
                imgStudioSyncOutputButtons();
            setInlineStatus('Round ' + roundNum + ' · composed (no diffusion)', false);
            appendAssistantTurn(resObj, 'Composed layers directly (no diffusion).', 'Round ' + roundNum + ' · composed (no diffusion)', compObj.meta);
            appendedAssistantTurn = true;
        };
        let completedPasses = 1;
        let stoppedEarly = false;
        let lastCompMeta = pass1Comp.meta;
        if (r.skip_diffusion === true) {
            if (pass1Comp.meta.appliedOps.length > 0 && pass1Comp.workingUri) {
                promoteCompositeOnlyOutput(r, pass1Comp, 1);
                passHistory.push({ pass: 1, prompt: r.prompt ? String(r.prompt) : '', summary: 'composed (no diffusion)' });
                if (r.satisfied === true || maxPasses <= 1) {
                    return;
                }
                // Continue into the review_edit loop so the VLM visually inspects its deterministic edits!
            }
            else {
                const skipDetail = pass1Comp.meta.skippedOps.length > 0 ? (': ' + pass1Comp.meta.skippedOps.join('; ')) : '';
                const noOpMsg = 'No diffusion requested, but no editor ops applied' + skipDetail;
                setInlineStatus(noOpMsg, true);
                appendAssistantTurn(r, noOpMsg, 'Round ' + roundNum + ' · no ops applied', pass1Comp.meta);
                appendedAssistantTurn = true;
                return;
            }
        }
        else {
            imgStudioReconcileCnUnitsForArch(imgStudioActiveModelInfo().arch);
            state.imgStudioLastGenError = false;
            const pass1GenOpts = { originalImageB64: originalImgB64, fromAiEdit: true };
            if (pass1Comp.workingUri) {
                pass1GenOpts.imageOverrideB64 = pass1Comp.workingUri;
                if (pass1Comp.meta.appliedOps.length > 0)
                    showIntermediateComposedPreview(pass1Comp.workingUri, originalImgB64);
            }
            await state.imgStudioGenerate(pass1GenOpts);
            if (state.imgStudioLastGenError || seq !== state.imgStudioAssistSeq) {
                if (state.imgStudioLastGenError && seq === state.imgStudioAssistSeq) {
                    appendAssistantTurn(r, 'Generation failed.', 'Round ' + roundNum + ' · gen error');
                    appendedAssistantTurn = true;
                }
                return;
            }
            if (state.imgStudioBatchCancelled) {
                setInlineStatus('AI Edit cancelled (pass 1/' + maxPasses + ')', false);
                appendAssistantTurn(r, 'Cancelled during pass 1/' + maxPasses + '.', 'Round ' + roundNum + ' · cancelled');
                appendedAssistantTurn = true;
                return;
            }
            if (state.imgStudioLastOutputUri) {
                state.imgStudioAiEditChat.latestOutputUri = state.imgStudioLastOutputUri;
                imgStudioRecordAiEditIteration(state.imgStudioLastOutputUri, roundNum, 1);
                imgStudioSaveWorkflowStepRef(state.imgStudioLastOutputUri, 1);
                imgStudioAdvanceWorkflowStep();
                imgStudioRenderAiEditRefs();
            }
            if (maxPasses <= 1) {
                if (plannedStatus)
                    setInlineStatus(plannedStatus, false);
                else if (statusEl && statusEl.textContent === 'running planned edit...')
                    statusEl.textContent = '';
                appendAssistantTurn(lastRes, plannedStatus, 'Round ' + roundNum + editModeMeta(lastRes) + ' · pass 1/1', pass1Comp.meta);
                appendedAssistantTurn = true;
                return;
            }
            appendAssistantTurn(lastRes, plannedStatus || 'Pass 1 complete.', 'Round ' + roundNum + editModeMeta(lastRes) + ' · pass 1/' + maxPasses, pass1Comp.meta);
            appendedAssistantTurn = true;
        }
        for (let pass = 1; pass < maxPasses; pass++) {
            if (state.imgStudioBatchCancelled || state.imgStudioLastGenError || !state.imgStudioLastOutputUri || seq !== state.imgStudioAssistSeq) {
                stoppedEarly = true;
                if (state.imgStudioBatchCancelled) {
                    setInlineStatus('AI Edit cancelled (pass ' + pass + '/' + maxPasses + ')', false);
                    appendAssistantTurn(lastRes, 'Cancelled after pass ' + pass + '/' + maxPasses + '.', 'Round ' + roundNum + ' · cancelled');
                    appendedAssistantTurn = true;
                }
                break;
            }
            setInlineStatus('Round ' + roundNum + ' · Pass ' + pass + '/' + maxPasses + ' done · reviewing...', false);
            const latestB64 = await imgStudioPrepareAssistImageB64(state.imgStudioLastOutputUri);
            if (seq !== state.imgStudioAssistSeq || state.imgStudioBatchCancelled) {
                stoppedEarly = true;
                if (state.imgStudioBatchCancelled) {
                    setInlineStatus('AI Edit cancelled (pass ' + pass + '/' + maxPasses + ')', false);
                    appendAssistantTurn(lastRes, 'Cancelled after pass ' + pass + '/' + maxPasses + '.', 'Round ' + roundNum + ' · cancelled');
                    appendedAssistantTurn = true;
                }
                break;
            }
            const revCtx = readAssistCtx();
            const curPromptEl = document.getElementById('img_prompt');
            const curNegEl = document.getElementById('img_neg_prompt');
            const currentPrompt = curPromptEl ? String(curPromptEl.value || '') : '';
            const currentNegPrompt = curNegEl ? String(curNegEl.value || '') : '';
            const hasManualMaskRev = imgStudioHasManualMask();
            const hasActiveMaskRev = imgStudioMaskHasContent();
            const activeMaskB64Rev = hasActiveMaskRev ? imgStudioExportMaskB64() : '';
            const extraRefsRev = imgStudioExtraRefsPayload();
            const namedRefsRev = imgStudioNamedRefsPayload(extraRefsRev.length);
            const revPayload = {
                action: 'review_edit',
                instruction: effectiveInstr,
                chat_history: imgStudioAiEditChatHistoryPayload(state.imgStudioAiEditChat.turns),
                original_prompt: originalPrompt,
                prompt: currentPrompt,
                negative_prompt: currentNegPrompt,
                image_b64: latestB64,
                original_image_b64: originalImgB64,
                pass_index: pass,
                max_passes: maxPasses,
                history: imgStudioFormatPassHistory(passHistory, 1800),
                model: revCtx.info.name,
                arch: revCtx.info.rawArch || revCtx.info.arch,
                has_mask: hasManualMaskRev,
                auto_mask_active: !hasManualMaskRev && hasActiveMaskRev,
                available_controlnets: revCtx.compatCns,
                active_controlnets: imgStudioActiveControlNetsPayload(),
                available_loras: revCtx.availLoras,
                workflow_plan: state.imgStudioAiEditChat.workflowPlan,
                current_step_index: state.imgStudioAiEditChat.currentStepIndex,
                layer_stack: imgStudioBuildLayerStackSummary(pass + 1),
                width: revCtx.width,
                height: revCtx.height,
            };
            if (activeMaskB64Rev)
                revPayload.mask_b64 = activeMaskB64Rev;
            if (extraRefsRev.length > 0)
                revPayload.reference_images_b64 = extraRefsRev;
            if (namedRefsRev.length > 0)
                revPayload.named_references = namedRefsRev;
            if (userFeedback)
                revPayload.user_feedback = userFeedback;
            const rev = await reqJson('/v1/image/prompt-assist', 'POST', JSON.stringify(revPayload), aiSignal);
            if (seq !== state.imgStudioAssistSeq || state.imgStudioBatchCancelled) {
                stoppedEarly = true;
                if (state.imgStudioBatchCancelled) {
                    setInlineStatus('AI Edit cancelled (pass ' + pass + '/' + maxPasses + ')', false);
                    appendAssistantTurn(lastRes, 'Cancelled after pass ' + pass + '/' + maxPasses + '.', 'Round ' + roundNum + ' · cancelled');
                    appendedAssistantTurn = true;
                }
                break;
            }
            if (!rev || rev.ok === false) {
                const revErr = (rev && rev.notes) ? String(rev.notes) : ('review failed (pass ' + pass + '/' + maxPasses + ')');
                setInlineStatus(revErr, true);
                appendAssistantTurn(rev, revErr, 'Round ' + roundNum + ' · review error');
                appendedAssistantTurn = true;
                stoppedEarly = true;
                break;
            }
            lastRes = rev;
            imgStudioApplyWorkflowPlanFromRes(rev);
            if (rev.satisfied === true) {
                const revSatComp = await processRefOpsAndCompose(rev, state.imgStudioLastOutputUri, pass + 1, false);
                lastSatisfied = true;
                setInlineStatus('AI Edit done (pass ' + pass + '/' + maxPasses + ')', false);
                appendAssistantTurn(rev, 'Satisfied after pass ' + pass + '/' + maxPasses + '.', 'Round ' + roundNum + editModeMeta(rev) + ' · satisfied', revSatComp.meta);
                appendedAssistantTurn = true;
                stoppedEarly = true;
                break;
            }
            const passInputUri = state.imgStudioLastOutputUri;
            const revComp = await processRefOpsAndCompose(rev, passInputUri, pass + 1, false);
            lastCompMeta = revComp.meta;
            if (rev.skip_diffusion === true) {
                if (revComp.meta.appliedOps.length > 0 && revComp.workingUri) {
                    promoteCompositeOnlyOutput(rev, revComp, pass + 1);
                    completedPasses = pass + 1;
                    passHistory.push({ pass: completedPasses, prompt: rev.prompt ? String(rev.prompt) : '', summary: 'composed (no diffusion)' });
                    if (rev.satisfied === true || completedPasses >= maxPasses) {
                        stoppedEarly = true;
                        break;
                    }
                    continue;
                }
                const skipDetail = revComp.meta.skippedOps.length > 0 ? (': ' + revComp.meta.skippedOps.join('; ')) : '';
                const noOpMsg = 'No diffusion requested, but no editor ops applied' + skipDetail;
                setInlineStatus(noOpMsg, true);
                appendAssistantTurn(rev, noOpMsg, 'Round ' + roundNum + ' · no ops applied', revComp.meta);
                appendedAssistantTurn = true;
                stoppedEarly = true;
                break;
            }
            const nextSummary = applyMaskAndWorkflowForComp(revComp, rev);
            const nextGoal = (rev.remaining_goal && String(rev.remaining_goal).trim())
                ? String(rev.remaining_goal).trim()
                : (nextSummary || 'refining...');
            passHistory.push({ pass: pass + 1, prompt: rev.prompt ? String(rev.prompt) : '', summary: nextGoal });
            setInlineStatus('Round ' + roundNum + ' · Pass ' + (pass + 1) + '/' + maxPasses + ': ' + nextGoal, false);
            imgStudioReconcileCnUnitsForArch(imgStudioActiveModelInfo().arch);
            state.imgStudioLastGenError = false;
            if (revComp.meta.appliedOps.length > 0 && revComp.workingUri)
                showIntermediateComposedPreview(revComp.workingUri, passInputUri);
            await state.imgStudioGenerate({ imageOverrideB64: revComp.workingUri || passInputUri, originalImageB64: originalImgB64, fromAiEdit: true });
            completedPasses = pass + 1;
            if (state.imgStudioLastGenError || seq !== state.imgStudioAssistSeq) {
                stoppedEarly = true;
                if (state.imgStudioLastGenError && seq === state.imgStudioAssistSeq) {
                    appendAssistantTurn(rev, 'Generation failed on pass ' + completedPasses + '/' + maxPasses + '.', 'Round ' + roundNum + ' · gen error');
                    appendedAssistantTurn = true;
                }
                break;
            }
            if (state.imgStudioBatchCancelled) {
                setInlineStatus('AI Edit cancelled (pass ' + completedPasses + '/' + maxPasses + ')', false);
                appendAssistantTurn(rev, 'Cancelled during pass ' + completedPasses + '/' + maxPasses + '.', 'Round ' + roundNum + ' · cancelled');
                appendedAssistantTurn = true;
                stoppedEarly = true;
                break;
            }
            if (state.imgStudioLastOutputUri) {
                state.imgStudioAiEditChat.latestOutputUri = state.imgStudioLastOutputUri;
                imgStudioRecordAiEditIteration(state.imgStudioLastOutputUri, roundNum, completedPasses);
                imgStudioSaveWorkflowStepRef(state.imgStudioLastOutputUri, completedPasses);
                imgStudioAdvanceWorkflowStep();
                imgStudioRenderAiEditRefs();
            }
            appendAssistantTurn(rev, nextGoal, 'Round ' + roundNum + editModeMeta(rev) + ' · pass ' + completedPasses + '/' + maxPasses, revComp.meta);
            appendedAssistantTurn = true;
        }
        if (!stoppedEarly) {
            setInlineStatus('AI Edit done (pass ' + completedPasses + '/' + maxPasses + ')', false);
        }
        if (!appendedAssistantTurn) {
            const finalMeta = 'Round ' + roundNum + editModeMeta(lastRes) + (lastSatisfied ? ' · satisfied' : (' · pass ' + completedPasses + '/' + maxPasses));
            appendAssistantTurn(lastRes, 'Completed ' + completedPasses + '/' + maxPasses + ' passes.', finalMeta, lastCompMeta);
        }
    }
    catch (e) {
        if (seq !== state.imgStudioAssistSeq)
            return;
        if (e && e.name === 'AbortError') {
            setInlineStatus('cancelled', false);
            if (!appendedAssistantTurn && state.imgStudioAiEditChat.active)
                appendAssistantTurn(null, 'Cancelled.', 'Round ' + roundNum + ' · cancelled');
            return;
        }
        const msg = e && e.message ? e.message : String(e);
        setInlineStatus('AI edit failed', true);
        imgStudioShowError('AI Edit: ' + msg);
        if (!appendedAssistantTurn && state.imgStudioAiEditChat.active)
            appendAssistantTurn(null, 'AI Edit failed: ' + msg, 'Round ' + roundNum + ' · error');
    }
    finally {
        if (state.imgStudioAiEditAbortController === aiAbort)
            state.imgStudioAiEditAbortController = null;
        if (seq === state.imgStudioAssistSeq)
            setAssistDisabled(false);
        imgStudioRenderAiEditChat();
    }
}
export async function imgStudioRunPromptAssist(action, sourceKind) {
    const seq = ++state.imgStudioAssistSeq;
    const assistBtnIds = ['img_assist_enhance_btn', 'img_assist_neg_btn', 'img_assist_vars_btn', 'img_assist_desc_canvas_btn', 'img_assist_desc_out_btn', 'img_assist_plan_btn', 'img_ai_edit_run_btn'];
    const setAssistDisabled = (dis) => assistBtnIds.forEach((id) => {
        const b = document.getElementById(id);
        if (b)
            b.disabled = dis;
    });
    const info = imgStudioActiveModelInfo();
    const pEl = document.getElementById('img_prompt');
    const nEl = document.getElementById('img_neg_prompt');
    const undoBtn = document.getElementById('img_assist_undo_btn');
    const body = {
        action: action,
        prompt: pEl ? pEl.value : '',
        negative_prompt: nEl ? nEl.value : '',
        model: info.name,
        arch: info.rawArch || info.arch,
    };
    setAssistDisabled(true);
    imgStudioShowError('');
    imgStudioSetStatus('assistant: ' + action + '...', undefined, false);
    try {
        if (action === 'describe' || action === 'plan_edit') {
            let rawImg = '';
            if (sourceKind === 'output') {
                if (!state.imgStudioLastOutputUri) {
                    imgStudioSetStatus('no output image to inspect', undefined, false);
                    return;
                }
                rawImg = state.imgStudioLastOutputUri;
            }
            else {
                rawImg = imgStudioCanvasB64();
            }
            body.image_b64 = await imgStudioPrepareAssistImageB64(rawImg);
            if (seq !== state.imgStudioAssistSeq)
                return;
        }
        if (action === 'plan_edit') {
            body.instruction = pEl ? pEl.value : '';
            body.original_prompt = pEl ? pEl.value : '';
            const rec = imgStudioRecommendedForModel(info.name, info.rawArch || info.arch);
            const compatCns = imgStudioReadyCompatCnNames(info.arch);
            const availLoras = state.imgStudioLoras.map((l) => (l && l.name ? String(l.name) : '')).filter(Boolean);
            const wEl = document.getElementById('img_width');
            const hEl = document.getElementById('img_height');
            const hasMaskNow = imgStudioMaskHasContent();
            const maskB64Now = hasMaskNow ? imgStudioExportMaskB64() : '';
            const extraRefsNow = imgStudioExtraRefsPayload();
            const namedRefsNow = imgStudioNamedRefsPayload(extraRefsNow.length);
            body.has_mask = hasMaskNow;
            if (maskB64Now)
                body.mask_b64 = maskB64Now;
            body.available_controlnets = compatCns;
            body.active_controlnets = imgStudioActiveControlNetsPayload();
            body.available_loras = availLoras;
            if (extraRefsNow.length > 0)
                body.reference_images_b64 = extraRefsNow;
            if (namedRefsNow.length > 0)
                body.named_references = namedRefsNow;
            body.width = wEl ? imgStudioIntOr(wEl.value, rec.width) : rec.width;
            body.height = hEl ? imgStudioIntOr(hEl.value, rec.height) : rec.height;
        }
        const r = await reqJson('/v1/image/prompt-assist', 'POST', JSON.stringify(body));
        if (seq !== state.imgStudioAssistSeq)
            return;
        if (!r || r.ok === false) {
            imgStudioSetStatus((r && r.notes) ? String(r.notes) : 'assistant returned no result', undefined, true);
            return;
        }
        if (action === 'enhance' || action === 'describe') {
            if (pEl && r.prompt) {
                state.imgStudioAssistPrevPrompt = pEl.value;
                pEl.value = String(r.prompt);
                imgStudioRefreshPromptMeta();
                if (undoBtn)
                    undoBtn.style.display = 'inline-flex';
            }
            imgStudioSetStatus('assistant: ' + action + ' done', undefined, false);
        }
        else if (action === 'negative') {
            if (nEl && r.negative_prompt)
                nEl.value = String(r.negative_prompt);
            imgStudioSetStatus('assistant: negatives updated', undefined, false);
        }
        else if (action === 'variations') {
            imgStudioRenderAssistVariations(r.variations || []);
            imgStudioSetStatus('assistant: choose a variation', undefined, false);
        }
        else if (action === 'plan_edit') {
            state.imgStudioAssistLastPlan = r;
            const card = document.getElementById('img_assist_plan_card');
            const pBody = document.getElementById('img_assist_plan_body');
            const lines = [];
            if (r.prompt)
                lines.push('Prompt: ' + r.prompt);
            if (r.suggested_params && typeof r.suggested_params === 'object') {
                const sp = r.suggested_params;
                const kv = [];
                if (sp.strength !== undefined)
                    kv.push('strength=' + sp.strength);
                if (sp.cfg_scale !== undefined)
                    kv.push('cfg=' + sp.cfg_scale);
                if (sp.steps !== undefined)
                    kv.push('steps=' + sp.steps);
                if (sp.sampler)
                    kv.push('sampler=' + sp.sampler);
                if (sp.scheduler)
                    kv.push('scheduler=' + sp.scheduler);
                if (sp.clip_skip !== undefined)
                    kv.push('clip_skip=' + sp.clip_skip);
                if (sp.guidance_mode)
                    kv.push('guidance_mode=' + sp.guidance_mode);
                if (kv.length)
                    lines.push('Params: ' + kv.join(', '));
            }
            if (r.mask_params && typeof r.mask_params === 'object') {
                const mp = r.mask_params;
                const mkv = [];
                if (mp.feather !== undefined)
                    mkv.push('feather=' + mp.feather);
                if (mp.expand !== undefined)
                    mkv.push('expand=' + mp.expand);
                if (mp.invert_mask !== undefined) {
                    if (imgStudioMaskHasContent() && !state.imgStudioAutoMaskApplied)
                        mkv.push('manual mask preserved');
                    else
                        mkv.push('invert=' + !!mp.invert_mask);
                }
                if (mp.inpaint_fill)
                    mkv.push('fill=' + mp.inpaint_fill);
                if (mp.inpaint_full_res !== undefined)
                    mkv.push('full_res=' + !!mp.inpaint_full_res);
                if (mp.inpaint_full_res_padding !== undefined)
                    mkv.push('pad=' + mp.inpaint_full_res_padding);
                if (mkv.length)
                    lines.push('Mask: ' + mkv.join(', '));
            }
            if (Array.isArray(r.regions) && r.regions.length > 0) {
                lines.push('Regions: ' + r.regions.length + ' AI mask region' + (r.regions.length === 1 ? '' : 's'));
            }
            const cnList = Array.isArray(r.suggested_controlnets) && r.suggested_controlnets.length > 0
                ? r.suggested_controlnets
                : (r.suggested_controlnet && typeof r.suggested_controlnet === 'object' ? [r.suggested_controlnet] : []);
            cnList.forEach((cn) => {
                if (cn && cn.preprocessor && String(cn.preprocessor).toLowerCase() !== 'none')
                    lines.push('ControlNet: ' + (cn.model || '(auto)') + ' · ' + cn.preprocessor + (cn.weight !== undefined ? (' @ ' + cn.weight) : ''));
            });
            if (Array.isArray(r.suggested_loras) && r.suggested_loras.length > 0) {
                r.suggested_loras.forEach((lr) => {
                    if (lr && lr.name)
                        lines.push('LoRA: ' + lr.name + (lr.weight !== undefined ? (' @ ' + lr.weight) : ''));
                });
            }
            if (r.notes)
                lines.push('Notes: ' + r.notes);
            if (pBody)
                pBody.textContent = lines.join('\n') || 'Plan ready.';
            if (card)
                card.classList.add('visible');
            imgStudioSetStatus('assistant: edit plan ready', undefined, false);
        }
    }
    catch (e) {
        if (seq !== state.imgStudioAssistSeq)
            return;
        const msg = e && e.message ? e.message : String(e);
        imgStudioSetStatus('assistant unavailable', undefined, true);
        imgStudioShowError('Prompt Assist: ' + msg);
    }
    finally {
        if (seq === state.imgStudioAssistSeq)
            setAssistDisabled(false);
    }
}
