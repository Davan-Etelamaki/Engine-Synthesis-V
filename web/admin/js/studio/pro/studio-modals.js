import { esvIsSurfaceVisible, reqJson } from '../../core/api-sse.js';
import { state } from '../../store/state.js';
import { imgStudioExportMaskB64, imgStudioPushUndo } from '../core/canvas-tools.js';
import { imgStudioAddCnUnit, imgStudioCanvasB64, imgStudioPickBestCnForPreproc, imgStudioReconcileCnUnitsForArch, imgStudioRenderCnUnits, imgStudioRenderMaskOverlay } from '../core/controlnet.js';
import { applyImgStudioPreset, imgStudioAbortActiveOps, imgStudioActiveModelInfo, imgStudioBeginAbortableOp, imgStudioEndAbortableOp, imgStudioIntOr, imgStudioNormArch, imgStudioNumOr, imgStudioPrepareAssistImageB64, imgStudioRecommendedForModel, imgStudioResolveInpaintFill, imgStudioSafeDataUrl, imgStudioSetStatus, imgStudioSetWorkflow, imgStudioShowError, imgStudioShowMeta, imgStudioSnapToStride, imgStudioSyncSliderPair, imgStudioUpdateDimsAndTips, imgStudioUpdateTopBarAndCaps } from '../core/core.js';
import { imgStudioBuildPayload, imgStudioDisplayEntry, imgStudioLoadCatalogs, imgStudioLoadModelByName, imgStudioRenderAssetsTable, imgStudioRenderResult, imgStudioSafeFmt, imgStudioSafeMime, imgStudioSetBusy, imgStudioSetMgmtError, imgStudioSetMgmtStatus, imgStudioUnloadModelByName, imgStudioUpdateCompareView, imgStudioUploadChunked } from '../core/payload-history.js';
import { imgStudioApplyPngInfoToWorkflow, imgStudioDisplayPngInfo, imgStudioReadPngTextChunks } from '../core/png-info.js';
import { imgStudioRenderAiEditChat } from '../edit/layers-compose.js';
import { imgStudioFlattenLayersToCanvas } from '../edit/layers-render.js';
import { imgStudioAdjustEmphasis, imgStudioCheckPromptAssistStatus, imgStudioExpandWildcards } from '../edit/prompt-assist.js';
import { imgStudioAddLayer, imgStudioCompositeLayersPreview, imgStudioDownloadBlob, imgStudioEnsureLayers, imgStudioRenderLayersList } from './pro-helpers.js';
import { imgStudioAcceptAutocomplete, imgStudioApplyQualityProfile, imgStudioBuildContactSheet, imgStudioHideAutocomplete, imgStudioScheduleTokenCount, imgStudioShowAutocomplete, imgStudioUpdateTiledBadge, imgStudioUpdateWildcardPreview } from './pro-pose-recipes.js';

export function wireStudioModals(sc) {
    const runImageRefreshAll = async () => {
        imgStudioSetMgmtError('');
        imgStudioShowError('');
        try {
            const rep = await reqJson('/v1/image/refresh', 'POST', '{}');
            await imgStudioLoadCatalogs();
            imgStudioCheckPromptAssistStatus();
            if (rep && Array.isArray(rep.errors) && rep.errors.length > 0) {
                imgStudioSetStatus('refresh warnings (' + rep.errors.length + ')', undefined, true);
                imgStudioSetMgmtError('Refresh warnings:\n' + rep.errors.join('\n'));
                imgStudioShowMeta({ action: 'refresh', report: rep });
            }
            else if (rep) {
                imgStudioSetStatus('refreshed (' + rep.models_count + ' models, ' + rep.loras_count + ' loras)', undefined, false);
                imgStudioSetMgmtStatus('refreshed (' + rep.models_count + ' models, ' + rep.loras_count + ' loras, ' + rep.embeddings_count + ' embeddings, ' + rep.controlnets_count + ' controlnets)');
                imgStudioShowMeta({ action: 'refresh', report: rep });
            }
        }
        catch (e) {
            state.imgStudioLastGenError = true;
            const msg = e && e.message ? e.message : String(e);
            imgStudioSetStatus('refresh err', undefined, true);
            imgStudioSetMgmtError(msg);
            imgStudioShowMeta({ action: 'refresh', error: msg });
        }
    };
    const refreshBtn = document.getElementById('img_refresh_btn');
    if (refreshBtn)
        refreshBtn.addEventListener('click', runImageRefreshAll);
    const mgmtRefreshBtn = document.getElementById('img_mgmt_refresh_btn');
    if (mgmtRefreshBtn)
        mgmtRefreshBtn.addEventListener('click', runImageRefreshAll);
    document.querySelectorAll('[data-asset-tab]').forEach((btn) => {
        btn.addEventListener('click', () => {
            const t = btn.getAttribute('data-asset-tab');
            if (!t)
                return;
            state.imgStudioAssetTab = t;
            const kindSel = document.getElementById('img_upload_kind');
            if (kindSel)
                kindSel.value = t;
            imgStudioRenderAssetsTable();
        });
    });
    const upZone = document.getElementById('img_upload_zone');
    const upFile = document.getElementById('img_upload_file');
    const upKind = document.getElementById('img_upload_kind');
    const upStart = document.getElementById('img_upload_start_btn');
    const upCancel = document.getElementById('img_upload_cancel_btn');
    if (upFile) {
        upFile.addEventListener('change', () => {
            state.imgStudioDroppedFile = (upFile.files && upFile.files[0]) ? upFile.files[0] : null;
        });
    }
    if (upZone) {
        upZone.addEventListener('dragover', (ev) => {
            ev.preventDefault();
            upZone.classList.add('drag-over');
        });
        upZone.addEventListener('dragleave', () => {
            upZone.classList.remove('drag-over');
        });
        upZone.addEventListener('drop', (ev) => {
            ev.preventDefault();
            upZone.classList.remove('drag-over');
            const f = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];
            if (f) {
                state.imgStudioDroppedFile = f;
                imgStudioUploadChunked(upKind ? upKind.value : state.imgStudioAssetTab, f);
            }
        });
    }
    if (upStart) {
        upStart.addEventListener('click', () => {
            const f = (upFile && upFile.files && upFile.files[0]) ? upFile.files[0] : state.imgStudioDroppedFile;
            imgStudioUploadChunked(upKind ? upKind.value : state.imgStudioAssetTab, f);
        });
    }
    if (upCancel) {
        upCancel.addEventListener('click', () => {
            if (state.imgStudioUploadAbort)
                state.imgStudioUploadAbort.abort();
        });
    }
    // Before/After Compare Slider
    const cmpModeSel = document.getElementById('img_compare_mode');
    if (cmpModeSel) {
        cmpModeSel.addEventListener('change', () => {
            state.imgStudioCompareMode = cmpModeSel.value || 'off';
            imgStudioUpdateCompareView();
        });
    }
    const cmpWrap = document.getElementById('img_compare_wrap');
    const cmpHandle = document.getElementById('img_compare_handle');
    if (cmpWrap && cmpHandle) {
        let draggingSplit = false;
        const setSplitFromClientX = (clientX) => {
            const rect = cmpWrap.getBoundingClientRect();
            if (rect.width <= 0)
                return;
            state.imgStudioCompareSplit = Math.max(0, Math.min(100, ((clientX - rect.left) / rect.width) * 100));
            cmpWrap.style.setProperty('--split', state.imgStudioCompareSplit + '%');
            cmpHandle.setAttribute('aria-valuenow', String(Math.round(state.imgStudioCompareSplit)));
        };
        cmpHandle.addEventListener('pointerdown', (ev) => {
            draggingSplit = true;
            setSplitFromClientX(ev.clientX);
            try {
                cmpHandle.setPointerCapture(ev.pointerId);
            }
            catch (_e) { }
        });
        cmpHandle.addEventListener('pointermove', (ev) => {
            if (draggingSplit)
                setSplitFromClientX(ev.clientX);
        });
        const stopSplit = () => { draggingSplit = false; };
        cmpHandle.addEventListener('pointerup', stopSplit);
        cmpHandle.addEventListener('pointercancel', stopSplit);
        cmpHandle.addEventListener('keydown', (ev) => {
            if (ev.key === 'ArrowLeft') {
                state.imgStudioCompareSplit = Math.max(0, state.imgStudioCompareSplit - 5);
                imgStudioUpdateCompareView();
            }
            else if (ev.key === 'ArrowRight') {
                state.imgStudioCompareSplit = Math.min(100, state.imgStudioCompareSplit + 5);
                imgStudioUpdateCompareView();
            }
        });
    }
    // PNG Info Reader (pure-JS tEXt parser)
    const inspectPngFile = (f) => {
        if (!f)
            return;
        const rdArr = new FileReader();
        rdArr.onload = () => {
            const bytes = new Uint8Array(rdArr.result);
            const chunks = imgStudioReadPngTextChunks(bytes);
            const rdUrl = new FileReader();
            rdUrl.onload = () => imgStudioDisplayPngInfo(String(rdUrl.result || ''), chunks);
            rdUrl.readAsDataURL(f);
        };
        rdArr.readAsArrayBuffer(f);
    };
    const pngFileInput = document.getElementById('img_png_file');
    if (pngFileInput)
        pngFileInput.addEventListener('change', () => {
            const f = pngFileInput.files && pngFileInput.files[0];
            if (f)
                inspectPngFile(f);
        });
    const pngDrop = document.getElementById('img_png_drop');
    if (pngDrop) {
        pngDrop.addEventListener('dragover', (ev) => { ev.preventDefault(); pngDrop.classList.add('drag-over'); });
        pngDrop.addEventListener('dragleave', () => pngDrop.classList.remove('drag-over'));
        pngDrop.addEventListener('drop', (ev) => {
            ev.preventDefault();
            pngDrop.classList.remove('drag-over');
            const f = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];
            if (f)
                inspectPngFile(f);
        });
    }
    const pngInspectOutBtn = document.getElementById('img_png_inspect_out_btn');
    if (pngInspectOutBtn)
        pngInspectOutBtn.addEventListener('click', () => {
            if (!state.imgStudioLastOutputB64 || !state.imgStudioLastOutputUri) {
                imgStudioSetStatus('no output image yet', undefined, false);
                return;
            }
            let bin = '';
            try {
                bin = atob(state.imgStudioLastOutputB64);
            }
            catch (_e) {
                imgStudioSetStatus('invalid output base64', undefined, true);
                return;
            }
            const bytes = new Uint8Array(bin.length);
            for (let i = 0; i < bin.length; i++)
                bytes[i] = bin.charCodeAt(i);
            const chunks = imgStudioReadPngTextChunks(bytes);
            imgStudioDisplayPngInfo(state.imgStudioLastOutputUri, chunks);
        });
    sc.wireAssist('img_png_send_txt2img_btn', () => imgStudioApplyPngInfoToWorkflow('txt2img'));
    sc.wireAssist('img_png_send_img2img_btn', () => imgStudioApplyPngInfoToWorkflow('img2img'));
    sc.wireAssist('img_png_send_inpaint_btn', () => imgStudioApplyPngInfoToWorkflow('inpaint'));
    // Refresh Assist status alongside catalog refresh
    const modelSel = document.getElementById('img_model');
    if (modelSel) {
        modelSel.addEventListener('change', () => {
            const selOpt = modelSel.selectedOptions && modelSel.selectedOptions[0];
            const allModels = (state.imgStudioAssets && state.imgStudioAssets.models) ? state.imgStudioAssets.models : [];
            const found = allModels.find((m) => m.name === modelSel.value);
            const arch = (selOpt && selOpt.dataset && selOpt.dataset.arch) || (found && found.arch) || '';
            applyImgStudioPreset(modelSel.value, arch, true);
            state.imgStudioInitialPresetDone = true;
            imgStudioReconcileCnUnitsForArch(imgStudioNormArch(arch, modelSel.value));
        });
    }
    const fmtSelEl = document.getElementById('img_format');
    if (fmtSelEl)
        fmtSelEl.addEventListener('change', imgStudioUpdateTopBarAndCaps);
    const loadBtn = document.getElementById('img_load_btn');
    if (loadBtn) {
        loadBtn.addEventListener('click', async () => {
            const m = document.getElementById('img_model');
            if (!m || !m.value)
                return;
            await imgStudioLoadModelByName(m.value);
        });
    }
    const unloadBtn = document.getElementById('img_unload_btn');
    if (unloadBtn) {
        unloadBtn.addEventListener('click', async () => {
            await imgStudioUnloadModelByName('');
        });
    }
    const preBtn = document.getElementById('img_preproc_btn');
    if (preBtn) {
        preBtn.addEventListener('click', async () => {
            const preName = sc.preSel ? sc.preSel.value : 'canny';
            imgStudioShowError('');
            imgStudioSetStatus('preprocessing...', undefined, false);
            try {
                const body = { image_b64: imgStudioCanvasB64(), preprocessor: preName };
                if (preName === 'canny') {
                    const lo = imgStudioIntOr(sc.qLow ? sc.qLow.value : '100', 100);
                    const hi = imgStudioIntOr(sc.qHigh ? sc.qHigh.value : '200', 200);
                    body.low_threshold = lo;
                    body.high_threshold = hi;
                    body.low_thresh = Number((lo / 255).toFixed(4));
                    body.high_thresh = Number((hi / 255).toFixed(4));
                }
                else if (preName === 'threshold') {
                    body.threshold = imgStudioIntOr(sc.qThresh ? sc.qThresh.value : '128', 128);
                }
                const prAbort = imgStudioBeginAbortableOp();
                try {
                    const r = await reqJson('/v1/image/preprocess', 'POST', JSON.stringify(body), prAbort ? prAbort.signal : undefined);
                    const pv = document.getElementById('img_control_preview');
                    if (pv && r.image_b64) {
                        pv.src = 'data:' + imgStudioSafeMime(r.mime_type, 'image/png') + ';base64,' + r.image_b64;
                        pv.style.display = 'block';
                    }
                    imgStudioSetStatus('preview ready', undefined, false);
                }
                finally {
                    imgStudioEndAbortableOp(prAbort);
                }
            }
            catch (e) {
                if (e && e.name === 'AbortError') {
                    imgStudioSetStatus('cancelled', undefined, false);
                }
                else {
                    const msg = e && e.message ? e.message : String(e);
                    imgStudioSetStatus('preproc err', undefined, true);
                    imgStudioShowError(msg);
                    imgStudioShowMeta({ action: 'preprocess', error: msg });
                }
            }
        });
    }
    let imgProgressTimer = null;
    let imgProgressInFlight = false;
    let imgProgressAbort = null;
    let imgProgressGen = 0;
    const setImgProgress = (txt, pct, indeterminate) => {
        const el = document.getElementById('img_progress_txt');
        const pctEl = document.getElementById('img_progress_pct');
        const bar = document.getElementById('img_progress_bar');
        const track = document.getElementById('img_progress_track');
        if (el)
            el.textContent = txt;
        if (pctEl && pct !== undefined)
            pctEl.textContent = Math.max(0, Math.min(100, Math.round(pct))) + '%';
        if (bar && pct !== undefined)
            bar.style.width = indeterminate ? '' : (Math.max(0, Math.min(100, pct)) + '%');
        if (track)
            track.classList.toggle('indeterminate', !!indeterminate);
    };
    const updateElapsed = () => {
        const el = document.getElementById('img_progress_elapsed');
        if (!el || !state.imgStudioGenStartMs || document.hidden || !esvIsSurfaceVisible(el))
            return;
        el.textContent = ((performance.now() - state.imgStudioGenStartMs) / 1000).toFixed(1) + 's';
    };
    const pollImgProgress = async () => {
        if (imgProgressInFlight) return;
        if (document.hidden || !esvIsSurfaceVisible(document.getElementById('tab-image')))
            return;
        imgProgressInFlight = true;
        const myGen = ++imgProgressGen;
        const progAc = typeof AbortController === 'function' ? new AbortController() : null;
        imgProgressAbort = progAc;
        try {
            const pr = await reqJson('/sdapi/v1/progress', 'GET', undefined, progAc ? progAc.signal : undefined);
            if (!pr)
                return;
            if (pr.interrupted) {
                setImgProgress('interrupted', 0, false);
            }
            else if (pr.active) {
                const pct = Math.round((pr.progress || 0) * 100);
                const prefix = state.imgStudioBatchLabel ? (state.imgStudioBatchLabel + ' · ') : '';
                const stepTxt = prefix + 'step ' + (pr.step || 0) + '/' + (pr.total_steps || 0);
                setImgProgress(stepTxt, pct, pct === 0);
                const lTxt = document.getElementById('img_out_loading_txt');
                if (lTxt)
                    lTxt.textContent = stepTxt + ' (' + pct + '%)';
                if (pr.current_image) {
                    const livePv = document.getElementById('img_live_preview');
                    const loadingEl = document.getElementById('img_out_loading');
                    if (livePv) {
                        const safePv = imgStudioSafeDataUrl(String(pr.current_image));
                        if (safePv) {
                            livePv.src = safePv;
                            livePv.classList.add('active');
                        }
                    }
                    if (loadingEl)
                        loadingEl.classList.add('has-preview');
                }
            }
            else {
                setImgProgress(state.imgStudioGenerating ? 'starting...' : 'idle', 0, state.imgStudioGenerating);
            }
        }
        catch (e) {
            if (e && e.name === 'AbortError')
                return;
            setImgProgress(state.imgStudioGenerating ? 'working...' : 'idle', state.imgStudioGenerating ? 0 : 0, state.imgStudioGenerating);
        }
        finally {
            if (imgProgressGen === myGen && imgProgressAbort === progAc) {
                imgProgressAbort = null;
                imgProgressInFlight = false;
            }
        }
    };
    const startImgProgress = () => {
        if (imgProgressTimer)
            clearInterval(imgProgressTimer);
        if (state.imgStudioElapsedTimer)
            clearInterval(state.imgStudioElapsedTimer);
        state.imgStudioGenStartMs = performance.now();
        updateElapsed();
        setImgProgress('starting...', 0, true);
        state.imgStudioElapsedTimer = setInterval(updateElapsed, 200);
        pollImgProgress();
        imgProgressTimer = setInterval(pollImgProgress, 500);
    };
    const stopImgProgress = (finalTxt, finalPct) => {
        ++imgProgressGen;
        if (imgProgressTimer) {
            clearInterval(imgProgressTimer);
            imgProgressTimer = null;
        }
        if (imgProgressAbort) {
            try { imgProgressAbort.abort(); } catch (_e) { }
            imgProgressAbort = null;
        }
        imgProgressInFlight = false;
        if (state.imgStudioElapsedTimer) {
            clearInterval(state.imgStudioElapsedTimer);
            state.imgStudioElapsedTimer = null;
        }
        updateElapsed();
        setImgProgress(finalTxt || 'idle', finalPct !== undefined ? finalPct : 0, false);
    };
    const intBtn = document.getElementById('img_interrupt_btn');
    if (intBtn)
        intBtn.addEventListener('click', async () => {
            state.imgStudioBatchCancelled = true;
            state.imgStudioGridCancel = true;
            state.imgStudioBatchQueueCancel = true;
            ++state.imgStudioAssistSeq;
            imgStudioAbortActiveOps();
            stopImgProgress('cancelled', 0);
            imgStudioSetBusy(false);
            imgStudioSetStatus('cancelled', undefined, false);
            try {
                await reqJson('/sdapi/v1/interrupt', 'POST', '{}');
            }
            catch (e) {
                if (!(e && e.name === 'AbortError')) {
                    const msg = e && e.message ? e.message : String(e);
                    imgStudioShowError(msg);
                    imgStudioShowMeta({ action: 'interrupt', error: msg });
                }
            }
        });
    const collectMaskEditFields = (p) => {
        const mf = document.getElementById('img_mask_feather');
        const me = document.getElementById('img_mask_expand');
        const mi = document.getElementById('img_mask_invert_server');
        const fill = document.getElementById('img_inpaint_fill');
        const fr = document.getElementById('img_inpaint_full_res');
        const pad = document.getElementById('img_inpaint_padding');
        p.mask_feather = imgStudioIntOr(mf ? mf.value : '0', 0);
        p.mask_expand = imgStudioIntOr(me ? me.value : '0', 0);
        p.invert_mask = !!(mi && mi.checked);
        p.inpaint_fill = imgStudioResolveInpaintFill(fill ? fill.value : 'original');
        p.inpaint_full_res = !!(fr && fr.value === '1');
        p.inpaint_full_res_padding = imgStudioIntOr(pad ? pad.value : '32', 32);
    };
    const runBatch = async (isEdit, opts) => {
        if (state.imgStudioGenerating)
            return;
        if (opts && opts.fromAiEdit && state.imgStudioBatchCancelled)
            return;
        const imageOverrideB64 = (opts && typeof opts.imageOverrideB64 === 'string' && opts.imageOverrideB64)
            ? opts.imageOverrideB64
            : '';
        const bcEl = document.getElementById('img_batch_count');
        const batchCount = Math.max(1, Math.min(8, imgStudioIntOr(bcEl ? bcEl.value : '1', 1)));
        const seedEl = document.getElementById('img_seed');
        const rawSeed = imgStudioIntOr((seedEl || {}).value, -1);
        const baseSeed = rawSeed >= 0 ? rawSeed : Math.floor(Math.random() * 2147483000);
        if (state.imgStudioSeedLocked && seedEl && rawSeed < 0)
            seedEl.value = String(baseSeed);
        const batchAbort = imgStudioBeginAbortableOp();
        const batchSignal = batchAbort ? batchAbort.signal : undefined;
        if (!(opts && opts.fromAiEdit))
            state.imgStudioBatchCancelled = false;
        state.imgStudioLastGenError = false;
        imgStudioShowError('');
        startImgProgress();
        try {
            for (let i = 0; i < batchCount; i++) {
                if (state.imgStudioBatchCancelled)
                    break;
                const p = imgStudioBuildPayload(isEdit, opts);
                const itemSeed = baseSeed + i;
                p.seed = itemSeed;
                p.prompt = imgStudioExpandWildcards(p.prompt, itemSeed);
                p.negative_prompt = imgStudioExpandWildcards(p.negative_prompt, itemSeed);
                let endpoint = '/v1/images/generations';
                let busyLabel = 'Generating image...';
                if (isEdit) {
                    endpoint = '/v1/images/edits';
                    const stEl = document.getElementById('img_edit_strength');
                    p.image_b64 = imageOverrideB64 || imgStudioCanvasB64();
                    const maskB64 = imgStudioExportMaskB64();
                    if (maskB64)
                        p.mask_b64 = maskB64;
                    p.strength = imgStudioNumOr(stEl ? stEl.value : '0.75', 0.75);
                    collectMaskEditFields(p);
                    busyLabel = maskB64 ? (state.imgStudioOutpaintApplied ? 'Outpainting canvas...' : 'Inpainting masked region...') : 'Editing canvas image...';
                }
                state.imgStudioBatchLabel = batchCount > 1 ? ('Image ' + (i + 1) + '/' + batchCount) : '';
                imgStudioSetBusy(true, (state.imgStudioBatchLabel ? state.imgStudioBatchLabel + ' · ' : '') + busyLabel);
                imgStudioSetStatus((state.imgStudioBatchLabel ? state.imgStudioBatchLabel + ' · ' : '') + (isEdit ? 'editing...' : 'generating...'), undefined, false);
                const r = await reqJson(endpoint, 'POST', JSON.stringify(p), batchSignal);
                imgStudioRenderResult(r, p.output_format, p);
            }
            imgStudioSetStatus(state.imgStudioBatchCancelled ? 'cancelled' : 'done', undefined, state.imgStudioBatchCancelled);
            stopImgProgress(state.imgStudioBatchCancelled ? 'cancelled' : 'done', state.imgStudioBatchCancelled ? 0 : 100);
        }
        catch (e) {
            if (e && e.name === 'AbortError') {
                state.imgStudioBatchCancelled = true;
                imgStudioSetStatus('cancelled', undefined, false);
                stopImgProgress('cancelled', 0);
            }
            else {
                state.imgStudioLastGenError = true;
                const msg = e && e.message ? e.message : String(e);
                imgStudioSetStatus(isEdit ? 'edit err' : 'gen err', undefined, true);
                imgStudioShowError(msg);
                imgStudioShowMeta({ action: isEdit ? 'edit' : 'generate', error: msg });
                stopImgProgress('error', 0);
            }
        }
        finally {
            imgStudioEndAbortableOp(batchAbort);
            state.imgStudioBatchLabel = '';
            imgStudioSetBusy(false);
        }
    };
    const runGenerate = () => runBatch(false);
    const runEdit = (opts) => runBatch(true, opts);
    const runPrimaryAction = (opts) => {
        if (state.imgStudioWorkflow === 'img2img' || state.imgStudioWorkflow === 'inpaint' || (opts && (opts.imageOverrideB64 || opts.originalImageB64 || opts.fromAiEdit)))
            return runEdit(opts);
        return runGenerate();
    };
    state.imgStudioGenerate = runPrimaryAction;
    const genBtn = document.getElementById('img_gen_btn');
    if (genBtn)
        genBtn.addEventListener('click', () => runPrimaryAction());
    const editBtn = document.getElementById('img_edit_btn');
    if (editBtn)
        editBtn.addEventListener('click', () => runEdit());
    // 1-click Upscale 2x
    const upscaleBtn = document.getElementById('img_out_upscale_btn');
    if (upscaleBtn)
        upscaleBtn.addEventListener('click', async () => {
            if (!state.imgStudioLastOutputUri || state.imgStudioGenerating)
                return;
            const info = imgStudioActiveModelInfo();
            const rec = imgStudioRecommendedForModel(info.name, info.rawArch || info.arch);
            const curW = (state.imgStudioLastParams && state.imgStudioLastParams.width) ? state.imgStudioLastParams.width : imgStudioIntOr((document.getElementById('img_width') || {}).value, rec.width);
            const curH = (state.imgStudioLastParams && state.imgStudioLastParams.height) ? state.imgStudioLastParams.height : imgStudioIntOr((document.getElementById('img_height') || {}).value, rec.height);
            const p = imgStudioBuildPayload(true);
            let upW = curW * 2;
            let upH = curH * 2;
            const maxSide = 4096;
            if (Math.max(upW, upH) > maxSide) {
                const capScale = maxSide / Math.max(upW, upH);
                upW = Math.max(rec.stride_px, Math.round(upW * capScale));
                upH = Math.max(rec.stride_px, Math.round(upH * capScale));
            }
            p.width = imgStudioSnapToStride(upW, rec.stride_px);
            p.height = imgStudioSnapToStride(upH, rec.stride_px);
            p.steps = 10;
            p.strength = 0.35;
            const hadCns = Array.isArray(p.controlnets) && p.controlnets.length > 0;
            p.controlnets = [];
            p.image_b64 = state.imgStudioLastOutputUri;
            imgStudioShowError('');
            imgStudioSetBusy(true, 'Upscaling 2× to ' + p.width + '×' + p.height + (hadCns ? ' (ControlNets omitted)...' : '...'));
            imgStudioSetStatus('upscaling 2×...' + (hadCns ? ' (ControlNets omitted)' : ''), undefined, false);
            startImgProgress();
            const upAbort = imgStudioBeginAbortableOp();
            try {
                const r = await reqJson('/v1/images/edits', 'POST', JSON.stringify(p), upAbort ? upAbort.signal : undefined);
                imgStudioRenderResult(r, p.output_format, p);
                imgStudioSetStatus('upscale 2× done', undefined, false);
                stopImgProgress('done', 100);
            }
            catch (e) {
                if (e && e.name === 'AbortError') {
                    imgStudioSetStatus('cancelled', undefined, false);
                    stopImgProgress('cancelled', 0);
                }
                else {
                    const msg = e && e.message ? e.message : String(e);
                    imgStudioSetStatus('upscale err', undefined, true);
                    imgStudioShowError(msg);
                    stopImgProgress('error', 0);
                }
            }
            finally {
                imgStudioEndAbortableOp(upAbort);
                imgStudioSetBusy(false);
            }
        });
    // 1-click Vision Detail Refine
    const refineBtn = document.getElementById('img_out_refine_btn');
    if (refineBtn)
        refineBtn.addEventListener('click', async () => {
            if (!state.imgStudioLastOutputUri || state.imgStudioGenerating)
                return;
            const info = imgStudioActiveModelInfo();
            imgStudioShowError('');
            imgStudioSetBusy(true, 'Detecting subject / face regions...');
            imgStudioSetStatus('detail refine: detecting regions...', undefined, false);
            try {
                const assistImg = await imgStudioPrepareAssistImageB64(state.imgStudioLastOutputUri);
                const det = await reqJson('/v1/image/prompt-assist', 'POST', JSON.stringify({
                    action: 'detect_regions',
                    prompt: (document.getElementById('img_prompt') || {}).value || '',
                    model: info.name,
                    arch: info.rawArch || info.arch,
                    image_b64: assistImg,
                }));
                const regions = (det && Array.isArray(det.regions)) ? det.regions : [];
                if (regions.length === 0) {
                    imgStudioSetBusy(false);
                    imgStudioSetStatus((det && det.notes) ? ('detail refine: ' + det.notes) : 'detail refine: no regions detected (assistant may be unconfigured)', undefined, false);
                    return;
                }
                const im = new Image();
                await new Promise((res, rej) => { im.onload = res; im.onerror = rej; im.src = state.imgStudioLastOutputUri; });
                const iw = im.naturalWidth || im.width;
                const ih = im.naturalHeight || im.height;
                const mc = document.createElement('canvas');
                mc.width = iw;
                mc.height = ih;
                const mctx = mc.getContext('2d');
                mctx.fillStyle = '#000000';
                mctx.fillRect(0, 0, iw, ih);
                mctx.fillStyle = '#ffffff';
                regions.forEach((rg) => {
                    let x1 = imgStudioNumOr(rg.x1, 0), y1 = imgStudioNumOr(rg.y1, 0);
                    let x2 = imgStudioNumOr(rg.x2, 0), y2 = imgStudioNumOr(rg.y2, 0);
                    if (x2 <= 1.0 && y2 <= 1.0) {
                        x1 *= iw;
                        x2 *= iw;
                        y1 *= ih;
                        y2 *= ih;
                    }
                    const rx = Math.max(0, Math.min(iw, x1));
                    const ry = Math.max(0, Math.min(ih, y1));
                    const rw = Math.max(8, Math.min(iw - rx, x2 - rx));
                    const rh = Math.max(8, Math.min(ih - ry, y2 - ry));
                    mctx.fillRect(rx, ry, rw, rh);
                });
                const p = imgStudioBuildPayload(true);
                p.image_b64 = state.imgStudioLastOutputUri;
                p.mask_b64 = mc.toDataURL('image/png');
                p.strength = 0.4;
                p.steps = Math.max(8, p.steps);
                p.mask_feather = 12;
                p.inpaint_full_res = true;
                p.inpaint_full_res_padding = 64;
                p.inpaint_fill = 'original';
                imgStudioSetBusy(true, 'Refining ' + regions.length + ' detected region' + (regions.length === 1 ? '' : 's') + '...');
                imgStudioSetStatus('detail refine: inpainting...', undefined, false);
                startImgProgress();
                const refAbort = imgStudioBeginAbortableOp();
                try {
                    const r = await reqJson('/v1/images/edits', 'POST', JSON.stringify(p), refAbort ? refAbort.signal : undefined);
                    imgStudioRenderResult(r, p.output_format, p);
                    imgStudioSetStatus('detail refine done', undefined, false);
                    stopImgProgress('done', 100);
                }
                finally {
                    imgStudioEndAbortableOp(refAbort);
                }
            }
            catch (e) {
                if (e && e.name === 'AbortError') {
                    imgStudioSetStatus('cancelled', undefined, false);
                    stopImgProgress('cancelled', 0);
                }
                else {
                    const msg = e && e.message ? e.message : String(e);
                    imgStudioSetStatus('detail refine unavailable', undefined, true);
                    imgStudioShowError('Detail Refine: ' + msg);
                    stopImgProgress('error', 0);
                }
            }
            finally {
                imgStudioSetBusy(false);
            }
        });
    // Parameter Grid (X / Y / Z matrix + prompt_diff + Contact-Sheet PNG Export)
    const gridRunBtn = document.getElementById('img_grid_run_btn');
    const gridCancelBtn = document.getElementById('img_grid_cancel_btn');
    const gridAdoptBtn = document.getElementById('img_grid_adopt_btn');
    const gridSheetBtn = document.getElementById('img_grid_contact_sheet_btn');
    const gridOut = document.getElementById('img_grid_output');
    const gridStatus = document.getElementById('img_grid_status');
    const applyGridAxis = (p, axis, rawVal) => {
        const s = String(rawVal).trim();
        if (axis === 'steps')
            p.steps = imgStudioIntOr(s, p.steps);
        else if (axis === 'cfg_scale')
            p.cfg_scale = imgStudioNumOr(s, p.cfg_scale);
        else if (axis === 'sampler')
            p.sampler = s;
        else if (axis === 'scheduler')
            p.scheduler = s;
        else if (axis === 'seed')
            p.seed = imgStudioIntOr(s, p.seed);
        else if (axis === 'strength')
            p.strength = imgStudioNumOr(s, 0.75);
        else if (axis === 'prompt_diff') {
            p.prompt = p.prompt ? (p.prompt.replace(/,+$/, '') + ', ' + s) : s;
        }
        else if (axis === 'controlnet_weight' && Array.isArray(p.controlnets)) {
            const w = imgStudioNumOr(s, 0.8);
            p.controlnets = p.controlnets.map((c) => ({ ...c, weight: w }));
        }
    };
    if (gridCancelBtn)
        gridCancelBtn.addEventListener('click', () => {
            state.imgStudioGridCancel = true;
            imgStudioAbortActiveOps();
        });
    if (gridSheetBtn) {
        gridSheetBtn.addEventListener('click', async () => {
            const sheet = await imgStudioBuildContactSheet(state.imgStudioGridCellsData);
            if (sheet) {
                sheet.toBlob((blob) => {
                    if (blob)
                        imgStudioDownloadBlob(blob, 'esv_contact_sheet.png');
                }, 'image/png');
            }
        });
    }
    if (gridAdoptBtn)
        gridAdoptBtn.addEventListener('click', () => {
            if (!state.imgStudioGridSelected)
                return;
            const { entry, xAxis, xVal, yAxis, yVal, zAxis, zVal } = state.imgStudioGridSelected;
            const setAxisToUi = (ax, val) => {
                if (ax === 'steps') {
                    const e = document.getElementById('img_steps');
                    if (e) {
                        e.value = val;
                        imgStudioSyncSliderPair('img_steps_range', 'img_steps', true);
                    }
                }
                else if (ax === 'cfg_scale') {
                    const e = document.getElementById('img_cfg');
                    if (e) {
                        e.value = val;
                        imgStudioSyncSliderPair('img_cfg_range', 'img_cfg', true);
                    }
                }
                else if (ax === 'sampler') {
                    const e = document.getElementById('img_sampler');
                    if (e)
                        e.value = val;
                }
                else if (ax === 'scheduler') {
                    const e = document.getElementById('img_scheduler');
                    if (e)
                        e.value = val;
                }
                else if (ax === 'seed') {
                    const e = document.getElementById('img_seed');
                    if (e)
                        e.value = val;
                }
                else if (ax === 'strength') {
                    const e = document.getElementById('img_edit_strength');
                    if (e) {
                        e.value = val;
                        imgStudioSyncSliderPair('img_strength_range', 'img_edit_strength', true);
                    }
                }
                else if (ax === 'prompt_diff') {
                    const e = document.getElementById('img_prompt');
                    if (e && val)
                        e.value = e.value ? (e.value.replace(/,+$/, '') + ', ' + val) : val;
                }
                else if (ax === 'controlnet_weight') {
                    const w = imgStudioNumOr(val, 0.8);
                    state.imgStudioCnUnits.forEach((u) => { u.weight = w; });
                    imgStudioRenderCnUnits();
                }
            };
            setAxisToUi(xAxis, xVal);
            if (yAxis && yAxis !== 'none')
                setAxisToUi(yAxis, yVal);
            if (zAxis && zAxis !== 'none')
                setAxisToUi(zAxis, zVal);
            imgStudioDisplayEntry(entry);
            imgStudioUpdateDimsAndTips();
            imgStudioSetWorkflow(entry.is_edit || (entry.params && entry.params.image_b64) ? 'img2img' : 'txt2img');
            imgStudioSetStatus('adopted grid cell settings', undefined, false);
        });
    if (gridRunBtn && gridOut)
        gridRunBtn.addEventListener('click', async () => {
            if (state.imgStudioGridRunning || state.imgStudioGenerating)
                return;
            const xAxis = (document.getElementById('img_grid_x_axis') || {}).value || 'steps';
            const xVals = String((document.getElementById('img_grid_x_vals') || {}).value || '').split(',').map((s) => s.trim()).filter(Boolean);
            const yAxis = (document.getElementById('img_grid_y_axis') || {}).value || 'none';
            const yValsRaw = String((document.getElementById('img_grid_y_vals') || {}).value || '').split(',').map((s) => s.trim()).filter(Boolean);
            const yVals = (yAxis !== 'none' && yValsRaw.length > 0) ? yValsRaw : [''];
            const zAxis = (document.getElementById('img_grid_z_axis') || {}).value || 'none';
            const zValsRaw = String((document.getElementById('img_grid_z_vals') || {}).value || '').split(',').map((s) => s.trim()).filter(Boolean);
            const zVals = (zAxis !== 'none' && zValsRaw.length > 0) ? zValsRaw : [''];
            const mode = (document.getElementById('img_grid_mode') || {}).value || 'txt2img';
            const isEdit = mode === 'img2img';
            if (xVals.length === 0) {
                if (gridStatus)
                    gridStatus.textContent = 'enter X values';
                return;
            }
            state.imgStudioGridRunning = true;
            state.imgStudioGridCancel = false;
            state.imgStudioGridSelected = null;
            state.imgStudioGridCellsData = [];
            if (gridAdoptBtn)
                gridAdoptBtn.disabled = true;
            if (gridSheetBtn)
                gridSheetBtn.disabled = true;
            gridRunBtn.disabled = true;
            if (gridCancelBtn)
                gridCancelBtn.disabled = false;
            imgStudioSetBusy(true, 'Running Parameter Grid...');
            startImgProgress();
            gridOut.innerHTML = '';
            const total = xVals.length * yVals.length * zVals.length;
            let done = 0;
            try {
                for (let zi = 0; zi < zVals.length; zi++) {
                    const zv = zVals[zi];
                    const zLabel = (zAxis !== 'none' && zv !== '') ? (zAxis + '=' + zv) : '';
                    if (zLabel) {
                        const zh = document.createElement('div');
                        zh.className = 'img-studio-z-title';
                        zh.textContent = 'Z Slice: ' + zLabel;
                        gridOut.appendChild(zh);
                    }
                    const tbl = document.createElement('table');
                    tbl.className = 'img-studio-grid-table';
                    const thead = document.createElement('thead');
                    const hr = document.createElement('tr');
                    const corner = document.createElement('th');
                    corner.textContent = (yAxis !== 'none' && yValsRaw.length > 0) ? (yAxis + ' \\ ' + xAxis) : xAxis;
                    hr.appendChild(corner);
                    xVals.forEach((xv) => {
                        const th = document.createElement('th');
                        th.textContent = xAxis + '=' + xv;
                        hr.appendChild(th);
                    });
                    thead.appendChild(hr);
                    tbl.appendChild(thead);
                    const tbody = document.createElement('tbody');
                    tbl.appendChild(tbody);
                    gridOut.appendChild(tbl);
                    for (let yi = 0; yi < yVals.length; yi++) {
                        const yv = yVals[yi];
                        const tr = document.createElement('tr');
                        const rth = document.createElement('th');
                        rth.textContent = (yAxis !== 'none' && yv !== '') ? (yAxis + '=' + yv) : 'run';
                        tr.appendChild(rth);
                        tbody.appendChild(tr);
                        for (let xi = 0; xi < xVals.length; xi++) {
                            const xv = xVals[xi];
                            const td = document.createElement('td');
                            td.textContent = '…';
                            tr.appendChild(td);
                            if (state.imgStudioGridCancel) {
                                td.textContent = 'cancelled';
                                continue;
                            }
                            done++;
                            if (gridStatus)
                                gridStatus.textContent = 'Cell ' + done + '/' + total + ' · ' + xAxis + '=' + xv + (yAxis !== 'none' && yv ? (', ' + yAxis + '=' + yv) : '') + (zLabel ? (', ' + zLabel) : '');
                            const p = imgStudioBuildPayload(isEdit);
                            if (isEdit) {
                                p.image_b64 = imgStudioCanvasB64();
                                p.strength = imgStudioNumOr((document.getElementById('img_edit_strength') || {}).value, 0.75);
                            }
                            applyGridAxis(p, xAxis, xv);
                            if (yAxis !== 'none' && yv !== '')
                                applyGridAxis(p, yAxis, yv);
                            if (zAxis !== 'none' && zv !== '')
                                applyGridAxis(p, zAxis, zv);
                            p.prompt = imgStudioExpandWildcards(p.prompt, p.seed);
                            p.negative_prompt = imgStudioExpandWildcards(p.negative_prompt, p.seed);
                            const gAbort = imgStudioBeginAbortableOp();
                            let r;
                            try {
                                r = await reqJson(isEdit ? '/v1/images/edits' : '/v1/images/generations', 'POST', JSON.stringify(p), gAbort ? gAbort.signal : undefined);
                            }
                            finally {
                                imgStudioEndAbortableOp(gAbort);
                            }
                            td.innerHTML = '';
                            if (r && r.data && r.data.length > 0) {
                                const it = r.data[0];
                                const mime = imgStudioSafeMime(it.mime_type, 'image/png');
                                const uri = 'data:' + mime + ';base64,' + it.b64_json;
                                const cellW = (Number.isFinite(Number(it.width)) && Number(it.width) > 0) ? Number(it.width) : ((Number.isFinite(Number(r.width)) && Number(r.width) > 0) ? Number(r.width) : p.width);
                                const cellH = (Number.isFinite(Number(it.height)) && Number(it.height) > 0) ? Number(it.height) : ((Number.isFinite(Number(r.height)) && Number(r.height) > 0) ? Number(r.height) : p.height);
                                const safeGridParams = { ...p };
                                delete safeGridParams.image_b64;
                                delete safeGridParams.mask_b64;
                                if (Array.isArray(safeGridParams.controlnets)) {
                                    safeGridParams.controlnets = safeGridParams.controlnets.map((c) => ({ ...c, image_b64: c.image_b64 ? '<omitted>' : '' }));
                                }
                                const entry = {
                                    id: Date.now() + '_' + done,
                                    uri: uri,
                                    b64: it.b64_json,
                                    mime: mime,
                                    fmt: imgStudioSafeFmt(p.output_format),
                                    seed: it.seed !== undefined ? it.seed : r.seed,
                                    is_edit: isEdit,
                                    meta: { model: r.model, seed: r.seed, steps: r.steps_completed, duration_ms: r.duration_ms, width: cellW, height: cellH },
                                    params: safeGridParams,
                                    favorite: false,
                                    tags: [],
                                };
                                state.imgStudioGridCellsData.push({ xi: xi, yi: yi, zLabel: zLabel, label: xAxis + '=' + xv + (yAxis !== 'none' && yv ? (' ' + yAxis + '=' + yv) : ''), uri: uri });
                                if (gridSheetBtn)
                                    gridSheetBtn.disabled = false;
                                const cellBtn = document.createElement('button');
                                cellBtn.type = 'button';
                                cellBtn.className = 'img-studio-grid-cell';
                                const cim = document.createElement('img');
                                cim.src = uri;
                                cim.alt = xAxis + '=' + xv;
                                const lbl = document.createElement('span');
                                lbl.className = 'meta mono';
                                lbl.textContent = (r.duration_ms ? ((r.duration_ms / 1000).toFixed(1) + 's') : '');
                                cellBtn.append(cim, lbl);
                                cellBtn.addEventListener('click', () => {
                                    gridOut.querySelectorAll('.img-studio-grid-cell').forEach((c) => c.classList.remove('selected'));
                                    cellBtn.classList.add('selected');
                                    state.imgStudioGridSelected = { entry: entry, xAxis: xAxis, xVal: xv, yAxis: yAxis, yVal: yv, zAxis: zAxis, zVal: zv };
                                    if (gridAdoptBtn)
                                        gridAdoptBtn.disabled = false;
                                    imgStudioDisplayEntry(entry);
                                });
                                td.appendChild(cellBtn);
                            }
                            else {
                                td.textContent = 'empty';
                            }
                        }
                    }
                }
                if (gridStatus)
                    gridStatus.textContent = state.imgStudioGridCancel ? ('cancelled (' + done + '/' + total + ')') : ('done (' + done + '/' + total + ')');
            }
            catch (e) {
                const msg = e && e.message ? e.message : String(e);
                if (gridStatus)
                    gridStatus.textContent = 'error: ' + msg;
                imgStudioShowError('Parameter Grid: ' + msg);
            }
            finally {
                state.imgStudioGridRunning = false;
                stopImgProgress(state.imgStudioGridCancel ? 'cancelled' : 'done', state.imgStudioGridCancel ? 0 : 100);
                imgStudioSetBusy(false);
                gridRunBtn.disabled = false;
                if (gridCancelBtn)
                    gridCancelBtn.disabled = true;
            }
        });
    // Ctrl+Enter / Cmd+Enter runs active workflow; Ctrl+ArrowUp/Down adjusts prompt emphasis; C8 Autocomplete
    ['img_prompt', 'img_neg_prompt'].forEach((tid) => {
        const ta = document.getElementById(tid);
        if (ta) {
            ta.addEventListener('input', () => {
                if (tid === 'img_prompt') {
                    imgStudioUpdateWildcardPreview();
                    imgStudioScheduleTokenCount();
                }
                else if (tid === 'img_neg_prompt') {
                    state.imgStudioUserEditedNegPrompt = true;
                }
                imgStudioShowAutocomplete(ta);
            });
            ta.addEventListener('blur', () => { setTimeout(imgStudioHideAutocomplete, 120); });
            ta.addEventListener('keydown', (ev) => {
                const popup = document.getElementById('img_ac_popup');
                if (popup && popup.classList.contains('visible') && state.imgStudioAcMatches.length > 0) {
                    if (ev.key === 'ArrowDown') {
                        ev.preventDefault();
                        state.imgStudioAcIndex = (state.imgStudioAcIndex + 1) % state.imgStudioAcMatches.length;
                        popup.querySelectorAll('.img-studio-ac-item').forEach((el, i) => el.classList.toggle('active', i === state.imgStudioAcIndex));
                        return;
                    }
                    if (ev.key === 'ArrowUp') {
                        ev.preventDefault();
                        state.imgStudioAcIndex = (state.imgStudioAcIndex - 1 + state.imgStudioAcMatches.length) % state.imgStudioAcMatches.length;
                        popup.querySelectorAll('.img-studio-ac-item').forEach((el, i) => el.classList.toggle('active', i === state.imgStudioAcIndex));
                        return;
                    }
                    if (ev.key === 'Tab' || (ev.key === 'Enter' && !ev.ctrlKey && !ev.metaKey)) {
                        ev.preventDefault();
                        imgStudioAcceptAutocomplete(Math.max(0, state.imgStudioAcIndex));
                        return;
                    }
                    if (ev.key === 'Escape') {
                        ev.preventDefault();
                        imgStudioHideAutocomplete();
                        return;
                    }
                }
                if ((ev.ctrlKey || ev.metaKey) && ev.key === 'Enter') {
                    ev.preventDefault();
                    runPrimaryAction();
                }
                else if (ev.ctrlKey && ev.key === 'ArrowUp') {
                    ev.preventDefault();
                    imgStudioAdjustEmphasis(ta, 0.1);
                }
                else if (ev.ctrlKey && ev.key === 'ArrowDown') {
                    ev.preventDefault();
                    imgStudioAdjustEmphasis(ta, -0.1);
                }
            });
        }
    });
    const seedElForWc = document.getElementById('img_seed');
    if (seedElForWc)
        seedElForWc.addEventListener('input', imgStudioUpdateWildcardPreview);
    // Wave A/B: Quality Profiles & Tiled Upscale badge
    document.querySelectorAll('#img_quality_profiles [data-quality-profile]').forEach((btn) => {
        btn.addEventListener('click', () => imgStudioApplyQualityProfile(btn.getAttribute('data-quality-profile') || 'balanced'));
    });
    const tiledChk = document.getElementById('img_tiled_enable');
    const tiledScale = document.getElementById('img_tiled_scale');
    if (tiledChk)
        tiledChk.addEventListener('change', imgStudioUpdateTiledBadge);
    if (tiledScale)
        tiledScale.addEventListener('input', imgStudioUpdateTiledBadge);
    // C2: Layers drawer buttons
    sc.wireAssist('img_layer_add_raster_btn', () => imgStudioAddLayer('raster'));
    sc.wireAssist('img_layer_add_mask_btn', () => imgStudioAddLayer('mask'));
    sc.wireAssist('img_layer_add_control_btn', () => imgStudioAddLayer('control'));
    sc.wireAssist('img_layer_add_adjust_btn', () => {
        imgStudioEnsureLayers();
        const id = 'layer_' + (state.imgStudioNextLayerId++);
        state.imgStudioLayers.push({
            id: id,
            name: 'Adjust ' + (state.imgStudioNextLayerId - 1),
            type: 'adjustment',
            kind: 'adjustment',
            visible: true,
            opacity: 1.0,
            blend: 'normal',
            isBase: false,
            isBaseMask: false,
            canvas: null,
            layerOp: { kind: 'adjustment', brightness: 0, contrast: 0, saturation: 0, hue_deg: 0, exposure: 0, gamma: 1 },
        });
        state.imgStudioActiveLayerId = id;
        imgStudioCompositeLayersPreview();
        imgStudioRenderLayersList();
    });
    sc.wireAssist('img_layer_flatten_btn', () => imgStudioFlattenLayersToCanvas());
    sc.wireAssist('img_layer_clear_ai_btn', () => {
        const hasAi = state.imgStudioLayers.some((l) => l && l.aiGenerated);
        if (!hasAi) {
            imgStudioSetStatus('no AI layers to clear', undefined, false);
            return;
        }
        imgStudioPushUndo();
        state.imgStudioLayers = state.imgStudioLayers.filter((l) => !(l && l.aiGenerated));
        if (!state.imgStudioLayers.some((l) => l && l.id === state.imgStudioActiveLayerId))
            state.imgStudioActiveLayerId = 'layer_base';
        state.imgStudioCanvasRev++;
        imgStudioCompositeLayersPreview();
        imgStudioRenderLayersList();
        imgStudioRenderAiEditChat();
        imgStudioSetStatus('cleared AI layers', undefined, false);
    });
    const cmpBtn = document.getElementById('img_canvas_compare_btn');
    if (cmpBtn) {
        const setBeforeCompare = (on) => {
            state.imgStudioBeforeCompareActive = !!on;
            cmpBtn.classList.toggle('active', state.imgStudioBeforeCompareActive);
            cmpBtn.setAttribute('aria-pressed', state.imgStudioBeforeCompareActive ? 'true' : 'false');
            imgStudioCompositeLayersPreview();
            imgStudioRenderMaskOverlay();
        };
        let cmpHoldTimer = 0;
        let cmpHeld = false;
        cmpBtn.addEventListener('pointerdown', () => {
            cmpHeld = false;
            cmpHoldTimer = setTimeout(() => {
                cmpHeld = true;
                setBeforeCompare(true);
            }, 180);
        });
        const endHold = () => {
            if (cmpHoldTimer) {
                clearTimeout(cmpHoldTimer);
                cmpHoldTimer = 0;
            }
            if (cmpHeld) {
                setBeforeCompare(false);
                cmpHeld = false;
            }
        };
        cmpBtn.addEventListener('pointerup', endHold);
        cmpBtn.addEventListener('pointerleave', endHold);
        cmpBtn.addEventListener('pointercancel', endHold);
        cmpBtn.addEventListener('click', (ev) => {
            if (cmpHeld) {
                ev.preventDefault();
                return;
            }
            setBeforeCompare(!state.imgStudioBeforeCompareActive);
        });
    }
    sc.wireAssist('img_scan_to_art_btn', () => {
        const negEl = document.getElementById('img_neg_prompt');
        if (negEl) {
            negEl.value = 'sketch, pencil, monochrome, paper texture, scan artifacts';
            state.imgStudioUserEditedNegPrompt = true;
        }
        let cnNote = 'no matching ControlNet model found';
        const existingCn = Array.isArray(state.imgStudioCnUnits) ? state.imgStudioCnUnits.find((u) => u && (u.preprocessor === 'lineart' || u.preprocessor === 'canny' || u.preprocessor === 'scribble')) : null;
        if (existingCn) {
            existingCn.enabled = true;
            existingCn.weight = 0.75;
            existingCn.guidance_start = 0.0;
            existingCn.guidance_end = 0.65;
            cnNote = 'updated ' + existingCn.preprocessor + ' CN unit';
            if (typeof imgStudioRenderCnUnits === 'function')
                imgStudioRenderCnUnits();
        }
        else if (typeof imgStudioAddCnUnit === 'function') {
            const info = typeof imgStudioActiveModelInfo === 'function' ? imgStudioActiveModelInfo() : { arch: '' };
            let pre = 'lineart';
            let bestModel = typeof imgStudioPickBestCnForPreproc === 'function' ? imgStudioPickBestCnForPreproc(pre, info.arch) : '';
            if (!bestModel) {
                pre = 'canny';
                bestModel = typeof imgStudioPickBestCnForPreproc === 'function' ? imgStudioPickBestCnForPreproc(pre, info.arch) : '';
            }
            if (bestModel) {
                imgStudioAddCnUnit({ model: bestModel, preprocessor: pre, weight: 0.75, guidance_start: 0.0, guidance_end: 0.65 });
                cnNote = 'added ' + pre + ' CN (' + bestModel + ')';
            }
        }
        imgStudioSetStatus('Scan-to-Art prompt/CN preset applied (' + cnNote + ') · optional cleanup via /v1/image/ops tone.scan_cleanup', undefined, false);
    });
    sc.collectMaskEditFields = collectMaskEditFields;
    sc.startImgProgress = startImgProgress;
    sc.stopImgProgress = stopImgProgress;
}
