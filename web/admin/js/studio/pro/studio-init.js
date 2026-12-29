import { reqJson } from '../../core/api-sse.js';
import { state } from '../../store/state.js';
import { imgStudioAgentLoadCtx } from '../agent/agent-skills.js';
import { imgStudioBuildGradientMap, imgStudioLiveWirePath } from '../core/canvas-tools.js';
import { imgStudioAddCnUnit, imgStudioCanvasB64, imgStudioPickBestCnForPreproc, imgStudioRenderCnUnits, imgStudioUpdateCnCount } from '../core/controlnet.js';
import { imgStudioActiveModelInfo, imgStudioBeginAbortableOp, imgStudioCloseModal, imgStudioEndAbortableOp, imgStudioIntOr, imgStudioIsAllowedMime, IMG_STUDIO_MAX_GALLERY, imgStudioMimeToExt, imgStudioModalFocusable, imgStudioNumOr, imgStudioOpenModal, imgStudioPostprocPayload, imgStudioSetStatus, imgStudioSetWorkflow, imgStudioShowError, imgStudioUpdateDimsAndTips, imgStudioUpdateLoraCount, imgStudioUpdateMaskBadge, imgStudioUpdateStageBadge, IMG_STUDIO_ZONE_COLORS } from '../core/core.js';
import { imgStudioBuildPayload, imgStudioFormatBytes, imgStudioLoadCatalogs, imgStudioMkTd, imgStudioRenderGallery, imgStudioRenderResult, imgStudioSafeFmt, imgStudioSetBusy, imgStudioSyncOutputButtons, imgStudioUpdateCompareView } from '../core/payload-history.js';
import { imgStudioExecuteEditorOps } from '../edit/layers-exec.js';
import { imgStudioRenderLayerOpToCtx } from '../edit/layers-render.js';
import { imgStudioCheckPromptAssistStatus, imgStudioExpandWildcards } from '../edit/prompt-assist.js';
import { imgStudioRenderSvgToImage, imgStudioSanitizeSvg } from '../edit/svg-sanitizer.js';
import { wireStudioBrushEngine } from './brush-engine.js';
import { wireStudioCanvasControls } from './canvas-controls.js';
import { wireStudioCanvasEvents } from './canvas-events.js';
import { imgStudioApplyViewTransform, imgStudioBase64ToBytes, imgStudioBuildZip, imgStudioCompositeLayersPreview, imgStudioDownloadBlob, imgStudioEnsureLayers, imgStudioRenderLayersList, imgStudioResetViewZoom } from './pro-helpers.js';
import { imgStudioApplyRecipe, imgStudioDefaultPosePerson, imgStudioExportPoseDataUrl, imgStudioHideAutocomplete, imgStudioIdbClearAll, imgStudioIdbLoadAll, imgStudioIdbSaveEntry, imgStudioLoadRecipes, imgStudioNormalizeZone, imgStudioOpenPoseEditor, imgStudioPopulateAbModal, IMG_STUDIO_POSE_NAMES, imgStudioRenderPoseMap, imgStudioRenderRecipesSelect, imgStudioRenderZonesList, imgStudioRenderZonesOverlay, imgStudioSanitizeRecipeParams, imgStudioSaveRecipesStorage, imgStudioScheduleTokenCount, imgStudioSyncAbPanes, imgStudioSyncPosePersonSelect, imgStudioUpdateTiledBadge, imgStudioUpdateWildcardPreview } from './pro-pose-recipes.js';
import { wireStudioModals } from './studio-modals.js';

export function wireImageStudio() {
    const canvas = document.getElementById('img_canvas');
    if (!canvas)
        return;
    imgStudioAgentLoadCtx();
    const ctx = canvas.getContext('2d');
    if (ctx) {
        ctx.fillStyle = '#ffffff';
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
    }
    state.imgStudioMaskBuf = document.createElement('canvas');
    state.imgStudioMaskBuf.width = canvas.width;
    state.imgStudioMaskBuf.height = canvas.height;
    state.imgStudioMaskCtx = state.imgStudioMaskBuf.getContext('2d');
    if (state.imgStudioMaskCtx) {
        state.imgStudioMaskCtx.lineCap = 'round';
        state.imgStudioMaskCtx.lineJoin = 'round';
    }
    const sc = { canvas, ctx, pcMagAnchors: [], pcMagCommittedPath: [], pcMagPreviewSeg: [] };
    wireStudioBrushEngine(sc);
    wireStudioCanvasEvents(sc);
    wireStudioCanvasControls(sc);
    wireStudioModals(sc);
    let imgStudioLayerModalMode = 'vector';
    const openLayerModal = (mode) => {
        const modal = document.getElementById('img_layer_modal');
        if (!modal)
            return;
        imgStudioLayerModalMode = mode;
        const title = document.getElementById('img_layer_modal_title');
        const nameInp = document.getElementById('img_layer_modal_name');
        const hint = document.getElementById('img_layer_modal_hint');
        const ta = document.getElementById('img_layer_modal_input');
        const err = document.getElementById('img_layer_modal_err');
        if (err) {
            err.textContent = '';
            err.style.display = 'none';
        }
        if (mode === 'svg') {
            if (title) title.textContent = 'Add Sanitized SVG Layer';
            if (nameInp) nameInp.value = 'SVG Layer';
            if (hint) hint.textContent = 'Strict allowlist (max 32 KiB). No <script>, <foreignObject>, on*, external href/url().';
            if (ta) ta.value = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200">\n  <circle cx="100" cy="100" r="60" fill="#38bdf8" fill-opacity="0.5" stroke="#ffffff" stroke-width="4"/>\n</svg>';
        }
        else {
            if (title) title.textContent = 'Add Vector Shapes Layer (JSON)';
            if (nameInp) nameInp.value = 'Vector Layer';
            if (hint) hint.textContent = 'Array of shapes (rect, round_rect, ellipse, line, polygon, polyline, path, text) in normalized 0..1 coords.';
            if (ta) ta.value = '[\n  { "type": "round_rect", "x": 0.1, "y": 0.1, "w": 0.8, "h": 0.2, "radius": 0.04, "fill": "rgba(15,23,42,0.7)", "stroke": "#38bdf8", "stroke_width": 2 },\n  { "type": "text", "x": 0.15, "y": 0.15, "text": "Title", "font_size": 36, "fill": "#ffffff" }\n]';
        }
        modal.classList.add('open');
    };
    const closeLayerModal = () => {
        const modal = document.getElementById('img_layer_modal');
        if (modal)
            modal.classList.remove('open');
    };
    sc.wireAssist('img_layer_add_vector_btn', () => openLayerModal('vector'));
    sc.wireAssist('img_layer_add_svg_btn', () => openLayerModal('svg'));
    sc.wireAssist('img_layer_modal_close_btn', closeLayerModal);
    sc.wireAssist('img_layer_modal_cancel_btn', closeLayerModal);
    sc.wireAssist('img_layer_modal_submit_btn', async () => {
        const ta = document.getElementById('img_layer_modal_input');
        const nameInp = document.getElementById('img_layer_modal_name');
        const err = document.getElementById('img_layer_modal_err');
        const raw = ta ? String(ta.value || '') : '';
        const showErr = (msg) => {
            if (err) {
                err.textContent = msg;
                err.style.display = 'block';
            }
        };
        const base = document.getElementById('img_canvas');
        const bw = base ? base.width : 512;
        const bh = base ? base.height : 512;
        if (imgStudioLayerModalMode === 'svg') {
            const san = imgStudioSanitizeSvg(raw);
            if (!san.ok) {
                showErr(san.error);
                return;
            }
            try {
                const svgImg = await imgStudioRenderSvgToImage(san.svg);
                const out = document.createElement('canvas');
                out.width = bw;
                out.height = bh;
                const octx = out.getContext('2d');
                const op = { kind: 'svg', svg: san.svg, opacity: 1, blend_mode: 'normal', dst_region: { x1: 0, y1: 0, x2: 1, y2: 1 } };
                imgStudioRenderLayerOpToCtx(octx, op, bw, bh, null, svgImg);
                imgStudioEnsureLayers();
                const id = 'layer_' + (state.imgStudioNextLayerId++);
                state.imgStudioLayers.push({ id: id, name: (nameInp && nameInp.value.trim()) || 'SVG Layer', type: 'svg', kind: 'svg', visible: true, opacity: 1.0, blend: 'normal', isBase: false, isBaseMask: false, canvas: out, layerOp: op });
                state.imgStudioActiveLayerId = id;
                imgStudioCompositeLayersPreview();
                imgStudioRenderLayersList();
                closeLayerModal();
            }
            catch (e) {
                showErr(e && e.message ? e.message : String(e));
            }
        }
        else {
            let shapes;
            try {
                shapes = JSON.parse(raw);
            }
            catch (e) {
                showErr('Invalid JSON: ' + (e && e.message ? e.message : String(e)));
                return;
            }
            if (!Array.isArray(shapes) || shapes.length === 0) {
                showErr('Shapes must be a non-empty JSON array.');
                return;
            }
            const out = document.createElement('canvas');
            out.width = bw;
            out.height = bh;
            const octx = out.getContext('2d');
            const op = { kind: 'vector', shapes: shapes, opacity: 1, blend_mode: 'normal', dst_region: { x1: 0, y1: 0, x2: 1, y2: 1 } };
            imgStudioRenderLayerOpToCtx(octx, op, bw, bh, null, null);
            imgStudioEnsureLayers();
            const id = 'layer_' + (state.imgStudioNextLayerId++);
            state.imgStudioLayers.push({ id: id, name: (nameInp && nameInp.value.trim()) || 'Vector Layer', type: 'vector', kind: 'vector', visible: true, opacity: 1.0, blend: 'normal', isBase: false, isBaseMask: false, canvas: out, layerOp: op });
            state.imgStudioActiveLayerId = id;
            imgStudioCompositeLayersPreview();
            imgStudioRenderLayersList();
            closeLayerModal();
        }
    });
    const svgTa = document.getElementById('img_layer_modal_input');
    if (svgTa) {
        svgTa.addEventListener('input', () => {
            const err = document.getElementById('img_layer_modal_err');
            if (!err)
                return;
            if (imgStudioLayerModalMode === 'svg') {
                const san = imgStudioSanitizeSvg(svgTa.value);
                if (!san.ok) {
                    err.textContent = san.error;
                    err.style.display = 'block';
                }
                else {
                    err.textContent = '';
                    err.style.display = 'none';
                }
            }
        });
    }
    sc.wireAssist('img_ref_preview_close_btn', () => {
        const modal = document.getElementById('img_ref_preview_modal');
        if (modal)
            modal.classList.remove('open');
    });
    // Quick Grade & Filters (#img_ops_panel) — every action dispatches via unified imgStudioExecuteEditorOps bus.
    const opNumVal = (id, fb) => imgStudioNumOr((document.getElementById(id) || {}).value, fb);
    const runQuickOp = async (ops, label) => {
        const res = await imgStudioExecuteEditorOps(ops, {});
        if (res.ok && res.appliedOps.length > 0)
            imgStudioSetStatus(label + ' applied', undefined, false);
        else if (res.skippedOps.length > 0)
            imgStudioSetStatus(res.skippedOps[0], undefined, true);
        else if (res.error)
            imgStudioSetStatus(res.error, undefined, res.error !== 'cancelled');
    };
    sc.wireAssist('img_op_wb_apply', () => runQuickOp([{
        op: 'tone.white_balance',
        temp: opNumVal('img_op_wb_temp', 0),
        tint: opNumVal('img_op_wb_tint', 0),
        vibrance: opNumVal('img_op_wb_vibrance', 0),
    }], 'white balance'));
    sc.wireAssist('img_op_lvl_apply', () => runQuickOp([{
        op: 'tone.levels',
        black: opNumVal('img_op_lvl_black', 0),
        gamma: opNumVal('img_op_lvl_gamma', 1),
        white: opNumVal('img_op_lvl_white', 1),
    }], 'levels'));
    sc.wireAssist('img_op_sh_apply', () => runQuickOp([{
        op: 'tone.shadow_highlight',
        shadows: opNumVal('img_op_sh_shadows', 0),
        highlights: opNumVal('img_op_sh_highlights', 0),
    }], 'shadows/highlights'));
    sc.wireAssist('img_op_usm_apply', () => runQuickOp([{
        op: 'fx.sharpen',
        amount: opNumVal('img_op_usm_amount', 0.6),
        radius: opNumVal('img_op_usm_radius', 1.5),
    }], 'unsharp mask'));
    sc.wireAssist('img_op_blur_apply', () => runQuickOp([{
        op: 'fx.blur',
        kind: String((document.getElementById('img_op_blur_kind') || {}).value || 'gaussian'),
        radius: opNumVal('img_op_blur_radius', 4),
    }], 'blur'));
    sc.wireAssist('img_op_vig_apply', () => runQuickOp([{
        op: 'fx.vignette',
        amount: opNumVal('img_op_vig_amount', 0.35),
    }], 'vignette'));
    sc.wireAssist('img_op_ds_apply', () => runQuickOp([{
        op: 'style.set',
        style: 'shadow',
        blur: opNumVal('img_op_ds_blur', 12),
        offset_x: opNumVal('img_op_ds_offset', 8),
        offset_y: opNumVal('img_op_ds_offset', 8),
    }], 'drop shadow'));
    sc.wireAssist('img_op_cutout_apply', () => runQuickOp([{ op: 'sel.subject' }], 'subject cutout'));
    // C5: Regional Zones drawer buttons
    sc.wireAssist('img_zone_add_btn', () => {
        const norm = imgStudioNormalizeZone({ x1: 0.1, y1: 0.1, x2: 0.5, y2: 0.9, prompt: '', weight: 1.0, feather: 0.05 });
        norm.id = 'zone_' + (state.imgStudioNextZoneId++);
        norm.color = IMG_STUDIO_ZONE_COLORS[(state.imgStudioNextZoneId - 2) % IMG_STUDIO_ZONE_COLORS.length];
        state.imgStudioZones.push(norm);
        imgStudioRenderZonesList();
        imgStudioRenderZonesOverlay();
    });
    sc.wireAssist('img_zone_clear_btn', () => {
        state.imgStudioZones = [];
        imgStudioRenderZonesList();
        imgStudioRenderZonesOverlay();
    });
    // C4: Skeleton Pose Editor Modal wiring
    sc.wireAssist('img_pose_editor_btn', () => imgStudioOpenPoseEditor(null));
    const poseModal = document.getElementById('img_pose_modal');
    const poseCanvas = document.getElementById('img_pose_canvas');
    const closePoseModal = () => imgStudioCloseModal(poseModal, 'visible');
    sc.wireAssist('img_pose_close_btn', closePoseModal);
    if (poseModal)
        poseModal.addEventListener('click', (ev) => { if (ev.target === poseModal)
            closePoseModal(); });
    const posePersonSel = document.getElementById('img_pose_person_sel');
    if (posePersonSel)
        posePersonSel.addEventListener('change', () => {
            state.imgStudioPoseActivePerson = Math.max(0, Math.min(state.imgStudioPosePeople.length - 1, parseInt(posePersonSel.value, 10) || 0));
            imgStudioRenderPoseMap(poseCanvas, state.imgStudioPosePeople, true, state.imgStudioPoseActivePerson);
        });
    sc.wireAssist('img_pose_add_btn', () => {
        const off = (state.imgStudioPosePeople.length % 2 === 1) ? 0.18 : -0.18;
        state.imgStudioPosePeople.push(imgStudioDefaultPosePerson(off));
        state.imgStudioPoseActivePerson = state.imgStudioPosePeople.length - 1;
        imgStudioSyncPosePersonSelect();
        imgStudioRenderPoseMap(poseCanvas, state.imgStudioPosePeople, true, state.imgStudioPoseActivePerson);
    });
    sc.wireAssist('img_pose_del_btn', () => {
        if (state.imgStudioPosePeople.length <= 1)
            return;
        state.imgStudioPosePeople.splice(state.imgStudioPoseActivePerson, 1);
        state.imgStudioPoseActivePerson = Math.max(0, state.imgStudioPoseActivePerson - 1);
        imgStudioSyncPosePersonSelect();
        imgStudioRenderPoseMap(poseCanvas, state.imgStudioPosePeople, true, state.imgStudioPoseActivePerson);
    });
    sc.wireAssist('img_pose_mirror_btn', () => {
        const p = state.imgStudioPosePeople[state.imgStudioPoseActivePerson];
        if (!p)
            return;
        const mirrored = p.map(([x, y]) => [Math.max(0.02, Math.min(0.98, 1 - x)), y]);
        [[2, 5], [3, 6], [4, 7], [8, 11], [9, 12], [10, 13], [14, 15], [16, 17]].forEach(([a, b]) => {
            if (a < mirrored.length && b < mirrored.length) {
                const tmp = mirrored[a];
                mirrored[a] = mirrored[b];
                mirrored[b] = tmp;
            }
        });
        state.imgStudioPosePeople[state.imgStudioPoseActivePerson] = mirrored;
        imgStudioRenderPoseMap(poseCanvas, state.imgStudioPosePeople, true, state.imgStudioPoseActivePerson);
    });
    sc.wireAssist('img_pose_reset_btn', () => {
        state.imgStudioPosePeople[state.imgStudioPoseActivePerson] = imgStudioDefaultPosePerson(0);
        imgStudioRenderPoseMap(poseCanvas, state.imgStudioPosePeople, true, state.imgStudioPoseActivePerson);
    });
    sc.wireAssist('img_pose_dl_btn', () => {
        const url = imgStudioExportPoseDataUrl();
        const a = document.createElement('a');
        a.href = url;
        a.download = 'esv_pose_map.png';
        document.body.appendChild(a);
        a.click();
        a.remove();
    });
    sc.wireAssist('img_pose_apply_btn', () => {
        const url = imgStudioExportPoseDataUrl();
        let unit = state.imgStudioPoseTargetUnitId ? state.imgStudioCnUnits.find((u) => u.id === state.imgStudioPoseTargetUnitId) : null;
        if (unit) {
            unit.image_b64 = url;
            unit.preprocessor = 'none';
            unit.preview_b64 = url.replace(/^data:[^;]+;base64,/, '');
            unit.preview_mime = 'image/png';
        }
        else {
            const info = imgStudioActiveModelInfo();
            const bestModel = imgStudioPickBestCnForPreproc('openpose', info.arch);
            unit = imgStudioAddCnUnit({ model: bestModel, preprocessor: 'none', image_b64: url });
            unit.preview_b64 = url.replace(/^data:[^;]+;base64,/, '');
            unit.preview_mime = 'image/png';
        }
        imgStudioRenderCnUnits();
        closePoseModal();
        imgStudioSetStatus('applied pose map to ControlNet unit', undefined, false);
    });
    if (poseCanvas) {
        const posePt = (ev) => {
            const r = poseCanvas.getBoundingClientRect();
            return { x: Math.max(0.01, Math.min(0.99, (ev.clientX - r.left) / r.width)), y: Math.max(0.01, Math.min(0.99, (ev.clientY - r.top) / r.height)) };
        };
        poseCanvas.addEventListener('pointerdown', (ev) => {
            const pt = posePt(ev);
            let bestP = state.imgStudioPoseActivePerson;
            let bestK = -1;
            let bestD = 0.045;
            state.imgStudioPosePeople.forEach((pts, pIdx) => {
                pts.forEach((kp, kIdx) => {
                    const d = Math.hypot(pt.x - kp[0], pt.y - kp[1]);
                    if (d < bestD) {
                        bestD = d;
                        bestP = pIdx;
                        bestK = kIdx;
                    }
                });
            });
            if (bestK >= 0) {
                state.imgStudioPoseActivePerson = bestP;
                state.imgStudioPoseDragIdx = bestK;
                imgStudioSyncPosePersonSelect();
                try {
                    poseCanvas.setPointerCapture(ev.pointerId);
                }
                catch (_e) { }
            }
        });
        poseCanvas.addEventListener('pointermove', (ev) => {
            if (state.imgStudioPoseDragIdx < 0)
                return;
            const pt = posePt(ev);
            const person = state.imgStudioPosePeople[state.imgStudioPoseActivePerson];
            if (person && person[state.imgStudioPoseDragIdx]) {
                person[state.imgStudioPoseDragIdx] = [pt.x, pt.y];
                imgStudioRenderPoseMap(poseCanvas, state.imgStudioPosePeople, true, state.imgStudioPoseActivePerson);
                const hint = document.getElementById('img_pose_hint');
                if (hint)
                    hint.textContent = IMG_STUDIO_POSE_NAMES[state.imgStudioPoseDragIdx] + ': (' + pt.x.toFixed(2) + ', ' + pt.y.toFixed(2) + ')';
            }
        });
        const stopPoseDrag = () => { state.imgStudioPoseDragIdx = -1; };
        poseCanvas.addEventListener('pointerup', stopPoseDrag);
        poseCanvas.addEventListener('pointercancel', stopPoseDrag);
    }
    // C7: Rich Gallery Search, Favorites, Tags, Opt-In Session Memory Pin, A/B Modal & ZIP Export
    const galSearch = document.getElementById('img_gallery_search');
    if (galSearch)
        galSearch.addEventListener('input', () => { state.imgStudioGallerySearch = galSearch.value; imgStudioRenderGallery(); });
    const galFavFilter = document.getElementById('img_gallery_fav_filter');
    if (galFavFilter)
        galFavFilter.addEventListener('change', () => { state.imgStudioGalleryFavOnly = galFavFilter.checked; imgStudioRenderGallery(); });
    sc.wireAssist('img_gallery_fav_btn', () => {
        const sel = state.imgStudioSelectedGalleryIdx >= 0 ? state.imgStudioGallery[state.imgStudioSelectedGalleryIdx] : null;
        if (!sel)
            return;
        sel.favorite = !sel.favorite;
        if (state.imgStudioGalleryPersist)
            imgStudioIdbSaveEntry(sel);
        imgStudioRenderGallery();
        imgStudioSyncOutputButtons();
    });
    const galTags = document.getElementById('img_gallery_tags_input');
    if (galTags)
        galTags.addEventListener('change', () => {
            const sel = state.imgStudioSelectedGalleryIdx >= 0 ? state.imgStudioGallery[state.imgStudioSelectedGalleryIdx] : null;
            if (!sel)
                return;
            sel.tags = galTags.value.split(',').map((s) => s.trim()).filter(Boolean);
            if (state.imgStudioGalleryPersist)
                imgStudioIdbSaveEntry(sel);
            imgStudioRenderGallery();
        });
    const persistChk = document.getElementById('img_gallery_persist_chk');
    const clearDbBtn = document.getElementById('img_gallery_clear_db_btn');
    if (persistChk)
        persistChk.addEventListener('change', async () => {
            state.imgStudioGalleryPersist = persistChk.checked;
            if (clearDbBtn)
                clearDbBtn.style.display = state.imgStudioGalleryPersist ? 'inline-flex' : 'none';
            if (state.imgStudioGalleryPersist) {
                const saved = await imgStudioIdbLoadAll();
                if (saved.length > 0) {
                    const seen = new Set(state.imgStudioGallery.map((e) => e.id));
                    saved.sort((a, b) => (b.created_at || 0) - (a.created_at || 0)).forEach((e) => {
                        if (e && e.id && e.uri && !seen.has(e.id))
                            state.imgStudioGallery.push(e);
                    });
                    if (state.imgStudioGallery.length > IMG_STUDIO_MAX_GALLERY)
                        state.imgStudioGallery.length = IMG_STUDIO_MAX_GALLERY;
                }
                for (const e of state.imgStudioGallery)
                    imgStudioIdbSaveEntry(e);
                imgStudioRenderGallery();
                imgStudioSyncOutputButtons();
                imgStudioSetStatus('session memory pin enabled', undefined, false);
            }
            else {
                imgStudioSetStatus('session memory pin disabled', undefined, false);
            }
        });
    if (clearDbBtn)
        clearDbBtn.addEventListener('click', async () => {
            await imgStudioIdbClearAll();
            imgStudioSetStatus('cleared pinned session gallery', undefined, false);
        });
    const abModal = document.getElementById('img_ab_modal');
    const closeAbModal = () => imgStudioCloseModal(abModal, 'visible');
    sc.wireAssist('img_gallery_ab_btn', () => {
        if (state.imgStudioGallery.length < 2)
            return;
        imgStudioPopulateAbModal();
        imgStudioOpenModal(abModal, 'visible', document.getElementById('img_ab_close_btn'), closeAbModal);
    });
    sc.wireAssist('img_ab_close_btn', closeAbModal);
    if (abModal)
        abModal.addEventListener('click', (ev) => { if (ev.target === abModal)
            closeAbModal(); });
    const abSelA = document.getElementById('img_ab_sel_a');
    const abSelB = document.getElementById('img_ab_sel_b');
    if (abSelA)
        abSelA.addEventListener('change', imgStudioSyncAbPanes);
    if (abSelB)
        abSelB.addEventListener('change', imgStudioSyncAbPanes);
    sc.wireAssist('img_gallery_zip_btn', () => {
        if (state.imgStudioGallery.length === 0)
            return;
        const files = state.imgStudioGallery.map((e, i) => ({
            name: 'esv_' + String(i + 1).padStart(2, '0') + '_seed_' + (e.seed !== null ? e.seed : 0) + '.' + imgStudioSafeFmt(e.fmt),
            data: imgStudioBase64ToBytes(e.b64),
        }));
        const zipBytes = imgStudioBuildZip(files);
        imgStudioDownloadBlob(new Blob([zipBytes], { type: 'application/zip' }), 'esv_gallery.zip');
        imgStudioSetStatus('exported ' + files.length + ' image(s) to ZIP', undefined, false);
    });
    // C9: Saved Recipes (session memory JSON only — zero disk writes, zero images)
    sc.wireAssist('img_recipe_save_btn', () => {
        const nameEl = document.getElementById('img_recipe_name');
        const nm = nameEl ? nameEl.value.trim() : '';
        if (!nm) {
            imgStudioSetStatus('enter recipe name', undefined, true);
            return;
        }
        const p = imgStudioBuildPayload(false);
        const bindArch = !!(document.getElementById('img_recipe_bind_arch') || {}).checked;
        if (bindArch) {
            const info = imgStudioActiveModelInfo();
            p.arch = info.rawArch || info.arch;
        }
        const safe = imgStudioSanitizeRecipeParams(p);
        const existingIdx = state.imgStudioRecipes.findIndex((r) => r.name === nm);
        const rec = { name: nm, params: safe, updated_at: Date.now() };
        if (existingIdx >= 0)
            state.imgStudioRecipes[existingIdx] = rec;
        else
            state.imgStudioRecipes.push(rec);
        imgStudioSaveRecipesStorage();
        imgStudioRenderRecipesSelect();
        imgStudioSetStatus('saved recipe "' + nm + '"', undefined, false);
    });
    sc.wireAssist('img_recipe_apply_btn', () => {
        const sel = document.getElementById('img_recipe_select');
        const idx = sel ? parseInt(sel.value, 10) : -1;
        if (idx >= 0 && idx < state.imgStudioRecipes.length)
            imgStudioApplyRecipe(state.imgStudioRecipes[idx]);
    });
    sc.wireAssist('img_recipe_rename_btn', () => {
        const sel = document.getElementById('img_recipe_select');
        const nameEl = document.getElementById('img_recipe_name');
        const idx = sel ? parseInt(sel.value, 10) : -1;
        const nn = nameEl ? nameEl.value.trim() : '';
        if (idx >= 0 && idx < state.imgStudioRecipes.length && nn) {
            state.imgStudioRecipes[idx].name = nn;
            state.imgStudioRecipes[idx].updated_at = Date.now();
            imgStudioSaveRecipesStorage();
            imgStudioRenderRecipesSelect();
        }
    });
    sc.wireAssist('img_recipe_delete_btn', () => {
        const sel = document.getElementById('img_recipe_select');
        const idx = sel ? parseInt(sel.value, 10) : -1;
        if (idx >= 0 && idx < state.imgStudioRecipes.length) {
            state.imgStudioRecipes.splice(idx, 1);
            imgStudioSaveRecipesStorage();
            imgStudioRenderRecipesSelect();
        }
    });
    sc.wireAssist('img_recipe_export_btn', () => {
        const clean = state.imgStudioRecipes.map((r) => ({ name: r.name, params: imgStudioSanitizeRecipeParams(r.params), updated_at: r.updated_at }));
        imgStudioDownloadBlob(new Blob([JSON.stringify(clean, null, 2)], { type: 'application/json' }), 'esv_recipes.json');
    });
    const recImp = document.getElementById('img_recipe_import_file');
    if (recImp)
        recImp.addEventListener('change', () => {
            const f = recImp.files && recImp.files[0];
            if (!f)
                return;
            if (f.size > 2 * 1024 * 1024) {
                imgStudioShowError('Recipes JSON exceeds 2 MiB limit.');
                recImp.value = '';
                return;
            }
            const rd = new FileReader();
            rd.onload = () => {
                try {
                    const parsed = JSON.parse(String(rd.result || '[]'));
                    const arr = Array.isArray(parsed) ? parsed : [parsed];
                    let added = 0;
                    arr.forEach((r) => {
                        if (r && r.name && r.params && typeof r.params === 'object' && !Array.isArray(r.params)) {
                            state.imgStudioRecipes.push({ name: String(r.name), params: imgStudioSanitizeRecipeParams(r.params), updated_at: Date.now() });
                            added++;
                        }
                    });
                    imgStudioSaveRecipesStorage();
                    imgStudioRenderRecipesSelect();
                    imgStudioSetStatus('imported ' + added + ' recipe(s) (params only)', undefined, false);
                }
                catch (_e) {
                    imgStudioShowError('Invalid recipes JSON file.');
                }
                recImp.value = '';
            };
            rd.readAsText(f);
        });
    // C11: Client-Side Batch Multi-File Edit Queue & ZIP Download
    const renderBatchTable = () => {
        const tb = document.getElementById('img_batch_tbody');
        const stBtn = document.getElementById('img_batch_start_btn');
        const zipBtn = document.getElementById('img_batch_zip_btn');
        const clrBtn = document.getElementById('img_batch_clear_btn');
        const hasDone = state.imgStudioBatchQueue.some((it) => it.status === 'done' && it.outBytes);
        if (stBtn)
            stBtn.disabled = state.imgStudioBatchQueueRunning || state.imgStudioBatchQueue.length === 0;
        if (zipBtn)
            zipBtn.disabled = !hasDone;
        if (clrBtn)
            clrBtn.disabled = state.imgStudioBatchQueueRunning || state.imgStudioBatchQueue.length === 0;
        if (!tb)
            return;
        tb.innerHTML = '';
        if (state.imgStudioBatchQueue.length === 0) {
            const tr = document.createElement('tr');
            const td = document.createElement('td');
            td.colSpan = 4;
            td.className = 'meta';
            td.textContent = 'No files queued.';
            tr.appendChild(td);
            tb.appendChild(tr);
            return;
        }
        state.imgStudioBatchQueue.forEach((it, idx) => {
            const tr = document.createElement('tr');
            tr.append(imgStudioMkTd(String(idx + 1), 'mono'), imgStudioMkTd(it.file.name, ''), imgStudioMkTd(it.status, 'mono'), imgStudioMkTd(it.detail || '', 'meta'));
            tb.appendChild(tr);
        });
    };
    const enqueueBatchFiles = (fileList) => {
        Array.from(fileList || []).forEach((f) => {
            if (f && imgStudioIsAllowedMime(f.type))
                state.imgStudioBatchQueue.push({ file: f, status: 'queued', detail: imgStudioFormatBytes(f.size), outBytes: null, outName: '' });
        });
        renderBatchTable();
    };
    const batchFilesEl = document.getElementById('img_batch_files');
    if (batchFilesEl)
        batchFilesEl.addEventListener('change', () => { enqueueBatchFiles(batchFilesEl.files); batchFilesEl.value = ''; });
    const batchDrop = document.getElementById('img_batch_drop');
    if (batchDrop) {
        batchDrop.addEventListener('dragover', (ev) => { ev.preventDefault(); batchDrop.classList.add('drag-over'); });
        batchDrop.addEventListener('dragleave', () => batchDrop.classList.remove('drag-over'));
        batchDrop.addEventListener('drop', (ev) => {
            ev.preventDefault();
            batchDrop.classList.remove('drag-over');
            if (ev.dataTransfer && ev.dataTransfer.files)
                enqueueBatchFiles(ev.dataTransfer.files);
        });
    }
    sc.wireAssist('img_batch_cancel_btn', () => { state.imgStudioBatchQueueCancel = true; });
    sc.wireAssist('img_batch_clear_btn', () => {
        state.imgStudioBatchQueue = [];
        const bar = document.getElementById('img_batch_progress_bar');
        const st = document.getElementById('img_batch_status');
        if (bar)
            bar.style.width = '0%';
        if (st)
            st.textContent = 'idle';
        renderBatchTable();
    });
    sc.wireAssist('img_batch_zip_btn', () => {
        const files = state.imgStudioBatchQueue.filter((it) => it.status === 'done' && it.outBytes).map((it) => ({ name: it.outName, data: it.outBytes }));
        if (files.length === 0)
            return;
        imgStudioDownloadBlob(new Blob([imgStudioBuildZip(files)], { type: 'application/zip' }), 'esv_batch_output.zip');
    });
    sc.wireAssist('img_batch_start_btn', async () => {
        if (state.imgStudioBatchQueueRunning || state.imgStudioGenerating || state.imgStudioGridRunning || state.imgStudioBatchQueue.length === 0)
            return;
        state.imgStudioBatchQueueRunning = true;
        state.imgStudioBatchQueueCancel = false;
        imgStudioSetBusy(true, 'Running batch queue...');
        const cancelBtn = document.getElementById('img_batch_cancel_btn');
        const bar = document.getElementById('img_batch_progress_bar');
        const st = document.getElementById('img_batch_status');
        const mode = (document.getElementById('img_batch_mode') || {}).value || 'edit';
        const fmtSelVal = (document.getElementById('img_format') || {}).value || 'png';
        if (cancelBtn)
            cancelBtn.disabled = false;
        renderBatchTable();
        try {
            for (let i = 0; i < state.imgStudioBatchQueue.length; i++) {
                const it = state.imgStudioBatchQueue[i];
                if (state.imgStudioBatchQueueCancel) {
                    it.status = 'cancelled';
                    continue;
                }
                it.status = 'processing';
                renderBatchTable();
                if (st)
                    st.textContent = 'Processing ' + (i + 1) + '/' + state.imgStudioBatchQueue.length + ' · ' + it.file.name;
                try {
                    const dataUrl = await new Promise((res, rej) => {
                        const rd = new FileReader();
                        rd.onload = () => res(String(rd.result || ''));
                        rd.onerror = rej;
                        rd.readAsDataURL(it.file);
                    });
                    let resp;
                    const qAbort = imgStudioBeginAbortableOp();
                    try {
                        if (mode === 'postprocess') {
                            resp = await reqJson('/v1/image/postprocess', 'POST', JSON.stringify(imgStudioPostprocPayload(dataUrl)), qAbort ? qAbort.signal : undefined);
                        }
                        else {
                            const p = imgStudioBuildPayload(true);
                            p.prompt = imgStudioExpandWildcards(p.prompt, p.seed);
                            p.negative_prompt = imgStudioExpandWildcards(p.negative_prompt, p.seed);
                            p.image_b64 = dataUrl;
                            p.strength = imgStudioNumOr((document.getElementById('img_edit_strength') || {}).value, 0.75);
                            sc.collectMaskEditFields(p);
                            resp = await reqJson('/v1/images/edits', 'POST', JSON.stringify(p), qAbort ? qAbort.signal : undefined);
                        }
                    }
                    finally {
                        imgStudioEndAbortableOp(qAbort);
                    }
                    const outItem = (resp && resp.data && resp.data[0]) ? resp.data[0] : null;
                    const outB64 = (outItem && outItem.b64_json) || (resp && resp.image_b64) || '';
                    if (!outB64)
                        throw new Error('empty image response');
                    it.outBytes = imgStudioBase64ToBytes(outB64);
                    const respMime = (outItem && outItem.mime_type) || (resp && resp.mime_type) || '';
                    const ext = imgStudioMimeToExt(respMime, mode === 'postprocess' ? 'png' : fmtSelVal);
                    const base = it.file.name.replace(/\.[^.]+$/, '');
                    it.outName = String(i + 1).padStart(2, '0') + '_' + base + '_out.' + ext;
                    it.status = 'done';
                    it.detail = imgStudioFormatBytes(it.outBytes.length);
                }
                catch (e) {
                    if (e && e.name === 'AbortError') {
                        it.status = 'cancelled';
                        it.detail = 'cancelled';
                        break;
                    }
                    it.status = 'error';
                    it.detail = e && e.message ? e.message : String(e);
                }
                if (bar)
                    bar.style.width = Math.round(((i + 1) / state.imgStudioBatchQueue.length) * 100) + '%';
                renderBatchTable();
            }
        }
        finally {
            state.imgStudioBatchQueueRunning = false;
            imgStudioSetBusy(false);
            if (cancelBtn)
                cancelBtn.disabled = true;
            if (st)
                st.textContent = state.imgStudioBatchQueueCancel ? 'cancelled' : 'done';
            renderBatchTable();
        }
    });
    // Wave A/B: Post-Process / Extras & Loopback
    sc.wireAssist('img_pp_run_btn', async () => {
        if (!state.imgStudioLastOutputUri || state.imgStudioGenerating)
            return;
        imgStudioShowError('');
        imgStudioSetBusy(true, 'Running post-process...');
        const ppAbort = imgStudioBeginAbortableOp();
        try {
            const body = imgStudioPostprocPayload(state.imgStudioLastOutputUri);
            const r = await reqJson('/v1/image/postprocess', 'POST', JSON.stringify(body), ppAbort ? ppAbort.signal : undefined);
            const b64 = (r && r.image_b64) || (r && r.data && r.data[0] && r.data[0].b64_json) || '';
            if (b64) {
                const mime = (r && r.mime_type) || 'image/png';
                const ext = imgStudioMimeToExt(mime, 'png');
                imgStudioRenderResult({ model: 'postprocess', stateless: true, width: r.width, height: r.height, data: [{ b64_json: b64, mime_type: mime, width: r.width, height: r.height }] }, ext, state.imgStudioLastParams);
                imgStudioSetStatus('post-process done', undefined, false);
            }
        }
        catch (e) {
            if (e && e.name === 'AbortError') {
                imgStudioSetStatus('cancelled', undefined, false);
            }
            else {
                state.imgStudioLastGenError = true;
                const msg = e && e.message ? e.message : String(e);
                imgStudioSetStatus('post-process err', undefined, true);
                imgStudioShowError('Post-Process: ' + msg);
            }
        }
        finally {
            imgStudioEndAbortableOp(ppAbort);
            imgStudioSetBusy(false);
        }
    });
    sc.wireAssist('img_lb_run_btn', async () => {
        if (state.imgStudioGenerating)
            return;
        const srcUri = state.imgStudioLastOutputUri || imgStudioCanvasB64();
        if (!srcUri)
            return;
        imgStudioShowError('');
        imgStudioSetBusy(true, 'Running loopback pass...');
        sc.startImgProgress();
        const lbAbort = imgStudioBeginAbortableOp();
        try {
            const p = imgStudioBuildPayload(true);
            p.image_b64 = srcUri;
            p.iterations = imgStudioIntOr((document.getElementById('img_lb_iters') || {}).value, 4);
            p.denoise_decay = imgStudioNumOr((document.getElementById('img_lb_decay') || {}).value, 0.95);
            p.zoom_per_pass = imgStudioNumOr((document.getElementById('img_lb_zoom') || {}).value, 1.0);
            p.rotate_deg_per_pass = imgStudioNumOr((document.getElementById('img_lb_rotate') || {}).value, 0);
            p.color_lock = !!(document.getElementById('img_lb_color_lock') || {}).checked;
            const r = await reqJson('/v1/image/loopback', 'POST', JSON.stringify(p), lbAbort ? lbAbort.signal : undefined);
            imgStudioRenderResult(r, p.output_format, p);
            imgStudioSetStatus('loopback done', undefined, false);
            sc.stopImgProgress('done', 100);
        }
        catch (e) {
            if (e && e.name === 'AbortError') {
                imgStudioSetStatus('cancelled', undefined, false);
                sc.stopImgProgress('cancelled', 0);
            }
            else {
                state.imgStudioLastGenError = true;
                const msg = e && e.message ? e.message : String(e);
                imgStudioSetStatus('loopback err', undefined, true);
                imgStudioShowError('Loopback: ' + msg);
                sc.stopImgProgress('error', 0);
            }
        }
        finally {
            imgStudioEndAbortableOp(lbAbort);
            imgStudioSetBusy(false);
        }
    });
    // C12: Keyboard Shortcuts Cheat-Sheet Modal & Global Keymap
    const scModal = document.getElementById('img_shortcuts_modal');
    const toggleScModal = (force) => {
        if (!scModal)
            return;
        const next = force !== undefined ? !!force : !scModal.classList.contains('visible');
        if (next)
            imgStudioOpenModal(scModal, 'visible', document.getElementById('img_shortcuts_close_btn'), () => toggleScModal(false));
        else
            imgStudioCloseModal(scModal, 'visible');
    };
    sc.wireAssist('img_shortcuts_btn', () => toggleScModal());
    sc.wireAssist('img_shortcuts_close_btn', () => toggleScModal(false));
    if (scModal)
        scModal.addEventListener('click', (ev) => { if (ev.target === scModal)
            toggleScModal(false); });
    const isTypingTarget = (el) => {
        if (!el)
            return false;
        const tag = (el.tagName || '').toLowerCase();
        return tag === 'input' || tag === 'textarea' || tag === 'select' || !!el.isContentEditable;
    };
    document.addEventListener('keydown', (ev) => {
        const tab = document.getElementById('tab-image');
        if (!tab || !tab.classList.contains('active'))
            return;
        if (ev.key === 'Tab' && state.imgStudioActiveModal) {
            const focusables = imgStudioModalFocusable(state.imgStudioActiveModal);
            if (focusables.length > 0) {
                const first = focusables[0];
                const last = focusables[focusables.length - 1];
                const outside = !state.imgStudioActiveModal.contains(document.activeElement);
                if (ev.shiftKey && (outside || document.activeElement === first)) {
                    ev.preventDefault();
                    last.focus();
                }
                else if (!ev.shiftKey && (outside || document.activeElement === last)) {
                    ev.preventDefault();
                    first.focus();
                }
            }
            return;
        }
        if (ev.key === 'Escape') {
            if (state.imgStudioActiveModalClose)
                state.imgStudioActiveModalClose();
            closePoseModal();
            closeAbModal();
            toggleScModal(false);
            imgStudioHideAutocomplete();
            if (state.imgStudioLassoPts.length > 0) {
                state.imgStudioLassoPts = [];
                state.imgStudioLassoHoverPt = null;
                sc.renderLassoPreview();
            }
            sc.pcCancelActive();
            return;
        }
        if (isTypingTarget(document.activeElement))
            return;
        if (ev.key === ' ') {
            ev.preventDefault();
            if (!state.imgStudioSpaceHeld) {
                state.imgStudioSpaceHeld = true;
                imgStudioApplyViewTransform();
            }
            return;
        }
        if (ev.key === 'Enter' && state.imgStudioPcTool === 'sel_magnetic' && sc.pcMagAnchors.length >= 3) {
            ev.preventDefault();
            sc.pcCloseMagneticLasso();
            return;
        }
        if (ev.key === 'Backspace' && state.imgStudioPcTool === 'sel_magnetic' && sc.pcMagAnchors.length > 0) {
            ev.preventDefault();
            sc.pcMagAnchors.pop();
            sc.pcMagCommittedPath = [];
            sc.pcMagPreviewSeg = [];
            if (sc.pcMagAnchors.length > 0) {
                sc.pcMagCommittedPath = [sc.pcMagAnchors[0]];
                const gmap = imgStudioBuildGradientMap(sc.canvas);
                for (let mi = 1; mi < sc.pcMagAnchors.length; mi++) {
                    const seg = gmap
                        ? imgStudioLiveWirePath(gmap, sc.pcMagAnchors[mi - 1], sc.pcMagAnchors[mi], 24)
                        : [sc.pcMagAnchors[mi - 1], sc.pcMagAnchors[mi]];
                    sc.pcMagCommittedPath = sc.pcMagCommittedPath.concat(seg.slice(1));
                }
            }
            sc.pcRenderMagneticOverlay();
            return;
        }
        if (ev.key === 'Backspace' && state.imgStudioPcTool === 'sel_lasso' && state.imgStudioPcLassoPts.length > 0) {
            ev.preventDefault();
            state.imgStudioPcLassoPts.pop();
            pcRenderLassoOverlay();
            return;
        }
        if (ev.key === 'Enter' && state.imgStudioPcTool === 'sel_lasso' && state.imgStudioPcLassoPts.length >= 3) {
            ev.preventDefault();
            sc.pcCloseLasso();
            return;
        }
        if (ev.key === 'Enter' && state.imgStudioTool === 'lasso' && state.imgStudioLassoPts.length >= 3) {
            ev.preventDefault();
            sc.closeLassoPolygon();
            return;
        }
        if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === 'z') {
            ev.preventDefault();
            const btn = document.getElementById(ev.shiftKey ? 'img_canvas_redo' : 'img_canvas_undo');
            if (btn && !btn.disabled)
                btn.click();
            return;
        }
        if (ev.key === '[') {
            if (state.imgStudioPcTool !== 'mask' && sc.pcPaintTools.has(state.imgStudioPcTool)) {
                sc.pcAdjustBrushSize(-4);
            }
            else if (brushSize) {
                brushSize.value = String(Math.max(1, (parseInt(brushSize.value, 10) || 8) - 4));
                if (brushVal)
                    brushVal.textContent = brushSize.value + 'px';
            }
        }
        else if (ev.key === ']') {
            if (state.imgStudioPcTool !== 'mask' && sc.pcPaintTools.has(state.imgStudioPcTool)) {
                sc.pcAdjustBrushSize(4);
            }
            else if (brushSize) {
                brushSize.value = String(Math.min(128, (parseInt(brushSize.value, 10) || 8) + 4));
                if (brushVal)
                    brushVal.textContent = brushSize.value + 'px';
            }
        }
        else if (ev.key === '0') {
            imgStudioResetViewZoom();
        }
        else if (ev.key === '?') {
            ev.preventDefault();
            toggleScModal();
        }
        else if (!ev.ctrlKey && !ev.metaKey && !ev.altKey) {
            const k = ev.key.toLowerCase();
            if (k === 'b' || k === 'e' || k === 'i' || k === 'l') {
                if (state.imgStudioPcTool !== 'mask')
                    sc.imgStudioSetPcTool('mask', { skipModeSync: true });
                if (k === 'b')
                    sc.setActiveTool('draw');
                else if (k === 'e')
                    sc.setActiveTool('erase');
                else if (k === 'i')
                    sc.setActiveTool('eyedropper');
                else if (k === 'l')
                    sc.setActiveTool('lasso');
            }
            else if (k === 'c') {
                const cmpSel = document.getElementById('img_compare_mode');
                state.imgStudioCompareMode = state.imgStudioCompareMode === 'off' ? 'canvas' : 'off';
                if (cmpSel)
                    cmpSel.value = state.imgStudioCompareMode;
                imgStudioUpdateCompareView();
            }
        }
    });
    document.addEventListener('keyup', (ev) => {
        if (ev.key === ' ' && state.imgStudioSpaceHeld) {
            state.imgStudioSpaceHeld = false;
            imgStudioApplyViewTransform();
        }
    });
    window.addEventListener('blur', () => {
        if (state.imgStudioSpaceHeld) {
            state.imgStudioSpaceHeld = false;
            imgStudioApplyViewTransform();
        }
    });
    imgStudioEnsureLayers();
    imgStudioRenderLayersList();
    imgStudioRenderZonesList();
    imgStudioLoadRecipes();
    imgStudioUpdateTiledBadge();
    imgStudioUpdateWildcardPreview();
    imgStudioScheduleTokenCount();
    imgStudioUpdateCnCount();
    imgStudioUpdateLoraCount();
    imgStudioUpdateStageBadge();
    imgStudioUpdateMaskBadge();
    imgStudioUpdateDimsAndTips();
    imgStudioSetWorkflow('txt2img');
    imgStudioRenderGallery();
    imgStudioSyncOutputButtons();
    imgStudioLoadCatalogs();
    imgStudioCheckPromptAssistStatus();
}
