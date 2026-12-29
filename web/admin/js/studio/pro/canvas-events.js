import { state } from '../../store/state.js';
import { imgStudioActionWindow, imgStudioBuildGradientMap, imgStudioCaptureCanvasSnapshot, imgStudioCoalescedEvents, imgStudioInteractionLock, imgStudioLiveWirePath, imgStudioPushUndo, imgStudioRefreshHistoryBrushSources, imgStudioResolveHistorySourceCanvas, imgStudioRestoreCanvasSnapshot, imgStudioSnapToEdge, imgStudioStoreSnapshot, imgStudioSyncCanvasDimsUI, imgStudioSyncUndoButtons } from '../core/canvas-tools.js';
import { imgStudioCanvasHasContent } from '../core/controlnet.js';
import { imgStudioMaskHasContent, imgStudioRenderSelectionOverlay, imgStudioSetStatus, imgStudioSetWorkflow, imgStudioSyncCanvasCursor } from '../core/core.js';
import { imgStudioExecuteEditorOps } from '../edit/layers-exec.js';
import { imgStudioActiveLayer, imgStudioApplyViewTransform, imgStudioCompositeLayersPreview, imgStudioRenderMinimap, imgStudioResetViewZoom } from './pro-helpers.js';

export function wireStudioCanvasEvents(sc) {
    const pcNum = (id, fb) => {
        const el = document.getElementById(id);
        const v = el ? Number(el.value) : NaN;
        return Number.isFinite(v) ? v : fb;
    };
    const pcHexToRgba = (hex, alpha) => {
        const [r, g, b] = sc.hexToRgb(hex || '#38bdf8');
        const a = Math.max(0, Math.min(255, Math.round((Number.isFinite(alpha) ? alpha : 1) * 255)));
        return [r, g, b, a];
    };
    const pcNormPt = (pt) => ({
        x: Math.max(0, Math.min(1, pt.x / Math.max(1, sc.canvas.width))),
        y: Math.max(0, Math.min(1, pt.y / Math.max(1, sc.canvas.height))),
    });
    const pcSyncPerspInputs = () => {
        const ids = [
            ['img_pc_persp_tlx', 'img_pc_persp_tly'],
            ['img_pc_persp_trx', 'img_pc_persp_try'],
            ['img_pc_persp_brx', 'img_pc_persp_bry'],
            ['img_pc_persp_blx', 'img_pc_persp_bly'],
        ];
        ids.forEach(([ix, iy], idx) => {
            const c = state.imgStudioPcPerspCorners[idx] || [0, 0];
            const ex = document.getElementById(ix);
            const ey = document.getElementById(iy);
            if (ex) ex.value = c[0].toFixed(2);
            if (ey) ey.value = c[1].toFixed(2);
        });
    };
    const pcReadPerspInputs = () => {
        state.imgStudioPcPerspCorners = [
            [Math.max(0, Math.min(1, pcNum('img_pc_persp_tlx', 0))), Math.max(0, Math.min(1, pcNum('img_pc_persp_tly', 0)))],
            [Math.max(0, Math.min(1, pcNum('img_pc_persp_trx', 1))), Math.max(0, Math.min(1, pcNum('img_pc_persp_try', 0)))],
            [Math.max(0, Math.min(1, pcNum('img_pc_persp_brx', 1))), Math.max(0, Math.min(1, pcNum('img_pc_persp_bry', 1)))],
            [Math.max(0, Math.min(1, pcNum('img_pc_persp_blx', 0))), Math.max(0, Math.min(1, pcNum('img_pc_persp_bly', 1)))],
        ];
    };
    const pcDrawPerspOverlay = (pCtx, ow, oh) => {
        const pts = state.imgStudioPcPerspCorners.map((c) => [c[0] * ow, c[1] * oh]);
        pCtx.save();
        pCtx.strokeStyle = 'rgba(250, 204, 21, 0.95)';
        pCtx.lineWidth = Math.max(1.5, Math.min(ow, oh) / 300);
        pCtx.beginPath();
        pCtx.moveTo(pts[0][0], pts[0][1]);
        for (let i = 1; i < 4; i++) pCtx.lineTo(pts[i][0], pts[i][1]);
        pCtx.closePath();
        pCtx.stroke();
        const r = Math.max(6, Math.min(ow, oh) / 60);
        pts.forEach((p, idx) => {
            pCtx.fillStyle = idx === 0 ? '#38bdf8' : '#facc15';
            pCtx.beginPath();
            pCtx.arc(p[0], p[1], r, 0, Math.PI * 2);
            pCtx.fill();
            pCtx.strokeStyle = '#0f172a';
            pCtx.lineWidth = 1.5;
            pCtx.stroke();
        });
        pCtx.restore();
    };
    const pcDrawCropOverlay = (pCtx, ow, oh, rect) => {
        if (!rect) return;
        const x = rect.x * ow;
        const y = rect.y * oh;
        const w = rect.w * ow;
        const h = rect.h * oh;
        pCtx.save();
        pCtx.fillStyle = 'rgba(2, 6, 23, 0.52)';
        pCtx.fillRect(0, 0, ow, y);
        pCtx.fillRect(0, y + h, ow, Math.max(0, oh - (y + h)));
        pCtx.fillRect(0, y, x, h);
        pCtx.fillRect(x + w, y, Math.max(0, ow - (x + w)), h);
        pCtx.strokeStyle = '#f8fafc';
        pCtx.lineWidth = Math.max(1.5, Math.min(ow, oh) / 340);
        pCtx.strokeRect(x, y, w, h);
        pCtx.restore();
    };
    const pcRunOp = async (ops, label) => {
        const res = await imgStudioExecuteEditorOps(ops, {});
        if (res.ok && res.appliedOps.length > 0)
            imgStudioSetStatus(label + ' applied', undefined, false);
        else if (res.skippedOps.length > 0)
            imgStudioSetStatus(res.skippedOps[0], undefined, true);
        else if (res.error)
            imgStudioSetStatus(res.error, undefined, res.error !== 'cancelled');
        return res;
    };
    let pcDragActive = false;
    let pcDragStart = null;
    let pcStrokePts = [];
    let pcPerspDragIdx = -1;
    let pcLassoHover = null;
    sc.pcMagAnchors = [];
    sc.pcMagCommittedPath = [];
    sc.pcMagPreviewSeg = [];
    let pcHistSrcCanvas = null;
    let pcHistLastPt = null;
    const pcCommitCropInfo = () => {
        const el = document.getElementById('img_pc_crop_info');
        if (!el) return;
        if (!state.imgStudioPcCropRect) {
            el.textContent = 'Drag on canvas to select crop box';
            return;
        }
        const pw = Math.round(state.imgStudioPcCropRect.w * sc.canvas.width);
        const ph = Math.round(state.imgStudioPcCropRect.h * sc.canvas.height);
        el.textContent = pw + 'x' + ph + ' (' + Math.round(state.imgStudioPcCropRect.x * 100) + '%,' + Math.round(state.imgStudioPcCropRect.y * 100) + '%)';
    };
    const pcPaintTools = new Set(['pc_brush', 'pc_eraser', 'pc_clone', 'pc_heal', 'pc_spot_heal', 'pc_history_brush', 'pc_dodge_burn']);
    const pcRenderMagneticOverlay = () => {
        imgStudioRenderSelectionOverlay((pCtx, ow, oh) => {
            if (sc.pcMagCommittedPath.length === 0 && sc.pcMagAnchors.length === 0)
                return;
            pCtx.save();
            pCtx.lineWidth = Math.max(1.5, Math.min(ow, oh) / 340);
            if (sc.pcMagCommittedPath.length > 1) {
                pCtx.strokeStyle = '#22d3ee';
                pCtx.beginPath();
                pCtx.moveTo(sc.pcMagCommittedPath[0].x * ow, sc.pcMagCommittedPath[0].y * oh);
                for (let i = 1; i < sc.pcMagCommittedPath.length; i++)
                    pCtx.lineTo(sc.pcMagCommittedPath[i].x * ow, sc.pcMagCommittedPath[i].y * oh);
                pCtx.stroke();
            }
            if (sc.pcMagPreviewSeg.length > 1) {
                pCtx.strokeStyle = '#facc15';
                pCtx.setLineDash([4, 3]);
                pCtx.beginPath();
                pCtx.moveTo(sc.pcMagPreviewSeg[0].x * ow, sc.pcMagPreviewSeg[0].y * oh);
                for (let i = 1; i < sc.pcMagPreviewSeg.length; i++)
                    pCtx.lineTo(sc.pcMagPreviewSeg[i].x * ow, sc.pcMagPreviewSeg[i].y * oh);
                pCtx.stroke();
                pCtx.setLineDash([]);
            }
            sc.pcMagAnchors.forEach((a, idx) => {
                pCtx.fillStyle = idx === 0 ? '#facc15' : '#ffffff';
                pCtx.strokeStyle = '#0f172a';
                pCtx.beginPath();
                pCtx.arc(a.x * ow, a.y * oh, idx === 0 ? 5 : 3.5, 0, Math.PI * 2);
                pCtx.fill();
                pCtx.stroke();
            });
            pCtx.restore();
        });
    };
    const pcCloseMagneticLasso = () => {
        if (sc.pcMagAnchors.length < 3) {
            sc.pcMagAnchors = [];
            sc.pcMagCommittedPath = [];
            sc.pcMagPreviewSeg = [];
            imgStudioRenderSelectionOverlay();
            return;
        }
        const gmap = imgStudioBuildGradientMap(sc.canvas);
        const closing = gmap
            ? imgStudioLiveWirePath(gmap, sc.pcMagAnchors[sc.pcMagAnchors.length - 1], sc.pcMagAnchors[0], 24)
            : [sc.pcMagAnchors[sc.pcMagAnchors.length - 1], sc.pcMagAnchors[0]];
        const fullPath = sc.pcMagCommittedPath.concat(closing.slice(1));
        const flat = [];
        for (let i = 0; i < fullPath.length; i++)
            flat.push(fullPath[i].x, fullPath[i].y);
        sc.pcMagAnchors = [];
        sc.pcMagCommittedPath = [];
        sc.pcMagPreviewSeg = [];
        imgStudioRenderSelectionOverlay();
        pcRunOp([{ op: 'sel.shape', mode: 'lasso', points: flat }], 'magnetic lasso selection');
    };
    const pcAdjustBrushSize = (delta) => {
        const el = document.getElementById('img_pc_brush_size');
        if (!el) return;
        const cur = parseInt(el.value, 10) || 18;
        const next = Math.max(1, Math.min(128, cur + delta));
        el.value = String(next);
        if (typeof el.dispatchEvent === 'function')
            el.dispatchEvent(new Event('input', { bubbles: true }));
    };
    const pcCancelActive = () => {
        const hadState = state.imgStudioPcLassoPts.length > 0 || sc.pcMagAnchors.length > 0 || pcDragActive || pcStrokePts.length > 0 || !!state.imgStudioPcCropRect || pcPerspDragIdx >= 0;
        if (!hadState) return;
        state.imgStudioPcLassoPts = [];
        pcLassoHover = null;
        sc.pcMagAnchors = [];
        sc.pcMagCommittedPath = [];
        sc.pcMagPreviewSeg = [];
        pcDragActive = false;
        pcDragStart = null;
        pcStrokePts = [];
        pcPerspDragIdx = -1;
        pcHistSrcCanvas = null;
        pcHistLastPt = null;
        state.imgStudioPcCropRect = null;
        sc.clearStrokeOverlay();
        imgStudioInteractionLock.end();
        pcCommitCropInfo();
        if (state.imgStudioPcTool === 'pc_perspective')
            imgStudioRenderSelectionOverlay((pCtx, ow, oh) => pcDrawPerspOverlay(pCtx, ow, oh));
        else
            imgStudioRenderSelectionOverlay();
    };
    const imgStudioSetPcTool = (tool, opts) => {
        const o = opts && typeof opts === 'object' ? opts : {};
        if (pcDragActive || pcPerspDragIdx >= 0)
            imgStudioInteractionLock.end();
        state.imgStudioPcTool = tool || 'mask';
        pcDragActive = false;
        pcDragStart = null;
        pcStrokePts = [];
        pcPerspDragIdx = -1;
        pcLassoHover = null;
        state.imgStudioPcLassoPts = [];
        sc.pcMagAnchors = [];
        sc.pcMagCommittedPath = [];
        sc.pcMagPreviewSeg = [];
        pcHistSrcCanvas = null;
        pcHistLastPt = null;
        sc.clearStrokeOverlay();
        document.querySelectorAll('[data-pc-tool]').forEach((b) => {
            const active = b.getAttribute('data-pc-tool') === state.imgStudioPcTool;
            b.classList.toggle('active', active);
            b.setAttribute('aria-pressed', active ? 'true' : 'false');
        });
        imgStudioSyncCanvasCursor();
        const optsBar = document.getElementById('img_tool_opts_bar');
        const activeGrps = sc.pcToolGroups[state.imgStudioPcTool] || [];
        if (optsBar)
            optsBar.classList.toggle('visible', state.imgStudioPcTool !== 'mask' && activeGrps.length > 0);
        document.querySelectorAll('[data-pc-opts]').forEach((g) => {
            g.classList.toggle('active', activeGrps.includes(g.getAttribute('data-pc-opts')));
        });
        const colWrap = document.getElementById('img_pc_color_wrap');
        if (colWrap)
            colWrap.style.display = (state.imgStudioPcTool === 'pc_brush' || state.imgStudioPcTool === 'pc_fill' || state.imgStudioPcTool === 'pc_gradient' || state.imgStudioPcTool === 'pc_text') ? '' : 'none';
        const lbl = sc.pcToolLabels[state.imgStudioPcTool] || state.imgStudioPcTool;
        const badge = document.getElementById('img_canvas_tools_badge');
        if (badge) badge.textContent = lbl;
        const chip = document.getElementById('img_active_tool_chip');
        if (chip) chip.textContent = lbl;
        if (state.imgStudioPcTool === 'pc_perspective') {
            pcSyncPerspInputs();
            imgStudioRenderSelectionOverlay((pCtx, ow, oh) => pcDrawPerspOverlay(pCtx, ow, oh));
        }
        else if (state.imgStudioPcTool === 'pc_crop' && state.imgStudioPcCropRect) {
            pcCommitCropInfo();
            imgStudioRenderSelectionOverlay((pCtx, ow, oh) => pcDrawCropOverlay(pCtx, ow, oh, state.imgStudioPcCropRect));
        }
        else {
            imgStudioRenderSelectionOverlay();
        }
        if (state.imgStudioPcTool === 'mask') {
            if (!o.skipModeSync) {
                const mm = document.getElementById('img_mode_mask');
                if (mm && state.imgStudioCanvasMode !== 'mask') mm.click();
            }
            sc.setActiveTool('draw');
        }
        else if (state.imgStudioPcTool === 'sel_subject') {
            const hasContent = typeof imgStudioCanvasHasContent === 'function' ? imgStudioCanvasHasContent() : true;
            if (!hasContent)
                imgStudioSetStatus('load or draw an image before selecting subject', undefined, true);
            else
                pcRunOp([{ op: 'sel.subject' }], 'subject selection');
        }
        else if (state.imgStudioPcTool === 'pc_history_brush') {
            imgStudioRefreshHistoryBrushSources();
        }
        else if (state.imgStudioPcTool === 'pc_content_aware') {
            const hasSelOrMask = !!(state.imgStudioSelection && state.imgStudioSelection.active) || (typeof imgStudioMaskHasContent === 'function' && imgStudioMaskHasContent());
            imgStudioSetStatus(hasSelOrMask ? 'Adjust Content Fill options and click Apply Content Fill' : 'Create a selection or mask, then click Apply Content Fill', undefined, false);
        }
    };
    const pcCloseLasso = () => {
        if (state.imgStudioPcLassoPts.length < 3) {
            state.imgStudioPcLassoPts = [];
            imgStudioRenderSelectionOverlay();
            return;
        }
        const flat = [];
        state.imgStudioPcLassoPts.forEach((p) => { flat.push(p.x, p.y); });
        state.imgStudioPcLassoPts = [];
        pcLassoHover = null;
        imgStudioRenderSelectionOverlay();
        pcRunOp([{ op: 'sel.shape', mode: 'lasso', points: flat }], 'lasso selection');
    };
    document.querySelectorAll('[data-pc-tool]').forEach((b) => {
        b.addEventListener('click', () => imgStudioSetPcTool(b.getAttribute('data-pc-tool') || 'mask'));
    });
    const wirePcBtn = (id, fn) => {
        const el = document.getElementById(id);
        if (el) el.addEventListener('click', fn);
    };
    wirePcBtn('img_pc_sel_inv_btn', () => pcRunOp([{ op: 'sel.modify', mode: 'invert' }], 'invert selection'));
    wirePcBtn('img_pc_caf_apply_btn', () => {
        const hasSelOrMask = !!(state.imgStudioSelection && state.imgStudioSelection.active) || (typeof imgStudioMaskHasContent === 'function' && imgStudioMaskHasContent());
        if (!hasSelOrMask) {
            imgStudioSetStatus('create a selection or mask before Content-Aware Fill', undefined, true);
            return;
        }
        const patchR = Math.max(1, Math.min(16, Math.round(pcNum('img_pc_caf_radius', 4))));
        const iters = Math.max(1, Math.min(20, Math.round(pcNum('img_pc_caf_iters', 5))));
        pcRunOp([{ op: 'clean.content_aware_fill', params: { patch_radius: patchR, iterations: iters } }], 'content-aware fill');
    });
    wirePcBtn('img_pc_snap_save_btn', () => {
        if (typeof imgStudioCaptureCanvasSnapshot !== 'function')
            return;
        const snap = imgStudioCaptureCanvasSnapshot();
        if (!snap)
            return;
        const name = 'snap_' + (state.imgStudioSnapshots.size + 1);
        imgStudioStoreSnapshot(name, snap);
        imgStudioRefreshHistoryBrushSources();
        const sel = document.getElementById('img_pc_hist_source');
        if (sel)
            sel.value = 'snap:' + name;
        imgStudioSetStatus('saved snapshot: ' + name, undefined, false);
    });
    wirePcBtn('img_pc_snap_restore_btn', () => {
        const sel = document.getElementById('img_pc_hist_source');
        const key = sel ? String(sel.value || '').trim() : '';
        if (!key) {
            imgStudioSetStatus('no snapshot or undo state selected', undefined, true);
            return;
        }
        let snap = null;
        if (key.startsWith('snap:') && state.imgStudioSnapshots instanceof Map)
            snap = state.imgStudioSnapshots.get(key.slice(5)) || null;
        else if (key.startsWith('undo:') && Array.isArray(state.imgStudioUndoStack)) {
            const idx = parseInt(key.slice(5), 10);
            if (idx >= 0 && idx < state.imgStudioUndoStack.length)
                snap = state.imgStudioUndoStack[idx];
        }
        if (!snap) {
            imgStudioSetStatus('selected state not found', undefined, true);
            return;
        }
        if (typeof imgStudioPushUndo === 'function')
            imgStudioPushUndo();
        imgStudioRestoreCanvasSnapshot(snap);
        imgStudioSyncUndoButtons();
        imgStudioSetStatus('restored ' + key, undefined, false);
    });
    wirePcBtn('img_pc_sel_grow_btn', () => pcRunOp([{ op: 'sel.modify', mode: 'grow', params: { radius: 4 } }], 'grow selection'));
    wirePcBtn('img_pc_sel_shrink_btn', () => pcRunOp([{ op: 'sel.modify', mode: 'shrink', params: { radius: 4 } }], 'shrink selection'));
    wirePcBtn('img_pc_sel_feather_btn', () => pcRunOp([{ op: 'sel.modify', mode: 'feather', params: { radius: 6 } }], 'feather selection'));
    wirePcBtn('img_pc_sel_clear_btn', () => pcRunOp([{ op: 'sel.modify', mode: 'clear' }], 'clear selection'));
    wirePcBtn('img_pc_crop_apply_btn', () => {
        if (!state.imgStudioPcCropRect || state.imgStudioPcCropRect.w < 0.01 || state.imgStudioPcCropRect.h < 0.01) {
            imgStudioSetStatus('drag a crop box first', undefined, true);
            return;
        }
        const r = state.imgStudioPcCropRect;
        state.imgStudioPcCropRect = null;
        pcCommitCropInfo();
        imgStudioRenderSelectionOverlay();
        pcRunOp([{ op: 'xform.crop', params: { x: r.x, y: r.y, w: r.w, h: r.h } }], 'crop');
    });
    wirePcBtn('img_pc_crop_cancel_btn', () => {
        state.imgStudioPcCropRect = null;
        pcCommitCropInfo();
        imgStudioRenderSelectionOverlay();
    });
    wirePcBtn('img_pc_tf_fliph', () => pcRunOp([{ op: 'xform.basic', mode: 'flip_h', params: { flip_h: 1 } }], 'flip horizontal'));
    wirePcBtn('img_pc_tf_flipv', () => pcRunOp([{ op: 'xform.basic', mode: 'flip_v', params: { flip_v: 1 } }], 'flip vertical'));
    wirePcBtn('img_pc_tf_rot_l', () => pcRunOp([{ op: 'xform.basic', mode: 'rot_ccw', params: { rotate_deg: -90 } }], 'rotate -90°'));
    wirePcBtn('img_pc_tf_rot_r', () => pcRunOp([{ op: 'xform.basic', mode: 'rot_cw', params: { rotate_deg: 90 } }], 'rotate +90°'));
    wirePcBtn('img_pc_tf_apply', () => {
        const angle = pcNum('img_pc_tf_angle', 0);
        const scale = Math.max(0.1, Math.min(4, pcNum('img_pc_tf_scale', 1)));
        const skewX = pcNum('img_pc_tf_skewx', 0);
        const skewY = pcNum('img_pc_tf_skewy', 0);
        pcRunOp([{ op: 'xform.basic', params: { rotate_deg: angle, scale_x: scale, scale_y: scale, skew_x: skewX, skew_y: skewY } }], 'transform');
    });
    ['img_pc_persp_tlx', 'img_pc_persp_tly', 'img_pc_persp_trx', 'img_pc_persp_try', 'img_pc_persp_brx', 'img_pc_persp_bry', 'img_pc_persp_blx', 'img_pc_persp_bly'].forEach((id) => {
        const el = document.getElementById(id);
        if (el) el.addEventListener('input', () => {
            imgStudioActionWindow.push({
                kind: 'continuous',
                scope: 'persp_preview',
                fn: () => {
                    pcReadPerspInputs();
                    if (state.imgStudioPcTool === 'pc_perspective')
                        imgStudioRenderSelectionOverlay((pCtx, ow, oh) => pcDrawPerspOverlay(pCtx, ow, oh));
                },
            });
        });
    });
    wirePcBtn('img_pc_persp_reset', () => {
        state.imgStudioPcPerspCorners = [[0, 0], [1, 0], [1, 1], [0, 1]];
        pcSyncPerspInputs();
        imgStudioRenderSelectionOverlay((pCtx, ow, oh) => pcDrawPerspOverlay(pCtx, ow, oh));
    });
    wirePcBtn('img_pc_persp_apply', () => {
        imgStudioActionWindow.flushBarrier();
        pcReadPerspInputs();
        const flat = state.imgStudioPcPerspCorners.reduce((acc, c) => acc.concat([c[0], c[1]]), []);
        pcRunOp([{ op: 'xform.perspective', points: flat }], 'perspective warp');
    });
    wirePcBtn('img_pc_warp_apply', () => {
        const presetEl = document.getElementById('img_pc_warp_preset');
        const preset = presetEl ? String(presetEl.value || 'arc') : 'arc';
        const bend = Math.max(-1, Math.min(1, pcNum('img_pc_warp_bend', 0.35)));
        pcRunOp([{ op: 'xform.mesh_warp', mode: preset, params: { preset, bend } }], 'mesh warp (' + preset + ')');
    });
    const pcShouldIntercept = (ev) => {
        if (state.imgStudioPcTool === 'mask') return false;
        if (ev && (ev.button === 1 || state.imgStudioSpaceHeld)) return false;
        const zoneToggle = document.getElementById('img_zones_draw_toggle');
        if (zoneToggle && zoneToggle.checked) return false;
        return true;
    };
    sc.canvas.addEventListener('pointerdown', (ev) => {
        if (!pcShouldIntercept(ev)) return;
        ev.stopPropagation();
        ev.preventDefault();
        const pt = sc.getPt(ev);
        const np = pcNormPt(pt);
        const tool = state.imgStudioPcTool;
        if (tool === 'sel_magnetic') {
            const snapR = Math.max(2, Math.min(24, pcNum('img_pc_mag_radius', 8)));
            const gmap = imgStudioBuildGradientMap(sc.canvas);
            const snapped = gmap ? imgStudioSnapToEdge(gmap, np.x, np.y, snapR) : np;
            if (sc.pcMagAnchors.length >= 3) {
                const f = sc.pcMagAnchors[0];
                if (Math.hypot((snapped.x - f.x) * sc.canvas.width, (snapped.y - f.y) * sc.canvas.height) <= Math.max(10, 14 / state.imgStudioViewZoom)) {
                    pcCloseMagneticLasso();
                    return;
                }
            }
            if (sc.pcMagAnchors.length === 0) {
                sc.pcMagAnchors.push(snapped);
                sc.pcMagCommittedPath = [snapped];
            }
            else {
                const prevAnchor = sc.pcMagAnchors[sc.pcMagAnchors.length - 1];
                const seg = gmap ? imgStudioLiveWirePath(gmap, prevAnchor, snapped, 24) : [prevAnchor, snapped];
                sc.pcMagAnchors.push(snapped);
                sc.pcMagCommittedPath = sc.pcMagCommittedPath.concat(seg.slice(1));
            }
            sc.pcMagPreviewSeg = [];
            pcRenderMagneticOverlay();
            return;
        }
        if (tool === 'sel_lasso') {
            if (state.imgStudioPcLassoPts.length >= 3) {
                const f = state.imgStudioPcLassoPts[0];
                if (Math.hypot((np.x - f.x) * sc.canvas.width, (np.y - f.y) * sc.canvas.height) <= Math.max(10, 14 / state.imgStudioViewZoom)) {
                    pcCloseLasso();
                    return;
                }
            }
            state.imgStudioPcLassoPts.push(np);
            pcLassoHover = np;
            imgStudioRenderSelectionOverlay((pCtx, ow, oh) => {
                pCtx.save();
                pCtx.strokeStyle = '#38bdf8';
                pCtx.lineWidth = Math.max(1.5, Math.min(ow, oh) / 340);
                pCtx.beginPath();
                pCtx.moveTo(state.imgStudioPcLassoPts[0].x * ow, state.imgStudioPcLassoPts[0].y * oh);
                for (let i = 1; i < state.imgStudioPcLassoPts.length; i++) pCtx.lineTo(state.imgStudioPcLassoPts[i].x * ow, state.imgStudioPcLassoPts[i].y * oh);
                if (pcLassoHover) pCtx.lineTo(pcLassoHover.x * ow, pcLassoHover.y * oh);
                pCtx.stroke();
                pCtx.restore();
            });
            return;
        }
        if (tool === 'sel_wand') {
            const tol = Math.max(0, Math.min(128, pcNum('img_pc_sel_tol', 24)));
            const contigEl = document.getElementById('img_pc_sel_contig');
            const contig = contigEl ? !!contigEl.checked : true;
            pcRunOp([{ op: 'sel.wand', contiguous: contig, params: { x: np.x, y: np.y, tolerance: tol } }], 'magic wand');
            return;
        }
        if (tool === 'sel_color') {
            const tol = Math.max(0, Math.min(128, pcNum('img_pc_sel_tol', 24)));
            let rgb = [128, 128, 128];
            if (sc.ctx) {
                const px = sc.ctx.getImageData(Math.max(0, Math.min(sc.canvas.width - 1, Math.floor(pt.x))), Math.max(0, Math.min(sc.canvas.height - 1, Math.floor(pt.y))), 1, 1).data;
                rgb = [px[0], px[1], px[2]];
            }
            pcRunOp([{ op: 'sel.color_range', color: [rgb[0], rgb[1], rgb[2], 255], params: { tolerance: tol } }], 'color range');
            return;
        }
        if (tool === 'sel_subject') {
            const hasContent = typeof imgStudioCanvasHasContent === 'function' ? imgStudioCanvasHasContent() : true;
            if (!hasContent)
                imgStudioSetStatus('load or draw an image before selecting subject', undefined, true);
            else
                pcRunOp([{ op: 'sel.subject' }], 'subject selection');
            return;
        }
        if (tool === 'pc_fill') {
            const tol = Math.max(0, Math.min(128, pcNum('img_pc_sel_tol', 24)));
            const contigEl = document.getElementById('img_pc_sel_contig');
            const contig = contigEl ? !!contigEl.checked : true;
            const colHex = (document.getElementById('img_pc_color') || {}).value || '#38bdf8';
            const opac = Math.max(0.01, Math.min(1, pcNum('img_pc_brush_opac', 100) / 100));
            pcRunOp([{ op: 'draw.fill', mode: 'flood', contiguous: contig, color: pcHexToRgba(colHex, 1), params: { x: np.x, y: np.y, tolerance: tol, opacity: opac } }], 'bucket fill');
            return;
        }
        if (tool === 'pc_text') {
            const txt = String((document.getElementById('img_pc_text_val') || {}).value || '').trim();
            if (!txt) {
                imgStudioSetStatus('enter text first', undefined, true);
                return;
            }
            const colHex = (document.getElementById('img_pc_color') || {}).value || '#ffffff';
            const fsize = Math.max(8, Math.min(256, pcNum('img_pc_text_size', 36)));
            pcRunOp([{ op: 'draw.text', text: txt, x: np.x, y: np.y, font_size: fsize, fill: colHex }], 'text');
            return;
        }
        if ((tool === 'pc_clone' || tool === 'pc_heal') && ev.altKey) {
            state.imgStudioPcCloneSrc = np;
            const lbl = document.getElementById('img_pc_clone_src_lbl');
            if (lbl) lbl.textContent = 'src ' + Math.round(np.x * 100) + '%,' + Math.round(np.y * 100) + '%';
            imgStudioSetStatus('source set (' + Math.round(np.x * 100) + '%, ' + Math.round(np.y * 100) + '%)', undefined, false);
            return;
        }
        if (tool === 'pc_content_aware') {
            const hasSelOrMask = !!(state.imgStudioSelection && state.imgStudioSelection.active) || (typeof imgStudioMaskHasContent === 'function' && imgStudioMaskHasContent());
            if (!hasSelOrMask)
                imgStudioSetStatus('create a selection or mask before Content-Aware Fill', undefined, true);
            else
                pcRunOp([{ op: 'clean.content_aware_fill', params: { patch_radius: 4, iterations: 5 } }], 'content-aware fill');
            return;
        }
        if (tool === 'pc_history_brush') {
            const srcKey = String((document.getElementById('img_pc_hist_source') || {}).value || '').trim();
            pcHistSrcCanvas = imgStudioResolveHistorySourceCanvas(srcKey, sc.canvas.width, sc.canvas.height);
            if (!pcHistSrcCanvas) {
                imgStudioSetStatus('no prior undo or snapshot selected for History Brush', undefined, true);
                return;
            }
            imgStudioPushUndo();
            pcDragActive = true;
            pcDragStart = np;
            pcHistLastPt = pt;
            imgStudioInteractionLock.begin('pc_history_brush');
            const activeL = imgStudioActiveLayer();
            const targetCtx = (activeL && !activeL.isBase && !activeL.isBaseMask && activeL.canvas) ? activeL.canvas.getContext('2d') : sc.ctx;
            const sz = Math.max(1, Math.min(128, pcNum('img_pc_brush_size', 18)));
            const hard = Math.max(0, Math.min(1, pcNum('img_pc_brush_hard', 100) / 100));
            const opac = Math.max(0.01, Math.min(1, pcNum('img_pc_brush_opac', 100) / 100));
            sc.stampHistoryDab(targetCtx, pcHistSrcCanvas, pt.x, pt.y, sz / 2, opac, hard);
            if (activeL && !activeL.isBase)
                imgStudioCompositeLayersPreview();
            if (typeof sc.canvas.setPointerCapture === 'function') {
                try { sc.canvas.setPointerCapture(ev.pointerId); } catch (_e) { }
            }
            return;
        }
        if (tool === 'pc_perspective') {
            let bestIdx = -1;
            let bestDist = 0.08;
            state.imgStudioPcPerspCorners.forEach((c, idx) => {
                const d = Math.hypot(np.x - c[0], np.y - c[1]);
                if (d < bestDist) {
                    bestDist = d;
                    bestIdx = idx;
                }
            });
            pcPerspDragIdx = bestIdx;
            if (bestIdx >= 0) {
                imgStudioInteractionLock.begin('pc_perspective');
                if (typeof sc.canvas.setPointerCapture === 'function') {
                    try { sc.canvas.setPointerCapture(ev.pointerId); } catch (_e) { }
                }
            }
            return;
        }
        pcDragActive = true;
        pcDragStart = np;
        pcStrokePts = [np.x, np.y];
        imgStudioInteractionLock.begin('pc_' + tool);
        if (typeof sc.canvas.setPointerCapture === 'function') {
            try { sc.canvas.setPointerCapture(ev.pointerId); } catch (_e) { }
        }
    }, true);
    sc.canvas.addEventListener('dblclick', (ev) => {
        if (state.imgStudioPcTool === 'sel_lasso' && state.imgStudioPcLassoPts.length >= 3) {
            ev.stopPropagation();
            ev.preventDefault();
            pcCloseLasso();
        }
        else if (state.imgStudioPcTool === 'sel_magnetic' && sc.pcMagAnchors.length >= 3) {
            ev.stopPropagation();
            ev.preventDefault();
            pcCloseMagneticLasso();
        }
    }, true);
    sc.canvas.addEventListener('pointermove', (ev) => {
        if (state.imgStudioPcTool === 'mask') return;
        const zoneToggle = document.getElementById('img_zones_draw_toggle');
        if (state.imgStudioSpaceHeld || (zoneToggle && zoneToggle.checked)) return;
        if (!pcDragActive && pcPerspDragIdx < 0 && !(state.imgStudioPcTool === 'sel_lasso' && state.imgStudioPcLassoPts.length > 0) && !(state.imgStudioPcTool === 'sel_magnetic' && sc.pcMagAnchors.length > 0)) return;
        ev.stopPropagation();
        const np = pcNormPt(sc.getPt(ev));
        const tool = state.imgStudioPcTool;
        if (tool === 'sel_magnetic' && sc.pcMagAnchors.length > 0) {
            const snapR = Math.max(2, Math.min(24, pcNum('img_pc_mag_radius', 8)));
            const gmap = imgStudioBuildGradientMap(sc.canvas);
            const snapped = gmap ? imgStudioSnapToEdge(gmap, np.x, np.y, snapR) : np;
            const lastAnchor = sc.pcMagAnchors[sc.pcMagAnchors.length - 1];
            sc.pcMagPreviewSeg = gmap ? imgStudioLiveWirePath(gmap, lastAnchor, snapped, 24) : [lastAnchor, snapped];
            pcRenderMagneticOverlay();
            return;
        }
        if (tool === 'pc_perspective' && pcPerspDragIdx >= 0) {
            state.imgStudioPcPerspCorners[pcPerspDragIdx] = [np.x, np.y];
            pcSyncPerspInputs();
            imgStudioRenderSelectionOverlay((pCtx, ow, oh) => pcDrawPerspOverlay(pCtx, ow, oh));
            return;
        }
        if (tool === 'sel_lasso' && state.imgStudioPcLassoPts.length > 0) {
            pcLassoHover = np;
            imgStudioRenderSelectionOverlay((pCtx, ow, oh) => {
                pCtx.save();
                pCtx.strokeStyle = '#38bdf8';
                pCtx.lineWidth = Math.max(1.5, Math.min(ow, oh) / 340);
                pCtx.beginPath();
                pCtx.moveTo(state.imgStudioPcLassoPts[0].x * ow, state.imgStudioPcLassoPts[0].y * oh);
                for (let i = 1; i < state.imgStudioPcLassoPts.length; i++) pCtx.lineTo(state.imgStudioPcLassoPts[i].x * ow, state.imgStudioPcLassoPts[i].y * oh);
                pCtx.lineTo(np.x * ow, np.y * oh);
                pCtx.stroke();
                pCtx.restore();
            });
            return;
        }
        if (!pcDragActive || !pcDragStart) return;
        if (tool === 'sel_rect' || tool === 'sel_ellipse') {
            const x = Math.min(pcDragStart.x, np.x);
            const y = Math.min(pcDragStart.y, np.y);
            const w = Math.abs(np.x - pcDragStart.x);
            const h = Math.abs(np.y - pcDragStart.y);
            imgStudioRenderSelectionOverlay((pCtx, ow, oh) => {
                pCtx.save();
                pCtx.strokeStyle = '#38bdf8';
                pCtx.fillStyle = 'rgba(56, 189, 248, 0.14)';
                pCtx.lineWidth = Math.max(1.5, Math.min(ow, oh) / 340);
                if (tool === 'sel_rect') {
                    pCtx.fillRect(x * ow, y * oh, w * ow, h * oh);
                    pCtx.strokeRect(x * ow, y * oh, w * ow, h * oh);
                }
                else {
                    pCtx.beginPath();
                    pCtx.ellipse((x + w / 2) * ow, (y + h / 2) * oh, Math.max(1, (w / 2) * ow), Math.max(1, (h / 2) * oh), 0, 0, Math.PI * 2);
                    pCtx.fill();
                    pCtx.stroke();
                }
                pCtx.restore();
            });
            return;
        }
        if (tool === 'pc_crop') {
            state.imgStudioPcCropRect = {
                x: Math.min(pcDragStart.x, np.x),
                y: Math.min(pcDragStart.y, np.y),
                w: Math.abs(np.x - pcDragStart.x),
                h: Math.abs(np.y - pcDragStart.y),
            };
            pcCommitCropInfo();
            imgStudioRenderSelectionOverlay((pCtx, ow, oh) => pcDrawCropOverlay(pCtx, ow, oh, state.imgStudioPcCropRect));
            return;
        }
        if (tool === 'pc_gradient') {
            const c1 = (document.getElementById('img_pc_color') || {}).value || '#38bdf8';
            imgStudioRenderSelectionOverlay((pCtx, ow, oh) => {
                pCtx.save();
                pCtx.strokeStyle = c1;
                pCtx.lineWidth = Math.max(2, Math.min(ow, oh) / 260);
                pCtx.beginPath();
                pCtx.moveTo(pcDragStart.x * ow, pcDragStart.y * oh);
                pCtx.lineTo(np.x * ow, np.y * oh);
                pCtx.stroke();
                pCtx.fillStyle = c1;
                pCtx.beginPath();
                pCtx.arc(np.x * ow, np.y * oh, 4, 0, Math.PI * 2);
                pCtx.fill();
                pCtx.restore();
            });
            return;
        }
        if (tool === 'pc_liquify') {
            const rad = Math.max(0.03, Math.min(0.6, pcNum('img_pc_liq_radius', 0.18)));
            imgStudioRenderSelectionOverlay((pCtx, ow, oh) => {
                pCtx.save();
                pCtx.strokeStyle = '#facc15';
                pCtx.lineWidth = 1.5;
                pCtx.beginPath();
                pCtx.arc(np.x * ow, np.y * oh, rad * Math.min(ow, oh), 0, Math.PI * 2);
                pCtx.stroke();
                pCtx.beginPath();
                pCtx.moveTo(pcDragStart.x * ow, pcDragStart.y * oh);
                pCtx.lineTo(np.x * ow, np.y * oh);
                pCtx.stroke();
                pCtx.restore();
            });
            return;
        }
        if (tool === 'pc_history_brush' && pcHistSrcCanvas) {
            const activeL = imgStudioActiveLayer();
            const targetCtx = (activeL && !activeL.isBase && !activeL.isBaseMask && activeL.canvas) ? activeL.canvas.getContext('2d') : sc.ctx;
            const sz = Math.max(1, Math.min(128, pcNum('img_pc_brush_size', 18)));
            const hard = Math.max(0, Math.min(1, pcNum('img_pc_brush_hard', 100) / 100));
            const opac = Math.max(0.01, Math.min(1, pcNum('img_pc_brush_opac', 100) / 100));
            const coalesced = imgStudioCoalescedEvents(ev);
            for (let ci = 0; ci < coalesced.length; ci++) {
                const cpt = sc.getPt(coalesced[ci]);
                const prev = pcHistLastPt || cpt;
                const dist = Math.hypot(cpt.x - prev.x, cpt.y - prev.y);
                const step = Math.max(1, sz * 0.25);
                const nSteps = Math.max(1, Math.ceil(dist / step));
                for (let si = 1; si <= nSteps; si++) {
                    const t = si / nSteps;
                    sc.stampHistoryDab(targetCtx, pcHistSrcCanvas, prev.x + (cpt.x - prev.x) * t, prev.y + (cpt.y - prev.y) * t, sz / 2, opac, hard);
                }
                pcHistLastPt = cpt;
            }
            if (activeL && !activeL.isBase) {
                imgStudioActionWindow.push({
                    kind: 'continuous',
                    scope: 'history_brush_preview',
                    fn: () => { imgStudioCompositeLayersPreview(); },
                });
            }
            return;
        }
        if (tool === 'pc_brush' || tool === 'pc_eraser' || tool === 'pc_clone' || tool === 'pc_heal' || tool === 'pc_spot_heal' || tool === 'pc_dodge_burn') {
            const coalesced = imgStudioCoalescedEvents(ev);
            for (let ci = 0; ci < coalesced.length; ci++) {
                const cnp = pcNormPt(sc.getPt(coalesced[ci]));
                const n = pcStrokePts.length;
                if (n < 2 || Math.hypot(cnp.x - pcStrokePts[n - 2], cnp.y - pcStrokePts[n - 1]) > 0.002)
                    pcStrokePts.push(cnp.x, cnp.y);
            }
            const sz = Math.max(1, Math.min(128, pcNum('img_pc_brush_size', 18)));
            const colHex = (document.getElementById('img_pc_color') || {}).value || '#38bdf8';
            // Render high-Hz live stroke directly onto dedicated dual-canvas #img_stroke_overlay.
            if (sc.stCtx && sc.strokeOverlay && pcStrokePts.length >= 2) {
                const ow = sc.strokeOverlay.width;
                const oh = sc.strokeOverlay.height;
                sc.stCtx.clearRect(0, 0, ow, oh);
                sc.stCtx.save();
                sc.stCtx.strokeStyle = tool === 'pc_eraser'
                    ? 'rgba(248, 250, 252, 0.85)'
                    : (tool === 'pc_dodge_burn' ? 'rgba(250, 204, 21, 0.8)' : (tool === 'pc_spot_heal' ? 'rgba(244, 114, 182, 0.78)' : colHex));
                sc.stCtx.lineWidth = Math.max(1.5, sz);
                sc.stCtx.lineCap = 'round';
                sc.stCtx.lineJoin = 'round';
                sc.stCtx.globalAlpha = 0.55;
                sc.stCtx.beginPath();
                sc.stCtx.moveTo(pcStrokePts[0] * ow, pcStrokePts[1] * oh);
                for (let i = 2; i < pcStrokePts.length; i += 2)
                    sc.stCtx.lineTo(pcStrokePts[i] * ow, pcStrokePts[i + 1] * oh);
                sc.stCtx.stroke();
                sc.stCtx.restore();
            }
        }
    }, true);
    const pcEndDrag = (ev) => {
        if (state.imgStudioPcTool === 'mask') return;
        if (pcPerspDragIdx >= 0) {
            ev.stopPropagation();
            pcPerspDragIdx = -1;
            imgStudioInteractionLock.end();
            return;
        }
        if (!pcDragActive || !pcDragStart) return;
        ev.stopPropagation();
        const np = ev ? pcNormPt(sc.getPt(ev)) : pcDragStart;
        const start = pcDragStart;
        const pts = pcStrokePts.slice();
        const tool = state.imgStudioPcTool;
        pcDragActive = false;
        pcDragStart = null;
        pcStrokePts = [];
        sc.clearStrokeOverlay();
        if (tool === 'pc_history_brush') {
            pcHistSrcCanvas = null;
            pcHistLastPt = null;
            imgStudioActionWindow.flushBarrier();
            state.imgStudioManualEditRev++;
            state.imgStudioCanvasRev++;
            imgStudioCompositeLayersPreview();
            imgStudioRenderMinimap();
            imgStudioSetStatus('history restore applied', undefined, false);
            imgStudioInteractionLock.end();
            return;
        }
        imgStudioInteractionLock.end();
        if (tool === 'sel_rect' || tool === 'sel_ellipse') {
            const x = Math.min(start.x, np.x);
            const y = Math.min(start.y, np.y);
            const w = Math.abs(np.x - start.x);
            const h = Math.abs(np.y - start.y);
            if (w > 0.005 && h > 0.005) {
                const op = tool === 'sel_rect'
                    ? { op: 'sel.shape', mode: 'rect', params: { x, y, w, h } }
                    : { op: 'sel.shape', mode: 'ellipse', params: { cx: x + w / 2, cy: y + h / 2, rx: w / 2, ry: h / 2 } };
                pcRunOp([op], tool === 'sel_rect' ? 'rect selection' : 'ellipse selection');
            }
            else {
                imgStudioRenderSelectionOverlay();
            }
            return;
        }
        if (tool === 'pc_crop') {
            pcCommitCropInfo();
            return;
        }
        if (tool === 'pc_gradient') {
            const c1 = (document.getElementById('img_pc_color') || {}).value || '#38bdf8';
            const c2 = (document.getElementById('img_pc_color2') || {}).value || '#0f172a';
            const mode = String((document.getElementById('img_pc_grad_mode') || {}).value || 'linear');
            const opac = Math.max(0.01, Math.min(1, pcNum('img_pc_brush_opac', 100) / 100));
            imgStudioRenderSelectionOverlay();
            pcRunOp([{ op: 'draw.gradient', mode, color: pcHexToRgba(c1, 1), color2: pcHexToRgba(c2, 1), params: { x0: start.x, y0: start.y, x1: np.x, y1: np.y, opacity: opac } }], 'gradient');
            return;
        }
        if (tool === 'pc_liquify') {
            const mode = String((document.getElementById('img_pc_liq_mode') || {}).value || 'push');
            const rad = Math.max(0.03, Math.min(0.6, pcNum('img_pc_liq_radius', 0.18)));
            const str = Math.max(0.05, Math.min(1, pcNum('img_pc_liq_strength', 0.6)));
            imgStudioRenderSelectionOverlay();
            pcRunOp([{ op: 'xform.liquify', mode, params: { cx: start.x, cy: start.y, dx: np.x - start.x, dy: np.y - start.y, radius: rad, strength: str } }], 'liquify ' + mode);
            return;
        }
        const sz = Math.max(1, Math.min(128, pcNum('img_pc_brush_size', 8)));
        const hard = Math.max(0, Math.min(1, pcNum('img_pc_brush_hard', 100) / 100));
        const opac = Math.max(0.01, Math.min(1, pcNum('img_pc_brush_opac', 100) / 100));
        const colHex = (document.getElementById('img_pc_color') || {}).value || '#111111';
        imgStudioRenderSelectionOverlay();
        if (pts.length < 2) return;
        if (tool === 'pc_brush' || tool === 'pc_eraser') {
            pcRunOp([{ op: 'draw.stroke', mode: tool === 'pc_eraser' ? 'eraser' : 'brush', color: pcHexToRgba(colHex, 1), points: pts, params: { radius: sz / 2, hardness: hard, opacity: opac } }], tool === 'pc_eraser' ? 'eraser' : 'brush');
        }
        else if (tool === 'pc_spot_heal') {
            pcRunOp([{ op: 'clean.spot_heal', points: pts, params: { radius: sz / 2, hardness: hard } }], 'spot heal');
        }
        else if (tool === 'pc_clone' || tool === 'pc_heal') {
            if (!state.imgStudioPcCloneSrc) {
                imgStudioSetStatus('Alt+Click canvas first to set source point', undefined, true);
                return;
            }
            pcRunOp([{ op: tool === 'pc_clone' ? 'draw.clone' : 'draw.heal', points: pts, params: { src_x: state.imgStudioPcCloneSrc.x, src_y: state.imgStudioPcCloneSrc.y, radius: sz / 2, hardness: hard, opacity: opac } }], tool === 'pc_clone' ? 'clone stamp' : 'heal');
        }
        else if (tool === 'pc_dodge_burn') {
            const dbMode = String((document.getElementById('img_pc_db_mode') || {}).value || 'dodge');
            const dbRangeStr = String((document.getElementById('img_pc_db_range') || {}).value || 'midtones');
            const dbRange = dbRangeStr === 'shadows' ? 0 : (dbRangeStr === 'highlights' ? 2 : 1);
            const dbExp = Math.max(0.05, Math.min(1, pcNum('img_pc_db_exp', 0.35)));
            pcRunOp([{ op: 'draw.dodge_burn', mode: dbMode, points: pts, params: { radius: sz / 2, hardness: hard, exposure: dbExp, range: dbRange } }], dbMode);
        }
    };
    sc.canvas.addEventListener('pointerup', pcEndDrag, true);
    sc.canvas.addEventListener('pointercancel', pcEndDrag, true);
    const modeSketch = document.getElementById('img_mode_sketch');
    const modeMask = document.getElementById('img_mode_mask');
    const colorWrap = document.getElementById('img_brush_color_wrap');
    const setCanvasMode = (mode) => {
        state.imgStudioCanvasMode = mode;
        if (modeSketch)
            modeSketch.className = mode === 'sketch' ? 'active' : '';
        if (modeMask)
            modeMask.className = mode === 'mask' ? 'active-mask' : '';
        if (colorWrap)
            colorWrap.style.opacity = mode === 'mask' ? '0.35' : '1';
        if ((mode === 'mask' || mode === 'sketch') && state.imgStudioPcTool !== 'mask') {
            imgStudioSetPcTool('mask', { skipModeSync: true });
        }
    };
    state.imgStudioSetCanvasMode = setCanvasMode;
    if (modeSketch)
        modeSketch.addEventListener('click', () => setCanvasMode('sketch'));
    if (modeMask)
        modeMask.addEventListener('click', () => setCanvasMode('mask'));
    document.querySelectorAll('[data-canvas-tool]').forEach((btn) => {
        btn.addEventListener('click', () => sc.setActiveTool(btn.getAttribute('data-canvas-tool') || 'draw'));
    });
    const syncPairVal = (srcId, dstId, lblId, suffix) => {
        const src = document.getElementById(srcId);
        const dst = document.getElementById(dstId);
        const lbl = lblId ? document.getElementById(lblId) : null;
        if (src && lbl)
            lbl.textContent = src.value + (suffix || '');
        if (!src || !dst)
            return;
        let syncing = false;
        const sync = (from, to) => {
            if (syncing)
                return;
            syncing = true;
            if (to.value !== from.value)
                to.value = from.value;
            if (lbl)
                lbl.textContent = from.value + (suffix || '');
            syncing = false;
        };
        src.addEventListener('input', () => sync(src, dst));
        src.addEventListener('change', () => sync(src, dst));
        dst.addEventListener('input', () => sync(dst, src));
        dst.addEventListener('change', () => sync(dst, src));
    };
    syncPairVal('img_brush_size', 'img_pc_brush_size', 'img_brush_val', 'px');
    syncPairVal('img_brush_opacity', 'img_pc_brush_opac', 'img_brush_opacity_val', '%');
    syncPairVal('img_brush_hardness', 'img_pc_brush_hard', 'img_brush_hardness_val', '%');
    syncPairVal('img_wand_tolerance', 'img_pc_sel_tol', 'img_wand_tolerance_val', '');
    syncPairVal('img_brush_color', 'img_pc_color', '', '');
    // Zoom controls + C1 cursor-anchored wheel zoom & minimap recenter
    document.querySelectorAll('[data-canvas-zoom]').forEach((btn) => {
        btn.addEventListener('click', () => {
            state.imgStudioCanvasZoom = btn.getAttribute('data-canvas-zoom') || 'fit';
            document.querySelectorAll('[data-canvas-zoom]').forEach((b) => b.classList.toggle('active', b === btn));
            imgStudioResetViewZoom();
            imgStudioSyncCanvasDimsUI();
        });
    });
    const vpEl = document.getElementById('img_canvas_viewport');
    if (vpEl) {
        vpEl.addEventListener('wheel', (ev) => {
            if (!ev.ctrlKey && !ev.metaKey && !state.imgStudioSpaceHeld)
                return;
            ev.preventDefault();
            const prev = state.imgStudioViewZoom;
            const factor = ev.deltaY < 0 ? 1.15 : (1 / 1.15);
            const next = Math.max(0.25, Math.min(8.0, prev * factor));
            if (Math.abs(next - prev) < 1e-4)
                return;
            const vpRect = vpEl.getBoundingClientRect();
            const cx = ev.clientX - (vpRect.left + vpRect.width / 2);
            const cy = ev.clientY - (vpRect.top + vpRect.height / 2);
            const ratio = next / prev;
            state.imgStudioViewPanX = cx - (cx - state.imgStudioViewPanX) * ratio;
            state.imgStudioViewPanY = cy - (cy - state.imgStudioViewPanY) * ratio;
            state.imgStudioViewZoom = next;
            imgStudioApplyViewTransform();
        }, { passive: false });
    }
    const mmEl = document.getElementById('img_canvas_minimap');
    if (mmEl) {
        mmEl.addEventListener('click', (ev) => {
            const r = mmEl.getBoundingClientRect();
            const nx = (ev.clientX - r.left) / r.width - 0.5;
            const ny = (ev.clientY - r.top) / r.height - 0.5;
            const cRect = sc.canvas.getBoundingClientRect();
            state.imgStudioViewPanX = -nx * cRect.width;
            state.imgStudioViewPanY = -ny * cRect.height;
            imgStudioApplyViewTransform();
        });
    }
    // Canvas collapse toggle (Text to Image mode)
    const canvasToggleBtn = document.getElementById('img_canvas_toggle_btn');
    if (canvasToggleBtn) {
        canvasToggleBtn.addEventListener('click', () => {
            state.imgStudioCanvasExpandedInTxt2Img = !state.imgStudioCanvasExpandedInTxt2Img;
            imgStudioSetWorkflow(state.imgStudioWorkflow);
        });
    }
    sc.imgStudioSetPcTool = imgStudioSetPcTool;
    sc.pcAdjustBrushSize = pcAdjustBrushSize;
    sc.pcCancelActive = pcCancelActive;
    sc.pcCloseLasso = pcCloseLasso;
    sc.pcCloseMagneticLasso = pcCloseMagneticLasso;
    sc.pcPaintTools = pcPaintTools;
    sc.pcRenderMagneticOverlay = pcRenderMagneticOverlay;
    sc.setCanvasMode = setCanvasMode;
}
