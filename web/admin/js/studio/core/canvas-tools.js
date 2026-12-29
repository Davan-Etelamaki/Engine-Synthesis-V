import { state } from '../../store/state.js';
import { imgStudioAgentState, imgStudioAgentSyncBadge } from '../agent/agent-skills.js';
import { imgStudioRenderMaskOverlay } from './controlnet.js';
import { imgStudioMaskHasContent, imgStudioMatchCanvasSize, IMG_STUDIO_MAX_SNAPSHOT_BYTES, IMG_STUDIO_MAX_SNAPSHOTS, IMG_STUDIO_MAX_UNDO, IMG_STUDIO_MAX_UNDO_BYTES, imgStudioRenderSelectionOverlay, imgStudioSetStatus, imgStudioSetWorkflow, imgStudioSyncArPills } from './core.js';
import { imgStudioUpdateCompareView } from './payload-history.js';
import { imgStudioResetAiEditChat } from '../edit/layers-compose.js';
import { imgStudioActiveLayer, imgStudioApplyViewTransform, imgStudioCompositeLayersPreview, imgStudioRenderLayersList } from '../pro/pro-helpers.js';
import { imgStudioRenderZonesOverlay } from '../pro/pro-pose-recipes.js';

// ---------- Interactive Concurrency Lock, ActionWindow Coalescer, Live-Wire Lasso & History Brush ----------
export const imgStudioInteractionLock = {
    active: false,
    reason: '',
    startedAt: 0,
    waiters: [],
    safetyTimer: null,
    begin(reason) {
        this.active = true;
        this.reason = String(reason || 'drag');
        this.startedAt = Date.now();
        if (this.safetyTimer) {
            clearTimeout(this.safetyTimer);
            this.safetyTimer = null;
        }
        // Bounded 20s cap so a lost pointerup can never deadlock incoming agent ops.
        this.safetyTimer = setTimeout(() => {
            this.end();
        }, 20000);
    },
    end() {
        this.active = false;
        this.reason = '';
        if (this.safetyTimer) {
            clearTimeout(this.safetyTimer);
            this.safetyTimer = null;
        }
        if (this.waiters.length > 0) {
            const pending = this.waiters.splice(0, this.waiters.length);
            for (let i = 0; i < pending.length; i++) {
                try { pending[i](); } catch (_e) { }
            }
        }
    },
    whenIdle(maxWaitMs) {
        if (!this.active)
            return Promise.resolve();
        const cap = Number.isFinite(Number(maxWaitMs)) && Number(maxWaitMs) > 0 ? Number(maxWaitMs) : 20000;
        return new Promise((resolve) => {
            let done = false;
            const finish = () => {
                if (done)
                    return;
                done = true;
                clearTimeout(t);
                resolve();
            };
            const t = setTimeout(finish, cap);
            this.waiters.push(finish);
        });
    },
};
export class ImgStudioActionWindow {
    constructor() {
        this.queue = [];
        this.nextSeq = 1;
        this.rafId = 0;
    }
    push(action) {
        if (!action || typeof action.fn !== 'function')
            return 0;
        const seq = this.nextSeq++;
        const kind = action.kind === 'discrete' || action.kind === 'barrier' ? action.kind : 'continuous';
        const scope = String(action.scope || 'global');
        if (kind === 'barrier') {
            this.flushBarrier();
            action.fn();
            return seq;
        }
        if (kind === 'continuous') {
            const tail = this.queue.length > 0 ? this.queue[this.queue.length - 1] : null;
            if (tail && tail.kind === 'continuous' && tail.scope === scope) {
                tail.fn = action.fn;
                tail.seq = seq;
                tail.count = (tail.count || 1) + 1;
            }
            else {
                this.queue.push({ kind: 'continuous', scope, seq, fn: action.fn, count: 1 });
            }
        }
        else {
            // Deduplicate prior discrete action on same scope and re-coalesce adjacent continuous runs.
            for (let i = this.queue.length - 1; i >= 0; i--) {
                if (this.queue[i].kind === 'discrete' && this.queue[i].scope === scope) {
                    this.queue.splice(i, 1);
                    break;
                }
            }
            this.queue.push({ kind: 'discrete', scope, seq, fn: action.fn, count: 1 });
            this.normalizeRuns();
        }
        this.scheduleFrame();
        return seq;
    }
    normalizeRuns() {
        const merged = [];
        for (let i = 0; i < this.queue.length; i++) {
            const cur = this.queue[i];
            const prev = merged.length > 0 ? merged[merged.length - 1] : null;
            if (prev && prev.kind === 'continuous' && cur.kind === 'continuous' && prev.scope === cur.scope) {
                prev.fn = cur.fn;
                prev.seq = cur.seq;
                prev.count = (prev.count || 1) + (cur.count || 1);
            }
            else {
                merged.push(cur);
            }
        }
        this.queue = merged;
    }
    scheduleFrame() {
        if (this.rafId)
            return;
        if (typeof requestAnimationFrame === 'function') {
            this.rafId = requestAnimationFrame(() => {
                this.rafId = 0;
                this.flush();
            });
        }
        else {
            this.flush();
        }
    }
    flush() {
        if (this.queue.length === 0)
            return;
        const batch = this.queue.splice(0, this.queue.length);
        for (let i = 0; i < batch.length; i++) {
            try { batch[i].fn(); } catch (_e) { }
        }
    }
    flushBarrier() {
        if (this.rafId && typeof cancelAnimationFrame === 'function') {
            cancelAnimationFrame(this.rafId);
            this.rafId = 0;
        }
        this.flush();
    }
    cancelScope(scope) {
        const target = String(scope || '');
        const retired = [];
        const kept = [];
        for (let i = 0; i < this.queue.length; i++) {
            const item = this.queue[i];
            if (!target || item.scope === target || item.scope.startsWith(target + ':')) {
                retired.push(item.seq);
            }
            else {
                kept.push(item);
            }
        }
        this.queue = kept;
        this.normalizeRuns();
        return retired;
    }
}
export const imgStudioActionWindow = new ImgStudioActionWindow();
export function imgStudioCoalescedEvents(ev) {
    if (ev && typeof ev.getCoalescedEvents === 'function') {
        const list = ev.getCoalescedEvents();
        if (Array.isArray(list) && list.length > 0)
            return list;
    }
    return ev ? [ev] : [];
}
let imgStudioGradCache = null;
export function imgStudioBuildGradientMap(canvas) {
    if (!canvas || canvas.width < 2 || canvas.height < 2)
        return null;
    const rev = typeof state.imgStudioCanvasRev === 'number' ? state.imgStudioCanvasRev : 0;
    const cw = canvas.width;
    const ch = canvas.height;
    if (imgStudioGradCache && imgStudioGradCache.rev === rev && imgStudioGradCache.srcW === cw && imgStudioGradCache.srcH === ch)
        return imgStudioGradCache;
    const maxDim = 512;
    const scale = Math.min(1, maxDim / Math.max(canvas.width, canvas.height));
    const gw = Math.max(2, Math.round(canvas.width * scale));
    const gh = Math.max(2, Math.round(canvas.height * scale));
    const tmp = document.createElement('canvas');
    tmp.width = gw;
    tmp.height = gh;
    const tctx = tmp.getContext('2d');
    if (!tctx)
        return null;
    tctx.drawImage(canvas, 0, 0, gw, gh);
    const layersPreview = document.getElementById('img_layers_preview');
    if (layersPreview && layersPreview.width > 0 && layersPreview.height > 0) {
        tctx.drawImage(layersPreview, 0, 0, gw, gh);
    }
    const rgba = tctx.getImageData(0, 0, gw, gh).data;
    const luma = new Float32Array(gw * gh);
    for (let i = 0, p = 0; i < luma.length; i++, p += 4) {
        luma[i] = 0.2126 * rgba[p] + 0.7152 * rgba[p + 1] + 0.0722 * rgba[p + 2];
    }
    const grad = new Float32Array(gw * gh);
    let maxG = 1e-6;
    for (let y = 1; y < gh - 1; y++) {
        const row = y * gw;
        for (let x = 1; x < gw - 1; x++) {
            const tl = luma[row - gw + x - 1], tc = luma[row - gw + x], tr = luma[row - gw + x + 1];
            const ml = luma[row + x - 1], mr = luma[row + x + 1];
            const bl = luma[row + gw + x - 1], bc = luma[row + gw + x], br = luma[row + gw + x + 1];
            const gx = -tl + tr - 2 * ml + 2 * mr - bl + br;
            const gy = -tl - 2 * tc - tr + bl + 2 * bc + br;
            const mag = Math.hypot(gx, gy);
            grad[row + x] = mag;
            if (mag > maxG)
                maxG = mag;
        }
    }
    const invMax = 1.0 / maxG;
    for (let i = 0; i < grad.length; i++)
        grad[i] *= invMax;
    imgStudioGradCache = { rev, srcW: cw, srcH: ch, w: gw, h: gh, grad };
    return imgStudioGradCache;
}
export function imgStudioSnapToEdge(gmap, nx, ny, snapRadiusPx) {
    if (!gmap)
        return { x: nx, y: ny };
    const cx = Math.max(0, Math.min(gmap.w - 1, Math.round(nx * (gmap.w - 1))));
    const cy = Math.max(0, Math.min(gmap.h - 1, Math.round(ny * (gmap.h - 1))));
    const r = Math.max(1, Math.min(24, Math.round(snapRadiusPx || 8)));
    let bestX = cx, bestY = cy, bestG = gmap.grad[cy * gmap.w + cx];
    const x0 = Math.max(1, cx - r), x1 = Math.min(gmap.w - 2, cx + r);
    const y0 = Math.max(1, cy - r), y1 = Math.min(gmap.h - 2, cy + r);
    for (let y = y0; y <= y1; y++) {
        const row = y * gmap.w;
        for (let x = x0; x <= x1; x++) {
            const g = gmap.grad[row + x];
            if (g > bestG) {
                bestG = g;
                bestX = x;
                bestY = y;
            }
        }
    }
    return { x: bestX / Math.max(1, gmap.w - 1), y: bestY / Math.max(1, gmap.h - 1) };
}
export function imgStudioLiveWirePath(gmap, aNorm, bNorm, padPx) {
    if (!gmap || !aNorm || !bNorm)
        return [aNorm, bNorm].filter(Boolean);
    const gw = gmap.w, gh = gmap.h;
    const x0 = Math.max(0, Math.min(gw - 1, Math.round(aNorm.x * (gw - 1))));
    const y0 = Math.max(0, Math.min(gh - 1, Math.round(aNorm.y * (gh - 1))));
    const x1 = Math.max(0, Math.min(gw - 1, Math.round(bNorm.x * (gw - 1))));
    const y1 = Math.max(0, Math.min(gh - 1, Math.round(bNorm.y * (gh - 1))));
    if (x0 === x1 && y0 === y1)
        return [aNorm, bNorm];
    const pad = Math.max(12, Math.min(48, Math.round(padPx || 24)));
    const bx0 = Math.max(0, Math.min(x0, x1) - pad);
    const by0 = Math.max(0, Math.min(y0, y1) - pad);
    const bx1 = Math.min(gw - 1, Math.max(x0, x1) + pad);
    const by1 = Math.min(gh - 1, Math.max(y0, y1) + pad);
    const bw = bx1 - bx0 + 1;
    const bh = by1 - by0 + 1;
    const n = bw * bh;
    const dist = new Float32Array(n);
    dist.fill(1e30);
    const prev = new Int32Array(n);
    prev.fill(-1);
    const visited = new Uint8Array(n);
    const heapNode = new Int32Array(n);
    const heapDist = new Float32Array(n);
    const heapPos = new Int32Array(n);
    heapPos.fill(-1);
    let hLen = 0;
    const hPush = (node, d) => {
        let i = heapPos[node];
        if (i >= 0) {
            // In-place decrease-key guarantees hLen <= n with zero buffer overflow.
            if (d >= heapDist[i])
                return;
            heapDist[i] = d;
        }
        else {
            i = hLen++;
            heapNode[i] = node;
            heapDist[i] = d;
            heapPos[node] = i;
        }
        while (i > 0) {
            const p = (i - 1) >> 1;
            if (heapDist[p] <= heapDist[i])
                break;
            const pn = heapNode[p], pd = heapDist[p];
            const cn = heapNode[i], cd = heapDist[i];
            heapNode[p] = cn; heapDist[p] = cd; heapPos[cn] = p;
            heapNode[i] = pn; heapDist[i] = pd; heapPos[pn] = i;
            i = p;
        }
    };
    const hPop = () => {
        const top = heapNode[0];
        heapPos[top] = -1;
        hLen--;
        if (hLen > 0) {
            const lastNode = heapNode[hLen];
            heapNode[0] = lastNode;
            heapDist[0] = heapDist[hLen];
            heapPos[lastNode] = 0;
            let i = 0;
            while (true) {
                const l = (i << 1) + 1, r = l + 1;
                let s = i;
                if (l < hLen && heapDist[l] < heapDist[s]) s = l;
                if (r < hLen && heapDist[r] < heapDist[s]) s = r;
                if (s === i) break;
                const sn = heapNode[s], sd = heapDist[s];
                const cn = heapNode[i], cd = heapDist[i];
                heapNode[s] = cn; heapDist[s] = cd; heapPos[cn] = s;
                heapNode[i] = sn; heapDist[i] = sd; heapPos[sn] = i;
                i = s;
            }
        }
        return top;
    };
    const startIdx = (y0 - by0) * bw + (x0 - bx0);
    const goalIdx = (y1 - by0) * bw + (x1 - bx0);
    dist[startIdx] = 0;
    hPush(startIdx, 0);
    const dxs = [-1, 0, 1, -1, 1, -1, 0, 1];
    const dys = [-1, -1, -1, 0, 0, 1, 1, 1];
    const lens = [Math.SQRT2, 1, Math.SQRT2, 1, 1, Math.SQRT2, 1, Math.SQRT2];
    const grad = gmap.grad;
    while (hLen > 0) {
        const u = hPop();
        if (visited[u])
            continue;
        visited[u] = 1;
        if (u === goalIdx)
            break;
        const ux = u % bw;
        const uy = (u - ux) / bw;
        const du = dist[u];
        for (let k = 0; k < 8; k++) {
            const vx = ux + dxs[k];
            const vy = uy + dys[k];
            if (vx < 0 || vx >= bw || vy < 0 || vy >= bh)
                continue;
            const v = vy * bw + vx;
            if (visited[v])
                continue;
            const gx = bx0 + vx;
            const gy = by0 + vy;
            const cost = lens[k] * (0.05 + (1.0 - grad[gy * gw + gx]));
            const nd = du + cost;
            if (nd < dist[v]) {
                dist[v] = nd;
                prev[v] = u;
                hPush(v, nd);
            }
        }
    }
    if (prev[goalIdx] < 0)
        return [aNorm, bNorm];
    const revPts = [];
    let cur = goalIdx;
    let guard = 0;
    while (cur >= 0 && guard++ < n + 2) {
        const lx = cur % bw;
        const ly = (cur - lx) / bw;
        revPts.push({ x: (bx0 + lx) / Math.max(1, gw - 1), y: (by0 + ly) / Math.max(1, gh - 1) });
        if (cur === startIdx)
            break;
        cur = prev[cur];
    }
    revPts.reverse();
    // Subsample dense pixel path to clean polyline while preserving corners.
    const out = [];
    const stride = Math.max(1, Math.floor(revPts.length / 64));
    for (let i = 0; i < revPts.length; i += stride)
        out.push(revPts[i]);
    if (out.length === 0 || out[out.length - 1] !== revPts[revPts.length - 1])
        out.push(revPts[revPts.length - 1]);
    return out;
}
export function imgStudioRefreshHistoryBrushSources() {
    const sel = document.getElementById('img_pc_hist_source');
    const info = document.getElementById('img_pc_hist_info');
    if (!sel)
        return;
    const prevVal = sel.value;
    sel.innerHTML = '';
    const items = [];
    if (Array.isArray(state.imgStudioUndoStack)) {
        for (let i = state.imgStudioUndoStack.length - 1; i >= 0; i--) {
            items.push({ value: 'undo:' + i, label: 'Undo #' + (i + 1) + (i === state.imgStudioUndoStack.length - 1 ? ' (latest)' : '') });
        }
    }
    if (state.imgStudioSnapshots instanceof Map) {
        state.imgStudioSnapshots.forEach((_snap, name) => {
            items.push({ value: 'snap:' + name, label: 'Snapshot: ' + name });
        });
    }
    if (items.length === 0) {
        const opt = document.createElement('option');
        opt.value = '';
        opt.textContent = '(no prior states yet)';
        sel.appendChild(opt);
        if (info)
            info.textContent = 'Make an edit or save a snapshot first';
        return;
    }
    items.forEach((it) => {
        const opt = document.createElement('option');
        opt.value = it.value;
        opt.textContent = it.label;
        sel.appendChild(opt);
    });
    if (prevVal && items.some((it) => it.value === prevVal))
        sel.value = prevVal;
    else
        sel.value = items[0].value;
    if (info)
        info.textContent = items.length + ' prior state(s) available';
}
export function imgStudioResolveHistorySourceCanvas(sourceKey, targetW, targetH) {
    const key = String(sourceKey || '').trim();
    let snap = null;
    if (key.startsWith('undo:')) {
        const idx = parseInt(key.slice(5), 10);
        if (Array.isArray(state.imgStudioUndoStack) && idx >= 0 && idx < state.imgStudioUndoStack.length)
            snap = state.imgStudioUndoStack[idx];
    }
    else if (key.startsWith('snap:')) {
        const name = key.slice(5);
        if (state.imgStudioSnapshots instanceof Map && state.imgStudioSnapshots.has(name))
            snap = state.imgStudioSnapshots.get(name);
    }
    if (!snap)
        return null;
    const activeL = typeof imgStudioActiveLayer === 'function' ? imgStudioActiveLayer() : null;
    let srcData = snap.base || null;
    let sw = snap.w || targetW;
    let sh = snap.h || targetH;
    if (activeL && !activeL.isBase && !activeL.isBaseMask && Array.isArray(snap.extraLayers)) {
        const match = snap.extraLayers.find((el) => el && el.id === activeL.id && el.data);
        if (match) {
            srcData = match.data;
            sw = match.w || sw;
            sh = match.h || sh;
        }
    }
    if (!srcData)
        return null;
    const rawCvs = document.createElement('canvas');
    rawCvs.width = sw;
    rawCvs.height = sh;
    const rctx = rawCvs.getContext('2d');
    if (!rctx)
        return null;
    rctx.putImageData(srcData, 0, 0);
    if (sw === targetW && sh === targetH)
        return rawCvs;
    const scaled = document.createElement('canvas');
    scaled.width = targetW;
    scaled.height = targetH;
    const sctx = scaled.getContext('2d');
    if (sctx)
        sctx.drawImage(rawCvs, 0, 0, targetW, targetH);
    return scaled;
}
export function imgStudioSyncCanvasDimsUI() {
    const canvas = document.getElementById('img_canvas');
    const stage = document.getElementById('img_canvas_stage');
    const layersPreview = document.getElementById('img_layers_preview');
    const strokeOverlay = document.getElementById('img_stroke_overlay');
    const shapeOverlay = document.getElementById('img_shape_overlay');
    const maskOverlay = document.getElementById('img_mask_canvas');
    const zonesOverlay = document.getElementById('img_zones_overlay');
    const chip = document.getElementById('img_canvas_dims_chip');
    if (!canvas)
        return;
    [layersPreview, strokeOverlay, shapeOverlay, maskOverlay, zonesOverlay].forEach((ov) => {
        if (ov && (ov.width !== canvas.width || ov.height !== canvas.height)) {
            ov.width = canvas.width;
            ov.height = canvas.height;
        }
    });
    if (chip)
        chip.textContent = canvas.width + '×' + canvas.height;
    if (stage) {
        stage.style.aspectRatio = canvas.width + ' / ' + canvas.height;
        stage.classList.remove('zoom-50', 'zoom-100');
        if (state.imgStudioCanvasZoom === '50') {
            stage.classList.add('zoom-50');
            stage.style.width = Math.round(canvas.width * 0.5) + 'px';
            stage.style.maxWidth = 'none';
            stage.style.maxHeight = 'none';
        }
        else if (state.imgStudioCanvasZoom === '100') {
            stage.classList.add('zoom-100');
            stage.style.width = canvas.width + 'px';
            stage.style.maxWidth = 'none';
            stage.style.maxHeight = 'none';
        }
        else {
            stage.style.width = 'auto';
            stage.style.height = 'auto';
            stage.style.maxWidth = '100%';
            stage.style.maxHeight = '70vh';
        }
    }
    imgStudioApplyViewTransform();
    imgStudioCompositeLayersPreview();
    imgStudioRenderZonesOverlay();
}
export function cropOrScaleCanvas(src, w, h, cropRect) {
    const out = document.createElement('canvas');
    out.width = w;
    out.height = h;
    const octx = out.getContext('2d');
    if (octx && src && src.width > 0 && src.height > 0) {
        if (cropRect && Number(cropRect.w) > 0 && Number(cropRect.h) > 0) {
            const sx = Math.max(0, Math.round(Number(cropRect.x || 0) * src.width));
            const sy = Math.max(0, Math.round(Number(cropRect.y || 0) * src.height));
            const sw = Math.max(1, Math.min(src.width - sx, Math.round(Number(cropRect.w) * src.width)));
            const sh = Math.max(1, Math.min(src.height - sy, Math.round(Number(cropRect.h) * src.height)));
            octx.drawImage(src, sx, sy, sw, sh, 0, 0, w, h);
        }
        else {
            octx.drawImage(src, 0, 0, w, h);
        }
    }
    return out;
}
export function imgStudioResizeCanvasBuffers(w, h, cropRect, padOffset, opts) {
    const canvas = document.getElementById('img_canvas');
    if (!canvas)
        return;
    if (!state.imgStudioMaskBuf) {
        state.imgStudioMaskBuf = document.createElement('canvas');
        state.imgStudioMaskCtx = state.imgStudioMaskBuf.getContext('2d');
    }
    const hasCrop = !!(cropRect && Number(cropRect.w) > 0 && Number(cropRect.h) > 0);
    const hasPad = !!(padOffset && Number.isFinite(Number(padOffset.x)) && Number.isFinite(Number(padOffset.y)));
    const padX = hasPad ? Math.round(Number(padOffset.x)) : 0;
    const padY = hasPad ? Math.round(Number(padOffset.y)) : 0;
    const clearMask = !!(opts && opts.clearMask);
    const padCopy = (src, tw, th, ox, oy) => {
        const tmp = document.createElement('canvas');
        tmp.width = src.width;
        tmp.height = src.height;
        const tctx = tmp.getContext('2d');
        if (tctx)
            tctx.drawImage(src, 0, 0);
        src.width = tw;
        src.height = th;
        const nctx = src.getContext('2d');
        if (nctx) {
            nctx.clearRect(0, 0, tw, th);
            nctx.drawImage(tmp, ox, oy);
        }
    };
    let prevCanvas = null;
    if (canvas.width > 0 && canvas.height > 0) {
        if (hasPad) {
            prevCanvas = document.createElement('canvas');
            prevCanvas.width = canvas.width;
            prevCanvas.height = canvas.height;
            const pctx = prevCanvas.getContext('2d');
            if (pctx)
                pctx.drawImage(canvas, 0, 0);
        }
        else {
            prevCanvas = cropOrScaleCanvas(canvas, w, h, cropRect);
        }
    }
    canvas.width = w;
    canvas.height = h;
    if (clearMask) {
        state.imgStudioMaskBuf.width = w;
        state.imgStudioMaskBuf.height = h;
        state.imgStudioMaskCtx = state.imgStudioMaskBuf.getContext('2d');
        if (state.imgStudioMaskCtx) {
            state.imgStudioMaskCtx.clearRect(0, 0, w, h);
            state.imgStudioMaskCtx.lineCap = 'round';
            state.imgStudioMaskCtx.lineJoin = 'round';
        }
    }
    else if (hasPad) {
        padCopy(state.imgStudioMaskBuf, w, h, padX, padY);
        state.imgStudioMaskCtx = state.imgStudioMaskBuf.getContext('2d');
        if (state.imgStudioMaskCtx) {
            state.imgStudioMaskCtx.lineCap = 'round';
            state.imgStudioMaskCtx.lineJoin = 'round';
        }
    }
    else {
        let prevMask = null;
        if (state.imgStudioMaskBuf.width > 0 && state.imgStudioMaskBuf.height > 0 && (state.imgStudioMaskBuf.width !== w || state.imgStudioMaskBuf.height !== h || hasCrop)) {
            prevMask = cropOrScaleCanvas(state.imgStudioMaskBuf, w, h, cropRect);
        }
        state.imgStudioMaskBuf.width = w;
        state.imgStudioMaskBuf.height = h;
        if (state.imgStudioMaskCtx) {
            if (prevMask) {
                state.imgStudioMaskCtx.clearRect(0, 0, w, h);
                state.imgStudioMaskCtx.drawImage(prevMask, 0, 0, w, h);
            }
            state.imgStudioMaskCtx.lineCap = 'round';
            state.imgStudioMaskCtx.lineJoin = 'round';
        }
    }
    const ctx = canvas.getContext('2d');
    if (ctx) {
        if (prevCanvas) {
            ctx.clearRect(0, 0, w, h);
            if (hasPad)
                ctx.drawImage(prevCanvas, padX, padY);
            else
                ctx.drawImage(prevCanvas, 0, 0, w, h);
        }
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
    }
    state.imgStudioLayers.forEach((l) => {
        if (!l.isBase && !l.isBaseMask && l.canvas && (l.canvas.width !== w || l.canvas.height !== h || hasCrop || hasPad)) {
            if (hasPad) {
                padCopy(l.canvas, w, h, padX, padY);
            }
            else {
                const scaled = cropOrScaleCanvas(l.canvas, w, h, cropRect);
                l.canvas.width = w;
                l.canvas.height = h;
                const nc = l.canvas.getContext('2d');
                if (nc) {
                    nc.clearRect(0, 0, w, h);
                    nc.drawImage(scaled, 0, 0, w, h);
                }
            }
        }
    });
    state.imgStudioCanvasRev++;
    state.imgStudioMaskDirty = !clearMask;
    imgStudioSyncCanvasDimsUI();
}
export function imgStudioExportMaskB64() {
    const selFallback = () => {
        if (state.imgStudioSelection && state.imgStudioSelection.active && state.imgStudioSelection.maskB64) {
            const raw = String(state.imgStudioSelection.maskB64);
            return raw.startsWith('data:') ? raw : ('data:image/png;base64,' + raw);
        }
        return '';
    };
    if (!state.imgStudioMaskBuf || !state.imgStudioMaskCtx)
        return selFallback();
    const extraMasks = state.imgStudioLayers.filter((l) => !l.isBaseMask && l.type === 'mask' && l.visible && l.canvas);
    if (state.imgStudioAutoSelectionApplied && extraMasks.length === 0 && state.imgStudioSelection && state.imgStudioSelection.active && state.imgStudioSelection.maskB64)
        return selFallback();
    const hasBaseMask = imgStudioMaskHasContent();
    if (!hasBaseMask && extraMasks.length === 0)
        return '';
    const w = state.imgStudioMaskBuf.width;
    const h = state.imgStudioMaskBuf.height;
    const out = document.createElement('canvas');
    out.width = w;
    out.height = h;
    const ctx = out.getContext('2d');
    if (!ctx)
        return selFallback();
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, w, h);
    const tmp = document.createElement('canvas');
    tmp.width = w;
    tmp.height = h;
    const tctx = tmp.getContext('2d');
    if (!tctx)
        return selFallback();
    const baseMaskLayer = state.imgStudioLayers.find((l) => l.isBaseMask);
    if (!baseMaskLayer || baseMaskLayer.visible) {
        tctx.save();
        tctx.globalAlpha = Math.max(0, Math.min(1, baseMaskLayer ? baseMaskLayer.opacity : 1));
        tctx.drawImage(state.imgStudioMaskBuf, 0, 0);
        tctx.restore();
    }
    extraMasks.forEach((ml) => {
        tctx.save();
        tctx.globalAlpha = Math.max(0, Math.min(1, ml.opacity));
        tctx.drawImage(ml.canvas, 0, 0);
        tctx.restore();
    });
    const td = tctx.getImageData(0, 0, w, h).data;
    const outImg = ctx.createImageData(w, h);
    const od = outImg.data;
    let any = false;
    for (let i = 0; i < td.length; i += 4) {
        const a = td[i + 3];
        if (a > 0) {
            if (a > 8)
                any = true;
            od[i] = a;
            od[i + 1] = a;
            od[i + 2] = a;
            od[i + 3] = 255;
        }
        else {
            od[i] = 0;
            od[i + 1] = 0;
            od[i + 2] = 0;
            od[i + 3] = 255;
        }
    }
    if (!any)
        return selFallback();
    ctx.putImageData(outImg, 0, 0);
    return out.toDataURL('image/png');
}
export function imgStudioTraceRoundedMaskRect(ctx, x, y, w, h, r) {
    if (typeof ctx.roundRect === 'function') {
        ctx.beginPath();
        ctx.roundRect(x, y, w, h, r);
        return;
    }
    const rad = Math.max(0, Math.min(r, w / 2, h / 2));
    ctx.beginPath();
    ctx.moveTo(x + rad, y);
    ctx.lineTo(x + w - rad, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + rad);
    ctx.lineTo(x + w, y + h - rad);
    ctx.quadraticCurveTo(x + w, y + h, x + w - rad, y + h);
    ctx.lineTo(x + rad, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - rad);
    ctx.lineTo(x, y + rad);
    ctx.quadraticCurveTo(x, y, x + rad, y);
    ctx.closePath();
}
export function imgStudioApplyRegionsToMask(regions, opts) {
    const canvas = document.getElementById('img_canvas');
    if (!canvas || !Array.isArray(regions) || regions.length === 0)
        return 0;
    const iw = canvas.width;
    const ih = canvas.height;
    if (!iw || !ih)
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
    const o = opts && typeof opts === 'object' ? opts : {};
    const useEllipse = o.shape === 'ellipse';
    const clamp01 = (v) => Math.max(0, Math.min(1, Number(v)));
    state.imgStudioMaskCtx.clearRect(0, 0, iw, ih);
    let applied = 0;
    regions.forEach((rg) => {
        if (!rg || typeof rg !== 'object')
            return;
        const rx1 = Number(rg.x1);
        const ry1 = Number(rg.y1);
        const rx2 = Number(rg.x2);
        const ry2 = Number(rg.y2);
        if (!Number.isFinite(rx1) || !Number.isFinite(ry1) || !Number.isFinite(rx2) || !Number.isFinite(ry2))
            return;
        const nx1 = clamp01(Math.min(rx1, rx2));
        const ny1 = clamp01(Math.min(ry1, ry2));
        const nx2 = clamp01(Math.max(rx1, rx2));
        const ny2 = clamp01(Math.max(ry1, ry2));
        const rw = (nx2 - nx1) * iw;
        const rh = (ny2 - ny1) * ih;
        if (rw <= 1 || rh <= 1)
            return;
        const x = nx1 * iw;
        const y = ny1 * ih;
        const pad = o.serverFeatherActive
            ? 0
            : (Number.isFinite(Number(o.featherPx))
                ? Math.max(0, Math.min(32, Number(o.featherPx)))
                : Math.min(18, Math.max(4, Math.min(rw, rh) * 0.08)));
        const drawShape = (sx, sy, sw, sh) => {
            if (useEllipse && typeof state.imgStudioMaskCtx.ellipse === 'function') {
                state.imgStudioMaskCtx.beginPath();
                state.imgStudioMaskCtx.ellipse(sx + sw / 2, sy + sh / 2, sw / 2, sh / 2, 0, 0, Math.PI * 2);
            }
            else {
                imgStudioTraceRoundedMaskRect(state.imgStudioMaskCtx, sx, sy, sw, sh, Math.min(sw, sh) * 0.28);
            }
        };
        state.imgStudioMaskCtx.save();
        state.imgStudioMaskCtx.fillStyle = '#ffffff';
        if (pad > 0) {
            for (let step = 3; step >= 1; step--) {
                const ex = pad * (step / 3);
                const px = Math.max(0, x - ex);
                const py = Math.max(0, y - ex);
                const pw = Math.min(iw, x + rw + ex) - px;
                const ph = Math.min(ih, y + rh + ex) - py;
                state.imgStudioMaskCtx.globalAlpha = 0.24 / step;
                drawShape(px, py, pw, ph);
                state.imgStudioMaskCtx.fill();
            }
        }
        state.imgStudioMaskCtx.globalAlpha = 1.0;
        drawShape(x, y, rw, rh);
        state.imgStudioMaskCtx.fill();
        state.imgStudioMaskCtx.restore();
        applied++;
    });
    if (applied === 0)
        return 0;
    const baseMaskLayer = state.imgStudioLayers.find((l) => l.isBaseMask);
    if (baseMaskLayer)
        baseMaskLayer.visible = true;
    state.imgStudioOutpaintApplied = false;
    state.imgStudioAutoMaskApplied = true;
    state.imgStudioSelection = { active: false, coverage: 0, bbox: null, maskB64: '' };
    state.imgStudioPcSelImg = null;
    state.imgStudioPcSelImgSrc = '';
    state.imgStudioAutoSelectionApplied = false;
    state.imgStudioMaskDirty = true;
    if (typeof imgStudioRenderSelectionOverlay === 'function')
        imgStudioRenderSelectionOverlay();
    imgStudioRenderMaskOverlay();
    state.imgStudioCanvasExpandedInTxt2Img = true;
    const canvasPanel = document.getElementById('img_canvas_panel');
    if (canvasPanel)
        canvasPanel.classList.remove('img-canvas-collapsed');
    const toggleBtn = document.getElementById('img_canvas_toggle_btn');
    if (toggleBtn)
        toggleBtn.textContent = 'Hide Canvas';
    const tab = document.getElementById('tab-image');
    if (tab && state.imgStudioWorkflow === 'txt2img')
        tab.classList.add('img-txt2img-canvas-open');
    return applied;
}
export function imgStudioSnapshotBytes(snap) {
    if (!snap)
        return 0;
    let total = 0;
    if (snap.base && snap.base.data)
        total += snap.base.data.byteLength;
    if (snap.mask && snap.mask.data)
        total += snap.mask.data.byteLength;
    const addLayerBytes = (el) => {
        if (!el)
            return;
        if (el.data && el.data.data)
            total += el.data.data.byteLength;
        if (el.maskData && el.maskData.data)
            total += el.maskData.data.byteLength;
        if (typeof el.maskB64 === 'string' && el.maskB64.length > 0)
            total += el.maskB64.length * 2;
    };
    if (Array.isArray(snap.extraLayers)) {
        snap.extraLayers.forEach(addLayerBytes);
    }
    if (Array.isArray(snap.baseMeta)) {
        snap.baseMeta.forEach(addLayerBytes);
    }
    return total;
}
export function imgStudioStoreSnapshot(name, snap) {
    if (!name || !snap)
        return;
    if (state.imgStudioSnapshots.has(name))
        state.imgStudioSnapshots.delete(name);
    while (state.imgStudioSnapshots.size >= IMG_STUDIO_MAX_SNAPSHOTS) {
        const oldestKey = state.imgStudioSnapshots.keys().next().value;
        if (oldestKey === undefined)
            break;
        state.imgStudioSnapshots.delete(oldestKey);
    }
    state.imgStudioSnapshots.set(name, snap);
    let totalBytes = 0;
    state.imgStudioSnapshots.forEach((s) => {
        totalBytes += imgStudioSnapshotBytes(s);
    });
    while (state.imgStudioSnapshots.size > 1 && totalBytes > IMG_STUDIO_MAX_SNAPSHOT_BYTES) {
        const oldestKey = state.imgStudioSnapshots.keys().next().value;
        if (oldestKey === undefined)
            break;
        const oldestSnap = state.imgStudioSnapshots.get(oldestKey);
        state.imgStudioSnapshots.delete(oldestKey);
        totalBytes -= imgStudioSnapshotBytes(oldestSnap);
    }
}
export function imgStudioTrimUndoStack(stack) {
    while (stack.length > IMG_STUDIO_MAX_UNDO)
        stack.shift();
    const other = (stack === state.imgStudioUndoStack) ? state.imgStudioRedoStack : state.imgStudioUndoStack;
    const sumBytes = (arr) => Array.isArray(arr) ? arr.reduce((sum, s) => sum + imgStudioSnapshotBytes(s), 0) : 0;
    let stackBytes = sumBytes(stack);
    let otherBytes = sumBytes(other);
    while (Array.isArray(other) && other.length > 0 && (stackBytes + otherBytes) > IMG_STUDIO_MAX_UNDO_BYTES) {
        const droppedOther = other.shift();
        otherBytes -= imgStudioSnapshotBytes(droppedOther);
    }
    while (stack.length > 1 && (stackBytes + otherBytes) > IMG_STUDIO_MAX_UNDO_BYTES) {
        const dropped = stack.shift();
        stackBytes -= imgStudioSnapshotBytes(dropped);
    }
}
export function imgStudioCaptureCanvasSnapshot() {
    imgStudioActionWindow.flushBarrier();
    const canvas = document.getElementById('img_canvas');
    if (!canvas)
        return null;
    const ctx = canvas.getContext('2d');
    if (!ctx)
        return null;
    const base = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const mask = state.imgStudioMaskCtx ? state.imgStudioMaskCtx.getImageData(0, 0, state.imgStudioMaskBuf.width, state.imgStudioMaskBuf.height) : null;
    const extraLayers = state.imgStudioLayers.filter((l) => !l.isBase && !l.isBaseMask).map((l) => {
        const lc = l.canvas ? l.canvas.getContext('2d') : null;
        return {
            id: l.id,
            shortId: l.shortId || '',
            agentLayerId: l.agentLayerId || '',
            name: l.name,
            type: l.type,
            kind: l.kind || l.type,
            visible: !!l.visible,
            opacity: l.opacity,
            blend: l.blend,
            clip: !!l.clip,
            styles: Array.isArray(l.styles) ? l.styles.map((s) => (s && typeof s === 'object' ? { ...s } : s)) : [],
            aiGenerated: !!l.aiGenerated,
            maskSummary: l.maskSummary || '',
            maskB64: l.maskB64 || (l.maskCanvas ? l.maskCanvas.toDataURL('image/png') : ''),
            maskW: l.maskCanvas ? l.maskCanvas.width : 0,
            maskH: l.maskCanvas ? l.maskCanvas.height : 0,
            maskData: (l.maskCanvas && l.maskCanvas.getContext('2d')) ? l.maskCanvas.getContext('2d').getImageData(0, 0, l.maskCanvas.width, l.maskCanvas.height) : null,
            transformSummary: l.transformSummary || '',
            colorSummary: l.colorSummary || '',
            layerOp: l.layerOp ? JSON.parse(JSON.stringify(l.layerOp)) : null,
            adjustments: Array.isArray(l.adjustments) ? l.adjustments.map((a) => ({ type: String(a.type || ''), enabled: a.enabled !== false, value: Number(a.value || 0) })) : [],
            hasCanvas: !!l.canvas,
            w: l.canvas ? l.canvas.width : canvas.width,
            h: l.canvas ? l.canvas.height : canvas.height,
            data: (l.canvas && lc) ? lc.getImageData(0, 0, l.canvas.width, l.canvas.height) : null,
        };
    });
    const baseMeta = state.imgStudioLayers.filter((l) => l.isBase || l.isBaseMask).map((l) => ({
        id: l.id,
        shortId: l.shortId || '',
        agentLayerId: l.agentLayerId || '',
        visible: !!l.visible,
        opacity: l.opacity,
        blend: l.blend,
        clip: !!l.clip,
        maskSummary: l.maskSummary || '',
        maskB64: l.maskB64 || (l.maskCanvas ? l.maskCanvas.toDataURL('image/png') : ''),
        maskW: l.maskCanvas ? l.maskCanvas.width : 0,
        maskH: l.maskCanvas ? l.maskCanvas.height : 0,
        maskData: (l.maskCanvas && l.maskCanvas.getContext('2d')) ? l.maskCanvas.getContext('2d').getImageData(0, 0, l.maskCanvas.width, l.maskCanvas.height) : null,
        styles: Array.isArray(l.styles) ? l.styles.map((s) => (s && typeof s === 'object' ? { ...s } : s)) : [],
    }));
    const layerOrder = state.imgStudioLayers.map((l) => l.id);
    const selSnap = state.imgStudioSelection ? {
        active: !!state.imgStudioSelection.active,
        coverage: Number(state.imgStudioSelection.coverage || 0),
        bbox: Array.isArray(state.imgStudioSelection.bbox) ? state.imgStudioSelection.bbox.slice() : null,
        maskB64: String(state.imgStudioSelection.maskB64 || ''),
    } : { active: false, coverage: 0, bbox: null, maskB64: '' };
    return {
        w: canvas.width,
        h: canvas.height,
        base: base,
        mask: mask,
        baseMeta: baseMeta,
        extraLayers: extraLayers,
        layerOrder: layerOrder,
        selection: selSnap,
        activeLayerId: state.imgStudioActiveLayerId,
        outpaint: state.imgStudioOutpaintApplied,
        autoMaskApplied: !!state.imgStudioAutoMaskApplied,
        autoSelectionApplied: !!state.imgStudioAutoSelectionApplied,
        sourceAlphaMask: state.imgStudioSourceAlphaMask ? state.imgStudioSourceAlphaMask.slice() : null,
        sourceAlphaW: state.imgStudioSourceAlphaW || 0,
        sourceAlphaH: state.imgStudioSourceAlphaH || 0,
    };
}
export function imgStudioRestoreCanvasSnapshot(snap) {
    const canvas = document.getElementById('img_canvas');
    if (!canvas || !snap)
        return;
    if (snap.w && snap.h && (canvas.width !== snap.w || canvas.height !== snap.h)) {
        imgStudioResizeCanvasBuffers(snap.w, snap.h);
    }
    if (snap.w && snap.h) {
        const wEl = document.getElementById('img_width');
        const hEl = document.getElementById('img_height');
        if (wEl)
            wEl.value = String(snap.w);
        if (hEl)
            hEl.value = String(snap.h);
        if (typeof imgStudioSyncArPills === 'function')
            imgStudioSyncArPills();
    }
    const ctx = canvas.getContext('2d');
    if (ctx && snap.base)
        ctx.putImageData(snap.base, 0, 0);
    if (state.imgStudioMaskCtx && snap.mask) {
        state.imgStudioMaskCtx.putImageData(snap.mask, 0, 0);
    }
    if (Array.isArray(snap.extraLayers)) {
        const keptBase = state.imgStudioLayers.filter((l) => l.isBase || l.isBaseMask);
        if (Array.isArray(snap.baseMeta)) {
            snap.baseMeta.forEach((bm) => {
                const target = keptBase.find((l) => l.id === bm.id);
                if (target) {
                    if (bm.shortId) target.shortId = bm.shortId;
                    target.agentLayerId = bm.agentLayerId || '';
                    target.visible = !!bm.visible;
                    target.opacity = bm.opacity;
                    target.blend = bm.blend;
                    target.clip = !!bm.clip;
                    target.maskSummary = bm.maskSummary || '';
                    target.maskB64 = bm.maskB64 || '';
                    if (bm.maskData && bm.maskW > 0 && bm.maskH > 0) {
                        const mc = document.createElement('canvas');
                        mc.width = bm.maskW;
                        mc.height = bm.maskH;
                        const mctx = mc.getContext('2d');
                        if (mctx) mctx.putImageData(bm.maskData, 0, 0);
                        target.maskCanvas = mc;
                    }
                    else {
                        target.maskCanvas = null;
                    }
                    target.styles = Array.isArray(bm.styles) ? bm.styles.map((s) => (s && typeof s === 'object' ? { ...s } : s)) : [];
                }
            });
        }
        const restored = snap.extraLayers.map((el) => {
            let buf = null;
            if (el.hasCanvas !== false && el.data) {
                buf = document.createElement('canvas');
                buf.width = el.w || canvas.width;
                buf.height = el.h || canvas.height;
                const lc = buf.getContext('2d');
                if (lc)
                    lc.putImageData(el.data, 0, 0);
            }
            let maskBuf = null;
            if (el.maskData && el.maskW > 0 && el.maskH > 0) {
                maskBuf = document.createElement('canvas');
                maskBuf.width = el.maskW;
                maskBuf.height = el.maskH;
                const mctx = maskBuf.getContext('2d');
                if (mctx)
                    mctx.putImageData(el.maskData, 0, 0);
            }
            return {
                id: el.id,
                shortId: el.shortId || '',
                agentLayerId: el.agentLayerId || '',
                name: el.name,
                type: el.type,
                kind: el.kind || el.type,
                visible: !!el.visible,
                opacity: el.opacity,
                blend: el.blend,
                clip: !!el.clip,
                styles: Array.isArray(el.styles) ? el.styles.map((s) => (s && typeof s === 'object' ? { ...s } : s)) : [],
                aiGenerated: !!el.aiGenerated,
                maskSummary: el.maskSummary || '',
                maskB64: el.maskB64 || '',
                maskCanvas: maskBuf,
                transformSummary: el.transformSummary || '',
                colorSummary: el.colorSummary || '',
                layerOp: el.layerOp ? JSON.parse(JSON.stringify(el.layerOp)) : null,
                adjustments: Array.isArray(el.adjustments) ? el.adjustments.map((a) => ({ type: String(a.type || ''), enabled: a.enabled !== false, value: Number(a.value || 0) })) : [],
                isBase: false,
                isBaseMask: false,
                canvas: buf,
            };
        });
        if (Array.isArray(snap.layerOrder) && snap.layerOrder.length > 0) {
            const byId = new Map();
            keptBase.forEach((l) => byId.set(l.id, l));
            restored.forEach((l) => byId.set(l.id, l));
            const ordered = [];
            const seen = new Set();
            snap.layerOrder.forEach((id) => {
                if (byId.has(id) && !seen.has(id)) {
                    ordered.push(byId.get(id));
                    seen.add(id);
                }
            });
            keptBase.concat(restored).forEach((l) => {
                if (!seen.has(l.id)) {
                    ordered.push(l);
                    seen.add(l.id);
                }
            });
            state.imgStudioLayers = ordered;
        }
        else {
            state.imgStudioLayers = keptBase.concat(restored);
        }
        if (snap.activeLayerId && state.imgStudioLayers.some((l) => l.id === snap.activeLayerId))
            state.imgStudioActiveLayerId = snap.activeLayerId;
        else if (!state.imgStudioLayers.some((l) => l.id === state.imgStudioActiveLayerId))
            state.imgStudioActiveLayerId = 'layer_base';
        if (snap.selection && typeof snap.selection === 'object') {
            state.imgStudioSelection = {
                active: !!snap.selection.active,
                coverage: Number(snap.selection.coverage || 0),
                bbox: Array.isArray(snap.selection.bbox) ? snap.selection.bbox.slice() : null,
                maskB64: String(snap.selection.maskB64 || ''),
            };
            if (typeof imgStudioRenderSelectionOverlay === 'function')
                imgStudioRenderSelectionOverlay();
        }
        imgStudioRenderLayersList();
    }
    state.imgStudioCanvasRev++;
    state.imgStudioMaskDirty = true;
    state.imgStudioOutpaintApplied = !!snap.outpaint;
    state.imgStudioAutoMaskApplied = !!snap.autoMaskApplied;
    state.imgStudioAutoSelectionApplied = !!snap.autoSelectionApplied;
    state.imgStudioSourceAlphaMask = snap.sourceAlphaMask ? snap.sourceAlphaMask.slice() : null;
    state.imgStudioSourceAlphaW = snap.sourceAlphaW || 0;
    state.imgStudioSourceAlphaH = snap.sourceAlphaH || 0;
    imgStudioCompositeLayersPreview();
    imgStudioRenderMaskOverlay();
}
export function imgStudioSyncUndoButtons() {
    ['img_canvas_undo', 'img_undo_btn'].forEach((id) => {
        const b = document.getElementById(id);
        if (b)
            b.disabled = state.imgStudioUndoStack.length === 0;
    });
    ['img_canvas_redo', 'img_redo_btn'].forEach((id) => {
        const b = document.getElementById(id);
        if (b)
            b.disabled = state.imgStudioRedoStack.length === 0;
    });
    if (typeof imgStudioRefreshHistoryBrushSources === 'function')
        imgStudioRefreshHistoryBrushSources();
}
export function imgStudioPerformUndo() {
    if (state.imgStudioUndoStack.length === 0)
        return false;
    const cur = imgStudioCaptureCanvasSnapshot();
    if (cur) {
        state.imgStudioRedoStack.push(cur);
        imgStudioTrimUndoStack(state.imgStudioRedoStack);
    }
    const prev = state.imgStudioUndoStack.pop();
    imgStudioRestoreCanvasSnapshot(prev);
    imgStudioSyncUndoButtons();
    return true;
}
export function imgStudioPerformRedo() {
    if (state.imgStudioRedoStack.length === 0)
        return false;
    const cur = imgStudioCaptureCanvasSnapshot();
    if (cur) {
        state.imgStudioUndoStack.push(cur);
        imgStudioTrimUndoStack(state.imgStudioUndoStack);
    }
    const next = state.imgStudioRedoStack.pop();
    imgStudioRestoreCanvasSnapshot(next);
    imgStudioSyncUndoButtons();
    return true;
}
export function imgStudioPushUndo(opts) {
    const snap = imgStudioCaptureCanvasSnapshot();
    if (!snap)
        return;
    state.imgStudioRedoStack = [];
    state.imgStudioUndoStack.push(snap);
    imgStudioTrimUndoStack(state.imgStudioUndoStack);
    const fromAgent = !!(state.imgStudioAgentApplyingAction || (opts && (opts.fromAgent || opts.fromAiEdit)));
    if (!fromAgent)
        state.imgStudioUserEditedSinceAgent = true;
    imgStudioSyncUndoButtons();
}
export function imgStudioLoadDataUrlOntoCanvas(dataUrl, opts) {
    const canvas = document.getElementById('img_canvas');
    if (!canvas || !dataUrl) {
        if (opts && typeof opts.onError === 'function')
            opts.onError('canvas or image data unavailable');
        return;
    }
    const loadSeq = ++state.imgStudioCanvasLoadSeq;
    const im = new Image();
    im.onerror = () => {
        if (loadSeq !== state.imgStudioCanvasLoadSeq) {
            if (opts && typeof opts.onError === 'function')
                opts.onError('image load superseded');
            return;
        }
        imgStudioSetStatus('failed to load image onto canvas', undefined, true);
        if (opts && typeof opts.onError === 'function')
            opts.onError('failed to load image onto canvas');
    };
    im.onload = () => {
        if (loadSeq !== state.imgStudioCanvasLoadSeq) {
            if (opts && typeof opts.onError === 'function')
                opts.onError('image load superseded');
            return;
        }
        if (!(opts && opts.skipUndo))
            imgStudioPushUndo();
        const maxSide = 1536;
        let nw = im.naturalWidth || im.width || 512;
        let nh = im.naturalHeight || im.height || 512;
        if (Math.max(nw, nh) > maxSide) {
            const sc = maxSide / Math.max(nw, nh);
            nw = Math.max(64, Math.round(nw * sc));
            nh = Math.max(64, Math.round(nh * sc));
        }
        imgStudioResizeCanvasBuffers(nw, nh, opts && opts.cropRect ? opts.cropRect : null);
        if (opts && opts.exactDims === true) {
            const wEl = document.getElementById('img_width');
            const hEl = document.getElementById('img_height');
            if (wEl)
                wEl.value = String(nw);
            if (hEl)
                hEl.value = String(nh);
            if (typeof imgStudioSyncArPills === 'function')
                imgStudioSyncArPills();
        }
        else {
            const shouldSyncDims = (opts && opts.syncDims === true) || (!(opts && (opts.preserveAiEditChat || opts.preserveDims)) && !state.imgStudioUserEditedDims);
            if (shouldSyncDims && typeof imgStudioMatchCanvasSize === 'function') {
                imgStudioMatchCanvasSize({ silent: true, markEdited: false });
            }
        }
        if (state.imgStudioWorkflow === 'txt2img' && !state.imgStudioCanvasExpandedInTxt2Img) {
            state.imgStudioCanvasExpandedInTxt2Img = true;
            imgStudioSetWorkflow(state.imgStudioWorkflow);
        }
        // Capture transparent alpha map before white composite
        const probe = document.createElement('canvas');
        probe.width = nw;
        probe.height = nh;
        const pctx = probe.getContext('2d');
        if (pctx) {
            pctx.drawImage(im, 0, 0, nw, nh);
            const px = pctx.getImageData(0, 0, nw, nh).data;
            let hasAlpha = false;
            for (let i = 3; i < px.length; i += 4) {
                if (px[i] < 245) {
                    hasAlpha = true;
                    break;
                }
            }
            if (hasAlpha) {
                state.imgStudioSourceAlphaMask = new Uint8Array(nw * nh);
                state.imgStudioSourceAlphaW = nw;
                state.imgStudioSourceAlphaH = nh;
                for (let i = 0; i < nw * nh; i++) {
                    state.imgStudioSourceAlphaMask[i] = px[i * 4 + 3] < 245 ? 255 : 0;
                }
            }
            else {
                state.imgStudioSourceAlphaMask = null;
                state.imgStudioSourceAlphaW = 0;
                state.imgStudioSourceAlphaH = 0;
            }
        }
        const ctx = canvas.getContext('2d');
        if (ctx) {
            ctx.clearRect(0, 0, nw, nh);
            ctx.drawImage(im, 0, 0, nw, nh);
        }
        state.imgStudioOutpaintApplied = false;
        state.imgStudioAutoMaskApplied = false;
        state.imgStudioCanvasRev++;
        state.imgStudioMaskDirty = true;
        if (state.imgStudioMaskCtx) {
            if (!(opts && opts.preserveMask))
                state.imgStudioMaskCtx.clearRect(0, 0, nw, nh);
            imgStudioRenderMaskOverlay();
        }
        imgStudioUpdateCompareView();
        if (!(opts && opts.preserveAiEditChat)) {
            if (typeof imgStudioResetAiEditChat === 'function')
                imgStudioResetAiEditChat();
            if (typeof imgStudioAgentState === 'object' && imgStudioAgentState) {
                imgStudioAgentState.originalImageB64 = '';
                imgStudioAgentState.staged = [];
                const stagedList = document.getElementById('img_agent_staged_list');
                if (stagedList)
                    stagedList.innerHTML = '';
                if (typeof imgStudioAgentSyncBadge === 'function')
                    imgStudioAgentSyncBadge();
            }
        }
        if (opts && typeof opts.onLoaded === 'function')
            opts.onLoaded(nw, nh);
    };
    im.src = dataUrl;
}
