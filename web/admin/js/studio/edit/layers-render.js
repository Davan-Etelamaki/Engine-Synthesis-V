import { state } from '../../store/state.js';
import { imgStudioPushUndo, imgStudioTraceRoundedMaskRect } from '../core/canvas-tools.js';
import { imgStudioNormRefRegion, imgStudioRenderMaskOverlay } from '../core/controlnet.js';
import { imgStudioRenderSelectionOverlay, imgStudioSetStatus } from '../core/core.js';
import { imgStudioApplyChildAdjustmentsToCanvas, imgStudioCompositeLayersPreview, imgStudioHasActiveChildAdjs, imgStudioRenderLayersList } from '../pro/pro-helpers.js';

export const IMG_STUDIO_BLEND_MODES = {
    normal: 'source-over',
    dissolve: 'source-over',
    darken: 'darken',
    multiply: 'multiply',
    'color-burn': 'color-burn',
    'linear-burn': 'color-burn',
    'darker-color': 'darken',
    lighten: 'lighten',
    screen: 'screen',
    'color-dodge': 'color-dodge',
    'linear-dodge': 'lighter',
    'lighter-color': 'lighten',
    overlay: 'overlay',
    'soft-light': 'soft-light',
    'hard-light': 'hard-light',
    'vivid-light': 'hard-light',
    'linear-light': 'hard-light',
    'pin-light': 'overlay',
    'hard-mix': 'hard-light',
    difference: 'difference',
    exclusion: 'exclusion',
    subtract: 'difference',
    divide: 'color-dodge',
    hue: 'hue',
    saturation: 'saturation',
    color: 'color',
    luminosity: 'luminosity',
};
export const IMG_STUDIO_BLEND_KEYS = Object.keys(IMG_STUDIO_BLEND_MODES);
export function imgStudioCanvasBlendOp(raw) {
    const k = String(raw || 'normal').trim().toLowerCase().replace(/_/g, '-');
    return Object.prototype.hasOwnProperty.call(IMG_STUDIO_BLEND_MODES, k) ? IMG_STUDIO_BLEND_MODES[k] : 'source-over';
}
export function imgStudioNormBlendKey(raw) {
    const k = String(raw || 'normal').trim().toLowerCase().replace(/_/g, '-');
    return Object.prototype.hasOwnProperty.call(IMG_STUDIO_BLEND_MODES, k) ? k : 'normal';
}
export function imgStudioIsNonFullCrop(reg) {
    if (!reg)
        return false;
    const rw = reg.x2 - reg.x1;
    const rh = reg.y2 - reg.y1;
    if (!Number.isFinite(rw) || !Number.isFinite(rh) || rw <= 1e-4 || rh <= 1e-4)
        return false;
    return !(reg.x1 <= 1e-4 && reg.y1 <= 1e-4 && reg.x2 >= 1 - 1e-4 && reg.y2 >= 1 - 1e-4);
}
export function imgStudioRemapMaskShapesToCrop(shapes, srcReg) {
    if (!Array.isArray(shapes) || shapes.length === 0 || !imgStudioIsNonFullCrop(srcReg))
        return shapes;
    const rw = srcReg.x2 - srcReg.x1;
    const rh = srcReg.y2 - srcReg.y1;
    const mx = (v) => (Number(v) - srcReg.x1) / rw;
    const my = (v) => (Number(v) - srcReg.y1) / rh;
    return shapes.map((sh) => {
        if (!sh || typeof sh !== 'object')
            return sh;
        const t = String(sh.type || sh.shape || 'rect').trim().toLowerCase();
        const out = { ...sh };
        if (t === 'rect' || t === 'round_rect' || t === 'box') {
            if (sh.x1 !== undefined && sh.x2 !== undefined) {
                out.x1 = mx(sh.x1);
                out.y1 = my(sh.y1);
                out.x2 = mx(sh.x2);
                out.y2 = my(sh.y2);
            }
            else {
                if (sh.x !== undefined) out.x = mx(sh.x);
                if (sh.y !== undefined) out.y = my(sh.y);
                if (sh.w !== undefined) out.w = Number(sh.w) / rw;
                if (sh.width !== undefined) out.width = Number(sh.width) / rw;
                if (sh.h !== undefined) out.h = Number(sh.h) / rh;
                if (sh.height !== undefined) out.height = Number(sh.height) / rh;
            }
            const rawRad = sh.r !== undefined ? sh.r : sh.radius;
            if (rawRad !== undefined && Number.isFinite(Number(rawRad))) {
                out.radius = Number(rawRad) / Math.min(rw, rh);
                delete out.r;
            }
        }
        else if (t === 'ellipse' || t === 'circle') {
            if (sh.cx !== undefined || sh.cy !== undefined) {
                out.cx = mx(sh.cx !== undefined ? sh.cx : 0.5);
                out.cy = my(sh.cy !== undefined ? sh.cy : 0.5);
                const baseRx = sh.rx !== undefined ? Number(sh.rx) : Number(sh.r !== undefined ? sh.r : 0.25);
                const baseRy = sh.ry !== undefined ? Number(sh.ry) : Number(sh.r !== undefined ? sh.r : 0.25);
                out.rx = baseRx / rw;
                out.ry = baseRy / rh;
                delete out.r;
            }
            if (sh.x !== undefined) out.x = mx(sh.x);
            if (sh.y !== undefined) out.y = my(sh.y);
            if (sh.w !== undefined) out.w = Number(sh.w) / rw;
            if (sh.h !== undefined) out.h = Number(sh.h) / rh;
        }
        else if (t === 'polygon' || t === 'polyline' || t === 'poly') {
            if (Array.isArray(sh.points)) {
                out.points = sh.points.map((pt) => (Array.isArray(pt)
                    ? [mx(pt[0]), my(pt[1])]
                    : (pt && typeof pt === 'object' ? { ...pt, x: mx(pt.x), y: my(pt.y) } : pt)));
            }
        }
        else if (t === 'line') {
            out.x1 = mx(sh.x1);
            out.y1 = my(sh.y1);
            out.x2 = mx(sh.x2);
            out.y2 = my(sh.y2);
        }
        else if (t === 'path' && sh.d) {
            out._cropRegion = { x1: srcReg.x1, y1: srcReg.y1, x2: srcReg.x2, y2: srcReg.y2 };
        }
        return out;
    });
}
export function imgStudioTraceMaskShape(ctx, shape, w, h) {
    if (!ctx || !shape || typeof shape !== 'object' || w <= 0 || h <= 0)
        return false;
    const t = String(shape.type || shape.shape || 'rect').trim().toLowerCase();
    const num = (v, fb) => Number.isFinite(Number(v)) ? Number(v) : fb;
    if (t === 'rect' || t === 'round_rect') {
        let x1 = 0, y1 = 0, x2 = 1, y2 = 1;
        if (shape.x1 !== undefined && shape.x2 !== undefined) {
            x1 = num(shape.x1, 0);
            y1 = num(shape.y1, 0);
            x2 = num(shape.x2, 1);
            y2 = num(shape.y2, 1);
        }
        else {
            x1 = num(shape.x, 0);
            y1 = num(shape.y, 0);
            x2 = x1 + num(shape.w, num(shape.width, 1));
            y2 = y1 + num(shape.h, num(shape.height, 1));
        }
        const px = Math.min(x1, x2) * w;
        const py = Math.min(y1, y2) * h;
        const pw = Math.abs(x2 - x1) * w;
        const ph = Math.abs(y2 - y1) * h;
        if (pw <= 0.5 || ph <= 0.5)
            return false;
        if (t === 'round_rect') {
            const rawRad = shape.r !== undefined ? shape.r : shape.radius;
            const rad = Math.max(0, Math.min(Math.min(pw, ph) / 2, num(rawRad, 0.08) * Math.min(w, h)));
            imgStudioTraceRoundedMaskRect(ctx, px, py, pw, ph, rad);
        }
        else {
            ctx.beginPath();
            ctx.rect(px, py, pw, ph);
        }
        return true;
    }
    if (t === 'ellipse' || t === 'circle') {
        const cx = (shape.cx !== undefined ? num(shape.cx, 0.5) : (num(shape.x, 0) + num(shape.w, 1) / 2)) * w;
        const cy = (shape.cy !== undefined ? num(shape.cy, 0.5) : (num(shape.y, 0) + num(shape.h, 1) / 2)) * h;
        const rx = (shape.rx !== undefined ? num(shape.rx, num(shape.r, 0.25)) : (num(shape.w, 0.5) / 2)) * w;
        const ry = (shape.ry !== undefined ? num(shape.ry, num(shape.r, 0.25)) : (num(shape.h, 0.5) / 2)) * h;
        if (rx <= 0.5 || ry <= 0.5)
            return false;
        ctx.beginPath();
        if (typeof ctx.ellipse === 'function')
            ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
        else if (typeof ctx.arc === 'function')
            ctx.arc(cx, cy, Math.min(rx, ry), 0, Math.PI * 2);
        else
            ctx.rect(cx - rx, cy - ry, rx * 2, ry * 2);
        return true;
    }
    if (t === 'polygon' || t === 'polyline') {
        const pts = Array.isArray(shape.points) ? shape.points : [];
        if (pts.length < 2)
            return false;
        ctx.beginPath();
        pts.forEach((pt, idx) => {
            const px = (Array.isArray(pt) ? num(pt[0], 0) : num(pt && pt.x, 0)) * w;
            const py = (Array.isArray(pt) ? num(pt[1], 0) : num(pt && pt.y, 0)) * h;
            if (idx === 0)
                ctx.moveTo(px, py);
            else
                ctx.lineTo(px, py);
        });
        if (t === 'polygon')
            ctx.closePath();
        return true;
    }
    if (t === 'line') {
        ctx.beginPath();
        ctx.moveTo(num(shape.x1, 0) * w, num(shape.y1, 0) * h);
        ctx.lineTo(num(shape.x2, 1) * w, num(shape.y2, 1) * h);
        return true;
    }
    if (t === 'path' && shape.d && typeof Path2D !== 'undefined') {
        const p2d = new Path2D(String(shape.d));
        ctx.save();
        if (shape._cropRegion && imgStudioIsNonFullCrop(shape._cropRegion)) {
            const cr = shape._cropRegion;
            ctx.scale(w / (cr.x2 - cr.x1), h / (cr.y2 - cr.y1));
            ctx.translate(-cr.x1, -cr.y1);
        }
        else {
            ctx.scale(w, h);
        }
        if (shape.mode === 'stroke')
            ctx.stroke(p2d);
        else
            ctx.fill(p2d);
        ctx.restore();
        return 'drawn';
    }
    return false;
}
export function imgStudioApplyMaskShapesToMask(shapes, opts) {
    if (!Array.isArray(shapes) || shapes.length === 0)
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
    }
    if (!state.imgStudioMaskCtx)
        return 0;
    const o = opts && typeof opts === 'object' ? opts : {};
    const tmp = document.createElement('canvas');
    tmp.width = iw;
    tmp.height = ih;
    const tctx = tmp.getContext('2d');
    if (!tctx)
        return 0;
    const featherPx = Math.max(0, Math.min(64, Number.isFinite(Number(o.featherPx)) ? Number(o.featherPx) : 0));
    if (featherPx > 0 && !o.serverFeatherActive && typeof tctx.filter === 'string') {
        tctx.filter = 'blur(' + featherPx.toFixed(1) + 'px)';
    }
    tctx.fillStyle = '#ffffff';
    tctx.strokeStyle = '#ffffff';
    let count = 0;
    shapes.forEach((sh) => {
        const res = imgStudioTraceMaskShape(tctx, sh, iw, ih);
        if (res === true) {
            const mode = sh && sh.mode ? String(sh.mode).toLowerCase() : 'fill';
            if (mode === 'stroke' || (sh && String(sh.type || '').toLowerCase() === 'line')) {
                tctx.lineWidth = Math.max(1, Number(sh.stroke_width || 4));
                tctx.stroke();
            }
            else {
                tctx.fill();
            }
            count++;
        }
        else if (res === 'drawn') {
            count++;
        }
    });
    if (count === 0)
        return 0;
    if (!o.append) {
        state.imgStudioMaskCtx.clearRect(0, 0, iw, ih);
        state.imgStudioSelection = { active: false, coverage: 0, bbox: null, maskB64: '' };
        state.imgStudioPcSelImg = null;
        state.imgStudioPcSelImgSrc = '';
        state.imgStudioAutoSelectionApplied = false;
        if (typeof imgStudioRenderSelectionOverlay === 'function')
            imgStudioRenderSelectionOverlay();
    }
    state.imgStudioMaskCtx.save();
    if (o.invert) {
        state.imgStudioMaskCtx.fillStyle = '#ffffff';
        state.imgStudioMaskCtx.fillRect(0, 0, iw, ih);
        state.imgStudioMaskCtx.globalCompositeOperation = 'destination-out';
        state.imgStudioMaskCtx.drawImage(tmp, 0, 0);
    }
    else {
        state.imgStudioMaskCtx.globalCompositeOperation = 'source-over';
        state.imgStudioMaskCtx.drawImage(tmp, 0, 0);
    }
    state.imgStudioMaskCtx.restore();
    const baseMaskLayer = Array.isArray(state.imgStudioLayers) ? state.imgStudioLayers.find((l) => l && l.isBaseMask) : null;
    if (baseMaskLayer)
        baseMaskLayer.visible = true;
    state.imgStudioOutpaintApplied = false;
    state.imgStudioAutoMaskApplied = true;
    state.imgStudioMaskDirty = true;
    imgStudioRenderMaskOverlay();
    return count;
}
export function imgStudioReadLayerColorCfg(op) {
    if (!op || typeof op !== 'object')
        return {};
    if (op.adjust && typeof op.adjust === 'object')
        return op.adjust;
    if (op.adjustments && typeof op.adjustments === 'object')
        return op.adjustments;
    if (op.color && typeof op.color === 'object')
        return op.color;
    return op;
}
export function imgStudioBuildColorFilter(colorCfg) {
    if (!colorCfg || typeof colorCfg !== 'object')
        return 'none';
    const parts = [];
    const n = (v, fb) => Number.isFinite(Number(v)) ? Number(v) : fb;
    // Canonical signed -1..1 delta convention: 0 = neutral (100%), +0.25 = 125%, -0.30 = 70%.
    const br = n(colorCfg.brightness, 0);
    const co = n(colorCfg.contrast, 0);
    const sa = n(colorCfg.saturation !== undefined ? colorCfg.saturation : colorCfg.saturate, 0);
    const hu = n(colorCfg.hue_deg !== undefined ? colorCfg.hue_deg : colorCfg.hue, 0);
    const bl = n(colorCfg.blur_px !== undefined ? colorCfg.blur_px : colorCfg.blur, 0);
    const gs = n(colorCfg.grayscale, 0);
    const iv = n(colorCfg.invert_colors !== undefined ? colorCfg.invert_colors : colorCfg.invert, 0);
    const toPct = (delta) => Math.max(0, Math.min(300, Math.round((1 + delta) * 100)));
    if (Math.abs(br) > 0.001)
        parts.push('brightness(' + toPct(br) + '%)');
    if (Math.abs(co) > 0.001)
        parts.push('contrast(' + toPct(co) + '%)');
    if (Math.abs(sa) > 0.001)
        parts.push('saturate(' + toPct(sa) + '%)');
    if (Math.abs(hu) > 0.01)
        parts.push('hue-rotate(' + hu.toFixed(1) + 'deg)');
    if (bl > 0.01)
        parts.push('blur(' + Math.min(64, bl).toFixed(1) + 'px)');
    if (gs > 0.001)
        parts.push('grayscale(' + Math.max(0, Math.min(1, gs)).toFixed(3) + ')');
    if (iv > 0.001)
        parts.push('invert(' + Math.max(0, Math.min(1, iv)).toFixed(3) + ')');
    return parts.length > 0 ? parts.join(' ') : 'none';
}
export function imgStudioAutoCutoutBgCanvas(ctx, w, h, tolerance) {
    if (!ctx || typeof ctx.getImageData !== 'function' || typeof ctx.putImageData !== 'function' || w <= 0 || h <= 0)
        return false;
    const tol = Number.isFinite(Number(tolerance)) && Number(tolerance) > 0 ? Number(tolerance) : 38;
    const ramp = 14;
    const outer = tol + ramp;
    const img = ctx.getImageData(0, 0, w, h);
    if (!img || !img.data || img.data.length < w * h * 4)
        return false;
    const d = img.data;
    const rs = [];
    const gs = [];
    const bs = [];
    const addSample = (x, y) => {
        const idx = (y * w + x) * 4;
        if (d[idx + 3] < 16)
            return;
        rs.push(d[idx]);
        gs.push(d[idx + 1]);
        bs.push(d[idx + 2]);
    };
    const stepX = Math.max(1, Math.floor(w / 16));
    const stepY = Math.max(1, Math.floor(h / 16));
    addSample(0, 0);
    addSample(w - 1, 0);
    addSample(0, h - 1);
    addSample(w - 1, h - 1);
    for (let x = 0; x < w; x += stepX) {
        addSample(x, 0);
        addSample(x, h - 1);
    }
    for (let y = 0; y < h; y += stepY) {
        addSample(0, y);
        addSample(w - 1, y);
    }
    if (rs.length === 0)
        return false;
    const med = (arr) => {
        const s = arr.slice().sort((a, b) => a - b);
        return s[Math.floor(s.length / 2)];
    };
    const bgR = med(rs);
    const bgG = med(gs);
    const bgB = med(bs);
    const total = w * h;
    const visited = new Uint8Array(total);
    const queue = new Int32Array(total);
    let qHead = 0;
    let qTail = 0;
    const distAt = (p) => {
        const idx = p * 4;
        const dr = d[idx] - bgR;
        const dg = d[idx + 1] - bgG;
        const db = d[idx + 2] - bgB;
        return Math.sqrt(dr * dr + dg * dg + db * db);
    };
    const trySeed = (x, y) => {
        const p = y * w + x;
        if (visited[p])
            return;
        visited[p] = 1;
        const idx = p * 4;
        if (d[idx + 3] === 0) {
            queue[qTail++] = p;
            return;
        }
        const dist = distAt(p);
        if (dist <= tol) {
            d[idx + 3] = 0;
            queue[qTail++] = p;
        }
        else if (dist < outer) {
            d[idx + 3] = Math.min(d[idx + 3], Math.round(d[idx + 3] * ((dist - tol) / ramp)));
        }
    };
    for (let x = 0; x < w; x++) {
        trySeed(x, 0);
        if (h > 1)
            trySeed(x, h - 1);
    }
    for (let y = 1; y < h - 1; y++) {
        trySeed(0, y);
        if (w > 1)
            trySeed(w - 1, y);
    }
    while (qHead < qTail) {
        const p = queue[qHead++];
        const x = p % w;
        const y = (p - x) / w;
        if (x > 0) trySeed(x - 1, y);
        if (x + 1 < w) trySeed(x + 1, y);
        if (y > 0) trySeed(x, y - 1);
        if (y + 1 < h) trySeed(x, y + 1);
    }
    ctx.putImageData(img, 0, 0);
    return true;
}
export function imgStudioApplyExposureGamma(ctx, w, h, exposure, gamma) {
    const exp = Number.isFinite(Number(exposure)) ? Number(exposure) : 0;
    const gam = Number.isFinite(Number(gamma)) && Number(gamma) > 0.01 ? Number(gamma) : 1;
    if (Math.abs(exp) <= 0.001 && Math.abs(gam - 1) <= 0.001)
        return;
    if (!ctx || typeof ctx.getImageData !== 'function' || typeof ctx.putImageData !== 'function' || w <= 0 || h <= 0)
        return;
    const img = ctx.getImageData(0, 0, w, h);
    if (!img || !img.data)
        return;
    const d = img.data;
    const expMul = Math.pow(2, exp);
    const invGam = 1 / gam;
    for (let i = 0; i < d.length; i += 4) {
        if (d[i + 3] === 0)
            continue;
        for (let c = 0; c < 3; c++) {
            let v = (d[i + c] / 255) * expMul;
            if (v <= 0)
                v = 0;
            else if (v >= 1)
                v = 1;
            if (Math.abs(invGam - 1) > 0.001)
                v = Math.pow(v, invGam);
            d[i + c] = Math.max(0, Math.min(255, Math.round(v * 255)));
        }
    }
    ctx.putImageData(img, 0, 0);
}
export function imgStudioApplyMaskToLayerCanvas(layerCtx, w, h, maskShapes, maskFeather, maskInvert, cutoutBg) {
    if (!layerCtx || w <= 0 || h <= 0 || !Array.isArray(maskShapes) || maskShapes.length === 0)
        return false;
    const mCanvas = document.createElement('canvas');
    mCanvas.width = w;
    mCanvas.height = h;
    const mctx = mCanvas.getContext('2d');
    if (!mctx)
        return false;
    const feather = Math.max(0, Math.min(64, Number.isFinite(Number(maskFeather)) ? Number(maskFeather) : 0));
    if (feather > 0 && typeof mctx.filter === 'string')
        mctx.filter = 'blur(' + feather.toFixed(1) + 'px)';
    mctx.fillStyle = '#ffffff';
    mctx.strokeStyle = '#ffffff';
    let drawn = 0;
    maskShapes.forEach((sh) => {
        const res = imgStudioTraceMaskShape(mctx, sh, w, h);
        if (res === true) {
            if (sh && (String(sh.mode || '').toLowerCase() === 'stroke' || String(sh.type || '').toLowerCase() === 'line')) {
                mctx.lineWidth = Math.max(1, Number(sh.stroke_width || 4));
                mctx.stroke();
            }
            else {
                mctx.fill();
            }
            drawn++;
        }
        else if (res === 'drawn') {
            drawn++;
        }
    });
    if (drawn === 0)
        return false;
    layerCtx.save();
    layerCtx.globalCompositeOperation = maskInvert ? 'destination-out' : 'destination-in';
    layerCtx.drawImage(mCanvas, 0, 0);
    if (cutoutBg && typeof cutoutBg === 'string' && cutoutBg !== 'transparent') {
        layerCtx.globalCompositeOperation = 'destination-over';
        layerCtx.fillStyle = cutoutBg;
        layerCtx.fillRect(0, 0, w, h);
    }
    layerCtx.restore();
    return true;
}
export function imgStudioSummarizeLayerOp(op) {
    const o = op && typeof op === 'object' ? op : {};
    const t = o.transform && typeof o.transform === 'object' ? o.transform : o;
    const c = imgStudioReadLayerColorCfg(o);
    const maskShapes = Array.isArray(o.mask_shapes) ? o.mask_shapes : [];
    const maskParts = [];
    if (o.cutout_bg === true)
        maskParts.push('cutout');
    if (maskShapes.length > 0)
        maskParts.push(maskShapes.length + ' shape' + (maskShapes.length > 1 ? 's' : ''));
    if (o.mask_invert)
        maskParts.push('inv');
    const tfParts = [];
    if (Number(t.rotate_deg))
        tfParts.push('rot ' + Math.round(Number(t.rotate_deg)) + '°');
    if (Number(t.skew_x_deg) || Number(t.skew_y_deg))
        tfParts.push('skew');
    if (t.flip_h)
        tfParts.push('flipH');
    if (t.flip_v)
        tfParts.push('flipV');
    if ((t.scale_x !== undefined && Math.abs(Number(t.scale_x) - 1) > 0.01) || (t.scale_y !== undefined && Math.abs(Number(t.scale_y) - 1) > 0.01))
        tfParts.push('scale');
    const colorParts = [];
    if (Number(c.exposure))
        colorParts.push('exp ' + (Number(c.exposure) > 0 ? '+' : '') + Number(c.exposure).toFixed(1));
    if (c.gamma !== undefined && Math.abs(Number(c.gamma) - 1) > 0.01)
        colorParts.push('gam ' + Number(c.gamma).toFixed(2));
    if (Number(c.hue_deg !== undefined ? c.hue_deg : c.hue))
        colorParts.push('hue ' + Math.round(Number(c.hue_deg !== undefined ? c.hue_deg : c.hue)) + '°');
    if (c.brightness !== undefined && Math.abs(Number(c.brightness)) > 0.01)
        colorParts.push('br ' + (Number(c.brightness) > 0 ? '+' : '') + Number(c.brightness).toFixed(2));
    if (c.contrast !== undefined && Math.abs(Number(c.contrast)) > 0.01)
        colorParts.push('co ' + (Number(c.contrast) > 0 ? '+' : '') + Number(c.contrast).toFixed(2));
    if ((c.saturation !== undefined ? Number(c.saturation) : (c.saturate !== undefined ? Number(c.saturate) : 0)) && Math.abs(Number(c.saturation !== undefined ? c.saturation : c.saturate)) > 0.01) {
        const sv = Number(c.saturation !== undefined ? c.saturation : c.saturate);
        colorParts.push('sat ' + (sv > 0 ? '+' : '') + sv.toFixed(2));
    }
    const blv = Number(c.blur_px !== undefined ? c.blur_px : (c.blur || 0));
    if (blv > 0.01)
        colorParts.push('blur ' + blv.toFixed(1) + 'px');
    const gsv = Number(c.grayscale || 0);
    if (gsv > 0.01)
        colorParts.push('gray ' + Math.round(Math.min(1, gsv) * 100) + '%');
    const ivv = Number(c.invert_colors !== undefined ? c.invert_colors : (c.invert || 0));
    if (ivv > 0.01)
        colorParts.push('inv ' + Math.round(Math.min(1, ivv) * 100) + '%');
    return {
        maskSummary: maskParts.join(' '),
        transformSummary: tfParts.join(' '),
        colorSummary: colorParts.join(' '),
    };
}
export function imgStudioRenderLayerOpToCtx(outCtx, op, bw, bh, srcImOrCanvas, safeSvgImg) {
    if (!outCtx || !op || typeof op !== 'object' || bw <= 0 || bh <= 0)
        return null;
    const kind = String(op.kind || (op.ref ? 'ref' : 'vector')).trim().toLowerCase();
    const opacity = Math.max(0, Math.min(1, Number.isFinite(Number(op.opacity)) ? Number(op.opacity) : 1.0));
    const blendKey = imgStudioNormBlendKey(op.blend_mode || op.blend || 'normal');
    const blendOp = imgStudioCanvasBlendOp(blendKey);
    const dstReg = imgStudioNormRefRegion(op.dst_region) || { x1: 0, y1: 0, x2: 1, y2: 1 };
    const dx = Math.max(0, Math.round(dstReg.x1 * bw));
    const dy = Math.max(0, Math.round(dstReg.y1 * bh));
    const dw = Math.max(1, Math.min(bw - dx, Math.round((dstReg.x2 - dstReg.x1) * bw)));
    const dh = Math.max(1, Math.min(bh - dy, Math.round((dstReg.y2 - dstReg.y1) * bh)));
    const tf = op.transform && typeof op.transform === 'object' ? op.transform : op;
    const col = imgStudioReadLayerColorCfg(op);
    const colorFilter = imgStudioBuildColorFilter(col);
    const exposure = Number.isFinite(Number(col.exposure)) ? Number(col.exposure) : 0;
    const gamma = Number.isFinite(Number(col.gamma)) && Number(col.gamma) > 0.01 ? Number(col.gamma) : 1;
    const maskShapes = Array.isArray(op.mask_shapes) ? op.mask_shapes : [];
    const maskFeather = Number.isFinite(Number(op.mask_feather)) ? Number(op.mask_feather) : 0;
    const maskInvert = !!op.mask_invert;
    const layerCanvas = document.createElement('canvas');
    layerCanvas.width = bw;
    layerCanvas.height = bh;
    const lctx = layerCanvas.getContext('2d');
    if (!lctx)
        return null;
    if (kind === 'adjustment') {
        const snap = document.createElement('canvas');
        snap.width = bw;
        snap.height = bh;
        const sctx = snap.getContext('2d');
        if (!sctx)
            return null;
        if (colorFilter !== 'none' && typeof sctx.filter === 'string')
            sctx.filter = colorFilter;
        sctx.drawImage(outCtx.canvas || srcImOrCanvas, 0, 0, bw, bh);
        if (typeof sctx.filter === 'string')
            sctx.filter = 'none';
        imgStudioApplyExposureGamma(sctx, bw, bh, exposure, gamma);
        if (maskShapes.length > 0) {
            imgStudioApplyMaskToLayerCanvas(sctx, bw, bh, maskShapes, maskFeather, maskInvert, null);
            lctx.drawImage(snap, 0, 0, bw, bh);
        }
        else {
            lctx.drawImage(snap, dx, dy, dw, dh, dx, dy, dw, dh);
        }
        outCtx.save();
        outCtx.globalAlpha = opacity;
        outCtx.globalCompositeOperation = blendOp;
        outCtx.drawImage(layerCanvas, 0, 0, bw, bh);
        outCtx.restore();
        return layerCanvas;
    }
    const content = document.createElement('canvas');
    content.width = dw;
    content.height = dh;
    const cctx = content.getContext('2d');
    if (!cctx)
        return null;
    if (colorFilter !== 'none' && typeof cctx.filter === 'string')
        cctx.filter = colorFilter;
    if ((kind === 'ref' || kind === 'image') && srcImOrCanvas) {
        const sw = srcImOrCanvas.naturalWidth || srcImOrCanvas.width || dw;
        const sh = srcImOrCanvas.naturalHeight || srcImOrCanvas.height || dh;
        const fitScale = Math.min(dw / Math.max(1, sw), dh / Math.max(1, sh));
        const rw = Math.max(1, Math.min(dw, Math.round(sw * fitScale)));
        const rh = Math.max(1, Math.min(dh, Math.round(sh * fitScale)));
        const rx = Math.round((dw - rw) / 2);
        const ry = Math.round((dh - rh) / 2);
        cctx.drawImage(srcImOrCanvas, rx, ry, rw, rh);
        if (typeof cctx.filter === 'string')
            cctx.filter = 'none';
        imgStudioApplyExposureGamma(cctx, dw, dh, exposure, gamma);
        if (maskShapes.length > 0) {
            imgStudioApplyMaskToLayerCanvas(cctx, dw, dh, maskShapes, maskFeather, maskInvert, typeof op.cutout_bg === 'string' ? op.cutout_bg : null);
        }
        else if (op.cutout_bg === true) {
            imgStudioAutoCutoutBgCanvas(cctx, dw, dh, op.cutout_tolerance);
        }
        else {
            const feather = Math.max(0, Math.min(64, Number.isFinite(Number(op.feather)) ? Math.round(Number(op.feather)) : 16));
            if (feather > 0) {
                const touchL = dstReg.x1 <= 0.001 && rx <= 1;
                const touchT = dstReg.y1 <= 0.001 && ry <= 1;
                const touchR = dstReg.x2 >= 0.999 && (rx + rw) >= (dw - 1);
                const touchB = dstReg.y2 >= 0.999 && (ry + rh) >= (dh - 1);
                const mask = document.createElement('canvas');
                mask.width = dw;
                mask.height = dh;
                const mctx = mask.getContext('2d');
                if (mctx) {
                    const steps = 4;
                    const rad = Math.min(rw, rh) * 0.16;
                    const edgeBleed = Math.ceil(rad + feather + 2);
                    mctx.fillStyle = '#ffffff';
                    for (let s = 0; s < steps; s++) {
                        const inset = (feather * s) / steps;
                        const mx = rx + (touchL ? -edgeBleed : inset);
                        const my = ry + (touchT ? -edgeBleed : inset);
                        const mw = rw + (touchL ? edgeBleed : -inset) + (touchR ? edgeBleed : -inset);
                        const mh = rh + (touchT ? edgeBleed : -inset) + (touchB ? edgeBleed : -inset);
                        if (mw <= 1 || mh <= 1)
                            break;
                        mctx.globalAlpha = (s + 1) / steps;
                        imgStudioTraceRoundedMaskRect(mctx, mx, my, mw, mh, Math.max(0, rad - inset * 0.5));
                        mctx.fill();
                    }
                    cctx.globalCompositeOperation = 'destination-in';
                    cctx.drawImage(mask, 0, 0, dw, dh);
                    cctx.globalCompositeOperation = 'source-over';
                }
            }
        }
    }
    else if ((kind === 'vector' || kind === 'text') && Array.isArray(op.shapes)) {
        op.shapes.forEach((sh) => {
            if (!sh || typeof sh !== 'object')
                return;
            const st = String(sh.type || sh.shape || 'rect').trim().toLowerCase();
            cctx.save();
            if (sh.opacity !== undefined && Number.isFinite(Number(sh.opacity)))
                cctx.globalAlpha = Math.max(0, Math.min(1, Number(sh.opacity)));
            if (st === 'text') {
                const fs = Math.max(6, Math.min(256, Number(sh.font_size || 28)));
                const ff = String(sh.font_family || 'sans-serif');
                cctx.font = fs + 'px ' + ff;
                cctx.fillStyle = String(sh.fill || '#ffffff');
                cctx.textBaseline = 'top';
                const rawX = sh.x1 !== undefined ? sh.x1 : sh.x;
                const rawY = sh.y1 !== undefined ? sh.y1 : sh.y;
                const tx = (Number.isFinite(Number(rawX)) ? Number(rawX) : 0.1) * dw;
                const ty = (Number.isFinite(Number(rawY)) ? Number(rawY) : 0.1) * dh;
                cctx.fillText(String(sh.text || ''), tx, ty);
                if (sh.stroke) {
                    cctx.strokeStyle = String(sh.stroke);
                    cctx.lineWidth = Math.max(0.5, Number(sh.stroke_width || 1));
                    cctx.strokeText(String(sh.text || ''), tx, ty);
                }
            }
            else {
                const traced = imgStudioTraceMaskShape(cctx, sh, dw, dh);
                if (traced === true) {
                    if (sh.fill && st !== 'line' && st !== 'polyline') {
                        cctx.fillStyle = String(sh.fill);
                        cctx.fill();
                    }
                    if (sh.stroke || st === 'line' || st === 'polyline') {
                        cctx.strokeStyle = String(sh.stroke || sh.fill || '#ffffff');
                        cctx.lineWidth = Math.max(0.5, Number(sh.stroke_width || 2));
                        cctx.stroke();
                    }
                }
            }
            cctx.restore();
        });
        if (maskShapes.length > 0)
            imgStudioApplyMaskToLayerCanvas(cctx, dw, dh, maskShapes, maskFeather, maskInvert, null);
    }
    else if (kind === 'svg' && safeSvgImg) {
        const sw = safeSvgImg.naturalWidth || safeSvgImg.width || dw;
        const sh = safeSvgImg.naturalHeight || safeSvgImg.height || dh;
        const fitScale = Math.min(dw / Math.max(1, sw), dh / Math.max(1, sh));
        const rw = Math.max(1, Math.min(dw, Math.round(sw * fitScale)));
        const rh = Math.max(1, Math.min(dh, Math.round(sh * fitScale)));
        cctx.drawImage(safeSvgImg, Math.round((dw - rw) / 2), Math.round((dh - rh) / 2), rw, rh);
        if (maskShapes.length > 0)
            imgStudioApplyMaskToLayerCanvas(cctx, dw, dh, maskShapes, maskFeather, maskInvert, null);
    }
    else {
        return null;
    }
    const ax = Number.isFinite(Number(tf.anchor_x)) ? Number(tf.anchor_x) : 0.5;
    const ay = Number.isFinite(Number(tf.anchor_y)) ? Number(tf.anchor_y) : 0.5;
    const ox = Number.isFinite(Number(tf.offset_x)) ? Number(tf.offset_x) : 0;
    const oy = Number.isFinite(Number(tf.offset_y)) ? Number(tf.offset_y) : 0;
    const rotRad = (Number.isFinite(Number(tf.rotate_deg)) ? Number(tf.rotate_deg) : 0) * (Math.PI / 180);
    const skewX = Math.tan((Number.isFinite(Number(tf.skew_x_deg)) ? Number(tf.skew_x_deg) : 0) * (Math.PI / 180));
    const skewY = Math.tan((Number.isFinite(Number(tf.skew_y_deg)) ? Number(tf.skew_y_deg) : 0) * (Math.PI / 180));
    const sx = (tf.flip_h ? -1 : 1) * (Number.isFinite(Number(tf.scale_x)) && Number(tf.scale_x) !== 0 ? Number(tf.scale_x) : 1);
    const sy = (tf.flip_v ? -1 : 1) * (Number.isFinite(Number(tf.scale_y)) && Number(tf.scale_y) !== 0 ? Number(tf.scale_y) : 1);
    const px = dx + dw * ax;
    const py = dy + dh * ay;
    lctx.save();
    lctx.translate(px + ox * bw, py + oy * bh);
    if (Math.abs(rotRad) > 1e-6)
        lctx.rotate(rotRad);
    if (Math.abs(skewX) > 1e-6 || Math.abs(skewY) > 1e-6)
        lctx.transform(1, skewY, skewX, 1, 0, 0);
    if (sx !== 1 || sy !== 1)
        lctx.scale(sx, sy);
    lctx.drawImage(content, -dw * ax, -dh * ay, dw, dh);
    lctx.restore();
    outCtx.save();
    outCtx.globalAlpha = opacity;
    outCtx.globalCompositeOperation = blendOp;
    outCtx.drawImage(layerCanvas, 0, 0, bw, bh);
    outCtx.restore();
    return layerCanvas;
}
export function imgStudioDrawStackToCtx(ctx, baseCanvas, w, h) {
    if (!ctx || !baseCanvas || w <= 0 || h <= 0)
        return;
    ctx.clearRect(0, 0, w, h);
    let prevAlphaSrc = null;
    state.imgStudioLayers.forEach((l) => {
        if (!l || !l.visible || l.type === 'mask')
            return;
        if (l.type === 'adjustment') {
            imgStudioRenderLayerOpToCtx(ctx, l.layerOp || { kind: 'adjustment', opacity: l.opacity, blend_mode: l.blend }, w, h, ctx.canvas, null);
            return;
        }
        const rawSrc = l.isBase ? baseCanvas : l.canvas;
        if (!rawSrc)
            return;
        const src = imgStudioHasActiveChildAdjs(l)
            ? imgStudioApplyChildAdjustmentsToCanvas(rawSrc, w, h, l.adjustments)
            : rawSrc;
        const opCfg = l.layerOp;
        const cCfg = imgStudioReadLayerColorCfg(opCfg);
        const hasLiveTf = opCfg && (Number(opCfg.rotate_deg) || Number(opCfg.skew_x_deg) || Number(opCfg.skew_y_deg) || opCfg.flip_h || opCfg.flip_v
            || (opCfg.scale_x !== undefined && Math.abs(Number(opCfg.scale_x) - 1) > 0.005)
            || (opCfg.scale_y !== undefined && Math.abs(Number(opCfg.scale_y) - 1) > 0.005)
            || Number(cCfg.brightness || 0)
            || Number(cCfg.contrast || 0)
            || Number(cCfg.saturation !== undefined ? cCfg.saturation : (cCfg.saturate || 0))
            || Number(cCfg.hue_deg !== undefined ? cCfg.hue_deg : (cCfg.hue || 0))
            || Number(cCfg.exposure || 0)
            || Number(cCfg.blur_px !== undefined ? cCfg.blur_px : (cCfg.blur || 0))
            || Number(cCfg.grayscale || 0)
            || Number(cCfg.invert_colors !== undefined ? cCfg.invert_colors : (cCfg.invert || 0))
            || (cCfg.gamma !== undefined && Math.abs(Number(cCfg.gamma) - 1) > 0.005));
        const useClip = !!(l.clip && prevAlphaSrc);
        const hasLayerMask = !!(l.maskCanvas && l.maskCanvas.width > 0 && l.maskCanvas.height > 0);
        if (useClip || hasLayerMask) {
            const clipScratch = document.createElement('canvas');
            clipScratch.width = w;
            clipScratch.height = h;
            const cctx = clipScratch.getContext('2d');
            if (cctx) {
                if (hasLiveTf) {
                    const liveOp = {
                        ...opCfg,
                        kind: 'ref',
                        dst_region: { x1: 0, y1: 0, x2: 1, y2: 1 },
                        mask_shapes: [],
                        feather: 0,
                        opacity: 1,
                        blend_mode: 'normal',
                    };
                    imgStudioRenderLayerOpToCtx(cctx, liveOp, w, h, src, null);
                }
                else {
                    cctx.drawImage(src, 0, 0, w, h);
                }
                if (hasLayerMask) {
                    cctx.globalCompositeOperation = 'destination-in';
                    cctx.drawImage(l.maskCanvas, 0, 0, w, h);
                }
                if (useClip) {
                    cctx.globalCompositeOperation = 'destination-in';
                    cctx.drawImage(prevAlphaSrc, 0, 0, w, h);
                }
                ctx.save();
                ctx.globalAlpha = Math.max(0, Math.min(1, l.opacity));
                ctx.globalCompositeOperation = imgStudioCanvasBlendOp(l.blend);
                ctx.drawImage(clipScratch, 0, 0, w, h);
                ctx.restore();
                if (!useClip)
                    prevAlphaSrc = clipScratch;
                return;
            }
        }
        if (hasLiveTf) {
            const liveOp = {
                ...opCfg,
                kind: 'ref',
                dst_region: { x1: 0, y1: 0, x2: 1, y2: 1 },
                mask_shapes: [],
                feather: 0,
                opacity: l.opacity,
                blend_mode: l.blend,
            };
            const rendered = imgStudioRenderLayerOpToCtx(ctx, liveOp, w, h, src, null);
            prevAlphaSrc = rendered || src;
            return;
        }
        ctx.save();
        ctx.globalAlpha = Math.max(0, Math.min(1, l.opacity));
        ctx.globalCompositeOperation = imgStudioCanvasBlendOp(l.blend);
        ctx.drawImage(src, 0, 0, w, h);
        ctx.restore();
        prevAlphaSrc = src;
    });
}
export function imgStudioFlattenLayersToCanvas() {
    const base = document.getElementById('img_canvas');
    if (!base)
        return false;
    const flat = document.createElement('canvas');
    flat.width = base.width;
    flat.height = base.height;
    const fctx = flat.getContext('2d');
    if (!fctx)
        return false;
    imgStudioPushUndo();
    imgStudioDrawStackToCtx(fctx, base, base.width, base.height);
    const bctx = base.getContext('2d');
    if (!bctx)
        return false;
    bctx.clearRect(0, 0, base.width, base.height);
    bctx.drawImage(flat, 0, 0);
    const baseLayer = state.imgStudioLayers.find((l) => l && l.isBase)
        || { id: 'layer_base', name: 'Background', type: 'raster', visible: true, opacity: 1.0, blend: 'normal', isBase: true, isBaseMask: false, canvas: null };
    baseLayer.visible = true;
    baseLayer.opacity = 1.0;
    baseLayer.blend = 'normal';
    const maskLayer = state.imgStudioLayers.find((l) => l && l.isBaseMask)
        || { id: 'layer_mask', name: 'Inpaint Mask', type: 'mask', visible: true, opacity: 1.0, blend: 'normal', isBase: false, isBaseMask: true, canvas: null };
    state.imgStudioLayers = [baseLayer, maskLayer];
    state.imgStudioActiveLayerId = baseLayer.id;
    state.imgStudioCanvasRev++;
    imgStudioCompositeLayersPreview();
    imgStudioRenderLayersList();
    imgStudioRenderMaskOverlay();
    imgStudioSetStatus('flattened layers onto base canvas', undefined, false);
    return true;
}
export function imgStudioEnsureLayerShortIds() {
    if (!Array.isArray(state.imgStudioLayers))
        return;
    const used = new Set();
    let maxIdx = -1;
    state.imgStudioLayers.forEach((l) => {
        if (!l)
            return;
        if (typeof l.shortId === 'string' && /^L\d+$/.test(l.shortId) && !used.has(l.shortId)) {
            used.add(l.shortId);
            maxIdx = Math.max(maxIdx, parseInt(l.shortId.slice(1), 10));
        }
        else {
            l.shortId = '';
        }
    });
    if (state.imgStudioNextShortLayerId <= maxIdx)
        state.imgStudioNextShortLayerId = maxIdx + 1;
    state.imgStudioLayers.forEach((l) => {
        if (!l || l.shortId)
            return;
        while (used.has('L' + state.imgStudioNextShortLayerId))
            state.imgStudioNextShortLayerId++;
        l.shortId = 'L' + (state.imgStudioNextShortLayerId++);
        used.add(l.shortId);
    });
}
export function imgStudioResolveLayerByIdOrName(ref, lastLayerId) {
    imgStudioEnsureLayerShortIds();
    if (!Array.isArray(state.imgStudioLayers))
        return null;
    const raw = String(ref || '').trim();
    if (!raw)
        return null;
    const resolved = raw === '$last' ? String(lastLayerId || '').trim() : raw;
    if (!resolved)
        return null;
    const exactIdMatch = state.imgStudioLayers.find((l) => l && (l.id === resolved || l.shortId === resolved || l.agentLayerId === resolved));
    if (exactIdMatch)
        return exactIdMatch;
    const resLow = resolved.toLowerCase();
    if (resLow === 'l0' || resLow === 'base' || resLow === 'original' || resLow === 'layer_base') {
        return state.imgStudioLayers.find((l) => l && (l.isBase || l.id === 'layer_base')) || state.imgStudioLayers[0] || null;
    }
    const ciIdMatch = state.imgStudioLayers.find((l) => l && ((l.id && String(l.id).toLowerCase() === resLow) || (l.shortId && String(l.shortId).toLowerCase() === resLow) || (l.agentLayerId && String(l.agentLayerId).toLowerCase() === resLow)));
    if (ciIdMatch)
        return ciIdMatch;
    const nameMatches = state.imgStudioLayers.filter((l) => l && l.name !== undefined && l.name !== null && String(l.name).trim().toLowerCase() === resLow);
    if (nameMatches.length === 1)
        return nameMatches[0];
    return null;
}
export function imgStudioFindLayerById(idOrShort, lastLayerId) {
    imgStudioEnsureLayerShortIds();
    if (!Array.isArray(state.imgStudioLayers))
        return null;
    const raw = String(idOrShort || '').trim();
    if (!raw)
        return null;
    const resolved = raw === '$last' ? String(lastLayerId || '').trim() : raw;
    if (!resolved)
        return null;
    const resLow = resolved.toLowerCase();
    if (resLow === 'l0' || resLow === 'base' || resLow === 'original' || resLow === 'layer_base') {
        return state.imgStudioLayers.find((l) => l && (l.isBase || l.id === 'layer_base')) || state.imgStudioLayers[0] || null;
    }
    return state.imgStudioLayers.find((l) => l && ((l.shortId && String(l.shortId).toLowerCase() === resLow) || (l.id && String(l.id).toLowerCase() === resLow) || (l.agentLayerId && String(l.agentLayerId).toLowerCase() === resLow))) || null;
}
export function imgStudioBuildLayerStackSummary(turn) {
    imgStudioEnsureLayerShortIds();
    const canvas = document.getElementById('img_canvas');
    const w = (canvas && canvas.width > 0) ? canvas.width : 0;
    const h = (canvas && canvas.height > 0) ? canvas.height : 0;
    const sel = state.imgStudioSelection || { active: false, coverage: 0, bbox: null };
    let normSelBbox = null;
    if (Array.isArray(sel.bbox) && sel.bbox.length >= 4) {
        const bx = Number(sel.bbox[0]);
        const by = Number(sel.bbox[1]);
        const bwOrX2 = Number(sel.bbox[2]);
        const bhOrY2 = Number(sel.bbox[3]);
        if (Number.isFinite(bx) && Number.isFinite(by) && Number.isFinite(bwOrX2) && Number.isFinite(bhOrY2)) {
            if (w > 0 && h > 0 && (bx > 1 || by > 1 || bwOrX2 > 1 || bhOrY2 > 1)) {
                const clamp01 = (v) => Math.max(0, Math.min(1, v));
                normSelBbox = [
                    Number(clamp01(bx / w).toFixed(4)),
                    Number(clamp01(by / h).toFixed(4)),
                    Number(clamp01((bx + bwOrX2) / w).toFixed(4)),
                    Number(clamp01((by + bhOrY2) / h).toFixed(4)),
                ];
            }
            else {
                normSelBbox = [bx, by, bwOrX2, bhOrY2];
            }
        }
    }
    return {
        canvas: { w: w, h: h, turn: Number.isFinite(Number(turn)) ? Math.round(Number(turn)) : 0 },
        selection: {
            active: !!sel.active,
            coverage: Number.isFinite(Number(sel.coverage)) ? Number(Number(sel.coverage).toFixed(4)) : 0,
            bbox: normSelBbox,
        },
        layers: state.imgStudioLayers.map((l) => ({
            id: l.shortId || l.id,
            kind: l.kind || l.type || 'raster',
            name: String(l.name || ''),
            vis: l.visible !== false,
            opac: Number.isFinite(Number(l.opacity)) ? Number(Number(l.opacity).toFixed(3)) : 1,
            blend: imgStudioNormBlendKey(l.blend),
            clip: !!l.clip,
            mask: !!(l.isBaseMask || l.maskSummary || (l.layerOp && Array.isArray(l.layerOp.mask_shapes) && l.layerOp.mask_shapes.length > 0)),
            styles: Array.isArray(l.styles)
                ? l.styles.map((s) => (typeof s === 'string' ? s : String((s && (s.kind || s.type)) || 'style')))
                : [],
            bbox: (l.layerOp && l.layerOp.dst_region)
                ? [l.layerOp.dst_region.x1, l.layerOp.dst_region.y1, l.layerOp.dst_region.x2, l.layerOp.dst_region.y2]
                : (w > 0 && h > 0 ? [0, 0, 1, 1] : null),
        })),
    };
}
export const IMG_STUDIO_SERVER_EXEC_OPS = new Set([
    'tone.levels', 'tone.curves', 'tone.balance', 'tone.white_balance',
    'tone.hsl', 'tone.shadow_highlight', 'tone.colorize', 'tone.gradient_map',
    'tone.quantize', 'tone.desaturate', 'tone.auto_balance', 'tone.scan_cleanup',
    'fx.sharpen', 'fx.blur', 'fx.vignette', 'fx.grain', 'fx.pixelate',
    'style.set',
    'sel.shape', 'sel.wand', 'sel.color_range', 'sel.subject', 'sel.modify', 'sel.bool',
    'xform.perspective', 'xform.liquify', 'xform.mesh_warp', 'xform.layout_crop',
    'clean.content_aware_fill', 'clean.spot_heal', 'clean.kuwahara', 'clean.median',
    'clean.morph', 'clean.freq_heal', 'clean.preview_png',
    'mask.geodesic_feather',
    'draw.fill', 'draw.clone', 'draw.heal', 'draw.dodge_burn',
    'comp.clarity', 'comp.dehaze', 'comp.flatten_shadows', 'comp.adaptive_threshold',
    'comp.freq_color_lock', 'comp.refine_mask', 'comp.over_linear', 'comp.pyramid_blend',
    'comp.gradient_clone',
]);
export function imgStudioIsServerPixelOp(opName) {
    const k = String(opName || '').trim().toLowerCase();
    return IMG_STUDIO_SERVER_EXEC_OPS.has(k)
        || k.startsWith('tone.')
        || k.startsWith('fx.')
        || k.startsWith('sel.')
        || k.startsWith('clean.')
        || k.startsWith('mask.')
        || k.startsWith('comp.');
}
export function imgStudioFlattenPoints(pts) {
    if (!Array.isArray(pts) || pts.length === 0)
        return pts;
    const needsFlatten = pts.some((p) => Array.isArray(p) || (p && typeof p === 'object'));
    if (!needsFlatten)
        return pts;
    const flat = [];
    for (let i = 0; i < pts.length; i++) {
        const p = pts[i];
        if (Array.isArray(p)) {
            for (let j = 0; j < p.length; j++) {
                const v = Number(p[j]);
                if (Number.isFinite(v))
                    flat.push(v);
            }
        }
        else if (p && typeof p === 'object' && p.x !== undefined && p.y !== undefined) {
            const vx = Number(p.x);
            const vy = Number(p.y);
            if (Number.isFinite(vx) && Number.isFinite(vy))
                flat.push(vx, vy);
        }
        else {
            const v = Number(p);
            if (Number.isFinite(v))
                flat.push(v);
        }
    }
    return flat;
}
export function imgStudioShouldRouteToServer(opName, op) {
    const k = String(opName || '').trim().toLowerCase();
    if (imgStudioIsServerPixelOp(k))
        return true;
    if (!op || typeof op !== 'object')
        return false;
    if (k === 'draw.stroke')
        return Array.isArray(op.color) || (Array.isArray(op.points) && op.points.length > 0 && typeof op.points[0] === 'number');
    if (k === 'draw.gradient')
        return Array.isArray(op.color) || Array.isArray(op.color2);
    if (k === 'xform.crop')
        return !!(op.params && typeof op.params === 'object');
    if (k === 'xform.basic') {
        const p = op.params && typeof op.params === 'object' ? op.params : null;
        if (!p)
            return false;
        const hasSkew = (Number(p.skew_x || 0) !== 0) || (Number(p.skew_y || 0) !== 0);
        return !hasSkew;
    }
    return false;
}
