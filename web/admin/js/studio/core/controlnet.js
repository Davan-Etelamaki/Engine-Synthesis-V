import { reqJson } from '../../core/api-sse.js';
import { state } from '../../store/state.js';
import { imgStudioGetOriginalSourceUri } from '../agent/agent-skills.js';
import { imgStudioLoadDataUrlOntoCanvas } from './canvas-tools.js';
import { imgStudioActiveModelInfo, imgStudioArchLabel, imgStudioBeginAbortableOp, imgStudioEndAbortableOp, imgStudioIsAllowedMime, imgStudioMkArchPill, IMG_STUDIO_NEURAL_PREPROCS, imgStudioNormArch, imgStudioNumOr, imgStudioPreprocDisplayLabel, imgStudioSafeDataUrl, imgStudioSetStatus, imgStudioShowError, imgStudioUpdateCtaLabel, imgStudioUpdateMaskBadge } from './core.js';
import { imgStudioMkBtn, imgStudioSafeMime } from './payload-history.js';
import { imgStudioDrawStackToCtx } from '../edit/layers-render.js';
import { imgStudioGetNamedRefsMap } from '../edit/prompt-assist.js';
import { imgStudioOpenPoseEditor } from '../pro/pro-pose-recipes.js';

export function imgStudioCnByName(name) {
    return state.imgStudioCns.find((c) => c.name === name) || null;
}
export function imgStudioCnIsCompat(cnArch, activeModelArch) {
    const ca = imgStudioNormArch(cnArch);
    const ma = imgStudioNormArch(activeModelArch);
    if (!ca || ca === 'unknown' || !ma || ma === 'unknown')
        return 'unknown';
    return ca === ma ? 'compatible' : 'incompatible';
}
export function imgStudioBuildCnSelectOptions(sel, selectedVal, activeModelArch) {
    sel.innerHTML = '';
    if (!state.imgStudioCns || state.imgStudioCns.length === 0) {
        const opt = document.createElement('option');
        opt.value = '';
        opt.textContent = '(no controlnets installed)';
        sel.appendChild(opt);
        return;
    }
    const blank = document.createElement('option');
    blank.value = '';
    blank.textContent = '(select ControlNet)';
    sel.appendChild(blank);
    const compat = [];
    const others = [];
    state.imgStudioCns.forEach((c) => {
        const cArch = imgStudioNormArch(c.arch, c.name);
        if (imgStudioCnIsCompat(cArch, activeModelArch) === 'compatible')
            compat.push(c);
        else
            others.push(c);
    });
    const activeLabel = imgStudioArchLabel(activeModelArch);
    if (compat.length > 0) {
        const og = document.createElement('optgroup');
        og.label = 'Compatible (' + activeLabel + ')';
        compat.forEach((c) => {
            const o = document.createElement('option');
            o.value = c.name;
            const uTag = imgStudioIsUniversalCn(c.name) ? ' · Union (multi-mode)' : '';
            o.textContent = c.name + uTag + (c.cached ? ' ●' : '');
            og.appendChild(o);
        });
        sel.appendChild(og);
    }
    if (others.length > 0) {
        const og = document.createElement('optgroup');
        og.label = compat.length > 0 ? 'Other Architectures' : 'Available ControlNets';
        others.forEach((c) => {
            const o = document.createElement('option');
            o.value = c.name;
            const cArch = imgStudioNormArch(c.arch, c.name);
            const tag = cArch !== 'unknown' ? '[' + imgStudioArchLabel(cArch) + '] ' : '';
            const uTag = imgStudioIsUniversalCn(c.name) ? ' · Union (multi-mode)' : '';
            o.textContent = tag + c.name + uTag + (c.cached ? ' ●' : '');
            og.appendChild(o);
        });
        sel.appendChild(og);
    }
    if (selectedVal && Array.from(sel.options).some((o) => o.value === selectedVal)) {
        sel.value = selectedVal;
    }
}
export function imgStudioReadImageFileAsDataUrl(file, cb, onErr) {
    const hasBmpExt = !!(file && !file.type && /\.bmp$/i.test(String(file.name || '')));
    if (!file || (!imgStudioIsAllowedMime(file.type) && !hasBmpExt)) {
        imgStudioSetStatus('unsupported image type (use PNG, JPEG, WebP, or BMP)', undefined, true);
        if (typeof onErr === 'function')
            onErr();
        return;
    }
    const rd = new FileReader();
    rd.onload = () => {
        let res = String(rd.result || '');
        if (hasBmpExt && /^data:(?:application\/octet-stream)?;base64,/i.test(res))
            res = 'data:image/bmp;base64,' + res.replace(/^data:(?:application\/octet-stream)?;base64,/i, '');
        if (/^data:image\/(?:png|jpeg|webp|bmp|x-ms-bmp);base64,/i.test(res))
            cb(res);
        else {
            imgStudioSetStatus('invalid image data URL (use PNG, JPEG, WebP, or BMP)', undefined, true);
            if (typeof onErr === 'function')
                onErr();
        }
    };
    rd.onerror = () => {
        imgStudioSetStatus('failed to read image file', undefined, true);
        if (typeof onErr === 'function')
            onErr();
    };
    rd.readAsDataURL(file);
}
export function imgStudioPreprocIsReady(pre) {
    const p = String(pre || '').trim().toLowerCase();
    if (!p || p === 'none')
        return true;
    const meta = state.imgStudioPreprocessorsMeta && state.imgStudioPreprocessorsMeta[p];
    if (meta) {
        if (meta.needs_neural_weights && meta.ready !== true)
            return false;
        if (meta.ready === false)
            return false;
        return true;
    }
    if (IMG_STUDIO_NEURAL_PREPROCS.includes(p))
        return false;
    return true;
}
export function imgStudioIsUniversalCn(cnName) {
    const s = String(cnName || '').trim().toLowerCase();
    return !!s && /(?:^|[^a-z0-9])(?:union|fun|promax)(?:$|[^a-z0-9])/i.test(s);
}
export function imgStudioReadyPreprocModes() {
    const base = ['canny', 'softedge', 'lineart', 'tile', 'scribble', 'mlsd'];
    const ready = base.filter((p) => imgStudioPreprocIsReady(p));
    const unavailable = [];
    IMG_STUDIO_NEURAL_PREPROCS.forEach((p) => {
        if (imgStudioPreprocIsReady(p))
            ready.push(p);
        else
            unavailable.push(p);
    });
    return { ready: ready, unavailable: unavailable };
}
export function imgStudioCnImpliedPreproc(cnName) {
    const s = String(cnName || '').trim().toLowerCase();
    if (!s || imgStudioIsUniversalCn(s))
        return '';
    if (s.includes('depth'))
        return 'depth';
    if (s.includes('openpose') || s.includes('pose'))
        return 'openpose';
    if (s.includes('seg'))
        return 'seg';
    if (s.includes('normal'))
        return 'normal';
    return '';
}
export function imgStudioReadyCompatCnNames(activeArch) {
    return state.imgStudioCns.filter((c) => {
        if (imgStudioCnIsCompat(imgStudioNormArch(c.arch, c.name), activeArch) !== 'compatible')
            return false;
        const implied = imgStudioCnImpliedPreproc(c.name);
        if (implied && !imgStudioPreprocIsReady(implied))
            return false;
        return true;
    }).map((c) => c.name);
}
export function imgStudioPickBestCnForPreproc(preproc, activeArch) {
    if (!state.imgStudioCns || state.imgStudioCns.length === 0)
        return '';
    const kwMap = {
        canny: ['canny', 'edge'],
        depth: ['depth'],
        openpose: ['pose', 'openpose'],
        lineart: ['lineart', 'line', 'sketch'],
        sketch: ['sketch', 'scribble', 'lineart', 'line'],
        scribble: ['scribble', 'sketch'],
        softedge: ['softedge', 'hed', 'pidi', 'edge'],
        mlsd: ['mlsd'],
        inpaint: ['inpaint'],
        tile: ['tile'],
        invert: ['invert'],
        threshold: ['threshold', 'binary'],
        seg: ['seg'],
        normal: ['normal'],
    };
    const kws = kwMap[String(preproc || '').toLowerCase()] || [String(preproc || '').toLowerCase()].filter(Boolean);
    const compat = state.imgStudioCns.filter((c) => {
        if (imgStudioCnIsCompat(imgStudioNormArch(c.arch, c.name), activeArch) !== 'compatible')
            return false;
        const implied = imgStudioCnImpliedPreproc(c.name);
        if (implied && !imgStudioPreprocIsReady(implied))
            return false;
        return true;
    });
    if (compat.length === 0)
        return '';
    const kwMatch = compat.find((c) => kws.some((k) => String(c.name || '').toLowerCase().includes(k)));
    if (kwMatch)
        return kwMatch.name;
    const universalMatch = compat.find((c) => imgStudioIsUniversalCn(c.name));
    if (universalMatch)
        return universalMatch.name;
    return '';
}
export function imgStudioReconcileCnUnitsForArch(activeArch) {
    const info = imgStudioActiveModelInfo();
    const targetArch = imgStudioNormArch(activeArch !== undefined ? activeArch : info.arch);
    let swapped = 0;
    let disabled = 0;
    state.imgStudioCnUnits.forEach((u) => {
        if (!u.enabled)
            return;
        const entry = u.model ? imgStudioCnByName(u.model) : null;
        const entryArch = entry ? imgStudioNormArch(entry.arch, entry.name) : imgStudioNormArch('', u.model);
        const compat = imgStudioCnIsCompat(entryArch, targetArch);
        const needsReconcile = !u.model
            || compat === 'incompatible'
            || (!entry && targetArch && targetArch !== 'unknown' && compat !== 'compatible');
        if (!needsReconcile)
            return;
        const best = imgStudioPickBestCnForPreproc(u.preprocessor, targetArch);
        if (best) {
            if (best !== u.model) {
                u.model = best;
                swapped++;
            }
        }
        else {
            u.enabled = false;
            disabled++;
        }
    });
    const changed = swapped + disabled;
    if (typeof imgStudioRenderCnUnits === 'function')
        imgStudioRenderCnUnits();
    if (typeof imgStudioUpdateCnCount === 'function')
        imgStudioUpdateCnCount();
    if (changed > 0 && typeof imgStudioSetStatus === 'function') {
        const parts = [];
        if (swapped > 0)
            parts.push('swapped ' + swapped);
        if (disabled > 0)
            parts.push('disabled ' + disabled);
        imgStudioSetStatus('ControlNet arch mismatch: ' + parts.join(', ') + ' unit' + (changed === 1 ? '' : 's') + ' for ' + imgStudioArchLabel(targetArch, info.name), undefined, false);
    }
    return changed;
}
export function imgStudioAutoMatchControlNets() {
    const info = imgStudioActiveModelInfo();
    let changed = 0;
    state.imgStudioCnUnits.forEach((u) => {
        const cnObj = imgStudioCnByName(u.model);
        const cnArch = cnObj ? imgStudioNormArch(cnObj.arch, cnObj.name) : 'unknown';
        if (!u.model || imgStudioCnIsCompat(cnArch, info.arch) === 'incompatible') {
            const best = imgStudioPickBestCnForPreproc(u.preprocessor, info.arch);
            if (best && best !== u.model) {
                u.model = best;
                changed++;
            }
        }
    });
    imgStudioRenderCnUnits();
    imgStudioSetStatus(changed > 0 ? ('auto-matched ' + changed + ' ControlNet' + (changed === 1 ? '' : 's') + ' to ' + imgStudioArchLabel(info.arch, info.name)) : 'no compatible ControlNet swap needed', undefined, false);
}
export function imgStudioUpdateCnCount() {
    const badge = document.getElementById('img_cn_count');
    const empty = document.getElementById('img_cn_empty');
    const autoBtn = document.getElementById('img_cn_automatch_btn');
    const info = imgStudioActiveModelInfo();
    if (badge) {
        const enabledCount = state.imgStudioCnUnits.filter((u) => u.enabled && u.model).length;
        badge.textContent = String(state.imgStudioCnUnits.length);
        badge.classList.toggle('active', enabledCount > 0);
    }
    if (empty) {
        empty.style.display = state.imgStudioCnUnits.length === 0 ? 'flex' : 'none';
    }
    if (autoBtn) {
        const hasIncompat = state.imgStudioCnUnits.some((u) => {
            if (!u.model)
                return false;
            const c = imgStudioCnByName(u.model);
            return c && imgStudioCnIsCompat(c.arch, info.arch) === 'incompatible';
        });
        autoBtn.style.display = hasIncompat ? 'inline-flex' : 'none';
        autoBtn.textContent = 'Auto-Match ControlNets to ' + imgStudioArchLabel(info.arch, info.name);
    }
    imgStudioUpdateCtaLabel();
}
export function imgStudioSanitizeRefName(raw) {
    return String(raw || '').trim().replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 48);
}
export function imgStudioNormRefRegion(raw) {
    if (!raw || typeof raw !== 'object')
        return null;
    let x1;
    let y1;
    let x2;
    let y2;
    if (Array.isArray(raw)) {
        if (raw.length < 4)
            return null;
        x1 = Number(raw[0]);
        y1 = Number(raw[1]);
        x2 = Number(raw[2]);
        y2 = Number(raw[3]);
    }
    else if (raw.x1 !== undefined || raw.y1 !== undefined || raw.x2 !== undefined || raw.y2 !== undefined) {
        x1 = Number(raw.x1);
        y1 = Number(raw.y1);
        x2 = Number(raw.x2);
        y2 = Number(raw.y2);
    }
    else if (raw.x !== undefined && raw.y !== undefined && raw.w !== undefined && raw.h !== undefined) {
        const rx = Number(raw.x);
        const ry = Number(raw.y);
        const rw = Number(raw.w);
        const rh = Number(raw.h);
        if (!Number.isFinite(rx) || !Number.isFinite(ry) || !Number.isFinite(rw) || !Number.isFinite(rh) || rw <= 0 || rh <= 0)
            return null;
        x1 = rx;
        y1 = ry;
        x2 = rx + rw;
        y2 = ry + rh;
    }
    else {
        return null;
    }
    if (!Number.isFinite(x1) || !Number.isFinite(y1) || !Number.isFinite(x2) || !Number.isFinite(y2))
        return null;
    // Reject pixel-scale or out-of-range coords instead of clamping them into [0,1].
    if (x1 < 0 || x1 > 1 || y1 < 0 || y1 > 1 || x2 < 0 || x2 > 1 || y2 < 0 || y2 > 1)
        return null;
    const nx1 = Math.min(x1, x2);
    const ny1 = Math.min(y1, y2);
    const nx2 = Math.max(x1, x2);
    const ny2 = Math.max(y1, y2);
    if (nx2 <= nx1 || ny2 <= ny1)
        return null;
    return { x1: nx1, y1: ny1, x2: nx2, y2: ny2 };
}
export function imgStudioNormCnSource(raw) {
    const s = String(raw || '').trim();
    const low = s.toLowerCase();
    if (low === 'original' || low === 'latest' || low === 'custom' || low === 'auto')
        return low;
    if (/^[a-zA-Z0-9_-]{1,48}$/.test(s))
        return s;
    return 'auto';
}
export function imgStudioNormCnControlMode(raw) {
    const k = String(raw || '').trim().toLowerCase().replace(/[\s-]+/g, '_');
    if (k === 'controlnet' || k === 'control_priority')
        return 'control_priority';
    if (k === 'prompt' || k === 'prompt_priority')
        return 'prompt_priority';
    return 'balanced';
}
export function imgStudioAddCnUnit(opts) {
    const o = opts || {};
    const info = imgStudioActiveModelInfo();
    const preproc = o.preprocessor || 'canny';
    let defaultModel = o.model || '';
    if (!defaultModel && state.imgStudioCns.length > 0) {
        defaultModel = imgStudioPickBestCnForPreproc(preproc, info.arch);
    }
    const unit = {
        id: state.imgStudioNextCnId++,
        enabled: o.enabled !== undefined ? !!o.enabled : true,
        model: defaultModel,
        preprocessor: preproc,
        preprocessor_low: Number.isFinite(o.preprocessor_low) ? o.preprocessor_low : 100,
        preprocessor_high: Number.isFinite(o.preprocessor_high) ? o.preprocessor_high : 200,
        threshold: Number.isFinite(o.threshold) ? o.threshold : 128,
        pixel_perfect: !!o.pixel_perfect,
        invert: !!o.invert,
        weight: Number.isFinite(o.weight) ? o.weight : 0.8,
        guidance_start: Number.isFinite(o.guidance_start) ? o.guidance_start : 0.0,
        guidance_end: Number.isFinite(o.guidance_end) ? o.guidance_end : 1.0,
        control_mode: imgStudioNormCnControlMode(o.control_mode),
        resize_mode: o.resize_mode || 'crop',
        source: imgStudioNormCnSource(o.source),
        image_b64: o.image_b64 || '',
        preview_b64: o.preview_b64 || '',
        preview_mime: o.preview_mime || 'image/png',
    };
    state.imgStudioCnUnits.push(unit);
    imgStudioRenderCnUnits();
    return unit;
}
export function imgStudioRenderCnUnits() {
    const host = document.getElementById('img_cn_rows');
    if (!host)
        return;
    const activeModel = imgStudioActiveModelInfo();
    host.innerHTML = '';
    state.imgStudioCnUnits.forEach((u, idx) => {
        const cnObj = imgStudioCnByName(u.model);
        const cnArch = cnObj ? imgStudioNormArch(cnObj.arch, cnObj.name) : 'unknown';
        const compat = u.model ? imgStudioCnIsCompat(cnArch, activeModel.arch) : 'unknown';
        const card = document.createElement('div');
        card.className = 'img-studio-cn-card' + (u.enabled ? '' : ' disabled') + (compat === 'incompatible' ? ' incompatible' : '');
        card.dataset['unitId'] = String(u.id);
        card.addEventListener('dragover', (ev) => {
            ev.preventDefault();
            card.classList.add('drag-over');
        });
        card.addEventListener('dragleave', () => card.classList.remove('drag-over'));
        card.addEventListener('drop', (ev) => {
            ev.preventDefault();
            card.classList.remove('drag-over');
            const f = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];
            if (f) {
                imgStudioReadImageFileAsDataUrl(f, (dataUrl) => {
                    u.image_b64 = dataUrl;
                    u.source = 'custom';
                    u.preview_b64 = '';
                    imgStudioRenderCnUnits();
                });
            }
        });
        // Header
        const head = document.createElement('div');
        head.className = 'img-studio-cn-head';
        const enChk = document.createElement('input');
        enChk.type = 'checkbox';
        enChk.checked = !!u.enabled;
        enChk.title = 'Enable or disable this ControlNet unit';
        enChk.addEventListener('change', () => {
            u.enabled = enChk.checked;
            card.classList.toggle('disabled', !u.enabled);
            imgStudioUpdateCnCount();
        });
        const numLbl = document.createElement('span');
        numLbl.className = 'img-studio-cn-unit-num';
        numLbl.textContent = 'Unit #' + (idx + 1);
        head.append(enChk, numLbl);
        if (u.model && cnArch !== 'unknown') {
            head.appendChild(imgStudioMkArchPill(cnArch));
        }
        const isUnionCn = imgStudioIsUniversalCn(u.model);
        if (isUnionCn) {
            const uBadge = document.createElement('span');
            uBadge.className = 'img-studio-cn-union-badge';
            uBadge.textContent = 'Union (multi-mode)';
            uBadge.title = 'Universal multi-mode ControlNet supporting all ready preprocessors';
            head.appendChild(uBadge);
        }
        const upBtn = imgStudioMkBtn('↑', 'sm', () => {
            if (idx <= 0)
                return;
            const tmp = state.imgStudioCnUnits[idx - 1];
            state.imgStudioCnUnits[idx - 1] = state.imgStudioCnUnits[idx];
            state.imgStudioCnUnits[idx] = tmp;
            imgStudioRenderCnUnits();
        });
        upBtn.disabled = idx === 0;
        upBtn.title = 'Move unit up';
        const dnBtn = imgStudioMkBtn('↓', 'sm', () => {
            if (idx >= state.imgStudioCnUnits.length - 1)
                return;
            const tmp = state.imgStudioCnUnits[idx + 1];
            state.imgStudioCnUnits[idx + 1] = state.imgStudioCnUnits[idx];
            state.imgStudioCnUnits[idx] = tmp;
            imgStudioRenderCnUnits();
        });
        dnBtn.disabled = idx === state.imgStudioCnUnits.length - 1;
        dnBtn.title = 'Move unit down';
        const dupBtn = imgStudioMkBtn('Dup', 'sm', () => {
            const clone = { ...u, id: state.imgStudioNextCnId++ };
            state.imgStudioCnUnits.splice(idx + 1, 0, clone);
            imgStudioRenderCnUnits();
        });
        dupBtn.title = 'Duplicate ControlNet unit';
        const rmBtn = document.createElement('button');
        rmBtn.type = 'button';
        rmBtn.className = 'sm';
        rmBtn.textContent = 'Remove';
        rmBtn.addEventListener('click', () => {
            state.imgStudioCnUnits = state.imgStudioCnUnits.filter((x) => x.id !== u.id);
            imgStudioRenderCnUnits();
        });
        head.append(upBtn, dnBtn, dupBtn, rmBtn);
        card.appendChild(head);
        // Arch-aware ControlNet model select
        const modelSel = document.createElement('select');
        modelSel.style.width = '100%';
        imgStudioBuildCnSelectOptions(modelSel, u.model, activeModel.arch);
        modelSel.addEventListener('change', () => {
            u.model = modelSel.value;
            imgStudioRenderCnUnits();
        });
        card.appendChild(modelSel);
        if (isUnionCn) {
            const modes = imgStudioReadyPreprocModes();
            const uHint = document.createElement('div');
            uHint.className = 'img-studio-cn-union-hint';
            const unavailTxt = modes.unavailable.length > 0 ? (' · unavailable: ' + modes.unavailable.join(', ')) : '';
            uHint.textContent = 'Union (multi-mode) — supports ready preprocessors: ' + modes.ready.join(', ') + unavailTxt;
            card.appendChild(uHint);
        }
        // Compatibility warning banner
        if (compat === 'incompatible') {
            const warn = document.createElement('div');
            warn.className = 'img-studio-cn-warn';
            warn.textContent = 'Incompatible with active model arch: ControlNet is ' + imgStudioArchLabel(cnArch) + ', active model is ' + imgStudioArchLabel(activeModel.arch) + '.';
            card.appendChild(warn);
        }
        // Per-unit source image row
        const srcRow = document.createElement('div');
        srcRow.className = 'img-studio-cn-src-row';
        if (u.image_b64) {
            const th = document.createElement('img');
            th.className = 'img-studio-cn-thumb';
            th.alt = 'Unit ' + (idx + 1) + ' source';
            th.src = imgStudioSafeDataUrl(u.image_b64);
            srcRow.appendChild(th);
        }
        else {
            const th = document.createElement('div');
            th.className = 'img-studio-cn-thumb-empty';
            th.textContent = 'canvas';
            th.title = 'Uses main canvas unless a unit image is uploaded or dropped here';
            srcRow.appendChild(th);
        }
        const srcBtns = document.createElement('div');
        srcBtns.className = 'action-row';
        srcBtns.style.cssText = 'flex-wrap:wrap; gap:4px; flex:1;';
        const upLbl = document.createElement('label');
        upLbl.className = 'img-studio-file-btn';
        upLbl.style.cssText = 'cursor:pointer; padding:3px 8px; border:1px solid var(--border); border-radius:var(--radius-sm); background:var(--surface-2); font-size:11px; color:var(--fg);';
        upLbl.textContent = 'Upload';
        const upInp = document.createElement('input');
        upInp.type = 'file';
        upInp.accept = 'image/*';
        upInp.addEventListener('change', () => {
            const f = upInp.files && upInp.files[0];
            if (f) {
                imgStudioReadImageFileAsDataUrl(f, (dataUrl) => {
                    u.image_b64 = dataUrl;
                    u.source = 'custom';
                    u.preview_b64 = '';
                    imgStudioRenderCnUnits();
                });
            }
        });
        upLbl.appendChild(upInp);
        const useCanvasBtn = imgStudioMkBtn('Use Canvas', 'sm', () => {
            u.image_b64 = imgStudioCanvasB64();
            u.source = 'custom';
            u.preview_b64 = '';
            imgStudioRenderCnUnits();
        });
        const useOutBtn = imgStudioMkBtn('Use Output', 'sm', () => {
            if (!state.imgStudioLastOutputUri) {
                imgStudioSetStatus('no output image yet', undefined, false);
                return;
            }
            u.image_b64 = state.imgStudioLastOutputUri;
            u.source = 'custom';
            u.preview_b64 = '';
            imgStudioRenderCnUnits();
        });
        useOutBtn.disabled = !state.imgStudioLastOutputUri;
        const clrSrcBtn = imgStudioMkBtn('Clear', 'sm', () => {
            u.image_b64 = '';
            if (u.source === 'custom')
                u.source = 'auto';
            u.preview_b64 = '';
            imgStudioRenderCnUnits();
        });
        clrSrcBtn.disabled = !u.image_b64;
        srcBtns.append(upLbl, useCanvasBtn, useOutBtn, clrSrcBtn);
        srcRow.appendChild(srcBtns);
        card.appendChild(srcRow);
        const srcModeWrap = document.createElement('label');
        srcModeWrap.className = 'img-studio-field';
        srcModeWrap.textContent = 'Input Source';
        const srcModeSel = document.createElement('select');
        [['auto', 'Auto'], ['original', 'Original Source'], ['latest', 'Latest Output'], ['custom', 'Custom Upload']].forEach(([val, lbl]) => {
            const o = document.createElement('option');
            o.value = val;
            o.textContent = lbl;
            srcModeSel.appendChild(o);
        });
        const savedRefsForCn = (typeof state.imgStudioAiEditChat !== 'undefined' && Array.isArray(state.imgStudioAiEditChat.namedRefs))
            ? state.imgStudioAiEditChat.namedRefs
            : [];
        savedRefsForCn.forEach((nr) => {
            if (!nr || !nr.name)
                return;
            const o = document.createElement('option');
            o.value = nr.name;
            o.textContent = 'Ref: ' + nr.name;
            srcModeSel.appendChild(o);
        });
        const curSrc = imgStudioNormCnSource(u.source);
        if (curSrc && !Array.from(srcModeSel.options).some((o) => o.value === curSrc)) {
            const o = document.createElement('option');
            o.value = curSrc;
            o.textContent = 'Ref: ' + curSrc;
            srcModeSel.appendChild(o);
        }
        srcModeSel.value = curSrc;
        srcModeSel.addEventListener('change', () => { u.source = imgStudioNormCnSource(srcModeSel.value); });
        srcModeWrap.appendChild(srcModeSel);
        card.appendChild(srcModeWrap);
        // Preprocessor & Preview Map row
        const preRow = document.createElement('div');
        preRow.className = 'action-row';
        preRow.style.cssText = 'flex-wrap:wrap; gap:6px; align-items:center;';
        const preLbl = document.createElement('label');
        preLbl.className = 'ctrl-group';
        preLbl.style.cssText = 'flex:1; min-width:130px;';
        preLbl.textContent = 'Preproc ';
        const preSel = document.createElement('select');
        preSel.style.flex = '1';
        state.imgStudioPreprocessorsList.forEach((pName) => {
            const o = document.createElement('option');
            const isReady = imgStudioPreprocIsReady(pName);
            const dispLabel = imgStudioPreprocDisplayLabel(pName);
            o.value = pName;
            o.textContent = isReady ? dispLabel : (dispLabel + ' (unavailable — missing weights)');
            if (!isReady && pName !== u.preprocessor)
                o.disabled = true;
            preSel.appendChild(o);
        });
        preSel.value = state.imgStudioPreprocessorsList.includes(u.preprocessor) ? u.preprocessor : 'none';
        preLbl.appendChild(preSel);
        const pvBtn = imgStudioMkBtn('Preview Map', 'sm', async () => {
            const srcMode = imgStudioNormCnSource(u.source);
            let srcB64 = '';
            if (srcMode === 'custom')
                srcB64 = u.image_b64 || imgStudioCanvasB64();
            else if (srcMode === 'original')
                srcB64 = (typeof imgStudioGetOriginalSourceUri === 'function' ? imgStudioGetOriginalSourceUri() : '') || imgStudioCanvasB64();
            else if (srcMode === 'latest')
                srcB64 = state.imgStudioLastOutputUri || imgStudioCanvasB64();
            else if (srcMode !== 'auto') {
                const refKey = imgStudioSanitizeRefName(srcMode);
                const refEntry = (refKey && typeof imgStudioGetNamedRefsMap === 'function') ? imgStudioGetNamedRefsMap()[refKey] : null;
                srcB64 = (refEntry && (refEntry.uri || refEntry.fullUri)) || u.image_b64 || imgStudioCanvasB64();
            }
            else
                srcB64 = u.image_b64 || imgStudioCanvasB64();
            if (!srcB64) {
                imgStudioShowError('No source image available for ControlNet Unit #' + (idx + 1));
                return;
            }
            pvBtn.disabled = true;
            pvBtn.textContent = 'Running...';
            imgStudioShowError('');
            try {
                const body = { image_b64: srcB64, preprocessor: u.preprocessor };
                if (u.preprocessor === 'canny') {
                    const lo = Math.round(u.preprocessor_low);
                    const hi = Math.round(u.preprocessor_high);
                    body.low_threshold = lo;
                    body.high_threshold = hi;
                    body.low_thresh = Number((lo / 255).toFixed(4));
                    body.high_thresh = Number((hi / 255).toFixed(4));
                }
                else if (u.preprocessor === 'threshold') {
                    body.threshold = Math.round(Number.isFinite(u.threshold) ? u.threshold : 128);
                }
                const pvAbort = imgStudioBeginAbortableOp();
                try {
                    const r = await reqJson('/v1/image/preprocess', 'POST', JSON.stringify(body), pvAbort ? pvAbort.signal : undefined);
                    if (r && r.image_b64) {
                        u.preview_b64 = r.image_b64;
                        u.preview_mime = imgStudioSafeMime(r.mime_type, 'image/png');
                        imgStudioSetStatus('unit #' + (idx + 1) + ' map ready', undefined, false);
                        imgStudioRenderCnUnits();
                    }
                }
                finally {
                    imgStudioEndAbortableOp(pvAbort);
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
                }
            }
            finally {
                pvBtn.disabled = false;
                pvBtn.textContent = 'Preview Map';
            }
        });
        const poseBtn = imgStudioMkBtn('Pose', 'sm', () => imgStudioOpenPoseEditor(u.id));
        poseBtn.title = 'Open 18-keypoint Skeleton Pose Editor for this unit';
        preRow.append(preLbl, pvBtn, poseBtn);
        card.appendChild(preRow);
        // Conditional Canny sliders
        const cannyBox = document.createElement('div');
        cannyBox.className = 'img-studio-cn-sliders';
        cannyBox.style.display = u.preprocessor === 'canny' ? 'flex' : 'none';
        const mkRangeLine = (labelText, min, max, step, val, fmtFn, onChange) => {
            const line = document.createElement('div');
            line.className = 'img-studio-cn-slider-line';
            const l = document.createElement('span');
            l.style.textAlign = 'left';
            l.style.color = 'var(--dim)';
            l.textContent = labelText;
            const rng = document.createElement('input');
            rng.type = 'range';
            rng.min = String(min);
            rng.max = String(max);
            rng.step = String(step);
            rng.value = String(val);
            const ro = document.createElement('span');
            ro.textContent = fmtFn(val);
            rng.addEventListener('input', () => {
                const nv = parseFloat(rng.value);
                ro.textContent = fmtFn(nv);
                onChange(nv);
            });
            line.append(l, rng, ro);
            return line;
        };
        cannyBox.appendChild(mkRangeLine('Low', 0, 255, 1, u.preprocessor_low, (v) => String(Math.round(v)), (v) => { u.preprocessor_low = Math.round(v); }));
        cannyBox.appendChild(mkRangeLine('High', 0, 255, 1, u.preprocessor_high, (v) => String(Math.round(v)), (v) => { u.preprocessor_high = Math.round(v); }));
        card.appendChild(cannyBox);
        const threshBox = document.createElement('div');
        threshBox.className = 'img-studio-cn-sliders';
        threshBox.style.display = u.preprocessor === 'threshold' ? 'flex' : 'none';
        threshBox.appendChild(mkRangeLine('Thresh', 0, 255, 1, Number.isFinite(u.threshold) ? u.threshold : 128, (v) => String(Math.round(v)), (v) => { u.threshold = Math.round(v); }));
        card.appendChild(threshBox);
        const ppLbl = document.createElement('label');
        ppLbl.className = 'ctrl-group';
        ppLbl.style.fontSize = '11px';
        const ppChk = document.createElement('input');
        ppChk.type = 'checkbox';
        ppChk.checked = !!u.pixel_perfect;
        ppChk.addEventListener('change', () => { u.pixel_perfect = ppChk.checked; });
        ppLbl.append(ppChk, document.createTextNode(' Pixel Perfect'));
        card.appendChild(ppLbl);
        preSel.addEventListener('change', () => {
            u.preprocessor = preSel.value;
            u.preview_b64 = '';
            cannyBox.style.display = u.preprocessor === 'canny' ? 'flex' : 'none';
            threshBox.style.display = u.preprocessor === 'threshold' ? 'flex' : 'none';
            imgStudioRenderCnUnits();
        });
        // Side-by-side Source | Control Map preview
        if (u.preview_b64) {
            const cmp = document.createElement('div');
            cmp.className = 'img-studio-cn-compare';
            const figSrc = document.createElement('figure');
            const imgSrc = document.createElement('img');
            const srcData = u.image_b64 ? imgStudioSafeDataUrl(u.image_b64) : (state.imgStudioCnThumbCache.rev === state.imgStudioCanvasRev && state.imgStudioCnThumbCache.uri ? state.imgStudioCnThumbCache.uri : (state.imgStudioCnThumbCache = { rev: state.imgStudioCanvasRev, uri: imgStudioCanvasB64() }).uri);
            imgSrc.src = srcData;
            imgSrc.alt = 'ControlNet source';
            const capSrc = document.createElement('figcaption');
            capSrc.textContent = 'Source';
            figSrc.append(imgSrc, capSrc);
            const figMap = document.createElement('figure');
            const imgMap = document.createElement('img');
            imgMap.src = 'data:' + imgStudioSafeMime(u.preview_mime, 'image/png') + ';base64,' + u.preview_b64;
            imgMap.alt = 'ControlNet map';
            const capMap = document.createElement('figcaption');
            capMap.textContent = 'Control Map (' + u.preprocessor + ')';
            figMap.append(imgMap, capMap);
            cmp.append(figSrc, figMap);
            card.appendChild(cmp);
            const sendMapBtn = imgStudioMkBtn('Send Map → Canvas', 'sm', () => {
                const uri = 'data:' + imgStudioSafeMime(u.preview_mime, 'image/png') + ';base64,' + u.preview_b64;
                imgStudioLoadDataUrlOntoCanvas(uri);
                imgStudioSetStatus('sent control map to canvas', undefined, false);
            });
            card.appendChild(sendMapBtn);
        }
        // Weight, Start, End sliders
        const sliders = document.createElement('div');
        sliders.className = 'img-studio-cn-sliders';
        sliders.appendChild(mkRangeLine('Weight', 0, 2, 0.05, u.weight, (v) => v.toFixed(2), (v) => { u.weight = v; }));
        sliders.appendChild(mkRangeLine('Start', 0, 1, 0.05, u.guidance_start, (v) => v.toFixed(2), (v) => { u.guidance_start = v; }));
        sliders.appendChild(mkRangeLine('End', 0, 1, 0.05, u.guidance_end, (v) => v.toFixed(2), (v) => { u.guidance_end = v; }));
        card.appendChild(sliders);
        // Control Mode & Resize Mode selects
        const modeGrid = document.createElement('div');
        modeGrid.className = 'img-studio-row-2';
        const cmWrap = document.createElement('label');
        cmWrap.className = 'img-studio-field';
        cmWrap.textContent = 'Control Mode';
        const cmSel = document.createElement('select');
        [['balanced', 'Balanced'], ['prompt_priority', 'Prompt Priority'], ['control_priority', 'Control Priority']].forEach(([val, lbl]) => {
            const o = document.createElement('option');
            o.value = val;
            o.textContent = lbl;
            cmSel.appendChild(o);
        });
        cmSel.value = u.control_mode || 'balanced';
        cmSel.addEventListener('change', () => { u.control_mode = cmSel.value; });
        cmWrap.appendChild(cmSel);
        const rmWrap = document.createElement('label');
        rmWrap.className = 'img-studio-field';
        rmWrap.textContent = 'Resize Mode';
        const rmSel = document.createElement('select');
        [['crop', 'Crop & Resize'], ['just_resize', 'Just Resize'], ['fill', 'Resize & Fill']].forEach(([val, lbl]) => {
            const o = document.createElement('option');
            o.value = val;
            o.textContent = lbl;
            rmSel.appendChild(o);
        });
        rmSel.value = u.resize_mode || 'crop';
        rmSel.addEventListener('change', () => { u.resize_mode = rmSel.value; });
        rmWrap.appendChild(rmSel);
        modeGrid.append(cmWrap, rmWrap);
        card.appendChild(modeGrid);
        host.appendChild(card);
    });
    imgStudioUpdateCnCount();
}
export function imgStudioAddCnRow() {
    return imgStudioAddCnUnit({});
}
export function imgStudioCollectLoras() {
    const out = [];
    document.querySelectorAll('#img_lora_rows .img-studio-lora-row').forEach((row) => {
        const en = row.querySelector('[data-role="lora-enabled"]');
        if (en && !en.checked)
            return;
        const n = row.querySelector('[data-role="lora-name"]');
        const w = row.querySelector('[data-role="lora-weight"]');
        const s0 = row.querySelector('[data-role="lora-start"]');
        const s1 = row.querySelector('[data-role="lora-end"]');
        if (n && n.value) {
            out.push({
                name: n.value,
                weight: imgStudioNumOr(w ? w.value : '1.0', 1.0),
                start_step: imgStudioNumOr(s0 ? s0.value : '0.0', 0.0),
                end_step: imgStudioNumOr(s1 ? s1.value : '1.0', 1.0),
            });
        }
    });
    return out;
}
export function imgStudioCanvasHasContent() {
    const c = document.getElementById('img_canvas');
    if (!c || c.width <= 0 || c.height <= 0)
        return false;
    const hasNonTransparent = (cv) => {
        if (!cv || cv.width <= 0 || cv.height <= 0)
            return false;
        const cx = cv.getContext('2d');
        if (!cx)
            return false;
        const data = cx.getImageData(0, 0, cv.width, cv.height).data;
        for (let i = 3; i < data.length; i += 4) {
            if (data[i] > 8)
                return true;
        }
        return false;
    };
    const extraRaster = state.imgStudioLayers.filter((l) => !l.isBase && (l.type === 'raster' || l.type === 'control') && l.visible && l.canvas);
    for (let i = 0; i < extraRaster.length; i++) {
        if (hasNonTransparent(extraRaster[i].canvas))
            return true;
    }
    const baseLayer = state.imgStudioLayers.find((l) => l.isBase);
    if (baseLayer && !baseLayer.visible)
        return false;
    if (state.imgStudioSourceAlphaMask && state.imgStudioSourceAlphaW === c.width && state.imgStudioSourceAlphaH === c.height)
        return true;
    const ctx = c.getContext('2d');
    if (!ctx)
        return false;
    const data = ctx.getImageData(0, 0, c.width, c.height).data;
    for (let i = 0; i < data.length; i += 4) {
        if (data[i + 3] > 8 && (data[i] < 252 || data[i + 1] < 252 || data[i + 2] < 252))
            return true;
    }
    return false;
}
export function imgStudioCanvasB64() {
    const c = document.getElementById('img_canvas');
    if (!c)
        return '';
    const extraVisible = state.imgStudioLayers.filter((l) => !l.isBase && l.type !== 'mask' && l.visible && (l.canvas || l.type === 'adjustment' || l.layerOp));
    if (extraVisible.length === 0) {
        const baseLayer = state.imgStudioLayers.find((l) => l.isBase);
        if (baseLayer && !baseLayer.visible) {
            const blank = document.createElement('canvas');
            blank.width = c.width;
            blank.height = c.height;
            const bctx = blank.getContext('2d');
            if (bctx)
                bctx.clearRect(0, 0, blank.width, blank.height);
            return blank.toDataURL('image/png');
        }
        return c.toDataURL('image/png');
    }
    const flat = document.createElement('canvas');
    flat.width = c.width;
    flat.height = c.height;
    const fctx = flat.getContext('2d');
    if (!fctx)
        return c.toDataURL('image/png');
    imgStudioDrawStackToCtx(fctx, c, flat.width, flat.height);
    return flat.toDataURL('image/png');
}
export function imgStudioRenderMaskOverlayNow() {
    const overlay = document.getElementById('img_mask_canvas');
    if (!overlay || !state.imgStudioMaskBuf)
        return;
    const octx = overlay.getContext('2d');
    if (!octx)
        return;
    octx.clearRect(0, 0, overlay.width, overlay.height);
    if (state.imgStudioBeforeCompareActive) {
        imgStudioUpdateMaskBadge();
        imgStudioUpdateCtaLabel();
        return;
    }
    const baseMaskLayer = state.imgStudioLayers.find((l) => l.isBaseMask);
    const extraMasks = state.imgStudioLayers.filter((l) => !l.isBaseMask && l.type === 'mask' && l.visible && l.canvas);
    if (!state.imgStudioMaskRawScratch)
        state.imgStudioMaskRawScratch = document.createElement('canvas');
    if (state.imgStudioMaskRawScratch.width !== overlay.width || state.imgStudioMaskRawScratch.height !== overlay.height) {
        state.imgStudioMaskRawScratch.width = overlay.width;
        state.imgStudioMaskRawScratch.height = overlay.height;
    }
    const rawMask = state.imgStudioMaskRawScratch;
    const rctx = rawMask.getContext('2d');
    if (rctx) {
        rctx.save();
        rctx.setTransform(1, 0, 0, 1, 0, 0);
        rctx.globalCompositeOperation = 'source-over';
        rctx.globalAlpha = 1.0;
        rctx.filter = 'none';
        rctx.clearRect(0, 0, rawMask.width, rawMask.height);
        const fEl = document.getElementById('img_mask_feather');
        const eEl = document.getElementById('img_mask_expand');
        const fPx = fEl ? Math.max(0, Math.min(64, parseFloat(fEl.value) || 0)) : 0;
        const ePx = eEl ? Math.max(-32, Math.min(32, parseFloat(eEl.value) || 0)) : 0;
        if (fPx > 0)
            rctx.filter = 'blur(' + (fPx * 0.5).toFixed(1) + 'px)';
        const morphDrawToRaw = (src, alpha) => {
            if (ePx === 0) {
                rctx.globalAlpha = alpha;
                rctx.drawImage(src, 0, 0);
                return;
            }
            const mw = rawMask.width;
            const mh = rawMask.height;
            const rad = Math.abs(Math.round(ePx));
            const grow = ePx > 0;
            const sCvs = document.createElement('canvas');
            sCvs.width = mw;
            sCvs.height = mh;
            const sCtx = sCvs.getContext('2d');
            if (!sCtx) {
                rctx.globalAlpha = alpha;
                rctx.drawImage(src, 0, 0);
                return;
            }
            sCtx.drawImage(src, 0, 0, mw, mh);
            const srcImg = sCtx.getImageData(0, 0, mw, mh);
            const sd = srcImg.data;
            const tmp = new Uint8Array(mw * mh);
            for (let y = 0; y < mh; y++) {
                const row = y * mw;
                for (let x = 0; x < mw; x++) {
                    let acc = grow ? 0 : 255;
                    const x0 = Math.max(0, x - rad);
                    const x1 = Math.min(mw - 1, x + rad);
                    for (let nx = x0; nx <= x1; nx++) {
                        const a = sd[(row + nx) * 4 + 3];
                        if (grow ? (a > acc) : (a < acc))
                            acc = a;
                    }
                    tmp[row + x] = acc;
                }
            }
            const outImg = sCtx.createImageData(mw, mh);
            const od = outImg.data;
            for (let x = 0; x < mw; x++) {
                for (let y = 0; y < mh; y++) {
                    let acc = grow ? 0 : 255;
                    const y0 = Math.max(0, y - rad);
                    const y1 = Math.min(mh - 1, y + rad);
                    for (let ny = y0; ny <= y1; ny++) {
                        const a = tmp[ny * mw + x];
                        if (grow ? (a > acc) : (a < acc))
                            acc = a;
                    }
                    if (acc > 0) {
                        const oi = (y * mw + x) * 4;
                        od[oi] = 255;
                        od[oi + 1] = 0;
                        od[oi + 2] = 0;
                        od[oi + 3] = acc;
                    }
                }
            }
            sCtx.putImageData(outImg, 0, 0);
            rctx.globalAlpha = alpha;
            rctx.drawImage(sCvs, 0, 0);
        };
        if (!baseMaskLayer || baseMaskLayer.visible) {
            morphDrawToRaw(state.imgStudioMaskBuf, baseMaskLayer ? Math.max(0, Math.min(1, baseMaskLayer.opacity)) : 1.0);
        }
        extraMasks.forEach((ml) => {
            morphDrawToRaw(ml.canvas, Math.max(0, Math.min(1, ml.opacity)));
        });
        rctx.filter = 'none';
        rctx.restore();
        octx.save();
        octx.drawImage(rawMask, 0, 0);
        octx.globalAlpha = 1.0;
        octx.globalCompositeOperation = 'source-in';
        octx.fillStyle = 'rgba(244, 63, 94, ' + state.imgStudioMaskOpacity.toFixed(2) + ')';
        octx.fillRect(0, 0, overlay.width, overlay.height);
        octx.restore();
        // Crisp outline around mask edges so AI/harmonize masks stand out visibly on any background.
        if (overlay.width > 2 && overlay.height > 2) {
            if (!state.imgStudioMaskRingScratch)
                state.imgStudioMaskRingScratch = document.createElement('canvas');
            if (state.imgStudioMaskRingScratch.width !== overlay.width || state.imgStudioMaskRingScratch.height !== overlay.height) {
                state.imgStudioMaskRingScratch.width = overlay.width;
                state.imgStudioMaskRingScratch.height = overlay.height;
            }
            const ring = state.imgStudioMaskRingScratch;
            const gctx = ring.getContext('2d');
            if (gctx) {
                gctx.save();
                gctx.setTransform(1, 0, 0, 1, 0, 0);
                gctx.globalCompositeOperation = 'source-over';
                gctx.globalAlpha = 1.0;
                gctx.clearRect(0, 0, ring.width, ring.height);
                gctx.drawImage(rawMask, -2, 0);
                gctx.drawImage(rawMask, 2, 0);
                gctx.drawImage(rawMask, 0, -2);
                gctx.drawImage(rawMask, 0, 2);
                gctx.globalCompositeOperation = 'destination-out';
                gctx.drawImage(rawMask, 0, 0);
                gctx.globalCompositeOperation = 'source-in';
                gctx.fillStyle = 'rgba(255, 228, 230, 0.95)';
                gctx.fillRect(0, 0, ring.width, ring.height);
                gctx.restore();
                octx.save();
                octx.drawImage(ring, 0, 0);
                octx.restore();
            }
        }
    }
    imgStudioUpdateMaskBadge();
    imgStudioUpdateCtaLabel();
}
export function imgStudioRenderMaskOverlay(immediate) {
    if (immediate || typeof requestAnimationFrame !== 'function') {
        if (state.imgStudioMaskOverlayRaf && typeof cancelAnimationFrame === 'function') {
            cancelAnimationFrame(state.imgStudioMaskOverlayRaf);
            state.imgStudioMaskOverlayRaf = 0;
        }
        imgStudioRenderMaskOverlayNow();
        return;
    }
    if (state.imgStudioMaskOverlayRaf)
        return;
    state.imgStudioMaskOverlayRaf = requestAnimationFrame(() => {
        state.imgStudioMaskOverlayRaf = 0;
        imgStudioRenderMaskOverlayNow();
    });
}
