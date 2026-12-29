import { reqJson } from '../../core/api-sse.js';
import { state } from '../../store/state.js';
import { IMG_STUDIO_AC_TAGS, imgStudioActiveModelInfo, imgStudioAddLoraRow, imgStudioChunkSizeForArch, imgStudioCloseModal, imgStudioIntOr, IMG_STUDIO_MAX_GALLERY, imgStudioNumOr, imgStudioOpenModal, imgStudioRecommendedForModel, imgStudioSetStatus, imgStudioSetWorkflow, imgStudioSyncArPills, imgStudioSyncSliderPair, imgStudioUpdateDimsAndTips, imgStudioUpdateLoraCount } from '../core/core.js';
import { imgStudioMkBtn } from '../core/payload-history.js';
import { imgStudioExpandWildcards } from '../edit/prompt-assist.js';
import { esvPortalOverlay } from '../../tabs/overview.js';

// C4: Interactive 18-keypoint Skeleton Pose Editor (zero neural weights)
export const IMG_STUDIO_POSE_NAMES = [
    'nose', 'neck', 'r_shoulder', 'r_elbow', 'r_wrist',
    'l_shoulder', 'l_elbow', 'l_wrist', 'r_hip', 'r_knee',
    'r_ankle', 'l_hip', 'l_knee', 'l_ankle', 'r_eye',
    'l_eye', 'r_ear', 'l_ear',
];
export const IMG_STUDIO_POSE_BONES = [
    [1, 2], [1, 5], [2, 3], [3, 4], [5, 6], [6, 7],
    [1, 8], [8, 9], [9, 10], [1, 11], [11, 12], [12, 13],
    [1, 0], [0, 14], [14, 16], [0, 15], [15, 17],
];
export const IMG_STUDIO_POSE_COLORS = [
    '#ff0000', '#ff5500', '#ffaa00', '#ffff00', '#aaff00', '#55ff00',
    '#00ff00', '#00ff55', '#00ffaa', '#00ffff', '#00aaff', '#0055ff',
    '#0000ff', '#5500ff', '#aa00ff', '#ff00ff', '#ff00aa', '#ff0055',
];
export function imgStudioDefaultPosePerson(offsetX) {
    const dx = Number(offsetX) || 0;
    return [
        [0.5 + dx, 0.14], [0.5 + dx, 0.25], [0.40 + dx, 0.27], [0.27 + dx, 0.29], [0.16 + dx, 0.30],
        [0.60 + dx, 0.27], [0.73 + dx, 0.29], [0.84 + dx, 0.30], [0.43 + dx, 0.50], [0.42 + dx, 0.69],
        [0.41 + dx, 0.88], [0.57 + dx, 0.50], [0.58 + dx, 0.69], [0.59 + dx, 0.88], [0.47 + dx, 0.11],
        [0.53 + dx, 0.11], [0.43 + dx, 0.13], [0.57 + dx, 0.13],
    ];
}
export function imgStudioRenderPoseMap(targetCanvas, people, showHandles, activePersonIdx) {
    if (!targetCanvas)
        return;
    const ctx = targetCanvas.getContext('2d');
    if (!ctx)
        return;
    const w = targetCanvas.width;
    const h = targetCanvas.height;
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, w, h);
    const lineW = Math.max(3, Math.round(Math.min(w, h) * 0.01));
    const dotR = Math.max(4, Math.round(Math.min(w, h) * 0.011));
    (people || []).forEach((pts, pIdx) => {
        if (!Array.isArray(pts) || pts.length < 18)
            return;
        IMG_STUDIO_POSE_BONES.forEach(([a, b], bi) => {
            const pa = pts[a];
            const pb = pts[b];
            if (!pa || !pb)
                return;
            ctx.save();
            ctx.strokeStyle = IMG_STUDIO_POSE_COLORS[bi % IMG_STUDIO_POSE_COLORS.length];
            ctx.globalAlpha = showHandles && pIdx !== activePersonIdx ? 0.55 : 0.92;
            ctx.lineWidth = lineW;
            ctx.lineCap = 'round';
            ctx.beginPath();
            ctx.moveTo(pa[0] * w, pa[1] * h);
            ctx.lineTo(pb[0] * w, pb[1] * h);
            ctx.stroke();
            ctx.restore();
        });
        pts.forEach((p, ki) => {
            if (!p)
                return;
            ctx.save();
            ctx.fillStyle = IMG_STUDIO_POSE_COLORS[ki % IMG_STUDIO_POSE_COLORS.length];
            ctx.beginPath();
            ctx.arc(p[0] * w, p[1] * h, showHandles && pIdx === activePersonIdx ? dotR + 1.5 : dotR, 0, Math.PI * 2);
            ctx.fill();
            if (showHandles && pIdx === activePersonIdx) {
                ctx.strokeStyle = '#ffffff';
                ctx.lineWidth = 1.25;
                ctx.stroke();
            }
            ctx.restore();
        });
    });
}
export function imgStudioSyncPosePersonSelect() {
    const sel = document.getElementById('img_pose_person_sel');
    if (!sel)
        return;
    sel.innerHTML = '';
    state.imgStudioPosePeople.forEach((_, idx) => {
        const o = document.createElement('option');
        o.value = String(idx);
        o.textContent = 'Person ' + (idx + 1);
        if (idx === state.imgStudioPoseActivePerson)
            o.selected = true;
        sel.appendChild(o);
    });
}
export function imgStudioOpenPoseEditor(unitId) {
    state.imgStudioPoseTargetUnitId = unitId || null;
    if (state.imgStudioPosePeople.length === 0)
        state.imgStudioPosePeople = [imgStudioDefaultPosePerson(0)];
    state.imgStudioPoseActivePerson = Math.max(0, Math.min(state.imgStudioPosePeople.length - 1, state.imgStudioPoseActivePerson));
    const wEl = document.getElementById('img_width');
    const hEl = document.getElementById('img_height');
    state.imgStudioPoseW = Math.max(64, Math.min(2048, imgStudioIntOr(wEl ? wEl.value : '512', 512)));
    state.imgStudioPoseH = Math.max(64, Math.min(2048, imgStudioIntOr(hEl ? hEl.value : '512', 512)));
    const pv = document.getElementById('img_pose_canvas');
    if (pv) {
        const aspect = state.imgStudioPoseW / state.imgStudioPoseH;
        if (aspect >= 1) {
            pv.width = 560;
            pv.height = Math.max(200, Math.round(560 / aspect));
        }
        else {
            pv.height = 560;
            pv.width = Math.max(200, Math.round(560 * aspect));
        }
        imgStudioRenderPoseMap(pv, state.imgStudioPosePeople, true, state.imgStudioPoseActivePerson);
    }
    imgStudioSyncPosePersonSelect();
    const modal = document.getElementById('img_pose_modal');
    if (modal)
        imgStudioOpenModal(modal, 'visible', document.getElementById('img_pose_close_btn'), () => imgStudioCloseModal(modal, 'visible'));
}
export function imgStudioExportPoseDataUrl() {
    const out = document.createElement('canvas');
    out.width = state.imgStudioPoseW;
    out.height = state.imgStudioPoseH;
    imgStudioRenderPoseMap(out, state.imgStudioPosePeople, false, -1);
    return out.toDataURL('image/png');
}
// C5: Regional Spatial Zones ([0,1] normalized)
export function imgStudioNormalizeZone(z) {
    const x1 = Math.max(0, Math.min(1, Math.min(imgStudioNumOr(z.x1, 0), imgStudioNumOr(z.x2, 1))));
    const y1 = Math.max(0, Math.min(1, Math.min(imgStudioNumOr(z.y1, 0), imgStudioNumOr(z.y2, 1))));
    const x2 = Math.max(x1 + 0.02, Math.min(1, Math.max(imgStudioNumOr(z.x1, 0), imgStudioNumOr(z.x2, 1))));
    const y2 = Math.max(y1 + 0.02, Math.min(1, Math.max(imgStudioNumOr(z.y1, 0), imgStudioNumOr(z.y2, 1))));
    return {
        x1: Math.min(0.98, x1),
        y1: Math.min(0.98, y1),
        x2: Math.min(1, x2),
        y2: Math.min(1, y2),
        prompt: String(z.prompt || ''),
        weight: Math.max(0, Math.min(2, imgStudioNumOr(z.weight, 1.0))),
        feather: Math.max(0, Math.min(0.5, imgStudioNumOr(z.feather, 0.05))),
    };
}
export function imgStudioRenderZonesOverlay(tempRect) {
    const ov = document.getElementById('img_zones_overlay');
    if (!ov)
        return;
    const ctx = ov.getContext('2d');
    if (!ctx)
        return;
    ctx.clearRect(0, 0, ov.width, ov.height);
    const drawBox = (x1, y1, x2, y2, color, label) => {
        const px = x1 * ov.width;
        const py = y1 * ov.height;
        const pw = (x2 - x1) * ov.width;
        const ph = (y2 - y1) * ov.height;
        ctx.save();
        ctx.fillStyle = color;
        ctx.globalAlpha = 0.16;
        ctx.fillRect(px, py, pw, ph);
        ctx.globalAlpha = 0.9;
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.setLineDash([6, 4]);
        ctx.strokeRect(px, py, pw, ph);
        ctx.setLineDash([]);
        if (label) {
            ctx.font = 'bold 12px monospace';
            ctx.fillStyle = color;
            ctx.fillText(label, px + 6, Math.max(14, py + 14));
        }
        ctx.restore();
    };
    state.imgStudioZones.forEach((z, idx) => {
        drawBox(z.x1, z.y1, z.x2, z.y2, z.color, 'Z' + (idx + 1) + ' (' + z.weight.toFixed(1) + ')');
    });
    if (tempRect)
        drawBox(tempRect.x1, tempRect.y1, tempRect.x2, tempRect.y2, '#38bdf8', 'New Zone');
}
export function imgStudioRenderZonesList() {
    const host = document.getElementById('img_zones_list');
    const cnt = document.getElementById('img_zones_count');
    if (cnt)
        cnt.textContent = String(state.imgStudioZones.length);
    if (!host)
        return;
    host.innerHTML = '';
    state.imgStudioZones.forEach((z, idx) => {
        const row = document.createElement('div');
        row.className = 'img-studio-zone-row';
        const top = document.createElement('div');
        top.className = 'img-studio-layer-top';
        const sw = document.createElement('span');
        sw.className = 'img-studio-zone-swatch';
        sw.style.background = z.color;
        const lbl = document.createElement('span');
        lbl.className = 'mono';
        lbl.textContent = 'Zone ' + (idx + 1) + ' [' + z.x1.toFixed(2) + ',' + z.y1.toFixed(2) + ' → ' + z.x2.toFixed(2) + ',' + z.y2.toFixed(2) + ']';
        lbl.style.flex = '1';
        const del = imgStudioMkBtn('×', 'sm', () => {
            state.imgStudioZones = state.imgStudioZones.filter((x) => x.id !== z.id);
            imgStudioRenderZonesList();
            imgStudioRenderZonesOverlay();
        });
        top.append(sw, lbl, del);
        const promptInp = document.createElement('input');
        promptInp.type = 'text';
        promptInp.placeholder = 'Prompt for this spatial zone...';
        promptInp.value = z.prompt;
        promptInp.addEventListener('input', () => { z.prompt = promptInp.value; });
        const metaRow = document.createElement('div');
        metaRow.className = 'img-studio-row-2-tight';
        const wLbl = document.createElement('label');
        wLbl.className = 'ctrl-group';
        wLbl.textContent = 'Weight ';
        const wInp = document.createElement('input');
        wInp.type = 'number';
        wInp.min = '0';
        wInp.max = '2';
        wInp.step = '0.1';
        wInp.value = String(z.weight);
        wInp.style.width = '58px';
        wInp.addEventListener('input', () => {
            z.weight = Math.max(0, Math.min(2, imgStudioNumOr(wInp.value, 1.0)));
            imgStudioRenderZonesOverlay();
        });
        wLbl.appendChild(wInp);
        const fLbl = document.createElement('label');
        fLbl.className = 'ctrl-group';
        fLbl.textContent = 'Feather ';
        const fInp = document.createElement('input');
        fInp.type = 'number';
        fInp.min = '0';
        fInp.max = '0.5';
        fInp.step = '0.02';
        fInp.value = String(z.feather);
        fInp.style.width = '58px';
        fInp.addEventListener('input', () => {
            z.feather = Math.max(0, Math.min(0.5, imgStudioNumOr(fInp.value, 0.05)));
        });
        fLbl.appendChild(fInp);
        metaRow.append(wLbl, fLbl);
        row.append(top, promptInp, metaRow);
        host.appendChild(row);
    });
}
// C7: Session-only in-memory gallery pin (zero client disk storage)
export const imgStudioSessionGallery = new Map();
export function imgStudioIdbSaveEntry(entry) {
    if (!state.imgStudioGalleryPersist || !entry || !entry.id)
        return Promise.resolve();
    if (imgStudioSessionGallery.has(entry.id))
        imgStudioSessionGallery.delete(entry.id);
    imgStudioSessionGallery.set(entry.id, entry);
    while (imgStudioSessionGallery.size > IMG_STUDIO_MAX_GALLERY) {
        const oldestKey = imgStudioSessionGallery.keys().next().value;
        if (oldestKey === undefined)
            break;
        imgStudioSessionGallery.delete(oldestKey);
    }
    return Promise.resolve();
}
export function imgStudioIdbLoadAll() {
    return Promise.resolve(Array.from(imgStudioSessionGallery.values()));
}
export function imgStudioIdbClearAll() {
    imgStudioSessionGallery.clear();
    return Promise.resolve();
}
// C9: Saved Recipes (in-memory session JSON only — zero disk storage, never image bytes)
export function imgStudioSanitizeRecipeParams(raw) {
    const out = {};
    const allow = ['prompt', 'negative_prompt', 'width', 'height', 'steps', 'cfg_scale', 'seed', 'sampler', 'scheduler', 'guidance_mode', 'cache_mode', 'attn_backend', 'clip_skip', 'rescale_phi', 'loras', 'arch', 'variation_seed', 'variation_strength', 'mimic_scale', 'percentile', 'spectral_balance', 'soft_blend', 'blur_contrast_scale', 'token_merge_ratio', 'color_match', 'stages', 'tiled_upscale', 'regional_zones', 't2i_adapters', 'ip_adapters', 'control_lora'];
    allow.forEach((k) => {
        if (raw && raw[k] !== undefined)
            out[k] = raw[k];
    });
    return out;
}
export function imgStudioLoadRecipes() {
    imgStudioRenderRecipesSelect();
}
export function imgStudioSaveRecipesStorage() {
    // Intentionally session-only in memory to preserve stateless Image Studio contract.
}
export function imgStudioRenderRecipesSelect() {
    const sel = document.getElementById('img_recipe_select');
    const cnt = document.getElementById('img_recipes_count');
    if (cnt)
        cnt.textContent = String(state.imgStudioRecipes.length);
    if (!sel)
        return;
    const prev = sel.value;
    sel.innerHTML = '';
    if (state.imgStudioRecipes.length === 0) {
        const o = document.createElement('option');
        o.value = '';
        o.textContent = '(no recipes)';
        sel.appendChild(o);
        return;
    }
    state.imgStudioRecipes.forEach((r, idx) => {
        const o = document.createElement('option');
        o.value = String(idx);
        o.textContent = r.name + (r.params && r.params.arch ? (' [' + r.params.arch + ']') : '');
        sel.appendChild(o);
    });
    if (prev && parseInt(prev, 10) < state.imgStudioRecipes.length)
        sel.value = prev;
}
export function imgStudioApplyRecipe(recipe) {
    if (!recipe || !recipe.params)
        return;
    const p = recipe.params;
    const set = (id, rangeId, v) => {
        const el = document.getElementById(id);
        if (el && v !== undefined && v !== null) {
            el.value = String(v);
            if (rangeId)
                imgStudioSyncSliderPair(rangeId, id, true);
        }
    };
    const setChk = (id, v) => {
        const el = document.getElementById(id);
        if (el && v !== undefined)
            el.checked = !!v;
    };
    set('img_prompt', '', p.prompt);
    set('img_neg_prompt', '', p.negative_prompt);
    if (p.width !== undefined && p.width !== null) {
        set('img_width', '', p.width);
        state.imgStudioUserEditedDims = true;
    }
    if (p.height !== undefined && p.height !== null) {
        set('img_height', '', p.height);
        state.imgStudioUserEditedDims = true;
    }
    set('img_steps', 'img_steps_range', p.steps);
    set('img_cfg', 'img_cfg_range', p.cfg_scale);
    set('img_sampler', '', p.sampler);
    set('img_scheduler', '', p.scheduler);
    set('img_guidance_mode', '', p.guidance_mode);
    set('img_cache_mode', '', p.cache_mode);
    set('img_attn_backend', '', p.attn_backend);
    set('img_clip_skip', '', p.clip_skip);
    set('img_rescale_phi', '', p.rescale_phi);
    set('img_var_seed', '', p.variation_seed);
    set('img_var_strength', '', p.variation_strength);
    set('img_mimic_scale', '', p.mimic_scale);
    set('img_clamp_percentile', '', p.percentile);
    set('img_blur_contrast_scale', '', p.blur_contrast_scale);
    set('img_token_merge_ratio', '', p.token_merge_ratio);
    set('img_color_match', '', p.color_match || 'none');
    setChk('img_soft_blend', p.soft_blend);
    if (p.spectral_balance) {
        setChk('img_spec_enable', true);
        set('img_spec_b1', '', p.spectral_balance.b1);
        set('img_spec_b2', '', p.spectral_balance.b2);
        set('img_spec_s1', '', p.spectral_balance.s1);
        set('img_spec_s2', '', p.spectral_balance.s2);
    }
    else {
        setChk('img_spec_enable', false);
    }
    if (Array.isArray(p.loras)) {
        const host = document.getElementById('img_lora_rows');
        if (host)
            host.innerHTML = '';
        p.loras.forEach((lr) => {
            if (lr && lr.name) {
                imgStudioAddLoraRow(lr.name);
                const rows = host ? host.querySelectorAll('.img-studio-lora-row') : [];
                const last = rows[rows.length - 1];
                if (last && lr.weight !== undefined) {
                    const wInp = last.querySelector('[data-role="lora-weight"]');
                    if (wInp) {
                        wInp.value = String(lr.weight);
                        wInp.dispatchEvent(new Event('input'));
                    }
                }
                if (last && lr.start_step !== undefined) {
                    const s0 = last.querySelector('[data-role="lora-start"]');
                    if (s0)
                        s0.value = String(lr.start_step);
                }
                if (last && lr.end_step !== undefined) {
                    const s1 = last.querySelector('[data-role="lora-end"]');
                    if (s1)
                        s1.value = String(lr.end_step);
                }
            }
        });
        imgStudioUpdateLoraCount();
    }
    if (p.seed !== undefined)
        set('img_seed', '', p.seed);
    imgStudioSyncArPills();
    imgStudioUpdateDimsAndTips();
    imgStudioUpdateWildcardPreview();
    imgStudioScheduleTokenCount();
    imgStudioSetStatus('applied recipe "' + recipe.name + '"', undefined, false);
}
// C10: Live Prompt Token Counter Badge & Wildcard Preview Pill
export function imgStudioUpdateWildcardPreview() {
    const pill = document.getElementById('img_wildcard_preview');
    const ta = document.getElementById('img_prompt');
    if (!pill || !ta)
        return;
    const raw = ta.value || '';
    if (!/\{[^{}|]+\|[^{}]+\}/.test(raw)) {
        pill.classList.remove('visible');
        pill.textContent = '';
        return;
    }
    const seedRaw = imgStudioIntOr((document.getElementById('img_seed') || {}).value, -1);
    const seedVal = seedRaw >= 0 ? seedRaw : 1;
    pill.textContent = 'Preview (seed ' + seedVal + '): ' + imgStudioExpandWildcards(raw, seedVal);
    pill.classList.add('visible');
}
export function imgStudioScheduleTokenCount() {
    if (state.imgStudioTokenTimer)
        clearTimeout(state.imgStudioTokenTimer);
    state.imgStudioTokenTimer = setTimeout(async () => {
        const seq = ++state.imgStudioTokenSeq;
        const ta = document.getElementById('img_prompt');
        const badge = document.getElementById('img_token_badge');
        if (!ta || !badge)
            return;
        const info = imgStudioActiveModelInfo();
        const defaultChunkSz = imgStudioChunkSizeForArch(info.arch);
        const text = ta.value || '';
        if (!text.trim()) {
            badge.textContent = '0 / ' + defaultChunkSz + ' (chunk 1)';
            badge.classList.remove('warn');
            return;
        }
        try {
            const res = await reqJson('/v1/image/tokenize', 'POST', JSON.stringify({ prompt: text, model: info.name }));
            if (seq !== state.imgStudioTokenSeq)
                return;
            if (res && typeof res.total_tokens === 'number') {
                const chunkSz = Math.max(1, imgStudioIntOr(res.chunk_size, defaultChunkSz));
                const chunks = Math.max(1, imgStudioIntOr(res.chunk_count, Math.ceil(res.total_tokens / chunkSz)));
                badge.textContent = res.total_tokens + ' / ' + chunkSz + ' (chunk ' + chunks + ')';
                badge.classList.toggle('warn', chunks > 1);
                return;
            }
        }
        catch (_e) {
            if (seq !== state.imgStudioTokenSeq)
                return;
        }
        const est = Math.max(1, text.trim().split(/[\s,]+/).filter(Boolean).length);
        const chunks = Math.max(1, Math.ceil(est / defaultChunkSz));
        badge.textContent = '~' + est + ' / ' + defaultChunkSz + ' (chunk ' + chunks + ')';
        badge.classList.toggle('warn', chunks > 1);
    }, 250);
}
// C8: Inline Prompt & Asset Autocomplete
export function imgStudioHideAutocomplete() {
    const popup = document.getElementById('img_ac_popup');
    if (popup)
        popup.classList.remove('visible');
    state.imgStudioAcMatches = [];
    state.imgStudioAcIndex = -1;
    state.imgStudioAcTarget = null;
    state.imgStudioAcRange = null;
}
export function imgStudioShowAutocomplete(ta) {
    const popup = document.getElementById('img_ac_popup');
    if (!popup || !ta)
        return;
    const pos = ta.selectionStart || 0;
    const before = ta.value.slice(0, pos);
    let matches = [];
    let startIdx = pos;
    const loraM = before.match(/<lora:([^\s>:]*)$/i);
    if (loraM) {
        const needle = loraM[1].toLowerCase();
        startIdx = pos - loraM[0].length;
        const loras = (state.imgStudioAssets && Array.isArray(state.imgStudioAssets.loras)) ? state.imgStudioAssets.loras : [];
        matches = loras.filter((l) => String(l.name || '').toLowerCase().includes(needle)).slice(0, 10).map((l) => ({
            insert: '<lora:' + l.name + ':0.8>',
            label: l.name,
            cat: 'lora',
        }));
    }
    else {
        const tokM = before.match(/([a-zA-Z0-9_-]{2,})$/);
        if (!tokM) {
            imgStudioHideAutocomplete();
            return;
        }
        const needle = tokM[1].toLowerCase();
        startIdx = pos - tokM[1].length;
        const embs = (state.imgStudioAssets && Array.isArray(state.imgStudioAssets.embeddings)) ? state.imgStudioAssets.embeddings : [];
        embs.forEach((e) => {
            const nm = String(e.trigger || e.name || '');
            if (nm && nm.toLowerCase().includes(needle))
                matches.push({ insert: nm, label: nm, cat: 'embedding' });
        });
        IMG_STUDIO_AC_TAGS.forEach((t) => {
            if (t.val.toLowerCase().includes(needle))
                matches.push({ insert: t.val, label: t.val, cat: t.cat });
        });
        matches = matches.slice(0, 10);
    }
    if (matches.length === 0) {
        imgStudioHideAutocomplete();
        return;
    }
    state.imgStudioAcMatches = matches;
    state.imgStudioAcIndex = 0;
    state.imgStudioAcTarget = ta;
    state.imgStudioAcRange = [startIdx, pos];
    popup.innerHTML = '';
    matches.forEach((m, idx) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'img-studio-ac-item' + (idx === 0 ? ' active' : '');
        const lbl = document.createElement('span');
        lbl.textContent = m.label;
        const cat = document.createElement('span');
        cat.className = 'img-studio-ac-cat';
        cat.textContent = m.cat;
        btn.append(lbl, cat);
        btn.addEventListener('mousedown', (ev) => {
            ev.preventDefault();
            imgStudioAcceptAutocomplete(idx);
        });
        popup.appendChild(btn);
    });
    esvPortalOverlay(popup);
    popup.classList.add('visible');
    const rect = ta.getBoundingClientRect();
    const popW = Math.min(popup.offsetWidth || 260, window.innerWidth - 16);
    const popH = Math.min(popup.offsetHeight || 160, window.innerHeight - 16);
    const left = Math.max(8, Math.min(window.innerWidth - popW - 8, rect.left));
    const roomBelow = window.innerHeight - rect.bottom - 8;
    const top = (roomBelow >= popH || rect.top < popH + 8)
        ? Math.max(8, Math.min(window.innerHeight - popH - 8, rect.bottom + 4))
        : Math.max(8, rect.top - popH - 4);
    popup.style.left = left + 'px';
    popup.style.top = top + 'px';
}
export function imgStudioAcceptAutocomplete(idx) {
    if (!state.imgStudioAcTarget || !state.imgStudioAcRange)
        return;
    const m = state.imgStudioAcMatches[idx];
    if (!m)
        return;
    const ta = state.imgStudioAcTarget;
    const [s, e] = state.imgStudioAcRange;
    ta.value = ta.value.slice(0, s) + m.insert + ta.value.slice(e);
    const caret = s + m.insert.length;
    ta.selectionStart = caret;
    ta.selectionEnd = caret;
    ta.focus();
    imgStudioHideAutocomplete();
    imgStudioUpdateWildcardPreview();
    imgStudioScheduleTokenCount();
}
// C6: Contact-Sheet PNG Export
export async function imgStudioBuildContactSheet(cellsData) {
    if (!Array.isArray(cellsData) || cellsData.length === 0)
        return null;
    const zKeys = [];
    const byZ = {};
    cellsData.forEach((c) => {
        const zk = c.zLabel || '';
        if (!byZ[zk]) {
            byZ[zk] = [];
            zKeys.push(zk);
        }
        byZ[zk].push(c);
    });
    const thumb = 256;
    const pad = 12;
    const labelH = 22;
    const zHeaderH = 28;
    const maxCols = Math.max(...zKeys.map((zk) => Math.max(...byZ[zk].map((c) => c.xi + 1))));
    const totalRows = zKeys.reduce((acc, zk) => acc + Math.max(...byZ[zk].map((c) => c.yi + 1)), 0);
    const sheetW = pad + maxCols * (thumb + pad);
    const sheetH = pad + zKeys.length * zHeaderH + totalRows * (thumb + labelH + pad);
    const out = document.createElement('canvas');
    out.width = sheetW;
    out.height = sheetH;
    const ctx = out.getContext('2d');
    if (!ctx)
        return null;
    ctx.fillStyle = '#0b0e14';
    ctx.fillRect(0, 0, sheetW, sheetH);
    ctx.font = 'bold 13px monospace';
    let curY = pad;
    for (const zk of zKeys) {
        if (zk) {
            ctx.fillStyle = '#7dd3fc';
            ctx.fillText(zk, pad, curY + 18);
            curY += zHeaderH;
        }
        const slice = byZ[zk];
        const rowsInSlice = Math.max(...slice.map((c) => c.yi + 1));
        for (const c of slice) {
            const cx = pad + c.xi * (thumb + pad);
            const cy = curY + c.yi * (thumb + labelH + pad);
            ctx.fillStyle = '#151a24';
            ctx.fillRect(cx, cy, thumb, thumb);
            if (c.uri) {
                try {
                    const im = new Image();
                    await new Promise((res, rej) => { im.onload = res; im.onerror = rej; im.src = c.uri; });
                    const sc = Math.min(thumb / im.width, thumb / im.height);
                    const dw = im.width * sc;
                    const dh = im.height * sc;
                    ctx.drawImage(im, cx + (thumb - dw) / 2, cy + (thumb - dh) / 2, dw, dh);
                }
                catch (_e) { }
            }
            ctx.fillStyle = '#e5e7eb';
            ctx.font = '11px monospace';
            ctx.fillText(String(c.label || '').slice(0, 34), cx + 2, cy + thumb + 15);
        }
        curY += rowsInSlice * (thumb + labelH + pad);
    }
    return out;
}
export function imgStudioUpdateTiledBadge() {
    const chk = document.getElementById('img_tiled_enable');
    const b = document.getElementById('img_tiled_badge');
    const sc = document.getElementById('img_tiled_scale');
    if (b)
        b.textContent = (chk && chk.checked) ? ((sc ? sc.value : '2') + '×') : 'off';
}
export function imgStudioApplyQualityProfile(profile) {
    const info = imgStudioActiveModelInfo();
    const rec = imgStudioRecommendedForModel(info.name, info.rawArch || info.arch);
    const set = (id, rangeId, v) => {
        const el = document.getElementById(id);
        if (el) {
            el.value = String(v);
            if (rangeId)
                imgStudioSyncSliderPair(rangeId, id, true);
        }
    };
    const setChk = (id, v) => {
        const el = document.getElementById(id);
        if (el)
            el.checked = !!v;
    };
    const recSteps = (Number.isFinite(Number(rec.steps)) && Number(rec.steps) > 0) ? Math.round(Number(rec.steps)) : 8;
    const recCfg = Number.isFinite(Number(rec.cfg_scale))
        ? Number(rec.cfg_scale)
        : (Number.isFinite(Number(rec.cfg)) ? Number(rec.cfg) : 1.0);
    if (profile === 'draft') {
        set('img_steps', 'img_steps_range', Math.min(recSteps, 6));
        set('img_cfg', 'img_cfg_range', 1.0);
        set('img_guidance_mode', '', 'cfg');
        set('img_token_merge_ratio', '', 0.35);
        setChk('img_spec_enable', false);
        setChk('img_tiled_enable', false);
    }
    else if (profile === 'balanced') {
        set('img_steps', 'img_steps_range', recSteps);
        set('img_cfg', 'img_cfg_range', recCfg);
        set('img_guidance_mode', '', 'cfg');
        set('img_token_merge_ratio', '', 0);
        setChk('img_spec_enable', false);
        setChk('img_tiled_enable', false);
    }
    else if (profile === 'high') {
        set('img_steps', 'img_steps_range', Math.max(recSteps, 24));
        set('img_cfg', 'img_cfg_range', Math.max(recCfg, 3.5));
        set('img_guidance_mode', '', 'apg');
        set('img_token_merge_ratio', '', 0);
        setChk('img_spec_enable', true);
        setChk('img_tiled_enable', false);
    }
    else if (profile === 'ultra_tiled') {
        let switchedMsg = '';
        if (state.imgStudioWorkflow === 'txt2img') {
            imgStudioSetWorkflow('img2img');
            switchedMsg = ' (switched to img2img for tiled 2×)';
        }
        set('img_steps', 'img_steps_range', Math.max(recSteps, 24));
        set('img_cfg', 'img_cfg_range', Math.max(recCfg, 3.5));
        set('img_guidance_mode', '', 'cfg');
        set('img_token_merge_ratio', '', 0);
        setChk('img_spec_enable', true);
        setChk('img_tiled_enable', true);
        set('img_tiled_scale', '', 2.0);
        document.querySelectorAll('#img_quality_profiles [data-quality-profile]').forEach((b) => {
            b.classList.toggle('active', b.getAttribute('data-quality-profile') === profile);
        });
        imgStudioUpdateTiledBadge();
        imgStudioUpdateDimsAndTips();
        imgStudioSetStatus('quality profile: ' + profile + switchedMsg, undefined, false);
        return;
    }
    document.querySelectorAll('#img_quality_profiles [data-quality-profile]').forEach((b) => {
        b.classList.toggle('active', b.getAttribute('data-quality-profile') === profile);
    });
    imgStudioUpdateTiledBadge();
    imgStudioUpdateDimsAndTips();
    imgStudioSetStatus('quality profile: ' + profile, undefined, false);
}
export function imgStudioPopulateAbModal() {
    const selA = document.getElementById('img_ab_sel_a');
    const selB = document.getElementById('img_ab_sel_b');
    if (!selA || !selB)
        return;
    const fill = (sel, defIdx) => {
        sel.innerHTML = '';
        state.imgStudioGallery.forEach((e, i) => {
            const o = document.createElement('option');
            o.value = String(i);
            o.textContent = '#' + (i + 1) + ' · seed ' + (e.seed !== null ? e.seed : '?') + (e.meta && e.meta.model ? (' · ' + e.meta.model) : '');
            if (i === defIdx)
                o.selected = true;
            sel.appendChild(o);
        });
    };
    const aIdx = Math.max(0, state.imgStudioSelectedGalleryIdx);
    const bIdx = Math.min(state.imgStudioGallery.length - 1, aIdx === 0 ? 1 : 0);
    fill(selA, aIdx);
    fill(selB, bIdx);
    imgStudioSyncAbPanes();
}
export function imgStudioSyncAbPanes() {
    const sync = (selId, imgId, metaId) => {
        const sel = document.getElementById(selId);
        const im = document.getElementById(imgId);
        const mt = document.getElementById(metaId);
        const idx = sel ? parseInt(sel.value, 10) : -1;
        const entry = (idx >= 0 && idx < state.imgStudioGallery.length) ? state.imgStudioGallery[idx] : null;
        if (im)
            im.src = entry ? entry.uri : '';
        if (mt)
            mt.textContent = entry ? JSON.stringify({ meta: entry.meta, prompt: entry.params ? entry.params.prompt : '', tags: entry.tags || [] }, null, 2) : '';
    };
    sync('img_ab_sel_a', 'img_ab_img_a', 'img_ab_meta_a');
    sync('img_ab_sel_b', 'img_ab_img_b', 'img_ab_meta_b');
}
