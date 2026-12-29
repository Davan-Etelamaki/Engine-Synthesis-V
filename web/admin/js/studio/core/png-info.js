import { state } from '../../store/state.js';
import { imgStudioLoadDataUrlOntoCanvas } from './canvas-tools.js';
import { imgStudioRefreshPromptMeta, imgStudioSetStatus, imgStudioSetWorkflow, imgStudioSyncSliderPair, imgStudioUpdateTopBarAndCaps } from './core.js';

// ---------- Pure-JS PNG tEXt Chunk Reader ----------
export function imgStudioReadPngTextChunks(bytes) {
    const out = {};
    if (!bytes || bytes.length < 8)
        return out;
    const sig = [137, 80, 78, 71, 13, 10, 26, 10];
    for (let i = 0; i < 8; i++) {
        if (bytes[i] !== sig[i])
            return out;
    }
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    let off = 8;
    const dec = (typeof TextDecoder !== 'undefined') ? new TextDecoder('utf-8', { fatal: false }) : null;
    while (off + 8 <= bytes.length) {
        const len = dv.getUint32(off, false);
        const type = String.fromCharCode(bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]);
        const dataStart = off + 8;
        const dataEnd = dataStart + len;
        if (len > bytes.length || dataEnd + 4 > bytes.length)
            break;
        if (type === 'tEXt' && len > 0) {
            let nulIdx = -1;
            for (let j = dataStart; j < dataEnd; j++) {
                if (bytes[j] === 0) {
                    nulIdx = j;
                    break;
                }
            }
            if (nulIdx > dataStart) {
                const kwSlice = bytes.subarray(dataStart, nulIdx);
                const valSlice = bytes.subarray(nulIdx + 1, dataEnd);
                let kw = '';
                for (let k = 0; k < kwSlice.length; k++)
                    kw += String.fromCharCode(kwSlice[k]);
                let val = '';
                for (let k = 0; k < valSlice.length; k++)
                    val += String.fromCharCode(valSlice[k]);
                out[kw] = val;
            }
        }
        else if (type === 'iTXt' && len > 5) {
            let nulIdx = -1;
            for (let j = dataStart; j < dataEnd; j++) {
                if (bytes[j] === 0) {
                    nulIdx = j;
                    break;
                }
            }
            if (nulIdx > dataStart && nulIdx + 2 < dataEnd) {
                const compFlag = bytes[nulIdx + 1];
                if (compFlag === 0) {
                    let pos = nulIdx + 3;
                    while (pos < dataEnd && bytes[pos] !== 0)
                        pos++;
                    pos++;
                    while (pos < dataEnd && bytes[pos] !== 0)
                        pos++;
                    pos++;
                    if (pos <= dataEnd) {
                        let kw = '';
                        for (let k = dataStart; k < nulIdx; k++)
                            kw += String.fromCharCode(bytes[k]);
                        const valSlice = bytes.subarray(pos, dataEnd);
                        const val = dec ? dec.decode(valSlice) : Array.from(valSlice).map((b) => String.fromCharCode(b)).join('');
                        out[kw] = val;
                    }
                }
            }
        }
        else if (type === 'IEND') {
            break;
        }
        off = dataEnd + 4;
    }
    return out;
}
export function imgStudioParsePngParamsText(raw) {
    const parsed = { prompt: '', negative_prompt: '', fields: {} };
    const s = String(raw || '').trim();
    if (!s)
        return parsed;
    if (s.startsWith('{')) {
        try {
            const j = JSON.parse(s);
            if (j && typeof j === 'object') {
                if (j.prompt)
                    parsed.prompt = String(j.prompt);
                if (j.negative_prompt)
                    parsed.negative_prompt = String(j.negative_prompt);
                Object.keys(j).forEach((k) => {
                    if (k !== 'prompt' && k !== 'negative_prompt' && (typeof j[k] === 'string' || typeof j[k] === 'number')) {
                        parsed.fields[k.toLowerCase()] = String(j[k]);
                    }
                });
                return parsed;
            }
        }
        catch (_e) { }
    }
    const lines = s.split(/\r?\n/);
    const promptLines = [];
    let inNeg = false;
    let negLines = [];
    let kvLine = '';
    for (let i = 0; i < lines.length; i++) {
        const ln = lines[i];
        if (ln.startsWith('Negative prompt:')) {
            inNeg = true;
            negLines.push(ln.slice('Negative prompt:'.length).trim());
        }
        else if (/^Steps:\s*\d+/i.test(ln) || (i === lines.length - 1 && /^(Steps|Sampler|Schedule\s*type|Scheduler|CFG\s*scale|Seed|Size|Model|Denoising\s*strength)\s*:/i.test(ln))) {
            kvLine = ln;
            inNeg = false;
        }
        else if (inNeg) {
            negLines.push(ln);
        }
        else {
            promptLines.push(ln);
        }
    }
    parsed.prompt = promptLines.join('\n').trim();
    parsed.negative_prompt = negLines.join('\n').trim();
    if (kvLine) {
        kvLine.split(',').forEach((pair) => {
            const ci = pair.indexOf(':');
            if (ci <= 0)
                return;
            const k = pair.slice(0, ci).trim().toLowerCase().replace(/\s+/g, '_');
            const v = pair.slice(ci + 1).trim();
            if (k && v)
                parsed.fields[k] = v;
        });
    }
    return parsed;
}
export function imgStudioDisplayPngInfo(dataUrl, chunks) {
    const wrap = document.getElementById('img_png_preview_wrap');
    const im = document.getElementById('img_png_preview_img');
    const pills = document.getElementById('img_png_kv_pills');
    const rawPre = document.getElementById('img_png_raw_text');
    const rawParams = chunks['parameters'] || '';
    const parsed = imgStudioParsePngParamsText(rawParams);
    state.imgStudioPngInfo = { dataUrl: dataUrl, chunks: chunks, parsed: parsed };
    if (im)
        im.src = dataUrl;
    if (wrap)
        wrap.style.display = 'grid';
    if (pills) {
        pills.innerHTML = '';
        const addPill = (k, v) => {
            const sp = document.createElement('span');
            sp.className = 'img-studio-kv-pill';
            const b = document.createElement('b');
            b.textContent = k + ':';
            sp.append(b, document.createTextNode(' ' + v));
            pills.appendChild(sp);
        };
        if (parsed.prompt)
            addPill('prompt', parsed.prompt.slice(0, 60) + (parsed.prompt.length > 60 ? '…' : ''));
        Object.keys(parsed.fields).forEach((k) => addPill(k, parsed.fields[k]));
        if (pills.children.length === 0)
            addPill('info', Object.keys(chunks).length > 0 ? ('chunks: ' + Object.keys(chunks).join(', ')) : 'No tEXt metadata found');
    }
    if (rawPre) {
        if (rawParams)
            rawPre.textContent = rawParams;
        else if (Object.keys(chunks).length > 0)
            rawPre.textContent = JSON.stringify(chunks, null, 2);
        else
            rawPre.textContent = 'No PNG tEXt "parameters" chunk found in this file.';
    }
    ['img_png_send_txt2img_btn', 'img_png_send_img2img_btn', 'img_png_send_inpaint_btn'].forEach((id) => {
        const b = document.getElementById(id);
        if (b)
            b.disabled = false;
    });
}
export function imgStudioApplyPngInfoToWorkflow(wf) {
    if (!state.imgStudioPngInfo)
        return;
    const p = state.imgStudioPngInfo.parsed || { prompt: '', negative_prompt: '', fields: {} };
    const f = p.fields || {};
    const setV = (id, rangeId, v) => {
        const el = document.getElementById(id);
        if (el && v !== undefined && v !== '') {
            el.value = String(v);
            if (rangeId)
                imgStudioSyncSliderPair(rangeId, id, true);
        }
    };
    if (p.prompt) {
        setV('img_prompt', '', p.prompt);
        imgStudioRefreshPromptMeta();
    }
    if (p.negative_prompt)
        setV('img_neg_prompt', '', p.negative_prompt);
    if (f.steps)
        setV('img_steps', 'img_steps_range', f.steps);
    if (f.cfg_scale || f.cfg)
        setV('img_cfg', 'img_cfg_range', f.cfg_scale || f.cfg);
    if (f.seed)
        setV('img_seed', '', f.seed);
    const setSelectOptSafe = (selId, rawVal) => {
        const sel = document.getElementById(selId);
        if (!sel || !rawVal)
            return;
        const low = String(rawVal).trim().toLowerCase();
        const norm = low.replace(/\+\+/g, 'pp').replace(/[\s-]+/g, '_');
        const hit = Array.from(sel.options).find((o) => {
            const ov = String(o.value || '').trim().toLowerCase();
            const ot = String(o.textContent || '').trim().toLowerCase();
            return ov === low || ov === norm || ot === low;
        });
        if (hit && !hit.disabled)
            sel.value = hit.value;
    };
    if (f.sampler)
        setSelectOptSafe('img_sampler', f.sampler);
    if (f.scheduler)
        setSelectOptSafe('img_scheduler', f.scheduler);
    if (f.strength || f.denoising_strength)
        setV('img_edit_strength', 'img_strength_range', f.strength || f.denoising_strength);
    if (f.size && /^\d+x\d+$/i.test(f.size)) {
        const parts = f.size.toLowerCase().split('x');
        setV('img_width', '', parts[0]);
        setV('img_height', '', parts[1]);
        state.imgStudioUserEditedDims = true;
    }
    if (f.width) {
        setV('img_width', '', f.width);
        state.imgStudioUserEditedDims = true;
    }
    if (f.height) {
        setV('img_height', '', f.height);
        state.imgStudioUserEditedDims = true;
    }
    if (f.model) {
        const mSel = document.getElementById('img_model');
        if (mSel && Array.from(mSel.options).some((o) => o.value === f.model))
            mSel.value = f.model;
    }
    if ((wf === 'img2img' || wf === 'inpaint') && state.imgStudioPngInfo.dataUrl) {
        imgStudioLoadDataUrlOntoCanvas(state.imgStudioPngInfo.dataUrl);
    }
    imgStudioUpdateTopBarAndCaps();
    imgStudioSetWorkflow(wf);
    imgStudioSetStatus('loaded PNG Info into ' + wf, undefined, false);
}
