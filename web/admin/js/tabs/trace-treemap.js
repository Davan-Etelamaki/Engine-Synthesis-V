import { esvIsSurfaceVisible, reqJson } from '../core/api-sse.js';
import { esvPortalOverlay } from './overview.js';

export const TRACE_TM_SVG_NS = 'http://www.w3.org/2000/svg';
export const traceTmState = {
    inFlight: false,
    pendingTrigger: false,
    abortCtrl: null,
    timerId: null,
    baseIntervalMs: 3000,
    currentIntervalMs: 3000,
    maxIntervalMs: 30000,
    lastTreemap: null,
    lastActivity: null,
    rects: [],
};
export function traceTmCovFill(node) {
    if (typeof node.line_cov_pct === 'number' && Number.isFinite(node.line_cov_pct)) {
        if (node.line_cov_pct >= 80)
            return '#15803d';
        if (node.line_cov_pct >= 50)
            return '#b45309';
        return '#b91c1c';
    }
    return node.active_recent ? '#0f766e' : '#334155';
}
export function traceTmLayoutStrips(items, x, y, w, h) {
    const out = [];
    if (items.length === 0 || w <= 0 || h <= 0)
        return out;
    const sorted = items.slice().sort((a, b) => b._weight - a._weight);
    const totalW = sorted.reduce((acc, n) => acc + n._weight, 0);
    if (totalW <= 0)
        return out;
    const areaScale = (w * h) / totalW;
    let cx = x;
    let cy = y;
    let rw = w;
    let rh = h;
    let idx = 0;
    while (idx < sorted.length && rw > 1 && rh > 1) {
        const horiz = rw >= rh;
        const side = horiz ? rh : rw;
        let row = [];
        let rowSum = 0;
        let bestWorst = Infinity;
        while (idx < sorted.length) {
            const cand = sorted[idx];
            const nextSum = rowSum + cand._weight;
            const stripArea = nextSum * areaScale;
            const stripThick = stripArea / side;
            let worst = 0;
            for (let j = 0; j < row.length; j++) {
                const a = row[j]._weight * areaScale;
                const len = a / stripThick;
                const r = Math.max(stripThick / len, len / stripThick);
                if (r > worst)
                    worst = r;
            }
            const ca = cand._weight * areaScale;
            const clen = ca / stripThick;
            const cr = Math.max(stripThick / clen, clen / stripThick);
            if (cr > worst)
                worst = cr;
            if (row.length > 0 && worst > bestWorst)
                break;
            row.push(cand);
            rowSum = nextSum;
            bestWorst = worst;
            idx++;
        }
        const thick = Math.max(1, (rowSum * areaScale) / side);
        let pos = horiz ? cy : cx;
        for (let j = 0; j < row.length; j++) {
            const item = row[j];
            const frac = item._weight / rowSum;
            const span = frac * side;
            const rx = horiz ? cx : pos;
            const ry = horiz ? pos : cy;
            const rwidth = horiz ? Math.min(thick, rw) : span;
            const rheight = horiz ? span : Math.min(thick, rh);
            out.push({ node: item, x: rx, y: ry, w: Math.max(0, rwidth), h: Math.max(0, rheight) });
            pos += span;
        }
        if (horiz) {
            cx += thick;
            rw = Math.max(0, rw - thick);
        }
        else {
            cy += thick;
            rh = Math.max(0, rh - thick);
        }
    }
    return out;
}
export function traceTmHideTooltip() {
    const tip = document.getElementById('trace_tm_tooltip');
    const svg = document.getElementById('trace_tm_svg');
    if (tip)
        tip.hidden = true;
    if (svg) {
        const hoverG = svg.querySelector('g.tm-hover');
        if (hoverG)
            hoverG.replaceChildren();
    }
}
export function traceTmShowHover(entry, ev) {
    const svg = document.getElementById('trace_tm_svg');
    const tip = document.getElementById('trace_tm_tooltip');
    const wrap = document.getElementById('trace_tm_wrap');
    if (svg) {
        const hoverG = svg.querySelector('g.tm-hover');
        if (hoverG) {
            hoverG.replaceChildren();
            const r = document.createElementNS(TRACE_TM_SVG_NS, 'rect');
            r.setAttribute('x', String(entry.x + 1));
            r.setAttribute('y', String(entry.y + 1));
            r.setAttribute('width', String(Math.max(0, entry.w - 2)));
            r.setAttribute('height', String(Math.max(0, entry.h - 2)));
            r.setAttribute('class', 'tm-hover-ring');
            hoverG.appendChild(r);
        }
    }
    if (!tip || !wrap)
        return;
    const n = entry.node;
    const covLine = typeof n.line_cov_pct === 'number' ? n.line_cov_pct.toFixed(1) + '%' : 'n/a';
    const covBranch = typeof n.branch_cov_pct === 'number' ? n.branch_cov_pct.toFixed(1) + '%' : 'n/a';
    const suites = Array.isArray(n.suites) && n.suites.length > 0 ? n.suites.join(', ') : 'none';
    const lines = [
        (n.name || '(unnamed)') + ' [' + (n.kind || 'node') + ']',
        n.module ? 'module: ' + n.module : '',
        'LOC: ' + String(n.loc ?? 0) + ' | CC: ' + String(n.cc ?? 0),
        'line cov: ' + covLine + ' | branch cov: ' + covBranch,
        'suites: ' + suites,
        'live hits: ' + String(n.hits ?? 0) + (n.active_recent ? ' (active recent)' : ''),
    ].filter(Boolean);
    esvPortalOverlay(tip);
    tip.textContent = lines.join('\n');
    tip.hidden = false;
    const tipW = tip.offsetWidth || 260;
    const tipH = tip.offsetHeight || 120;
    let px = ev.clientX + 14;
    let py = ev.clientY + 14;
    if (px + tipW + 8 > window.innerWidth)
        px = ev.clientX - tipW - 14;
    if (py + tipH + 8 > window.innerHeight)
        py = ev.clientY - tipH - 14;
    px = Math.max(8, Math.min(window.innerWidth - tipW - 8, px));
    py = Math.max(8, Math.min(window.innerHeight - tipH - 8, py));
    tip.style.left = px + 'px';
    tip.style.top = py + 'px';
}
export function esvCountDagCrossings(layers, edges) {
    const pos = Object.create(null);
    for (let l = 0; l < layers.length; l++) {
        const row = layers[l];
        for (let i = 0; i < row.length; i++) {
            pos[row[i]] = { layer: l, order: i };
        }
    }
    const normEdges = [];
    for (let i = 0; i < edges.length; i++) {
        const e = edges[i];
        const pu = pos[e.from];
        const pv = pos[e.to];
        if (!pu || !pv || pu.layer >= pv.layer)
            continue;
        normEdges.push({ lu: pu.layer, lv: pv.layer, ou: pu.order, ov: pv.order });
    }
    let crossings = 0;
    for (let l = 0; l + 1 < layers.length; l++) {
        const span = [];
        for (let i = 0; i < normEdges.length; i++) {
            const e = normEdges[i];
            if (e.lu <= l && e.lv >= l + 1) {
                const denom = e.lv - e.lu;
                const p0 = e.ou + (e.ov - e.ou) * ((l - e.lu) / denom);
                const p1 = e.ou + (e.ov - e.ou) * ((l + 1 - e.lu) / denom);
                span.push({ p0, p1 });
            }
        }
        for (let i = 0; i < span.length; i++) {
            for (let j = i + 1; j < span.length; j++) {
                const d0 = span[i].p0 - span[j].p0;
                const d1 = span[i].p1 - span[j].p1;
                if (d0 * d1 < 0)
                    crossings++;
            }
        }
    }
    return crossings;
}
export function esvLayoutLayeredDag(nodes, edges, opts) {
    const cmpStr = (a, b) => (a < b ? -1 : (a > b ? 1 : 0));
    const cfg = opts || {};
    const width = Number.isFinite(cfg.width) && cfg.width > 0 ? cfg.width : 960;
    const height = Number.isFinite(cfg.height) && cfg.height > 0 ? cfg.height : 420;
    const padX = Number.isFinite(cfg.padX) && cfg.padX >= 0 ? cfg.padX : 28;
    const padY = Number.isFinite(cfg.padY) && cfg.padY >= 0 ? cfg.padY : 24;
    const nodeMap = Object.create(null);
    const ids = [];
    const rawNodes = Array.isArray(nodes) ? nodes : [];
    for (let i = 0; i < rawNodes.length; i++) {
        const n = rawNodes[i];
        if (!n)
            continue;
        const id = String(n.id !== undefined ? n.id : (n.name || ''));
        if (!id || Object.prototype.hasOwnProperty.call(nodeMap, id))
            continue;
        nodeMap[id] = n;
        ids.push(id);
    }
    ids.sort(cmpStr);
    const seenEdge = Object.create(null);
    const uniqueEdges = [];
    const adj = Object.create(null);
    const pred = Object.create(null);
    const inDeg = Object.create(null);
    for (let i = 0; i < ids.length; i++) {
        adj[ids[i]] = [];
        pred[ids[i]] = [];
        inDeg[ids[i]] = 0;
    }
    const rawEdges = Array.isArray(edges) ? edges : [];
    for (let i = 0; i < rawEdges.length; i++) {
        const e = rawEdges[i];
        if (!e)
            continue;
        const from = String(e.from !== undefined ? e.from : (e.src || ''));
        const to = String(e.to !== undefined ? e.to : (e.dst || ''));
        if (!Object.prototype.hasOwnProperty.call(nodeMap, from) || !Object.prototype.hasOwnProperty.call(nodeMap, to))
            continue;
        if (from === to) {
            return { ok: false, error: 'cycle_detected', layers: [], positions: {}, edges: [], crossings: -1, naiveCrossings: -1 };
        }
        const ek = from + '\0' + to;
        if (seenEdge[ek])
            continue;
        seenEdge[ek] = true;
        uniqueEdges.push({ from, to });
    }
    uniqueEdges.sort((a, b) => cmpStr(a.from, b.from) || cmpStr(a.to, b.to));
    for (let i = 0; i < uniqueEdges.length; i++) {
        const e = uniqueEdges[i];
        adj[e.from].push(e.to);
        pred[e.to].push(e.from);
        inDeg[e.to]++;
    }
    const ready = [];
    for (let i = 0; i < ids.length; i++) {
        if (inDeg[ids[i]] === 0)
            ready.push(ids[i]);
    }
    const topo = [];
    while (ready.length > 0) {
        ready.sort(cmpStr);
        const u = ready.shift();
        topo.push(u);
        const nexts = adj[u];
        for (let i = 0; i < nexts.length; i++) {
            const v = nexts[i];
            inDeg[v]--;
            if (inDeg[v] === 0)
                ready.push(v);
        }
    }
    if (topo.length !== ids.length) {
        return { ok: false, error: 'cycle_detected', layers: [], positions: {}, edges: [], crossings: -1, naiveCrossings: -1 };
    }
    const layerOf = Object.create(null);
    let maxLayer = 0;
    for (let i = 0; i < topo.length; i++) {
        const u = topo[i];
        let lu = 0;
        const ps = pred[u];
        for (let j = 0; j < ps.length; j++) {
            const cand = layerOf[ps[j]] + 1;
            if (cand > lu)
                lu = cand;
        }
        layerOf[u] = lu;
        if (lu > maxLayer)
            maxLayer = lu;
    }
    const layers = [];
    for (let l = 0; l <= maxLayer; l++)
        layers.push([]);
    for (let i = 0; i < ids.length; i++) {
        layers[layerOf[ids[i]]].push(ids[i]);
    }
    const cloneLayers = (ls) => ls.map((r) => r.slice());
    const naiveCrossings = esvCountDagCrossings(layers, uniqueEdges);
    let bestLayers = cloneLayers(layers);
    let bestCrossings = naiveCrossings;
    const sweepLayer = (l, neighborMap) => {
        const curOrder = Object.create(null);
        for (let ll = 0; ll < layers.length; ll++) {
            for (let i = 0; i < layers[ll].length; i++)
                curOrder[layers[ll][i]] = i;
        }
        const scored = layers[l].map((id, idx) => {
            const ns = neighborMap[id];
            if (!ns || ns.length === 0) {
                return { id, score: idx };
            }
            let sum = 0;
            for (let i = 0; i < ns.length; i++)
                sum += curOrder[ns[i]];
            return { id, score: sum / ns.length };
        });
        scored.sort((a, b) => (a.score !== b.score ? a.score - b.score : cmpStr(a.id, b.id)));
        layers[l] = scored.map((it) => it.id);
    };
    const recordBest = () => {
        const c = esvCountDagCrossings(layers, uniqueEdges);
        if (c < bestCrossings) {
            bestCrossings = c;
            bestLayers = cloneLayers(layers);
        }
    };
    for (let l = 1; l <= maxLayer; l++)
        sweepLayer(l, pred);
    recordBest();
    for (let l = maxLayer - 1; l >= 0; l--)
        sweepLayer(l, adj);
    recordBest();
    for (let l = 1; l <= maxLayer; l++)
        sweepLayer(l, pred);
    recordBest();
    const positions = Object.create(null);
    const innerW = Math.max(40, width - padX * 2);
    const innerH = Math.max(40, height - padY * 2);
    const layerCount = bestLayers.length;
    for (let l = 0; l < layerCount; l++) {
        const row = bestLayers[l];
        const count = row.length;
        const maxCellW = count > 0 ? (innerW - Math.max(0, count - 1) * 8) / count : innerW;
        const nodeW = Math.max(18, Math.min(132, maxCellW));
        const maxCellH = layerCount > 0 ? (innerH - Math.max(0, layerCount - 1) * 26) / layerCount : innerH;
        const nodeH = Math.max(18, Math.min(34, maxCellH));
        const gapY = layerCount > 1 ? (innerH - layerCount * nodeH) / (layerCount - 1) : 0;
        const y = layerCount > 1 ? (padY + l * (nodeH + gapY)) : (padY + (innerH - nodeH) / 2);
        const rowSpan = count * nodeW + Math.max(0, count - 1) * 8;
        const startX = padX + Math.max(0, (innerW - rowSpan) / 2);
        for (let i = 0; i < count; i++) {
            const id = row[i];
            positions[id] = {
                x: startX + i * (nodeW + 8),
                y,
                w: nodeW,
                h: nodeH,
                layer: l,
                order: i,
                node: nodeMap[id],
            };
        }
    }
    return { ok: true, error: '', layers: bestLayers, positions, edges: uniqueEdges, crossings: bestCrossings, naiveCrossings };
}
export function renderTraceTreemap() {
    const t0 = performance.now();
    const svg = document.getElementById('trace_tm_svg');
    const emptyEl = document.getElementById('trace_tm_empty');
    const metaEl = document.getElementById('trace_tm_meta');
    const perfEl = document.getElementById('trace_tm_perf');
    const filterEl = document.getElementById('trace_tm_filter');
    const modeEl = document.getElementById('trace_tm_mode');
    const viewEl = document.getElementById('trace_tm_view');
    const viewMode = viewEl ? viewEl.value : 'treemap';
    const showAllEl = document.getElementById('trace_tm_show_all');
    const showAll = !!(showAllEl && showAllEl.checked);
    const wrapEl = document.getElementById('trace_tm_wrap');
    if (wrapEl) {
        wrapEl.classList.toggle('tm-show-all', showAll);
    }
    const actBody = document.getElementById('trace_tm_activity_body');
    if (!svg)
        return;
    const baseG = svg.querySelector('g.tm-base');
    const surfaceG = svg.querySelector('g.tm-surface');
    const hoverG = svg.querySelector('g.tm-hover');
    const pulseG = svg.querySelector('g.tm-pulse');
    if (!baseG || !surfaceG || !hoverG || !pulseG)
        return;
    baseG.replaceChildren();
    surfaceG.replaceChildren();
    hoverG.replaceChildren();
    pulseG.replaceChildren();
    traceTmHideTooltip();
    const filterTxt = (filterEl ? filterEl.value : '').trim().toLowerCase();
    const mode = modeEl ? modeEl.value : 'all';
    const tm = traceTmState.lastTreemap;
    const act = traceTmState.lastActivity;
    const rawNodes = (tm && tm.available && Array.isArray(tm.nodes) && tm.nodes.length > 0)
        ? tm.nodes
        : ((act && Array.isArray(act.entries))
            ? act.entries.map((e) => ({
                id: e.id,
                name: e.name,
                kind: e.kind,
                module: e.kind,
                loc: Math.max(1, e.hits || 1),
                cc: 1,
                is_surface: e.kind === 'route' || e.kind === 'agent_tool',
                hits: e.hits || 0,
                active_recent: Boolean(e.active_recent),
                suites: [],
            }))
            : []);
    const filtered = rawNodes.filter((n) => {
        if (!showAll && mode === 'recent' && !n.active_recent)
            return false;
        if (!filterTxt)
            return true;
        const hay = [n.name || '', n.module || '', n.kind || ''].join(' ').toLowerCase();
        return hay.includes(filterTxt);
    }).map((n) => Object.assign({}, n, {
        _weight: Math.max(1, Number(n.loc) || Number(n.cc) || Number(n.hits) || 1),
    }));
    if (metaEl) {
        const syms = act ? act.total_symbols : (tm ? tm.total_symbols : 0);
        const hits = act ? act.total_hits : (tm ? tm.total_hits : 0);
        const dropped = act ? act.dropped_events : (tm ? tm.dropped_events : 0);
        const srcLabel = (tm && tm.available) ? 'solution_graph_treemap.json + live trace' : 'live execution trace (static treemap not yet generated)';
        metaEl.dataset.filteredCount = String(filtered.length);
        metaEl.dataset.hasData = '1';
        metaEl.textContent = 'source: ' + srcLabel + ' | symbols: ' + String(syms ?? 0)
            + ' | hits: ' + String(hits ?? 0) + ' | dropped: ' + String(dropped ?? 0)
            + ' | showing: ' + String(filtered.length) + ' nodes';
    }
    if (actBody) {
        actBody.replaceChildren();
        const sortedRows = (act && Array.isArray(act.entries)) ? act.entries.slice().sort((a, b) => (b.hits || 0) - (a.hits || 0)) : [];
        const rows = showAll ? sortedRows : sortedRows.slice(0, 60);
        for (const row of rows) {
            const tr = document.createElement('tr');
            const tdKind = document.createElement('td');
            tdKind.textContent = row.kind || '';
            const tdName = document.createElement('td');
            tdName.className = 'mono';
            tdName.textContent = row.name || '';
            const tdHits = document.createElement('td');
            tdHits.className = 'mono';
            tdHits.textContent = String(row.hits ?? 0);
            const tdRec = document.createElement('td');
            tdRec.textContent = row.active_recent ? 'active' : 'idle';
            tr.append(tdKind, tdName, tdHits, tdRec);
            actBody.appendChild(tr);
        }
    }
    let dagStatsLabel = '';
    if (filtered.length === 0) {
        if (emptyEl) {
            emptyEl.textContent = (tm && !tm.available && (!act || !act.entries || act.entries.length === 0))
                ? 'No treemap artifact (.v3cache/solution_graph_treemap.json) and no recorded live hits yet.'
                : 'No nodes match the current filter / window.';
            emptyEl.hidden = false;
        }
        traceTmState.rects = [];
    }
    else if (viewMode === 'dag') {
        const capped = showAll ? filtered.slice(0, 120) : filtered.slice(0, 48);
        const dagNodes = [];
        const dagEdges = [];
        const idSeen = Object.create(null);
        if (tm && Array.isArray(tm.edges) && tm.edges.length > 0) {
            for (let i = 0; i < capped.length; i++) {
                const n = capped[i];
                const nid = String(n.id !== undefined ? n.id : (n.name || ('n_' + i)));
                if (!idSeen[nid]) {
                    idSeen[nid] = true;
                    dagNodes.push(Object.assign({}, n, { id: nid }));
                }
            }
            for (let i = 0; i < tm.edges.length; i++) {
                const e = tm.edges[i];
                if (e && idSeen[String(e.from)] && idSeen[String(e.to)]) {
                    dagEdges.push({ from: String(e.from), to: String(e.to) });
                }
            }
        }
        else {
            for (let i = 0; i < capped.length; i++) {
                const n = capped[i];
                const kindId = 'kind:' + String(n.kind || 'symbol');
                const modId = 'mod:' + String(n.module || 'core');
                const symId = 'sym:' + String(n.id !== undefined ? n.id : (n.name || ('n_' + i)));
                if (!idSeen[kindId]) {
                    idSeen[kindId] = true;
                    dagNodes.push({ id: kindId, name: String(n.kind || 'symbol'), kind: 'layer_kind', loc: 1, cc: 1, hits: 0, active_recent: false, suites: [] });
                }
                if (!idSeen[modId]) {
                    idSeen[modId] = true;
                    dagNodes.push({ id: modId, name: String(n.module || 'core'), kind: 'layer_module', loc: 1, cc: 1, hits: 0, active_recent: false, suites: [] });
                }
                if (!idSeen[symId]) {
                    idSeen[symId] = true;
                    dagNodes.push(Object.assign({}, n, { id: symId }));
                }
                dagEdges.push({ from: kindId, to: modId });
                dagEdges.push({ from: modId, to: symId });
            }
        }
        const dag = esvLayoutLayeredDag(dagNodes, dagEdges, { width: 960, height: 420 });
        if (!dag.ok) {
            if (emptyEl) {
                emptyEl.textContent = 'Layered DAG rejected: ' + dag.error;
                emptyEl.hidden = false;
            }
            traceTmState.rects = [];
            dagStatsLabel = ' | dag rejected (' + dag.error + ')';
        }
        else {
            if (emptyEl)
                emptyEl.hidden = true;
            const baseFrag = document.createDocumentFragment();
            const surfFrag = document.createDocumentFragment();
            const pulseFrag = document.createDocumentFragment();
            const rects = [];
            for (let i = 0; i < dag.edges.length; i++) {
                const e = dag.edges[i];
                const pu = dag.positions[e.from];
                const pv = dag.positions[e.to];
                if (!pu || !pv)
                    continue;
                const line = document.createElementNS(TRACE_TM_SVG_NS, 'line');
                line.setAttribute('x1', (pu.x + pu.w / 2).toFixed(1));
                line.setAttribute('y1', (pu.y + pu.h).toFixed(1));
                line.setAttribute('x2', (pv.x + pv.w / 2).toFixed(1));
                line.setAttribute('y2', pv.y.toFixed(1));
                line.setAttribute('class', 'tm-dag-edge');
                baseFrag.appendChild(line);
            }
            const placedIds = Object.keys(dag.positions);
            for (let i = 0; i < placedIds.length; i++) {
                const p = dag.positions[placedIds[i]];
                const n = p.node;
                const entry = { node: n, x: p.x, y: p.y, w: p.w, h: p.h };
                rects.push(entry);
                const r = document.createElementNS(TRACE_TM_SVG_NS, 'rect');
                r.setAttribute('x', p.x.toFixed(1));
                r.setAttribute('y', p.y.toFixed(1));
                r.setAttribute('width', p.w.toFixed(1));
                r.setAttribute('height', p.h.toFixed(1));
                r.setAttribute('fill', traceTmCovFill(n));
                r.setAttribute('class', 'tm-dag-node');
                r.addEventListener('pointermove', (ev) => traceTmShowHover(entry, ev));
                r.addEventListener('pointerleave', traceTmHideTooltip);
                baseFrag.appendChild(r);
                if (p.w >= 34 && p.h >= 16) {
                    const lbl = document.createElementNS(TRACE_TM_SVG_NS, 'text');
                    lbl.setAttribute('x', (p.x + 4).toFixed(1));
                    lbl.setAttribute('y', (p.y + Math.min(14, p.h - 4)).toFixed(1));
                    lbl.setAttribute('class', 'tm-node-label');
                    const maxChars = Math.max(3, Math.floor((p.w - 8) / 6.5));
                    const rawName = String(n.name || placedIds[i]);
                    lbl.textContent = rawName.length > maxChars ? rawName.slice(0, maxChars - 1) + '…' : rawName;
                    baseFrag.appendChild(lbl);
                }
                if (n.is_surface) {
                    const sr = document.createElementNS(TRACE_TM_SVG_NS, 'rect');
                    sr.setAttribute('x', (p.x + 1).toFixed(1));
                    sr.setAttribute('y', (p.y + 1).toFixed(1));
                    sr.setAttribute('width', Math.max(0, p.w - 2).toFixed(1));
                    sr.setAttribute('height', Math.max(0, p.h - 2).toFixed(1));
                    sr.setAttribute('class', 'tm-surface-ring');
                    surfFrag.appendChild(sr);
                }
                if (n.active_recent) {
                    const pr = document.createElementNS(TRACE_TM_SVG_NS, 'rect');
                    pr.setAttribute('x', (p.x + 1).toFixed(1));
                    pr.setAttribute('y', (p.y + 1).toFixed(1));
                    pr.setAttribute('width', Math.max(0, p.w - 2).toFixed(1));
                    pr.setAttribute('height', Math.max(0, p.h - 2).toFixed(1));
                    pr.setAttribute('class', 'tm-pulse-ring');
                    pulseFrag.appendChild(pr);
                }
            }
            traceTmState.rects = rects;
            baseG.appendChild(baseFrag);
            surfaceG.appendChild(surfFrag);
            pulseG.appendChild(pulseFrag);
            dagStatsLabel = ' | dag crossings ' + String(dag.crossings) + '/' + String(dag.naiveCrossings);
        }
    }
    else {
        if (emptyEl)
            emptyEl.hidden = true;
        const rects = traceTmLayoutStrips(filtered, 2, 2, 956, 416);
        traceTmState.rects = rects;
        const baseFrag = document.createDocumentFragment();
        const surfFrag = document.createDocumentFragment();
        const pulseFrag = document.createDocumentFragment();
        for (const entry of rects) {
            const n = entry.node;
            if (entry.w < 1.5 || entry.h < 1.5)
                continue;
            const r = document.createElementNS(TRACE_TM_SVG_NS, 'rect');
            r.setAttribute('x', entry.x.toFixed(1));
            r.setAttribute('y', entry.y.toFixed(1));
            r.setAttribute('width', entry.w.toFixed(1));
            r.setAttribute('height', entry.h.toFixed(1));
            r.setAttribute('fill', traceTmCovFill(n));
            r.setAttribute('class', 'tm-node-rect');
            r.addEventListener('pointermove', (ev) => traceTmShowHover(entry, ev));
            r.addEventListener('pointerleave', traceTmHideTooltip);
            baseFrag.appendChild(r);
            if (Array.isArray(n.suites) && n.suites.length >= 2 && entry.w >= 14 && entry.h >= 14) {
                const dot = document.createElementNS(TRACE_TM_SVG_NS, 'circle');
                dot.setAttribute('cx', (entry.x + entry.w - 6).toFixed(1));
                dot.setAttribute('cy', (entry.y + 6).toFixed(1));
                dot.setAttribute('r', '3');
                dot.setAttribute('fill', '#e0f2fe');
                dot.setAttribute('pointer-events', 'none');
                baseFrag.appendChild(dot);
            }
            if (entry.w >= 54 && entry.h >= 18) {
                const lbl = document.createElementNS(TRACE_TM_SVG_NS, 'text');
                lbl.setAttribute('x', (entry.x + 5).toFixed(1));
                lbl.setAttribute('y', (entry.y + 13).toFixed(1));
                lbl.setAttribute('class', 'tm-node-label');
                const maxChars = Math.max(4, Math.floor((entry.w - 10) / 6.6));
                const rawName = String(n.name || '');
                lbl.textContent = rawName.length > maxChars ? rawName.slice(0, maxChars - 1) + '…' : rawName;
                baseFrag.appendChild(lbl);
            }
            if (n.is_surface) {
                const sr = document.createElementNS(TRACE_TM_SVG_NS, 'rect');
                sr.setAttribute('x', (entry.x + 1.5).toFixed(1));
                sr.setAttribute('y', (entry.y + 1.5).toFixed(1));
                sr.setAttribute('width', Math.max(0, entry.w - 3).toFixed(1));
                sr.setAttribute('height', Math.max(0, entry.h - 3).toFixed(1));
                sr.setAttribute('class', 'tm-surface-ring');
                surfFrag.appendChild(sr);
                if (entry.w >= 46 && entry.h >= 28) {
                    const bg = document.createElementNS(TRACE_TM_SVG_NS, 'rect');
                    bg.setAttribute('x', (entry.x + 4).toFixed(1));
                    bg.setAttribute('y', (entry.y + entry.h - 15).toFixed(1));
                    bg.setAttribute('width', '34');
                    bg.setAttribute('height', '11');
                    bg.setAttribute('rx', '2');
                    bg.setAttribute('class', 'tm-surface-badge');
                    surfFrag.appendChild(bg);
                    const bt = document.createElementNS(TRACE_TM_SVG_NS, 'text');
                    bt.setAttribute('x', (entry.x + 7).toFixed(1));
                    bt.setAttribute('y', (entry.y + entry.h - 6.5).toFixed(1));
                    bt.setAttribute('class', 'tm-surface-text');
                    bt.textContent = 'SURF';
                    surfFrag.appendChild(bt);
                }
            }
            if (n.active_recent) {
                const pr = document.createElementNS(TRACE_TM_SVG_NS, 'rect');
                pr.setAttribute('x', (entry.x + 1).toFixed(1));
                pr.setAttribute('y', (entry.y + 1).toFixed(1));
                pr.setAttribute('width', Math.max(0, entry.w - 2).toFixed(1));
                pr.setAttribute('height', Math.max(0, entry.h - 2).toFixed(1));
                pr.setAttribute('class', 'tm-pulse-ring');
                pulseFrag.appendChild(pr);
            }
        }
        baseG.appendChild(baseFrag);
        surfaceG.appendChild(surfFrag);
        pulseG.appendChild(pulseFrag);
    }
    const dt = performance.now() - t0;
    let backedOff = false;
    if (dt > 120) {
        traceTmState.currentIntervalMs = Math.min(traceTmState.maxIntervalMs, traceTmState.currentIntervalMs * 2);
        backedOff = true;
        traceTmReschedulePoll();
    }
    else if (dt <= 60 && traceTmState.currentIntervalMs > traceTmState.baseIntervalMs) {
        traceTmState.currentIntervalMs = Math.max(traceTmState.baseIntervalMs, Math.floor(traceTmState.currentIntervalMs * 0.75));
        traceTmReschedulePoll();
    }
    if (perfEl) {
        perfEl.textContent = 'render ' + dt.toFixed(1) + 'ms | poll '
            + (traceTmState.currentIntervalMs / 1000).toFixed(1) + 's'
            + (backedOff ? ' (slow-render backoff)' : '')
            + dagStatsLabel;
    }
}
export function traceTmReschedulePoll() {
    if (traceTmState.timerId !== null) {
        clearInterval(traceTmState.timerId);
        traceTmState.timerId = null;
    }
    const cb = document.getElementById('trace_tm_autopoll');
    const panel = document.getElementById('trace_tm_panel');
    if (cb && cb.checked && !document.hidden && esvIsSurfaceVisible(panel)) {
        traceTmState.timerId = setInterval(() => {
            if (document.hidden || !esvIsSurfaceVisible(document.getElementById('trace_tm_panel'))) {
                traceTmReschedulePoll();
                return;
            }
            requestTraceTmRefresh();
        }, traceTmState.currentIntervalMs);
    }
}
export async function runTraceTmFetch() {
    traceTmState.inFlight = true;
    const ctrl = new AbortController();
    traceTmState.abortCtrl = ctrl;
    const modeEl = document.getElementById('trace_tm_mode');
    const mode = modeEl ? modeEl.value : 'all';
    const qs = '?mode=' + encodeURIComponent(mode) + '&window_ms=60000';
    try {
        const [tmRes, actRes] = await Promise.all([
            reqJson('/v1/admin/trace/treemap' + qs, 'GET', undefined, ctrl.signal),
            reqJson('/v1/admin/trace/activity' + qs, 'GET', undefined, ctrl.signal),
        ]);
        if (ctrl.signal.aborted)
            return;
        traceTmState.lastTreemap = tmRes;
        traceTmState.lastActivity = actRes;
        renderTraceTreemap();
    }
    catch (err) {
        if (!ctrl.signal.aborted) {
            const metaEl = document.getElementById('trace_tm_meta');
            if (metaEl)
                metaEl.textContent = 'Trace fetch failed: ' + String(err && err.message ? err.message : err);
        }
    }
    finally {
        const wasAborted = ctrl.signal.aborted;
        if (traceTmState.abortCtrl === ctrl)
            traceTmState.abortCtrl = null;
        traceTmState.inFlight = false;
        if (!wasAborted && traceTmState.pendingTrigger) {
            traceTmState.pendingTrigger = false;
            void runTraceTmFetch();
        }
    }
}
export function requestTraceTmRefresh() {
    if (traceTmState.inFlight) {
        traceTmState.pendingTrigger = true;
        return;
    }
    void runTraceTmFetch();
}
export function wireTraceTreemap() {
    const refBtn = document.getElementById('trace_tm_refresh');
    const viewSel = document.getElementById('trace_tm_view');
    const modeSel = document.getElementById('trace_tm_mode');
    const filterInp = document.getElementById('trace_tm_filter');
    const showAllCb = document.getElementById('trace_tm_show_all');
    const autoCb = document.getElementById('trace_tm_autopoll');
    if (refBtn)
        refBtn.addEventListener('click', () => requestTraceTmRefresh());
    if (viewSel)
        viewSel.addEventListener('change', () => renderTraceTreemap());
    if (modeSel)
        modeSel.addEventListener('change', () => requestTraceTmRefresh());
    if (filterInp)
        filterInp.addEventListener('input', () => renderTraceTreemap());
    if (showAllCb)
        showAllCb.addEventListener('change', () => renderTraceTreemap());
    if (autoCb) {
        autoCb.addEventListener('change', () => {
            if (autoCb.checked) {
                requestTraceTmRefresh();
                traceTmReschedulePoll();
            }
            else {
                if (traceTmState.timerId !== null) {
                    clearInterval(traceTmState.timerId);
                    traceTmState.timerId = null;
                }
                traceTmState.pendingTrigger = false;
                if (traceTmState.abortCtrl) {
                    traceTmState.abortCtrl.abort();
                    traceTmState.abortCtrl = null;
                }
            }
        });
    }
}
