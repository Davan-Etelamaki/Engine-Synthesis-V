// tools/ui_gate/main.v — CLI entrypoint for Admin UI verification: JS syntax check, real
// recursive DOM/SVG VM harness, bidi/zero-width spoof scan, and static WCAG 2.2 HTML checks.
module main

import os

fn run_node(args []string) (int, string) {
	mut p := os.new_process(args[0])
	p.set_args(args[1..])
	p.set_redirect_stdio()
	p.run()
	out := p.stdout_slurp() + p.stderr_slurp()
	p.wait()
	p.close()
	return p.code, out
}

fn collect_files_by_ext(dir string, ext string) []string {
	mut out := []string{}
	if !os.is_dir(dir) || os.is_link(dir) {
		return out
	}
	mut entries := os.ls(dir) or { return out }
	entries.sort()
	for name in entries {
		full := os.join_path(dir, name)
		if os.is_link(full) {
			continue
		}
		if os.is_dir(full) {
			out << collect_files_by_ext(full, ext)
		} else if os.is_file(full) && name.ends_with(ext) {
			out << full
		}
	}
	return out
}

fn run_gate(repo string) int {
	js_file := os.join_path(repo, 'web', 'admin.js')
	js_dir := os.join_path(repo, 'web', 'admin', 'js')
	html_file := os.join_path(repo, 'web', 'admin.html')
	partials_dir := os.join_path(repo, 'web', 'admin', 'partials')
	node_bin := os.find_abs_path_of_executable('node') or {
		eprintln('FAIL [admin_ui_runtime_gate]: node binary not found in PATH')
		return 1
	}
	mut js_files := []string{}
	if os.is_file(js_file) {
		js_files << js_file
	}
	js_files << collect_files_by_ext(js_dir, '.js')
	if js_files.len == 0 {
		eprintln('FAIL [admin_ui_runtime_gate]: missing ${js_file} and no files under ${js_dir}')
		return 1
	}
	for jf in js_files {
		js_src := os.read_file(jf) or {
			eprintln('FAIL [admin_ui_runtime_gate]: cannot read ${jf}: ${err}')
			return 1
		}
		js_spoof := scan_spoof_unicode(js_src, jf)
		if js_spoof.len > 0 {
			for sf in js_spoof {
				eprintln('FAIL [admin_ui_runtime_gate]: spoof unicode U+${sf.rune:04X} (${sf.kind}) in ${sf.label}:${sf.line}:${sf.col}')
			}
			return 1
		}
	}
	mut html_arg := ''
	mut wcag_count := 0
	if os.is_file(html_file) {
		html_arg = html_file
		html_src := os.read_file(html_file) or {
			eprintln('FAIL [admin_ui_runtime_gate]: cannot read ${html_file}: ${err}')
			return 1
		}
		html_spoof := scan_spoof_unicode(html_src, html_file)
		if html_spoof.len > 0 {
			for sf in html_spoof {
				eprintln('FAIL [admin_ui_runtime_gate]: spoof unicode U+${sf.rune:04X} (${sf.kind}) in ${sf.label}:${sf.line}:${sf.col}')
			}
			return 1
		}
		for pf in collect_files_by_ext(partials_dir, '.html') {
			p_src := os.read_file(pf) or {
				eprintln('FAIL [admin_ui_runtime_gate]: cannot read ${pf}: ${err}')
				return 1
			}
			p_spoof := scan_spoof_unicode(p_src, pf)
			if p_spoof.len > 0 {
				for sf in p_spoof {
					eprintln('FAIL [admin_ui_runtime_gate]: spoof unicode U+${sf.rune:04X} (${sf.kind}) in ${sf.label}:${sf.line}:${sf.col}')
				}
				return 1
			}
		}
		wcag_findings := audit_wcag_html(html_src)
		if wcag_findings.len > 0 {
			for wf in wcag_findings {
				eprintln('FAIL [admin_ui_runtime_gate]: ${wf} (${html_file})')
			}
			return 1
		}
		wcag_count = 1
	}
	for jf in js_files {
		rc_chk, out_chk := run_node([node_bin, '--check', jf])
		if rc_chk != 0 {
			eprintln('FAIL [admin_ui_runtime_gate]: node --check failed on ${jf}')
			if out_chk.len > 0 {
				eprintln(out_chk.trim_right('\n'))
			}
			return 1
		}
	}
	rc_vm, out_vm := run_node([node_bin, '-e', vm_harness_js, js_file, html_arg])
	if out_vm.len > 0 {
		println(out_vm.trim_right('\n'))
	}
	if rc_vm != 0 {
		return rc_vm
	}
	if wcag_count > 0 {
		println('PASS [admin_ui_wcag_spoof]: WCAG 2.2 static checks + bidi/zero-width spoof scan GREEN (${html_file}, ${js_files.len} JS file(s))')
	}
	return 0
}

fn write_fixture(tmp_dir string, name string, js_body string, html_body string) !string {
	dir := os.join_path(tmp_dir, name, 'web')
	os.mkdir_all(dir)!
	os.write_file(os.join_path(dir, 'admin.js'), js_body)!
	os.write_file(os.join_path(dir, 'admin.html'), html_body)!
	return os.join_path(tmp_dir, name)
}

fn run_self_test() int {
	tmp_dir := os.join_path(os.temp_dir(), 'es_admin_ui_rt_selftest_${os.getpid()}')
	os.mkdir_all(tmp_dir) or {
		eprintln('FAIL [admin_ui_runtime_gate:self-test]: mkdir failed: ${err}')
		return 1
	}
	defer {
		os.rmdir_all(tmp_dir) or {
			eprintln('WARN [admin_ui_runtime_gate:self-test]: cleanup failed for ${tmp_dir}: ${err}')
		}
	}

	pos_html := '<!DOCTYPE html><html lang="en"><head><meta name="viewport" content="width=device-width, initial-scale=1"><title>Test Console</title></head><body><nav aria-label="Main"><button type="button">Home</button></nav><main><label for="ok_target_id">Target</label><input id="ok_target_id" type="text" tabindex="0"></main></body></html>\n'
	mut pos_js := 'let imgProgressInFlight = false;\n' +
		'const ESV_SSE_MAX_ATTEMPTS = 8;\n' +
		'const ESV_SSE_BASE_BACKOFF_MS = 1000;\n' +
		'const ESV_SSE_MAX_BACKOFF_MS = 30000;\n' +
		'function esvStopSseStream() { return true; }\n' +
		'function esvShouldRunPeriodicPoll(state, isPaused, isHidden) {\n' +
		'  if (isPaused || isHidden) return false;\n' +
		'  return !(state && state.connected && state.persistentStream);\n' +
		'}\n' +
		'function esvSyncFallbackPoller() {\n' +
		'  state.pollGen = (state.pollGen || 0) + 1;\n' +
		'  const myGen = state.pollGen;\n' +
		'  if (state.timer !== 0) { clearTimeout(state.timer); clearInterval(state.timer); state.timer = 0; }\n' +
		'  if (esvShouldRunPeriodicPoll(esvSseState, state.paused, document.hidden)) {\n' +
		'    const scheduleNext = () => {\n' +
		'      if (myGen !== state.pollGen) return;\n' +
		'      state.timer = setTimeout(async () => {\n' +
		'        if (myGen !== state.pollGen) return;\n' +
		'        state.timer = 0;\n' +
		'        if (!esvShouldRunPeriodicPoll(esvSseState, state.paused, document.hidden)) return;\n' +
		'        const activeSurface = (typeof document.querySelector === "function") ? document.querySelector(".tab-panel.active") : undefined;\n' +
		'        const visible = activeSurface === undefined || typeof esvIsSurfaceVisible !== "function" || esvIsSurfaceVisible(activeSurface);\n' +
		'        if (visible) { try { await pollAll(); } catch (_e) {} }\n' +
		'        if (myGen !== state.pollGen) return;\n' +
		'        if (state.timer === 0 && esvShouldRunPeriodicPoll(esvSseState, state.paused, document.hidden)) scheduleNext();\n' +
		'      }, state.POLL_MS);\n' +
		'    };\n' +
		'    scheduleNext();\n' +
		'  }\n' +
		'}\n' +
		'// prompt_tokens_details -> asstTurn.cachedTokens = cachedTokens;\n' +
		'function reqRaw(path, method, body, signal) {\n' +
		'  const headers = {};\n' +
		'  const k = apiKey();\n' +
		"  if (k.length > 0) headers['Authorization'] = 'Bearer ' + k;\n" +
		"  const m = String(method || 'GET').toUpperCase();\n" +
		"  if (m === 'POST' || m === 'PUT' || m === 'PATCH' || m === 'DELETE') headers['X-ESV-Write'] = '1';\n" +
		'  return fetch(path, { method, headers, body, signal });\n' +
		'}\n' +
		'function isNearBottom(node, tol) {\n' +
		'  if (!node) return false;\n' +
		'  return (node.scrollHeight - node.scrollTop - node.clientHeight) <= (tol === undefined ? 64 : tol);\n' +
		'}\n' +
		'function esvComputeSseBackoffMs(attemptIdx, randVal) {\n' +
		'  const exp = Math.min(ESV_SSE_MAX_BACKOFF_MS, ESV_SSE_BASE_BACKOFF_MS * Math.pow(2, Math.max(0, attemptIdx)));\n' +
		'  const r = randVal !== undefined ? Math.max(0, Math.min(1, randVal)) : Math.random();\n' +
		'  return Math.min(ESV_SSE_MAX_BACKOFF_MS, exp + Math.floor(exp * 0.25 * r));\n' +
		'}\n' +
		'function esvBuildSseHeaders(keyVal, lastEventId) {\n' +
		"  const headers = { 'Accept': 'text/event-stream' };\n" +
		"  if (keyVal && String(keyVal).trim().length > 0) headers['Authorization'] = 'Bearer ' + String(keyVal).trim();\n" +
		"  if (Number(lastEventId) > 0) headers['Last-Event-ID'] = String(Math.floor(Number(lastEventId)));\n" +
		'  return headers;\n' +
		'}\n' +
		'function esvParseSseChunk(buffer, onEvent) {\n' +
		"  const parts = String(buffer || '').replace(/\\r\\n/g, '\\n').split('\\n\\n');\n" +
		"  const rest = parts.pop() || '';\n" +
		'  for (const block of parts) {\n' +
		"    let evId = -1; let evName = 'message'; const dataLines = [];\n" +
		"    for (const line of block.split('\\n')) {\n" +
		"      if (!line || line[0] === ':') continue;\n" +
		"      const c = line.indexOf(':'); const f = c >= 0 ? line.slice(0, c) : line;\n" +
		"      let v = c >= 0 ? line.slice(c + 1) : ''; if (v[0] === ' ') v = v.slice(1);\n" +
		"      if (f === 'id') evId = Math.floor(Number(v));\n" +
		"      else if (f === 'event') evName = v;\n" +
		"      else if (f === 'data') dataLines.push(v);\n" +
		'    }\n' +
		"    if (dataLines.length > 0) onEvent({ id: evId, event: evName, data: dataLines.join('\\n') });\n" +
		'  }\n' +
		'  return rest;\n' +
		'}\n'
	pos_js += 'function esvFormatLeafPath(rawPath) {\n' +
		"  const c = String(rawPath || '').trim();\n" +
		"  return c ? ('\\u200E' + c + '\\u200E') : '';\n" +
		'}\n' +
		'function esvSplitStreamingMarkdown(rawMd, isStreaming) {\n' +
		"  const md = String(rawMd || '');\n" +
		"  if (!isStreaming || !md.length) return { stable: md, tail: '', heldReason: '' };\n" +
		'  const re = /\\n?```([a-zA-Z0-9_+-]*)/g; let cnt = 0; let idx = -1; let lang = ""; let m;\n' +
		'  while ((m = re.exec(md)) !== null) { if (cnt % 2 === 0) { idx = m.index + (md[m.index] === "\\n" ? 1 : 0); lang = (m[1] || "").toLowerCase(); } cnt++; }\n' +
		'  if (cnt % 2 === 1 && idx >= 0) return { stable: md.slice(0, idx), tail: md.slice(idx), heldReason: ["svg","html","xml","mermaid","chart","vega"].includes(lang) ? "transformable_fence" : "fence" };\n' +
		'  const lb = md.lastIndexOf("\\n\\n"); const tc = lb >= 0 ? md.slice(lb + 2) : md;\n' +
		'  if (tc.split("\\n").some((l) => /^\\s*\\|.+\\|\\s*$/.test(l)) && !tc.endsWith("\\n\\n")) return { stable: lb >= 0 ? md.slice(0, lb + 2) : "", tail: tc, heldReason: "table" };\n' +
		'  return { stable: lb >= 0 ? md.slice(0, lb + 2) : md, tail: lb >= 0 ? tc : "", heldReason: lb >= 0 && tc ? "tail" : "" };\n' +
		'}\n' +
		'const ESV_MAX_QUEUED_DISPLAY = 3;\n' +
		'function esvRenderQueuedMessages(containerEl, queue) {\n' +
		'  if (!containerEl) return { shown: 0, overflow: 0 };\n' +
		'  containerEl.textContent = "";\n' +
		'  const p = Array.isArray(queue) ? queue.filter((it) => it && !it.consumed && String(it.text || "").trim().length > 0) : [];\n' +
		'  if (!p.length) { containerEl.classList.remove("visible"); return { shown: 0, overflow: 0 }; }\n' +
		'  containerEl.classList.add("visible");\n' +
		'  const sh = p.slice(0, ESV_MAX_QUEUED_DISPLAY);\n' +
		'  for (let i = 0; i < sh.length; i++) { const d = document.createElement("div"); d.textContent = String(i + 1) + ". " + sh[i].text; containerEl.appendChild(d); }\n' +
		'  const ov = Math.max(0, p.length - ESV_MAX_QUEUED_DISPLAY);\n' +
		'  if (ov > 0) { const m = document.createElement("div"); m.textContent = "+" + ov + " more queued"; containerEl.appendChild(m); }\n' +
		'  return { shown: sh.length, overflow: ov };\n' +
		'}\n' +
		'function esvOpenPreviewWithTimeout(timeoutMs, openFn, onTimeout, onLateClose) {\n' +
		'  const seq = ++artifactOpenSeq; let settled = false; let timedOut = false;\n' +
		'  if (artifactOpenTimer !== 0) { clearTimeout(artifactOpenTimer); artifactOpenTimer = 0; }\n' +
		'  artifactOpenTimer = setTimeout(() => { if (seq !== artifactOpenSeq || settled) return; timedOut = true; artifactOpenTimer = 0; if (onTimeout) onTimeout(seq); }, timeoutMs || 4000);\n' +
		'  const finish = () => { if (seq !== artifactOpenSeq || timedOut) { if (onLateClose) onLateClose(seq); return false; } settled = true; clearTimeout(artifactOpenTimer); artifactOpenTimer = 0; return true; };\n' +
		'  openFn(finish, () => seq === artifactOpenSeq && !timedOut);\n' +
		'  return seq;\n' +
		'}\n' +
		'async function copyToClipboardWithStatus(text) {\n' +
		'  return { ok: false, method: "none", reason: "clipboard_unavailable" };\n' +
		'}\n' +
		'function renderMarkdownInto(container, md, opts) {\n' +
		'  const split = esvSplitStreamingMarkdown(md, !!(opts && opts.streaming));\n' +
		'  const stableMd = split.stable;\n' +
		'  const fenceRe = /```([a-zA-Z0-9_+-]*)\\n([\\s\\S]*?)(?:```|$)/g;\n' +
		'  let m = fenceRe.exec(stableMd);\n' +
		'  while (m !== null) {\n' +
		'    const b = document.createElement("div"); b.setAttribute("class", "code-block");\n' +
		'    b.textContent = m[2]; container.appendChild(b);\n' +
		'    m = fenceRe.exec(stableMd);\n' +
		'  }\n' +
		'  if (split.tail.length > 0) {\n' +
		'    const t = document.createElement("pre"); t.setAttribute("class", "md-streaming-tail");\n' +
		'    t.setAttribute("data-held", split.heldReason); t.textContent = split.tail; container.appendChild(t);\n' +
		'  }\n' +
		'}\n'
	pos_js += 'const ESV_SSE_SETTLE_MS = 400;\n' +
		'const ESV_SSE_MAX_SETTLE_MS = 1600;\n' +
		'const ESV_SSE_KEEPALIVE_MS = 25000;\n' +
		'function esvIsSurfaceVisible(node) {\n' +
		'  if (typeof document !== "undefined" && document.hidden) return false;\n' +
		'  if (!node || node.isConnected === false) return false;\n' +
		'  let cur = node;\n' +
		'  while (cur) {\n' +
		'    if (cur.hidden === true) return false;\n' +
		'    if (cur.style && cur.style.display === "none") return false;\n' +
		'    if (cur.classList && typeof cur.classList.contains === "function" && cur.classList.contains("tab-panel") && !cur.classList.contains("active")) return false;\n' +
		'    cur = cur.parentElement || cur.parentNode || null;\n' +
		'  }\n' +
		'  return true;\n' +
		'}\n' +
		'function esvFlushEdgeRefresh() {\n' +
		'  if (esvSseState.edgeTimer !== 0) { clearTimeout(esvSseState.edgeTimer); esvSseState.edgeTimer = 0; }\n' +
		'  esvSseState.edgeFirstQueuedAt = 0;\n' +
		'  const topics = Object.keys(esvSseState.edgeTopics || {}); esvSseState.edgeTopics = Object.create(null);\n' +
		'  if (!topics.length || document.hidden || paused) return { flushed: 0, topics: [] };\n' +
		'  const activeSurface = (typeof document.querySelector === "function") ? document.querySelector(".tab-panel.active") : undefined;\n' +
		'  if (activeSurface === undefined || esvIsSurfaceVisible(activeSurface)) { void pollAll(); }\n' +
		'  return { flushed: topics.length, topics };\n' +
		'}\n' +
		'function esvScheduleEdgeRefresh(topic, delayMs) {\n' +
		'  if (!esvSseState.edgeTopics) esvSseState.edgeTopics = Object.create(null);\n' +
		'  const nowMs = Date.now();\n' +
		'  if (!esvSseState.edgeFirstQueuedAt) esvSseState.edgeFirstQueuedAt = nowMs;\n' +
		'  esvSseState.edgeTopics[String(topic || "status")] = true;\n' +
		'  if (esvSseState.edgeTimer !== 0) { clearTimeout(esvSseState.edgeTimer); esvSseState.edgeTimer = 0; }\n' +
		'  const baseWait = delayMs !== undefined ? delayMs : ESV_SSE_SETTLE_MS;\n' +
		'  const rem = Math.max(0, ESV_SSE_MAX_SETTLE_MS - Math.max(0, nowMs - esvSseState.edgeFirstQueuedAt));\n' +
		'  if (rem === 0) { esvFlushEdgeRefresh(); return; }\n' +
		'  esvSseState.edgeTimer = setTimeout(() => { esvFlushEdgeRefresh(); }, Math.min(baseWait, rem));\n' +
		'}\n' +
		'function showPollStatus() {\n' +
		'  const span = el("last_poll"); const b = document.getElementById("stale_alarm_banner");\n' +
		'  const kaActive = esvSseState.connected && esvSseState.persistentStream && esvSseState.lastKeepaliveAt > 0;\n' +
		'  const kaAgeMs = kaActive ? Math.max(0, Date.now() - esvSseState.lastKeepaliveAt) : 0;\n' +
		'  const kaMaxMs = ESV_SSE_KEEPALIVE_MS * 2;\n' +
		'  const kaStale = kaActive && kaAgeMs > kaMaxMs;\n' +
		'  const kaSec = Math.round(kaAgeMs / 1000);\n' +
		'  span.textContent = kaActive ? ("1s ago · sse ka " + kaSec + "s" + (kaStale ? " — KA STALE" : "")) : "1s ago";\n' +
		'  span.className = kaStale ? "meta mono stale_amber" : "meta mono";\n' +
		'  if (b !== null) { if (kaStale) { b.style.display = "block"; b.textContent = "STALE SERVER ALARM: SSE keepalive overdue (" + kaSec + "s)"; } else { b.style.display = "none"; } }\n' +
		'}\n' +
		'function esvCountDagCrossings(layers, edges) {\n' +
		'  const pos = Object.create(null);\n' +
		'  for (let l = 0; l < layers.length; l++) for (let i = 0; i < layers[l].length; i++) pos[layers[l][i]] = { layer: l, order: i };\n' +
		'  let c = 0;\n' +
		'  for (let l = 0; l + 1 < layers.length; l++) {\n' +
		'    const sp = [];\n' +
		'    for (const e of edges) { const pu = pos[e.from]; const pv = pos[e.to]; if (pu && pv && pu.layer <= l && pv.layer >= l + 1) { const d = pv.layer - pu.layer; sp.push([pu.order + (pv.order - pu.order) * ((l - pu.layer) / d), pu.order + (pv.order - pu.order) * ((l + 1 - pu.layer) / d)]); } }\n' +
		'    for (let i = 0; i < sp.length; i++) for (let j = i + 1; j < sp.length; j++) if ((sp[i][0] - sp[j][0]) * (sp[i][1] - sp[j][1]) < 0) c++;\n' +
		'  }\n' +
		'  return c;\n' +
		'}\n' +
		'function esvLayoutLayeredDag(nodes, edges, opts) {\n' +
		'  const cmp = (a, b) => (a < b ? -1 : (a > b ? 1 : 0));\n' +
		'  const map = Object.create(null); const ids = [];\n' +
		'  for (const n of (nodes || [])) { const id = String(n.id); if (!Object.prototype.hasOwnProperty.call(map, id)) { map[id] = n; ids.push(id); } }\n' +
		'  ids.sort(cmp);\n' +
		'  const adj = Object.create(null); const pred = Object.create(null); const inD = Object.create(null); for (const id of ids) { adj[id] = []; pred[id] = []; inD[id] = 0; }\n' +
		'  const uEdges = [];\n' +
		'  for (const e of (edges || [])) { if (e.from === e.to) return { ok: false, error: "cycle_detected", layers: [], positions: {}, edges: [], crossings: -1, naiveCrossings: -1 }; if (Object.prototype.hasOwnProperty.call(map, e.from) && Object.prototype.hasOwnProperty.call(map, e.to)) uEdges.push({ from: e.from, to: e.to }); }\n' +
		'  uEdges.sort((a, b) => cmp(a.from, b.from) || cmp(a.to, b.to));\n' +
		'  for (const e of uEdges) { adj[e.from].push(e.to); pred[e.to].push(e.from); inD[e.to]++; }\n' +
		'  const q = ids.filter((id) => inD[id] === 0); const topo = [];\n' +
		'  while (q.length) { q.sort(cmp); const u = q.shift(); topo.push(u); for (const v of adj[u]) { if (--inD[v] === 0) q.push(v); } }\n' +
		'  if (topo.length !== ids.length) return { ok: false, error: "cycle_detected", layers: [], positions: {}, edges: [], crossings: -1, naiveCrossings: -1 };\n' +
		'  const lOf = Object.create(null); let maxL = 0;\n' +
		'  for (const u of topo) { let l = 0; for (const p of pred[u]) l = Math.max(l, lOf[p] + 1); lOf[u] = l; maxL = Math.max(maxL, l); }\n' +
		'  const layers = Array.from({ length: maxL + 1 }, () => []); for (const id of ids) layers[lOf[id]].push(id);\n' +
		'  const naiveCrossings = esvCountDagCrossings(layers, uEdges); let bestL = layers.map((r) => r.slice()); let bestC = naiveCrossings;\n' +
		'  const sweep = (l, nm) => { const ord = Object.create(null); for (let ll = 0; ll < layers.length; ll++) layers[ll].forEach((x, idx) => { ord[x] = idx; }); const sc = layers[l].map((id, idx) => { const ns = nm[id]; return { id, s: ns.length ? ns.reduce((a, x) => a + ord[x], 0) / ns.length : idx }; }); sc.sort((a, b) => a.s !== b.s ? a.s - b.s : cmp(a.id, b.id)); layers[l] = sc.map((x) => x.id); };\n' +
		'  const rec = () => { const c = esvCountDagCrossings(layers, uEdges); if (c < bestC) { bestC = c; bestL = layers.map((r) => r.slice()); } };\n' +
		'  for (let l = 1; l <= maxL; l++) sweep(l, pred); rec();\n' +
		'  for (let l = maxL - 1; l >= 0; l--) sweep(l, adj); rec();\n' +
		'  for (let l = 1; l <= maxL; l++) sweep(l, pred); rec();\n' +
		'  const positions = Object.create(null); for (let l = 0; l < bestL.length; l++) bestL[l].forEach((id, i) => { positions[id] = { x: i * 100, y: l * 60, w: 80, h: 24, layer: l, order: i, node: map[id] }; });\n' +
		'  return { ok: true, error: "", layers: bestL, positions, edges: uEdges, crossings: bestC, naiveCrossings };\n' +
		'}\n'
	pos_js += 'function imgStudioSanitizeSvg(rawSvg) {\n' +
		"  const s = String(rawSvg || '');\n" +
		'  const doc = new DOMParser().parseFromString(s, "image/svg+xml");\n' +
		'  if (!doc || doc.querySelector("parsererror")) return { ok: false, svg: "" };\n' +
		'  const badTags = ["script","foreignobject","animate","set","use","image"];\n' +
		'  for (const t of badTags) { if (doc.querySelector(t)) return { ok: false, svg: "" }; }\n' +
		'  if (/\\son\\w+\\s*=|&#|javascript:|evil\\.example|url\\(\\/\\//i.test(s)) return { ok: false, svg: "" };\n' +
		'  return { ok: true, svg: new XMLSerializer().serializeToString(doc.documentElement) };\n' +
		'}\n' +
		'function buildConnectSnippet(agent, unmask) {\n' +
		"  return agent + ':' + (unmask ? 'raw' : 'masked') + ':' + typeof AbortController;\n" +
		'}\n' +
		'function imgStudioAgentHandleUiAction(ev) {\n' +
		"  return document.getElementById('ok_target_id');\n" +
		'}\n'

	pos_dir := write_fixture(tmp_dir, 'pos', pos_js, pos_html) or {
		eprintln('FAIL [admin_ui_runtime_gate:self-test]: write pos failed: ${err}')
		return 1
	}
	if run_gate(pos_dir) != 0 {
		eprintln('FAIL [admin_ui_runtime_gate:self-test]: positive fixture failed')
		return 1
	}

	cases := [
		['syn', 'function broken( {\n', pos_html, 'syntax error sabotage passed'],
		['xss', pos_js.replace('const badTags = ["script","foreignobject","animate","set","use","image"];', 'const badTags = [];').replace('/\\son\\w+\\s*=|&#|javascript:|evil\\.example|url\\(\\/\\//i.test(s)', 'false'), pos_html, 'unsafe SVG sanitizer sabotage passed'],
		['dom', pos_js, '<!DOCTYPE html><html lang="en"><head><title>T</title></head><body><nav><button>H</button></nav><main><label for="other_id">O</label><input id="other_id" type="text"></main></body></html>\n', 'missing DOM ID sabotage passed'],
		['csrf', pos_js.replace("headers['X-ESV-Write'] = '1'", "headers['X-Other'] = '1'"), pos_html, 'missing X-ESV-Write sabotage passed'],
		['sse', pos_js.replace('const ESV_SSE_MAX_ATTEMPTS = 8;', 'const ESV_SSE_MAX_ATTEMPTS = 99;'), pos_html, 'unbounded SSE max attempts sabotage passed'],
		['qtok', pos_js + 'const badUrl = "/api/events?api_key=leak";\n', pos_html, 'SSE query-token leak sabotage passed'],
		['nodisp', pos_js.replace('function imgStudioAgentHandleUiAction(ev)', 'function removedDispatcher(ev)'), pos_html, 'missing dispatcher sabotage passed'],
		['stale', pos_js.replace('return !(state && state.connected && state.persistentStream);', 'return false;'), pos_html, 'disabled periodic REST refresh sabotage passed'],
		['bidi', pos_js + '// \u202espoof\n', pos_html, 'bidi override sabotage passed'],
		['zwsp', pos_js, pos_html.replace('Target', 'Tar\u200bget'), 'zero-width spoof sabotage passed'],
		['wcag_lang', pos_js, pos_html.replace('lang="en"', ''), 'missing html lang sabotage passed'],
		['wcag_vp', pos_js, pos_html.replace('width=device-width, initial-scale=1', 'width=device-width, user-scalable=no'), 'viewport zoom-disable sabotage passed'],
		['wcag_tab', pos_js, pos_html.replace('tabindex="0"', 'tabindex="3"'), 'positive tabindex sabotage passed'],
		['wcag_lbl', pos_js, pos_html.replace('<label for="ok_target_id">Target</label>', ''), 'unlabeled input sabotage passed'],
		['wcag_af', pos_js, pos_html.replace('type="text"', 'type="text" autofocus'), 'autofocus ban sabotage passed'],
		['wcag_lm', pos_js, pos_html.replace('<main>', '<div>').replace('</main>', '</div>'), 'missing main landmark sabotage passed'],
		['wcag_btn', pos_js, pos_html.replace('<button type="button">Home</button>', '<button type="button">...</button>'), 'bare button name sabotage passed'],
		['wcag_dupbtn', pos_js, pos_html.replace('<button type="button">Home</button>', '<button type="button">Save</button><button type="button">Save</button>'), 'duplicate sibling button name sabotage passed'],
		['mdleak', pos_js.replace('    m = fenceRe.exec(stableMd);', '    m = fenceRe.exec(md);'), pos_html, 'renderMarkdownInto raw md leak sabotage passed'],
		['nosurf', pos_js.replace('if (cur.classList && typeof cur.classList.contains === "function" && cur.classList.contains("tab-panel") && !cur.classList.contains("active")) return false;', ''), pos_html, 'no-surface inactive tab-panel sabotage passed'],
		['dagcyc', pos_js.replace('if (topo.length !== ids.length) return { ok: false, error: "cycle_detected", layers: [], positions: {}, edges: [], crossings: -1, naiveCrossings: -1 };', ''), pos_html, 'DAG cycle rejection bypass sabotage passed'],
		['edgeset', pos_js.replace('const ESV_SSE_SETTLE_MS = 400;', 'const ESV_SSE_SETTLE_MS = 0;'), pos_html, 'edge-settle debounce removal sabotage passed'],
		['edgemax', pos_js.replace('if (rem === 0) { esvFlushEdgeRefresh(); return; }\n  esvSseState.edgeTimer = setTimeout(() => { esvFlushEdgeRefresh(); }, Math.min(baseWait, rem));', 'esvSseState.edgeTimer = setTimeout(() => { esvFlushEdgeRefresh(); }, baseWait);'), pos_html, 'edge-settle max-wait starvation sabotage passed'],
		['dagproto', pos_js.replace('const positions = Object.create(null);', 'const positions = {};'), pos_html, 'DAG null-prototype map sabotage passed'],
		['pollint', pos_js.replace('state.timer = setTimeout(async () => {', 'state.timer = setInterval(async () => {'), pos_html, 'overlapping setInterval poller regression sabotage passed'],
		['pollgen', pos_js.replace('if (myGen !== state.pollGen) return;', ''), pos_html, 'missing pollGen stale-tick guard sabotage passed'],
	]
	for c in cases {
		c_dir := write_fixture(tmp_dir, c[0], c[1], c[2]) or { return 1 }
		if run_gate(c_dir) == 0 {
			eprintln('FAIL [admin_ui_runtime_gate:self-test]: ${c[3]}')
			return 1
		}
	}

	println('SELF-TEST VERDICT: GREEN (1 positive + ${cases.len} sabotage RED proofs passed)')
	return 0
}

fn main() {
	mut repo_root := os.getwd()
	mut self_test := false
	args := os.args[1..]
	mut i := 0
	for i < args.len {
		match args[i] {
			'--repo' {
				if i + 1 >= args.len || args[i + 1].len == 0 {
					eprintln('FATAL: --repo requires a path')
					exit(2)
				}
				repo_root = args[i + 1]
				i += 2
			}
			'--self-test' {
				self_test = true
				i++
			}
			'-h', '--help' {
				println('Usage: es-ui-gate [--repo <path>] [--self-test]')
				exit(0)
			}
			else {
				eprintln('FATAL: unknown argument: ${args[i]}')
				exit(2)
			}
		}
	}
	if self_test {
		exit(run_self_test())
	}
	exit(run_gate(repo_root))
}
