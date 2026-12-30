module web_tools

import json2
import net.http
import os
import server.infra
import server.security
import strings
import sync
import sys
import time

const web_search_cache_ttl_sec = i64(60)
const web_search_cache_max_entries = 256
const web_search_max_results = 5
const web_search_max_bytes = 2 * 1024 * 1024
const web_fetch_max_bytes = 1_000_000
const web_fetch_max_chars = 8_000
const web_fetch_max_redirects = 10
const web_block_visible_ceiling = 600
const web_min_readable_chars = 200
const web_search_ua = 'esv-web-search/1.0'
const web_fetch_ua = 'esv-web-fetch/1.0'

pub struct WebToolsConfig {
pub mut:
	searxng_url    string
	allowed_nets   string
	obscura_bin    string
	enable_obscura bool
	home_dir       string
	tz             string = 'UTC'
	no_proxy       string
}

struct WebSearchCacheEntry {
	result    string
	stored_at i64
}

pub struct WebSearchCache {
mut:
	mu      sync.Mutex
	entries map[string]WebSearchCacheEntry
	order   []string
}

fn (mut c WebSearchCache) prune_expired_unlocked(now i64) {
	mut kept := []string{cap: c.order.len}
	for k in c.order {
		if entry := c.entries[k] {
			if now - entry.stored_at < web_search_cache_ttl_sec {
				kept << k
				continue
			}
			c.entries.delete(k)
		}
	}
	c.order = kept
}

fn (mut c WebSearchCache) get(key string) ?string {
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	entry := c.entries[key] or { return none }
	now := time.now().unix()
	if now - entry.stored_at >= web_search_cache_ttl_sec {
		c.entries.delete(key)
		c.order = c.order.filter(it != key)
		return none
	}
	return entry.result
}

fn (mut c WebSearchCache) set(key string, val string) {
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	now := time.now().unix()
	if key !in c.entries {
		c.prune_expired_unlocked(now)
		for c.entries.len >= web_search_cache_max_entries && c.order.len > 0 {
			evict := c.order[0]
			c.order = c.order[1..].clone()
			c.entries.delete(evict)
		}
		c.order << key
	}
	c.entries[key] = WebSearchCacheEntry{
		result:    val
		stored_at: now
	}
}

pub fn (mut c WebSearchCache) evict_for_pressure() int {
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	before := c.entries.len
	c.entries.clear()
	c.order = []string{}
	return before
}

// ============================================================================
// Web Search (SearXNG)
// ============================================================================

fn normalize_search_queries(args_json string) []string {
	raw_any := json2.decode[json2.Any](args_json) or { return []string{} }
	if raw_any !is map[string]json2.Any {
		return []string{}
	}
	obj := raw_any.as_map()
	mut use_queries := false
	mut raw_val := json2.Any(json2.null)
	if qv := obj['query'] {
		match qv {
			json2.Null {
				use_queries = true
			}
			string {
				if qv.trim_space().len == 0 {
					use_queries = true
				} else {
					raw_val = qv
				}
			}
			else {
				raw_val = qv
			}
		}
	} else {
		use_queries = true
	}
	if use_queries {
		if qsv := obj['queries'] {
			raw_val = qsv
		} else {
			return []string{}
		}
	}

	mut items := []json2.Any{}
	match raw_val {
		[]json2.Any {
			items = raw_val.clone()
		}
		json2.Null {
			return []string{}
		}
		else {
			s := raw_val.str().trim_space()
			if s.len == 0 {
				return []string{}
			}
			items << raw_val
		}
	}

	mut out := []string{}
	for item in items {
		if item is json2.Null {
			continue
		}
		s := item.str().trim_space()
		if s.len > 0 {
			out << s
			if out.len >= 4 {
				break
			}
		}
	}
	return out
}

fn url_encode_query_component(s string) string {
	mut sb := strings.new_builder(s.len * 3)
	for b in s.bytes() {
		if (b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`) || (b >= `0` && b <= `9`)
			|| b == `-` || b == `_` || b == `.` || b == `~` {
			sb.write_u8(b)
		} else if b == ` ` {
			sb.write_u8(`+`)
		} else {
			sb.write_string('%${b:02X}')
		}
	}
	return sb.str()
}

struct SearchResultItem {
	title   string
	url     string
	snippet string
}

fn searxng_effective_allowed_nets(searxng_url string, allowed_nets string) string {
	_, host := extract_scheme_and_host(searxng_url) or { return allowed_nets }
	hl := host.to_lower()
	if hl != 'localhost' && hl != '127.0.0.1' && hl != '::1' {
		return allowed_nets
	}
	loopback_nets := '127.0.0.0/8,::1/128'
	if allowed_nets.trim_space().len > 0 {
		return '${allowed_nets},${loopback_nets}'
	}
	return loopback_nets
}

fn query_searxng(searxng_url string, allowed_nets string, query string, no_proxy_cfg string, mut wt_st WebToolsState, mut infra_st infra.ServerInfraState) ![]SearchResultItem {
	base := searxng_url.trim_space().trim_right('/')
	if base.len == 0 {
		return error('searxng_url is not configured')
	}
	req_url := '${base}/search?q=${url_encode_query_component(query)}&format=json'
	eff_allowed := searxng_effective_allowed_nets(base, allowed_nets)
	fetched := fetch_url_pinned_ex(req_url, eff_allowed, web_search_ua, web_search_max_bytes,
		no_proxy_cfg, mut wt_st, mut infra_st) or {
		return error('HTTP request failed: ${err}')
	}
	resp := fetched.resp
	if resp.status_code >= 400 {
		return error('HTTP Error ${resp.status_code}')
	}
	if fetched.truncated {
		return error('SearXNG response exceeded ${web_search_max_bytes} byte cap')
	}
	raw_body := resp.body
	parsed := json2.decode[json2.Any](raw_body) or {
		return error('SearXNG returned invalid JSON: ${err}')
	}
	if parsed !is map[string]json2.Any {
		return error('SearXNG returned non-object JSON')
	}
	obj := parsed.as_map()
	mut items := []SearchResultItem{}
	if res_any := obj['results'] {
		if res_any is []json2.Any {
			for r in res_any {
				if items.len >= web_search_max_results {
					break
				}
				if r !is map[string]json2.Any {
					continue
				}
				rm := r.as_map()
				title := if t := rm['title'] {
					if t is json2.Null { '' } else { t.str() }
				} else {
					''
				}
				u := if uv := rm['url'] {
					if uv is json2.Null { '' } else { uv.str() }
				} else {
					''
				}
				content := if cv := rm['content'] {
					if cv is json2.Null { '' } else { cv.str() }
				} else {
					''
				}
				snippet := if content.len > 500 {
					content[..security.utf8_safe_floor_idx(content, 500)]
				} else {
					content
				}
				items << SearchResultItem{
					title:   title
					url:     u
					snippet: snippet
				}
			}
		}
	}
	return items
}

fn encode_json_error(code string, msg string, extra map[string]json2.Any) string {
	mut m := map[string]json2.Any{}
	m['success'] = json2.Any(false)
	m['error_code'] = json2.Any(code)
	for k, v in extra {
		m[k] = v
	}
	m['error'] = json2.Any(msg)
	return json2.Any(m).json_str()
}

pub fn execute_web_search_with_state(args_json string, cfg WebToolsConfig, mut cache WebSearchCache, mut wt_st WebToolsState, mut infra_st infra.ServerInfraState) string {
	queries := normalize_search_queries(args_json)
	if queries.len == 0 {
		return encode_json_error('invalid_request', 'query is required', map[string]json2.Any{})
	}
	// Length-prefixed JSON encoding eliminates \x00 cache-key collisions.
	mut key_parts := []string{cap: queries.len + 2}
	key_parts << cfg.searxng_url
	key_parts << cfg.allowed_nets
	for q in queries {
		key_parts << q
	}
	cache_key := json2.encode(key_parts)
	if cached := cache.get(cache_key) {
		return cached
	}

	mut errors := []string{}
	mut seen := map[string]bool{}
	mut results := []json2.Any{}
	for q in queries {
		items := query_searxng(cfg.searxng_url, cfg.allowed_nets, q, cfg.no_proxy, mut wt_st,
			mut infra_st) or {
			errors << err.msg()
			continue
		}
		for item in items {
			if item.url.len == 0 || item.url in seen {
				continue
			}
			seen[item.url] = true
			mut rm := map[string]json2.Any{}
			rm['title'] = json2.Any(item.title)
			rm['url'] = json2.Any(item.url)
			rm['snippet'] = json2.Any(item.snippet)
			results << json2.Any(rm)
		}
	}

	if errors.len == queries.len {
		return encode_json_error('search_failed', 'search failed: ${errors[0]}', map[string]json2.Any{})
	}

	mut out := map[string]json2.Any{}
	out['success'] = json2.Any(true)
	out['query'] = json2.Any(queries[0])
	out['results'] = json2.Any(results)
	res_json := json2.Any(out).json_str()
	cache.set(cache_key, res_json)
	return res_json
}

// ============================================================================
// SSRF / Scheme / DNS-Rebinding Guard
// ============================================================================
// SSRF Guards: Delegated to canonical server.infra implementations
// ============================================================================

fn extract_scheme_and_host(raw_url string) !(string, string) {
	u := raw_url.trim_space()
	scheme_end := u.index('://') or {
		return error('unsupported URL scheme (only http/https allowed)')
	}
	scheme := u[..scheme_end].to_lower()
	if scheme != 'http' && scheme != 'https' {
		return error('unsupported URL scheme: ${scheme} (only http/https allowed)')
	}
	rest := u[scheme_end + 3..]
	mut auth_end := rest.len
	for i, ch in rest.bytes() {
		if ch == `/` || ch == `?` || ch == `#` {
			auth_end = i
			break
		}
	}
	authority := rest[..auth_end]
	default_port := if scheme == 'https' { 443 } else { 80 }
	host, _ := parse_validated_authority_host_port(authority, default_port)!
	return scheme, host
}

pub fn validate_fetch_url(raw_url string, allowed_nets string) !string {
	mut tmp_dns := PartitionedDnsCache{}
	return validate_fetch_url_in(mut tmp_dns, raw_url, allowed_nets)
}

pub fn validate_fetch_url_in(mut dns_cache PartitionedDnsCache, raw_url string, allowed_nets string) !string {
	norm_url := unwrap_and_normalize_fetch_url(raw_url)!
	_, host := extract_scheme_and_host(norm_url)!
	ips := resolve_host_ips_cached_in(mut dns_cache, host)!
	allowed := infra.parse_allowed_nets(allowed_nets)
	for ip_str in ips {
		ip := infra.parse_ip_addr(ip_str) or {
			return error('ssrf_refused: invalid resolved address (${ip_str})')
		}
		infra.validate_resolved_ip(ip, host, allowed)!
	}
	return host
}

// ============================================================================
// HTML Entity Decoding & Block-Page Detection
// ============================================================================

fn decode_html_entities(s string) string {
	mut sb := strings.new_builder(s.len)
	mut i := 0
	for i < s.len {
		if s[i] == `&` {
			if semi := s.index_after(';', i + 1) {
				if semi - i <= 12 {
					ent := s[i + 1..semi]
					if ent == 'amp' {
						sb.write_u8(`&`)
						i = semi + 1
						continue
					} else if ent == 'lt' {
						sb.write_u8(`<`)
						i = semi + 1
						continue
					} else if ent == 'gt' {
						sb.write_u8(`>`)
						i = semi + 1
						continue
					} else if ent == 'quot' {
						sb.write_u8(`"`)
						i = semi + 1
						continue
					} else if ent == 'apos' || ent == '#39' {
						sb.write_u8(`'`)
						i = semi + 1
						continue
					} else if ent == 'nbsp' {
						sb.write_u8(` `)
						i = semi + 1
						continue
					} else if ent.starts_with('#x') || ent.starts_with('#X') {
						hex_part := ent[2..]
						if hex_part.len > 0 {
							code := ('0x' + hex_part).int()
							if code > 0 && code <= 0x10ffff {
								sb.write_string(rune(code).str())
								i = semi + 1
								continue
							}
						}
					} else if ent.starts_with('#') && ent.len > 1 {
						code := ent[1..].int()
						if code > 0 && code <= 0x10ffff {
							sb.write_string(rune(code).str())
							i = semi + 1
							continue
						}
					}
				}
			}
		}
		sb.write_u8(s[i])
		i++
	}
	return sb.str()
}

fn collapse_whitespace(s string) string {
	mut sb := strings.new_builder(s.len)
	mut in_ws := true
	for b in s.bytes() {
		if b == ` ` || b == `\t` || b == `\n` || b == `\r` || b == `\f` || b == `\v` {
			if !in_ws {
				sb.write_u8(` `)
				in_ws = true
			}
		} else {
			sb.write_u8(b)
			in_ws = false
		}
	}
	res := sb.str()
	return res.trim_space()
}

fn extract_page_title(raw string) string {
	lower := raw.to_lower()
	start := lower.index('<title') or { return '' }
	gt := lower.index_after('>', start) or { return '' }
	end := lower.index_after('</title>', gt + 1) or { return '' }
	return collapse_whitespace(decode_html_entities(raw[gt + 1..end])).to_lower()
}

const challenge_title_patterns = [
	'just a moment',
	'attention required',
	'you have been blocked',
	'access denied',
	'access restricted',
	'access to this page has been denied',
	'pardon our interruption',
	'unusual traffic',
	'verify you are human',
	'are you a human',
	'are you a robot',
	'not a robot',
	'please enable javascript and cookies',
	'bot or automated tool',
	'request blocked',
	'security check',
]

const challenge_structure_markers = [
	'/cdn-cgi/challenge-platform/',
	'window._cf_chl_opt',
	'cf_chl_opt',
	'cf-chl-widget',
	'cf-turnstile',
	'challenges.cloudflare.com/turnstile',
	'px-captcha',
	'perimeterx',
	'_pxhd',
	'datadome',
	'hcaptcha.com',
	'recaptcha/api.js',
]

const challenge_phrases = [
	'just a moment',
	'verify you are',
	'are you a human',
	'not a robot',
	'unusual traffic',
	'enable javascript',
	'enable js and',
	'continue shopping',
	'enter the characters',
	'type the characters',
	'access denied',
	'access restricted',
	'request blocked',
	'security check',
	'temporarily unavailable',
]

pub fn detect_fetch_block(status int, headers map[string]string, raw_html string, visible_text string) (bool, string, string) {
	// 1. cf-mitigated header (case-insensitive)
	for k, v in headers {
		if k.to_lower() == 'cf-mitigated' && v.trim_space().len > 0 {
			return true, 'cloudflare_challenge', 'cf-mitigated: ${v.trim_space()}'
		}
	}

	// 2. Decisive <title> patterns
	title := extract_page_title(raw_html)
	if title.len > 0 {
		for pat in challenge_title_patterns {
			if title.contains(pat) {
				return true, 'challenge_page', "title='${title}'"
			}
		}
	}

	// 3. HTTP 401 / 403 / 429
	if status == 401 {
		return true, 'http_401_auth_required', 'HTTP 401'
	}
	if status == 403 {
		return true, 'http_403_forbidden', 'HTTP 403'
	}
	if status == 429 {
		return true, 'http_429_rate_limited', 'HTTP 429'
	}

	// 4. Structural markers or challenge phrases
	raw_lower := raw_html.to_lower()
	text_lower := visible_text.to_lower()
	mut has_marker := false
	for m in challenge_structure_markers {
		if raw_lower.contains(m) {
			has_marker = true
			break
		}
	}
	if !has_marker {
		for p in challenge_phrases {
			if text_lower.contains(p) {
				has_marker = true
				break
			}
		}
	}
	if !has_marker {
		return false, '', ''
	}
	if visible_text.len < web_block_visible_ceiling {
		return true, 'challenge_shell', 'HTTP ${status}, ${visible_text.len} readable chars'
	}
	if status >= 500 {
		return true, 'challenge_shell', 'HTTP ${status} with challenge markers'
	}
	return false, '', ''
}

// ============================================================================
// Web Fetch + Headless Render Ladder (Obscura)
// ============================================================================

fn is_obscura_under_cwd(real string, real_cwd string) bool {
	return real_cwd.len > 1 && (real == real_cwd || real.starts_with(real_cwd + '/'))
}

fn is_obscura_candidate_safe(cand string, cwd string, allow_euid_leaf bool) string {
	raw := cand.trim_space()
	if raw.len == 0 || !os.is_abs_path(raw) {
		return ''
	}
	real := os.real_path(raw)
	if real.len == 0 || !os.is_abs_path(real) {
		return ''
	}
	real_cwd := if cwd.len > 0 { os.real_path(cwd) } else { '' }
	if is_obscura_under_cwd(real, real_cwd) {
		return ''
	}
	euid := sys.geteuid()
	leaf_st := os.lstat(real) or {
		eprintln('[web_tools] warn=obscura_leaf_stat_failed')
		return ''
	}
	if (leaf_st.mode & 0o170000) != 0o100000 {
		return ''
	}
	leaf_mode := leaf_st.mode & 0o7777
	if (leaf_mode & 0o111) == 0 || (leaf_mode & 0o022) != 0 {
		return ''
	}
	if leaf_st.uid != 0 && leaf_st.uid != euid {
		return ''
	}
	if !allow_euid_leaf && euid != 0 && leaf_st.uid == euid {
		return ''
	}
	mut cur := os.dir(real)
	for {
		st := os.lstat(cur) or {
			eprintln('[web_tools] warn=obscura_ancestor_stat_failed')
			return ''
		}
		if (st.mode & 0o170000) != 0o040000 {
			return ''
		}
		mode := st.mode & 0o7777
		has_sticky := (mode & 0o1000) != 0
		// Reject ancestors owned by euid (owner can chmod u+w) or foreign non-root users.
		if euid != 0 && st.uid == euid {
			return ''
		}
		if st.uid != 0 && st.uid != euid {
			return ''
		}
		// Reject group/world-writable directories without sticky bit S_ISVTX.
		if (mode & 0o022) != 0 && !has_sticky {
			return ''
		}
		if cur == '/' || cur.len == 0 {
			break
		}
		parent := os.dir(cur)
		if parent == cur {
			break
		}
		cur = parent
	}
	return real
}

fn resolve_obscura_bin(cfg WebToolsConfig) string {
	cwd := os.getwd()
	if cfg.obscura_bin.trim_space().len > 0 {
		p := cfg.obscura_bin.trim_space()
		if !os.is_executable(p) {
			return ''
		}
		// Explicit obscura_bin fails closed when unsafe (never falls through to PATH/HOME/opt).
		return is_obscura_candidate_safe(p, cwd, true)
	}
	if found := os.find_abs_path_of_executable('obscura') {
		if found.len > 0 && os.is_executable(found) {
			safe_found := is_obscura_candidate_safe(found, cwd, false)
			if safe_found.len > 0 {
				return safe_found
			}
		}
	}
	home := if cfg.home_dir.len > 0 { cfg.home_dir } else { os.home_dir() }
	if home.len > 0 {
		local_bin := os.join_path(home, '.local', 'bin', 'obscura')
		if os.is_executable(local_bin) {
			safe_local := is_obscura_candidate_safe(local_bin, cwd, false)
			if safe_local.len > 0 {
				return safe_local
			}
		}
	}
	opt_bin := '/opt/obscura/obscura'
	if os.is_executable(opt_bin) {
		safe_opt := is_obscura_candidate_safe(opt_bin, cwd, false)
		if safe_opt.len > 0 {
			return safe_opt
		}
	}
	return ''
}

struct ObscuraPipeRead {
	data      string
	truncated bool
}

struct ObscuraRenderResult {
	code             int
	stdout           string
	stdout_truncated bool
	stderr_bytes     int
}

const obscura_max_timeout_s = 30
const obscura_max_stdout_bytes = 2 * 1024 * 1024
const obscura_max_stderr_bytes = 64 * 1024
const obscura_term_grace_ms = 250
const obscura_kill_grace_ms = 2000
const obscura_sigterm = 15 // POSIX SIGTERM (not exported by src/sys)
const obscura_state_starting = u64(0)
const obscura_state_running = u64(1)
const obscura_state_reaping = u64(2)
const obscura_state_closed = u64(3)

struct ObscuraProcLifecycle {
mut:
	mu                sync.Mutex
	state             u64
	pid               int
	waiter_done       bool
	tmp_home          string
	cleanup_by_waiter bool
}

fn (mut l ObscuraProcLifecycle) try_mark_running(pid int) bool {
	l.mu.@lock()
	defer {
		l.mu.unlock()
	}
	if l.state != obscura_state_starting {
		return false
	}
	l.pid = pid
	l.state = obscura_state_running
	return true
}

fn (mut l ObscuraProcLifecycle) mark_closed() u64 {
	l.mu.@lock()
	defer {
		l.mu.unlock()
	}
	prev := l.state
	l.state = obscura_state_closed
	return prev
}

fn (mut l ObscuraProcLifecycle) kill_pgroup_if_live(sig int) bool {
	l.mu.@lock()
	defer {
		l.mu.unlock()
	}
	if l.state != obscura_state_running || l.pid <= 0 {
		return false
	}
	kill_obscura_pgroup_sig(l.pid, sig)
	return true
}

fn (mut l ObscuraProcLifecycle) begin_reap() {
	l.mu.@lock()
	defer {
		l.mu.unlock()
	}
	if l.state == obscura_state_starting || l.state == obscura_state_running {
		l.state = obscura_state_reaping
	}
}

fn (mut l ObscuraProcLifecycle) finish_waiter() (bool, string) {
	l.mu.@lock()
	defer {
		l.mu.unlock()
	}
	l.state = obscura_state_closed
	l.waiter_done = true
	return l.cleanup_by_waiter, l.tmp_home
}

fn (mut l ObscuraProcLifecycle) handoff_tmp_home_if_running() bool {
	l.mu.@lock()
	defer {
		l.mu.unlock()
	}
	if l.waiter_done {
		return false
	}
	l.cleanup_by_waiter = true
	return true
}

fn drain_obscura_pipe_capped(fd int, max_bytes int) ObscuraPipeRead {
	if fd < 0 {
		return ObscuraPipeRead{}
	}
	eff_max := if max_bytes > 0 { i64(max_bytes) } else { i64(0) }
	mut kept := []u8{}
	mut truncated := false
	mut buf := []u8{len: 8192}
	for {
		n := sys.read(fd, buf.data, u64(buf.len))
		if n < 0 {
			if sys.last_errno() == sys.eintr {
				continue
			}
			break
		}
		if n == 0 {
			break
		}
		got := int(n)
		// Pre-buffer bound check before slicing/appending so stdout never overflows cap.
		if eff_max <= 0 || i64(kept.len) >= eff_max {
			truncated = true
			continue
		}
		if i64(kept.len) > eff_max - i64(got) {
			rem := int(eff_max - i64(kept.len))
			if rem > 0 {
				kept << buf[..rem]
			}
			truncated = true
			continue
		}
		kept << buf[..got]
	}
	return ObscuraPipeRead{
		data:      kept.bytestr()
		truncated: truncated
	}
}

fn wait_obscura_proc(mut p os.Process, max_stdout_bytes int, mut life ObscuraProcLifecycle, ch chan ObscuraRenderResult) {
	err_ch := chan ObscuraPipeRead{cap: 1}
	err_fd := p.stdio_fd[2]
	spawn fn [err_fd, err_ch] () {
		err_ch <- drain_obscura_pipe_capped(err_fd, obscura_max_stderr_bytes)
	}()
	out_res := drain_obscura_pipe_capped(p.stdio_fd[1], max_stdout_bytes)
	// Always await stderr-drain fiber before reaping process and reading p.code.
	err_res := <-err_ch
	// Prevent timeout signaling once reaping starts (avoids PID-reuse kill window).
	life.begin_reap()
	p.wait()
	code := p.code
	p.close()
	do_cleanup, handed_tmp_home := life.finish_waiter()
	ch <- ObscuraRenderResult{
		code:             code
		stdout:           out_res.data
		stdout_truncated: out_res.truncated
		stderr_bytes:     err_res.data.len
	}
	if do_cleanup && handed_tmp_home.len > 0 {
		os.rmdir_all(handed_tmp_home) or {
			eprintln('[web_tools] warning: deferred rmdir_all failed on obscura tmp_home ${handed_tmp_home}: ${err}')
		}
	}
}

fn create_obscura_tmp_home() ?string {
	tmp_home := os.join_path(os.temp_dir(), 'obscura-${os.getpid()}-${time.now().unix_nano()}')
	os.mkdir(tmp_home, mode: 0o700) or { return none }
	st := os.lstat(tmp_home) or {
		os.rmdir_all(tmp_home) or {
			eprintln('[web_tools] warning: rmdir_all failed on obscura tmp_home: ${err}')
		}
		return none
	}
	if (st.mode & 0o170000) != 0o040000 || st.uid != sys.geteuid() || (st.mode & 0o077) != 0 {
		os.rmdir_all(tmp_home) or {
			eprintln('[web_tools] warning: rmdir_all failed on obscura tmp_home: ${err}')
		}
		return none
	}
	return tmp_home
}

fn kill_obscura_pgroup_sig(pid int, sig int) {
	if pid <= 0 {
		return
	}
	if sys.kill_pid(-pid, sig) != 0 {
		err_no := sys.last_errno()
		if err_no == sys.esrch {
			rc := sys.kill_pid(pid, sig)
			if rc != 0 && sys.last_errno() != sys.esrch {
				eprintln('[web_tools] warn=obscura_kill_failed sig=${sig} rc=${rc}')
			}
		} else {
			eprintln('[web_tools] warn=obscura_pgroup_kill_failed sig=${sig} errno=${err_no}')
		}
	}
}

fn kill_obscura_pgroup_escalated(mut life ObscuraProcLifecycle, ch chan ObscuraRenderResult) bool {
	if !life.kill_pgroup_if_live(obscura_sigterm) {
		select {
			_ := <-ch {
				return false
			}
			time.Duration(obscura_kill_grace_ms) * time.millisecond {
				return life.handoff_tmp_home_if_running()
			}
		}
	}
	select {
		_ := <-ch {
			return false
		}
		time.Duration(obscura_term_grace_ms) * time.millisecond {
		}
	}
	_ = life.kill_pgroup_if_live(sys.sigkill)
	// Join/drain waiter with bounded post-kill grace; on expiry transfer tmp_home cleanup to waiter.
	select {
		_ := <-ch {
			return false
		}
		time.Duration(obscura_kill_grace_ms) * time.millisecond {
			eprintln('[web_tools] warn=obscura_drain_grace_expired grace_ms=${obscura_kill_grace_ms}')
			return life.handoff_tmp_home_if_running()
		}
	}
	return false
}

fn close_obscura_stdin(mut p os.Process) {
	if p.stdio_fd[0] >= 0 {
		rc := sys.close(p.stdio_fd[0])
		if rc < 0 {
			eprintln('[web_tools] warn=obscura_fd_close_failed rc=${rc}')
		}
		p.stdio_fd[0] = -1
	}
}

fn render_with_obscura_timeout(url string, cfg WebToolsConfig, timeout_ms int, max_stdout_bytes int) ?string {
	// Require explicit opt-in and non-empty allowed_nets plus URL/SSRF validation
	// before invoking the headless renderer.
	if !cfg.enable_obscura {
		return none
	}
	if cfg.allowed_nets.trim_space().len == 0 {
		return none
	}
	validate_fetch_url(url, cfg.allowed_nets) or {
		eprintln('[web_tools] warn=obscura_url_rejected')
		return none
	}
	binp := resolve_obscura_bin(cfg)
	if binp.len == 0 {
		return none
	}
	tmp_home := create_obscura_tmp_home() or { return none }
	mut tmp_home_handed_off := false
	defer {
		if !tmp_home_handed_off {
			os.rmdir_all(tmp_home) or {
				eprintln('[web_tools] warning: rmdir_all failed on obscura tmp_home ${tmp_home}: ${err}')
			}
		}
	}
	mut p := os.new_process(binp)
	p.set_args(['fetch', url, '--dump', 'markdown', '--timeout', '${obscura_max_timeout_s}'])
	p.set_environment({
		'PATH':   '/usr/local/bin:/usr/bin:/bin'
		'LANG':   'C.UTF-8'
		'LC_ALL': 'C.UTF-8'
		'HOME':   tmp_home
	})
	p.set_redirect_stdio()
	p.use_pgroup = true
	mut life := &ObscuraProcLifecycle{
		tmp_home: tmp_home
	}
	p.run()
	pid := p.pid
	if pid <= 0 || p.stdio_fd[1] < 0 || p.stdio_fd[2] < 0 {
		_ = life.mark_closed()
		if pid > 0 {
			kill_obscura_pgroup_sig(pid, obscura_sigterm)
			kill_obscura_pgroup_sig(pid, sys.sigkill)
			p.wait()
		}
		close_obscura_stdin(mut p)
		p.close()
		return none
	}
	started := life.try_mark_running(pid)
	assert started
	close_obscura_stdin(mut p)
	ch := chan ObscuraRenderResult{cap: 1}
	spawn wait_obscura_proc(mut p, max_stdout_bytes, mut life, ch)
	mut res := ObscuraRenderResult{
		code: -1
	}
	mut finished := false
	eff_timeout_ms := if timeout_ms > 0 { timeout_ms } else { obscura_max_timeout_s * 1000 }
	select {
		r := <-ch {
			res = r
			finished = true
		}
		time.Duration(eff_timeout_ms) * time.millisecond {
			tmp_home_handed_off = kill_obscura_pgroup_escalated(mut life, ch)
			finished = false
		}
	}
	if finished && res.code == 0 {
		bounded := if res.stdout_truncated {
			res.stdout[..security.utf8_safe_floor_idx(res.stdout, res.stdout.len)]
		} else {
			res.stdout
		}
		trimmed := bounded.trim_space()
		if trimmed.len > 0 {
			return trimmed
		}
	}
	return none
}

fn render_with_obscura(url string, cfg WebToolsConfig) ?string {
	return render_with_obscura_timeout(url, cfg, obscura_max_timeout_s * 1000, obscura_max_stdout_bytes)
}

pub fn execute_web_search(args_json string, cfg WebToolsConfig, mut cache WebSearchCache) string {
	mut wt_st := new_web_tools_state()
	mut infra_st := infra.new_server_infra_state(infra.LogConfig{}, infra.TransportConfig{},
		infra.ServerToolConfig{}, unsafe { nil })
	return execute_web_search_with_state(args_json, cfg, mut cache, mut wt_st, mut infra_st)
}

pub fn execute_web_fetch(args_json string, cfg WebToolsConfig) string {
	mut wt_st := new_web_tools_state()
	mut infra_st := infra.new_server_infra_state(infra.LogConfig{}, infra.TransportConfig{},
		infra.ServerToolConfig{}, unsafe { nil })
	return execute_web_fetch_with_state(args_json, cfg, mut wt_st, mut infra_st)
}

pub fn execute_web_fetch_with_state(args_json string, cfg WebToolsConfig, mut wt_st WebToolsState, mut infra_st infra.ServerInfraState) string {
	raw_any := json2.decode[json2.Any](args_json) or {
		return encode_json_error('invalid_request', 'url is required', map[string]json2.Any{})
	}
	if raw_any !is map[string]json2.Any {
		return encode_json_error('invalid_request', 'url is required', map[string]json2.Any{})
	}
	obj := raw_any.as_map()
	raw_url := if uv := obj['url'] {
		if uv is json2.Null { '' } else { uv.str().trim_space() }
	} else {
		''
	}
	if raw_url.len == 0 {
		return encode_json_error('invalid_request', 'url is required', map[string]json2.Any{})
	}
	url := unwrap_and_normalize_fetch_url(raw_url) or {
		msg := err.msg()
		code := if msg.starts_with('ssrf_refused:') { 'ssrf_refused' } else { 'fetch_failed' }
		return encode_json_error(code, 'fetch refused: ${msg}', {
			'url': json2.Any(redact_url_for_log(raw_url))
		})
	}
	mut cancel_state := new_fetch_cancel_state()
	check_robots_for_fetch(url, cfg, cancel_state, mut wt_st, mut infra_st) or {
		_ = cancel_state.cancel_if_pending()
		msg := err.msg()
		if msg.starts_with('ssrf_refused:') {
			return encode_json_error('ssrf_refused', 'fetch refused: ${msg}', {
				'url': json2.Any(redact_url_for_log(url))
			})
		}
		if msg.starts_with('robots_disallowed:') {
			return encode_json_error('robots_disallowed', msg, {
				'url': json2.Any(redact_url_for_log(url))
			})
		}
	}

	mut cur_url := url
	mut resp := http.Response{}
	mut fetch_truncated := false
	mut got_final := false
	mut active_token := FetchWriterToken{}
	for _ in 0 .. web_fetch_max_redirects + 1 {
		if cancel_state.is_cancelled() {
			return encode_json_error('fetch_cancelled', 'fetch cancelled', {
				'url': json2.Any(redact_url_for_log(url))
			})
		}
		active_token = cancel_state.begin_attempt()
		fetched := fetch_url_pinned_ex(cur_url, cfg.allowed_nets, web_fetch_ua, web_fetch_max_bytes,
			cfg.no_proxy, mut wt_st, mut infra_st) or {
			_ = cancel_state.cancel_if_pending()
			msg := err.msg()
			if msg.starts_with('ssrf_refused:') {
				return encode_json_error('ssrf_refused', 'fetch refused: ${msg}', {
					'url': json2.Any(redact_url_for_log(url))
				})
			}
			return encode_json_error('fetch_failed', 'fetch failed: ${msg}', {
				'url': json2.Any(redact_url_for_log(url))
			})
		}
		resp = fetched.resp
		fetch_truncated = fetched.truncated
		if resp.status_code in [301, 302, 303, 307, 308] {
			loc := infra.header_get_opt(resp.header, .location)
			if loc.trim_space().len == 0 {
				got_final = true
				break
			}
			next_url := resolve_redirect_url_rfc3986(cur_url, loc)
			validate_outbound_redirect_target(cur_url, next_url) or {
				_ = cancel_state.cancel_if_pending()
				return encode_json_error('ssrf_refused', 'fetch refused: ${err.msg()}', {
					'url': json2.Any(redact_url_for_log(url))
				})
			}
			check_robots_for_fetch(next_url, cfg, cancel_state, mut wt_st, mut infra_st) or {
				_ = cancel_state.cancel_if_pending()
				rmsg := err.msg()
				rc := if rmsg.starts_with('ssrf_refused:') {
					'ssrf_refused'
				} else {
					'robots_disallowed'
				}
				return encode_json_error(rc, rmsg, {
					'url': json2.Any(redact_url_for_log(url))
				})
			}
			cur_url = next_url
			continue
		}
		got_final = true
		break
	}
	safe_url := redact_url_for_log(url)
	if !got_final || active_token.is_stale() || !active_token.try_commit()
		|| cancel_state.current_state() != fetch_cancel_committed {
		_ = cancel_state.cancel_if_pending()
		return encode_json_error('fetch_failed', 'fetch failed: too many redirects', {
			'url': json2.Any(safe_url)
		})
	}

	mut hdr_map := map[string]string{}
	for k in resp.header.keys() {
		if v := resp.header.get_custom(k) {
			hdr_map[k.to_lower()] = v
		}
	}
	ct := infra.header_get_opt(resp.header, .content_type)
	truncated_bytes := fetch_truncated || resp.body.len > web_fetch_max_bytes
	raw := if resp.body.len > web_fetch_max_bytes {
		resp.body[..security.utf8_safe_floor_idx(resp.body, web_fetch_max_bytes)]
	} else {
		resp.body
	}
	is_html := ct.to_lower().contains('html')
	mut text := if is_html {
		html_to_markdown_synth(strip_hidden_html_and_invisibles(raw))
	} else {
		strip_unicode_invisibles(raw.trim_space())
	}

	is_blocked, block_reason, block_detail := detect_fetch_block(resp.status_code, hdr_map,
		raw, text)
	if is_blocked {
		return encode_json_error('blocked', 'origin returned an anti-bot interstitial instead of the page (${block_detail}) — the content was NOT retrieved, do not summarize it',
			{
				'block_reason': json2.Any(block_reason)
				'http_status':  json2.Any(resp.status_code)
				'url':          json2.Any(safe_url)
			})
	}
	if resp.status_code >= 400 {
		return encode_json_error('fetch_failed', 'fetch failed: HTTP Error ${resp.status_code}',
			{
				'url': json2.Any(safe_url)
			})
	}

	has_script := raw.to_lower().contains('<script')
	mut rendered := false
	if is_html && has_script && text.len < web_min_readable_chars {
		if md := render_with_obscura(cur_url, cfg) {
			if md.len > text.len {
				text = md
				rendered = true
			}
		}
	}

	if is_html && has_script && text.len < web_min_readable_chars {
		suffix := if rendered { ' after rendering' } else { ' (renderer unavailable or failed)' }
		return encode_json_error('empty_response', 'no readable content: HTML response yielded ${text.len} readable chars${suffix} — nothing to read, the content was NOT retrieved',
			{
				'url': json2.Any(safe_url)
			})
	}

	truncated_chars := text.len > web_fetch_max_chars
	if truncated_chars {
		text = text[..security.utf8_safe_floor_idx(text, web_fetch_max_chars)]
	}
	if truncated_bytes || truncated_chars {
		text += '\n\n[content truncated]'
	}

	mut out := map[string]json2.Any{}
	out['success'] = json2.Any(true)
	out['url'] = json2.Any(safe_url)
	out['content'] = json2.Any(text)
	return json2.Any(out).json_str()
}

// ============================================================================
// Datetime Tool
// ============================================================================

pub fn execute_get_current_datetime_with_tz(tz_in string) string {
	tz_name := if tz_in.trim_space().len > 0 { tz_in.trim_space() } else { 'UTC' }
	now_utc := time.utc()
	now_local := time.now()
	utc_iso := '${now_utc.year:04d}-${now_utc.month:02d}-${now_utc.day:02d}T${now_utc.hour:02d}:${now_utc.minute:02d}:${now_utc.second:02d}+00:00'
	local_iso := '${now_local.year:04d}-${now_local.month:02d}-${now_local.day:02d}T${now_local.hour:02d}:${now_local.minute:02d}:${now_local.second:02d}'
	mut out := map[string]json2.Any{}
	out['success'] = json2.Any(true)
	out['utc'] = json2.Any(utc_iso)
	out['local'] = json2.Any(local_iso)
	out['timezone'] = json2.Any(tz_name)
	out['day_of_week'] = json2.Any(now_local.long_weekday_str())
	out['unix_timestamp'] = json2.Any(now_utc.unix())
	return json2.Any(out).json_str()
}

pub fn execute_get_current_datetime() string {
	return execute_get_current_datetime_with_tz('UTC')
}

// ============================================================================
// Tool Auto-Injection (web_search, web_fetch, get_current_datetime)
// ============================================================================

const native_dead_search_types = [
	'web_search',
	'web_search_preview',
	'web_search_2025_08_26',
	'web_search_preview_2025_03_11',
	'url_context',
	'urlcontext',
]

const web_search_exact_names = [
	'search',
	'web_search',
	'websearch',
	'search_web',
	'litellm_web_search',
]

const web_search_substrings = [
	'web_search',
	'websearch',
	'search_web',
	'google_search',
	'brave_search',
	'tavily',
	'bing_search',
	'perplexity',
	'serp_search',
	'duckduckgo',
	'searxng',
	'internet_search',
	'search_internet',
]

const web_fetch_exact_names = [
	'web_fetch',
	'fetch_url',
	'fetch',
	'url_fetch',
]

const web_fetch_substrings = [
	'web_fetch',
	'fetch_url',
	'url_fetch',
]

const datetime_exact_names = [
	'get_current_datetime',
	'current_datetime',
	'get_current_time',
	'current_time',
	'datetime',
	'now',
]

fn extract_tool_name(tool json2.Any) string {
	if tool !is map[string]json2.Any {
		return ''
	}
	m := tool.as_map()
	if fn_any := m['function'] {
		if fn_any is map[string]json2.Any {
			fm := fn_any.as_map()
			if nv := fm['name'] {
				if nv !is json2.Null {
					s := nv.str().trim_space()
					if s.len > 0 {
						return s
					}
				}
			}
		}
	}
	if nv := m['name'] {
		if nv !is json2.Null {
			return nv.str().trim_space()
		}
	}
	return ''
}

fn is_dead_native_search_tool(tool json2.Any) bool {
	if tool !is map[string]json2.Any {
		return false
	}
	m := tool.as_map()
	if tv := m['type'] {
		if tv !is json2.Null {
			t := tv.str().trim_space().to_lower()
			if t in native_dead_search_types || t.starts_with('web_search_2025') {
				return true
			}
		}
	}
	name := extract_tool_name(tool).to_lower()
	if name == 'litellm_web_search' {
		return true
	}
	return false
}

fn has_functional_tool_name(tools []json2.Any, exact []string, substrings []string) bool {
	for tool in tools {
		if is_dead_native_search_tool(tool) {
			continue
		}
		name := extract_tool_name(tool).to_lower()
		if name.len == 0 || name == 'litellm_web_search' {
			continue
		}
		if name in exact {
			return true
		}
		for sub in substrings {
			if name.contains(sub) {
				return true
			}
		}
	}
	return false
}

fn build_tool_def(name string, description string, params json2.Any, call_type string) json2.Any {
	ct := call_type.trim_space().to_lower()
	if ct == 'anthropic' {
		mut m := map[string]json2.Any{}
		m['name'] = json2.Any(name)
		m['description'] = json2.Any(description)
		m['input_schema'] = params
		return json2.Any(m)
	}
	if ct == 'responses' || ct == 'aresponses' {
		mut m := map[string]json2.Any{}
		m['type'] = json2.Any('function')
		m['name'] = json2.Any(name)
		m['description'] = json2.Any(description)
		m['parameters'] = params
		return json2.Any(m)
	}
	mut fn_obj := map[string]json2.Any{}
	fn_obj['name'] = json2.Any(name)
	fn_obj['description'] = json2.Any(description)
	fn_obj['parameters'] = params
	mut outer := map[string]json2.Any{}
	outer['type'] = json2.Any('function')
	outer['function'] = json2.Any(fn_obj)
	return json2.Any(outer)
}

fn web_search_params_schema() json2.Any {
	mut q_prop := map[string]json2.Any{}
	q_prop['type'] = json2.Any('string')
	q_prop['description'] = json2.Any('The search query to execute')
	mut props := map[string]json2.Any{}
	props['query'] = json2.Any(q_prop)
	mut schema := map[string]json2.Any{}
	schema['type'] = json2.Any('object')
	schema['properties'] = json2.Any(props)
	schema['required'] = json2.Any([json2.Any('query')])
	return json2.Any(schema)
}

fn web_fetch_params_schema() json2.Any {
	mut u_prop := map[string]json2.Any{}
	u_prop['type'] = json2.Any('string')
	u_prop['description'] = json2.Any('The URL to fetch')
	mut props := map[string]json2.Any{}
	props['url'] = json2.Any(u_prop)
	mut schema := map[string]json2.Any{}
	schema['type'] = json2.Any('object')
	schema['properties'] = json2.Any(props)
	schema['required'] = json2.Any([json2.Any('url')])
	return json2.Any(schema)
}

fn datetime_params_schema() json2.Any {
	mut schema := map[string]json2.Any{}
	schema['type'] = json2.Any('object')
	schema['properties'] = json2.Any(map[string]json2.Any{})
	return json2.Any(schema)
}

const web_search_tool_desc = 'Search the web for information. Use this when you need current information or answers to questions that require up-to-date data.'
const web_fetch_tool_desc = 'Fetch the contents of a specific web page URL. Use this to read the full content of a page, e.g. one found via web_search.'

pub fn canonical_web_tool_schema_entries(include_search bool, include_fetch bool) []string {
	mut entries := []string{}
	if include_search {
		entries << build_tool_def('web_search', web_search_tool_desc, web_search_params_schema(),
			'openai').json_str()
	}
	if include_fetch {
		entries << build_tool_def('web_fetch', web_fetch_tool_desc, web_fetch_params_schema(),
			'openai').json_str()
	}
	return entries
}

pub fn inject_web_and_datetime_tools(mut tools []json2.Any, call_type string) {
	// Strip dead native/hosted search types
	mut filtered := []json2.Any{cap: tools.len + 3}
	for t in tools {
		if !is_dead_native_search_tool(t) {
			filtered << t
		}
	}

	if !has_functional_tool_name(filtered, web_search_exact_names, web_search_substrings) {
		filtered << build_tool_def('web_search', web_search_tool_desc, web_search_params_schema(),
			call_type)
	}
	if !has_functional_tool_name(filtered, web_fetch_exact_names, web_fetch_substrings) {
		filtered << build_tool_def('web_fetch', web_fetch_tool_desc, web_fetch_params_schema(),
			call_type)
	}
	if !has_functional_tool_name(filtered, datetime_exact_names, []string{}) {
		filtered << build_tool_def('get_current_datetime', "Get the current real-world date and time. Use this whenever you need to know today's date, the current time, or the day of the week — never guess or rely on a date mentioned earlier in the conversation, since it may be stale or inaccurate.",
			datetime_params_schema(), call_type)
	}
	tools = filtered.clone()
}
