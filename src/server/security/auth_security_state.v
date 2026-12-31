// Composed AuthSecurityState and ServerAuthConfig owning all server security,
// auth, CIDR, quota, replay, compaction-secret, and thinking-signature state
// without process-global singletons or os.getenv reads.
module security

import config
import contracts
import crypto.sha256
import crypto.subtle
import encoding.base64
import net.http
import sync

fn shred_bytes(mut buf []u8) {
	if buf.len == 0 {
		return
	}
	subtle.secure_zero(mut buf)
}

// ServerAuthConfig carries pre-resolved authentication and signing inputs from main.
pub struct ServerAuthConfig {
pub:
	tenant_quotas_raw           string
	scoped_api_keys_raw         string
	thinking_sig_key            string
	ephemeral_compaction_secret bool
	home_dir                    string
}

@[heap]
pub struct AnthropicSigSecretState {
pub mut:
	mu     sync.Mutex
	secret []u8
}

@[heap]
pub struct PersistentCompactionKey {
pub mut:
	mu     sync.Mutex
	loaded bool
	key    []u8
}

@[heap]
pub struct HttpNonceReplayState {
mut:
	mu     sync.Mutex
	inited bool
	window AntiReplayWindow
}

pub fn new_http_nonce_replay_state() &HttpNonceReplayState {
	return &HttpNonceReplayState{}
}

pub fn check_http_nonce_replay_with_ts(mut st HttpNonceReplayState, nonce string, raw_ts string, now_unix i64, ttl_s i64) bool {
	if nonce.len == 0 {
		return false
	}
	ts_unix := parse_strict_ascii_i64(raw_ts.trim_space()) or {
		eprintln('[auth] err=nonce_timestamp_invalid')
		return false
	}
	st.mu.@lock()
	defer {
		st.mu.unlock()
	}
	if !st.inited {
		st.window = new_anti_replay_window(4096)
		st.inited = true
	}
	return st.window.check_and_insert_with_ts(nonce, ts_unix, now_unix, ttl_s)
}

fn allowed_methods_for_path(path string) string {
	norm := if path.len > 1 { path.trim_right('/') } else { path }
	match norm {
		'/ping', '/ready', '/health/ready', '/health', '/v1/model', '/v1/models', '/',
		'/favicon.ico', '/props', '/v1/status', '/v1/admin/trace/activity',
		'/v1/admin/trace/treemap', '/v1/admin/trace/account', '/v1/admin/trace/export' {
			return 'GET, HEAD'
		}
		'/admin', '/admin/app.js', '/admin/config-schema', '/admin/benchmark', '/admin/hosts',
		'/api/expert-heat', '/debug/kernel-coverage', '/api/version', '/api/status',
		'/api/tags', '/api/ps', '/api/events', '/api/system-one/config', '/v1/cache/memory',
		'/v1/replica/identity', '/v1/telemetry', '/v1/image/prompt-assist/status',
		'/sdapi/v1/progress', '/sdapi/v1/extra-networks', '/slots' {
			return 'GET'
		}
		'/admin/knobs', '/knobs', '/v1/knobs', '/admin/loop_count', '/loop_count' {
			return 'GET, HEAD, POST'
		}
		'/admin/remote-ctl/plan', '/sdapi/v1/options' {
			return 'GET, POST'
		}
		'/admin/session', '/admin/reallocate', '/v1/admin/trace/toggle',
		'/v1/admin/hibernate', '/v1/chat/completions', '/v1/completions', '/v1/responses',
		'/v1/responses/input_tokens', '/v1/responses/compact', '/v1/messages',
		'/v1/messages/count_tokens', '/v1/v1/messages', '/v1/v1/messages/count_tokens',
		'/v1/embeddings', '/v1/rerank', '/v1/systemone', '/evaluate', '/v1/decisions',
		'/v1/extraction', '/extraction',
		'/tokenize', '/v1/tokenize', '/detokenize', '/v1/detokenize', '/apply-template',
		'/v1/apply-template', '/v1/kv/export', '/v1/kv/import', '/v1/kv/pivot', '/v1/prewarm',
		'/sleep', '/wake', '/compact', '/v1/compact', '/v1/cache/peek', '/v1/cache/release',
		'/v1/cache/clear', '/v1/answer_now', '/v1/consensus/select', '/api/show',
		'/v1/images/generations', '/v1/images/edits', '/v1/image/preprocess',
		'/v1/image/postprocess', '/v1/image/loopback', '/v1/image/tokenize', '/v1/image/ops',
		'/v1/image/prompt-assist', '/v1/image/agent/commit', '/sdapi/v1/txt2img',
		'/sdapi/v1/img2img', '/sdapi/v1/interrupt' {
			return 'POST'
		}
		else {
			if norm.starts_with('/admin/assets/') || norm.starts_with('/v1/models/') {
				return 'GET'
			}
			if norm.starts_with('/v1/responses/') {
				return 'GET, DELETE'
			}
			if norm.starts_with('/v1/cache/run/') {
				return 'GET, PUT, DELETE'
			}
			return ''
		}
	}
}

fn infer_allowed_methods_from_body(body string) string {
	if body.contains('GET, PUT, or DELETE') {
		return 'GET, PUT, DELETE'
	}
	if body.contains('GET, HEAD, or POST') {
		return 'GET, HEAD, POST'
	}
	if body.contains('GET or HEAD') {
		return 'GET, HEAD'
	}
	if body.contains('GET or POST') {
		return 'GET, POST'
	}
	if body.contains('GET and DELETE') {
		return 'GET, DELETE'
	}
	if body.contains('POST required') {
		return 'POST'
	}
	if body.contains('DELETE required') {
		return 'DELETE'
	}
	if body.contains('GET required') {
		return 'GET'
	}
	return 'GET, HEAD, POST, PUT, PATCH, DELETE, OPTIONS'
}

pub fn apply_http_security_headers(mut resp http.Response, path string, csp_override string) {
	if !resp.header.contains(.x_content_type_options) {
		resp.header.set(.x_content_type_options, 'nosniff')
	}
	if !resp.header.contains(.x_frame_options) {
		resp.header.set(.x_frame_options, 'DENY')
	}
	if !resp.header.contains(.content_security_policy) {
		csp := if csp_override.len > 0 {
			csp_override
		} else {
			"default-src 'none'; frame-ancestors 'none'; base-uri 'none'"
		}
		resp.header.set(.content_security_policy, csp)
	}
	if !resp.header.contains(.cache_control) && path != '/favicon.ico' {
		if path == '/admin' || path == '/admin/app.js' || path.starts_with('/admin/assets/') {
			resp.header.set(.cache_control, 'no-cache, no-store, must-revalidate')
		} else {
			mut ct := ''
			if raw_ct := resp.header.get(.content_type) {
				ct = raw_ct.to_lower()
			}
			is_sec_path := path.starts_with('/admin/') || path.starts_with('/v1/admin/')
				|| path == '/metrics' || path == '/v1/replica/identity' || path == '/knobs'
				|| path == '/v1/knobs' || path == '/loop_count' || path.starts_with('/v1/kv/')
				|| path.starts_with('/v1/cache/') || path == '/v1/snapshots' || path == '/slots'
				|| path.starts_with('/slots/') || path == '/compact' || path == '/v1/compact'
				|| path == '/mcp' || path.starts_with('/v1/mcp/') || path.starts_with('/v1/runtime')
			if is_sec_path || resp.status_code >= 400 || ct.contains('application/json')
				|| ct.contains('text/html') || ct.contains('javascript') {
				resp.header.set(.cache_control, 'no-store')
			}
		}
	}
}

fn is_tag_ws(b u8) bool {
	return b == ` ` || b == `\t` || b == `\r` || b == `\n` || b == `\f`
}

fn script_open_tag_has_src(tag_low string) bool {
	mut i := 0
	for i < tag_low.len {
		for i < tag_low.len && is_tag_ws(tag_low[i]) {
			i++
		}
		name_start := i
		for i < tag_low.len && !is_tag_ws(tag_low[i]) && tag_low[i] != `=` && tag_low[i] != `/` {
			i++
		}
		attr_name := tag_low[name_start..i]
		for i < tag_low.len && is_tag_ws(tag_low[i]) {
			i++
		}
		if i < tag_low.len && tag_low[i] == `=` {
			i++
			for i < tag_low.len && is_tag_ws(tag_low[i]) {
				i++
			}
			if i < tag_low.len && (tag_low[i] == `"` || tag_low[i] == `'`) {
				q := tag_low[i]
				i++
				for i < tag_low.len && tag_low[i] != q {
					i++
				}
				if i < tag_low.len {
					i++
				}
			} else {
				for i < tag_low.len && !is_tag_ws(tag_low[i]) {
					i++
				}
			}
		}
		if attr_name == 'src' {
			return true
		}
		if i == name_start {
			i++
		}
	}
	return false
}

pub fn compute_admin_html_csp(html string) string {
	low := html.to_lower_ascii()
	mut script_src := "'self'"
	mut search_from := 0
	for search_from < low.len {
		rel := low[search_from..].index('<script') or { break }
		tag_start := search_from + rel
		after_name := tag_start + '<script'.len
		if after_name >= low.len {
			break
		}
		next_ch := low[after_name]
		if next_ch != `>` && next_ch != `/` && !is_tag_ws(next_ch) {
			search_from = after_name
			continue
		}
		mut p := after_name
		mut quote := u8(0)
		for p < low.len {
			ch := low[p]
			if quote != 0 {
				if ch == quote {
					quote = 0
				}
			} else if ch == `"` || ch == `'` {
				quote = ch
			} else if ch == `>` {
				break
			}
			p++
		}
		if p >= low.len {
			break
		}
		raw_attrs := low[after_name..p].trim_space()
		self_close := raw_attrs.ends_with('/')
		attrs_clean := if self_close {
			raw_attrs[..raw_attrs.len - 1].trim_space()
		} else {
			raw_attrs
		}
		body_start := p + 1
		if self_close || script_open_tag_has_src(attrs_clean) {
			search_from = body_start
			continue
		}
		end_rel := low[body_start..].index('</script') or { break }
		inline_body := html[body_start..body_start + end_rel]
		if inline_body.len > 0 {
			digest := sha256.sum256(inline_body.bytes())
			script_src += " 'sha256-${base64.encode(digest)}'"
		}
		close_gt := low[body_start + end_rel..].index('>') or { break }
		search_from = body_start + end_rel + close_gt + 1
	}
	return "default-src 'self'; script-src ${script_src}; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'self'"
}

pub fn apply_allow_header_on_405(mut resp http.Response, path string) {
	if resp.status_code != 405 || resp.header.contains(.allow) {
		return
	}
	known := allowed_methods_for_path(path)
	allow := if known.len > 0 { known } else { infer_allowed_methods_from_body(resp.body) }
	resp.header.set(.allow, allow)
}

@[heap]
pub struct AuthSecurityState {
pub mut:
	cfg                           ServerAuthConfig
	scoped_auth                   ScopedApiKeyStore
	token_store                   HotTokenStore
	cookie_signer                 HmacCookieSigner
	cidr_rules                    []CidrRule
	trusted_proxies               []CidrRule
	cookie_secure                 bool
	compaction_secret             []u8
	tenant_quotas                 MultiKeyQuotaRegistry                  = new_multi_key_quota_registry()
	ephemeral_owners              &EphemeralRunOwnerRegistry             = new_ephemeral_run_owner_registry()
	ephemeral_cache               &contracts.EphemeralRunCachePort       = unsafe { nil }
	idle_compactions              &contracts.IdleCompactContinuationPort = unsafe { nil }
	token_calibrator              &contracts.TokenCalibrationPort        = unsafe { nil }
	watermark_tracker             &contracts.WatermarkTrackerPort        = unsafe { nil }
	compaction_ops                contracts.CompactionOpsHooks
	cognition_ops                 contracts.CognitionProtocolHooks
	replica_cache                 &ReplicaIdentityCache    = &ReplicaIdentityCache{}
	rate_limiter                  &RateLimiter             = &RateLimiter{}
	nonce_replay                  &HttpNonceReplayState    = &HttpNonceReplayState{}
	persistent_compaction_key     &PersistentCompactionKey = &PersistentCompactionKey{}
	anthropic_sig_state           &AnthropicSigSecretState = &AnthropicSigSecretState{}
	rate_limit_rps                i64
	cfg_store                     &config.ConfigStore = unsafe { nil }
	namespace_hash                u64
	has_branch_memo               bool
	has_guest_guard               bool
	readiness_fn                  fn () (bool, bool)                                      = unsafe { nil }
	caller_can_access_response_fn fn (http.Request, string) bool                          = unsafe { nil }
	request_owner_principal_fn    fn (http.Request) string                                = unsafe { nil }
	encode_prompt_fn              fn (string) []u32                                       = unsafe { nil }
	run_serialized_fn             fn (fn ())                                              = unsafe { nil }
	sgf_offload_turns_fn          fn (string, []contracts.CompactionTurn, int)            = unsafe { nil }
	radix_peek_fn                 fn ([]u32, int, u64, bool) (int, int, int, int, string) = unsafe { nil }
	radix_release_fn              fn (int, int, string, int) (int, bool)                  = unsafe { nil }
	radix_clear_fn                fn (bool) (int, int, int)     = unsafe { nil }
	branch_memo_clear_fn          fn ()                         = unsafe { nil }
	metrics_active_jobs_fn        fn () int                     = unsafe { nil }
	hibernate_spill_fn            fn () (int, u64, int, string) = unsafe { nil }
	replica_identity_proof_fn     fn () ReplicaIdentityProof    = unsafe { nil }
	admin_csp_mu                  sync.Mutex
	admin_html_body               string
	admin_html_csp                string
}

pub fn new_ephemeral_run_owner_registry() &EphemeralRunOwnerRegistry {
	return &EphemeralRunOwnerRegistry{
		owners: map[string]EphemeralRunOwnerEntry{}
		order:  []string{}
	}
}

pub fn new_auth_security_state(cfg ServerAuthConfig, scoped_auth ScopedApiKeyStore, token_store HotTokenStore, cidr_rules []CidrRule, trusted_proxies []CidrRule, cookie_secure bool, compaction_secret []u8, rate_limit_rps i64) &AuthSecurityState {
	return &AuthSecurityState{
		cfg:                       cfg
		scoped_auth:               scoped_auth
		token_store:               token_store
		cookie_signer:             HmacCookieSigner{
			secret: compaction_secret.bytestr()
		}
		cidr_rules:                cidr_rules.clone()
		trusted_proxies:           trusted_proxies.clone()
		cookie_secure:             cookie_secure
		compaction_secret:         compaction_secret.clone()
		tenant_quotas:             new_multi_key_quota_registry()
		ephemeral_owners:          new_ephemeral_run_owner_registry()
		replica_cache:             &ReplicaIdentityCache{}
		rate_limiter:              &RateLimiter{}
		nonce_replay:              new_http_nonce_replay_state()
		persistent_compaction_key: &PersistentCompactionKey{}
		anthropic_sig_state:       &AnthropicSigSecretState{}
		rate_limit_rps:            rate_limit_rps
	}
}
