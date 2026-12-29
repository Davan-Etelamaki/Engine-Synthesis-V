// Composed AuthSecurityState and ServerAuthConfig owning all server security,
// auth, CIDR, quota, replay, compaction-secret, and thinking-signature state
// without process-global singletons or os.getenv reads.
module security

import config
import contracts
import net.http
import sync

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

pub fn check_http_nonce_replay_with_state(mut st HttpNonceReplayState, nonce string) bool {
	if nonce.len == 0 {
		return true
	}
	st.mu.@lock()
	defer {
		st.mu.unlock()
	}
	if !st.inited {
		st.window = new_anti_replay_window(4096)
		st.inited = true
	}
	return st.window.check_and_insert(nonce)
}

@[heap]
pub struct AuthSecurityState {
pub mut:
	cfg                       ServerAuthConfig
	scoped_auth               ScopedApiKeyStore
	token_store               HotTokenStore
	cookie_signer             HmacCookieSigner
	cidr_rules                []CidrRule
	trusted_proxies           []CidrRule
	cookie_secure             bool
	compaction_secret         []u8
	tenant_quotas             MultiKeyQuotaRegistry    = new_multi_key_quota_registry()
	ephemeral_owners          &EphemeralRunOwnerRegistry = new_ephemeral_run_owner_registry()
	ephemeral_cache           &contracts.EphemeralRunCachePort = unsafe { nil }
	idle_compactions          &contracts.IdleCompactContinuationPort = unsafe { nil }
	token_calibrator          &contracts.TokenCalibrationPort = unsafe { nil }
	watermark_tracker         &contracts.WatermarkTrackerPort = unsafe { nil }
	compaction_ops            contracts.CompactionOpsHooks
	cognition_ops             contracts.CognitionProtocolHooks
	replica_cache             &ReplicaIdentityCache    = &ReplicaIdentityCache{}
	rate_limiter              &RateLimiter             = &RateLimiter{}
	nonce_replay              &HttpNonceReplayState    = &HttpNonceReplayState{}
	persistent_compaction_key &PersistentCompactionKey = &PersistentCompactionKey{}
	anthropic_sig_state       &AnthropicSigSecretState = &AnthropicSigSecretState{}
	rate_limit_rps                i64
	cfg_store                     &config.ConfigStore                              = unsafe { nil }
	namespace_hash                u64
	has_branch_memo               bool
	has_guest_guard               bool
	readiness_fn                  fn () (bool, bool)                               = unsafe { nil }
	caller_can_access_response_fn fn (http.Request, string) bool                         = unsafe { nil }
	request_owner_principal_fn    fn (http.Request) string                               = unsafe { nil }
	encode_prompt_fn              fn (string) []u32                                = unsafe { nil }
	run_serialized_fn             fn (fn ())                                       = unsafe { nil }
	sgf_offload_turns_fn          fn (string, []contracts.CompactionTurn, int)     = unsafe { nil }
	radix_peek_fn                 fn ([]u32, int, u64, bool) (int, int, int, int, string) = unsafe { nil }
	radix_release_fn              fn (int, int, string, int) (int, bool)                  = unsafe { nil }
	radix_clear_fn                fn (bool) (int, int, int)                               = unsafe { nil }
	branch_memo_clear_fn          fn ()                                            = unsafe { nil }
	metrics_active_jobs_fn        fn () int                                        = unsafe { nil }
	hibernate_spill_fn            fn () (int, u64, int, string)                    = unsafe { nil }
	replica_identity_proof_fn     fn () ReplicaIdentityProof                       = unsafe { nil }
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
