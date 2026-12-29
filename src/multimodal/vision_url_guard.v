module multimodal

import io
import sys

// Expand/Contract forwarding shim: SSRF URL guards, IP/port validation, chunked
// HTTP response caps, and `http_post_json_pinned_capped` live in L1
// `src/sys/http_pinned.v`. Retained here until unowned callers migrate to `sys`
// directly (src/server/runtime_integrations_ops.v,
// src/scheduler/distributed_topology.v, src/proof_p0_runtime_invariants_test.v).

pub type OutboundPinnedPostOptions = sys.OutboundPinnedPostOptions
pub type PinnedHttpResponse = sys.PinnedHttpResponse

pub fn has_control_or_unsafe_url_bytes_swar(s string) bool {
	return sys.has_control_or_unsafe_url_bytes_swar(s)
}

pub fn redact_url_for_log(raw_url string) string {
	return sys.redact_url_for_log(raw_url)
}

pub fn is_private_or_reserved_ip(ip_str string) bool {
	return sys.is_private_or_reserved_ip(ip_str)
}

fn parse_strict_image_port(p_str string) !int {
	return sys.parse_strict_port(p_str)
}

fn is_obfuscated_image_ip_literal(host string) bool {
	return sys.is_obfuscated_ip_literal(host)
}

fn parse_outbound_url_parts(raw_url string) !sys.OutboundUrlParts {
	return sys.parse_outbound_url_parts(raw_url)
}

fn is_unconditionally_denied_outbound_ip(ip_str string) bool {
	return sys.is_unconditionally_denied_outbound_ip(ip_str)
}

pub fn validate_outbound_url(raw_url string) ! {
	sys.validate_outbound_url(raw_url)!
}

pub fn validate_outbound_redirect(prev_url string, next_url string) ! {
	sys.validate_outbound_redirect(prev_url, next_url)!
}

fn resolve_redirect_url(base_url string, location string) string {
	return sys.resolve_redirect_url(base_url, location)
}

fn has_header_ctl_byte(s string) bool {
	return sys.has_header_ctl_byte(s)
}

fn parse_strict_http_status_line(line string) !int {
	return sys.parse_strict_http_status_line(line)
}

fn parse_strict_content_length(raw string) !i64 {
	return sys.parse_strict_content_length(raw)
}

fn decode_chunked_body_capped(mut r io.Reader, initial []u8, max_body_bytes int, deadline_ns i64) ![]u8 {
	return sys.decode_chunked_body_capped(mut r, initial, max_body_bytes, deadline_ns)
}
