module contracts

// Pure L0 DTOs, port interfaces, and validators shared across config, kv, and draft
// without upward/sideways imports, C/FFI declarations, #flag directives, or OS I/O.

// KvPolicyConfig carries the narrow subset of runtime policy knobs consumed by kv.PageTable.
pub struct KvPolicyConfig {
pub:
	sealkv_enabled                bool = true
	sealkv_tail_pages             int  = 1
	xpool_reclaim                 bool = true
	cow_snapshots                 bool = true
	dual_stream_dma               bool = true
	photon_enabled                bool
	duo_attn_enabled              bool = true
	duo_attn_retrieval_head_ratio f32  = 0.25
	duo_attn_sink_tokens          int  = 4
	duo_attn_window_tokens        int  = 512
	snap_kv_enabled               bool = true
	snap_kv_obs_window            int  = 32
	snap_kv_keep_ratio            f32  = 0.5
	pyramid_kv_enabled            bool = true
	pyramid_kv_num_layers         int  = 48
	pyramid_kv_base_budget        int  = 4096
	pyramid_kv_top_ratio          f32  = 0.25
	asym_cache_enabled            bool
	asym_cache_tile_align_pages   int = 4
}

// KvPolicyConfigSource lets config.RuntimeConfig and KvPolicyConfig satisfy kv.PageTable
// without kv importing config.
pub interface KvPolicyConfigSource {
	kv_policy_config() KvPolicyConfig
}

pub fn (c KvPolicyConfig) kv_policy_config() KvPolicyConfig {
	return c
}

pub struct CudaAtomicKnobs {
pub:
	prefill_nvfp4_enabled     bool
	moe_ballot_verify_enabled bool
	nvfp4_4over6_enabled      bool
	moe_lda_enabled           bool
	pdl_enabled               bool
	sealkv_max_splits         i32
	deterministic             bool
}

// CidrRuleDto is the pure L0 representation of a parsed IPv4/IPv6 CIDR rule.
pub struct CidrRuleDto {
pub:
	network  u32
	mask     u32
	prefix   int
	is_v6    bool
	v6_bytes [16]u8
}

// Eagle3FeatureMix blends low/mid/high hidden states for multi-layer MTP draft features.
pub struct Eagle3FeatureMix {
pub:
	low_layer  int
	mid_layer  int
	high_layer int
	weights    [3]f32 = [f32(0.2), 0.3, 0.5]!
}

pub fn new_eagle3_feature_mix(low_layer int, mid_layer int, high_layer int) Eagle3FeatureMix {
	return Eagle3FeatureMix{
		low_layer:  low_layer
		mid_layer:  mid_layer
		high_layer: high_layer
		weights:    [f32(0.2), 0.3, 0.5]!
	}
}

pub fn (m &Eagle3FeatureMix) fuse_hidden_f32(low []f32, mid []f32, high []f32) []f32 {
	mut n := low.len
	if mid.len < n {
		n = mid.len
	}
	if high.len < n {
		n = high.len
	}
	if n <= 0 {
		return []f32{}
	}
	w0 := m.weights[0]
	w1 := m.weights[1]
	w2 := m.weights[2]
	mut out := []f32{len: n}
	for i := 0; i < n; i++ {
		out[i] = w0 * low[i] + w1 * mid[i] + w2 * high[i]
	}
	return out
}

pub fn parse_ipv4_groups(ip string) ![4]u8 {
	parts := ip.trim_space().split('.')
	if parts.len != 4 {
		return error('invalid IPv4 address: ${ip}')
	}
	mut out := [4]u8{}
	for idx, p in parts {
		if p.len == 0 || p.len > 3 {
			return error('invalid IPv4 octet: ${p}')
		}
		for ch in p {
			if ch < `0` || ch > `9` {
				return error('non-digit in IPv4 octet: ${p}')
			}
		}
		v := p.int()
		if v < 0 || v > 255 {
			return error('IPv4 octet out of range: ${p}')
		}
		out[idx] = u8(v)
	}
	return out
}

fn parse_ipv6_hextet(seg string) !u16 {
	if seg.len == 0 || seg.len > 4 {
		return error('invalid IPv6 hextet: ${seg}')
	}
	mut val := u16(0)
	for ch in seg {
		d := if ch >= `0` && ch <= `9` {
			u16(ch - `0`)
		} else if ch >= `a` && ch <= `f` {
			u16(ch - `a` + 10)
		} else if ch >= `A` && ch <= `F` {
			u16(ch - `A` + 10)
		} else {
			return error('invalid hex digit in IPv6 hextet: ${seg}')
		}
		val = (val << 4) | d
	}
	return val
}

fn parse_ipv6_side(side string) ![]u16 {
	if side.len == 0 {
		return []u16{}
	}
	parts := side.split(':')
	mut out := []u16{cap: parts.len + 1}
	for idx, p in parts {
		if idx == parts.len - 1 && p.contains('.') {
			v4 := parse_ipv4_groups(p)!
			out << (u16(v4[0]) << 8) | u16(v4[1])
			out << (u16(v4[2]) << 8) | u16(v4[3])
		} else {
			out << parse_ipv6_hextet(p)!
		}
	}
	return out
}

pub fn parse_ipv6_bytes(ip string) ![16]u8 {
	mut s := ip.trim_space()
	if s.starts_with('[') && s.ends_with(']') && s.len >= 2 {
		s = s[1..s.len - 1]
	}
	if z := s.index('%') {
		s = s[..z]
	}
	if s.len == 0 || !s.contains(':') {
		return error('invalid IPv6 address: ${ip}')
	}
	mut hextets := [8]u16{}
	if dbl := s.index('::') {
		if s.index_after('::', dbl + 2) != none {
			return error('multiple :: in IPv6 address: ${ip}')
		}
		left := parse_ipv6_side(s[..dbl])!
		right := parse_ipv6_side(s[dbl + 2..])!
		if left.len + right.len >= 8 {
			return error('too many groups in IPv6 address: ${ip}')
		}
		for i, h in left {
			hextets[i] = h
		}
		rstart := 8 - right.len
		for i, h in right {
			hextets[rstart + i] = h
		}
	} else {
		all := parse_ipv6_side(s)!
		if all.len != 8 {
			return error('expected 8 groups in IPv6 address: ${ip}')
		}
		for i, h in all {
			hextets[i] = h
		}
	}
	mut out := [16]u8{}
	for i := 0; i < 8; i++ {
		out[i * 2] = u8(hextets[i] >> 8)
		out[i * 2 + 1] = u8(hextets[i] & 0xff)
	}
	return out
}

pub fn parse_cidr_dto(cidr string) !CidrRuleDto {
	trimmed := cidr.trim_space()
	if !trimmed.contains('/') {
		if trimmed.contains(':') {
			b := parse_ipv6_bytes(trimmed)!
			return CidrRuleDto{
				prefix:   128
				is_v6:    true
				v6_bytes: b
			}
		}
		g := parse_ipv4_groups(trimmed)!
		ip := (u32(g[0]) << 24) | (u32(g[1]) << 16) | (u32(g[2]) << 8) | u32(g[3])
		return CidrRuleDto{
			network: ip
			mask:    u32(0xffffffff)
			prefix:  32
		}
	}
	ip_part := trimmed.all_before('/')
	pref_part := trimmed.all_after('/')
	if pref_part.len == 0 || pref_part.len > 3 {
		return error('invalid CIDR prefix: ${cidr}')
	}
	for ch in pref_part {
		if ch < `0` || ch > `9` {
			return error('non-digit CIDR prefix: ${cidr}')
		}
	}
	prefix := pref_part.int()
	if ip_part.contains(':') {
		if prefix < 0 || prefix > 128 {
			return error('IPv6 CIDR prefix out of range: ${prefix}')
		}
		b := parse_ipv6_bytes(ip_part)!
		mut masked := [16]u8{}
		full_bytes := prefix / 8
		rem_bits := prefix % 8
		for i := 0; i < full_bytes; i++ {
			masked[i] = b[i]
		}
		if rem_bits > 0 {
			m := u8(0xff << (8 - rem_bits))
			masked[full_bytes] = b[full_bytes] & m
		}
		return CidrRuleDto{
			prefix:   prefix
			is_v6:    true
			v6_bytes: masked
		}
	}
	if prefix < 0 || prefix > 32 {
		return error('CIDR prefix out of range: ${prefix}')
	}
	g := parse_ipv4_groups(ip_part)!
	ip := (u32(g[0]) << 24) | (u32(g[1]) << 16) | (u32(g[2]) << 8) | u32(g[3])
	mask := if prefix == 0 { u32(0) } else { u32(0xffffffff) << u32(32 - prefix) }
	return CidrRuleDto{
		network: ip & mask
		mask:    mask
		prefix:  prefix
	}
}

pub fn parse_cidr_list_dto(csv string) ![]CidrRuleDto {
	if csv.trim_space().len == 0 {
		return []CidrRuleDto{}
	}
	mut out := []CidrRuleDto{}
	for item in csv.split(',') {
		t := item.trim_space()
		if t.len == 0 {
			continue
		}
		out << parse_cidr_dto(t)!
	}
	return out
}

// validate_cidr_list_csv validates a comma-separated IPv4/IPv6 CIDR allowlist using
// the single canonical L0 parser shared with substrate.parse_cidr_list.
pub fn validate_cidr_list_csv(csv string) ! {
	_ = parse_cidr_list_dto(csv)!
}
