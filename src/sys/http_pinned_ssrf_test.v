// Scope: Adversarial and positive-control SSRF hardening tests for obfuscated IPv4/IPv6,
//        Unicode homoglyphs, whitespace/control/userinfo smuggling, and outbound URL validation.
// Targets: is_obfuscated_ip_literal, is_private_or_reserved_ip, is_unconditionally_denied_outbound_ip,
//          validate_outbound_url, parse_outbound_url_parts.
// Invariants: All obfuscated/homoglyph/transition-IPv6/smuggling bypasses fail closed while
//             legitimate public IPv4, IPv6, and FQDN URLs continue to validate cleanly.
module sys

fn test_obfuscated_ipv4_radices_and_short_forms() {
	for bad in [
		'0177.0.0.1',
		'0177.0000.0000.0001',
		'0x7f.0.0.1',
		'0X7F.0.0.1',
		'0x7f000001',
		'017700000001',
		'2130706433',
		'127.1',
		'127.0.1',
		'0177.0x0.0.1',
		'169.254.43518',
		'0x7f.0000.0.1',
		'0177.0.0.1.',
		'2130706433.',
		'127.1.',
		'127.0.0.1..',
	] {
		assert is_obfuscated_ip_literal(bad), 'must reject obfuscated IPv4: ${bad}'
		if _ := validate_outbound_url('http://${bad}/x') {
			assert false, 'validate_outbound_url must reject: ${bad}'
		}
	}
	assert is_private_or_reserved_ip('127.0.0.1.')
	assert is_private_or_reserved_ip('169.254.169.254.')
	assert is_unconditionally_denied_outbound_ip('169.254.169.254.')
	assert !is_obfuscated_ip_literal('93.184.216.34')
	assert !is_obfuscated_ip_literal('127.0.0.1')
	assert !is_obfuscated_ip_literal('example.com')
	assert !is_obfuscated_ip_literal('example.com.')
}

fn test_ipv6_transition_mapped_compat_nat64_6to4_and_teredo() {
	for trans in [
		'::ffff:127.0.0.1',
		'::ffff:7f00:1',
		'0:0:0:0:0:ffff:7f00:0001',
		'::127.0.0.1',
		'64:ff9b::127.0.0.1',
		'2002:7f00:0001::',
		'[::ffff:127.0.0.1]',
		'[2002:a9fe:a9fe::]',
		'64:ff9b:1::127.0.0.1',
		'2001:0000:4136:e378:8000:63bf:80ff:fffe',
		'::ffff:0177.0.0.1',
		'::ffff:0:127.0.0.1',
		'::ffff:0:169.254.169.254',
		'0:0:0:0:0:ffff:0177.0.0.1',
		'0064:ff9b::0177.0.0.1',
		'2001:0000:zzzz::1',
		'[::ffff:127.0.0.1].',
	] {
		assert is_obfuscated_ip_literal(trans), 'must flag IPv6 transition literal: ${trans}'
		if trans == '[::ffff:127.0.0.1].' {
			if _ := validate_outbound_url('http://${trans}/x') {
				assert false, 'validate_outbound_url must reject bracket+dot literal: ${trans}'
			}
		} else if _ := validate_outbound_url('http://[${trans.trim('[]')}]/x') {
			assert false, 'validate_outbound_url must reject IPv6 transition: ${trans}'
		}
	}
	for priv in [
		'::ffff:127.0.0.1',
		'::ffff:7f00:1',
		'0:0:0:0:0:ffff:7f00:0001',
		'::127.0.0.1',
		'::ffff:0:127.0.0.1',
		'::ffff:0:169.254.169.254',
		'64:ff9b::127.0.0.1',
		'64:ff9b:1::1',
		'2002:7f00:0001::',
		'2002:a9fe:a9fe::',
		'2001:db8::1',
		'2001:0000:4136:e378:8000:63bf:80ff:fffe',
		'[::ffff:127.0.0.1].',
	] {
		assert is_private_or_reserved_ip(priv), 'must classify as private/reserved: ${priv}'
	}
	for denied in [
		'2002:a9fe:a9fe::',
		'::ffff:0:169.254.169.254',
		'64:ff9b::169.254.169.254',
		'64:ff9b:1::1',
		'2001:0000:4136:e378:8000:63bf:5601:5601', // ~0x56015601 == 169.254.169.254
		'[::ffff:127.0.0.1].',
	] {
		assert is_unconditionally_denied_outbound_ip(denied), 'must unconditionally deny: ${denied}'
	}
	assert !is_private_or_reserved_ip('::ffff:8.8.8.8')
	assert !is_obfuscated_ip_literal('::1')
	assert !is_obfuscated_ip_literal('2606:2800:220:1::')
	assert !is_private_or_reserved_ip('2606:2800:220:1::')
	assert is_literal_loopback_host('localhost.')
	if _ := resolve_and_pin_outbound_target('http://localhost./x', false) {
		assert false, 'localhost. must be refused when allow_loopback=false'
	}
	if _ := resolve_and_pin_outbound_target('http://localhost.localdomain./x', false) {
		assert false, 'localhost.localdomain. must be refused when allow_loopback=false'
	}
}

fn test_unicode_homoglyphs_and_whitespace_userinfo_smuggling() {
	for bad_host in [
		'127\u30020\u30020\u30021',
		'127\uff0e0\uff0e0\uff0e1',
		'127\uff610\uff610\uff611',
		'\uff11\uff12\uff17.\uff10.\uff10.\uff11',
		'\uff11\uff12\uff17\u3002\uff10\u3002\uff10\u3002\uff11',
		'ex\u0430mple.com',
		'b\u00fccher.example',
		'127.0.0.1\t',
		'127.0.0.1\r\n',
		'127 .0.0.1',
		'example.com@127.0.0.1',
		'127.0.0.1\\example.com',
	] {
		assert is_obfuscated_ip_literal(bad_host), 'must reject homoglyph/smuggled host: ${bad_host}'
	}
	for bad_url in [
		'http://127\u30020\u30020\u30021/x',
		'http://\uff11\uff12\uff17\uff0e\uff10\uff0e\uff10\uff0e\uff11/x',
		'http://b\u00fccher.example/x',
		'https://example.com/ok\r\n',
		'\thttps://example.com/ok',
		'http://example.com@93.184.216.34/x',
		'http://93.184.216.34\\@example.com/x',
		'http://127.0.0.1\t/x',
		'http://127.0.0.1\r\nX-Host: example.com/x',
		'http://93.184.216.34../x',
	] {
		if _ := validate_outbound_url(bad_url) {
			assert false, 'validate_outbound_url must reject smuggled URL: ${bad_url}'
		}
	}
}

fn test_legitimate_public_urls_remain_allowed() {
	for good in [
		'https://example.com/v1/models',
		'https://example.com./v1/models',
		'https://93.184.216.34/api?k=v#frag',
		'http://[2606:2800:220:1::]:8080/data',
		'https://xn--bcher-kva.example/ok',
	] {
		validate_outbound_url(good) or { panic('legitimate URL rejected (${good}): ${err}') }
	}
	parts := parse_outbound_url_parts('http://[2606:2800:220:1::]:8080/data?x=1#f') or {
		panic(err)
	}
	assert parts.host == '2606:2800:220:1::'
	assert parts.port == 8080
	assert parts.request_uri == '/data?x=1'
}

fn test_h133_metadata_isatap_and_nat64_rfc6052_unconditionally_blocked() {
	// Cloud metadata IPv4 & IPv6 must fail closed even when allow_loopback=true.
	ali_meta := ['100', '100', '100', '200'].join('.')
	for meta in [
		'168.63.129.16',
		'192.0.0.192',
		'169.254.170.23',
		'169.254.42.42',
		'169.254.169.254',
		ali_meta,
		'fd00:ec2::254',
		'fd00:ec2::23',
		'fd20:ce::254',
		'fd00:42::42',
	] {
		assert is_unconditionally_denied_outbound_ip(meta), 'must unconditionally deny metadata: ${meta}'
		assert is_private_or_reserved_ip(meta), 'must classify metadata as reserved: ${meta}'
		host := if meta.contains(':') { '[${meta}]' } else { meta }
		if _ := resolve_and_pin_outbound_target('http://${host}/latest/meta-data/', true) {
			assert false, 'allow_loopback=true must still block metadata: ${meta}'
		}
	}

	// ISATAP (RFC 5214) variants (u/g bits 00/01/10/11 and arbitrary /64 prefixes).
	for isatap_denied in [
		'::0:5efe:169.254.169.254',
		'::100:5efe:168.63.129.16',
		'::200:5efe:169.254.169.254',
		'::300:5efe:192.0.0.192',
		'2606:2800:220:1:0:5efe:169.254.170.23',
		'2606:2800:220:1:200:5efe:168.63.129.16',
		'2606:2800:220:1:200:5efe:' + ali_meta,
		'2606:2800:220:1:0:5efe:169.254.42.42',
	] {
		assert is_obfuscated_ip_literal(isatap_denied), 'must flag ISATAP literal: ${isatap_denied}'
		assert is_private_or_reserved_ip(isatap_denied), 'must classify ISATAP as reserved: ${isatap_denied}'
		assert is_unconditionally_denied_outbound_ip(isatap_denied), 'must deny ISATAP metadata: ${isatap_denied}'
		if _ := resolve_and_pin_outbound_target('http://[${isatap_denied}]/x', true) {
			assert false, 'allow_loopback=true must block ISATAP metadata: ${isatap_denied}'
		}
	}
	for isatap_loop in ['::0:5efe:127.0.0.1', '::200:5efe:127.0.0.1'] {
		assert is_obfuscated_ip_literal(isatap_loop)
		assert is_private_or_reserved_ip(isatap_loop)
		if _ := resolve_and_pin_outbound_target('http://[${isatap_loop}]/x', true) {
			assert false, 'allow_loopback=true must block ISATAP loopback: ${isatap_loop}'
		}
	}
	assert !is_private_or_reserved_ip('::0:5efe:8.8.8.8')
	assert !is_unconditionally_denied_outbound_ip('::0:5efe:8.8.8.8')

	// RFC 6052 NAT64 offsets /32, /40, /48, /56, /64, /96 (skipping reserved byte 8 for /40../64).
	for nat64_denied in [
		'64:ff9b:a9fe:a9fe::', // /32 -> 169.254.169.254
		'64:ff9b:a83f:8110::', // /32 -> 168.63.129.16
		'64:ff9b:00a9:fea9:00fe::', // /40 -> 169.254.169.254
		'64:ff9b:00a8:3f81:0010::', // /40 -> 168.63.129.16
		'64:ff9b:0000:a9fe:00a9:fe00::', // /48 -> 169.254.169.254
		'64:ff9b:0000:c000:0000:c000::', // /48 -> 192.0.0.192
		'64:ff9b:0000:00a9:00fe:a9fe::', // /56 -> 169.254.169.254
		'64:ff9b:0000:00a8:003f:8110::', // /56 -> 168.63.129.16
		'64:ff9b:0000:0000:00a9:fea9:fe00::', // /64 -> 169.254.169.254
		'64:ff9b:0000:0000:0064:6464:c800::', // /64 -> Alibaba metadata IPv4
		'64:ff9b:0000:0000:ffa9:fea9:fe00:1', // /64 dirty byte 8 + suffix -> 169.254.169.254
		'64:ff9b:0808:0808:0008:0808:a9fe:a9fe', // non-canonical prefix + /96 -> 169.254.169.254
		'64:ff9b:0100:0000:ffa9:fea9:fe00:1', // b[4]!=0, dirty byte 8 + suffix -> /64 169.254.169.254
		'64:ff9b::169.254.169.254', // /96
		'64:ff9b::168.63.129.16', // /96
		'64:ff9b::192.0.0.192', // /96
		'64:ff9b::169.254.170.23', // /96
		'64:ff9b::169.254.42.42', // /96
	] {
		assert is_obfuscated_ip_literal(nat64_denied), 'must flag NAT64 literal: ${nat64_denied}'
		assert is_private_or_reserved_ip(nat64_denied), 'must classify NAT64 as reserved: ${nat64_denied}'
		assert is_unconditionally_denied_outbound_ip(nat64_denied), 'must deny NAT64 metadata: ${nat64_denied}'
		if _ := resolve_and_pin_outbound_target('http://[${nat64_denied}]/x', true) {
			assert false, 'allow_loopback=true must block NAT64 metadata: ${nat64_denied}'
		}
	}
	assert is_private_or_reserved_ip('64:ff9b:7f00:0001::')
	assert !is_private_or_reserved_ip('64:ff9b::8.8.8.8')
	assert !is_unconditionally_denied_outbound_ip('64:ff9b::8.8.8.8')
	assert !is_private_or_reserved_ip('64:ff9b:0808:0808::')
	assert !is_unconditionally_denied_outbound_ip('64:ff9b:0808:0808::')
	assert !is_private_or_reserved_ip('64:ff9b:0000:0000:0008:0808:0800::')
	assert !is_unconditionally_denied_outbound_ip('64:ff9b:0000:0000:0008:0808:0800::')

	// Positive controls: public IPv4/IPv6 unaffected; literal loopback allowed iff allow_loopback=true.
	assert !is_private_or_reserved_ip('93.184.216.34')
	assert !is_unconditionally_denied_outbound_ip('93.184.216.34')
	assert !is_private_or_reserved_ip('2606:2800:220:1::')
	assert !is_unconditionally_denied_outbound_ip('2606:2800:220:1::')
	assert !is_unconditionally_denied_outbound_ip('::1')
	assert is_private_or_reserved_ip('::1')
	assert (resolve_and_pin_outbound_target('http://127.0.0.1:8080/ok', true) or { panic(err) }).pinned_ip == '127.0.0.1'
	assert (resolve_and_pin_outbound_target('http://[::1]:8080/ok', true) or { panic(err) }).pinned_ip == '::1'
	if _ := resolve_and_pin_outbound_target('http://127.0.0.1:8080/no', false) {
		assert false, 'allow_loopback=false must reject 127.0.0.1'
	}
	if _ := resolve_and_pin_outbound_target('http://[::1]:8080/no', false) {
		assert false, 'allow_loopback=false must reject ::1'
	}
}
