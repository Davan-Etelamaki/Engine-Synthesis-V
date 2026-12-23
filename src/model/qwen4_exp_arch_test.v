// Boundary contract for build_qwen4_exp architecture resolution: unknown
// model_type/arch identities fail closed with ESV_UNSUPPORTED_ARCH while
// registered families (by id, HF architecture, or GGUF arch) still resolve.
module model

fn test_qwen4_resolve_arch_family_refuses_unknown_identity() {
	mut unknown_both := ''
	_ = resolve_qwen4_arch_family('muse_glimmer', 'MuseGlimmerForCausalLM') or {
		unknown_both = err.msg()
		ArchFamilyDescriptor{}
	}
	assert unknown_both.contains('ESV_UNSUPPORTED_ARCH')
	assert unknown_both.contains('model_type="muse_glimmer"')
	assert unknown_both.contains('arch="MuseGlimmerForCausalLM"')

	mut unknown_type := ''
	_ = resolve_qwen4_arch_family('muse_glimmer', '') or {
		unknown_type = err.msg()
		ArchFamilyDescriptor{}
	}
	assert unknown_type.contains('ESV_UNSUPPORTED_ARCH')

	mut unknown_arch := ''
	_ = resolve_qwen4_arch_family('', 'MuseGlimmerForCausalLM') or {
		unknown_arch = err.msg()
		ArchFamilyDescriptor{}
	}
	assert unknown_arch.contains('ESV_UNSUPPORTED_ARCH')
}

fn test_qwen4_resolve_arch_family_accepts_known_families() {
	by_type := resolve_qwen4_arch_family('qwen4_exp', '') or { panic(err) }
	assert by_type.id == 'qwen4_exp'

	by_hf_arch := resolve_qwen4_arch_family('', 'Qwen3NextForCausalLM') or { panic(err) }
	assert by_hf_arch.id == 'qwen4_exp'

	by_gguf := resolve_qwen4_arch_family('', 'qwen4') or { panic(err) }
	assert by_gguf.id == 'qwen4_exp'

	by_other_family := resolve_qwen4_arch_family('nemochonk', '') or { panic(err) }
	assert by_other_family.id == 'nemochonk'

	empty_both := resolve_qwen4_arch_family('', '') or { panic(err) }
	assert empty_both.id == 'qwen4_exp'
}
