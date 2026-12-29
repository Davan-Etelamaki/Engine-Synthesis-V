// Boundary contract for build_qwen4_exp architecture resolution: unknown
// model_type/arch identities fail closed with ESV_UNSUPPORTED_ARCH while
// registered families (by id, HF architecture, or GGUF arch) still resolve.
module qwen4

import config
import cuda
import loader.manifest as loader_manifest
import model.qwen4.infra
import model.qwen4.runtime as q4rt

fn test_qwen4_resolve_arch_family_refuses_unknown_identity() {
	mut unknown_both := ''
	_ = resolve_qwen4_arch_family('muse_glimmer', 'MuseGlimmerForCausalLM') or {
		unknown_both = err.msg()
		infra.ArchFamilyDescriptor{}
	}
	assert unknown_both.contains('ESV_UNSUPPORTED_ARCH')
	assert unknown_both.contains('model_type="muse_glimmer"')
	assert unknown_both.contains('arch="MuseGlimmerForCausalLM"')

	mut unknown_type := ''
	_ = resolve_qwen4_arch_family('muse_glimmer', '') or {
		unknown_type = err.msg()
		infra.ArchFamilyDescriptor{}
	}
	assert unknown_type.contains('ESV_UNSUPPORTED_ARCH')

	mut unknown_arch := ''
	_ = resolve_qwen4_arch_family('', 'MuseGlimmerForCausalLM') or {
		unknown_arch = err.msg()
		infra.ArchFamilyDescriptor{}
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

fn test_qwen4_exp_accessors_build_fail_closed_and_observer() {
	bad_man := loader_manifest.ModelManifest{
		cfg: loader_manifest.ModelConfig{
			model_type: 'unknown_arch_xyz'
		}
	}
	if _ := build_qwen4_exp_with_env(config.RuntimeConfig{}, bad_man, 24.0, infra.Qwen4EnvConfig{},
		infra.NemoChonkEnvConfig{}) {
		assert false, 'build_qwen4_exp_with_env must reject unknown arch'
	}

	mut arenas := &q4rt.Qwen4Arenas{}
	mut mtp_rt := &q4rt.Qwen4MtpRuntime{
		arenas: arenas
	}
	mut mdl := &Qwen4ExpModel{
		arenas: arenas
		mtp_rt: mtp_rt
	}
	dims := mdl.model_dims()
	assert dims.hidden_dim > 0
	ctx := mdl.dispatch_ctx()
	assert ctx.dims.hidden_dim == dims.hidden_dim
	mdl.cfg.max_batch_size = 3
	mdl.sync_to_arenas()
	assert mdl.arenas.cfg.max_batch_size == 3
	mdl.arenas.cfg.max_batch_size = 5
	mdl.sync_from_arenas()
	assert mdl.cfg.max_batch_size == 5
	mdl.mtp_rt.set_mtp_kv_len(0, 4)
	assert mdl.mtp_rt.mtp_kv_len(0) == 4

	assert new_step_observer(infra.Qwen4EnvConfig{}, cuda.StreamPair{}) == none
	mut obs := new_step_observer(infra.Qwen4EnvConfig{
		profile_stages: true
	}, cuda.StreamPair{}) or { panic('expected prof observer') }
	obs.step_begin()
	obs.on_stage('L0:test', unsafe { nil }, 0, 0, false) or { panic(err) }
	obs.add_bucket(.ple, 123)
	bd := obs.stage_breakdown()
	assert bd.ple_ms >= 0.0

	// Hybrid model with num_experts=0 still enables has_moe (!is_dense_attn branch).
	hybrid_man := loader_manifest.ModelManifest{
		cfg: loader_manifest.ModelConfig{
			model_type:             'qwen4_exp'
			num_hidden_layers:      2
			num_experts:            0
			linear_num_value_heads: 4
			hidden_size:            64
		}
	}
	built := build_qwen4_exp_with_env(config.RuntimeConfig{}, hybrid_man, 24.0, infra.Qwen4EnvConfig{},
		infra.NemoChonkEnvConfig{}) or { panic(err) }
	assert built.layers.len == 2
	assert built.layers[0].has_moe
}
