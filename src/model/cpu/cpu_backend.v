module cpu

import crypto.rand
import cuda
import kv.codecs
import kv.gdn
import loader.manifest
import math
import model.adapters
import sys.cpu_ops
import time
import tokenizer
import weight_reader

struct CpuQwen35Layer {
	idx          int
	is_full_attn bool
	in_norm      []f32
	post_norm    []f32
	q_proj       []u16
	k_proj       []u16
	v_proj       []u16
	o_proj       []u16
	q_norm       []f32
	k_norm       []f32
	in_proj_qkv  []u16
	in_proj_z    []u16
	in_proj_a    []u16
	in_proj_b    []u16
	conv1d_w     []f32
	a_log        []f32
	dt_bias      []f32
	gdn_norm     []f32
	out_proj     []u16
	gate_proj    []u16
	up_proj      []u16
	down_proj    []u16
}

pub struct CpuQwen35Model {
pub:
	served_name        string
	hidden_size        int
	inter_size         int
	num_layers         int
	vocab_size         int
	eps                f32
	full_attn_interval int
	num_q_heads        int
	num_kv_heads       int
	head_dim           int
	rotary_dim         int
	rope_theta         f32
	gdn_num_k_heads    int
	gdn_num_v_heads    int
	gdn_k_head_dim     int
	gdn_v_head_dim     int
	gdn_conv_kernel    int
	embed_tokens       []u16
	lm_head            []u16
	final_norm         []f32
	layers             []CpuQwen35Layer
}

// Multi-model CPU registry: holds multiple concurrently loaded models keyed by served_name.
pub struct CpuModelRegistry {
pub mut:
	models map[string]&CpuQwen35Model
}

fn (mut r CpuModelRegistry) register(name string, m &CpuQwen35Model) {
	if name !in r.models && r.models.len >= 64 {
		mut evict_key := ''
		for k, _ in r.models {
			if evict_key.len == 0 || k < evict_key {
				evict_key = k
			}
		}
		if evict_key.len > 0 {
			r.models.delete(evict_key)
		}
	}
	r.models[name] = unsafe { m }
}

fn (r &CpuModelRegistry) list_names() []string {
	mut names := r.models.keys()
	names.sort()
	return names
}

struct CpuQwen35State {
mut:
	conv_state [][]f32
	ssm_state  [][]f32
	k_cache    [][]f32
	v_cache    [][]f32
	max_seq    int
	kv_rt      CpuKvRuntime
}

pub type SgfCtrlFactory = fn (cfg codecs.SgfConfig) !&codecs.SgfOrbitalController

pub struct CpuKvEnvConfig {
pub:
	kv_codec         string
	kv_split         int = 1
	loop_passes      int = 1
	sgf              bool
	photon           bool
	tsp              bool
	value_index      bool
	aqua             bool
	milestones       bool
	profile          bool
	wavefront_budget bool
	sgf_ctrl_factory ?SgfCtrlFactory
}

pub struct CpuKvOptions {
pub mut:
	k4v4             bool
	split_kv         int
	sgf              bool
	photon           bool
	tsp              bool
	value_index      bool
	aqua             bool
	loop_passes      int = 1
	milestones       bool
	profile          bool
	wavefront_budget bool
	sgf_ctrl_factory ?SgfCtrlFactory
}

fn (o &CpuKvOptions) any_attention() bool {
	return o.k4v4 || o.split_kv > 1 || o.sgf || o.photon || o.tsp || o.value_index || o.aqua
		|| o.loop_passes > 1 || o.profile || o.wavefront_budget
}

pub fn new_cpu_kv_options_from_cfg(env CpuKvEnvConfig) CpuKvOptions {
	codec := env.kv_codec.trim_space().to_lower()
	k4v4 := codec == 'k4v4' || codec == 'k4v4_kvlinc' || codec == 'kvlinc'
	mut loop_passes := if env.loop_passes > 0 { env.loop_passes } else { 1 }
	if loop_passes > 4 {
		loop_passes = 4
	}
	return CpuKvOptions{
		k4v4:             k4v4
		split_kv:         if env.kv_split >= 2 { env.kv_split } else { 0 }
		sgf:              env.sgf
		photon:           env.photon
		tsp:              env.tsp
		value_index:      env.value_index
		aqua:             env.aqua
		loop_passes:      loop_passes
		milestones:       env.milestones
		profile:          env.profile
		wavefront_budget: env.wavefront_budget
		sgf_ctrl_factory: env.sgf_ctrl_factory
	}
}

struct CpuKvRuntime {
mut:
	opts                 CpuKvOptions
	num_full_layers      int
	num_gdn_layers       int
	kv_dim               int
	head_dim             int
	num_kv_heads         int
	head_group           int
	full_layer_kv_idx    []int
	gdn_layer_slot       []int
	loop_passes          int
	loop_pools           []gdn.LoopSwaPool
	loop_state_pool      gdn.LoopPassStatePool
	loop_key             u64
	loop_touched         u64
	loop_rollbacks       int
	sgf_fields           []codecs.SgfHeadField
	sgf_cfgs             []codecs.SgfConfig
	sgf_active_query_pos f64
	sgf_rerotated        int
	sgf_rehydrated       int
	sgf_offloaded        int
	sgf_stored           int
	value_idxs           []codecs.ValueBlockIndex
	gdn_tables           []codecs.GdnRadixMilestoneTable
	gdn_branch_hashes    map[int]u64
	gdn_branch_hash      u64
	gdn_milestone_cap    int
	fatal_error          string
	aqua_cfg             codecs.AquaKvConfig
	aqua_preds           []codecs.AquaLayerPredictor
	aqua_ready           bool
	aqua_k_rec           [][][]f32
	aqua_v_rec           [][][]f32
	hs_cache             codecs.HsCache
	hs_wk                [][][]f32
	hs_wv                [][][]f32
	photon_gate          f64
	profile_samples      []codecs.RetrievalLayerSample
	layer_profiles       []codecs.RetrievalLayerProfile
	header_span_start    int
	header_span_end      int
	active_span_start    int
	active_span_end      int
	has_spans            bool
}

fn new_cpu_kv_runtime_with_cfg(m &CpuQwen35Model, kv_env CpuKvEnvConfig) !CpuKvRuntime {
	opts := new_cpu_kv_options_from_cfg(kv_env)
	if opts.k4v4 && (m.head_dim <= 0 || (m.head_dim & (m.head_dim - 1)) != 0) {
		return error('cpu_backend: ES_CPU_KV_CODEC=k4v4_kvlinc requires power-of-2 head_dim, got ${m.head_dim}')
	}
	kv_dim := m.num_kv_heads * m.head_dim
	head_group := m.num_q_heads / m.num_kv_heads
	mut full_idx := []int{len: m.num_layers, init: -1}
	mut gdn_slot := []int{len: m.num_layers, init: -1}
	mut num_full := 0
	mut num_gdn := 0
	for l in 0 .. m.num_layers {
		if ((l + 1) % m.full_attn_interval) == 0 {
			full_idx[l] = num_full
			num_full++
		} else {
			gdn_slot[l] = num_gdn
			num_gdn++
		}
	}
	mut sgf_fields := []codecs.SgfHeadField{cap: num_full}
	mut sgf_cfgs := []codecs.SgfConfig{cap: num_full}
	for fi in 0 .. num_full {
		gist_cap, win := codecs.sgf_layer_budget(fi, num_full, 16, 16)
		cfg := codecs.SgfConfig{
			gist_cap:      gist_cap
			window_len:    win
			rope_dim:      m.rotary_dim
			rotary_dim:    m.rotary_dim
			rope_theta:    f64(m.rope_theta)
			num_kv_groups: head_group
		}
		sgf_cfgs << cfg
		sgf_fields << codecs.new_sgf_head_field(cfg)
	}
	mut loop_pools := []gdn.LoopSwaPool{cap: num_full * m.num_kv_heads}
	for _ in 0 .. num_full {
		for _ in 0 .. m.num_kv_heads {
			loop_pools << gdn.new_loop_swa_pool(opts.loop_passes, m.head_dim, 64)!
		}
	}
	mut value_idxs := []codecs.ValueBlockIndex{cap: num_full}
	for _ in 0 .. num_full {
		value_idxs << codecs.new_value_block_index(codecs.ValueBlockIndexConfig{
			num_layers: m.num_kv_heads
			head_dim:   m.head_dim
			block_size: 16
			eps:        1e-6
		})!
	}
	gdn_kdim := m.gdn_num_k_heads * m.gdn_k_head_dim
	gdn_vdim := m.gdn_num_v_heads * m.gdn_v_head_dim
	gdn_qkv_dim := 2 * gdn_kdim + gdn_vdim
	conv_len := gdn_qkv_dim * m.gdn_conv_kernel
	rec_len := m.gdn_num_v_heads * m.gdn_k_head_dim * m.gdn_v_head_dim
	mut gdn_tables := []codecs.GdnRadixMilestoneTable{cap: num_gdn}
	for _ in 0 .. num_gdn {
		gdn_tables << codecs.new_gdn_radix_milestone_table(conv_len, rec_len, 8)!
	}
	state_elems := conv_len + rec_len
	mut milestone_cap := if state_elems > 0 { 1_000_000 / state_elems } else { 8 }
	if milestone_cap < 2 {
		milestone_cap = 2
	}
	if milestone_cap > 16 {
		milestone_cap = 16
	}
	gdn_bytes := u64((conv_len + rec_len) * 4) * u64(if num_gdn > 0 { num_gdn } else { 1 })
	mut loop_pool := gdn.new_loop_pass_state_pool(1, opts.loop_passes, gdn_bytes,
		if num_gdn > 0 { num_gdn } else { 1 })!
	rollbacks := loop_pool.rollback_slot(0, 0)!
	loop_key := gdn.loop_adapter_cache_key(opts.loop_passes, f32(1.0), 'cpu-qwen35')
	mut hs_wk := [][][]f32{cap: num_full}
	mut hs_wv := [][][]f32{cap: num_full}
	mut aqua_k_rec := [][][]f32{cap: num_full}
	mut aqua_v_rec := [][][]f32{cap: num_full}
	for _ in 0 .. num_full {
		hs_wk << [][]f32{}
		hs_wv << [][]f32{}
		aqua_k_rec << [][]f32{}
		aqua_v_rec << [][]f32{}
	}
	return CpuKvRuntime{
		opts:              opts
		num_full_layers:   num_full
		num_gdn_layers:    num_gdn
		kv_dim:            kv_dim
		head_dim:          m.head_dim
		num_kv_heads:      m.num_kv_heads
		head_group:        head_group
		full_layer_kv_idx: full_idx
		gdn_layer_slot:    gdn_slot
		loop_passes:       opts.loop_passes
		loop_pools:        loop_pools
		loop_state_pool:   loop_pool
		loop_key:          loop_key
		loop_rollbacks:    rollbacks
		sgf_fields:        sgf_fields
		sgf_cfgs:          sgf_cfgs
		value_idxs:        value_idxs
		gdn_tables:        gdn_tables
		gdn_branch_hashes: map[int]u64{}
		gdn_milestone_cap: milestone_cap
		fatal_error: ''
		aqua_cfg:          codecs.AquaKvConfig{
			num_layers:    num_full
			d_k:           kv_dim
			d_v:           kv_dim
			group_size:    32
			sink_tokens:   4
			recent_window: 16
			ridge_lambda:  1e-3
			use_rht:       true
			pre_rope_keys: true
		}
		aqua_k_rec:   aqua_k_rec
		aqua_v_rec:   aqua_v_rec
		hs_cache:     codecs.new_hs_cache(256)
		hs_wk:        hs_wk
		hs_wv:        hs_wv
	}
}

@[inline]
fn cpu_bf16_to_f32(v u16) f32 {
	return math.f32_from_bits(u32(v) << 16)
}

fn cpu_bf16_matvec(w []u16, x []f32, out_d int, in_d int) []f32 {
	mut out := []f32{len: out_d}
	cpu_ops.cpu_bf16_gemv(w.data, x.data, out.data, i32(out_d), i32(in_d))
	return out
}

fn cpu_bf16_argmax(w []u16, x []f32, out_d int, in_d int) int {
	return int(cpu_ops.cpu_bf16_argmax(w.data, x.data, i32(out_d), i32(in_d)))
}

@[inline]
pub fn cpu_silu(x f32) f32 {
	return x / (f32(1.0) + f32(math.exp(-f64(x))))
}

@[inline]
fn cpu_sigmoid(x f32) f32 {
	return f32(1.0) / (f32(1.0) + f32(math.exp(-f64(x))))
}

@[inline]
pub fn cpu_softplus(x f32) f32 {
	xf := f64(x)
	if xf <= 0.0 {
		return f32(math.log1p(math.exp(xf)))
	}
	return f32(xf + math.log1p(math.exp(-xf)))
}

@[inline]
pub fn cpu_fast_invsqrt(x f32) f32 {
	return cpu_ops.cpu_fast_invsqrt_f32(x)
}

pub fn cpu_rms_norm_1plus(x []f32, w []f32, eps f32) []f32 {
	n := x.len
	mut ss := f64(0.0)
	for v in x {
		ss += f64(v) * f64(v)
	}
	inv := cpu_fast_invsqrt(f32(ss / f64(n) + f64(eps)))
	mut out := []f32{len: n}
	for i in 0 .. n {
		out[i] = x[i] * inv * (f32(1.0) + w[i])
	}
	return out
}

pub fn cpu_rms_norm_1plus_inplace(mut x []f32, off int, dim int, w []f32, eps f32) {
	mut ss := f64(0.0)
	for i in 0 .. dim {
		v := f64(x[off + i])
		ss += v * v
	}
	inv := cpu_fast_invsqrt(f32(ss / f64(dim) + f64(eps)))
	for i in 0 .. dim {
		x[off + i] = x[off + i] * inv * (f32(1.0) + w[i])
	}
}

fn load_cpu_qwen35_model(served_name string, model_dir string, plain_st_path string) !CpuQwen35Model {
	cfg := manifest.load_model_config(model_dir)!
	if cfg.num_hidden_layers <= 0 || cfg.hidden_size <= 0 || cfg.intermediate_size <= 0 || cfg.vocab_size <= 0 {
		return error('cpu_backend: invalid core dims in config (layers=${cfg.num_hidden_layers}, hidden=${cfg.hidden_size}, inter=${cfg.intermediate_size}, vocab=${cfg.vocab_size})')
	}
	if cfg.full_attention_interval <= 0 || cfg.rms_norm_eps <= 0 || cfg.rope_theta <= 0 {
		return error('cpu_backend: invalid attention/norm params in config (interval=${cfg.full_attention_interval}, eps=${cfg.rms_norm_eps}, rope_theta=${cfg.rope_theta})')
	}
	if cfg.num_attention_heads <= 0 || cfg.num_key_value_heads <= 0 || cfg.head_dim <= 0 {
		return error('cpu_backend: invalid full-attn dims in config (q_heads=${cfg.num_attention_heads}, kv_heads=${cfg.num_key_value_heads}, head_dim=${cfg.head_dim})')
	}
	if cfg.num_attention_heads % cfg.num_key_value_heads != 0 {
		return error('cpu_backend: num_attention_heads (${cfg.num_attention_heads}) not divisible by num_key_value_heads (${cfg.num_key_value_heads})')
	}
	rotary_dim := if cfg.rotary_dim > 0 {
		cfg.rotary_dim
	} else if cfg.partial_rotary_factor > 0 {
		int(f32(cfg.head_dim) * cfg.partial_rotary_factor)
	} else {
		cfg.head_dim
	}
	if rotary_dim <= 0 || rotary_dim > cfg.head_dim || rotary_dim % 2 != 0 {
		return error('cpu_backend: invalid rotary_dim (${rotary_dim}) for head_dim (${cfg.head_dim})')
	}
	if cfg.linear_num_key_heads <= 0 || cfg.linear_num_value_heads <= 0 || cfg.linear_key_head_dim <= 0 || cfg.linear_value_head_dim <= 0 || cfg.linear_conv_kernel_dim <= 0 {
		return error('cpu_backend: invalid linear-attn dims in config (k_heads=${cfg.linear_num_key_heads}, v_heads=${cfg.linear_num_value_heads}, k_dim=${cfg.linear_key_head_dim}, v_dim=${cfg.linear_value_head_dim}, conv_k=${cfg.linear_conv_kernel_dim})')
	}
	if cfg.linear_num_key_heads != cfg.linear_num_value_heads {
		return error('cpu_backend: unsupported linear_num_key_heads (${cfg.linear_num_key_heads}) != linear_num_value_heads (${cfg.linear_num_value_heads})')
	}
	store := weight_reader.open_safetensors_store(plain_st_path)!
	_, emb := store.read_tensor_bf16_u16('model.language_model.embed_tokens.weight')!
	if i64(emb.len) < i64(cfg.vocab_size) * i64(cfg.hidden_size) {
		return error('cpu_backend: embed_tokens len ${emb.len} < vocab*hidden (${i64(cfg.vocab_size) * i64(cfg.hidden_size)})')
	}
	lm_head := if store.has_tensor('lm_head.weight') {
		_, lh := store.read_tensor_bf16_u16('lm_head.weight')!
		lh
	} else {
		emb
	}
	final_norm := store.read_tensor_1d('model.language_model.norm.weight')!
	if final_norm.len != cfg.hidden_size {
		return error('cpu_backend: final_norm len ${final_norm.len} != hidden_size (${cfg.hidden_size})')
	}
	num_layers := cfg.num_hidden_layers
	mut layers := []CpuQwen35Layer{cap: num_layers}
	for l in 0 .. num_layers {
		pfx := 'model.language_model.layers.${l}'
		is_full := ((l + 1) % cfg.full_attention_interval) == 0
		in_norm := store.read_tensor_1d('${pfx}.input_layernorm.weight')!
		post_norm := store.read_tensor_1d('${pfx}.post_attention_layernorm.weight')!
		_, gp := store.read_tensor_bf16_u16('${pfx}.mlp.gate_proj.weight')!
		_, up := store.read_tensor_bf16_u16('${pfx}.mlp.up_proj.weight')!
		_, dp := store.read_tensor_bf16_u16('${pfx}.mlp.down_proj.weight')!
		if is_full {
			_, qp := store.read_tensor_bf16_u16('${pfx}.self_attn.q_proj.weight')!
			_, kp := store.read_tensor_bf16_u16('${pfx}.self_attn.k_proj.weight')!
			_, vp := store.read_tensor_bf16_u16('${pfx}.self_attn.v_proj.weight')!
			_, op := store.read_tensor_bf16_u16('${pfx}.self_attn.o_proj.weight')!
			qn := store.read_tensor_1d('${pfx}.self_attn.q_norm.weight')!
			kn := store.read_tensor_1d('${pfx}.self_attn.k_norm.weight')!
			layers << CpuQwen35Layer{
				idx:          l
				is_full_attn: true
				in_norm:      in_norm
				post_norm:    post_norm
				q_proj:       qp
				k_proj:       kp
				v_proj:       vp
				o_proj:       op
				q_norm:       qn
				k_norm:       kn
				gate_proj:    gp
				up_proj:      up
				down_proj:    dp
			}
		} else {
			_, qkv := store.read_tensor_bf16_u16('${pfx}.linear_attn.in_proj_qkv.weight')!
			_, zp := store.read_tensor_bf16_u16('${pfx}.linear_attn.in_proj_z.weight')!
			_, ap := store.read_tensor_bf16_u16('${pfx}.linear_attn.in_proj_a.weight')!
			_, bp := store.read_tensor_bf16_u16('${pfx}.linear_attn.in_proj_b.weight')!
			_, conv_w := store.read_tensor_nd('${pfx}.linear_attn.conv1d.weight')!
			a_log := store.read_tensor_1d('${pfx}.linear_attn.A_log')!
			dt_bias := store.read_tensor_1d('${pfx}.linear_attn.dt_bias')!
			gdn_norm := store.read_tensor_1d('${pfx}.linear_attn.norm.weight')!
			_, op := store.read_tensor_bf16_u16('${pfx}.linear_attn.out_proj.weight')!
			layers << CpuQwen35Layer{
				idx:          l
				is_full_attn: false
				in_norm:      in_norm
				post_norm:    post_norm
				in_proj_qkv:  qkv
				in_proj_z:    zp
				in_proj_a:    ap
				in_proj_b:    bp
				conv1d_w:     conv_w
				a_log:        a_log
				dt_bias:      dt_bias
				gdn_norm:     gdn_norm
				out_proj:     op
				gate_proj:    gp
				up_proj:      up
				down_proj:    dp
			}
		}
	}
	return CpuQwen35Model{
		served_name:        served_name
		hidden_size:        cfg.hidden_size
		inter_size:         cfg.intermediate_size
		num_layers:         num_layers
		vocab_size:         cfg.vocab_size
		eps:                cfg.rms_norm_eps
		full_attn_interval: cfg.full_attention_interval
		num_q_heads:        cfg.num_attention_heads
		num_kv_heads:       cfg.num_key_value_heads
		head_dim:           cfg.head_dim
		rotary_dim:         rotary_dim
		rope_theta:         cfg.rope_theta
		gdn_num_k_heads:    cfg.linear_num_key_heads
		gdn_num_v_heads:    cfg.linear_num_value_heads
		gdn_k_head_dim:     cfg.linear_key_head_dim
		gdn_v_head_dim:     cfg.linear_value_head_dim
		gdn_conv_kernel:    cfg.linear_conv_kernel_dim
		embed_tokens:       emb
		lm_head:            lm_head
		final_norm:         final_norm
		layers:             layers
	}
}

fn new_cpu_qwen35_state_with_cfg(m &CpuQwen35Model, max_seq int, kv_env CpuKvEnvConfig) !CpuQwen35State {
	kv_dim := m.num_kv_heads * m.head_dim
	gdn_qkv_dim := 2 * m.gdn_num_k_heads * m.gdn_k_head_dim + m.gdn_num_v_heads * m.gdn_v_head_dim
	mut conv_state := [][]f32{len: m.num_layers}
	mut ssm_state := [][]f32{len: m.num_layers}
	mut k_cache := [][]f32{len: m.num_layers}
	mut v_cache := [][]f32{len: m.num_layers}
	for l in 0 .. m.num_layers {
		if ((l + 1) % m.full_attn_interval) == 0 {
			k_cache[l] = []f32{len: max_seq * kv_dim}
			v_cache[l] = []f32{len: max_seq * kv_dim}
		} else {
			conv_state[l] = []f32{len: gdn_qkv_dim * m.gdn_conv_kernel}
			ssm_state[l] = []f32{len: m.gdn_num_v_heads * m.gdn_k_head_dim * m.gdn_v_head_dim}
		}
	}
	rt := new_cpu_kv_runtime_with_cfg(m, kv_env)!
	return CpuQwen35State{
		conv_state: conv_state
		ssm_state:  ssm_state
		k_cache:    k_cache
		v_cache:    v_cache
		max_seq:    max_seq
		kv_rt:      rt
	}
}


fn cpu_proj_matrix_from_bf16(weights []u16, out_d int, in_d int) [][]f32 {
	mut out := [][]f32{len: out_d}
	for r in 0 .. out_d {
		mut row := []f32{len: in_d}
		base := r * in_d
		for c in 0 .. in_d {
			if base + c < weights.len {
				row[c] = cpu_bf16_to_f32(weights[base + c])
			}
		}
		out[r] = row
	}
	return out
}

fn cpu_manual_attention(q []f32, keys [][]f32, vals [][]f32, biases []f32, scale f32) ([]f32, []f32) {
	dim := q.len
	mut out := []f32{len: dim}
	if keys.len == 0 {
		return out, []f32{}
	}
	mut scores := []f32{len: keys.len}
	mut max_s := f32(-1e30)
	for i in 0 .. keys.len {
		mut dot := f32(0.0)
		for d in 0 .. dim {
			dot += q[d] * keys[i][d]
		}
		mut s := dot * scale
		if i < biases.len {
			s += biases[i]
		}
		scores[i] = s
		if s > max_s {
			max_s = s
		}
	}
	mut sum_e := f32(0.0)
	for i in 0 .. keys.len {
		e := f32(math.exp(f64(scores[i] - max_s)))
		scores[i] = e
		sum_e += e
	}
	if sum_e > 0 {
		inv := f32(1.0) / sum_e
		for i in 0 .. keys.len {
			p := scores[i] * inv
			scores[i] = p
			for d in 0 .. dim {
				out[d] += p * vals[i][d]
			}
		}
	}
	return out, scores
}

fn (m &CpuQwen35Model) cpu_codec_k4v4(k_src []f32, v_src []f32, seq_len int) ([]f32, []f32) {
	rt_kv_dim := m.num_kv_heads * m.head_dim
	head_dim := m.head_dim
	mut k_out := k_src.clone()
	mut v_out := v_src.clone()
	if head_dim <= 0 || (head_dim & (head_dim - 1)) != 0 || m.num_kv_heads <= 0 {
		return k_out, v_out
	}
	for kvh in 0 .. m.num_kv_heads {
		mut kb := []f32{len: seq_len * head_dim}
		mut vb := []f32{len: seq_len * head_dim}
		for t in 0 .. seq_len {
			for d in 0 .. head_dim {
				kb[t * head_dim + d] = k_src[t * rt_kv_dim + kvh * head_dim + d]
				vb[t * head_dim + d] = v_src[t * rt_kv_dim + kvh * head_dim + d]
			}
		}
		blk := codecs.k4v4_kvlinc_encode(kb, vb, seq_len, head_dim, u64(0x14141414)) or {
			panic('cpu_backend: k4v4_kvlinc_encode: ${err}')
		}
		dk, dv := codecs.k4v4_kvlinc_decode(blk) or {
			panic('cpu_backend: k4v4_kvlinc_decode: ${err}')
		}
		for t in 0 .. seq_len {
			for d in 0 .. head_dim {
				k_out[t * rt_kv_dim + kvh * head_dim + d] = dk[t * head_dim + d]
				v_out[t * rt_kv_dim + kvh * head_dim + d] = dv[t * head_dim + d]
			}
		}
	}
	return k_out, v_out
}

fn (mut st CpuQwen35State) cpu_aqua_calibrate(m &CpuQwen35Model, seq_len int) {
	n_full := st.kv_rt.num_full_layers
	if n_full <= 0 || seq_len < 2 {
		return
	}
	mut k_by := [][][]f32{cap: n_full}
	mut v_by := [][][]f32{cap: n_full}
	for l in 0 .. m.num_layers {
		if st.kv_rt.full_layer_kv_idx[l] < 0 {
			continue
		}
		mut kl := [][]f32{len: seq_len}
		mut vl := [][]f32{len: seq_len}
		for t in 0 .. seq_len {
			mut kr := []f32{len: st.kv_rt.kv_dim}
			mut vr := []f32{len: st.kv_rt.kv_dim}
			for d in 0 .. st.kv_rt.kv_dim {
				kr[d] = st.k_cache[l][t * st.kv_rt.kv_dim + d]
				vr[d] = st.v_cache[l][t * st.kv_rt.kv_dim + d]
			}
			kl[t] = kr
			vl[t] = vr
		}
		k_by << kl
		v_by << vl
	}
	if st.kv_rt.num_gdn_layers == 0 {
		pset := codecs.aqua_calibrate_model(st.kv_rt.aqua_cfg, k_by, v_by) or {
			eprintln('[cpu_backend] aqua_calibrate_model failed: ${err}')
			st.kv_rt.opts.aqua = false
			return
		}
		st.kv_rt.aqua_preds = pset.layers
	} else {
		mut attn_idx := []int{cap: n_full}
		for l in 0 .. m.num_layers {
			if st.kv_rt.full_layer_kv_idx[l] >= 0 {
				attn_idx << l
			}
		}
		preds := codecs.aqua_calibrate_hybrid_model(attn_idx, 4, k_by, v_by, st.kv_rt.aqua_cfg) or {
			eprintln('[cpu_backend] aqua_calibrate_hybrid_model failed: ${err}')
			st.kv_rt.opts.aqua = false
			return
		}
		st.kv_rt.aqua_preds = preds
	}
	st.kv_rt.aqua_ready = true
}

fn (m &CpuQwen35Model) cpu_aqua_apply(mut st CpuQwen35State, kv_idx int, seq_len int, k_src []f32, v_src []f32) ([]f32, []f32) {
	kv_dim := st.kv_rt.kv_dim
	mut k_layer := [][]f32{len: seq_len}
	mut v_layer := [][]f32{len: seq_len}
	for t in 0 .. seq_len {
		mut kr := []f32{len: kv_dim}
		mut vr := []f32{len: kv_dim}
		for d in 0 .. kv_dim {
			kr[d] = k_src[t * kv_dim + d]
			vr[d] = v_src[t * kv_dim + d]
		}
		k_layer[t] = kr
		v_layer[t] = vr
	}
	prev_k := if kv_idx > 0 { st.kv_rt.aqua_k_rec[kv_idx - 1] } else { [][]f32{} }
	prev_v := if kv_idx > 0 { st.kv_rt.aqua_v_rec[kv_idx - 1] } else { [][]f32{} }
	pred := st.kv_rt.aqua_preds[kv_idx]
	enc, k_rec, v_rec := codecs.aqua_encode_layer(pred, st.kv_rt.aqua_cfg, k_layer, v_layer, prev_k,
		prev_v)
	kd, vd := codecs.aqua_decode_layer(&enc, &pred, &st.kv_rt.aqua_cfg, prev_k, prev_v)
	mut krec_all := st.kv_rt.aqua_k_rec.clone()
	mut vrec_all := st.kv_rt.aqua_v_rec.clone()
	krec_all[kv_idx] = k_rec.clone()
	vrec_all[kv_idx] = v_rec.clone()
	st.kv_rt.aqua_k_rec = krec_all
	st.kv_rt.aqua_v_rec = vrec_all
	mut k_out := []f32{len: seq_len * kv_dim}
	mut v_out := []f32{len: seq_len * kv_dim}
	for t in 0 .. seq_len {
		for d in 0 .. kv_dim {
			k_out[t * kv_dim + d] = kd[t][d]
			v_out[t * kv_dim + d] = vd[t][d]
		}
	}
	return k_out, v_out
}


// ext_cpu_sample_logits runs the CPU SIMD16 argmax or exact nucleus sampler.
pub fn ext_cpu_sample_logits(logits []f32, temperature f32, top_k int, top_p f32, min_p f32, u01 f64) (i32, f64) {
	if logits.len == 0 {
		return -1, 0.0
	}
	mut out_id := i32(-1)
	if temperature <= 0.0 {
		mut out_val := f32(0.0)
		rc := cuda.cpu_simd16_argmax_f32(&logits[0], logits.len, &out_id, &out_val)
		if rc != 0 {
			return -1, 0.0
		}
		return out_id, f64(out_val)
	}
	mut out_prob := f64(0.0)
	rc := cuda.cpu_exact_nucleus_f32(&logits[0], logits.len, temperature, top_k, top_p, min_p, u01, &out_id, &out_prob)
	if rc != 0 {
		return -1, 0.0
	}
	return out_id, out_prob
}

fn (mut st CpuQwen35State) cpu_sgf_prepare(tok &BPETokenizer, prompt string) ! {
	if !st.kv_rt.opts.sgf || st.kv_rt.num_full_layers == 0 {
		return
	}
	factory := st.kv_rt.opts.sgf_ctrl_factory or {
		return error('cpu_sgf_prepare: DEBT-EDGE-015 requires injected CpuKvOptions.sgf_ctrl_factory (or codecs.new_ephemeral_sgf_orbital_controller)')
	}
	mut ctrl := factory(st.kv_rt.sgf_cfgs[0])!
	keys := ctrl.write_turn('cpu_chat', 0, prompt, '', i64(0), []f64{}, '')
	st.kv_rt.sgf_stored += keys.len
	rehydrate := fn [tok] (cand codecs.OrbitalRecallCandidate, system_prompt string) []codecs.SgfExactToken {
		ids := tok.encode(cand.content)
		mut out := []codecs.SgfExactToken{cap: ids.len}
		for i, id in ids {
			out << codecs.SgfExactToken{
				token_id: id
				true_pos: f64(cand.true_pos) + f64(i)
			}
		}
		return out
	}
	mut field := st.kv_rt.sgf_fields[0]
	n := ctrl.run_turn_lifecycle(mut field, 'cpu_chat', 1, '', prompt, false, rehydrate)
	st.kv_rt.sgf_rehydrated += n
	st.kv_rt.sgf_fields[0] = field
}

fn (m &CpuQwen35Model) forward_token(tok_id int, pos int, mut st CpuQwen35State, patch ?&adapters.EphemeralWeightPatch, compute_logits bool, mut out_logits []f32) int {
	if st.kv_rt.fatal_error.len > 0 {
		return -1
	}
	h := m.hidden_size
	q_dim := m.num_q_heads * m.head_dim
	kv_dim := m.num_kv_heads * m.head_dim
	half_rot := m.rotary_dim / 2
	gdn_qk_dim := m.gdn_num_k_heads * m.gdn_k_head_dim
	gdn_v_dim := m.gdn_num_v_heads * m.gdn_v_head_dim
	gdn_qkv_dim := 2 * gdn_qk_dim + gdn_v_dim
	mut x := []f32{len: h}
	emb_off := i64(tok_id) * i64(h)
	for i in 0 .. h {
		x[i] = cpu_bf16_to_f32(m.embed_tokens[int(emb_off) + i])
	}
	st.kv_rt.gdn_branch_hash = st.kv_rt.gdn_branch_hash * u64(1099511628211) + u64(tok_id + 1)
	if st.kv_rt.opts.aqua && !st.kv_rt.aqua_ready && pos >= 8 {
		st.cpu_aqua_calibrate(m, pos)
	}

	mut q := []f32{len: q_dim}
	mut gate := []f32{len: q_dim}
	mut layer_input := []f32{len: h}
	mut lv := [][]f32{len: m.num_kv_heads}
	mut conv_out := []f32{len: gdn_qkv_dim}
	mut gdn_o := []f32{len: gdn_v_dim}
	mut qh := []f32{len: m.gdn_k_head_dim}
	mut kh := []f32{len: m.gdn_k_head_dim}
	mut pred := []f32{len: m.gdn_v_head_dim}
	mut delta := []f32{len: m.gdn_v_head_dim}
	mut oh := []f32{len: m.gdn_v_head_dim}
	mut act := []f32{len: m.inter_size}
	for l in 0 .. m.num_layers {
		lw := m.layers[l]
		h_norm := cpu_rms_norm_1plus(x, lw.in_norm, m.eps)

		if lw.is_full_attn {
			q_gate := cpu_bf16_matvec(lw.q_proj, h_norm, q_dim * 2, h)
			mut k := cpu_bf16_matvec(lw.k_proj, h_norm, kv_dim, h)
			v := cpu_bf16_matvec(lw.v_proj, h_norm, kv_dim, h)

			for hd in 0 .. m.num_q_heads {
				src := hd * m.head_dim * 2
				dst := hd * m.head_dim
				for d in 0 .. m.head_dim {
					q[dst + d] = q_gate[src + d]
					gate[dst + d] = q_gate[src + m.head_dim + d]
				}
				cpu_rms_norm_1plus_inplace(mut q, dst, m.head_dim, lw.q_norm, m.eps)
			}
			for kvh in 0 .. m.num_kv_heads {
				cpu_rms_norm_1plus_inplace(mut k, kvh * m.head_dim, m.head_dim, lw.k_norm, m.eps)
			}
			for d in 0 .. half_rot {
				freq := 1.0 / math.pow(f64(m.rope_theta), f64(2 * d) / f64(m.rotary_dim))
				ang := f64(pos) * freq
				cs := f32(math.cos(ang))
				sn := f32(math.sin(ang))
				for hd in 0 .. m.num_q_heads {
					off := hd * m.head_dim
					x0 := q[off + d]
					x1 := q[off + d + half_rot]
					q[off + d] = x0 * cs - x1 * sn
					q[off + d + half_rot] = x0 * sn + x1 * cs
				}
				for kvh in 0 .. m.num_kv_heads {
					off := kvh * m.head_dim
					x0 := k[off + d]
					x1 := k[off + d + half_rot]
					k[off + d] = x0 * cs - x1 * sn
					k[off + d + half_rot] = x0 * sn + x1 * cs
				}
			}
			kv_off := pos * kv_dim
			for i in 0 .. kv_dim {
				st.k_cache[l][kv_off + i] = k[i]
				st.v_cache[l][kv_off + i] = v[i]
			}
			fi := st.kv_rt.full_layer_kv_idx[l]
			seq_len := pos + 1
			if st.kv_rt.opts.photon {
				for i in 0 .. h {
					layer_input[i] = x[i]
				}
			}
			mut k_eff := if st.kv_rt.opts.any_attention() {
				st.k_cache[l][0..seq_len * kv_dim]
			} else {
				st.k_cache[l]
			}
			mut v_eff := if st.kv_rt.opts.any_attention() {
				st.v_cache[l][0..seq_len * kv_dim]
			} else {
				st.v_cache[l]
			}
			if st.kv_rt.opts.k4v4 {
				k_eff, v_eff = m.cpu_codec_k4v4(k_eff, v_eff, seq_len)
			}
			if st.kv_rt.opts.aqua && st.kv_rt.aqua_ready && fi >= 0 && fi < st.kv_rt.aqua_preds.len {
				k_eff, v_eff = m.cpu_aqua_apply(mut st, fi, seq_len, k_eff, v_eff)
			}
			if st.kv_rt.opts.loop_passes > 1 {
				for kvh in 0 .. m.num_kv_heads {
					k_head := unsafe { k[kvh * m.head_dim..kvh * m.head_dim + m.head_dim] }
					v_head := v[kvh * m.head_dim..kvh * m.head_dim + m.head_dim]
					pool_idx := fi * m.num_kv_heads + kvh
					ring_slots := st.kv_rt.opts.loop_passes - 1
					for p in 0 .. st.kv_rt.opts.loop_passes {
						if p == 0 || (pos % ring_slots) == (p - 1) {
							st.kv_rt.loop_pools[pool_idx].append_kv(p, pos, k_head, v_head) or {
								panic('cpu_backend: append_kv: ${err}')
							}
						}
						cnt := st.kv_rt.loop_pools[pool_idx].kv_entry_count(p) or {
							panic('cpu_backend: kv_entry_count: ${err}')
						}
						if p == 0 {
							if cnt != pos + 1 {
								panic('cpu_backend: pass-0 KV entry count mismatch ${cnt} != ${pos + 1}')
							}
						} else if cnt > 64 {
							panic('cpu_backend: SWA ring entry count ${cnt} exceeds window 64')
						}
					}
				}
			}
			if st.kv_rt.opts.value_index || st.kv_rt.opts.photon {
				for kvh in 0 .. m.num_kv_heads {
					lv[kvh] = v_eff[pos * kv_dim + kvh * m.head_dim..pos * kv_dim + kvh * m.head_dim + m.head_dim]
				}
				st.kv_rt.value_idxs[fi].add_token_values(pos, lv) or {
					panic('cpu_backend: add_token_values: ${err}')
				}
			}
			if st.kv_rt.opts.photon {
				if st.kv_rt.hs_wk[fi].len == 0 {
					st.kv_rt.hs_wk[fi] = cpu_proj_matrix_from_bf16(lw.k_proj, kv_dim, h)
					st.kv_rt.hs_wv[fi] = cpu_proj_matrix_from_bf16(lw.v_proj, kv_dim, h)
				}
				bid := pos / 16
				if !st.kv_rt.hs_cache.has_block(fi, bid) {
					st.kv_rt.hs_cache.stash_pruned_block(fi, bid, h_norm) or {
						eprintln('[cpu_backend] hs_cache stash skipped: ${err}')
					}
				}
			}
			mut downstream_gdn := false
			for l2 in l + 1 .. m.num_layers {
				if !m.layers[l2].is_full_attn {
					downstream_gdn = true
					break
				}
			}
			o := m.cpu_attention_forward(l, fi, mut st, q, gate, k_eff, v_eff, pos, seq_len,
				tok_id, downstream_gdn)
			attn_out := cpu_bf16_matvec(lw.o_proj, o, h, q_dim)
			for i in 0 .. h {
				x[i] += attn_out[i]
			}
			if st.kv_rt.opts.photon {
				logit := (st.kv_rt.photon_gate - 0.5) * 2.0
				blend := codecs.photon_fine_skip_blend(layer_input, x, logit) or {
					panic('cpu_backend: photon_fine_skip_blend: ${err}')
				}
				for i in 0 .. h {
					x[i] = blend.fused[i]
				}
			}
		} else {
			gslot := st.kv_rt.gdn_layer_slot[l]
			if st.kv_rt.opts.milestones && gslot >= 0 {
				if pos > 0 && ((pos - 1) % st.kv_rt.gdn_tables[gslot].milestone_stride) == 0 {
					plan := cpu_plan_gdn_milestone_restore(pos, &st.kv_rt.gdn_tables[gslot], st.kv_rt.gdn_branch_hashes) or {
						st.kv_rt.fatal_error = 'layer ' + l.str() + ': ' + err.msg()
						return -1
					}
					ensure_f32_copy(mut st.conv_state[l], plan.checkpoint.conv_state)
					ensure_f32_copy(mut st.ssm_state[l], plan.checkpoint.recurrent_state)
				}
				removed := st.kv_rt.gdn_tables[gslot].prune_after(pos)
				if removed > 0 {
					st.kv_rt.gdn_branch_hashes.clear()
					for cp in st.kv_rt.gdn_tables[gslot].checkpoints {
						if cp.token_pos <= pos {
							st.kv_rt.gdn_branch_hashes[cp.token_pos] = cp.prefix_hash
						}
					}
				}
			}
			qkv := cpu_bf16_matvec(lw.in_proj_qkv, h_norm, gdn_qkv_dim, h)
			z := cpu_bf16_matvec(lw.in_proj_z, h_norm, gdn_v_dim, h)
			a := cpu_bf16_matvec(lw.in_proj_a, h_norm, m.gdn_num_v_heads, h)
			b := cpu_bf16_matvec(lw.in_proj_b, h_norm, m.gdn_num_v_heads, h)
			ck := m.gdn_conv_kernel
			for c in 0 .. gdn_qkv_dim {
				cs_off := c * ck
				for ki in 0 .. ck - 1 {
					st.conv_state[l][cs_off + ki] = st.conv_state[l][cs_off + ki + 1]
				}
				st.conv_state[l][cs_off + ck - 1] = qkv[c]
				mut sum := f32(0.0)
				for ki in 0 .. ck {
					sum += st.conv_state[l][cs_off + ki] * lw.conv1d_w[cs_off + ki]
				}
				conv_out[c] = cpu_silu(sum)
			}
			q_scale := f32(1.0 / math.sqrt(f64(m.gdn_k_head_dim)))
			for hd in 0 .. m.gdn_num_v_heads {
				q_off := hd * m.gdn_k_head_dim
				k_off := gdn_qk_dim + hd * m.gdn_k_head_dim
				v_off := 2 * gdn_qk_dim + hd * m.gdn_v_head_dim
				mut q_ss := f64(0.0)
				mut k_ss := f64(0.0)
				for d in 0 .. m.gdn_k_head_dim {
					qv := f64(conv_out[q_off + d])
					kv := f64(conv_out[k_off + d])
					q_ss += qv * qv
					k_ss += kv * kv
				}
				q_inv := cpu_fast_invsqrt(f32(q_ss + 1e-6)) * q_scale
				k_inv := cpu_fast_invsqrt(f32(k_ss + 1e-6))
				for d in 0 .. m.gdn_k_head_dim {
					qh[d] = conv_out[q_off + d] * q_inv
					kh[d] = conv_out[k_off + d] * k_inv
				}
				g := f32(math.exp(-math.exp(f64(lw.a_log[hd])) * f64(cpu_softplus(a[hd] + lw.dt_bias[hd]))))
				beta := cpu_sigmoid(b[hd])
				s_off := hd * m.gdn_k_head_dim * m.gdn_v_head_dim
				for vi in 0 .. m.gdn_v_head_dim {
					pred[vi] = 0.0
				}
				for ki in 0 .. m.gdn_k_head_dim {
					row_off := s_off + ki * m.gdn_v_head_dim
					kk := kh[ki]
					for vi in 0 .. m.gdn_v_head_dim {
						sv := st.ssm_state[l][row_off + vi] * g
						st.ssm_state[l][row_off + vi] = sv
						pred[vi] += sv * kk
					}
				}
				for vi in 0 .. m.gdn_v_head_dim {
					delta[vi] = beta * (conv_out[v_off + vi] - pred[vi])
					oh[vi] = 0.0
				}
				for ki in 0 .. m.gdn_k_head_dim {
					row_off := s_off + ki * m.gdn_v_head_dim
					kk := kh[ki]
					qq := qh[ki]
					for vi in 0 .. m.gdn_v_head_dim {
						sv := st.ssm_state[l][row_off + vi] + kk * delta[vi]
						st.ssm_state[l][row_off + vi] = sv
						oh[vi] += sv * qq
					}
				}
				mut o_ss := f64(0.0)
				for vi in 0 .. m.gdn_v_head_dim {
					o_ss += f64(oh[vi]) * f64(oh[vi])
				}
				o_inv := cpu_fast_invsqrt(f32(o_ss / f64(m.gdn_v_head_dim) + f64(m.eps)))
				z_off := hd * m.gdn_v_head_dim
				for vi in 0 .. m.gdn_v_head_dim {
					gdn_o[z_off + vi] = oh[vi] * o_inv * lw.gdn_norm[vi] * cpu_silu(z[z_off + vi])
				}
			}
			attn_out := cpu_bf16_matvec(lw.out_proj, gdn_o, h, gdn_v_dim)
			for i in 0 .. h {
				x[i] += attn_out[i]
			}
			if st.kv_rt.opts.milestones && gslot >= 0 {
				if (pos % st.kv_rt.gdn_tables[gslot].milestone_stride) == 0 {
					ph := st.kv_rt.gdn_branch_hash
					st.kv_rt.gdn_tables[gslot].record_milestone(pos, ph, st.conv_state[l], st.ssm_state[l]) or {
						st.kv_rt.fatal_error = 'layer ' + l.str() + ': GDN milestone record failed: ' + err.msg()
						return -1
					}
					if st.kv_rt.gdn_tables[gslot].checkpoints.len > st.kv_rt.gdn_milestone_cap {
						keep_from := st.kv_rt.gdn_tables[gslot].checkpoints.len - st.kv_rt.gdn_milestone_cap
						st.kv_rt.gdn_tables[gslot].checkpoints.delete_many(0, keep_from)
					}
					st.kv_rt.gdn_branch_hashes.clear()
					for cp in st.kv_rt.gdn_tables[gslot].checkpoints {
						st.kv_rt.gdn_branch_hashes[cp.token_pos] = cp.prefix_hash
					}
				}
			}
			checksum := codecs.gdn_checkpoint_checksum(st.conv_state[l], st.ssm_state[l])
			for p in 0 .. st.kv_rt.opts.loop_passes {
				pslot := st.kv_rt.loop_state_pool.touch_pass(0, p, 1, u64(checksum)) or {
					panic('cpu_backend: touch_pass: ${err}')
				}
				pinfo := st.kv_rt.loop_state_pool.get_pass(0, p) or {
					panic('cpu_backend: get_pass: ${err}')
				}
				kv_slot := st.kv_rt.loop_state_pool.pass_kv_slot(0, p)
				page_base := st.kv_rt.loop_state_pool.pass_qsa_page_base(0, p)
				if kv_slot < 0 || page_base < 0 || !pinfo.dirty {
					panic('cpu_backend: invalid loop pass state pool slot/page')
				}
				if pslot.checksum == u64(checksum) {
					st.kv_rt.loop_touched += 1
				}
			}
		}

		// SwiGLU MLP with live per-call ephemeral weight patching (base weights strictly immutable)
		m_norm := cpu_rms_norm_1plus(x, lw.post_norm, m.eps)
		g_vec := cpu_bf16_matvec(lw.gate_proj, m_norm, m.inter_size, h)
		u_vec := cpu_bf16_matvec(lw.up_proj, m_norm, m.inter_size, h)
		for j in 0 .. m.inter_size {
			act[j] = cpu_silu(g_vec[j]) * u_vec[j]
		}
		if p := patch {
			if p.has_layer(l) {
				lp := p.layers[l] or { adapters.EphemeralLayerPatch{} }
				for ei in 0 .. lp.units.len {
					j := int(lp.units[ei])
					if j >= 0 && j < m.inter_size {
						g_eff := lp.scale_gate[ei] * g_vec[j] + lp.mix_up_to_gate[ei] * u_vec[j]
						act[j] = lp.scale_down[ei] * cpu_silu(g_eff) * u_vec[j]
					}
				}
			}
		}
		mlp_out := cpu_bf16_matvec(lw.down_proj, act, h, m.inter_size)
		for i in 0 .. h {
			x[i] += mlp_out[i]
		}
	}
	if st.kv_rt.opts.profile && st.kv_rt.profile_samples.len > 0 {
		profs := codecs.profile_retrieval_layers_one_pass(st.kv_rt.profile_samples, codecs.RetrievalProfilerConfig{
			critical_fraction:   0.25
			full_top_k_blocks:   4
			non_critical_blocks: 1
			drift_weight:        0.7
			sharpness_weight:    0.3
		}) or { panic('cpu_backend: profile_retrieval_layers_one_pass: ${err}') }
		st.kv_rt.layer_profiles = profs
		st.kv_rt.profile_samples.clear()
	}

	if !compute_logits {
		return -1
	}
	x_final := cpu_rms_norm_1plus(x, m.final_norm, m.eps)
	if out_logits.len > 0 {
		if out_logits.len != m.vocab_size {
			return -1
		}
		// Non-greedy CPU sampling path: materialize f32 logits for the nucleus
		// sampler (temperature/top_k/top_p).
		logits := cpu_bf16_matvec(m.lm_head, x_final, m.vocab_size, h)
		for i in 0 .. m.vocab_size {
			out_logits[i] = logits[i]
		}
		return 0
	}
	// Greedy CPU decode: argmax directly from the bf16 lm_head weights without
	// materializing the full f32 logits vector.
	return cpu_bf16_argmax(m.lm_head, x_final, m.vocab_size, h)
}

pub struct CpuGenResult {
pub:
	tokens       []int
	text         string
	hit_eos      bool
	ms           i64
	kv_telemetry string
}

fn (rt &CpuKvRuntime) kv_telemetry_line() string {
	if rt.loop_touched == 0 && rt.sgf_stored == 0 && rt.sgf_rehydrated == 0
		&& rt.sgf_rerotated == 0 && rt.sgf_offloaded == 0 {
		return ''
	}
	return 'loop_touched=${rt.loop_touched} sgf_stored=${rt.sgf_stored} sgf_rehydrated=${rt.sgf_rehydrated} sgf_rerotated=${rt.sgf_rerotated} sgf_offloaded=${rt.sgf_offloaded}'
}

fn format_cpu_chat_summary(res CpuGenResult, has_p bool) string {
	tps := if res.ms > 0 { f64(res.tokens.len) * 1000.0 / f64(res.ms) } else { 0.0 }
	base := 'ENGINE_SYNTHESIS_CPU_CHAT tokens=${res.tokens.len} hit_eos=${res.hit_eos} ms=${res.ms} tok_s=${tps:.2f} patched=${has_p}'
	if res.kv_telemetry.len > 0 {
		return '${base} ${res.kv_telemetry}'
	}
	return base
}

fn (m &CpuQwen35Model) generate_greedy_with_cfg(tok &BPETokenizer, prompt string, max_tokens int, patch ?&adapters.EphemeralWeightPatch, kv_env CpuKvEnvConfig) !CpuGenResult {
	sw := time.new_stopwatch()
	prompt_ids := tok.encode(prompt)
	max_seq := prompt_ids.len + max_tokens + 4
	mut st := new_cpu_qwen35_state_with_cfg(m, max_seq, kv_env)!
	defer {
		for mut pool in st.kv_rt.loop_pools {
			pool.reset()
		}
	}
	st.kv_rt.header_span_start = 0
	st.kv_rt.header_span_end = if prompt_ids.len >= 4 { 4 } else { prompt_ids.len }
	st.kv_rt.active_span_start = if prompt_ids.len >= 8 { prompt_ids.len - 8 } else { 0 }
	st.kv_rt.active_span_end = prompt_ids.len
	st.kv_rt.has_spans = prompt_ids.len > 0
	st.cpu_sgf_prepare(tok, prompt)!
	mut next_tok := 0
	mut empty_logits := []f32{}
	for i, tid in prompt_ids {
		is_last := (i == prompt_ids.len - 1)
		res := m.forward_token(tid, i, mut st, patch, is_last, mut empty_logits)
		if st.kv_rt.fatal_error.len > 0 {
			return error('cpu_backend: ${st.kv_rt.fatal_error}')
		}
		if is_last {
			if res < 0 {
				return error('cpu_backend: prompt forward_token failed')
			}
			next_tok = res
		}
	}
	mut gen := []int{cap: max_tokens}
	mut hit_eos := false
	for step in 0 .. max_tokens {
		if next_tok == tok.im_end_id || next_tok == tok.eos_id {
			hit_eos = true
			break
		}
		gen << next_tok
		pos := prompt_ids.len + step
		next_tok = m.forward_token(next_tok, pos, mut st, patch, true, mut empty_logits)
		if st.kv_rt.fatal_error.len > 0 {
			return error('cpu_backend: ${st.kv_rt.fatal_error}')
		}
		if next_tok < 0 {
			return error('cpu_backend: decode forward_token failed')
		}
	}
	return CpuGenResult{
		tokens:       gen
		text:         tok.decode(gen)
		hit_eos:      hit_eos
		ms:           sw.elapsed().milliseconds()
		kv_telemetry: st.kv_rt.kv_telemetry_line()
	}
}

struct CpuSampleRng {
mut:
	s [4]u64
}

fn cpu_random_seed() !u64 {
	raw := rand.bytes(8) or { return error('cpu_backend: CSPRNG seed unavailable: ${err}') }
	if raw.len != 8 {
		return error('cpu_backend: CSPRNG returned ${raw.len} bytes, expected 8')
	}
	mut seed := u64(0)
	for i in 0 .. 8 {
		seed |= u64(raw[i]) << u64(i * 8)
	}
	if seed == 0 {
		return error('cpu_backend: CSPRNG returned a zero seed')
	}
	return seed
}

fn new_cpu_sample_rng(seed u64) CpuSampleRng {
	mut x := seed
	mut st := [4]u64{}
	for i in 0 .. 4 {
		x += u64(0x9e3779b97f4a7c15)
		mut z := x
		z = (z ^ (z >> 30)) * u64(0xbf58476d1ce4e5b9)
		z = (z ^ (z >> 27)) * u64(0x94d049bb133111eb)
		z = z ^ (z >> 31)
		st[i] = z
	}
	return CpuSampleRng{ s: st }
}

// xoshiro256** generator; returns top 53 bits mapped into [0, 1).
fn (mut r CpuSampleRng) next_u01() f64 {
	s := r.s
	res := (((s[1] * 5) << 7) | ((s[1] * 5) >> 57)) * 9
	t := s[1] << 17
	r.s[2] = r.s[2] ^ s[0]
	r.s[3] = r.s[3] ^ s[1]
	r.s[1] = r.s[1] ^ r.s[2]
	r.s[0] = r.s[0] ^ r.s[3]
	r.s[2] = r.s[2] ^ t
	r.s[3] = (r.s[3] << 45) | (r.s[3] >> 19)
	return f64(res >> 11) / f64(u64(1) << 53)
}

fn cpu_validate_sample_id(id i32, vocab_size int, where string) !int {
	if id < 0 || int(id) >= vocab_size {
		return error('cpu_backend: sampler returned invalid token id ${id} (vocab_size=${vocab_size}) during ${where}')
	}
	return int(id)
}

// generate_sampled_with_cfg runs the config-driven non-greedy CPU path: temperature > 0
// materializes f32 logits and decodes with ext_cpu_sample_logits (top_k/top_p).
fn (m &CpuQwen35Model) generate_sampled_with_cfg(tok &BPETokenizer, prompt string, max_tokens int, patch ?&adapters.EphemeralWeightPatch, temperature f32, top_k int, top_p f32, kv_env CpuKvEnvConfig) !CpuGenResult {
	if math.is_nan(temperature) || math.is_inf(temperature, 0) || temperature <= 0.0 {
		return error('cpu_backend: generate_sampled requires finite positive temperature, got ${temperature}')
	}
	if math.is_nan(top_p) || math.is_inf(top_p, 0) || top_p <= 0.0 || top_p > 1.0 {
		return error('cpu_backend: generate_sampled requires finite top_p in (0, 1], got ${top_p}')
	}
	if top_k < 0 {
		return error('cpu_backend: generate_sampled requires top_k >= 0, got ${top_k}')
	}
	sw := time.new_stopwatch()
	prompt_ids := tok.encode(prompt)
	max_seq := prompt_ids.len + max_tokens + 4
	mut st := new_cpu_qwen35_state_with_cfg(m, max_seq, kv_env)!
	defer {
		for mut pool in st.kv_rt.loop_pools {
			pool.reset()
		}
	}
	st.kv_rt.header_span_start = 0
	st.kv_rt.header_span_end = if prompt_ids.len >= 4 { 4 } else { prompt_ids.len }
	st.kv_rt.active_span_start = if prompt_ids.len >= 8 { prompt_ids.len - 8 } else { 0 }
	st.kv_rt.active_span_end = prompt_ids.len
	st.kv_rt.has_spans = prompt_ids.len > 0
	st.cpu_sgf_prepare(tok, prompt)!
	mut rng := new_cpu_sample_rng(cpu_random_seed()!)
	mut logits := []f32{len: m.vocab_size}
	for i, tid in prompt_ids {
		is_last := (i == prompt_ids.len - 1)
		ft_res := m.forward_token(tid, i, mut st, patch, is_last, mut logits)
		if st.kv_rt.fatal_error.len > 0 {
			return error('cpu_backend: ${st.kv_rt.fatal_error}')
		}
		if is_last && ft_res < 0 {
			return error('cpu_backend: prompt forward_token failed to materialize logits')
		}
	}
	mut next_tok := 0
	if prompt_ids.len > 0 {
		u_val := rng.next_u01()
		sampled_id, _ := ext_cpu_sample_logits(logits, temperature, top_k, top_p, 0.0, u_val)
		next_tok = cpu_validate_sample_id(sampled_id, m.vocab_size, 'prompt sampling')!
	}
	mut gen := []int{cap: max_tokens}
	mut hit_eos := false
	for step in 0 .. max_tokens {
		if next_tok == tok.im_end_id || next_tok == tok.eos_id {
			hit_eos = true
			break
		}
		gen << next_tok
		pos := prompt_ids.len + step
		ft_res2 := m.forward_token(next_tok, pos, mut st, patch, true, mut logits)
		if st.kv_rt.fatal_error.len > 0 {
			return error('cpu_backend: ${st.kv_rt.fatal_error}')
		}
		if ft_res2 < 0 {
			return error('cpu_backend: decode forward_token failed to materialize logits')
		}
		u_val2 := rng.next_u01()
		sampled_id, _ := ext_cpu_sample_logits(logits, temperature, top_k, top_p, 0.0, u_val2)
		next_tok = cpu_validate_sample_id(sampled_id, m.vocab_size, 'decode sampling')!
	}
	return CpuGenResult{
		tokens:       gen
		text:         tok.decode(gen)
		hit_eos:      hit_eos
		ms:           sw.elapsed().milliseconds()
		kv_telemetry: st.kv_rt.kv_telemetry_line()
	}
}

pub fn run_cpu_chat(model_dir string, plain_weights string, user_prompt string, max_tokens int, patch_path string) ! {
	run_cpu_chat_with_cfg(model_dir, plain_weights, user_prompt, max_tokens, patch_path,
		CpuKvEnvConfig{})!
}

pub fn run_cpu_chat_with_cfg(model_dir string, plain_weights string, user_prompt string, max_tokens int, patch_path string, kv_env CpuKvEnvConfig) ! {
	tok := load_bpe_tokenizer(model_dir)!
	m := load_cpu_qwen35_model('qwen35-cpu', model_dir, plain_weights)!
	mut reg := CpuModelRegistry{}
	reg.register('qwen35-cpu', &m)
	names := reg.list_names()
	if names.len == 0 {
		return error('cpu_backend: CpuModelRegistry has no registered models after load')
	}
	model_ptr := reg.models[names[0]] or {
		return error('cpu_backend: registered model ${names[0]} missing from registry map')
	}
	mut patch_val := adapters.EphemeralWeightPatch{}
	mut has_p := false
	if patch_path.len > 0 {
		patch_val = adapters.load_ephemeral_weight_patch_json(patch_path, '')!
		has_p = true
	}
	prompt := '<|im_start|>user\n${user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
	p_opt := if has_p { ?&adapters.EphemeralWeightPatch(&patch_val) } else { ?&adapters.EphemeralWeightPatch(none) }
	gen_cfg := tokenizer.load_generation_config(model_dir)
	if math.is_nan(gen_cfg.temperature) || math.is_inf(gen_cfg.temperature, 0)
		|| (gen_cfg.temperature < 0.0 && gen_cfg.temperature != f32(-1.0)) {
		return error('cpu_backend: invalid generation_config temperature=${gen_cfg.temperature}')
	}
	use_sampling := gen_cfg.temperature > 0.0
	mut top_p := f32(1.0)
	mut top_k := 0
	if use_sampling {
		raw_top_p := gen_cfg.top_p
		if math.is_nan(raw_top_p) || math.is_inf(raw_top_p, 0) {
			return error('cpu_backend: invalid generation_config top_p=${raw_top_p}')
		}
		if raw_top_p != f32(-1.0) && (raw_top_p <= 0.0 || raw_top_p > 1.0) {
			return error('cpu_backend: invalid generation_config top_p=${raw_top_p}')
		}
		top_p = if raw_top_p > 0.0 { raw_top_p } else { f32(1.0) }
		if gen_cfg.top_k > 0 {
			top_k = gen_cfg.top_k
		}
		if gen_cfg.repetition_penalty > 0.0 && gen_cfg.repetition_penalty != 1.0 {
			return error('cpu_backend: generation_config repetition_penalty=${gen_cfg.repetition_penalty} is unsupported by the CPU sampler')
		}
	}
	res := if use_sampling {
		model_ptr.generate_sampled_with_cfg(&tok, prompt, max_tokens, p_opt, gen_cfg.temperature, top_k, top_p, kv_env)!
	} else {
		model_ptr.generate_greedy_with_cfg(&tok, prompt, max_tokens, p_opt, kv_env)!
	}
	println(format_cpu_chat_summary(res, has_p))
	println('RESPONSE: ${res.text}')
}

fn ensure_f32_copy(mut dst []f32, src []f32) {
	if dst.len != src.len {
		dst = []f32{len: src.len}
	}
	for i, v in src {
		dst[i] = v
	}
}
