module model

import loader
import math
import time
import weight_reader

#flag -I @VMODROOT/kernels/include
#flag @VMODROOT/kernels/cpu/es_cpu_kernels.c
#include <es_cpu_kernels.h>

fn C.es_cpu_bf16_gemv(w &u16, x &f32, out &f32, out_d i32, in_d i32)
fn C.es_cpu_bf16_argmax(w &u16, x &f32, out_d i32, in_d i32) i32
fn C.es_cpu_fast_invsqrt_f32(x f32) f32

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
}

@[inline]
fn cpu_bf16_to_f32(v u16) f32 {
	return math.f32_from_bits(u32(v) << 16)
}

fn cpu_bf16_matvec(w []u16, x []f32, out_d int, in_d int) []f32 {
	mut out := []f32{len: out_d}
	C.es_cpu_bf16_gemv(w.data, x.data, out.data, i32(out_d), i32(in_d))
	return out
}

fn cpu_bf16_argmax(w []u16, x []f32, out_d int, in_d int) int {
	return int(C.es_cpu_bf16_argmax(w.data, x.data, i32(out_d), i32(in_d)))
}

@[inline]
fn cpu_silu(x f32) f32 {
	return x / (f32(1.0) + f32(math.exp(-f64(x))))
}

@[inline]
fn cpu_sigmoid(x f32) f32 {
	return f32(1.0) / (f32(1.0) + f32(math.exp(-f64(x))))
}

@[inline]
fn cpu_softplus(x f32) f32 {
	xf := f64(x)
	if xf <= 0.0 {
		return f32(math.log1p(math.exp(xf)))
	}
	return f32(xf + math.log1p(math.exp(-xf)))
}

@[inline]
pub fn cpu_fast_invsqrt(x f32) f32 {
	return C.es_cpu_fast_invsqrt_f32(x)
}

fn cpu_rms_norm_1plus(x []f32, w []f32, eps f32) []f32 {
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

fn cpu_rms_norm_1plus_inplace(mut x []f32, off int, dim int, w []f32, eps f32) {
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
	cfg := loader.load_model_config(model_dir)!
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

fn new_cpu_qwen35_state(m &CpuQwen35Model, max_seq int) CpuQwen35State {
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
	return CpuQwen35State{
		conv_state: conv_state
		ssm_state:  ssm_state
		k_cache:    k_cache
		v_cache:    v_cache
		max_seq:    max_seq
	}
}

fn (m &CpuQwen35Model) forward_token(tok_id int, pos int, mut st CpuQwen35State, patch ?&EphemeralWeightPatch, compute_logits bool) int {
	h := m.hidden_size
	q_dim := m.num_q_heads * m.head_dim
	kv_dim := m.num_kv_heads * m.head_dim
	head_group := m.num_q_heads / m.num_kv_heads
	half_rot := m.rotary_dim / 2
	gdn_qk_dim := m.gdn_num_k_heads * m.gdn_k_head_dim
	gdn_v_dim := m.gdn_num_v_heads * m.gdn_v_head_dim
	gdn_qkv_dim := 2 * gdn_qk_dim + gdn_v_dim
	mut x := []f32{len: h}
	emb_off := i64(tok_id) * i64(h)
	for i in 0 .. h {
		x[i] = cpu_bf16_to_f32(m.embed_tokens[int(emb_off) + i])
	}

	for l in 0 .. m.num_layers {
		lw := m.layers[l]
		h_norm := cpu_rms_norm_1plus(x, lw.in_norm, m.eps)

		if lw.is_full_attn {
			q_gate := cpu_bf16_matvec(lw.q_proj, h_norm, q_dim * 2, h)
			mut k := cpu_bf16_matvec(lw.k_proj, h_norm, kv_dim, h)
			v := cpu_bf16_matvec(lw.v_proj, h_norm, kv_dim, h)

			mut q := []f32{len: q_dim}
			mut gate := []f32{len: q_dim}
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
			mut o := []f32{len: q_dim}
			scale := f32(1.0 / math.sqrt(f64(m.head_dim)))
			seq_len := pos + 1
			mut scores := []f32{len: seq_len}
			for hd in 0 .. m.num_q_heads {
				kvh := hd / head_group
				q_off := hd * m.head_dim
				mut max_s := f32(-1e30)
				for t in 0 .. seq_len {
					k_off := t * kv_dim + kvh * m.head_dim
					mut dot := f32(0.0)
					for d in 0 .. m.head_dim {
						dot += q[q_off + d] * st.k_cache[l][k_off + d]
					}
					s := dot * scale
					scores[t] = s
					if s > max_s {
						max_s = s
					}
				}
				mut sum_e := f32(0.0)
				for t in 0 .. seq_len {
					e := f32(math.exp(f64(scores[t] - max_s)))
					scores[t] = e
					sum_e += e
				}
				inv_s := f32(1.0) / sum_e
				for t in 0 .. seq_len {
					p := scores[t] * inv_s
					v_off := t * kv_dim + kvh * m.head_dim
					for d in 0 .. m.head_dim {
						o[q_off + d] += p * st.v_cache[l][v_off + d]
					}
				}
				for d in 0 .. m.head_dim {
					o[q_off + d] *= cpu_sigmoid(gate[q_off + d])
				}
			}
			attn_out := cpu_bf16_matvec(lw.o_proj, o, h, q_dim)
			for i in 0 .. h {
				x[i] += attn_out[i]
			}
		} else {
			qkv := cpu_bf16_matvec(lw.in_proj_qkv, h_norm, gdn_qkv_dim, h)
			z := cpu_bf16_matvec(lw.in_proj_z, h_norm, gdn_v_dim, h)
			a := cpu_bf16_matvec(lw.in_proj_a, h_norm, m.gdn_num_v_heads, h)
			b := cpu_bf16_matvec(lw.in_proj_b, h_norm, m.gdn_num_v_heads, h)
			mut conv_out := []f32{len: gdn_qkv_dim}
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
			mut o := []f32{len: gdn_v_dim}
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
				mut qh := []f32{len: m.gdn_k_head_dim}
				mut kh := []f32{len: m.gdn_k_head_dim}
				for d in 0 .. m.gdn_k_head_dim {
					qh[d] = conv_out[q_off + d] * q_inv
					kh[d] = conv_out[k_off + d] * k_inv
				}
				g := f32(math.exp(-math.exp(f64(lw.a_log[hd])) * f64(cpu_softplus(a[hd] + lw.dt_bias[hd]))))
				beta := cpu_sigmoid(b[hd])
				s_off := hd * m.gdn_k_head_dim * m.gdn_v_head_dim
				mut pred := []f32{len: m.gdn_v_head_dim}
				for ki in 0 .. m.gdn_k_head_dim {
					row_off := s_off + ki * m.gdn_v_head_dim
					kk := kh[ki]
					for vi in 0 .. m.gdn_v_head_dim {
						sv := st.ssm_state[l][row_off + vi] * g
						st.ssm_state[l][row_off + vi] = sv
						pred[vi] += sv * kk
					}
				}
				mut delta := []f32{len: m.gdn_v_head_dim}
				for vi in 0 .. m.gdn_v_head_dim {
					delta[vi] = beta * (conv_out[v_off + vi] - pred[vi])
				}
				mut oh := []f32{len: m.gdn_v_head_dim}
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
					o[z_off + vi] = oh[vi] * o_inv * lw.gdn_norm[vi] * cpu_silu(z[z_off + vi])
				}
			}
			attn_out := cpu_bf16_matvec(lw.out_proj, o, h, gdn_v_dim)
			for i in 0 .. h {
				x[i] += attn_out[i]
			}
		}

		// SwiGLU MLP with live per-call ephemeral weight patching (base weights strictly immutable)
		m_norm := cpu_rms_norm_1plus(x, lw.post_norm, m.eps)
		g_vec := cpu_bf16_matvec(lw.gate_proj, m_norm, m.inter_size, h)
		u_vec := cpu_bf16_matvec(lw.up_proj, m_norm, m.inter_size, h)
		mut act := []f32{len: m.inter_size}
		for j in 0 .. m.inter_size {
			act[j] = cpu_silu(g_vec[j]) * u_vec[j]
		}
		if p := patch {
			if p.has_layer(l) {
				lp := p.layers[l] or { EphemeralLayerPatch{} }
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

	if !compute_logits {
		return -1
	}
	x_final := cpu_rms_norm_1plus(x, m.final_norm, m.eps)
	return cpu_bf16_argmax(m.lm_head, x_final, m.vocab_size, h)
}

pub struct CpuGenResult {
pub:
	tokens  []int
	text    string
	hit_eos bool
	ms      i64
}

fn (m &CpuQwen35Model) generate_greedy(tok &BPETokenizer, prompt string, max_tokens int, patch ?&EphemeralWeightPatch) CpuGenResult {
	sw := time.new_stopwatch()
	prompt_ids := tok.encode(prompt)
	max_seq := prompt_ids.len + max_tokens + 4
	mut st := new_cpu_qwen35_state(m, max_seq)
	mut next_tok := 0
	for i, tid in prompt_ids {
		is_last := (i == prompt_ids.len - 1)
		res := m.forward_token(tid, i, mut st, patch, is_last)
		if is_last {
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
		next_tok = m.forward_token(next_tok, pos, mut st, patch, true)
	}
	return CpuGenResult{
		tokens:  gen
		text:    tok.decode(gen)
		hit_eos: hit_eos
		ms:      sw.elapsed().milliseconds()
	}
}

pub fn run_cpu_chat(model_dir string, plain_weights string, user_prompt string, max_tokens int, patch_path string) ! {
	tok := load_bpe_tokenizer(model_dir)!
	m := load_cpu_qwen35_model('qwen35-cpu', model_dir, plain_weights)!
	mut patch_val := EphemeralWeightPatch{}
	mut has_p := false
	if patch_path.len > 0 {
		patch_val = load_ephemeral_weight_patch_json(patch_path, '')!
		has_p = true
	}
	prompt := '<|im_start|>user\n${user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
	p_opt := if has_p { ?&EphemeralWeightPatch(&patch_val) } else { ?&EphemeralWeightPatch(none) }
	res := m.generate_greedy(&tok, prompt, max_tokens, p_opt)
	tps := if res.ms > 0 { f64(res.tokens.len) * 1000.0 / f64(res.ms) } else { 0.0 }
	println('ENGINE_SYNTHESIS_CPU_CHAT tokens=${res.tokens.len} hit_eos=${res.hit_eos} ms=${res.ms} tok_s=${tps:.2f} patched=${has_p}')
	println('RESPONSE: ${res.text}')
}
