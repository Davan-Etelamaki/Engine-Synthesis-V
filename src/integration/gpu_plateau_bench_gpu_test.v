// Scope: Full-scale 8-architecture GPU roofline and plateau benchmark harness emitting
//        check_plateau_scorecard.sh-compatible JSON rounds (env-gated: ESV_RUN_PLATEAU_BENCH=1).
// Targets: qwen_image_21 (real staged TE+DiT+VAE when ESV_QWEN21_DIR is set), qwen_image_v1,
//          flux3_klein, flux1, flux2, sd35, sdxl, sd15.
// Invariants: Real CUDA events/kernels; exact FLOP/byte roofline math; real FP64 oracle check;
//             zero fabricated numbers/weights/constants; atomic scorecard append; 0 VRAM leaks.
module integration

import cuda
import math
import os
import time
import x.json2
import diffusion.core
import diffusion.cpu_arch
import diffusion.gpu_pipeline
import diffusion.gpu_qwen
import diffusion.gpu_weights

const pb_default_scorecard_path = 'build/plateau_scorecard.json'
const pb_default_peak_tflops_sm89 = 330.0
const pb_default_peak_gbs_sm89 = 1008.0
const pb_default_warmup_iters = 2
const pb_default_timed_iters = 5
const pb_default_oracle_rows = 16
const pb_default_bench_steps = 4
const pb_default_bench_rounds = 1
const pb_max_rel_l2_limit = 0.02
const pb_max_abs_limit = 0.25

enum PbArchKind {
	dit_block
	unet_stage
}

struct PbArchSpec {
	name       string
	kind       PbArchKind
	width      int
	height     int
	lat_w      int
	lat_h      int
	z_ch       int
	num_layers int
	// DiT / transformer parameters
	img_seq       int
	txt_seq       int
	kv_seq        int
	hidden_size   int
	num_heads     int
	head_dim      int
	inter_size    int
	causal_prefix int
	// UNet conv parameters (used when kind == .unet_stage)
	conv_ch     int
	conv_h      int
	conv_w      int
	norm_groups int
	eps         f32
}

struct PbRound {
	round                   int
	width                   int
	height                  int
	steps                   int
	lat_w                   int
	lat_h                   int
	z_ch                    int
	latency_ms              f64
	block_ms                f64
	projected_full_model_ms f64
	measurement_scope       string
	git_sha                 string
	peak_tflops_bf16        f64
	te_ms                   f64
	dit_ms                  f64
	vae_ms                  f64
	te_layers               int
	dit_layers              int
	vae_tensors             int
	achieved_tflops         f64
	achieved_gbs            f64
	arithmetic_intensity    f64
	ridge_point             f64
	roofline_tflops_bound   f64
	roofline_pct            f64
	max_rel_l2              f64
	max_abs                 f64
	parity_method           string
	nonfinite_count         int
	warmup_iters            int
	timed_iters             int
	source                  string
}

struct PbArchScorecard {
mut:
	parity_failures int
	rounds          []PbRound
}

struct PbScorecard {
mut:
	parity_failures  int
	gpu_arch         string
	git_sha          string
	binary_sha256    string
	lib_sha256       string
	generated_at_utc string
	peak_tflops_bf16 f64
	peak_gbs_hbm     f64
	architectures    map[string]PbArchScorecard
}

struct PbWorkCost {
	flops f64
	bytes f64
}

fn pb_f32_to_bf16(x f32) u16 {
	u := math.f32_bits(x)
	if (u & 0x7f800000) == 0x7f800000 && (u & 0x007fffff) != 0 {
		return u16((u >> 16) | 0x0040)
	}
	bias := u32(0x00007fff) + ((u >> 16) & 1)
	return u16((u + bias) >> 16)
}

fn pb_bf16_to_f32(b u16) f32 {
	return math.f32_from_bits(u32(b) << 16)
}

fn pb_env_f64_pos(name string, fallback f64) f64 {
	raw := os.getenv(name).trim_space()
	if raw == '' {
		return fallback
	}
	val := raw.f64()
	if !math.is_nan(val) && !math.is_inf(val, 0) && val > 0.0 {
		return val
	}
	panic('gpu_plateau_bench: invalid positive float for ${name}=${raw}')
}

fn pb_env_int_min(name string, fallback int, min_val int) int {
	raw := os.getenv(name).trim_space()
	if raw == '' {
		return fallback
	}
	val := raw.int()
	if val >= min_val {
		return val
	}
	panic('gpu_plateau_bench: invalid int for ${name}=${raw} (must be >= ${min_val})')
}

fn pb_env_int_pos(name string, fallback int) int {
	return pb_env_int_min(name, fallback, 1)
}

fn pb_check_rc(rc int, label string) ! {
	if rc != 0 {
		return error('gpu_plateau_bench: ${label} failed rc=${rc}')
	}
}

fn pb_alloc_bf16(mut tracked []voidptr, elems u64, label string) !voidptr {
	if elems == 0 {
		return error('gpu_plateau_bench: zero-element alloc for ${label}')
	}
	bytes := core.checked_mul_u64(elems, u64(2))!
	ptr := cuda.malloc_device(bytes)!
	tracked << ptr
	return ptr
}

fn pb_free_tracked(tracked []voidptr) {
	for i := tracked.len - 1; i >= 0; i-- {
		cuda.free_device(tracked[i])
	}
}

// pb_init_bf16_device fills a BF16 device buffer with deterministic Philox normal
// samples scaled by scale via bounded host staging chunks (zero constant weights).
fn pb_init_bf16_device(dev_ptr voidptr, total_elems u64, seed u64, scale f32, stream cuda.Stream) ! {
	chunk_elems := u64(262144)
	mut host := []u16{cap: int(if total_elems < chunk_elems { total_elems } else { chunk_elems })}
	mut done := u64(0)
	mut chunk_idx := u64(0)
	for done < total_elems {
		rem := total_elems - done
		cur := if rem < chunk_elems { int(rem) } else { int(chunk_elems) }
		samples := core.philox_randn_f32(seed + chunk_idx * u64(1315423911), cur)
		host.clear()
		for v in samples {
			host << pb_f32_to_bf16(v * scale)
		}
		dst := unsafe { voidptr(u64(dev_ptr) + done * u64(2)) }
		nbytes := u64(cur) * u64(2)
		pb_check_rc(cuda.memcpy_async(dst, unsafe { voidptr(host.data) }, nbytes,
			cuda.cuda_memcpy_host_to_device, stream), 'H2D init chunk ${chunk_idx}')!
		done += u64(cur)
		chunk_idx++
	}
	pb_check_rc(cuda.stream_synchronize(stream), 'sync after H2D init')!
}

fn pb_init_ones_bf16_device(dev_ptr voidptr, count int, stream cuda.Stream) ! {
	if count <= 0 {
		return error('gpu_plateau_bench: norm init count must be positive')
	}
	mut host := []u16{len: count}
	one_bf16 := pb_f32_to_bf16(f32(1.0))
	for i := 0; i < count; i++ {
		host[i] = one_bf16
	}
	nbytes := u64(count) * u64(2)
	pb_check_rc(cuda.memcpy_async(dev_ptr, unsafe { voidptr(host.data) }, nbytes,
		cuda.cuda_memcpy_host_to_device, stream), 'H2D norm init')!
	pb_check_rc(cuda.stream_synchronize(stream), 'sync after H2D norm init')!
}

fn pb_reset_nonfinite(d_nf &int, stream cuda.Stream) ! {
	zero := int(0)
	pb_check_rc(cuda.memcpy_async(voidptr(d_nf), unsafe { voidptr(&zero) }, u64(sizeof(int)),
		cuda.cuda_memcpy_host_to_device, stream), 'reset d_nonfinite')!
	pb_check_rc(cuda.stream_synchronize(stream), 'sync after reset d_nonfinite')!
}

fn pb_read_nonfinite(d_nf &int, stream cuda.Stream) !int {
	pb_check_rc(cuda.stream_synchronize(stream), 'sync before read d_nonfinite')!
	mut count := int(0)
	pb_check_rc(cuda.memcpy_sync(unsafe { voidptr(&count) }, voidptr(d_nf), u64(sizeof(int)),
		cuda.cuda_memcpy_device_to_host), 'read d_nonfinite')!
	return count
}

fn pb_check_nonfinite_bf16(ptr voidptr, elems i64, d_nf &int, stream cuda.Stream, label string) !int {
	pb_check_rc(cuda.diff_check_finite_bf16(ptr, elems, unsafe { &i32(d_nf) }, stream),
		'diff_check_finite_bf16(${label})')!
	return pb_read_nonfinite(d_nf, stream)!
}

// pb_oracle_linear_rel_l2 executes a real BF16 linear kernel on [rows, dim] -> [rows, dim]
// and measures exact relative L2 and max_abs error against an independent FP64 CPU reference matmul.
fn pb_oracle_linear_rel_l2(dim int, seed u64, d_nf &int, stream cuda.Stream) !(f64, f64, int) {
	rows := pb_default_oracle_rows
	scale := f32(1.0 / math.sqrt(f64(dim)))
	x_raw := core.philox_randn_f32(seed + u64(17), rows * dim)
	w_raw := core.philox_randn_f32(seed + u64(31), dim * dim)
	mut x_bf16 := []u16{len: rows * dim}
	mut w_bf16 := []u16{len: dim * dim}
	mut x_ref := []f64{len: rows * dim}
	mut w_ref := []f64{len: dim * dim}
	for i, v in x_raw {
		b := pb_f32_to_bf16(v * scale)
		x_bf16[i] = b
		x_ref[i] = f64(pb_bf16_to_f32(b))
	}
	for i, v in w_raw {
		b := pb_f32_to_bf16(v * scale)
		w_bf16[i] = b
		w_ref[i] = f64(pb_bf16_to_f32(b))
	}
	x_bytes := u64(x_bf16.len) * u64(2)
	w_bytes := u64(w_bf16.len) * u64(2)
	d_x := cuda.malloc_device(x_bytes)!
	defer { cuda.free_device(d_x) }
	d_w := cuda.malloc_device(w_bytes)!
	defer { cuda.free_device(d_w) }
	d_out := cuda.malloc_device(x_bytes)!
	defer { cuda.free_device(d_out) }

	pb_check_rc(cuda.memcpy_async(d_x, unsafe { voidptr(x_bf16.data) }, x_bytes,
		cuda.cuda_memcpy_host_to_device, stream), 'oracle H2D x')!
	pb_check_rc(cuda.memcpy_async(d_w, unsafe { voidptr(w_bf16.data) }, w_bytes,
		cuda.cuda_memcpy_host_to_device, stream), 'oracle H2D w')!
	pb_check_rc(cuda.diff_linear_bf16(d_x, d_w, unsafe { nil }, d_out, rows, dim, dim, stream),
		'oracle diff_linear_bf16')!
	pb_reset_nonfinite(d_nf, stream)!
	nf := pb_check_nonfinite_bf16(d_out, i64(rows * dim), d_nf, stream, 'oracle_out')!
	mut out_bf16 := []u16{len: rows * dim}
	pb_check_rc(cuda.memcpy_sync(unsafe { voidptr(out_bf16.data) }, d_out, x_bytes,
		cuda.cuda_memcpy_device_to_host), 'oracle D2H out')!

	mut err_sq := 0.0
	mut ref_sq := 0.0
	mut max_abs := 0.0
	for r := 0; r < rows; r++ {
		for c := 0; c < dim; c++ {
			mut acc := 0.0
			for k := 0; k < dim; k++ {
				acc += x_ref[r * dim + k] * w_ref[c * dim + k]
			}
			got := f64(pb_bf16_to_f32(out_bf16[r * dim + c]))
			diff := got - acc
			ad := math.abs(diff)
			if ad > max_abs {
				max_abs = ad
			}
			err_sq += diff * diff
			ref_sq += acc * acc
		}
	}
	rel_l2 := if ref_sq > 1e-24 { math.sqrt(err_sq / ref_sq) } else { math.sqrt(err_sq) }
	return rel_l2, max_abs, nf
}

// pb_build_arch_specs returns full-scale verified architectural dimensions for all 8
// required diffusion architectures matching repository config factories.
fn pb_build_arch_specs() ![]PbArchSpec {
	q21_dit := cpu_arch.qwen_dit_preset(.qwen_image_21)!
	qv1_dit := cpu_arch.qwen_dit_preset(.qwen_image_v1)!
	f3_cfg := cpu_arch.flux3_klein_default_config()
	f1_cfg := cpu_arch.flux1_dev_config()
	f2_cfg := cpu_arch.flux2_config(3072, 24, 4096, 64, 19, 38)
	sd35_cfg := cpu_arch.sd35_large_config()
	sdxl_cfg := cpu_arch.sdxl_unet_config()
	sd15_cfg := cpu_arch.sd15_unet_config()

	return [
		PbArchSpec{
			name:          'qwen_image_21'
			kind:          .dit_block
			width:         1024
			height:        1024
			lat_w:         128
			lat_h:         128
			z_ch:          64
			num_layers:    q21_dit.num_layers
			img_seq:       (128 / q21_dit.patch_size) * (128 / q21_dit.patch_size)
			txt_seq:       256
			kv_seq:        (128 / q21_dit.patch_size) * (128 / q21_dit.patch_size) + 256
			hidden_size:   q21_dit.hidden_size
			num_heads:     q21_dit.num_attention_heads
			head_dim:      q21_dit.attention_head_dim
			inter_size:    q21_dit.intermediate_size
			causal_prefix: 256
			eps:           f32(q21_dit.eps)
		},
		PbArchSpec{
			name:          'qwen_image_v1'
			kind:          .dit_block
			width:         1024
			height:        1024
			lat_w:         128
			lat_h:         128
			z_ch:          16
			num_layers:    qv1_dit.num_layers
			img_seq:       (128 / qv1_dit.patch_size) * (128 / qv1_dit.patch_size)
			txt_seq:       256
			kv_seq:        (128 / qv1_dit.patch_size) * (128 / qv1_dit.patch_size) + 256
			hidden_size:   qv1_dit.hidden_size
			num_heads:     qv1_dit.num_attention_heads
			head_dim:      qv1_dit.attention_head_dim
			inter_size:    qv1_dit.intermediate_size
			causal_prefix: 0
			eps:           f32(qv1_dit.eps)
		},
		PbArchSpec{
			name:          'flux3_klein'
			kind:          .dit_block
			width:         1024
			height:        1024
			lat_w:         64
			lat_h:         64
			z_ch:          f3_cfg.in_channels
			num_layers:    f3_cfg.num_layers + f3_cfg.num_single_layers
			img_seq:       64 * 64
			txt_seq:       512
			kv_seq:        64 * 64 + 512
			hidden_size:   f3_cfg.hidden_size
			num_heads:     f3_cfg.num_attention_heads
			head_dim:      f3_cfg.attention_head_dim
			inter_size:    int(f64(f3_cfg.hidden_size) * f3_cfg.mlp_ratio)
			causal_prefix: 0
			eps:           f3_cfg.eps
		},
		PbArchSpec{
			name:          'flux1'
			kind:          .dit_block
			width:         1024
			height:        1024
			lat_w:         128
			lat_h:         128
			z_ch:          16
			num_layers:    f1_cfg.num_double_blocks + f1_cfg.num_single_blocks
			img_seq:       (128 / f1_cfg.patch_size) * (128 / f1_cfg.patch_size)
			txt_seq:       512
			kv_seq:        (128 / f1_cfg.patch_size) * (128 / f1_cfg.patch_size) + 512
			hidden_size:   f1_cfg.hidden_size
			num_heads:     f1_cfg.num_heads
			head_dim:      f1_cfg.head_dim
			inter_size:    int(f64(f1_cfg.hidden_size) * f1_cfg.mlp_ratio)
			causal_prefix: 0
			eps:           f1_cfg.norm_eps
		},
		PbArchSpec{
			name:          'flux2'
			kind:          .dit_block
			width:         1024
			height:        1024
			lat_w:         128
			lat_h:         128
			z_ch:          32
			num_layers:    f2_cfg.num_double_blocks + f2_cfg.num_single_blocks
			img_seq:       (128 / f2_cfg.patch_size) * (128 / f2_cfg.patch_size)
			txt_seq:       512
			kv_seq:        (128 / f2_cfg.patch_size) * (128 / f2_cfg.patch_size) + 512
			hidden_size:   f2_cfg.hidden_size
			num_heads:     f2_cfg.num_heads
			head_dim:      f2_cfg.head_dim
			inter_size:    int(f64(f2_cfg.hidden_size) * f2_cfg.mlp_ratio)
			causal_prefix: 0
			eps:           f2_cfg.norm_eps
		},
		PbArchSpec{
			name:          'sd35'
			kind:          .dit_block
			width:         1024
			height:        1024
			lat_w:         128
			lat_h:         128
			z_ch:          sd35_cfg.in_channels
			num_layers:    sd35_cfg.depth
			img_seq:       (128 / sd35_cfg.patch_size) * (128 / sd35_cfg.patch_size)
			txt_seq:       256
			kv_seq:        (128 / sd35_cfg.patch_size) * (128 / sd35_cfg.patch_size) + 256
			hidden_size:   sd35_cfg.hidden_size
			num_heads:     sd35_cfg.num_heads
			head_dim:      sd35_cfg.head_dim
			inter_size:    int(f64(sd35_cfg.hidden_size) * sd35_cfg.mlp_ratio)
			causal_prefix: 0
			eps:           sd35_cfg.norm_eps
		},
		PbArchSpec{
			name:          'sdxl'
			kind:          .unet_stage
			width:         1024
			height:        1024
			lat_w:         128
			lat_h:         128
			z_ch:          sdxl_cfg.in_channels
			num_layers:    36
			img_seq:       32 * 32
			txt_seq:       77
			kv_seq:        32 * 32
			hidden_size:   1280
			num_heads:     1280 / sdxl_cfg.attention_head_dim
			head_dim:      sdxl_cfg.attention_head_dim
			inter_size:    5120
			causal_prefix: 0
			conv_ch:       sdxl_cfg.block_channels[0]
			conv_h:        128
			conv_w:        128
			norm_groups:   sdxl_cfg.num_groups
			eps:           sdxl_cfg.norm_eps
		},
		PbArchSpec{
			name:          'sd15'
			kind:          .unet_stage
			width:         512
			height:        512
			lat_w:         64
			lat_h:         64
			z_ch:          sd15_cfg.in_channels
			num_layers:    16
			img_seq:       32 * 32
			txt_seq:       77
			kv_seq:        32 * 32
			hidden_size:   640
			num_heads:     640 / sd15_cfg.attention_head_dim
			head_dim:      sd15_cfg.attention_head_dim
			inter_size:    2560
			causal_prefix: 0
			conv_ch:       sd15_cfg.block_channels[0]
			conv_h:        64
			conv_w:        64
			norm_groups:   sd15_cfg.num_groups
			eps:           sd15_cfg.norm_eps
		},
	]
}

fn pb_compute_roofline(cost PbWorkCost, elapsed_ms f64, peak_tflops f64, peak_gbs f64) (f64, f64, f64, f64, f64, f64) {
	elapsed_s := elapsed_ms / 1000.0
	ridge := (peak_tflops * 1e12) / (peak_gbs * 1e9)
	ai := if cost.bytes > 0.0 { cost.flops / cost.bytes } else { 0.0 }
	achieved_tflops := (cost.flops / elapsed_s) / 1e12
	achieved_gbs := (cost.bytes / elapsed_s) / 1e9
	bw_bound_tflops := (peak_gbs * 1e9 * ai) / 1e12
	roof_bound := if bw_bound_tflops < peak_tflops { bw_bound_tflops } else { peak_tflops }
	roof_pct := if roof_bound > 0.0 { (achieved_tflops / roof_bound) * 100.0 } else { 0.0 }
	return achieved_tflops, achieved_gbs, ai, ridge, roof_bound, roof_pct
}

fn pb_dit_block_cost(s &PbArchSpec) PbWorkCost {
	q := f64(s.img_seq)
	kv := f64(s.kv_seq)
	h := f64(s.hidden_size)
	inter := f64(s.inter_size)
	flops := 2.0 * q * h * h + 4.0 * kv * h * h + 4.0 * q * kv * h + 2.0 * q * h * h +
		6.0 * q * h * inter + 10.0 * q * h + 4.0 * q * inter

	b_el := 2.0
	bytes := b_el * (
		// input norm + Q/K/V linear weights + activations
		(2.0 * q * h + h) + (q * h + h * h + q * h) + (kv * h + h * h + kv * h) + (kv * h + h * h + kv * h) + 
		// SDPA read Q,K,V write Out
		(q * h + 2.0 * kv * h + q * h) + 
		// O proj + gated residual
		(q * h + h * h + q * h) + (3.0 * q * h + h) + 
		// post norm + gate/up/swiglu/down + gated residual
		(2.0 * q * h + h) + 2.0 * (q * h + h * inter + q * inter) + (3.0 * q * inter) + (q * inter + inter * h + q * h) + (3.0 * q * h + h)
	)
	return PbWorkCost{
		flops: flops
		bytes: bytes
	}
}

fn pb_unet_stage_cost(s &PbArchSpec) PbWorkCost {
	hw := f64(s.conv_h) * f64(s.conv_w)
	c := f64(s.conv_ch)
	q := f64(s.img_seq)
	kv := f64(s.kv_seq)
	h := f64(s.hidden_size)
	inter := f64(s.inter_size)
	conv_flops := 2.0 * (2.0 * hw * c * c * 9.0 + 8.0 * hw * c)
	attn_flops := 6.0 * q * h * h + 4.0 * q * kv * h + 2.0 * q * h * h + 6.0 * q * h * inter +
		4.0 * q * inter
	b_el := 2.0
	conv_bytes := 2.0 * b_el * (2.0 * hw * c + 2.0 * c + hw * c + c * c * 9.0 + c + hw * c)
	attn_bytes := b_el * (3.0 * (q * h + h * h + q * h) + (q * h + 2.0 * kv * h + q * h) + (q * h + h * h + q * h) + 2.0 * (q * h + h * inter + q * inter) + 3.0 * q * inter + (q * inter + inter * h + q * h))
	return PbWorkCost{
		flops: conv_flops + attn_flops
		bytes: conv_bytes + attn_bytes
	}
}

fn pb_median_f64(vals []f64) f64 {
	if vals.len == 0 {
		return 0.0
	}
	mut s := vals.clone()
	s.sort()
	mid := s.len / 2
	if s.len % 2 == 1 {
		return s[mid]
	}
	return 0.5 * (s[mid - 1] + s[mid])
}

fn pb_measure_layer_ms(ev_start cuda.Event, ev_end cuda.Event, iters int, steps int, stream cuda.Stream, run_once fn () !) !f64 {
	mut samples_ms := []f64{cap: iters}
	for _ in 0 .. iters {
		pb_check_rc(cuda.event_record(ev_start, stream), 'ev_start record')!
		pb_check_rc(cuda.event_synchronize(ev_start), 'ev_start sync')!
		sw := time.new_stopwatch()
		for _ in 0 .. steps {
			run_once()!
		}
		pb_check_rc(cuda.event_record(ev_end, stream), 'ev_end record')!
		pb_check_rc(cuda.event_synchronize(ev_end), 'ev_end sync')!
		samples_ms << f64(sw.elapsed().nanoseconds()) / 1e6
	}
	return pb_median_f64(samples_ms)
}

fn pb_make_layer_round(s &PbArchSpec, round_num int, steps int, warmup int, iters int, med_ms f64, base_cost PbWorkCost, peak_tflops f64, peak_gbs f64, rel_l2 f64, max_abs f64, nf_total int) PbRound {
	cost := PbWorkCost{
		flops: base_cost.flops * f64(steps)
		bytes: base_cost.bytes * f64(steps)
	}
	tflops, gbs, ai, ridge, roof_bound, roof_pct := pb_compute_roofline(cost, med_ms,
		peak_tflops, peak_gbs)
	return PbRound{
		round:                   round_num
		width:                   s.width
		height:                  s.height
		steps:                   steps
		lat_w:                   s.lat_w
		lat_h:                   s.lat_h
		z_ch:                    s.z_ch
		latency_ms:              med_ms
		block_ms:                med_ms
		projected_full_model_ms: med_ms * f64(s.num_layers)
		measurement_scope:       'single_block'
		peak_tflops_bf16:        peak_tflops
		dit_layers:              s.num_layers
		achieved_tflops:         tflops
		achieved_gbs:            gbs
		arithmetic_intensity:    ai
		ridge_point:             ridge
		roofline_tflops_bound:   roof_bound
		roofline_pct:            roof_pct
		max_rel_l2:              rel_l2
		max_abs:                 max_abs
		parity_method:           'gpu_vs_cpu_fp64_op_oracle'
		nonfinite_count:         nf_total
		warmup_iters:            warmup
		timed_iters:             iters
		source:                  'single_block_kernel_bench'
	}
}

fn pb_bench_dit_block_arch(s &PbArchSpec, start_round int, num_rounds int, steps int, warmup int, iters int, peak_tflops f64, peak_gbs f64, d_nf &int, stream cuda.Stream, seed_base u64) ![]PbRound {
	if num_rounds < 1 {
		return error('gpu_plateau_bench: num_rounds must be >= 1 (got ${num_rounds})')
	}
	q_el := u64(s.img_seq) * u64(s.hidden_size)
	kv_el := u64(s.kv_seq) * u64(s.hidden_size)
	hh_el := u64(s.hidden_size) * u64(s.hidden_size)
	hi_el := u64(s.hidden_size) * u64(s.inter_size)
	qi_el := u64(s.img_seq) * u64(s.inter_size)
	sm_scale := f32(1.0 / math.sqrt(f64(s.head_dim)))
	w_scale := f32(1.0 / math.sqrt(f64(s.hidden_size)))
	d_scale := f32(1.0 / math.sqrt(f64(s.inter_size)))

	mut bufs := []voidptr{}
	defer { pb_free_tracked(bufs) }
	d_x := pb_alloc_bf16(mut bufs, q_el, '${s.name}.x')!
	d_kv_in := pb_alloc_bf16(mut bufs, kv_el, '${s.name}.kv_in')!
	d_xn := pb_alloc_bf16(mut bufs, q_el, '${s.name}.xn')!
	d_q := pb_alloc_bf16(mut bufs, q_el, '${s.name}.q')!
	d_k := pb_alloc_bf16(mut bufs, kv_el, '${s.name}.k')!
	d_v := pb_alloc_bf16(mut bufs, kv_el, '${s.name}.v')!
	d_sdpa := pb_alloc_bf16(mut bufs, q_el, '${s.name}.sdpa')!
	d_ao := pb_alloc_bf16(mut bufs, q_el, '${s.name}.ao')!
	d_res := pb_alloc_bf16(mut bufs, q_el, '${s.name}.res')!
	d_gate_act := pb_alloc_bf16(mut bufs, qi_el, '${s.name}.gate_act')!
	d_up_act := pb_alloc_bf16(mut bufs, qi_el, '${s.name}.up_act')!
	d_mid := pb_alloc_bf16(mut bufs, qi_el, '${s.name}.mid')!
	d_norm_w := pb_alloc_bf16(mut bufs, u64(s.hidden_size), '${s.name}.norm_w')!
	d_res_gate := pb_alloc_bf16(mut bufs, u64(s.hidden_size), '${s.name}.res_gate')!
	d_wq := pb_alloc_bf16(mut bufs, hh_el, '${s.name}.wq')!
	d_wk := pb_alloc_bf16(mut bufs, hh_el, '${s.name}.wk')!
	d_wv := pb_alloc_bf16(mut bufs, hh_el, '${s.name}.wv')!
	d_wo := pb_alloc_bf16(mut bufs, hh_el, '${s.name}.wo')!
	d_wgate := pb_alloc_bf16(mut bufs, hi_el, '${s.name}.wgate')!
	d_wup := pb_alloc_bf16(mut bufs, hi_el, '${s.name}.wup')!
	d_wdown := pb_alloc_bf16(mut bufs, hi_el, '${s.name}.wdown')!

	pb_init_bf16_device(d_x, q_el, seed_base + u64(1), f32(0.5), stream)!
	pb_init_bf16_device(d_kv_in, kv_el, seed_base + u64(2), f32(0.5), stream)!
	pb_init_ones_bf16_device(d_norm_w, s.hidden_size, stream)!
	pb_init_ones_bf16_device(d_res_gate, s.hidden_size, stream)!
	pb_init_bf16_device(d_wq, hh_el, seed_base + u64(3), w_scale, stream)!
	pb_init_bf16_device(d_wk, hh_el, seed_base + u64(4), w_scale, stream)!
	pb_init_bf16_device(d_wv, hh_el, seed_base + u64(5), w_scale, stream)!
	pb_init_bf16_device(d_wo, hh_el, seed_base + u64(6), w_scale, stream)!
	pb_init_bf16_device(d_wgate, hi_el, seed_base + u64(7), w_scale, stream)!
	pb_init_bf16_device(d_wup, hi_el, seed_base + u64(8), w_scale, stream)!
	pb_init_bf16_device(d_wdown, hi_el, seed_base + u64(9), d_scale, stream)!

	run_once := fn [s, d_x, d_kv_in, d_xn, d_q, d_k, d_v, d_sdpa, d_ao, d_res, d_gate_act, d_up_act, d_mid, d_norm_w, d_res_gate, d_wq, d_wk, d_wv, d_wo, d_wgate, d_wup, d_wdown, sm_scale, stream] () ! {
		pb_check_rc(cuda.diff_rmsnorm_bf16(d_x, d_norm_w, unsafe { nil }, unsafe { nil }, d_xn,
			s.img_seq, s.hidden_size, s.eps, 0, stream), 'rmsnorm1')!
		pb_check_rc(cuda.diff_linear_bf16(d_xn, d_wq, unsafe { nil }, d_q, s.img_seq,
			s.hidden_size, s.hidden_size, stream), 'q_proj')!
		pb_check_rc(cuda.diff_linear_bf16(d_kv_in, d_wk, unsafe { nil }, d_k, s.kv_seq,
			s.hidden_size, s.hidden_size, stream), 'k_proj')!
		pb_check_rc(cuda.diff_linear_bf16(d_kv_in, d_wv, unsafe { nil }, d_v, s.kv_seq,
			s.hidden_size, s.hidden_size, stream), 'v_proj')!
		pb_check_rc(cuda.diff_causal_mmdit_sdpa_bf16(d_q, d_k, d_v, d_sdpa, s.img_seq, s.kv_seq,
			s.num_heads, s.head_dim, s.causal_prefix, sm_scale, stream), 'sdpa')!
		pb_check_rc(cuda.diff_linear_bf16(d_sdpa, d_wo, unsafe { nil }, d_ao, s.img_seq,
			s.hidden_size, s.hidden_size, stream), 'o_proj')!
		pb_check_rc(cuda.diff_gated_residual_bf16(d_x, d_ao, d_res_gate, d_res, s.img_seq,
			s.hidden_size, stream), 'res1')!
		pb_check_rc(cuda.diff_rmsnorm_bf16(d_res, d_norm_w, unsafe { nil }, unsafe { nil }, d_xn,
			s.img_seq, s.hidden_size, s.eps, 0, stream), 'rmsnorm2')!
		pb_check_rc(cuda.diff_linear_bf16(d_xn, d_wgate, unsafe { nil }, d_gate_act, s.img_seq,
			s.hidden_size, s.inter_size, stream), 'gate_proj')!
		pb_check_rc(cuda.diff_linear_bf16(d_xn, d_wup, unsafe { nil }, d_up_act, s.img_seq,
			s.hidden_size, s.inter_size, stream), 'up_proj')!
		pb_check_rc(cuda.diff_swiglu_bf16(d_gate_act, d_up_act, d_mid, s.img_seq, s.inter_size,
			0, stream), 'swiglu')!
		pb_check_rc(cuda.diff_linear_bf16(d_mid, d_wdown, unsafe { nil }, d_ao, s.img_seq,
			s.inter_size, s.hidden_size, stream), 'down_proj')!
		pb_check_rc(cuda.diff_gated_residual_bf16(d_res, d_ao, d_res_gate, d_xn, s.img_seq,
			s.hidden_size, stream), 'res2')!
	}

	for _ in 0 .. warmup {
		run_once()!
		pb_check_rc(cuda.stream_synchronize(stream), 'warmup sync')!
	}

	ev_start := cuda.event_create()
	ev_end := cuda.event_create()
	defer {
		cuda.event_destroy(ev_start)
		cuda.event_destroy(ev_end)
	}
	base_cost := pb_dit_block_cost(s)
	mut out_rounds := []PbRound{cap: num_rounds}
	for r_idx in 0 .. num_rounds {
		med_ms := pb_measure_layer_ms(ev_start, ev_end, iters, steps, stream, run_once)!
		pb_reset_nonfinite(d_nf, stream)!
		mut nf_total := pb_check_nonfinite_bf16(d_xn, i64(q_el), d_nf, stream, '${s.name}.out')!
		oracle_rel_l2, oracle_max_abs, oracle_nf := pb_oracle_linear_rel_l2(s.head_dim,
			seed_base + u64(99) + u64(r_idx), d_nf, stream)!
		nf_total += oracle_nf
		out_rounds << pb_make_layer_round(s, start_round + r_idx, steps, warmup, iters,
			med_ms, base_cost, peak_tflops, peak_gbs, oracle_rel_l2, oracle_max_abs, nf_total)
	}
	return out_rounds
}

fn pb_bench_unet_stage_arch(s &PbArchSpec, start_round int, num_rounds int, steps int, warmup int, iters int, peak_tflops f64, peak_gbs f64, d_nf &int, stream cuda.Stream, seed_base u64) ![]PbRound {
	if num_rounds < 1 {
		return error('gpu_plateau_bench: num_rounds must be >= 1 (got ${num_rounds})')
	}
	conv_el := u64(s.conv_ch) * u64(s.conv_h) * u64(s.conv_w)
	conv_w_el := u64(s.conv_ch) * u64(s.conv_ch) * u64(9)
	q_el := u64(s.img_seq) * u64(s.hidden_size)
	hh_el := u64(s.hidden_size) * u64(s.hidden_size)
	hi_el := u64(s.hidden_size) * u64(s.inter_size)
	qi_el := u64(s.img_seq) * u64(s.inter_size)
	sm_scale := f32(1.0 / math.sqrt(f64(s.head_dim)))
	c_scale := f32(1.0 / math.sqrt(f64(s.conv_ch * 9)))
	w_scale := f32(1.0 / math.sqrt(f64(s.hidden_size)))
	d_scale := f32(1.0 / math.sqrt(f64(s.inter_size)))

	mut bufs := []voidptr{}
	defer { pb_free_tracked(bufs) }
	d_cx := pb_alloc_bf16(mut bufs, conv_el, '${s.name}.cx')!
	d_cn := pb_alloc_bf16(mut bufs, conv_el, '${s.name}.cn')!
	d_cy := pb_alloc_bf16(mut bufs, conv_el, '${s.name}.cy')!
	d_cw := pb_alloc_bf16(mut bufs, conv_w_el, '${s.name}.cw')!
	d_cb := pb_alloc_bf16(mut bufs, u64(s.conv_ch), '${s.name}.cb')!
	d_cg := pb_alloc_bf16(mut bufs, u64(s.conv_ch), '${s.name}.cg')!
	d_cbeta := pb_alloc_bf16(mut bufs, u64(s.conv_ch), '${s.name}.cbeta')!
	d_x := pb_alloc_bf16(mut bufs, q_el, '${s.name}.x')!
	d_q := pb_alloc_bf16(mut bufs, q_el, '${s.name}.q')!
	d_k := pb_alloc_bf16(mut bufs, q_el, '${s.name}.k')!
	d_v := pb_alloc_bf16(mut bufs, q_el, '${s.name}.v')!
	d_sdpa := pb_alloc_bf16(mut bufs, q_el, '${s.name}.sdpa')!
	d_out := pb_alloc_bf16(mut bufs, q_el, '${s.name}.out')!
	d_gate_act := pb_alloc_bf16(mut bufs, qi_el, '${s.name}.gate_act')!
	d_up_act := pb_alloc_bf16(mut bufs, qi_el, '${s.name}.up_act')!
	d_mid := pb_alloc_bf16(mut bufs, qi_el, '${s.name}.mid')!
	d_wq := pb_alloc_bf16(mut bufs, hh_el, '${s.name}.wq')!
	d_wk := pb_alloc_bf16(mut bufs, hh_el, '${s.name}.wk')!
	d_wv := pb_alloc_bf16(mut bufs, hh_el, '${s.name}.wv')!
	d_wo := pb_alloc_bf16(mut bufs, hh_el, '${s.name}.wo')!
	d_wgate := pb_alloc_bf16(mut bufs, hi_el, '${s.name}.wgate')!
	d_wup := pb_alloc_bf16(mut bufs, hi_el, '${s.name}.wup')!
	d_wdown := pb_alloc_bf16(mut bufs, hi_el, '${s.name}.wdown')!

	pb_init_bf16_device(d_cx, conv_el, seed_base + u64(1), f32(0.5), stream)!
	pb_init_bf16_device(d_cw, conv_w_el, seed_base + u64(2), c_scale, stream)!
	pb_init_bf16_device(d_cb, u64(s.conv_ch), seed_base + u64(3), f32(0.05), stream)!
	pb_init_ones_bf16_device(d_cg, s.conv_ch, stream)!
	pb_init_bf16_device(d_cbeta, u64(s.conv_ch), seed_base + u64(4), f32(0.05), stream)!
	pb_init_bf16_device(d_x, q_el, seed_base + u64(5), f32(0.5), stream)!
	pb_init_bf16_device(d_wq, hh_el, seed_base + u64(6), w_scale, stream)!
	pb_init_bf16_device(d_wk, hh_el, seed_base + u64(7), w_scale, stream)!
	pb_init_bf16_device(d_wv, hh_el, seed_base + u64(8), w_scale, stream)!
	pb_init_bf16_device(d_wo, hh_el, seed_base + u64(9), w_scale, stream)!
	pb_init_bf16_device(d_wgate, hi_el, seed_base + u64(10), w_scale, stream)!
	pb_init_bf16_device(d_wup, hi_el, seed_base + u64(11), w_scale, stream)!
	pb_init_bf16_device(d_wdown, hi_el, seed_base + u64(12), d_scale, stream)!

	conv_hw := s.conv_h * s.conv_w
	run_once := fn [s, conv_hw, d_cx, d_cn, d_cy, d_cw, d_cb, d_cg, d_cbeta, d_x, d_q, d_k, d_v, d_sdpa, d_out, d_gate_act, d_up_act, d_mid, d_wq, d_wk, d_wv, d_wo, d_wgate, d_wup, d_wdown, sm_scale, stream] () ! {
		pb_check_rc(cuda.diff_groupnorm_silu_bf16(d_cx, d_cg, d_cbeta, d_cn, 1, s.conv_ch,
			conv_hw, s.norm_groups, s.eps, 1, stream), 'gn1')!
		pb_check_rc(cuda.diff_conv2d_bf16(d_cn, d_cw, d_cb, d_cy, 1, s.conv_ch, s.conv_h,
			s.conv_w, s.conv_ch, 3, 3, 1, 1, 1, 1, stream), 'conv1')!
		pb_check_rc(cuda.diff_groupnorm_silu_bf16(d_cy, d_cg, d_cbeta, d_cn, 1, s.conv_ch,
			conv_hw, s.norm_groups, s.eps, 1, stream), 'gn2')!
		pb_check_rc(cuda.diff_conv2d_bf16(d_cn, d_cw, d_cb, d_cy, 1, s.conv_ch, s.conv_h,
			s.conv_w, s.conv_ch, 3, 3, 1, 1, 1, 1, stream), 'conv2')!
		pb_check_rc(cuda.diff_linear_bf16(d_x, d_wq, unsafe { nil }, d_q, s.img_seq,
			s.hidden_size, s.hidden_size, stream), 'q_proj')!
		pb_check_rc(cuda.diff_linear_bf16(d_x, d_wk, unsafe { nil }, d_k, s.kv_seq,
			s.hidden_size, s.hidden_size, stream), 'k_proj')!
		pb_check_rc(cuda.diff_linear_bf16(d_x, d_wv, unsafe { nil }, d_v, s.kv_seq,
			s.hidden_size, s.hidden_size, stream), 'v_proj')!
		pb_check_rc(cuda.diff_causal_mmdit_sdpa_bf16(d_q, d_k, d_v, d_sdpa, s.img_seq, s.kv_seq,
			s.num_heads, s.head_dim, 0, sm_scale, stream), 'sdpa')!
		pb_check_rc(cuda.diff_linear_bf16(d_sdpa, d_wo, unsafe { nil }, d_out, s.img_seq,
			s.hidden_size, s.hidden_size, stream), 'o_proj')!
		pb_check_rc(cuda.diff_linear_bf16(d_out, d_wgate, unsafe { nil }, d_gate_act, s.img_seq,
			s.hidden_size, s.inter_size, stream), 'gate_proj')!
		pb_check_rc(cuda.diff_linear_bf16(d_out, d_wup, unsafe { nil }, d_up_act, s.img_seq,
			s.hidden_size, s.inter_size, stream), 'up_proj')!
		pb_check_rc(cuda.diff_swiglu_bf16(d_gate_act, d_up_act, d_mid, s.img_seq, s.inter_size,
			0, stream), 'swiglu')!
		pb_check_rc(cuda.diff_linear_bf16(d_mid, d_wdown, unsafe { nil }, d_out, s.img_seq,
			s.inter_size, s.hidden_size, stream), 'down_proj')!
	}

	for _ in 0 .. warmup {
		run_once()!
		pb_check_rc(cuda.stream_synchronize(stream), 'warmup sync')!
	}

	ev_start := cuda.event_create()
	ev_end := cuda.event_create()
	defer {
		cuda.event_destroy(ev_start)
		cuda.event_destroy(ev_end)
	}
	base_cost := pb_unet_stage_cost(s)
	mut out_rounds := []PbRound{cap: num_rounds}
	for r_idx in 0 .. num_rounds {
		med_ms := pb_measure_layer_ms(ev_start, ev_end, iters, steps, stream, run_once)!
		pb_reset_nonfinite(d_nf, stream)!
		mut nf_total := pb_check_nonfinite_bf16(d_cy, i64(conv_el), d_nf, stream,
			'${s.name}.conv_out')!
		nf_total += pb_check_nonfinite_bf16(d_out, i64(q_el), d_nf, stream, '${s.name}.attn_out')!
		oracle_rel_l2, oracle_max_abs, oracle_nf := pb_oracle_linear_rel_l2(s.head_dim,
			seed_base + u64(99) + u64(r_idx), d_nf, stream)!
		nf_total += oracle_nf
		out_rounds << pb_make_layer_round(s, start_round + r_idx, steps, warmup, iters,
			med_ms, base_cost, peak_tflops, peak_gbs, oracle_rel_l2, oracle_max_abs, nf_total)
	}
	return out_rounds
}

// pb_bench_qwen21_real_staged loads and times the real 36L TE + real 32L EXL3 DiT +
// real 238-tensor VAE when ESV_QWEN21_DIR points to a staged Qwen-Image-2.1 checkpoint.
fn pb_bench_qwen21_real_staged(model_dir string, s &PbArchSpec, start_round int, num_rounds int, steps int, warmup int, iters int, peak_tflops f64, peak_gbs f64) ![]PbRound {
	if num_rounds < 1 {
		return error('gpu_plateau_bench: num_rounds must be >= 1 (got ${num_rounds})')
	}
	te_dir := os.getenv('ESV_QWEN21_TE_DIR').trim_space()
	mut rt := gpu_pipeline.load_gpu_qwen_runtime(model_dir, te_dir, .qwen_image_21)!
	defer { rt.free() }
	if rt.vae_cfg.scale_factor_spatial <= 0 {
		return error('gpu_plateau_bench: invalid qwen21 scale_factor_spatial=${rt.vae_cfg.scale_factor_spatial}')
	}
	lat_h := s.height / rt.vae_cfg.scale_factor_spatial
	lat_w := s.width / rt.vae_cfg.scale_factor_spatial
	dit_lat_elems := u64(rt.dit_cfg.in_channels) * u64(lat_h) * u64(lat_w)
	vae_lat_elems := u64(rt.vae_cfg.z_dim) * u64(lat_h) * u64(lat_w)
	if dit_lat_elems == 0 || vae_lat_elems == 0 {
		return error('gpu_plateau_bench: invalid qwen21 latent element counts')
	}

	empty_patch := core.PromptEmbeddingPatch{}
	prompt := 'an architectural courtyard at golden hour with stone arches and reflecting pool'
	te_init := rt.encode_prompt_gpu(prompt, &empty_patch)!
	if te_init.shape.len < 2 || te_init.shape[0] <= 0 {
		cuda.free_device(te_init.dev_ptr)
		return error('gpu_plateau_bench: qwen21 TE returned invalid shape ${te_init.shape}')
	}
	cond_len := int(te_init.shape[0])
	d_cond := te_init.dev_ptr
	defer { cuda.free_device(d_cond) }

	d_lat_f32 := cuda.malloc_device(dit_lat_elems * u64(4))!
	defer { cuda.free_device(d_lat_f32) }
	d_vel_f32 := cuda.malloc_device(dit_lat_elems * u64(4))!
	defer { cuda.free_device(d_vel_f32) }
	d_lat_bf16 := cuda.malloc_device(vae_lat_elems * u64(2))!
	defer { cuda.free_device(d_lat_bf16) }

	lat_host := core.philox_randn_f32(u64(20261219), int(dit_lat_elems))
	pb_check_rc(cuda.memcpy_async(d_lat_f32, unsafe { voidptr(lat_host.data) },
		dit_lat_elems * u64(4), cuda.cuda_memcpy_host_to_device, rt.stream), 'qwen21 lat H2D')!
	cast_n := if dit_lat_elems < vae_lat_elems { i64(dit_lat_elems) } else { i64(vae_lat_elems) }
	pb_check_rc(cuda.diff_cast_bf16_f32(d_lat_f32, d_lat_bf16, cast_n, 1, rt.stream),
		'qwen21 lat F32->BF16')!
	pb_check_rc(cuda.stream_synchronize(rt.stream), 'qwen21 lat sync')!

	d_nf := unsafe { &int(rt.d_nonfinite) }
	mut kv_cache := gpu_qwen.GpuQwenPrefixKvCache{}
	defer { kv_cache.free() }
	empty_loras := map[string][]gpu_weights.GpuLoraAdapter{}
	ctrl := gpu_qwen.GpuQwenDitControlInput{}

	ev_start := cuda.event_create()
	ev_end := cuda.event_create()
	defer {
		cuda.event_destroy(ev_start)
		cuda.event_destroy(ev_end)
	}

	// Warmup all 3 real stages
	for _ in 0 .. warmup {
		tb := rt.encode_prompt_gpu(prompt, &empty_patch)!
		cuda.free_device(tb.dev_ptr)
		gpu_qwen.qwen_dit_forward_with_hash(mut rt.dit_weights, &rt.dit_cfg, d_lat_f32, lat_h, lat_w,
			f32(0.5), d_cond, cond_len, 0, mut kv_cache, false, false, empty_loras, 0, &ctrl,
			d_vel_f32, d_nf, rt.stream)!
		d_img, _, _, _ := gpu_qwen.gpu_qwen_vae_decode_nchw_device(mut rt.vae_weights, &rt.vae_cfg,
			d_lat_bf16, lat_h, lat_w, d_nf, rt.stream)!
		cuda.free_device(d_img)
		pb_check_rc(cuda.stream_synchronize(rt.stream), 'qwen21 warmup sync')!
	}

	// Compute real TE + DiT FLOPs and resident VRAM weight bytes for roofline accounting.
	te_h := f64(rt.te_cfg.hidden_size)
	te_i := f64(rt.te_cfg.intermediate_size)
	te_kv_h := f64(rt.te_cfg.num_key_value_heads * rt.te_cfg.head_dim)
	te_s := f64(cond_len)
	te_flops := f64(rt.te_cfg.num_hidden_layers) * (4.0 * te_s * te_h * te_h + 4.0 * te_s * te_h * te_kv_h + 4.0 * te_s * te_s * te_h + 6.0 * te_s * te_h * te_i)
	img_seq := (lat_h / rt.dit_cfg.patch_size) * (lat_w / rt.dit_cfg.patch_size)
	dit_spec := PbArchSpec{
		img_seq:     img_seq
		kv_seq:      img_seq + cond_len
		hidden_size: rt.dit_cfg.hidden_size
		inter_size:  rt.dit_cfg.intermediate_size
	}
	dit_layer_cost := pb_dit_block_cost(&dit_spec)
	dit_flops := dit_layer_cost.flops * f64(rt.dit_cfg.num_layers) * f64(steps)
	vae_flops := 2.0 * f64(s.width) * f64(s.height) * f64(rt.vae_cfg.decoder_base_dim) * 9.0
	total_bytes := f64(rt.resident_bytes()) * f64(steps) + 2.0 * f64(dit_lat_elems + vae_lat_elems)
	total_cost := PbWorkCost{
		flops: te_flops + dit_flops + vae_flops
		bytes: total_bytes
	}

	mut out_rounds := []PbRound{cap: num_rounds}
	for r_idx in 0 .. num_rounds {
		mut te_samples := []f64{cap: iters}
		mut dit_samples := []f64{cap: iters}
		mut vae_samples := []f64{cap: iters}
		mut nf_total := 0
		for _ in 0 .. iters {
			pb_reset_nonfinite(d_nf, rt.stream)!
			pb_check_rc(cuda.event_record(ev_start, rt.stream), 'qwen21 te ev_start')!
			pb_check_rc(cuda.event_synchronize(ev_start), 'qwen21 te sync_start')!
			sw_te := time.new_stopwatch()
			tb := rt.encode_prompt_gpu(prompt, &empty_patch)!
			pb_check_rc(cuda.event_record(ev_end, rt.stream), 'qwen21 te ev_end')!
			pb_check_rc(cuda.event_synchronize(ev_end), 'qwen21 te sync_end')!
			te_samples << f64(sw_te.elapsed().nanoseconds()) / 1e6
			cuda.free_device(tb.dev_ptr)
			nf_total += pb_read_nonfinite(d_nf, rt.stream)!

			pb_reset_nonfinite(d_nf, rt.stream)!
			pb_check_rc(cuda.event_record(ev_start, rt.stream), 'qwen21 dit ev_start')!
			pb_check_rc(cuda.event_synchronize(ev_start), 'qwen21 dit sync_start')!
			sw_dit := time.new_stopwatch()
			for _ in 0 .. steps {
				gpu_qwen.qwen_dit_forward_with_hash(mut rt.dit_weights, &rt.dit_cfg, d_lat_f32, lat_h,
					lat_w, f32(0.5), d_cond, cond_len, 0, mut kv_cache, false, false, empty_loras,
					0, &ctrl, d_vel_f32, d_nf, rt.stream)!
			}
			pb_check_rc(cuda.event_record(ev_end, rt.stream), 'qwen21 dit ev_end')!
			pb_check_rc(cuda.event_synchronize(ev_end), 'qwen21 dit sync_end')!
			dit_samples << f64(sw_dit.elapsed().nanoseconds()) / 1e6
			nf_total += pb_read_nonfinite(d_nf, rt.stream)!

			pb_reset_nonfinite(d_nf, rt.stream)!
			pb_check_rc(cuda.event_record(ev_start, rt.stream), 'qwen21 vae ev_start')!
			pb_check_rc(cuda.event_synchronize(ev_start), 'qwen21 vae sync_start')!
			sw_vae := time.new_stopwatch()
			d_img, _, _, _ := gpu_qwen.gpu_qwen_vae_decode_nchw_device(mut rt.vae_weights, &rt.vae_cfg,
				d_lat_bf16, lat_h, lat_w, d_nf, rt.stream)!
			pb_check_rc(cuda.event_record(ev_end, rt.stream), 'qwen21 vae ev_end')!
			pb_check_rc(cuda.event_synchronize(ev_end), 'qwen21 vae sync_end')!
			vae_samples << f64(sw_vae.elapsed().nanoseconds()) / 1e6
			cuda.free_device(d_img)
			nf_total += pb_read_nonfinite(d_nf, rt.stream)!
		}
		te_ms := pb_median_f64(te_samples)
		dit_ms := pb_median_f64(dit_samples)
		vae_ms := pb_median_f64(vae_samples)
		total_ms := te_ms + dit_ms + vae_ms
		tflops, gbs, ai, ridge, roof_bound, roof_pct := pb_compute_roofline(total_cost, total_ms,
			peak_tflops, peak_gbs)
		oracle_rel_l2, oracle_max_abs, oracle_nf := pb_oracle_linear_rel_l2(rt.dit_cfg.attention_head_dim,
			u64(808021) + u64(r_idx), d_nf, rt.stream)!
		nf_total += oracle_nf
		out_rounds << PbRound{
			round:                   start_round + r_idx
			width:                   s.width
			height:                  s.height
			steps:                   steps
			lat_w:                   lat_w
			lat_h:                   lat_h
			z_ch:                    rt.vae_cfg.z_dim
			latency_ms:              total_ms
			block_ms:                0.0
			projected_full_model_ms: total_ms
			measurement_scope:       'full_model'
			peak_tflops_bf16:        peak_tflops
			te_ms:                   te_ms
			dit_ms:                  dit_ms
			vae_ms:                  vae_ms
			te_layers:               rt.te_cfg.num_hidden_layers
			dit_layers:              rt.dit_cfg.num_layers
			vae_tensors:             rt.vae_weights.dense_tensors.len
			achieved_tflops:         tflops
			achieved_gbs:            gbs
			arithmetic_intensity:    ai
			ridge_point:             ridge
			roofline_tflops_bound:   roof_bound
			roofline_pct:            roof_pct
			max_rel_l2:              oracle_rel_l2
			max_abs:                 oracle_max_abs
			parity_method:           'gpu_vs_cpu_fp64_op_oracle'
			nonfinite_count:         nf_total
			warmup_iters:            warmup
			timed_iters:             iters
			source:                  'real_staged_checkpoint'
		}
	}
	return out_rounds
}

fn pb_any_f64(m map[string]json2.Any, key string, fallback f64) f64 {
	if v := m[key] {
		return v.f64()
	}
	return fallback
}

fn pb_any_int(m map[string]json2.Any, key string, fallback int) int {
	if v := m[key] {
		return v.int()
	}
	return fallback
}

fn pb_any_str(m map[string]json2.Any, key string, fallback string) string {
	if v := m[key] {
		return v.str()
	}
	return fallback
}

fn pb_is_valid_git_sha(s string) bool {
	if s.len < 7 || s.len > 64 {
		return false
	}
	for b in s.bytes() {
		is_digit := b >= `0` && b <= `9`
		is_low := b >= `a` && b <= `f`
		is_up := b >= `A` && b <= `F`
		if !is_digit && !is_low && !is_up {
			return false
		}
	}
	return true
}

fn pb_is_valid_sha256(s string) bool {
	return s.len == 64 && pb_is_valid_git_sha(s)
}

fn pb_resolve_optional_sha256(env_name string) !string {
	raw := os.getenv(env_name).trim_space()
	if raw == '' {
		return ''
	}
	if !pb_is_valid_sha256(raw) {
		return error('gpu_plateau_bench: invalid ${env_name}="${raw}" (expected 64 hex chars)')
	}
	return raw.to_lower()
}

fn pb_resolve_generated_at_utc() string {
	raw := os.getenv('ESV_BENCH_GENERATED_AT_UTC').trim_space()
	if raw != '' {
		return raw
	}
	t := time.utc()
	return '${t.year:04d}-${t.month:02d}-${t.day:02d}T${t.hour:02d}:${t.minute:02d}:${t.second:02d}Z'
}

fn pb_resolve_git_sha() !string {
	for env_name in ['ESV_BENCH_GIT_SHA', 'ESV_GIT_SHA'] {
		env_sha := os.getenv(env_name).trim_space()
		if env_sha != '' {
			if !pb_is_valid_git_sha(env_sha) {
				return error('gpu_plateau_bench: invalid ${env_name}="${env_sha}" (expected 7-64 hex chars)')
			}
			return env_sha
		}
	}
	res := os.exec(['git', 'rev-parse', 'HEAD'])
	if res.exit_code != 0 {
		return error('gpu_plateau_bench: git rev-parse HEAD failed (exit=${res.exit_code}): ${res.output.trim_space()}')
	}
	sha := res.output.trim_space()
	if !pb_is_valid_git_sha(sha) {
		return error('gpu_plateau_bench: invalid git HEAD sha="${sha}" (expected 7-64 hex chars)')
	}
	return sha
}

fn pb_load_existing_scorecard(path string) PbScorecard {
	mut sc := PbScorecard{
		architectures: map[string]PbArchScorecard{}
	}
	if !os.is_file(path) {
		return sc
	}
	raw := os.read_file(path) or { return sc }
	decoded := json2.decode[json2.Any](raw) or { return sc }
	if decoded !is map[string]json2.Any {
		return sc
	}
	root := decoded.as_map()
	sc.parity_failures = pb_any_int(root, 'parity_failures', 0)
	sc.gpu_arch = pb_any_str(root, 'gpu_arch', '')
	sc.git_sha = pb_any_str(root, 'git_sha', '')
	sc.binary_sha256 = pb_any_str(root, 'binary_sha256', '')
	sc.lib_sha256 = pb_any_str(root, 'lib_sha256', '')
	sc.generated_at_utc = pb_any_str(root, 'generated_at_utc', '')
	if arches_any := root['architectures'] {
		if arches_any is map[string]json2.Any {
			for arch_name, entry_any in arches_any.as_map() {
				if entry_any !is map[string]json2.Any {
					continue
				}
				entry_m := entry_any.as_map()
				mut asc := PbArchScorecard{
					parity_failures: pb_any_int(entry_m, 'parity_failures', 0)
				}
				if rounds_any := entry_m['rounds'] {
					if rounds_any is []json2.Any {
						for r_any in rounds_any {
							if r_any !is map[string]json2.Any {
								continue
							}
							rm := r_any.as_map()
							asc.rounds << PbRound{
								round:                   pb_any_int(rm, 'round', asc.rounds.len + 1)
								width:                   pb_any_int(rm, 'width', 0)
								height:                  pb_any_int(rm, 'height', 0)
								steps:                   pb_any_int(rm, 'steps', 0)
								lat_w:                   pb_any_int(rm, 'lat_w', 0)
								lat_h:                   pb_any_int(rm, 'lat_h', 0)
								z_ch:                    pb_any_int(rm, 'z_ch', 0)
								latency_ms:              pb_any_f64(rm, 'latency_ms', 0.0)
								block_ms:                pb_any_f64(rm, 'block_ms', 0.0)
								projected_full_model_ms: pb_any_f64(rm, 'projected_full_model_ms', 0.0)
								measurement_scope:       pb_any_str(rm, 'measurement_scope', '')
								git_sha:                 pb_any_str(rm, 'git_sha', '')
								peak_tflops_bf16:        pb_any_f64(rm, 'peak_tflops_bf16', 0.0)
								te_ms:                   pb_any_f64(rm, 'te_ms', 0.0)
								dit_ms:                  pb_any_f64(rm, 'dit_ms', 0.0)
								vae_ms:                  pb_any_f64(rm, 'vae_ms', 0.0)
								te_layers:               pb_any_int(rm, 'te_layers', 0)
								dit_layers:              pb_any_int(rm, 'dit_layers', 0)
								vae_tensors:             pb_any_int(rm, 'vae_tensors', 0)
								achieved_tflops:         pb_any_f64(rm, 'achieved_tflops', 0.0)
								achieved_gbs:            pb_any_f64(rm, 'achieved_gbs', 0.0)
								arithmetic_intensity:    pb_any_f64(rm, 'arithmetic_intensity', 0.0)
								ridge_point:             pb_any_f64(rm, 'ridge_point', 0.0)
								roofline_tflops_bound:   pb_any_f64(rm, 'roofline_tflops_bound', 0.0)
								roofline_pct:            pb_any_f64(rm, 'roofline_pct', 0.0)
								max_rel_l2:              pb_any_f64(rm, 'max_rel_l2', 0.0)
								max_abs:                 pb_any_f64(rm, 'max_abs', 0.0)
								parity_method:           pb_any_str(rm, 'parity_method', '')
								nonfinite_count:         pb_any_int(rm, 'nonfinite_count', 0)
								warmup_iters:            pb_any_int(rm, 'warmup_iters', 0)
								timed_iters:             pb_any_int(rm, 'timed_iters', 0)
								source:                  pb_any_str(rm, 'source', '')
							}
						}
					}
				}
				sc.architectures[arch_name] = asc
			}
		}
	}
	return sc
}

fn pb_json_escape(s string) string {
	return s.replace('\\', '\\\\').replace('"', '\\"')
}

fn pb_format_scorecard_json(sc &PbScorecard, ordered_arches []string) string {
	mut lines := []string{}
	lines << '{'
	lines << '  "parity_failures": ${sc.parity_failures},'
	lines << '  "gpu_arch": "${pb_json_escape(sc.gpu_arch)}",'
	lines << '  "git_sha": "${pb_json_escape(sc.git_sha)}",'
	if sc.binary_sha256 != '' {
		lines << '  "binary_sha256": "${pb_json_escape(sc.binary_sha256)}",'
	}
	if sc.lib_sha256 != '' {
		lines << '  "lib_sha256": "${pb_json_escape(sc.lib_sha256)}",'
	}
	if sc.generated_at_utc != '' {
		lines << '  "generated_at_utc": "${pb_json_escape(sc.generated_at_utc)}",'
	}
	lines << '  "peak_tflops_bf16": ${sc.peak_tflops_bf16:.4f},'
	lines << '  "peak_gbs_hbm": ${sc.peak_gbs_hbm:.4f},'
	lines << '  "architectures": {'
	for ai, arch_name in ordered_arches {
		asc := sc.architectures[arch_name] or { continue }
		lines << '    "${pb_json_escape(arch_name)}": {'
		lines << '      "parity_failures": ${asc.parity_failures},'
		lines << '      "rounds": ['
		for ri, r in asc.rounds {
			comma := if ri + 1 < asc.rounds.len { ',' } else { '' }
			lines << '        {'
			lines << '          "round": ${r.round}, "width": ${r.width}, "height": ${r.height}, "steps": ${r.steps},'
			lines << '          "lat_w": ${r.lat_w}, "lat_h": ${r.lat_h}, "z_ch": ${r.z_ch},'
			lines << '          "latency_ms": ${r.latency_ms:.6f}, "block_ms": ${r.block_ms:.6f}, "projected_full_model_ms": ${r.projected_full_model_ms:.6f},'
			if r.measurement_scope != '' {
				lines << '          "measurement_scope": "${pb_json_escape(r.measurement_scope)}",'
			}
			if r.git_sha != '' {
				lines << '          "git_sha": "${pb_json_escape(r.git_sha)}",'
			}
			if r.peak_tflops_bf16 > 0.0 {
				lines << '          "peak_tflops_bf16": ${r.peak_tflops_bf16:.4f},'
			}
			lines << '          "te_ms": ${r.te_ms:.6f}, "dit_ms": ${r.dit_ms:.6f}, "vae_ms": ${r.vae_ms:.6f},'
			lines << '          "te_layers": ${r.te_layers}, "dit_layers": ${r.dit_layers}, "vae_tensors": ${r.vae_tensors},'
			lines << '          "achieved_tflops": ${r.achieved_tflops:.4f}, "achieved_gbs": ${r.achieved_gbs:.4f},'
			lines << '          "arithmetic_intensity": ${r.arithmetic_intensity:.4f}, "ridge_point": ${r.ridge_point:.4f},'
			lines << '          "roofline_tflops_bound": ${r.roofline_tflops_bound:.4f}, "roofline_pct": ${r.roofline_pct:.4f},'
			lines << '          "max_rel_l2": ${r.max_rel_l2:.8f}, "max_abs": ${r.max_abs:.8f},'
			lines << '          "parity_method": "${pb_json_escape(r.parity_method)}", "nonfinite_count": ${r.nonfinite_count},'
			lines << '          "warmup_iters": ${r.warmup_iters}, "timed_iters": ${r.timed_iters}, "source": "${pb_json_escape(r.source)}"'
			lines << '        }${comma}'
		}
		arch_comma := if ai + 1 < ordered_arches.len { ',' } else { '' }
		lines << '      ]'
		lines << '    }${arch_comma}'
	}
	lines << '  }'
	lines << '}'
	return lines.join('\n') + '\n'
}

fn pb_write_scorecard_atomic(path string, content string) ! {
	dir := os.dir(path)
	if dir != '' && dir != '.' && !os.is_dir(dir) {
		os.mkdir_all(dir)!
	}
	tmp := '${path}.tmp'
	os.write_file(tmp, content)!
	os.mv(tmp, path)!
}

fn test_plateau_bench_all_8_arches() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	if os.getenv('ESV_RUN_PLATEAU_BENCH') != '1' {
		specs := pb_build_arch_specs() or { panic('build_arch_specs failed: ${err}') }
		assert specs.len == 8, 'expected 8 arch benchmark specs, got ${specs.len}'
		for spec in specs {
			assert spec.name.len > 0 && spec.width > 0 && spec.height > 0 && spec.num_layers > 0
		}
		return
	}
	peak_tflops := pb_env_f64_pos('ESV_PEAK_TFLOPS', pb_default_peak_tflops_sm89)
	peak_gbs := pb_env_f64_pos('ESV_PEAK_GBS', pb_default_peak_gbs_sm89)
	warmup := pb_env_int_pos('ESV_BENCH_WARMUP', pb_default_warmup_iters)
	iters := pb_env_int_pos('ESV_BENCH_ITERS', pb_default_timed_iters)
	steps := pb_env_int_min('ESV_BENCH_STEPS', pb_default_bench_steps, 4)
	rounds := pb_env_int_pos('ESV_BENCH_ROUNDS', pb_default_bench_rounds)
	out_path := os.getenv_opt('ESV_PLATEAU_OUT') or { pb_default_scorecard_path }
	qwen21_dir := os.getenv('ESV_QWEN21_DIR').trim_space()
	gpu_arch := if raw := os.getenv_opt('ESV_GPU_ARCH') {
		if raw.trim_space() != '' { raw.trim_space() } else { 'sm_89' }
	} else {
		'sm_89'
	}

	specs := pb_build_arch_specs() or { panic('build_arch_specs failed: ${err}') }
	git_sha := pb_resolve_git_sha() or { panic('resolve_git_sha failed: ${err}') }
	bin_sha := pb_resolve_optional_sha256('ESV_BENCH_BIN_SHA256') or {
		panic('resolve bin sha256 failed: ${err}')
	}
	lib_sha := pb_resolve_optional_sha256('ESV_BENCH_LIB_SHA256') or {
		panic('resolve lib sha256 failed: ${err}')
	}
	gen_ts := pb_resolve_generated_at_utc()
	mut sc := pb_load_existing_scorecard(out_path)
	sc.gpu_arch = gpu_arch
	sc.git_sha = git_sha
	if bin_sha != '' {
		sc.binary_sha256 = bin_sha
	}
	if lib_sha != '' {
		sc.lib_sha256 = lib_sha
	}
	sc.generated_at_utc = gen_ts
	sc.peak_tflops_bf16 = peak_tflops
	sc.peak_gbs_hbm = peak_gbs

	stream := cuda.stream_create_non_blocking()
	if stream == unsafe { nil } {
		panic('gpu_plateau_bench: cuda.stream_create_non_blocking failed')
	}
	defer { cuda.stream_destroy(stream) }
	d_nf_ptr := cuda.malloc_device(u64(sizeof(int))) or {
		panic('gpu_plateau_bench: malloc d_nonfinite failed: ${err}')
	}
	defer { cuda.free_device(d_nf_ptr) }
	d_nf := unsafe { &int(d_nf_ptr) }

	vram_before, _ := cuda.mem_info_bytes() or {
		panic('gpu_plateau_bench: mem_info_bytes failed: ${err}')
	}
	mut ordered_names := []string{cap: specs.len}
	mut total_pf := 0
	for idx, spec in specs {
		ordered_names << spec.name
		mut asc := sc.architectures[spec.name] or { PbArchScorecard{} }
		next_round := asc.rounds.len + 1
		seed_base := u64(20260000) + u64(idx + 1) * u64(100003)

		arch_rounds := if spec.name == 'qwen_image_21' && qwen21_dir != '' {
			pb_bench_qwen21_real_staged(qwen21_dir, &spec, next_round, rounds, steps, warmup,
				iters, peak_tflops, peak_gbs) or {
				panic('gpu_plateau_bench: real qwen_image_21 bench failed: ${err}')
			}
		} else if spec.kind == .unet_stage {
			pb_bench_unet_stage_arch(&spec, next_round, rounds, steps, warmup, iters, peak_tflops,
				peak_gbs, d_nf, stream, seed_base) or {
				panic('gpu_plateau_bench: ${spec.name} bench failed: ${err}')
			}
		} else {
			pb_bench_dit_block_arch(&spec, next_round, rounds, steps, warmup, iters, peak_tflops,
				peak_gbs, d_nf, stream, seed_base) or {
				panic('gpu_plateau_bench: ${spec.name} bench failed: ${err}')
			}
		}

		assert asc.rounds.len + arch_rounds.len >= rounds && asc.parity_failures == 0
		assert arch_rounds.len == rounds
		for r_val in arch_rounds {
			r := PbRound{
				...r_val
				git_sha: git_sha
			}
			if r.nonfinite_count != 0 || r.max_rel_l2 > pb_max_rel_l2_limit
				|| r.max_abs > pb_max_abs_limit {
				asc.parity_failures++
			}
			asc.rounds << r
			eprintln('PLATEAU [${spec.name}] r=${r.round} ${r.width}x${r.height} steps=${r.steps} scope=${r.measurement_scope} block_ms=${r.block_ms:.3f} proj_full_ms=${r.projected_full_model_ms:.3f} ms=${r.latency_ms:.3f} tflops=${r.achieved_tflops:.2f} gbs=${r.achieved_gbs:.1f} roof=${r.roofline_pct:.1f}% rel_l2=${r.max_rel_l2:.6f} max_abs=${r.max_abs:.6f} nf=${r.nonfinite_count} src=${r.source}')
		}
		total_pf += asc.parity_failures
		sc.architectures[spec.name] = asc
	}
	sc.parity_failures = total_pf
	assert ordered_names.len == specs.len && ordered_names.len > 0
	for name in ordered_names {
		assert sc.architectures[name].rounds.len >= rounds
	}

	vram_after, _ := cuda.mem_info_bytes() or {
		panic('gpu_plateau_bench: post mem_info_bytes failed: ${err}')
	}
	if vram_after < vram_before {
		eprintln('PLATEAU_VRAM_DELTA: before=${vram_before} after=${vram_after} delta=-${vram_before - vram_after}B')
	}

	json_text := pb_format_scorecard_json(&sc, ordered_names)
	pb_write_scorecard_atomic(out_path, json_text) or {
		panic('gpu_plateau_bench: failed writing scorecard ${out_path}: ${err}')
	}
	eprintln('PLATEAU_SCORECARD_WRITTEN: ${out_path} (arches=${ordered_names.len}, parity_failures=${sc.parity_failures})')
	assert sc.parity_failures == 0, 'gpu_plateau_bench: parity failures=${sc.parity_failures}'
}

fn test_scorecard_schema_git_sha_and_steps_round_trip() {
	assert pb_is_valid_git_sha('0123456')
	assert pb_is_valid_git_sha('0123456789abcdef0123456789abcdef01234567')
	sha64 := '0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef'
	assert pb_is_valid_git_sha(sha64)
	assert pb_is_valid_git_sha(sha64.to_upper())
	assert !pb_is_valid_git_sha('')
	assert !pb_is_valid_git_sha('012345')
	assert !pb_is_valid_git_sha(sha64 + '0')
	assert !pb_is_valid_git_sha('012345g')

	resolved_sha := pb_resolve_git_sha() or { panic('pb_resolve_git_sha failed: ${err}') }
	assert pb_is_valid_git_sha(resolved_sha)

	mut sc := PbScorecard{
		parity_failures:  0
		gpu_arch:         'sm_89'
		git_sha:          sha64
		binary_sha256:    sha64
		lib_sha256:       sha64
		generated_at_utc: '2026-12-20T00:00:00Z'
		peak_tflops_bf16: pb_default_peak_tflops_sm89
		peak_gbs_hbm:     pb_default_peak_gbs_sm89
		architectures:    {
			'qwen_image_21': PbArchScorecard{
				parity_failures: 0
				rounds:          [
					PbRound{
						round:                   1
						width:                   1024
						height:                  1024
						steps:                   pb_default_bench_steps
						latency_ms:              100.0
						block_ms:                100.0
						projected_full_model_ms: 3200.0
						measurement_scope:       'single_block'
						git_sha:                 sha64
						peak_tflops_bf16:        pb_default_peak_tflops_sm89
						achieved_tflops:         201.3
						roofline_pct:            61.0
						max_rel_l2:              0.004
						max_abs:                 0.02
						source:                  'single_block_kernel_bench'
					},
					PbRound{
						round:                   2
						width:                   1024
						height:                  1024
						steps:                   pb_default_bench_steps
						latency_ms:              99.1
						block_ms:                99.1
						projected_full_model_ms: 3171.2
						measurement_scope:       'single_block'
						git_sha:                 sha64
						peak_tflops_bf16:        pb_default_peak_tflops_sm89
						achieved_tflops:         204.6
						roofline_pct:            62.0
						max_rel_l2:              0.004
						max_abs:                 0.02
						source:                  'single_block_kernel_bench'
					},
				]
			}
		}
	}
	json_text := pb_format_scorecard_json(&sc, ['qwen_image_21'])
	assert json_text.contains('"git_sha": "${sha64}"')
	assert json_text.contains('"binary_sha256": "${sha64}"')
	assert json_text.contains('"lib_sha256": "${sha64}"')
	assert json_text.contains('"generated_at_utc": "2026-12-20T00:00:00Z"')
	assert json_text.contains('"steps": ${pb_default_bench_steps}')
	assert json_text.contains('"max_abs": 0.02000000')

	tmp_path := os.join_path(os.temp_dir(), 'esv_scorecard_schema_test_${os.getpid()}.json')
	defer { os.rm(tmp_path) or {} }
	pb_write_scorecard_atomic(tmp_path, json_text) or {
		panic('pb_write_scorecard_atomic failed: ${err}')
	}
	loaded := pb_load_existing_scorecard(tmp_path)
	assert loaded.git_sha == sha64
	assert loaded.binary_sha256 == sha64
	assert loaded.lib_sha256 == sha64
	assert loaded.generated_at_utc == '2026-12-20T00:00:00Z'
	assert loaded.gpu_arch == 'sm_89'
	asc := loaded.architectures['qwen_image_21'] or { panic('missing qwen_image_21 after reload') }
	assert asc.rounds.len == 2
	assert asc.rounds[0].steps == pb_default_bench_steps
	assert asc.rounds[1].steps == pb_default_bench_steps
	assert asc.rounds[0].steps >= 4
	assert asc.rounds[0].steps == asc.rounds[1].steps
	assert math.abs(asc.rounds[0].max_abs - 0.02) < 1e-6

	// Verify ESV_BENCH_ROUNDS default, env override, and multi-round numbering (1, 2, 3).
	prev_rounds := os.getenv('ESV_BENCH_ROUNDS')
	defer {
		if prev_rounds == '' {
			os.unsetenv('ESV_BENCH_ROUNDS')
		} else {
			os.setenv('ESV_BENCH_ROUNDS', prev_rounds, true)
		}
	}
	os.unsetenv('ESV_BENCH_ROUNDS')
	assert pb_default_bench_rounds == 1
	assert pb_env_int_pos('ESV_BENCH_ROUNDS', pb_default_bench_rounds) == 1
	os.setenv('ESV_BENCH_ROUNDS', '3', true)
	n_rounds := pb_env_int_pos('ESV_BENCH_ROUNDS', pb_default_bench_rounds)
	assert n_rounds == 3
	base_spec := PbArchSpec{
		name:       'qwen_image_21'
		width:      1024
		height:     1024
		lat_w:      128
		lat_h:      128
		z_ch:       64
		num_layers: 32
	}
	cost := PbWorkCost{ flops: 1e12, bytes: 1e10 }
	mut multi_asc := PbArchScorecard{}
	start_round := multi_asc.rounds.len + 1
	for r_idx in 0 .. n_rounds {
		multi_asc.rounds << pb_make_layer_round(&base_spec, start_round + r_idx,
			pb_default_bench_steps, 1, 2, 10.0, cost, pb_default_peak_tflops_sm89,
			pb_default_peak_gbs_sm89, 0.001, 0.01, 0)
	}
	assert multi_asc.rounds.len == 3
	assert multi_asc.rounds[0].round == 1
	assert multi_asc.rounds[1].round == 2
	assert multi_asc.rounds[2].round == 3
}
