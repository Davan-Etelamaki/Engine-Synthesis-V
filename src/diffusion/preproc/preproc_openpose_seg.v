module preproc

import math
import diffusion.core
import sys.cpu_ops

// Neural OpenPose Body18 (VGG19 + 6-stage CPM/PAF) and SegFormer-B0 ADE20K
// (MiT-B0 hierarchical transformer + MLP decode head) CPU inference loaders.

pub const openpose_paf_channels = 38
pub const openpose_hm_channels = 19
const openpose_default_max_side = 184
pub const openpose_default_peak_thresh = f32(0.1)
pub const openpose_default_paf_thresh = f32(0.05)
pub const openpose_default_min_valid = 4
pub const openpose_default_min_score = f32(0.4)

const segformer_default_max_side = 256
const segformer_imagenet_mean = [f32(0.485), 0.456, 0.406]!
const segformer_imagenet_std = [f32(0.229), 0.224, 0.225]!

// CmuOpenPoseStage holds the PAF and heatmap convolution branches for one CPM stage.
struct CmuOpenPoseStage {
	paf []PnConvLayer
	hm  []PnConvLayer
}

// CmuOpenPoseWeights holds validated CMU OpenPose Body18 weights loaded from safetensors.
pub struct CmuOpenPoseWeights {
pub:
	stem        []PnConvLayer
	stem_out_ch int
	stages      []CmuOpenPoseStage
}

fn pn_round_to_mult(val int, mult int) int {
	if val <= mult {
		return mult
	}
	r := int(math.round(f64(val) / f64(mult))) * mult
	return if r < mult { mult } else { r }
}

fn pn_resize_dims_mult(h int, w int, max_side int, mult int) (int, int) {
	mut rh := h
	mut rw := w
	if h > max_side || w > max_side {
		scale := f64(max_side) / f64(if h > w { h } else { w })
		rh = int(math.max(1.0, math.round(f64(h) * scale)))
		rw = int(math.max(1.0, math.round(f64(w) * scale)))
	}
	return pn_round_to_mult(rh, mult), pn_round_to_mult(rw, mult)
}

fn pn_maxpool2d_2x2_s2(x []f32, c int, h int, w int) !([]f32, int, int) {
	if c <= 0 || h < 2 || w < 2 || x.len != c * h * w {
		return error('pn_maxpool2d_2x2_s2: invalid shape ${c}x${h}x${w} (len=${x.len})')
	}
	oh := h / 2
	ow := w / 2
	mut out := []f32{len: c * oh * ow}
	for ch in 0 .. c {
		sb := ch * h * w
		db := ch * oh * ow
		for oy in 0 .. oh {
			y0 := oy * 2
			for ox in 0 .. ow {
				x0 := ox * 2
				mut mv := x[sb + y0 * w + x0]
				v1 := x[sb + y0 * w + x0 + 1]
				v2 := x[sb + (y0 + 1) * w + x0]
				v3 := x[sb + (y0 + 1) * w + x0 + 1]
				if v1 > mv {
					mv = v1
				}
				if v2 > mv {
					mv = v2
				}
				if v3 > mv {
					mv = v3
				}
				out[db + oy * ow + ox] = mv
			}
		}
	}
	return out, oh, ow
}

fn pn_nchw_to_tokens(x []f32, c int, h int, w int) []f32 {
	hw := h * w
	mut out := []f32{len: hw * c}
	for ch in 0 .. c {
		cb := ch * hw
		for i in 0 .. hw {
			out[i * c + ch] = x[cb + i]
		}
	}
	return out
}

fn pn_tokens_to_nchw(tok []f32, h int, w int, c int) []f32 {
	hw := h * w
	mut out := []f32{len: c * hw}
	for i in 0 .. hw {
		tb := i * c
		for ch in 0 .. c {
			out[ch * hw + i] = tok[tb + ch]
		}
	}
	return out
}

fn pn_load_conv_dynamic(hdr &core.SafetensorsHeader, prefix string) !PnConvLayer {
	w_key := '${prefix}.weight'
	meta := hdr.tensors[w_key] or {
		return error('pn_load_conv_dynamic: missing tensor ${w_key}')
	}
	if meta.shape.len != 4 {
		return error('pn_load_conv_dynamic: ${w_key} expected 4D shape, got ${meta.shape}')
	}
	c_out := int(meta.shape[0])
	c_in := int(meta.shape[1])
	kh := int(meta.shape[2])
	kw := int(meta.shape[3])
	if c_out <= 0 || c_in <= 0 || kh <= 0 || kh != kw || kh % 2 == 0 {
		return error('pn_load_conv_dynamic: ${w_key} invalid kernel shape ${meta.shape}')
	}
	pad := (kh - 1) / 2
	return pn_load_conv(hdr, prefix, c_in, c_out, kh, 1, pad, 1, true, false)
}

fn pn_load_conv_seq(hdr &core.SafetensorsHeader, prefix string) ![]PnConvLayer {
	mut layers := []PnConvLayer{}
	mut idx := 0
	for {
		w_key := '${prefix}.${idx}.weight'
		if w_key !in hdr.tensors {
			break
		}
		layer := pn_load_conv_dynamic(hdr, '${prefix}.${idx}')!
		if layers.len > 0 && layer.c_in != layers[layers.len - 1].c_out {
			return error('pn_load_conv_seq: channel mismatch at ${prefix}.${idx}: c_in=${layer.c_in} != prev c_out=${layers[layers.len - 1].c_out}')
		}
		layers << layer
		idx++
	}
	if layers.len == 0 {
		return error('pn_load_conv_seq: no convolution layers found under ${prefix}')
	}
	return layers
}

fn pn_run_conv_seq(x []f32, h int, w int, layers []PnConvLayer, relu_last bool) !([]f32, int, int) {
	mut cur := x.clone()
	mut ch := h
	mut cw := w
	for i, l in layers {
		cur, ch, cw = l.forward(cur, ch, cw)!
		if relu_last || i + 1 < layers.len {
			pn_relu_inplace(mut cur)
		}
	}
	return cur, ch, cw
}

fn validate_openpose_branch_header(hdr &core.SafetensorsHeader, prefix string, expected_out int) ! {
	mut last := -1
	for i := 0; i < 64; i++ {
		if '${prefix}.${i}.weight' in hdr.tensors {
			last = i
		} else {
			break
		}
	}
	if last < 0 {
		return error('preproc_runtime: missing openpose branch ${prefix}.0.weight')
	}
	meta := hdr.tensors['${prefix}.${last}.weight'] or {
		return error('preproc_runtime: missing openpose branch output ${prefix}.${last}.weight')
	}
	if meta.shape.len != 4 || int(meta.shape[0]) != expected_out {
		return error('preproc_runtime: invalid openpose branch ${prefix}.${last}.weight shape=${meta.shape} expected out=${expected_out}')
	}
}

// validate_openpose_model_header performs fast header-only structural checks on an OpenPose safetensors file.
pub fn validate_openpose_model_header(path string) ! {
	hdr := core.read_safetensors_header(path)!
	if 'stem.0.weight' !in hdr.tensors {
		return error('preproc_runtime: missing stem.0.weight in ${path}')
	}
	validate_openpose_branch_header(&hdr, 'stage.0.paf', openpose_paf_channels)!
	validate_openpose_branch_header(&hdr, 'stage.0.hm', openpose_hm_channels)!
}

// load_cmu_openpose_weights loads and strictly validates CMU OpenPose Body18 weights from safetensors.
pub fn load_cmu_openpose_weights(path string) !CmuOpenPoseWeights {
	hdr := core.read_safetensors_header(path)!
	stem := pn_load_conv_seq(&hdr, 'stem')!
	if stem[0].c_in != 3 {
		return error('load_cmu_openpose_weights: stem.0 expected c_in=3, got ${stem[0].c_in}')
	}
	stem_out_ch := stem[stem.len - 1].c_out
	mut stages := []CmuOpenPoseStage{}
	mut s := 0
	for {
		has_paf := 'stage.${s}.paf.0.weight' in hdr.tensors
		has_hm := 'stage.${s}.hm.0.weight' in hdr.tensors
		if !has_paf && !has_hm {
			break
		}
		if !has_paf || !has_hm {
			return error('load_cmu_openpose_weights: incomplete stage.${s} (paf=${has_paf}, hm=${has_hm})')
		}
		paf := pn_load_conv_seq(&hdr, 'stage.${s}.paf')!
		hm := pn_load_conv_seq(&hdr, 'stage.${s}.hm')!
		expected_in := if s == 0 {
			stem_out_ch
		} else {
			openpose_paf_channels + openpose_hm_channels + stem_out_ch
		}
		if paf[0].c_in != expected_in || hm[0].c_in != expected_in {
			return error('load_cmu_openpose_weights: stage.${s} input mismatch paf=${paf[0].c_in}, hm=${hm[0].c_in}, expected=${expected_in}')
		}
		if paf[paf.len - 1].c_out != openpose_paf_channels {
			return error('load_cmu_openpose_weights: stage.${s}.paf output mismatch got=${paf[paf.len - 1].c_out} expected=${openpose_paf_channels}')
		}
		if hm[hm.len - 1].c_out != openpose_hm_channels {
			return error('load_cmu_openpose_weights: stage.${s}.hm output mismatch got=${hm[hm.len - 1].c_out} expected=${openpose_hm_channels}')
		}
		stages << CmuOpenPoseStage{
			paf: paf
			hm:  hm
		}
		s++
	}
	if stages.len == 0 {
		return error('load_cmu_openpose_weights: no stages found in ${path}')
	}
	return CmuOpenPoseWeights{
		stem:        stem
		stem_out_ch: stem_out_ch
		stages:      stages
	}
}

// cmu_openpose_forward_nchw runs the VGG19+CPM stem and all PAF/heatmap refinement stages on BGR input.
pub fn cmu_openpose_forward_nchw(model &CmuOpenPoseWeights, bgr_nchw []f32, h int, w int, opt PreprocCancelOpt) !([]f32, []f32, int, int) {
	cancel_check := opt.cancel_check
	if h < 8 || w < 8 || bgr_nchw.len != 3 * h * w {
		return error('cmu_openpose_forward_nchw: invalid input shape for ${w}x${h}')
	}
	pn_check_cancelled(cancel_check, 'cmu_openpose_forward_nchw:init')!
	pn_check_finite(bgr_nchw, 'cmu_openpose_forward_nchw: input')!
	mut feat := bgr_nchw.clone()
	mut fh := h
	mut fw := w
	for i, l in model.stem {
		pn_check_cancelled(cancel_check, 'cmu_openpose_forward_nchw:stem')!
		feat, fh, fw = l.forward(feat, fh, fw)!
		pn_relu_inplace(mut feat)
		// Standard VGG19 MaxPool2d(2x2, stride=2) after conv1_2 (1), conv2_2 (3), conv3_4 (7).
		if i == 1 || i == 3 || i == 7 {
			feat, fh, fw = pn_maxpool2d_2x2_s2(feat, l.c_out, fh, fw)!
		}
	}
	mut paf_out := []f32{}
	mut hm_out := []f32{}
	for si, st in model.stages {
		pn_check_cancelled(cancel_check, 'cmu_openpose_forward_nchw:stage')!
		stage_in := if si == 0 {
			feat
		} else {
			pn_concat([paf_out, hm_out, feat])
		}
		paf_out, _, _ = pn_run_conv_seq(stage_in, fh, fw, st.paf, false)!
		pn_check_cancelled(cancel_check, 'cmu_openpose_forward_nchw:stage_hm')!
		hm_out, _, _ = pn_run_conv_seq(stage_in, fh, fw, st.hm, false)!
	}
	pn_check_finite(paf_out, 'cmu_openpose_forward_nchw: paf')!
	pn_check_finite(hm_out, 'cmu_openpose_forward_nchw: hm')!
	return hm_out, paf_out, fh, fw
}

pub fn cmu_openpose_rgb_to_bgr_nchw(rgb []u8, h int, w int) []f32 {
	hw := h * w
	mut bgr := []f32{len: 3 * hw}
	for i in 0 .. hw {
		base := i * 3
		bgr[i] = f32(rgb[base + 2]) / f32(256.0) - f32(0.5)
		bgr[hw + i] = f32(rgb[base + 1]) / f32(256.0) - f32(0.5)
		bgr[2 * hw + i] = f32(rgb[base]) / f32(256.0) - f32(0.5)
	}
	return bgr
}

// cmu_openpose_preprocess_rgb_with_opts runs CMU OpenPose Body18 inference and skeleton rasterization.
pub fn cmu_openpose_preprocess_rgb_with_opts(model &CmuOpenPoseWeights, rgb []u8, h int, w int, max_side int, peak_thresh f32, paf_thresh f32, min_valid int, min_score f32, opt PreprocCancelOpt) ![]u8 {
	cancel_check := opt.cancel_check
	if h <= 0 || w <= 0 || max_side < 8 || rgb.len != h * w * 3 {
		return error('cmu_openpose_preprocess_rgb: invalid args (${w}x${h}, max_side=${max_side})')
	}
	pn_check_cancelled(cancel_check, 'cmu_openpose_preprocess_rgb:init')!
	bgr := cmu_openpose_rgb_to_bgr_nchw(rgb, h, w)
	rh, rw := pn_resize_dims_mult(h, w, max_side, 8)
	inp := if rh != h || rw != w {
		pn_bilinear_resize_nchw(bgr, 3, h, w, rh, rw, false)!
	} else {
		bgr
	}
	hm_sm, paf_sm, fh, fw := cmu_openpose_forward_nchw(model, inp, rh, rw, opt)!
	hm_up := pn_bilinear_resize_nchw(hm_sm, openpose_hm_channels, fh, fw, rh, rw, false)!
	paf_up := pn_bilinear_resize_nchw(paf_sm, openpose_paf_channels, fh, fw, rh, rw, false)!
	peaks := pose_extract_peaks(hm_up, rh, rw, peak_thresh)!
	flat, persons := pose_associate_skeletons(peaks, paf_up, rh, rw, paf_thresh, min_valid,
		min_score)!
	min_dim := if h < w { h } else { w }
	stick_r := if min_dim / 128 > 2 { min_dim / 128 } else { 2 }
	return pose_rasterize_skeletons(flat, persons, h, w, f32(h) / f32(rh), f32(w) / f32(rw),
		stick_r, stick_r)
}

// cmu_openpose_preprocess_rgb runs CMU OpenPose Body18 inference with canonical defaults onto an h*w RGB8 canvas.
pub fn cmu_openpose_preprocess_rgb(model &CmuOpenPoseWeights, rgb []u8, h int, w int, opt PreprocCancelOpt) ![]u8 {
	return cmu_openpose_preprocess_rgb_with_opts(model, rgb, h, w, openpose_default_max_side,
		openpose_default_peak_thresh, openpose_default_paf_thresh, openpose_default_min_valid,
		openpose_default_min_score, opt)
}

// SegFormerB0Config describes the MiT-B0 encoder and MLP decode head architecture.
pub struct SegFormerB0Config {
pub:
	dims        [4]int = [32, 64, 160, 256]!
	depths      [4]int = [2, 2, 2, 2]!
	num_heads   [4]int = [1, 2, 5, 8]!
	sr_ratios   [4]int = [8, 4, 2, 1]!
	patch_k     [4]int = [7, 3, 3, 3]!
	patch_s     [4]int = [4, 2, 2, 2]!
	patch_p     [4]int = [3, 1, 1, 1]!
	mlp_ratio   int    = 4
	dec_dim     int    = 256
	num_classes int    = 150
	eps         f32    = 1e-5
}

// segformer_b0_ade20k_config returns the canonical SegFormer-B0 ADE20K architecture config.
pub fn segformer_b0_ade20k_config() SegFormerB0Config {
	return SegFormerB0Config{}
}

struct SfPatchEmbed {
	conv PnConvLayer
	ln   PnPair
}

struct SfBlock {
	ln1    PnPair
	q      PnPair
	kv     PnPair
	proj   PnPair
	sr     PnConvLayer
	sr_ln  PnPair
	has_sr bool
	ln2    PnPair
	fc1    PnPair
	dw     PnConvLayer
	fc2    PnPair
}

struct SfStage {
	patch  SfPatchEmbed
	blocks []SfBlock
	norm   PnPair
}

// SegFormerB0Weights holds validated SegFormer-B0 ADE20K weights loaded from safetensors.
pub struct SegFormerB0Weights {
	stages [4]SfStage
	dec_c  [4]PnPair
	fuse   PnConvLayer
	cls    PnConvLayer
pub:
	cfg SegFormerB0Config
}

fn pn_load_pair_flat(hdr &core.SafetensorsHeader, w_key string, b_key string, w_shape []i64, b_len int) !PnPair {
	return PnPair{
		w: pn_load_tensor(hdr, w_key, w_shape)!
		b: pn_load_tensor(hdr, b_key, [i64(b_len)])!
	}
}

fn pn_load_conv_flat(hdr &core.SafetensorsHeader, w_key string, b_key string, c_in int, c_out int, k int, stride int, pad int, groups int) !PnConvLayer {
	return PnConvLayer{
		weight: pn_load_tensor(hdr, w_key, [i64(c_out), i64(c_in / groups), i64(k), i64(k)])!
		bias:   pn_load_tensor(hdr, b_key, [i64(c_out)])!
		c_in:   c_in
		c_out:  c_out
		k:      k
		stride: stride
		pad:    pad
		groups: groups
	}
}

// validate_segformer_model_header performs fast header-only structural checks on a SegFormer-B0 safetensors file.
pub fn validate_segformer_model_header(path string) ! {
	hdr := core.read_safetensors_header(path)!
	for key in ['enc.patch.0.weight', 'dec.c.0.weight', 'dec.fuse.weight', 'dec.cls.weight'] {
		if key !in hdr.tensors {
			return error('preproc_runtime: missing ${key} in ${path}')
		}
	}
	cls_meta := hdr.tensors['dec.cls.weight'] or {
		return error('preproc_runtime: missing dec.cls.weight in ${path}')
	}
	if cls_meta.shape.len != 4 || cls_meta.shape[0] <= 0 || cls_meta.shape[0] > 150 {
		return error('preproc_runtime: invalid dec.cls.weight shape=${cls_meta.shape} in ${path}')
	}
}

// load_segformer_b0_weights_with_config strictly loads SegFormer-B0 weights matching cfg.
pub fn load_segformer_b0_weights_with_config(path string, cfg &SegFormerB0Config) !SegFormerB0Weights {
	if cfg.mlp_ratio <= 0 || cfg.dec_dim <= 0 || cfg.num_classes <= 0 || cfg.num_classes > 150
		|| !core.is_finite_f32(cfg.eps) || cfg.eps <= 0.0 {
		return error('load_segformer_b0_weights: invalid SegFormerB0Config')
	}
	for s in 0 .. 4 {
		if cfg.dims[s] <= 0 || cfg.depths[s] <= 0 || cfg.num_heads[s] <= 0
			|| cfg.dims[s] % cfg.num_heads[s] != 0 || cfg.sr_ratios[s] <= 0
			|| cfg.patch_k[s] <= 0 || cfg.patch_s[s] <= 0 || cfg.patch_p[s] < 0 {
			return error('load_segformer_b0_weights: invalid stage ${s} config')
		}
	}
	hdr := core.read_safetensors_header(path)!
	mut stages := [4]SfStage{}
	mut dec_c := [4]PnPair{}
	mut in_c := 3
	for s in 0 .. 4 {
		d := cfg.dims[s]
		mlp_d := d * cfg.mlp_ratio
		sr := cfg.sr_ratios[s]
		pp := 'enc.patch.${s}'
		patch := SfPatchEmbed{
			conv: pn_load_conv(&hdr, pp, in_c, d, cfg.patch_k[s], cfg.patch_s[s], cfg.patch_p[s],
				1, true, false)!
			ln:   pn_load_pair_flat(&hdr, '${pp}.ln_w', '${pp}.ln_b', [i64(d)], d)!
		}
		mut blocks := []SfBlock{cap: cfg.depths[s]}
		for b in 0 .. cfg.depths[s] {
			bp := 'enc.stage.${s}.blk.${b}'
			has_sr := sr > 1
			sr_conv := if has_sr {
				pn_load_conv_flat(&hdr, '${bp}.sr_w', '${bp}.sr_b', d, d, sr, sr, 0, 1)!
			} else {
				PnConvLayer{}
			}
			sr_ln := if has_sr {
				pn_load_pair_flat(&hdr, '${bp}.sr_ln_w', '${bp}.sr_ln_b', [i64(d)], d)!
			} else {
				PnPair{}
			}
			blocks << SfBlock{
				ln1:    pn_load_pair_flat(&hdr, '${bp}.ln1_w', '${bp}.ln1_b', [i64(d)], d)!
				q:      pn_load_pair_flat(&hdr, '${bp}.q_w', '${bp}.q_b', [i64(d), i64(d)], d)!
				kv:     pn_load_pair_flat(&hdr, '${bp}.kv_w', '${bp}.kv_b', [
					i64(2 * d),
					i64(d),
				],
					2 * d)!
				proj:   pn_load_pair_flat(&hdr, '${bp}.proj_w', '${bp}.proj_b', [
					i64(d),
					i64(d),
				],
					d)!
				sr:     sr_conv
				sr_ln:  sr_ln
				has_sr: has_sr
				ln2:    pn_load_pair_flat(&hdr, '${bp}.ln2_w', '${bp}.ln2_b', [i64(d)], d)!
				fc1:    pn_load_pair_flat(&hdr, '${bp}.fc1_w', '${bp}.fc1_b', [
					i64(mlp_d),
					i64(d),
				],
					mlp_d)!
				dw:     pn_load_conv_flat(&hdr, '${bp}.dw_w', '${bp}.dw_b', mlp_d, mlp_d, 3, 1, 1,
					mlp_d)!
				fc2:    pn_load_pair_flat(&hdr, '${bp}.fc2_w', '${bp}.fc2_b', [i64(d), i64(mlp_d)],
					d)!
			}
		}
		stages[s] = SfStage{
			patch:  patch
			blocks: blocks
			norm:   pn_load_pair(&hdr, 'enc.norm.${s}', [i64(d)], d)!
		}
		dec_c[s] = pn_load_pair(&hdr, 'dec.c.${s}', [i64(cfg.dec_dim), i64(d)], cfg.dec_dim)!
		in_c = d
	}
	return SegFormerB0Weights{
		cfg:    *cfg
		stages: stages
		dec_c:  dec_c
		fuse:   pn_load_conv(&hdr, 'dec.fuse', 4 * cfg.dec_dim, cfg.dec_dim, 1, 1, 0, 1, true,
			false)!
		cls:    pn_load_conv(&hdr, 'dec.cls', cfg.dec_dim, cfg.num_classes, 1, 1, 0, 1, true,
			false)!
	}
}

// load_segformer_b0_weights loads canonical SegFormer-B0 ADE20K weights from safetensors.
pub fn load_segformer_b0_weights(path string) !SegFormerB0Weights {
	cfg := segformer_b0_ade20k_config()
	return load_segformer_b0_weights_with_config(path, &cfg)
}

fn segformer_block_forward(tokens []f32, h int, w int, dim int, num_heads int, sr_ratio int, blk &SfBlock, eps f32) ![]f32 {
	n_tok := h * w
	x_norm := pn_layernorm_rows(tokens, n_tok, dim, blk.ln1.w, blk.ln1.b, eps)!
	q := pn_linear_rows(x_norm, n_tok, dim, blk.q.w, blk.q.b, dim)!
	mut kv_in := x_norm.clone()
	mut n_kv := n_tok
	if blk.has_sr && sr_ratio > 1 && h >= sr_ratio && w >= sr_ratio {
		x_nchw := pn_tokens_to_nchw(x_norm, h, w, dim)
		sr_nchw, sh, sw := blk.sr.forward(x_nchw, h, w)!
		n_kv = sh * sw
		sr_tok := pn_nchw_to_tokens(sr_nchw, dim, sh, sw)
		kv_in = pn_layernorm_rows(sr_tok, n_kv, dim, blk.sr_ln.w, blk.sr_ln.b, eps)!
	}
	kv := pn_linear_rows(kv_in, n_kv, dim, blk.kv.w, blk.kv.b, 2 * dim)!
	mut attn := []f32{len: n_tok * dim}
	k_ptr := &f32(kv.data)
	v_ptr := unsafe { k_ptr + dim }
	rc := cpu_ops.preproc_mhsa_f32(&f32(q.data), i32(dim), k_ptr, i32(2 * dim), v_ptr, i32(2 * dim),
		i32(n_tok), i32(n_kv), i32(dim), i32(num_heads), &f32(attn.data))
	if rc != 0 {
		return error('segformer_block_forward: mhsa failed rc=${rc}')
	}
	mut x := tokens.clone()
	attn_out := pn_linear_rows(attn, n_tok, dim, blk.proj.w, blk.proj.b, dim)!
	pn_add_inplace(mut x, attn_out)!
	mlp_d := blk.fc1.w.len / dim
	y := pn_layernorm_rows(x, n_tok, dim, blk.ln2.w, blk.ln2.b, eps)!
	h1 := pn_linear_rows(y, n_tok, dim, blk.fc1.w, blk.fc1.b, mlp_d)!
	dw_nchw, _, _ := blk.dw.forward(pn_tokens_to_nchw(h1, h, w, mlp_d), h, w)!
	mut h_act := pn_nchw_to_tokens(dw_nchw, mlp_d, h, w)
	pn_gelu_inplace(mut h_act)
	mlp_out := pn_linear_rows(h_act, n_tok, mlp_d, blk.fc2.w, blk.fc2.b, dim)!
	pn_add_inplace(mut x, mlp_out)!
	return x
}

// segformer_b0_forward_nchw runs the 4-stage MiT-B0 encoder and MLP decode head, returning [num_classes, H/4, W/4] logits.
pub fn segformer_b0_forward_nchw(model &SegFormerB0Weights, nchw []f32, h int, w int, opt PreprocCancelOpt) !([]f32, int, int) {
	cancel_check := opt.cancel_check
	cfg := &model.cfg
	if h < 32 || w < 32 || nchw.len != 3 * h * w {
		return error('segformer_b0_forward_nchw: invalid input shape for ${w}x${h}')
	}
	pn_check_cancelled(cancel_check, 'segformer_b0_forward_nchw:init')!
	pn_check_finite(nchw, 'segformer_b0_forward_nchw: input')!
	mut cur := nchw.clone()
	mut ch := h
	mut cw := w
	mut stage_feats := [][]f32{len: 4}
	mut stage_h := [4]int{}
	mut stage_w := [4]int{}
	for s in 0 .. 4 {
		pn_check_cancelled(cancel_check, 'segformer_b0_forward_nchw:stage')!
		st := &model.stages[s]
		d := cfg.dims[s]
		p_nchw, ph, pw := st.patch.conv.forward(cur, ch, cw)!
		mut tok := pn_layernorm_rows(pn_nchw_to_tokens(p_nchw, d, ph, pw), ph * pw, d, st.patch.ln.w,
			st.patch.ln.b, cfg.eps)!
		for bi in 0 .. st.blocks.len {
			pn_check_cancelled(cancel_check, 'segformer_b0_forward_nchw:stage_blk')!
			tok = segformer_block_forward(tok, ph, pw, d, cfg.num_heads[s], cfg.sr_ratios[s],
				&st.blocks[bi], cfg.eps)!
		}
		tok = pn_layernorm_rows(tok, ph * pw, d, st.norm.w, st.norm.b, cfg.eps)!
		cur = pn_tokens_to_nchw(tok, ph, pw, d)
		ch = ph
		cw = pw
		stage_feats[s] = cur
		stage_h[s] = ph
		stage_w[s] = pw
	}
	target_h := stage_h[0]
	target_w := stage_w[0]
	mut up := [][]f32{len: 4}
	for s in 0 .. 4 {
		pn_check_cancelled(cancel_check, 'segformer_b0_forward_nchw:decode')!
		tok_s := pn_nchw_to_tokens(stage_feats[s], cfg.dims[s], stage_h[s], stage_w[s])
		proj_tok := pn_linear_rows(tok_s, stage_h[s] * stage_w[s], cfg.dims[s], model.dec_c[s].w,
			model.dec_c[s].b, cfg.dec_dim)!
		proj_nchw := pn_tokens_to_nchw(proj_tok, stage_h[s], stage_w[s], cfg.dec_dim)
		up[s] = pn_bilinear_resize_nchw(proj_nchw, cfg.dec_dim, stage_h[s], stage_w[s], target_h,
			target_w, false)!
	}
	pn_check_cancelled(cancel_check, 'segformer_b0_forward_nchw:fuse')!
	// HF SegformerDecodeHead concatenates projected features in reverse stage order [c3, c2, c1, c0].
	fused_in := pn_concat([up[3], up[2], up[1], up[0]])
	mut fused, fh, fw := model.fuse.forward(fused_in, target_h, target_w)!
	pn_relu_inplace(mut fused)
	logits, lh, lw := model.cls.forward(fused, fh, fw)!
	pn_check_finite(logits, 'segformer_b0_forward_nchw: logits')!
	return logits, lh, lw
}

// seg_argmax_upscale_nearest_rgb computes per-pixel argmax at logit resolution (lh, lw)
// and nearest-neighbor upscales the resulting class-ID map to (h, w) RGB8 without
// allocating full-resolution [num_classes, h, w] float32 logits.
pub fn seg_argmax_upscale_nearest_rgb(logits []f32, num_classes int, lh int, lw int, h int, w int) ![]u8 {
	if num_classes <= 0 || num_classes > 150 || lh <= 0 || lw <= 0 || h <= 0 || w <= 0
		|| logits.len != num_classes * lh * lw {
		return error('seg_argmax_upscale_nearest_rgb: invalid dims')
	}
	pn_check_finite(logits, 'seg_argmax_upscale_nearest_rgb')!
	lhw := lh * lw
	mut cls_sm := []u8{len: lhw}
	for i in 0 .. lhw {
		mut best_c := 0
		mut best_v := logits[i]
		for c in 1 .. num_classes {
			v := logits[c * lhw + i]
			if v > best_v {
				best_c = c
				best_v = v
			}
		}
		cls_sm[i] = u8(best_c)
	}
	pal := seg_palette_150()
	mut out := []u8{len: h * w * 3}
	// Precompute the horizontal nearest-neighbour source map once (O(w) integer
	// divisions instead of O(h*w)), and render each source row of palette RGB
	// once before copying it to every output row that samples it (lh rows of
	// w*3 bytes instead of h*w palette lookups).
	mut x_map := []int{len: w}
	for ox in 0 .. w {
		x_map[ox] = int((i64(ox) * i64(lw)) / i64(w))
	}
	mut row := []u8{len: w * 3}
	mut last_sy := -1
	row_bytes := w * 3
	for oy in 0 .. h {
		sy := int((i64(oy) * i64(lh)) / i64(h))
		if sy != last_sy {
			src_row := sy * lw
			for ox in 0 .. w {
				rgb := pal[cls_sm[src_row + x_map[ox]]]
				off := ox * 3
				row[off] = rgb[0]
				row[off + 1] = rgb[1]
				row[off + 2] = rgb[2]
			}
			last_sy = sy
		}
		dst := oy * row_bytes
		copy(mut out[dst..dst + row_bytes], row)
	}
	return out
}

// segformer_b0_preprocess_rgb_with_max_side runs SegFormer-B0 ADE20K segmentation and renders the 150-class RGB palette.
pub fn segformer_b0_preprocess_rgb_with_max_side(model &SegFormerB0Weights, rgb []u8, h int, w int, max_side int, opt PreprocCancelOpt) ![]u8 {
	cancel_check := opt.cancel_check
	if h <= 0 || w <= 0 || max_side < 32 || rgb.len != h * w * 3 {
		return error('segformer_b0_preprocess_rgb: invalid args (${w}x${h}, max_side=${max_side})')
	}
	pn_check_cancelled(cancel_check, 'segformer_b0_preprocess_rgb:init')!
	hw := h * w
	mut nchw := []f32{len: 3 * hw}
	for i in 0 .. hw {
		for ch in 0 .. 3 {
			nchw[ch * hw + i] = (f32(rgb[i * 3 + ch]) / 255.0 - segformer_imagenet_mean[ch]) / segformer_imagenet_std[ch]
		}
	}
	rh, rw := pn_resize_dims_mult(h, w, max_side, 32)
	inp := if rh != h || rw != w {
		pn_bilinear_resize_nchw(nchw, 3, h, w, rh, rw, false)!
	} else {
		nchw
	}
	logits_sm, lh, lw := segformer_b0_forward_nchw(model, inp, rh, rw, opt)!
	return seg_argmax_upscale_nearest_rgb(logits_sm, model.cfg.num_classes, lh, lw, h, w)
}

// segformer_b0_preprocess_rgb runs SegFormer-B0 ADE20K segmentation with canonical max_side=256.
pub fn segformer_b0_preprocess_rgb(model &SegFormerB0Weights, rgb []u8, h int, w int, opt PreprocCancelOpt) ![]u8 {
	return segformer_b0_preprocess_rgb_with_max_side(model, rgb, h, w, segformer_default_max_side,
		opt)
}
