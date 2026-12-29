module preproc

import diffusion.core

// Packed 0xRRGGBB triples for the standard 150-class indoor/outdoor scene palette.
const seg_palette_rgb = [u32(0x787878), 0xb47878, 0x06e6e6, 0x503232, 0x04c803, 0x787850, 0x8c8c8c,
	0xcc05ff, 0xe6e6e6, 0x04fa07, 0xe005ff, 0xebff07, 0x96053d, 0x787846, 0x08ff33, 0xff0652, 0x8fff8c,
	0xccff04, 0xff3307, 0xcc4603, 0x0066c8, 0x3de6fa, 0xff0633, 0x0b66ff, 0xff0747, 0xff09e0, 0x0907e6,
	0xdcdcdc, 0xff095c, 0x7009ff, 0x08ffd6, 0x07ffe0, 0xffb806, 0x0aff47, 0xff290a, 0x07ffff, 0xe0ff08,
	0x6608ff, 0xff3d06, 0xffc207, 0xff7a08, 0x00ff14, 0xff0829, 0xff0599, 0x0633ff, 0xeb0cff, 0xa09614,
	0x00a3ff, 0x8c8c8c, 0xfa0a0f, 0x14ff00, 0x1fff00, 0xff1f00, 0xffe000, 0x99ff00, 0x0000ff, 0xff4700,
	0x00ebff, 0x00adff, 0x1f00ff, 0x0bc8c8, 0xff5200, 0x00fff5, 0x003dff, 0x00ff70, 0x00ff85, 0xff0000,
	0xffa300, 0xff6600, 0xc2ff00, 0x008fff, 0x33ff00, 0x0052ff, 0x00ff29, 0x00ffad, 0x0a00ff, 0xadff00,
	0x00ff99, 0xff5c00, 0xff00ff, 0xff00f5, 0xff0066, 0xffad00, 0xff0014, 0xffb8b8, 0x001fff, 0x00ff3d,
	0x0047ff, 0xff00cc, 0x00ffc2, 0x00ff52, 0x000aff, 0x0070ff, 0x3300ff, 0x00c2ff, 0x007aff, 0x00ffa3,
	0xff9900, 0x00ff0a, 0xff7000, 0x8fff00, 0x5200ff, 0xa3ff00, 0xffeb00, 0x08b8aa, 0x8500ff, 0x00ff5c,
	0xb800ff, 0xff001f, 0x00b8ff, 0x00d6ff, 0xff0070, 0x5cff00, 0x00e0ff, 0x70e0ff, 0x46b8a0, 0xa300ff,
	0x9900ff, 0x47ff00, 0xff00a3, 0xffcc00, 0xff008f, 0x00ffeb, 0x85ff00, 0xff00eb, 0xf500ff, 0xff007a,
	0xfff500, 0x0abed4, 0xd6ff00, 0x00ccff, 0x1400ff, 0xffff00, 0x0099ff, 0x0029ff, 0x00ffcc, 0x2900ff,
	0x29ff00, 0xad00ff, 0x00f5ff, 0x4700ff, 0x7a00ff, 0x00ffb8, 0x005cff, 0xb8ff00, 0x0085ff, 0xffd600,
	0x19c2c2, 0x66ff00, 0x5c00ff]

// seg_palette_150 returns the standard 150-class indoor/outdoor scene RGB color table.
pub fn seg_palette_150() [150][3]u8 {
	mut pal := [150][3]u8{}
	for i in 0 .. 150 {
		pal[i] = pn_unpack_rgb(seg_palette_rgb[i])
	}
	return pal
}

// seg_mask_to_rgb renders a class-index mask [h*w] into RGB8 using seg_palette_150.
pub fn seg_mask_to_rgb(mask []int, h int, w int) ![]u8 {
	if h <= 0 || w <= 0 || mask.len != h * w {
		return error('seg_mask_to_rgb: invalid mask length ${mask.len} for ${w}x${h}')
	}
	pal := seg_palette_150()
	mut out := []u8{len: mask.len * 3}
	for i, cls in mask {
		if cls < 0 || cls >= 150 {
			return error('seg_mask_to_rgb: class index ${cls} out of [0, 149]')
		}
		rgb := pal[cls]
		out[i * 3], out[i * 3 + 1], out[i * 3 + 2] = rgb[0], rgb[1], rgb[2]
	}
	return out
}

// seg_argmax_to_rgb computes per-pixel argmax over class logits and renders RGB8.
pub fn seg_argmax_to_rgb(logits []f32, num_classes int, h int, w int) ![]u8 {
	if num_classes <= 0 || num_classes > 150 || h <= 0 || w <= 0 || logits.len != num_classes * h * w {
		return error('seg_argmax_to_rgb: invalid logits shape')
	}
	pn_check_finite(logits, 'seg_argmax_to_rgb')!
	hw, mut out := h * w, []u8{len: h * w * 3}
	for i in 0 .. hw {
		mut best_c, mut best_v := 0, logits[i]
		for c in 1 .. num_classes {
			if logits[c * hw + i] > best_v {
				best_c, best_v = c, logits[c * hw + i]
			}
		}
		rgb := pn_unpack_rgb(seg_palette_rgb[best_c])
		out[i * 3], out[i * 3 + 1], out[i * 3 + 2] = rgb[0], rgb[1], rgb[2]
	}
	return out
}

// 5. Semantic Segmentation: Pyramid Pooling + FPN Head + 150-Class Palette.

pub struct SegHeadConfig {
pub:
	in_channels []int
	fpn_dim     int = 64
	num_classes int = 150
	eps         f32 = 1e-5
}

pub struct SegHeadWeights {
	cfg            SegHeadConfig
	ppm_convs      []PnConvBn
	ppm_bottleneck PnConvBn
	lat_convs      []PnConvBn
	fpn_convs      []PnConvBn
	fpn_bottleneck PnConvBn
	cls_conv       PnConvLayer
}

const seg_pool_bins = [1, 2, 3, 6]

// load_seg_head_weights strictly loads pyramid-pooling + FPN segmentation head weights.
pub fn load_seg_head_weights(path string, cfg SegHeadConfig) !SegHeadWeights {
	if cfg.in_channels.len < 2 || cfg.fpn_dim <= 0 || cfg.num_classes <= 0 || cfg.num_classes > 150 {
		return error('load_seg_head_weights: invalid SegHeadConfig')
	}
	for c in cfg.in_channels {
		if c <= 0 {
			return error('load_seg_head_weights: in_channels must all be > 0')
		}
	}
	hdr := core.read_safetensors_header(path)!
	top_c, fd, n_lat := cfg.in_channels[cfg.in_channels.len - 1], cfg.fpn_dim, cfg.in_channels.len - 1
	mut ppm_convs := []PnConvBn{cap: seg_pool_bins.len}
	for i in 0 .. seg_pool_bins.len {
		ppm_convs << pn_load_conv_bn(&hdr, 'seg.ppm.${i}', top_c, fd, 1, 1, 0, 1, cfg.eps)!
	}
	mut lat_convs := []PnConvBn{cap: n_lat}
	mut fpn_convs := []PnConvBn{cap: n_lat}
	for i in 0 .. n_lat {
		lat_convs << pn_load_conv_bn(&hdr, 'seg.lat.${i}', cfg.in_channels[i], fd, 1, 1, 0, 1, cfg.eps)!
		fpn_convs << pn_load_conv_bn(&hdr, 'seg.fpn.${i}', fd, fd, 3, 1, 1, 1, cfg.eps)!
	}
	return SegHeadWeights{
		cfg:            cfg
		ppm_convs:      ppm_convs
		ppm_bottleneck: pn_load_conv_bn(&hdr, 'seg.ppm_bottleneck', top_c + seg_pool_bins.len * fd, fd, 3, 1, 1, 1, cfg.eps)!
		lat_convs:      lat_convs
		fpn_convs:      fpn_convs
		fpn_bottleneck: pn_load_conv_bn(&hdr, 'seg.fpn_bottleneck', cfg.in_channels.len * fd, fd, 3, 1, 1, 1, cfg.eps)!
		cls_conv:       pn_load_conv(&hdr, 'seg.cls', fd, cfg.num_classes, 1, 1, 0, 1, true, false)!
	}
}

// seg_head_forward runs PPM (bins 1,2,3,6) + FPN top-down fusion + classifier logits head.
pub fn seg_head_forward(model &SegHeadWeights, features [][]f32, heights []int, widths []int) !([]f32, int, int) {
	n := model.cfg.in_channels.len
	if features.len != n || heights.len != n || widths.len != n {
		return error('seg_head_forward: expected ${n} pyramid levels')
	}
	for i in 0 .. n {
		if heights[i] <= 0 || widths[i] <= 0 || features[i].len != model.cfg.in_channels[i] * heights[i] * widths[i] {
			return error('seg_head_forward: feature level ${i} shape mismatch')
		}
		pn_check_finite(features[i], 'seg_head_forward: level')!
	}
	top_h, top_w, top_c := heights[n - 1], widths[n - 1], model.cfg.in_channels[n - 1]
	mut ppm_parts := [features[n - 1]]
	for i, bin in seg_pool_bins {
		pooled := pn_adaptive_avg_pool2d(features[n - 1], top_c, top_h, top_w, bin, bin)!
		co, _, _ := model.ppm_convs[i].forward(pooled, bin, bin, false, true)!
		ppm_parts << pn_bilinear_resize_nchw(co, model.cfg.fpn_dim, bin, bin, top_h, top_w, false)!
	}
	ppm_out, _, _ := model.ppm_bottleneck.forward(pn_concat(ppm_parts), top_h, top_w, false, true)!
	mut laterals := [][]f32{len: n}
	for i in 0 .. n - 1 {
		laterals[i], _, _ = model.lat_convs[i].forward(features[i], heights[i], widths[i], false, true)!
	}
	laterals[n - 1] = ppm_out
	for i := n - 2; i >= 0; i-- {
		pn_add_inplace(mut laterals[i], pn_bilinear_resize_nchw(laterals[i + 1], model.cfg.fpn_dim, heights[i + 1], widths[i + 1], heights[i], widths[i], false)!)!
	}
	h0, w0 := heights[0], widths[0]
	mut fpn_parts := [][]f32{cap: n}
	for i in 0 .. n {
		src, sh, sw := if i < n - 1 {
			f, _, _ := model.fpn_convs[i].forward(laterals[i], heights[i], widths[i], false, true)!
			f, heights[i], widths[i]
		} else {
			laterals[n - 1], top_h, top_w
		}
		fpn_parts << pn_bilinear_resize_nchw(src, model.cfg.fpn_dim, sh, sw, h0, w0, false)!
	}
	fused, _, _ := model.fpn_bottleneck.forward(pn_concat(fpn_parts), h0, w0, false, true)!
	logits, oh, ow := model.cls_conv.forward(fused, h0, w0)!
	pn_check_finite(logits, 'seg_head_forward: logits')!
	return logits, oh, ow
}
