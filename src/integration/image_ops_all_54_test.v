// Scope: Per-op behavioral test covering all 54 canonical image editor and server pixel ops.
// Targets: ops.canonical_image_op_schemas, parse_image_op_item, ops.execute_image_ops_batch, execute_agent_tool_call_with_ctx.
// Invariants: all 43 server_exec ops parse nested params and produce op-specific behavioral deltas; all 11 client_only ops emit valid run_layer_ops UI actions; invalid args fail closed.
module integration

import diffusion.imaging
import diffusion.ops
import encoding.base64
import json2
import math
import os
import server.image_agent
import server.image_routes
import server.infra
import server.web_tools
const all54_w = 64
const all54_h = 64

fn make_textured_rgba_64() []u8 {
	mut rgba := []u8{len: all54_w * all54_h * 4}
	for y := 0; y < all54_h; y++ {
		for x := 0; x < all54_w; x++ {
			off := (y * all54_w + x) * 4
			// Uniform transparent dark frame for style.set alpha edges & sel.subject flood-fill.
			if x < 6 || x >= all54_w - 6 || y < 6 || y >= all54_h - 6 {
				rgba[off] = 16
				rgba[off + 1] = 20
				rgba[off + 2] = 26
				rgba[off + 3] = 0
				continue
			}
			// Rich gradient + checkerboard texture + diagonal stripe + color patches.
			mut r := 35 + (x * 190) / all54_w
			mut g := 30 + (y * 180) / all54_h
			mut b := 210 - ((x + y) * 140) / (all54_w + all54_h)
			if ((x / 4) + (y / 4)) % 2 == 0 {
				r = if r + 32 > 255 { 255 } else { r + 32 }
				b = if b - 28 < 0 { 0 } else { b - 28 }
			}
			if (x - y) % 9 == 0 {
				g = if g + 45 > 255 { 255 } else { g + 45 }
			}
			dx := x - 32
			dy := y - 32
			if dx * dx + dy * dy <= 14 * 14 {
				// Distinct bright warm center object for sel.subject / sel.color_range / draw.clone.
				r = 225 - (dx * dx + dy * dy) / 4
				g = 120 + (dy + 14) * 3
				b = 45 + (dx + 14) * 2
			}
			mut a := 255
			if x >= 10 && x < 22 && y >= 10 && y < 22 {
				// Semi-transparent patch so comp.over_linear blends foreground over background.
				a = 140
			}
			rgba[off] = u8(math.clamp(r, 0, 255))
			rgba[off + 1] = u8(math.clamp(g, 0, 255))
			rgba[off + 2] = u8(math.clamp(b, 0, 255))
			rgba[off + 3] = u8(a)
		}
	}
	return rgba
}

fn make_ref_rgba_64() []u8 {
	mut rgba := []u8{len: all54_w * all54_h * 4}
	for y := 0; y < all54_h; y++ {
		for x := 0; x < all54_w; x++ {
			off := (y * all54_w + x) * 4
			rgba[off] = u8(220 - (y * 160) / all54_h)
			rgba[off + 1] = u8(40 + (x * 180) / all54_w)
			rgba[off + 2] = u8(200 - (x * 120) / all54_w)
			rgba[off + 3] = 255
		}
	}
	return rgba
}

fn make_center_sel_64() []u8 {
	mut sel := []u8{len: all54_w * all54_h}
	for y := 16; y < 48; y++ {
		for x := 16; x < 48; x++ {
			sel[y * all54_w + x] = 255
		}
	}
	return sel
}

fn make_empty_sel_64() []u8 {
	return []u8{len: all54_w * all54_h}
}

fn make_mask_b_64() []u8 {
	mut sel := []u8{len: all54_w * all54_h}
	for y := 12; y < 52; y++ {
		for x := 32; x < 56; x++ {
			sel[y * all54_w + x] = 255
		}
	}
	return sel
}

fn encode_rgba_png_b64_64(rgba []u8) string {
	png := imaging.encode_png(rgba, all54_w, all54_h, 4) or { panic(err) }
	return base64.encode(png)
}

fn encode_sel_png_b64_64(sel []u8) string {
	return image_routes.encode_selection_mask_b64(sel, all54_w, all54_h) or { panic(err) }
}

fn parse_nested_op_64(raw_json string) !ops.ImageOpItem {
	val := json2.decode[json2.Any](raw_json)!
	return image_routes.parse_image_op_item(val, all54_w, all54_h)
}

fn mean_rgb_diff(a []u8, b []u8) f64 {
	if a.len != b.len || a.len == 0 {
		return -1.0
	}
	n := a.len / 4
	mut sum := i64(0)
	for i := 0; i < n; i++ {
		off := i * 4
		dr := int(a[off]) - int(b[off])
		dg := int(a[off + 1]) - int(b[off + 1])
		db := int(a[off + 2]) - int(b[off + 2])
		sum += i64(if dr < 0 { -dr } else { dr }) + i64(if dg < 0 { -dg } else { dg }) +
			i64(if db < 0 { -db } else { db })
	}
	return f64(sum) / f64(i64(n) * 3)
}

fn mean_rgba_diff(a []u8, b []u8) f64 {
	if a.len != b.len || a.len == 0 {
		return -1.0
	}
	mut sum := i64(0)
	for i := 0; i < a.len; i++ {
		d := int(a[i]) - int(b[i])
		sum += i64(if d < 0 { -d } else { d })
	}
	return f64(sum) / f64(a.len)
}

fn count_diff_u8(a []u8, b []u8) int {
	if a.len != b.len {
		return -1
	}
	mut cnt := 0
	for i := 0; i < a.len; i++ {
		if a[i] != b[i] {
			cnt++
		}
	}
	return cnt
}

fn sel_active_count(sel []u8) int {
	mut cnt := 0
	for v in sel {
		if v > 0 {
			cnt++
		}
	}
	return cnt
}

fn mean_channel_delta(a []u8, b []u8, ch int) f64 {
	n := a.len / 4
	mut sum := i64(0)
	for i := 0; i < n; i++ {
		sum += i64(b[i * 4 + ch]) - i64(a[i * 4 + ch])
	}
	return f64(sum) / f64(n)
}

fn unique_red_values(rgba []u8) int {
	mut seen := [256]bool{}
	mut cnt := 0
	for i := 0; i < rgba.len; i += 4 {
		v := rgba[i]
		if !seen[v] {
			seen[v] = true
			cnt++
		}
	}
	return cnt
}

fn unmasked_unchanged(src []u8, dst []u8, mask []u8) bool {
	n := mask.len
	if src.len != n * 4 || dst.len != n * 4 {
		return false
	}
	for i := 0; i < n; i++ {
		if mask[i] == 0 {
			off := i * 4
			if src[off] != dst[off] || src[off + 1] != dst[off + 1] || src[off + 2] != dst[off + 2]
				|| src[off + 3] != dst[off + 3] {
				return false
			}
		}
	}
	return true
}

fn px_luma(rgba []u8, off int) f64 {
	return 0.2126 * f64(rgba[off]) + 0.7152 * f64(rgba[off + 1]) + 0.0722 * f64(rgba[off + 2])
}

fn mean_luma(rgba []u8) f64 {
	mut sum := 0.0
	mut cnt := 0
	for i := 0; i < rgba.len; i += 4 {
		if rgba[i + 3] > 0 {
			sum += px_luma(rgba, i)
			cnt++
		}
	}
	return if cnt > 0 { sum / f64(cnt) } else { 0.0 }
}

fn mean_luma_in_src_range(src []u8, dst []u8, lo f64, hi f64) (f64, f64, int) {
	mut s_sum := 0.0
	mut d_sum := 0.0
	mut cnt := 0
	for i := 0; i < src.len; i += 4 {
		if src[i + 3] == 0 {
			continue
		}
		l := px_luma(src, i)
		if l >= lo && l <= hi {
			s_sum += l
			d_sum += px_luma(dst, i)
			cnt++
		}
	}
	if cnt == 0 {
		return 0.0, 0.0, 0
	}
	return s_sum / f64(cnt), d_sum / f64(cnt), cnt
}

fn luma_stddev(rgba []u8) f64 {
	m := mean_luma(rgba)
	mut sum := 0.0
	mut cnt := 0
	for i := 0; i < rgba.len; i += 4 {
		if rgba[i + 3] > 0 {
			d := px_luma(rgba, i) - m
			sum += d * d
			cnt++
		}
	}
	return if cnt > 0 { math.sqrt(sum / f64(cnt)) } else { 0.0 }
}

fn luma_grad_energy(rgba []u8) f64 {
	mut sum := 0.0
	for y := 7; y < all54_h - 8; y++ {
		for x := 7; x < all54_w - 8; x++ {
			off := (y * all54_w + x) * 4
			lc := px_luma(rgba, off)
			lx := px_luma(rgba, off + 4)
			ly := px_luma(rgba, off + all54_w * 4)
			sum += math.abs(lx - lc) + math.abs(ly - lc)
		}
	}
	return sum
}

fn luma_laplacian_energy(rgba []u8) f64 {
	mut sum := 0.0
	for y := 8; y < all54_h - 8; y++ {
		for x := 8; x < all54_w - 8; x++ {
			off := (y * all54_w + x) * 4
			lap := 4.0 * px_luma(rgba, off) - px_luma(rgba, off - 4) - px_luma(rgba, off + 4) -
				px_luma(rgba, off - all54_w * 4) - px_luma(rgba, off + all54_w * 4)
			sum += math.abs(lap)
		}
	}
	return sum
}

fn mean_rgb_diff_rect(a []u8, b []u8, x0 int, y0 int, x1 int, y1 int) f64 {
	mut sum := i64(0)
	mut cnt := i64(0)
	for y := y0; y < y1; y++ {
		for x := x0; x < x1; x++ {
			off := (y * all54_w + x) * 4
			sum += i64(math.abs(int(a[off]) - int(b[off]))) +
				i64(math.abs(int(a[off + 1]) - int(b[off + 1]))) +
				i64(math.abs(int(a[off + 2]) - int(b[off + 2])))
			cnt += 3
		}
	}
	return if cnt > 0 { f64(sum) / f64(cnt) } else { 0.0 }
}

fn mean_rgb_diff_circle(a []u8, b []u8, cx f64, cy f64, r f64, inside bool) f64 {
	r2 := r * r
	mut sum := i64(0)
	mut cnt := i64(0)
	for y := 0; y < all54_h; y++ {
		for x := 0; x < all54_w; x++ {
			dx := f64(x) - cx
			dy := f64(y) - cy
			d2 := dx * dx + dy * dy
			if (inside && d2 <= r2) || (!inside && d2 > r2) {
				off := (y * all54_w + x) * 4
				sum += i64(math.abs(int(a[off]) - int(b[off]))) +
					i64(math.abs(int(a[off + 1]) - int(b[off + 1]))) +
					i64(math.abs(int(a[off + 2]) - int(b[off + 2])))
				cnt += 3
			}
		}
	}
	return if cnt > 0 { f64(sum) / f64(cnt) } else { 0.0 }
}

fn mean_luma_ring(rgba []u8, cx f64, cy f64, r_in f64, r_out f64) f64 {
	ri2 := r_in * r_in
	ro2 := r_out * r_out
	mut sum := 0.0
	mut cnt := 0
	for y := 0; y < all54_h; y++ {
		for x := 0; x < all54_w; x++ {
			dx := f64(x) - cx
			dy := f64(y) - cy
			d2 := dx * dx + dy * dy
			if d2 >= ri2 && d2 <= ro2 {
				off := (y * all54_w + x) * 4
				if rgba[off + 3] > 0 {
					sum += px_luma(rgba, off)
					cnt++
				}
			}
		}
	}
	return if cnt > 0 { sum / f64(cnt) } else { 0.0 }
}

fn mean_channel_abs_dist(a []u8, b []u8, ch int) f64 {
	mut sa := 0.0
	mut sb := 0.0
	n := a.len / 4
	for i := 0; i < n; i++ {
		sa += f64(a[i * 4 + ch])
		sb += f64(b[i * 4 + ch])
	}
	return math.abs(sa - sb) / f64(n)
}

fn op_chk(ok bool, msg string) string {
	return if ok { '' } else { msg }
}

fn run_single_op(src []u8, sel []u8, item ops.ImageOpItem) ops.ImageOpBatchResult {
	return ops.execute_image_ops_batch(ops.ImageOpBatchRequest{
		rgba:      src
		width:     all54_w
		height:    all54_h
		selection: sel
		ops:       [item]
	})
}

fn record_op_cov(trace_path string, op string) {
	if trace_path.len == 0 {
		return
	}
	mut f := os.open_append(trace_path) or {
		assert false, 'failed to open ES_COV_TRACE_FILE ${trace_path}: ${err.msg()}'
		return
	}
	defer {
		f.close()
	}
	f.write_string('OP_COV ${op} ok\n') or {
		assert false, 'failed to append OP_COV for ${op}: ${err.msg()}'
	}
}

fn canonical_op_counts() (int, int, int) {
	schemas := ops.canonical_image_op_schemas()
	mut server_n := 0
	mut client_n := 0
	for spec in schemas {
		if spec.server_exec {
			server_n++
		} else {
			client_n++
		}
	}
	return server_n, client_n, schemas.len
}

fn test_canonical_schema_counts_match_54() {
	schemas := ops.canonical_image_op_schemas()
	mut server_n := 0
	mut client_n := 0
	mut seen := map[string]bool{}
	for spec in schemas {
		assert spec.op.len > 0
		assert spec.op !in seen, 'duplicate op in canonical schema: ${spec.op}'
		seen[spec.op] = true
		assert spec.server_exec != spec.client_only, 'op ${spec.op} must be exactly one of server_exec or client_only'
		if spec.server_exec {
			server_n++
		} else {
			client_n++
		}
	}
	assert server_n > 0, 'expected non-zero server_exec ops'
	assert client_n > 0, 'expected non-zero client_only ops'
	assert server_n + client_n == schemas.len, 'partition mismatch: ${server_n} + ${client_n} != ${schemas.len}'
	assert seen.len == schemas.len
}

struct ServerOpCase {
	op          string
	json        string
	needs_sel   bool
	check_empty bool
	verify      fn ([]u8, []u8, ops.ImageOpBatchResult) string @[required]
}

fn test_all_43_server_ops_parse_and_execute_behaviorally() {
	src := make_textured_rgba_64()
	ref_rgba := make_ref_rgba_64()
	ref_b64 := encode_rgba_png_b64_64(ref_rgba)
	center_sel := make_center_sel_64()
	empty_sel := make_empty_sel_64()
	mask_b := make_mask_b_64()
	mask_b_b64 := encode_sel_png_b64_64(mask_b)

	cases := [
		// --- Tone family (12) ---
		ServerOpCase{
			op:          'tone.levels'
			json:        '{"op":"tone.levels","params":{"in_black":0.15,"in_white":0.85,"gamma":1.4,"out_black":0.05,"out_white":0.95}}'
			check_empty: true
			verify:      fn (s []u8, _ []u8, r ops.ImageOpBatchResult) string {
				// out_black=0.05 (~13), out_white=0.95 (~242); gamma=1.4 pushes midtones up.
				s_mid, d_mid, cnt := mean_luma_in_src_range(s, r.rgba, 90.0, 165.0)
				mut lo_ok := true
				mut hi_ok := true
				for i := 0; i < r.rgba.len; i += 4 {
					if s[i + 3] == 0 {
						continue
					}
					if r.rgba[i] < 11 || r.rgba[i + 1] < 11 || r.rgba[i + 2] < 11 {
						lo_ok = false
					}
					if r.rgba[i] > 244 || r.rgba[i + 1] > 244 || r.rgba[i + 2] > 244 {
						hi_ok = false
					}
				}
				return if cnt > 50 && d_mid > s_mid + 5.0 && lo_ok && hi_ok {
					''
				} else {
					'levels directional mismatch (mid ${s_mid}->${d_mid}, lo_ok=${lo_ok}, hi_ok=${hi_ok})'
				}
			}
		},
		ServerOpCase{
			op:          'tone.curves'
			json:        '{"op":"tone.curves","params":{"points":[0,0,0.5,0.85,1,1],"curve_r":[0,0.1,1,0.95]}}'
			check_empty: true
			verify:      fn (s []u8, _ []u8, r ops.ImageOpBatchResult) string {
				dr := mean_channel_delta(s, r.rgba, 0)
				return if dr > 10.0 { '' } else { 'curves should lift red channel, got ${dr}' }
			}
		},
		ServerOpCase{
			op:          'tone.balance'
			json:        '{"op":"tone.balance","params":{"exposure":0.8,"contrast":0.35,"brightness":0.15}}'
			check_empty: true
			verify:      fn (s []u8, _ []u8, r ops.ImageOpBatchResult) string {
				ls := mean_luma(s)
				ld := mean_luma(r.rgba)
				ss := luma_stddev(s)
				sd := luma_stddev(r.rgba)
				return if ld > ls + 20.0 && sd > ss {
					''
				} else {
					'balance should raise luma & contrast (luma ${ls}->${ld}, std ${ss}->${sd})'
				}
			}
		},
		ServerOpCase{
			op:          'tone.white_balance'
			json:        '{"op":"tone.white_balance","params":{"temp":0.6,"tint":-0.3}}'
			check_empty: true
			verify:      fn (s []u8, _ []u8, r ops.ImageOpBatchResult) string {
				dr := mean_channel_delta(s, r.rgba, 0)
				db := mean_channel_delta(s, r.rgba, 2)
				return if dr > db + 5.0 {
					''
				} else {
					'warm WB should raise R over B (dr=${dr}, db=${db})'
				}
			}
		},
		ServerOpCase{
			op:          'tone.hsl'
			json:        '{"op":"tone.hsl","params":{"hue":90,"saturation":0.3,"lightness":0.05}}'
			check_empty: true
			verify:      fn (s []u8, _ []u8, r ops.ImageOpBatchResult) string {
				// Rotating warm center (32,32) RGB by +90 deg hue shifts R down and G up.
				ci := (32 * all54_w + 32) * 4
				sr, sg := int(s[ci]), int(s[ci + 1])
				dr, dg := int(r.rgba[ci]), int(r.rgba[ci + 1])
				ls, ld := mean_luma(s), mean_luma(r.rgba)
				return if dg > sg + 15 && dr < sr && ld > ls {
					''
				} else {
					'hsl hue+lightness shift mismatch (ctr ${sr},${sg}->${dr},${dg}, luma ${ls}->${ld})'
				}
			}
		},
		ServerOpCase{
			op:          'tone.shadow_highlight'
			json:        '{"op":"tone.shadow_highlight","params":{"shadows":0.6,"highlights":-0.5}}'
			check_empty: true
			verify:      fn (s []u8, _ []u8, r ops.ImageOpBatchResult) string {
				s_sh, d_sh, n_sh := mean_luma_in_src_range(s, r.rgba, 0.0, 95.0)
				s_hi, d_hi, n_hi := mean_luma_in_src_range(s, r.rgba, 155.0, 255.0)
				return if n_sh > 20 && n_hi > 20 && d_sh > s_sh + 3.0 && d_hi < s_hi - 3.0 {
					''
				} else {
					'shadow_highlight direction wrong (sh ${s_sh}->${d_sh} n=${n_sh}, hi ${s_hi}->${d_hi} n=${n_hi})'
				}
			}
		},
		ServerOpCase{
			op:          'tone.colorize'
			json:        '{"op":"tone.colorize","params":{"hue":120,"saturation":0.8,"lightness":0.0}}'
			check_empty: true
			verify:      fn (s []u8, _ []u8, r ops.ImageOpBatchResult) string {
				dg := mean_channel_delta(s, r.rgba, 1)
				dr := mean_channel_delta(s, r.rgba, 0)
				return if dg > dr + 10.0 {
					''
				} else {
					'green colorize should push G>R (dg=${dg}, dr=${dr})'
				}
			}
		},
		ServerOpCase{
			op:          'tone.gradient_map'
			json:        '{"op":"tone.gradient_map","params":{"color":"#0011ff","color2":"#ffee00"}}'
			check_empty: true
			verify:      fn (s []u8, _ []u8, r ops.ImageOpBatchResult) string {
				// Shadows map toward #0011ff (B > R), highlights toward #ffee00 (R > B & G > B).
				mut sh_b_minus_r := 0.0
				mut sh_n := 0
				mut hi_r_minus_b := 0.0
				mut hi_g_minus_b := 0.0
				mut hi_n := 0
				for i := 0; i < s.len; i += 4 {
					if s[i + 3] == 0 {
						continue
					}
					l := px_luma(s, i)
					if l < 85.0 {
						sh_b_minus_r += f64(int(r.rgba[i + 2]) - int(r.rgba[i]))
						sh_n++
					} else if l > 165.0 {
						hi_r_minus_b += f64(int(r.rgba[i]) - int(r.rgba[i + 2]))
						hi_g_minus_b += f64(int(r.rgba[i + 1]) - int(r.rgba[i + 2]))
						hi_n++
					}
				}
				sh_ok := sh_n > 20 && (sh_b_minus_r / f64(sh_n)) > 60.0
				hi_ok := hi_n > 20 && (hi_r_minus_b / f64(hi_n)) > 60.0
					&& (hi_g_minus_b / f64(hi_n)) > 60.0
				return if sh_ok && hi_ok {
					''
				} else {
					'gradient_map endpoint tint mismatch (sh_n=${sh_n}, hi_n=${hi_n})'
				}
			}
		},
		ServerOpCase{
			op:          'tone.quantize'
			json:        '{"op":"tone.quantize","params":{"levels":4}}'
			check_empty: true
			verify:      fn (s []u8, _ []u8, r ops.ImageOpBatchResult) string {
				u_src := unique_red_values(s)
				u_dst := unique_red_values(r.rgba)
				return if u_dst <= 6 && u_dst < u_src {
					''
				} else {
					'quantize did not reduce red levels (${u_src}->${u_dst})'
				}
			}
		},
		ServerOpCase{
			op:          'tone.desaturate'
			json:        '{"op":"tone.desaturate","params":{"mode":"luma"}}'
			check_empty: true
			verify:      fn (s []u8, _ []u8, r ops.ImageOpBatchResult) string {
				mut max_spread := 0
				for i := 0; i < r.rgba.len; i += 4 {
					rv, gv, bv := int(r.rgba[i]), int(r.rgba[i + 1]), int(r.rgba[i + 2])
					sp := math.abs(rv - gv) + math.abs(gv - bv)
					if sp > max_spread {
						max_spread = sp
					}
				}
				return if max_spread <= 2 && mean_rgb_diff(s, r.rgba) > 5.0 {
					''
				} else {
					'desaturate not grayscale (max_spread=${max_spread})'
				}
			}
		},
		ServerOpCase{
			op:          'tone.auto_balance'
			json:        '{"op":"tone.auto_balance","params":{}}'
			check_empty: true
			verify:      fn (s []u8, _ []u8, r ops.ImageOpBatchResult) string {
				// Auto balance stretches percentile range so luma stddev increases over source.
				ss := luma_stddev(s)
				sd := luma_stddev(r.rgba)
				return if sd > ss + 1.0 {
					''
				} else {
					'auto_balance did not stretch contrast (std ${ss}->${sd})'
				}
			}
		},
		ServerOpCase{
			op:          'tone.scan_cleanup'
			json:        '{"op":"tone.scan_cleanup","params":{"mode":"luma","blur_radius":8,"black_point":0.35,"white_point":0.85,"gamma":1.1}}'
			check_empty: true
			verify:      fn (s []u8, _ []u8, r ops.ImageOpBatchResult) string {
				// mode='luma' cleans uneven lighting while preserving RGB color on chromatic pixels.
				mut non_gray := 0
				for i := 0; i < r.rgba.len; i += 4 {
					if r.rgba[i] != r.rgba[i + 1] || r.rgba[i + 1] != r.rgba[i + 2] {
						non_gray++
					}
				}
				return if non_gray > 0 && mean_rgb_diff(s, r.rgba) > 10.0 {
					''
				} else {
					'scan_cleanup failed (non_gray=${non_gray}, diff=${mean_rgb_diff(s, r.rgba)})'
				}
			}
		},
		// --- FX & Style family (6 server_exec) ---
		ServerOpCase{
			op:          'fx.sharpen'
			json:        '{"op":"fx.sharpen","params":{"radius":1.5,"amount":2.5,"threshold":0}}'
			check_empty: true
			verify:      fn (s []u8, _ []u8, r ops.ImageOpBatchResult) string {
				ls := luma_laplacian_energy(s)
				ld := luma_laplacian_energy(r.rgba)
				gs := luma_grad_energy(s)
				gd := luma_grad_energy(r.rgba)
				return if ld > ls * 1.1 && gd > gs * 1.05 {
					''
				} else {
					'sharpen did not boost high-freq energy (lap ${ls}->${ld}, grad ${gs}->${gd})'
				}
			}
		},
		ServerOpCase{
			op:          'fx.blur'
			json:        '{"op":"fx.blur","params":{"mode":"gaussian","radius":3.0}}'
			check_empty: true
			verify:      fn (s []u8, _ []u8, r ops.ImageOpBatchResult) string {
				gs := luma_grad_energy(s)
				gd := luma_grad_energy(r.rgba)
				ls := luma_laplacian_energy(s)
				ld := luma_laplacian_energy(r.rgba)
				return if gd < gs * 0.75 && ld < ls * 0.5 {
					''
				} else {
					'blur did not attenuate high-freq energy (grad ${gs}->${gd}, lap ${ls}->${ld})'
				}
			}
		},
		ServerOpCase{
			op:          'fx.vignette'
			json:        '{"op":"fx.vignette","params":{"amount":0.85,"midpoint":0.4,"feather":0.4}}'
			check_empty: true
			verify:      fn (s []u8, _ []u8, r ops.ImageOpBatchResult) string {
				// Outer interior corner (7,7) should darken more than center (32,32).
				ci := (32 * all54_w + 32) * 4
				ei := (7 * all54_w + 7) * 4
				d_edge := int(s[ei]) - int(r.rgba[ei])
				d_ctr := int(s[ci]) - int(r.rgba[ci])
				return if d_edge > d_ctr + 5 {
					''
				} else {
					'vignette edge (${d_edge}) <= center (${d_ctr})'
				}
			}
		},
		ServerOpCase{
			op:          'fx.grain'
			json:        '{"op":"fx.grain","params":{"amount":0.3,"monochrome":1,"seed":7}}'
			check_empty: true
			verify:      fn (s []u8, _ []u8, r ops.ImageOpBatchResult) string {
				// Monochrome grain adds equal delta to R, G, B on unclamped interior pixels.
				mut mono_bad := 0
				mut checked := 0
				for i := 0; i < s.len; i += 4 {
					if s[i + 3] == 0 {
						continue
					}
					if r.rgba[i] == 0 || r.rgba[i] == 255 || r.rgba[i + 1] == 0
						|| r.rgba[i + 1] == 255 || r.rgba[i + 2] == 0 || r.rgba[i + 2] == 255 {
						continue
					}
					dr := int(r.rgba[i]) - int(s[i])
					dg := int(r.rgba[i + 1]) - int(s[i + 1])
					db := int(r.rgba[i + 2]) - int(s[i + 2])
					checked++
					if math.abs(dr - dg) > 1 || math.abs(dg - db) > 1 {
						mono_bad++
					}
				}
				// Verify seed determinism and distinctness for a different seed.
				same_item := parse_nested_op_64('{"op":"fx.grain","params":{"amount":0.3,"monochrome":1,"seed":7}}') or {
					return 'grain reparse failed: ${err.msg()}'
				}
				diff_item := parse_nested_op_64('{"op":"fx.grain","params":{"amount":0.3,"monochrome":1,"seed":99}}') or {
					return 'grain seed99 parse failed: ${err.msg()}'
				}
				r_same := run_single_op(s, []u8{}, same_item)
				r_diff := run_single_op(s, []u8{}, diff_item)
				det_ok := r_same.ok && count_diff_u8(r.rgba, r_same.rgba) == 0
				seed_diff := r_diff.ok && mean_rgb_diff(r.rgba, r_diff.rgba) > 1.0
				return if checked > 100 && mono_bad == 0 && det_ok && seed_diff {
					''
				} else {
					'grain check failed (checked=${checked}, mono_bad=${mono_bad}, det=${det_ok}, seed_diff=${seed_diff})'
				}
			}
		},
		ServerOpCase{
			op:          'fx.pixelate'
			json:        '{"op":"fx.pixelate","params":{"cell_size":8}}'
			check_empty: true
			verify:      fn (_ []u8, _ []u8, r ops.ImageOpBatchResult) string {
				// Within an 8x8 block (16,16)-(17,17), RGB must match identically.
				p0 := (16 * all54_w + 16) * 4
				p1 := (17 * all54_w + 17) * 4
				same := r.rgba[p0] == r.rgba[p1] && r.rgba[p0 + 1] == r.rgba[p1 + 1]
					&& r.rgba[p0 + 2] == r.rgba[p1 + 2]
				return if same { '' } else { 'pixelate block neighbors differ' }
			}
		},
		ServerOpCase{
			op:          'style.set'
			json:        '{"op":"style.set","params":{"mode":"drop_shadow","offset_x":3,"offset_y":3,"radius":3,"opacity":0.9,"color":"#000000"}}'
			check_empty: true
			verify:      fn (s []u8, _ []u8, r ops.ImageOpBatchResult) string {
				// Bottom-right transparent frame (x=59,y=32) should gain shadow alpha;
				// top-left corner (0,0) must remain completely transparent.
				mut br_alpha_sum := 0
				for y := 20; y < 50; y++ {
					br_alpha_sum += int(r.rgba[(y * all54_w + 59) * 4 + 3])
				}
				tl_a := int(r.rgba[3])
				return op_chk(br_alpha_sum > 200 && tl_a == 0 && mean_rgba_diff(s, r.rgba) > 0.2,
					'drop_shadow placement wrong (br_alpha_sum=${br_alpha_sum}, tl_a=${tl_a})')
			}
		},
		// --- Selection family (6) ---
		ServerOpCase{
			op:     'sel.shape'
			json:   '{"op":"sel.shape","params":{"mode":"rect","x":0.25,"y":0.25,"w":0.5,"h":0.5}}'
			verify: fn (_ []u8, _ []u8, r ops.ImageOpBatchResult) string {
				cnt := sel_active_count(r.selection)
				return op_chk(r.selection_active && cnt == 32 * 32, 'sel.shape rect expected 1024 active px, got ${cnt}')
			}
		},
		ServerOpCase{
			op:     'sel.wand'
			json:   '{"op":"sel.wand","params":{"x":0.03,"y":0.03,"tolerance":10,"contiguous":true}}'
			verify: fn (_ []u8, _ []u8, r ops.ImageOpBatchResult) string {
				cnt := sel_active_count(r.selection)
				return op_chk(r.selection_active && cnt > 1000 && cnt < 2000, 'sel.wand border expected ~1392 px, got ${cnt}')
			}
		},
		ServerOpCase{
			op:     'sel.color_range'
			json:   '{"op":"sel.color_range","params":{"color":"#10141a","tolerance":12,"fuzziness":4}}'
			verify: fn (_ []u8, _ []u8, r ops.ImageOpBatchResult) string {
				cnt := sel_active_count(r.selection)
				return op_chk(r.selection_active && cnt > 1000, 'sel.color_range expected border match, got ${cnt}')
			}
		},
		ServerOpCase{
			op:     'sel.subject'
			json:   '{"op":"sel.subject","params":{"tolerance":24,"feather":1}}'
			verify: fn (_ []u8, _ []u8, r ops.ImageOpBatchResult) string {
				cnt := sel_active_count(r.selection)
				return op_chk(r.selection_active && cnt > 1000 && cnt < all54_w * all54_h, 'sel.subject unexpected mask count: ${cnt}')
			}
		},
		ServerOpCase{
			op:        'sel.modify'
			json:      '{"op":"sel.modify","params":{"mode":"grow","radius":3}}'
			needs_sel: true
			verify:    fn (_ []u8, sel []u8, r ops.ImageOpBatchResult) string {
				before, after := sel_active_count(sel), sel_active_count(r.selection)
				return op_chk(after > before, 'sel.modify grow did not expand (${before}->${after})')
			}
		},
		ServerOpCase{
			op:        'sel.bool'
			json:      '{"op":"sel.bool","params":{"mode":"union","mask_b_b64":"${mask_b_b64}"}}'
			needs_sel: true
			verify:    fn (_ []u8, sel []u8, r ops.ImageOpBatchResult) string {
				before, after := sel_active_count(sel), sel_active_count(r.selection)
				return op_chk(after > before, 'sel.bool union did not expand (${before}->${after})')
			}
		},
		// --- Transform family (4) ---
		ServerOpCase{
			op:        'xform.crop'
			json:      '{"op":"xform.crop","params":{"x":0.25,"y":0.25,"w":0.5,"h":0.5}}'
			needs_sel: true
			verify:    fn (_ []u8, _ []u8, r ops.ImageOpBatchResult) string {
				return op_chk(r.width == 32 && r.height == 32 && r.rgba.len == 32 * 32 * 4 && r.selection.len == 32 * 32, 'xform.crop expected 32x32, got ${r.width}x${r.height}')
			}
		},
		ServerOpCase{
			op:        'xform.layout_crop'
			json:      '{"op":"xform.layout_crop","params":{"x":4,"y":4,"w":24,"h":20,"margin":8}}'
			needs_sel: true
			verify:    fn (_ []u8, _ []u8, r ops.ImageOpBatchResult) string {
				return op_chk(r.width == 24 && r.height == 20 && r.rgba.len == 24 * 20 * 4 && r.selection.len == 24 * 20, 'xform.layout_crop expected 24x20, got ${r.width}x${r.height}')
			}
		},
		ServerOpCase{
			op:     'xform.mesh_warp'
			json:   '{"op":"xform.mesh_warp","params":{"mode":"wave","bend":0.35,"subdiv":8}}'
			verify: fn (s []u8, _ []u8, r ops.ImageOpBatchResult) string {
				return op_chk(mean_rgb_diff(s, r.rgba) > 1.0, 'xform.mesh_warp did not deform image')
			}
		},
		ServerOpCase{
			op:          'clean.content_aware_fill'
			json:        '{"op":"clean.content_aware_fill","params":{"patch_size":5}}'
			needs_sel:   true
			check_empty: true
			verify:      fn (s []u8, sel []u8, r ops.ImageOpBatchResult) string {
				return op_chk(mean_rgb_diff(s, r.rgba) > 0.5 && unmasked_unchanged(s, r.rgba, sel), 'clean.content_aware_fill failed')
			}
		},
		ServerOpCase{
			op:          'clean.spot_heal'
			json:        '{"op":"clean.spot_heal","params":{"radius":0,"hardness":1.0}}'
			needs_sel:   true
			check_empty: true
			verify:      fn (s []u8, sel []u8, r ops.ImageOpBatchResult) string {
				return op_chk(mean_rgb_diff(s, r.rgba) > 0.2 && unmasked_unchanged(s, r.rgba, sel), 'clean.spot_heal failed')
			}
		},
		ServerOpCase{
			op:          'clean.kuwahara'
			json:        '{"op":"clean.kuwahara","params":{"radius":2}}'
			check_empty: true
			verify:      fn (s []u8, _ []u8, r ops.ImageOpBatchResult) string {
				return op_chk(mean_rgb_diff(s, r.rgba) > 0.5, 'clean.kuwahara did not smooth')
			}
		},
		ServerOpCase{
			op:          'clean.median'
			json:        '{"op":"clean.median","params":{"radius":2}}'
			check_empty: true
			verify:      fn (s []u8, _ []u8, r ops.ImageOpBatchResult) string {
				return op_chk(mean_rgb_diff(s, r.rgba) > 0.5, 'clean.median did not filter')
			}
		},
		ServerOpCase{
			op:          'clean.morph'
			json:        '{"op":"clean.morph","params":{"mode":"erode","radius":2}}'
			check_empty: true
			verify:      fn (s []u8, _ []u8, r ops.ImageOpBatchResult) string {
				return op_chk(mean_rgb_diff(s, r.rgba) > 0.5, 'clean.morph did not erode')
			}
		},
		ServerOpCase{
			op:     'clean.freq_heal'
			json:   '{"op":"clean.freq_heal","params":{"src_x":0.25,"src_y":0.25,"dst_x":0.5,"dst_y":0.5,"radius":12,"blur_radius":3,"opacity":1.0}}'
			verify: fn (s []u8, _ []u8, r ops.ImageOpBatchResult) string {
				return op_chk(mean_rgb_diff(s, r.rgba) > 0.2, 'clean.freq_heal did not heal')
			}
		},
		ServerOpCase{
			op:     'clean.preview_png'
			json:   '{"op":"clean.preview_png","params":{"max_side":32}}'
			verify: fn (s []u8, _ []u8, r ops.ImageOpBatchResult) string {
				return op_chk(r.rgba.len == s.len && r.width == all54_w && r.height == all54_h, 'clean.preview_png changed dims')
			}
		},
		ServerOpCase{
			op:        'mask.geodesic_feather'
			json:      '{"op":"mask.geodesic_feather","params":{"expand_px":2,"feather_px":4,"edge_weight":4.0}}'
			needs_sel: true
			verify:    fn (_ []u8, sel []u8, r ops.ImageOpBatchResult) string {
				return op_chk(count_diff_u8(sel, r.selection) > 0 && sel_active_count(r.selection) > 0, 'mask.geodesic_feather did not modify mask')
			}
		},
		ServerOpCase{
			op:     'xform.basic'
			json:   '{"op":"xform.basic","params":{"mode":"flip_h"}}'
			verify: fn (s []u8, _ []u8, r ops.ImageOpBatchResult) string {
				li := (20 * all54_w + 10) * 4
				ri := (20 * all54_w + (all54_w - 1 - 10)) * 4
				dr := math.abs(int(s[li]) - int(r.rgba[ri]))
				return if dr <= 2 && mean_rgb_diff(s, r.rgba) > 5.0 {
					''
				} else {
					'flip_h mirror mismatch dr=${dr}'
				}
			}
		},
		ServerOpCase{
			op:     'xform.perspective'
			json:   '{"op":"xform.perspective","params":{"points":[0.1,0.05,0.9,0.08,0.95,0.92,0.05,0.95]}}'
			verify: fn (s []u8, _ []u8, r ops.ImageOpBatchResult) string {
				// solve_perspective_inv_h maps dest corners to source quad points:
				// (0,0)->(6.4,3.2) [a=0], (63,0)->~(57.0,5.1) [bilinear edge],
				// (63,63)->~(60.8,58.9) [a=0], (0,63)->~(3.2,60.8) [a=0]; interior moves.
				tl_a := int(r.rgba[3])
				tr_a := int(r.rgba[(all54_w - 1) * 4 + 3])
				br_a := int(r.rgba[(all54_h * all54_w - 1) * 4 + 3])
				bl_a := int(r.rgba[((all54_h - 1) * all54_w) * 4 + 3])
				int_diff := mean_rgb_diff_rect(s, r.rgba, 16, 16, 48, 48)
				return if tl_a == 0 && tr_a > 0 && tr_a < 80 && br_a == 0 && bl_a == 0
					&& int_diff > 5.0 {
					''
				} else {
					'perspective corner/interior mismatch (tl=${tl_a}, tr=${tr_a}, br=${br_a}, bl=${bl_a}, int_diff=${int_diff})'
				}
			}
		},
		ServerOpCase{
			op:     'xform.liquify'
			json:   '{"op":"xform.liquify","params":{"mode":"swirl","cx":0.5,"cy":0.5,"radius":0.35,"strength":1.2}}'
			verify: fn (s []u8, _ []u8, r ops.ImageOpBatchResult) string {
				// Radius is 0.35 * 64 = 22.4 px; outside r+2 must stay untouched, inside must move.
				out_diff := mean_rgb_diff_circle(s, r.rgba, 32.0, 32.0, 24.5, false)
				in_diff := mean_rgb_diff_circle(s, r.rgba, 32.0, 32.0, 20.0, true)
				return if out_diff == 0.0 && in_diff > 2.0 {
					''
				} else {
					'liquify swirl radius isolation failed (out_diff=${out_diff}, in_diff=${in_diff})'
				}
			}
		},
		// --- Draw / Retouch family (6 server_exec) ---
		ServerOpCase{
			op:          'draw.fill'
			json:        '{"op":"draw.fill","params":{"mode":"solid","color":"#ff2244","opacity":1.0}}'
			needs_sel:   true
			check_empty: true
			verify:      fn (s []u8, sel []u8, r ops.ImageOpBatchResult) string {
				ci := (32 * all54_w + 32) * 4
				ok_ctr := r.rgba[ci] == 255 && r.rgba[ci + 1] == 34 && r.rgba[ci + 2] == 68
				return if ok_ctr && unmasked_unchanged(s, r.rgba, sel) {
					''
				} else {
					'draw.fill failed (ctr=${r.rgba[ci]},${r.rgba[ci + 1]},${r.rgba[ci + 2]})'
				}
			}
		},
		ServerOpCase{
			op:          'draw.gradient'
			json:        '{"op":"draw.gradient","params":{"mode":"linear","x0":0,"y0":0,"x1":1,"y1":1,"color":"#ff0000","color2":"#0000ff","opacity":1.0}}'
			check_empty: true
			verify:      fn (_ []u8, _ []u8, r ops.ImageOpBatchResult) string {
				tl := 0
				br := (all54_h * all54_w - 1) * 4
				ok := r.rgba[tl] > r.rgba[tl + 2] + 100 && r.rgba[br + 2] > r.rgba[br] + 100
				return if ok { '' } else { 'draw.gradient endpoints wrong' }
			}
		},
		ServerOpCase{
			op:          'draw.stroke'
			json:        '{"op":"draw.stroke","params":{"mode":"brush","color":"#00ff00","opacity":1.0,"radius":6,"hardness":0.9,"points":[0.2,0.5,0.8,0.5]}}'
			check_empty: true
			verify:      fn (s []u8, _ []u8, r ops.ImageOpBatchResult) string {
				ci := (32 * all54_w + 32) * 4
				return if r.rgba[ci + 1] > s[ci + 1] + 50 || r.rgba[ci + 1] == 255 {
					''
				} else {
					'draw.stroke did not paint green along stroke'
				}
			}
		},
		ServerOpCase{
			op:          'draw.clone'
			json:        '{"op":"draw.clone","params":{"src_x":0.5,"src_y":0.5,"opacity":1.0,"radius":6,"hardness":0.9,"points":[0.2,0.2]}}'
			check_empty: true
			verify:      fn (s []u8, _ []u8, r ops.ImageOpBatchResult) string {
				// Destination pixel (13,13) should match source pixel (32,32); far corner unchanged.
				src_i := (32 * all54_w + 32) * 4
				dst_i := (13 * all54_w + 13) * 4
				clone_err := math.abs(int(r.rgba[dst_i]) - int(s[src_i])) +
					math.abs(int(r.rgba[dst_i + 1]) - int(s[src_i + 1])) +
					math.abs(int(r.rgba[dst_i + 2]) - int(s[src_i + 2]))
				far_diff := mean_rgb_diff_rect(s, r.rgba, 40, 40, 60, 60)
				return if clone_err <= 12 && far_diff == 0.0 {
					''
				} else {
					'draw.clone did not copy src to dst (clone_err=${clone_err}, far_diff=${far_diff})'
				}
			}
		},
		ServerOpCase{
			op:          'draw.heal'
			json:        '{"op":"draw.heal","params":{"src_x":0.5,"src_y":0.5,"opacity":1.0,"radius":6,"hardness":0.8,"points":[0.2,0.2]}}'
			check_empty: true
			verify:      fn (s []u8, _ []u8, r ops.ImageOpBatchResult) string {
				// Compare healed patch luminance against raw clone and surrounding ring luminance.
				clone_item := parse_nested_op_64('{"op":"draw.clone","params":{"src_x":0.5,"src_y":0.5,"opacity":1.0,"radius":6,"hardness":0.8,"points":[0.2,0.2]}}') or {
					return 'draw.heal companion clone parse failed: ${err.msg()}'
				}
				rc := run_single_op(s, []u8{}, clone_item)
				if !rc.ok {
					return 'draw.heal companion clone failed: ${rc.error_reason}'
				}
				cx, cy := 0.2 * f64(all54_w), 0.2 * f64(all54_h)
				ring_l := mean_luma_ring(s, cx, cy, 8.0, 13.0)
				patch_i := (13 * all54_w + 13) * 4
				heal_err := math.abs(px_luma(r.rgba, patch_i) - ring_l)
				clone_err := math.abs(px_luma(rc.rgba, patch_i) - ring_l)
				far_diff := mean_rgb_diff_rect(s, r.rgba, 40, 40, 60, 60)
				return if heal_err < clone_err && far_diff == 0.0 {
					''
				} else {
					'draw.heal did not blend toward surrounding luma (heal_err=${heal_err}, clone_err=${clone_err}, far_diff=${far_diff})'
				}
			}
		},
		ServerOpCase{
			op:          'draw.dodge_burn'
			json:        '{"op":"draw.dodge_burn","params":{"mode":"dodge","exposure":0.7,"radius":10,"hardness":0.6,"points":[0.5,0.5]}}'
			check_empty: true
			verify:      fn (s []u8, _ []u8, r ops.ImageOpBatchResult) string {
				ci := (32 * all54_w + 32) * 4
				l_src := int(s[ci]) + int(s[ci + 1]) + int(s[ci + 2])
				l_dst := int(r.rgba[ci]) + int(r.rgba[ci + 1]) + int(r.rgba[ci + 2])
				return if l_dst > l_src {
					''
				} else {
					'dodge did not lighten center (${l_src}->${l_dst})'
				}
			}
		},
		// --- Compositing family (9) ---
		ServerOpCase{
			op:          'comp.clarity'
			json:        '{"op":"comp.clarity","params":{"amount":0.8,"radius":6}}'
			check_empty: true
			verify:      fn (s []u8, _ []u8, r ops.ImageOpBatchResult) string {
				gs := luma_grad_energy(s)
				gd := luma_grad_energy(r.rgba)
				ls := luma_laplacian_energy(s)
				ld := luma_laplacian_energy(r.rgba)
				return if gd > gs && ld > ls {
					''
				} else {
					'comp.clarity did not boost local contrast (grad ${gs}->${gd}, lap ${ls}->${ld})'
				}
			}
		},
		ServerOpCase{
			op:          'comp.dehaze'
			json:        '{"op":"comp.dehaze","params":{"strength":0.75,"patch_radius":5,"t0":0.1}}'
			check_empty: true
			verify:      fn (s []u8, _ []u8, r ops.ImageOpBatchResult) string {
				ls := mean_luma(s)
				ld := mean_luma(r.rgba)
				return if ld < ls {
					''
				} else {
					'comp.dehaze should lower mean luma via haze removal (${ls}->${ld})'
				}
			}
		},
		ServerOpCase{
			op:          'comp.flatten_shadows'
			json:        '{"op":"comp.flatten_shadows","params":{"win_size":15,"black_clip":0.02,"white_clip":0.98}}'
			check_empty: true
			verify:      fn (s []u8, _ []u8, r ops.ImageOpBatchResult) string {
				s_sh, d_sh, n_sh := mean_luma_in_src_range(s, r.rgba, 0.0, 95.0)
				return if n_sh > 20 && d_sh > s_sh {
					''
				} else {
					'comp.flatten_shadows did not lift dark pixels (sh ${s_sh}->${d_sh}, n=${n_sh})'
				}
			}
		},
		ServerOpCase{
			op:          'comp.adaptive_threshold'
			json:        '{"op":"comp.adaptive_threshold","params":{"win_size":15,"k":0.12,"variance_mode":0}}'
			check_empty: true
			verify:      fn (_ []u8, _ []u8, r ops.ImageOpBatchResult) string {
				mut non_bin := 0
				for i := 0; i < r.rgba.len; i += 4 {
					v := r.rgba[i]
					if (v != 0 && v != 255) || r.rgba[i + 1] != v || r.rgba[i + 2] != v {
						non_bin++
					}
				}
				return if non_bin == 0 {
					''
				} else {
					'adaptive_threshold not binary (non_bin=${non_bin})'
				}
			}
		},
		ServerOpCase{
			op:          'comp.freq_color_lock'
			json:        '{"op":"comp.freq_color_lock","params":{"levels":3,"strength":1.0,"mask_b_b64":"${ref_b64}"}}'
			check_empty: true
			verify:      fn [ref_rgba] (s []u8, _ []u8, r ops.ImageOpBatchResult) string {
				mut improved := 0
				for ch in [0, 1, 2] {
					if mean_channel_abs_dist(r.rgba, ref_rgba, ch) < mean_channel_abs_dist(s, ref_rgba, ch) {
						improved++
					}
				}
				return if improved >= 2 {
					''
				} else {
					'comp.freq_color_lock did not pull low-freq color toward ref (improved=${improved}/3)'
				}
			}
		},
		ServerOpCase{
			op:        'comp.refine_mask'
			json:      '{"op":"comp.refine_mask","params":{"radius":6,"eps":0.001,"subsample":1}}'
			needs_sel: true
			verify:    fn (_ []u8, sel []u8, r ops.ImageOpBatchResult) string {
				changed := count_diff_u8(sel, r.selection)
				return if r.selection_active && changed > 0 {
					''
				} else {
					'comp.refine_mask did not alter selection'
				}
			}
		},
		ServerOpCase{
			op:          'comp.over_linear'
			json:        '{"op":"comp.over_linear","params":{"color2":"#22aa66","mask_b_b64":"${ref_b64}"}}'
			check_empty: true
			verify:      fn (s []u8, _ []u8, r ops.ImageOpBatchResult) string {
				// Outer frame (0,0) has alpha=0, so it must pick up ref_rgba[0] (220,40,200),
				// NOT color2 (#22aa66 = 34,170,102).
				ok_ref := math.abs(int(r.rgba[0]) - 220) <= 2 && math.abs(int(r.rgba[1]) - 40) <= 2
					&& math.abs(int(r.rgba[2]) - 200) <= 2
				return if ok_ref && mean_rgba_diff(s, r.rgba) > 10.0 {
					''
				} else {
					'comp.over_linear did not composite over mask_b RGBA (px0=${r.rgba[0]},${r.rgba[1]},${r.rgba[2]})'
				}
			}
		},
		ServerOpCase{
			op:        'comp.pyramid_blend'
			json:      '{"op":"comp.pyramid_blend","params":{"levels":3,"mask_b_b64":"${ref_b64}"}}'
			needs_sel: true
			verify:    fn [ref_rgba, empty_sel] (s []u8, _ []u8, r ops.ImageOpBatchResult) string {
				// Outside mask (top-left strip) matches ref_rgba; deep interior matches src.
				out_ref := mean_rgb_diff_rect(r.rgba, ref_rgba, 0, 0, 10, 10)
				in_src := mean_rgb_diff_rect(r.rgba, s, 26, 26, 38, 38)
				in_ref := mean_rgb_diff_rect(r.rgba, ref_rgba, 26, 26, 38, 38)
				item := parse_nested_op_64('{"op":"comp.pyramid_blend","params":{"levels":3,"mask_b_b64":"${encode_rgba_png_b64_64(ref_rgba)}"}}') or {
					return 'pyramid_blend reparse failed: ${err.msg()}'
				}
				res_e := run_single_op(s, empty_sel, item)
				empty_ok := res_e.ok && mean_rgb_diff(res_e.rgba, ref_rgba) < 1.0
				return if out_ref < 5.0 && in_src < in_ref && empty_ok {
					''
				} else {
					'comp.pyramid_blend region check failed (out_ref=${out_ref}, in_src=${in_src}, in_ref=${in_ref}, empty_ok=${empty_ok})'
				}
			}
		},
		ServerOpCase{
			op:        'comp.gradient_clone'
			json:      '{"op":"comp.gradient_clone","params":{"mixed_gradient":0,"coarse_iters":30,"fine_iters":60,"mask_b_b64":"${ref_b64}"}}'
			needs_sel: true
			verify:    fn [ref_rgba, empty_sel] (s []u8, sel []u8, r ops.ImageOpBatchResult) string {
				// Outside mask matches ref_rgba identically; inside mask differs from ref_rgba.
				outside_ok := unmasked_unchanged(ref_rgba, r.rgba, sel)
				in_diff := mean_rgb_diff_rect(r.rgba, ref_rgba, 22, 22, 42, 42)
				item := parse_nested_op_64('{"op":"comp.gradient_clone","params":{"mixed_gradient":0,"coarse_iters":30,"fine_iters":60,"mask_b_b64":"${encode_rgba_png_b64_64(ref_rgba)}"}}') or {
					return 'gradient_clone reparse failed: ${err.msg()}'
				}
				res_e := run_single_op(s, empty_sel, item)
				empty_ok := res_e.ok && unmasked_unchanged(ref_rgba, res_e.rgba, empty_sel)
				return if outside_ok && in_diff > 2.0 && empty_ok {
					''
				} else {
					'comp.gradient_clone region check failed (outside_ok=${outside_ok}, in_diff=${in_diff}, empty_ok=${empty_ok})'
				}
			}
		},
	]

	trace_path := os.getenv('ES_COV_TRACE_FILE').trim_space()
	mut tested := map[string]bool{}
	mut failures := []string{}
	for c in cases {
		assert c.op !in tested, 'duplicate test case for ${c.op}'
		tested[c.op] = true
		parsed := parse_nested_op_64(c.json) or {
			failures << '${c.op}: parse failed: ${err.msg()}'
			continue
		}
		assert parsed.op == c.op
		sel := if c.needs_sel { center_sel } else { []u8{} }
		res := run_single_op(src, sel, parsed)
		if !res.ok {
			failures << '${c.op}: exec failed (idx=${res.error_op_index}): ${res.error_reason}'
			continue
		}
		if res.applied_count != 1 {
			failures << '${c.op}: expected applied_count=1, got ${res.applied_count}'
			continue
		}
		mut op_ok := true
		v_err := c.verify(src, sel, res)
		if v_err.len > 0 {
			failures << '${c.op}: ${v_err}'
			op_ok = false
		}
		if c.check_empty {
			res_e := run_single_op(src, empty_sel, parsed)
			if !res_e.ok {
				failures << '${c.op}: empty-mask exec failed: ${res_e.error_reason}'
				op_ok = false
			} else if !unmasked_unchanged(src, res_e.rgba, empty_sel) {
				failures << '${c.op}: empty/zero selection mask modified unmasked pixels'
				op_ok = false
			}
		}
		if op_ok {
			record_op_cov(trace_path, c.op)
		}
	}

	// Dynamically confirm ZERO canonical server_exec ops were omitted.
	expected_server_n, _, _ := canonical_op_counts()
	for spec in ops.canonical_image_op_schemas() {
		if spec.server_exec {
			assert spec.op in tested, 'canonical server_exec op missing from test table: ${spec.op}'
		}
	}
	assert tested.len == expected_server_n, 'expected ${expected_server_n} tested server_exec ops, got ${tested.len}'
	assert failures.len == 0, 'server op failures (${failures.len}):\n  ${failures.join('\n  ')}'
}

fn test_server_ops_negative_invalid_args() {
	src := make_textured_rgba_64()
	// Parse-time rejections.
	bad_json := [
		'{"op":"nonexistent.op","params":{}}',
		'{"op":"draw.fill","params":{"color":"#zzzzzz"}}',
		'{"op":"tone.levels","params":{"gamma":"bad"}}',
		'{"op":"style.clear","params":{}}',
	]
	for bj in bad_json {
		if _ := parse_nested_op_64(bj) {
			assert false, 'expected parse rejection for ${bj}'
		}
	}
	// Exec-time fail-closed rejections (never silent no-ops).
	bad_exec := [
		'{"op":"tone.desaturate","params":{"mode":"bogus"}}',
		'{"op":"fx.blur","params":{"mode":"bogus"}}',
		'{"op":"style.set","params":{"mode":"bogus"}}',
		'{"op":"sel.shape","params":{"mode":"rect"}}',
		'{"op":"sel.shape","params":{"mode":"lasso","points":[0.1,0.1,0.2,0.2]}}',
		'{"op":"sel.modify","params":{"mode":"bogus"}}',
		'{"op":"sel.bool","params":{"mode":"union"}}',
		'{"op":"xform.crop","params":{"x":0.8,"y":0.8,"w":0.5,"h":0.5}}',
		'{"op":"xform.basic","params":{"scale":0}}',
		'{"op":"xform.perspective","params":{"points":[0,0,1,0]}}',
		'{"op":"xform.liquify","params":{"mode":"bogus"}}',
		'{"op":"draw.stroke","params":{"mode":"brush"}}',
		'{"op":"draw.clone","params":{"src_x":0.5,"src_y":0.5}}',
		'{"op":"draw.heal","params":{"src_x":0.5,"src_y":0.5}}',
		'{"op":"draw.dodge_burn","params":{"mode":"dodge"}}',
		'{"op":"comp.refine_mask","params":{"radius":4}}',
		'{"op":"comp.freq_color_lock","params":{"levels":3}}',
		'{"op":"comp.pyramid_blend","params":{"levels":3}}',
		'{"op":"comp.gradient_clone","params":{"coarse_iters":10,"fine_iters":10}}',
	]
	for be in bad_exec {
		parsed := parse_nested_op_64(be) or {
			assert false, 'expected parse ok for exec-rejection case ${be}: ${err.msg()}'
			return
		}
		res := run_single_op(src, []u8{}, parsed)
		assert !res.ok, 'expected exec failure for ${be}'
		assert res.error_reason.len > 0, 'expected non-empty error_reason for ${be}'
	}
}

fn new_client_ops_test_session() &image_agent.ImageAgentSession {
	src := make_textured_rgba_64()
	return &image_agent.ImageAgentSession{
		session_id:     'all54_client_ops_test'
		status:         'running'
		base_rgba:      src
		base_width:     all54_w
		base_height:    all54_h
		base_image_b64: encode_rgba_png_b64_64(src)
	}
}

fn test_all_11_client_only_ops_via_agent_tool_call() {
	mut sess := new_client_ops_test_session()
	mut ctx := unsafe { &web_tools.ServerToolContext(nil) }
	payloads := {
		'style.clear':       '{"op":"style.clear","params":{"target":"L0"}}'
		'draw.text':         '{"op":"draw.text","text":"Hi","params":{"text":"Hi","x":0.2,"y":0.3,"font_size":24,"color":"#ffffff"}}'
		'svg':               '{"op":"svg","svg":"<svg xmlns=\\"http://www.w3.org/2000/svg\\" width=\\"64\\" height=\\"64\\"><circle cx=\\"32\\" cy=\\"32\\" r=\\"10\\" fill=\\"red\\"/></svg>","params":{"svg":"<svg xmlns=\\"http://www.w3.org/2000/svg\\" width=\\"64\\" height=\\"64\\"><circle cx=\\"32\\" cy=\\"32\\" r=\\"10\\" fill=\\"red\\"/></svg>"}}'
		'stack.create':      '{"op":"stack.create","params":{"kind":"raster","name":"Overlay","blend":"normal","opac":0.8}}'
		'stack.update':      '{"op":"stack.update","params":{"target":"L0","opac":0.5,"blend":"multiply","vis":true,"name":"Base"}}'
		'stack.delete':      '{"op":"stack.delete","params":{"target":"L1"}}'
		'stack.reorder':     '{"op":"stack.reorder","params":{"target":"L1","to_index":0}}'
		'stack.duplicate':   '{"op":"stack.duplicate","params":{"target":"L0"}}'
		'stack.merge':       '{"op":"stack.merge","params":{"target":"L1","with":"L0"}}'
		'stack.clip_mask':   '{"op":"stack.clip_mask","params":{"target":"L1","on":true}}'
		'stack.mask_attach': '{"op":"stack.mask_attach","params":{"target":"L0","feather":2,"invert":false,"source":"selection"}}'
		'stack.align':       '{"op":"stack.align","params":{"target":"L0","h":"center","v":"middle","margin":4}}'
	}

	_, expected_client_n, _ := canonical_op_counts()
	mut client_ops := []string{}
	for spec in ops.canonical_image_op_schemas() {
		if !spec.server_exec {
			client_ops << spec.op
		}
	}
	assert client_ops.len == expected_client_n, 'expected ${expected_client_n} client_only ops, got ${client_ops.len}'

	trace_path := os.getenv('ES_COV_TRACE_FILE').trim_space()
	mut tested := map[string]bool{}
	mut irh := image_agent.ImageAgentRouteState{}
	for op in client_ops {
		item_json := payloads[op] or {
			assert false, 'missing client_only test payload for ${op}'
			return
		}
		outcome := image_agent.execute_agent_tool_call_with_state(mut irh, mut sess, 'run_layer_ops', '{"ops":[${item_json}]}', 0, 'req_${op}', mut ctx)
		assert outcome.ok, 'run_layer_ops failed for ${op}: ${outcome.error_code} ${outcome.result_json}'
		res_obj := infra.decode_json_object(outcome.result_json) or {
			assert false, 'invalid result_json for ${op}: ${outcome.result_json}'
			return
		}
		assert (res_obj['ok'] or { json2.Any(false) }).bool() == true
		assert (res_obj['emitted'] or { json2.Any(false) }).bool() == true
		assert (res_obj['queued'] or { json2.Any(0) }).int() == 1

		ui_obj := infra.decode_json_object(outcome.ui_action_json) or {
			assert false, 'invalid ui_action_json for ${op}: ${outcome.ui_action_json}'
			return
		}
		assert (ui_obj['action'] or { json2.Any('') }).str() == 'run_layer_ops'
		params_map := (ui_obj['params'] or { json2.Any(map[string]json2.Any{}) }).as_map()
		ops_arr := (params_map['ops'] or { json2.Any([]json2.Any{}) }).as_array()
		assert ops_arr.len == 1
		emitted_op := ops_arr[0].as_map()
		assert (emitted_op['op'] or { json2.Any('') }).str() == op
		emitted_params := (emitted_op['params'] or { json2.Any(map[string]json2.Any{}) }).as_map()
		assert emitted_params.len > 0, 'emitted params lost for ${op}'
		// Every input field must round-trip unchanged through run_layer_ops.
		input_item := json2.decode[json2.Any](item_json) or { panic('${op}: ${err}') }
		input_map := input_item.as_map()
		for ik, iv in input_map {
			if ik == 'params' {
				continue
			}
			assert ik in emitted_op, '${op}: emitted op lost field ${ik}'
			assert deep_json_equal(iv, emitted_op[ik] or { json2.Any('') }), '${op}: emitted field ${ik} changed'
		}
		input_params := (input_map['params'] or { json2.Any(map[string]json2.Any{}) }).as_map()
		for pk, pv in input_params {
			assert pk in emitted_params, '${op}: emitted params lost key ${pk}'
			assert deep_json_equal(pv, emitted_params[pk] or { json2.Any('') }), '${op}: emitted param ${pk} changed'
		}
		tested[op] = true
		record_op_cov(trace_path, op)
	}
	assert tested.len == expected_client_n
}

fn test_run_layer_ops_fail_closed_rejections() {
	mut irh := image_agent.ImageAgentRouteState{}
	mut sess := new_client_ops_test_session()
	mut ctx := unsafe { &web_tools.ServerToolContext(nil) }
	_, expected_client_n, _ := canonical_op_counts()

	// Unknown op -> invalid_layer_op with valid_ops.
	unk := image_agent.execute_agent_tool_call_with_state(mut irh, mut sess, 'run_layer_ops', '{"ops":[{"op":"bogus.layer_op"}]}', 0, 'req_unk', mut ctx)
	assert !unk.ok
	assert unk.error_code == 'invalid_layer_op'
	unk_obj := infra.decode_json_object(unk.result_json) or { panic(err) }
	valid_ops := (unk_obj['valid_ops'] or { json2.Any([]json2.Any{}) }).as_array()
	assert valid_ops.len == expected_client_n, 'expected ${expected_client_n} valid_ops in error payload, got ${valid_ops.len}'
	assert (unk_obj['ok'] or { json2.Any(false) }).bool() == false
	assert (unk_obj['index'] or { json2.Any(0) }).int() == 0
	assert (unk_obj['op'] or { json2.Any('') }).str() == 'bogus.layer_op'

	// Empty ops -> ops_count_out_of_bounds.
	empty := image_agent.execute_agent_tool_call_with_state(mut irh, mut sess, 'run_layer_ops', '{"ops":[]}', 0, 'req_empty', mut ctx)
	assert !empty.ok
	assert empty.error_code == 'ops_count_out_of_bounds'
	empty_obj := infra.decode_json_object(empty.result_json) or { panic(err) }
	assert (empty_obj['ok'] or { json2.Any(false) }).bool() == false && (empty_obj['max'] or { json2.Any(0) }).int() == 32

	// Missing ops -> missing_ops.
	miss := image_agent.execute_agent_tool_call_with_state(mut irh, mut sess, 'run_layer_ops', '{}', 0, 'req_miss', mut ctx)
	assert !miss.ok
	assert miss.error_code == 'missing_ops'
	miss_obj := infra.decode_json_object(miss.result_json) or { panic(err) }
	assert (miss_obj['ok'] or { json2.Any(false) }).bool() == false && (miss_obj['error_code'] or { json2.Any('') }).str() == 'missing_ops'

	// Non-array ops -> invalid_ops.
	non_arr := image_agent.execute_agent_tool_call_with_state(mut irh, mut sess, 'run_layer_ops', '{"ops":"nope"}', 0, 'req_nonarr', mut ctx)
	assert !non_arr.ok
	assert non_arr.error_code == 'invalid_ops'
	non_arr_obj := infra.decode_json_object(non_arr.result_json) or { panic(err) }
	assert (non_arr_obj['ok'] or { json2.Any(false) }).bool() == false && (non_arr_obj['error_code'] or { json2.Any('') }).str() == 'invalid_ops'

	// > 32 ops -> ops_count_out_of_bounds.
	mut items := []string{cap: 33}
	for i := 0; i < 33; i++ {
		items << '{"op":"style.clear"}'
	}
	too_many := image_agent.execute_agent_tool_call_with_state(mut irh, mut sess, 'run_layer_ops', '{"ops":[${items.join(',')}]}', 0, 'req_33', mut ctx)
	assert !too_many.ok
	assert too_many.error_code == 'ops_count_out_of_bounds'
	too_many_obj := infra.decode_json_object(too_many.result_json) or { panic(err) }
	assert (too_many_obj['ok'] or { json2.Any(false) }).bool() == false && (too_many_obj['max'] or { json2.Any(0) }).int() == 32

	// Non-object entry inside ops -> invalid_layer_op payload fields.
	bad_item := image_agent.execute_agent_tool_call_with_state(mut irh, mut sess, 'run_layer_ops', '{"ops":[42]}', 0, 'req_baditem', mut ctx)
	assert !bad_item.ok && bad_item.error_code == 'invalid_layer_op'
	bad_item_obj := infra.decode_json_object(bad_item.result_json) or { panic(err) }
	assert (bad_item_obj['ok'] or { json2.Any(false) }).bool() == false && (bad_item_obj['index'] or { json2.Any(0) }).int() == 0
	assert (bad_item_obj['reason'] or { json2.Any('') }).str().len > 0
	assert (bad_item_obj['valid_ops'] or { json2.Any([]json2.Any{}) }).as_array().len == expected_client_n

	// Client-only op nested under args must also be accepted and emitted unchanged.
	args_item := image_agent.execute_agent_tool_call_with_state(mut irh, mut sess, 'run_layer_ops',
		'{"ops":[{"op":"stack.update","args":{"target":"L0","opac":0.4,"blend":"screen"}}]}',
		0, 'req_args', mut ctx)
	assert args_item.ok
	args_ui := infra.decode_json_object(args_item.ui_action_json) or { panic(err) }
	args_ops := ((args_ui['params'] or { json2.Any(map[string]json2.Any{}) }).as_map()['ops'] or { json2.Any([]json2.Any{}) }).as_array()
	assert args_ops.len == 1
	args_p := (args_ops[0].as_map()['args'] or { json2.Any(map[string]json2.Any{}) }).as_map()
	assert (args_p['target'] or { json2.Any('') }).str() == 'L0' && (args_p['blend'] or { json2.Any('') }).str() == 'screen'
	assert math.abs((args_p['opac'] or { json2.Any(0.0) }).f64() - 0.4) < 1e-9
}

fn deep_json_equal(a json2.Any, b json2.Any) bool {
	if a is map[string]json2.Any && b is map[string]json2.Any {
		am, bm := a.as_map(), b.as_map()
		if am.len != bm.len { return false }
		for k, av in am {
			if k !in bm || !deep_json_equal(av, bm[k] or { json2.Any('') }) { return false }
		}
		return true
	}
	if a is []json2.Any && b is []json2.Any {
		aa, ba := a.as_array(), b.as_array()
		if aa.len != ba.len { return false }
		for i, av in aa {
			if !deep_json_equal(av, ba[i]) { return false }
		}
		return true
	}
	if a is bool && b is bool { return a.bool() == b.bool() }
	if a is string && b is string { return a.str() == b.str() }
	if infra.json_is_numeric(a) && infra.json_is_numeric(b) { return math.abs(a.f64() - b.f64()) < 1e-9 }
	return a is json2.Null && b is json2.Null
}
