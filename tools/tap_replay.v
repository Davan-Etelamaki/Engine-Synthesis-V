module main
// tap_replay.v — independent gold-canon replay of boot#6 final-tap trio (0.6B testbed).
// Leg A (gating): rms_final(final_hidden_pre; w=model.norm.weight, eps) in fp32,
//                 per-row cosine vs final_head_in tap. Pure independent recompute.
// Leg B (diagnostic): head_in_ref x model.embed_tokens.weight (tied lm_head, stored
//                 plain F16) fp32-accumulated, per-row cosine vs final_logits_f16 tap.
//                 Reported, not gated: engine lm_head is EXL3-trellis-quantized, so
//                 cos dips toward ~0.99 are quantization noise, not numeric drift.
// Usage: tap_replay <taps_dir> <safetensors> <embed_off> <vocab> <hidden> <eps> <norm_w.bin>
//                  [logit_mod] [out_tsv] [shards shard_id]
import os
import math

fn build_f16_lut() []f32 {
	mut s := []f64{ len: 31 }
	mut sc := 1.0 / 16384.0 // 2^-14
	for e in 1..31 {
		s[e] = sc
		sc *= 2.0
	}
	sub_sc := 1.0 / 16777216.0 // 2^-24
	mut lut := []f32{ len: 65536 }
	for bits in 0..65536 {
		u := u16(bits)
		exp := (u >> 10) & 0x1F
		man := u & 0x3FF
		if exp == 0x1F {
			lut[bits] = 0.0 // specials classified separately from raw bits
			continue
		}
		sgn := if u >> 15 != 0 { -1.0 } else { 1.0 }
		mut v := 0.0
		if exp == 0 {
			v = sgn * f64(man) * sub_sc
		} else {
			v = sgn * (1.0 + f64(man) / 1024.0) * s[int(exp)]
		}
		lut[bits] = f32(v)
	}
	return lut
}

// 0 finite, 1 inf, 2 nan
fn f16_special(bits u16) int {
	if (bits >> 10) & 0x1F == 0x1F {
		if bits & 0x3FF != 0 {
			return 2
		}
		return 1
	}
	return 0
}

fn load_u16(path string) ![]u16 {
	b := os.read_bytes(path) or {
		return error('cannot read $path')
	}
	if b.len % 2 != 0 {
		unsafe { b.free() }
		return error('odd bytes $path')
	}
	mut v := []u16{ len: b.len / 2 }
	for i := 0; i < b.len / 2; i += 1 {
		v[i] = u16(b[i * 2]) | u16(b[i * 2 + 1]) << 8
	}
	unsafe { b.free() }
	return v
}

fn row_cos(a []f32, b []f32) f64 {
	mut dot := 0.0
	mut na := 0.0
	mut nb := 0.0
	for i := 0; i < a.len; i += 1 {
		dot += a[i] * b[i]
		na += a[i] * a[i]
		nb += b[i] * b[i]
	}
	if na <= 0.0 || nb <= 0.0 {
		if na <= 0.0 && nb <= 0.0 {
			return 1.0
		}
		return 0.0
	}
	return dot / (math.sqrt(na) * math.sqrt(nb))
}

fn main() {
	if os.args.len < 8 {
		eprintln('usage: tap_replay <taps_dir> <safetensors> <embed_off> <vocab> <hidden> <eps> <norm_w.bin> [logit_mod] [out_tsv] [shards shard_id]')
		exit(2)
	}
	taps_dir := os.args[1]
	safer := os.args[2]
	embed_off := os.args[3].u64()
	vocab := os.args[4].int()
	hidden := os.args[5].int()
	eps := os.args[6].f64()
	norm_path := os.args[7]
	logit_mod := if os.args.len > 8 { os.args[8].int() } else { 1 }
	out_tsv := if os.args.len > 9 { os.args[9] } else { 'replay_steps.tsv' }
	shards := if os.args.len > 10 { os.args[10].int() } else { 1 }
	shard_id := if os.args.len > 11 { os.args[11].int() } else { 0 }

	lut := build_f16_lut()

	w16 := load_u16(norm_path) or {
		eprintln('norm weight: $err')
		exit(2)
	}
	if w16.len != hidden {
		eprintln('norm weight len $w16.len != hidden $hidden')
		exit(2)
	}
	mut w := []f32{ len: hidden }
	for i := 0; i < hidden; i += 1 {
		if f16_special(w16[i]) != 0 {
			eprintln('non-finite norm weight at $i')
			exit(2)
		}
		w[i] = lut[w16[i]]
	}

	// tied lm_head = model.embed_tokens.weight, stored plain F16; resident f32 copy
	fb := os.read_bytes(safer) or {
		eprintln('read $safer: $err')
		exit(2)
	}
	need := vocab * hidden * 2
	if int(embed_off) + need > fb.len {
		eprintln('embed slice ${embed_off}+$need past file $fb.len')
		exit(2)
	}
	mut embed := []f32{ len: vocab * hidden }
	for k in 0..vocab * hidden {
		p := int(embed_off) + k * 2
		bits := u16(fb[p]) | u16(fb[p + 1]) << 8
		if f16_special(bits) != 0 {
			eprintln('non-finite embed weight at $k')
			exit(2)
		}
		embed[k] = lut[bits]
	}
	unsafe { fb.free() }

	// enumerate steps
	names := os.ls(taps_dir) or {
		eprintln('ls $taps_dir: $err')
		exit(2)
	}
	mut steps := []int{}
	sfx := '_final_hidden_pre.bin'
	for n in names {
		if n.ends_with(sfx) {
			pre := n.all_before(sfx)
			if pre.len > 0 && pre.is_int() {
				s := pre.int()
				if shards <= 1 || s % shards == shard_id {
					steps << s
				}
			}
		}
	}
	steps.sort(a < b)
	if steps.len == 0 {
		eprintln('no taps in $taps_dir for shard $shard_id/$shards')
		exit(2)
	}

	mut sa_rows := 0
	mut sa_min := 2.0
	mut sa_sum := 0.0
	mut sa_below := 0
	mut sb_rows := 0
	mut sb_min := 2.0
	mut sb_sum := 0.0
	mut sb_below := 0
	mut bad := 0
	mut tsv := []string{}

	mut ra := []f32{ len: hidden }
	mut rb := []f32{ len: hidden }
	mut rl := []f32{ len: vocab }
	mut tb := []f32{ len: vocab }

	for si, s in steps {
		hp := load_u16(os.join_path(taps_dir, '${s}_final_hidden_pre.bin')) or {
			eprintln('step $s hidden_pre: $err')
			exit(2)
		}
		hi := load_u16(os.join_path(taps_dir, '${s}_final_head_in.bin')) or {
			eprintln('step $s head_in: $err')
			exit(2)
		}
		lg := load_u16(os.join_path(taps_dir, '${s}_final_logits_f16.bin')) or {
			eprintln('step $s logits: $err')
			exit(2)
		}
		rows := hp.len / hidden
		if rows * hidden != hp.len || hi.len != hp.len {
			eprintln('step $s shape mismatch hp=${hp.len} hi=${hi.len}')
			exit(2)
		}
		lrows := lg.len / vocab
		do_logits := logit_mod > 0 && (si % logit_mod == 0) && lrows >= rows
		mut worst_a := 2.0
		mut worst_b := 2.0
		for r := 0; r < rows; r += 1 {
			base := r * hidden
			mut ss := 0.0
			mut badrow := false
			for i := 0; i < hidden; i += 1 {
				hbits := hp[base + i]
				if f16_special(hbits) != 0 || f16_special(hi[base + i]) != 0 {
					badrow = true
					break
				}
				x := f64(lut[hbits])
				ss += x * x
			}
			if badrow {
				bad += 1
				continue
			}
			inv := 1.0 / math.sqrt(ss / hidden + eps)
			for i := 0; i < hidden; i += 1 {
				ra[i] = lut[hp[base + i]] * inv * w[i]
				rb[i] = lut[hi[base + i]]
			}
			cos := row_cos(ra, rb)
			sa_rows += 1
			sa_sum += cos
			if cos < 0.999 {
				sa_below += 1
			}
			if cos < sa_min {
				sa_min = cos
			}
			if cos < worst_a {
				worst_a = cos
			}
			if do_logits {
				lb := r * vocab
				mut lbad := false
				for j := 0; j < vocab; j += 1 {
					lbits := lg[lb + j]
					if f16_special(lbits) != 0 {
						lbad = true
						break
					}
					ebase := j * hidden
					mut acc := 0.0
					for i := 0; i < hidden; i += 1 {
						acc += f64(ra[i]) * f64(embed[ebase + i])
					}
					rl[j] = f32(acc)
					tb[j] = lut[lbits]
				}
				if lbad {
					bad += 1
					continue
				}
				cb := row_cos(rl, tb)
				sb_rows += 1
				sb_sum += cb
				if cb < 0.999 {
					sb_below += 1
				}
				if cb < sb_min {
					sb_min = cb
				}
				if cb < worst_b {
					worst_b = cb
				}
			}
		}
		line := if do_logits { '$s\t$rows\t$lrows\t$worst_a\t$worst_b' } else { '$s\t$rows\t$lrows\t$worst_a\tskipped' }
		tsv << line
		unsafe { hp.free() }
		unsafe { hi.free() }
		unsafe { lg.free() }
	}
	mean_a := if sa_rows > 0 { sa_sum / sa_rows } else { 0.0 }
	mean_b := if sb_rows > 0 { sb_sum / sb_rows } else { 0.0 }
	verdict := if sa_min >= 0.999 && sa_below == 0 && bad == 0 { 'PASS' } else { 'FAIL' }
	os.write_file(out_tsv, tsv.join('\n') + '\n') or {}
	println('TAP_REPLAY shard=$shard_id/$shards $verdict')
	println('legA_rms_final rows=$sa_rows min=${sa_min:.9f} mean=${mean_a:.9f} below0.999=$sa_below')
	println('legB_logits_embed rows=$sb_rows min=${sb_min:.9f} mean=${mean_b:.9f} below0.999=$sb_below (diagnostic; quantization-noise-limited)')
	println('bad_rows=$bad steps=${steps.len} tsv=$out_tsv logit_mod=$logit_mod')
	if verdict == 'FAIL' {
		exit(1)
	}
}
