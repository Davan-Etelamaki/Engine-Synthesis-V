module main

// Second pass: nested walk of ModelProto {1: pieces, 2: trainer_spec, 3:
// normalizer_spec}. Prints piece-type histogram, score stats, byte/user piece
// samples, and a full nested census of the trainer/normalizer blobs.
import os

union BitsF32 {
	bits u32
	val  f32
}

struct Reader {
mut:
	buf []u8
	pos int
}

fn (mut r Reader) varint() !u64 {
	mut val := u64(0)
	mut shift := u64(0)
	for {
		if r.pos >= r.buf.len {
			return error('varint past eof')
		}
		b := r.buf[r.pos]
		r.pos++
		val |= u64(b & 0x7f) << shift
		if b & 0x80 == 0 {
			break
		}
		shift += 7
		if shift > 63 {
			return error('varint overflow')
		}
	}
	return val
}

fn (mut r Reader) bytes(n int) ![]u8 {
	if r.pos + n > r.buf.len {
		return error('bytes past eof')
	}
	mut out := []u8{ len: n }
	copy(mut out[..], r.buf[r.pos .. r.pos + n])
	r.pos += n
	return out
}

fn esc(bs []u8) string {
	mut o := ''
	for b in bs {
		if b >= 32 && b < 127 && b != 92 {
			o += '${b:c}'
		} else {
			o += '\\x${b:02x}'
		}
	}
	return o
}

// nested census: walk every field of a message body
fn census(body []u8, label string, depth int) ! {
	mut r := Reader{ buf: body }
	mut counts := map[int]int{}
	mut samples := map[int]string{}
	mut maxseen := 0
	for r.pos < body.len {
		key := r.varint()!
		fnum := int(key >> 3)
		wt := int(key & 7)
		counts[fnum]++
		if fnum > maxseen {
			maxseen = fnum
		}
		mut s := ''
		match wt {
			0 {
				v := r.varint()!
				s = 'varint ${v}'
			}
			2 {
				n := int(r.varint()!)
				b := r.bytes(n)!
				shown := if n <= 40 { esc(b) } else { esc(b[..40]) + '..' }
				s = 'bytes(${n}) "${shown}"'
			}
			5 {
				b := r.bytes(4)!
				u := u32(b[0]) | u32(b[1]) << 8 | u32(b[2]) << 16 | u32(b[3]) << 24
				f := unsafe { BitsF32{ bits: u }.val }
				s = 'fixed32 u=${u} f=${f}'
			}
			1 {
				_ = r.bytes(8)!
				s = 'fixed64'
			}
			else {
				eprintln('${label}: bad wt ${wt}')
				return
			}
		}
		if !(fnum in samples) {
			samples[fnum] = s
		}
	}
	println('== ${label} depth=${depth} fields=${counts.len}(max=${maxseen})')
	mut ks := counts.keys()
	ks.sort()
	for f in ks {
		println('   f${f} x${counts[f]} :: ${samples[f]}')
	}
}

fn main() {
	path := os.args[1]
	data := os.read_bytes(path) or {
		eprintln('read fail: ${err}')
		exit(1)
	}
	mut r := Reader{ buf: data }
	mut types := map[int]int{}
	mut max_score := 0.0
	mut min_score := 0.0
	mut n_pieces := 0
	mut byte_piece := ''
	mut user_piece := ''
	mut normal_piece := ''
	mut first_three := []string{}
	mut probe := map[int]string{}
	for r.pos < data.len {
		key := r.varint()!
		fnum := int(key >> 3)
		wt := int(key & 7)
		match wt {
			2 {
				n := int(r.varint()!)
				b := r.bytes(n)!
				if fnum == 1 {
					// piece message: 1=piece, 2=f32 score, 3=type
					mut pr := Reader{ buf: b }
					mut piece := ''
					mut score := 0.0
					mut ptype := -1
					for pr.pos < b.len {
						k2 := pr.varint()!
						f2 := int(k2 >> 3)
						w2 := int(k2 & 7)
						match w2 {
							2 {
								nn := int(pr.varint()!)
								bb := pr.bytes(nn)!
								if f2 == 1 {
									piece = esc(bb)
								}
							}
							5 {
								fb := pr.bytes(4)!
								u := u32(fb[0]) | u32(fb[1]) << 8 | u32(fb[2]) << 16 | u32(fb[3]) << 24
								if f2 == 2 {
									score = unsafe { BitsF32{ bits: u }.val }
								}
							}
							0 {
								vv := pr.varint()!
								if f2 == 3 {
									ptype = int(vv)
								}
							}
							else {
								pr.skip_wire(w2)!
							}
						}
					}
					types[ptype]++
					if n_pieces == 0 {
						min_score = score
						max_score = score
					}
					if score > max_score {
						max_score = score
					}
					if score < min_score {
						min_score = score
					}
					if n_pieces < 3 {
						first_three << '"${piece}" score=${score} type=${ptype}'
					}
					if n_pieces in [0, 1, 2, 3, 4, 5, 240811, 866, 23391, 1902, 240785, 144626, 12811] {
						probe[n_pieces] = '"${piece}" score=${score} type=${ptype}'
					}
					if ptype == 6 && byte_piece == '' {
						byte_piece = piece
					}
					if ptype == 4 && user_piece == '' {
						user_piece = piece
					}
					if ptype == 1 && normal_piece == '' {
						normal_piece = piece
					}
					n_pieces++
				} else if fnum == 2 || fnum == 3 {
					census(b, 'top_${fnum}', 1)!
				}
			}
			0 {
				_ = r.varint()!
			}
			else {
				r.skip_wire(wt)!
			}
		}
	}
	println('pieces=${n_pieces} types=${types.str()}')
	println('score_min=${min_score} score_max=${max_score}')
	println('first: ${first_three.join(' | ')}')
	println('samples: type2="${byte_piece}" type4="${user_piece}" type1="${normal_piece}"')
	mut pk := probe.keys()
	pk.sort()
	for idx in pk {
		println('probe[$idx] = ${probe[idx]}')
	}
}

fn (mut r Reader) skip_wire(wt int) ! {
	match wt {
		0 {
			_ = r.varint()!
		}
		1 {
			_ = r.bytes(8)!
		}
		2 {
			n := int(r.varint()!)
			_ = r.bytes(n)!
		}
		5 {
			_ = r.bytes(4)!
		}
		else {
			return error('skip bad wt ${wt}')
		}
	}
}
