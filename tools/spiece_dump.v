module main

// Standalone inspector for a SentencePiece ModelProto: walks the protobuf wire
// format field-by-field and prints a structural census (field numbers, wire
// types, counts, first/last samples). Feeds the tokenizer port design; no
// project deps.
import os

union BitsF64 {
	bits u64
	val  f64
}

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
			return error('varint past eof at ${r.pos}')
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

fn u64_le(b []u8) u64 {
	mut v := u64(0)
	for i := 0; i < 8 && i < b.len; i++ {
		v |= u64(b[i]) << (8 * i)
	}
	return v
}

fn main() {
	if os.args.len < 2 {
		eprintln('usage: spiece_dump <model.proto>')
		exit(2)
	}
	path := os.args[1]
	data := os.read_bytes(path) or {
		eprintln('read fail: ${err}')
		exit(1)
	}
	eprintln('file ${path} size ${data.len}')
	mut r := Reader{ buf: data }
	mut counts := map[int]int{}
	mut first_seen := map[string]string{}
	mut last_samples := map[string]string{}
	for r.pos < data.len {
		key := r.varint()!
		fnum := int(key >> 3)
		wt := int(key & 7)
		counts[fnum]++
		tag := '${fnum}:${wt}'
		mut sample := ''
		match wt {
			0 {
				v := r.varint()!
				sample = 'varint ${v}'
			}
			2 {
				n := int(r.varint()!)
				b := r.bytes(n)!
				shown := if n <= 48 { esc(b) } else { esc(b[..48]) + '..' }
				sample = 'len=${n} "${shown}"'
			}
			1 {
				b := r.bytes(8)!
				u := u64_le(b)
				d := unsafe { BitsF64{ bits: u }.val }
				sample = 'u64=${u} f64=${d}'
			}
			5 {
				_ = r.bytes(4)!
				sample = 'fixed32'
			}
			else {
				eprintln('bad wiretype ${wt} at field ${fnum}')
				exit(1)
			}
		}
		if !(tag in first_seen) {
			first_seen[tag] = sample
		}
		last_samples[tag] = sample
	}
	mut ks := counts.keys()
	ks.sort()
	for f in ks {
		for w in [0, 1, 2, 5] {
			tk := '${f}:${w}'
			if tk in first_seen {
				println('field ${tk} count=${counts[f]} first: ${first_seen[tk]} last: ${last_samples[tk]}')
			}
		}
	}
}
