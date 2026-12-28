module main

// tap_diag.v — independent sanity check for tap_replay inputs.
// Decodes f16 WITHOUT the tap_replay LUT, recomputes the rmsnorm leg for a
// few rows of one step, and prints cos under three hypotheses:
//   plain-nogain : cos(rmsnorm(hp, w=1), hi)
//   with-w       : cos(rmsnorm(hp, w=norm_w), hi)
//   raw          : cos(hp, hi) — detects a pure scaling relation
// Pattern mirrors tap_replay.v: load_u16 byte-stitching + os.args (no ptr
// casts). Exit 0 always (diagnostic tool).
import os
import math

fn f16dec(bits u16) f64 {
	exp := (bits >> 10) & 0x1f
	mant := bits & 0x3ff
	mut v := 0.0
	if exp == 0 {
		v = f64(mant) / 1024.0 * math.pow(2.0, -14.0)
	} else if exp == 0x1f {
		v = if mant == 0 { 1e300 } else { 0.0 } // inf->big, nan->0 marker
	} else {
		v = (1.0 + f64(mant) / 1024.0) * math.pow(2.0, f64(exp) - 15.0)
	}
	if bits >> 15 != 0 {
		v = -v
	}
	return v
}

fn load_u16(path string) ![]u16 {
	b := os.read_bytes(path) or { return error('read ${path}: ${err}') }
	if b.len % 2 != 0 {
		unsafe { b.free() }
		return error('${path}: odd byte count ${b.len}')
	}
	n := b.len / 2
	mut v := []u16{len: n}
	for i := 0; i < n; i += 1 {
		v[i] = u16(b[i * 2]) | u16(b[i * 2 + 1]) << 8
	}
	unsafe { b.free() }
	return v
}

fn row_cos(a []f64, b []f64) f64 {
	mut da := 0.0
	mut db := 0.0
	mut dot := 0.0
	for i := 0; i < a.len; i += 1 {
		da += a[i] * a[i]
		db += b[i] * b[i]
		dot += a[i] * b[i]
	}
	den := math.sqrt(da) * math.sqrt(db)
	return if den > 0 { dot / den } else { 2.0 }
}

fn main() {
	args := os.args
	if args.len < 4 {
		eprintln('usage: tap_diag <step_hp.bin> <step_hi.bin> <norm_w.bin> [hidden=1024] [eps=1e-6] [nrows=8]')
		exit(2)
	}
	hidden := if args.len > 4 { args[4].int() } else { 1024 }
	eps := if args.len > 5 { args[5].f64() } else { 1e-6 }
	nrows := if args.len > 6 { args[6].int() } else { 8 }
	hp := load_u16(args[1]) or {
		println('read hp: $err')
		exit(2)
	}
	hi := load_u16(args[2]) or {
		println('read hi: $err')
		exit(2)
	}
	w16 := load_u16(args[3]) or {
		println('read w: $err')
		exit(2)
	}
	mut w := []f64{len: w16.len}
	for i := 0; i < w16.len; i += 1 {
		w[i] = f16dec(w16[i])
	}
	wr := w16.len
	rows := hp.len / hidden
	println('hp elems=${hp.len} hi elems=${hi.len} w elems=$wr rows=$rows hidden=$hidden')
	mut x := []f64{len: hidden}
	mut y := []f64{len: hidden}
	mut r1 := []f64{len: hidden}
	mut r2 := []f64{len: hidden}
	mut mm1 := 0.0
	mut mm2 := 0.0
	mut mraw := 0.0
	mut mn1 := 2.0
	mut mn2 := 2.0
	nr := if nrows > rows { rows } else { nrows }
	for r := 0; r < nr; r += 1 {
		base := r * hidden
		mut ss := 0.0
		for i := 0; i < hidden; i += 1 {
			x[i] = f16dec(hp[base + i])
			y[i] = f16dec(hi[base + i])
			ss += x[i] * x[i]
		}
		inv := 1.0 / math.sqrt(ss / f64(hidden) + eps)
		for i := 0; i < hidden; i += 1 {
			r1[i] = x[i] * inv
			mut wi := 1.0
			if i < wr {
				wi = w[i]
			}
			r2[i] = x[i] * inv * wi
		}
		c1 := row_cos(r1, y)
		c2 := row_cos(r2, y)
		cr := row_cos(x, y)
		mm1 += c1
		mm2 += c2
		mraw += cr
		if c1 < mn1 {
			mn1 = c1
		}
		if c2 < mn2 {
			mn2 = c2
		}
		if r == 0 {
			print('hp[0..8]: ')
			for i := 0; i < 8; i += 1 {
				print('${x[i]:.4f} ')
			}
			print('\nhi[0..8]: ')
			for i := 0; i < 8; i += 1 {
				print('${y[i]:.4f} ')
			}
			print('\nw[0..8] : ')
			for i := 0; i < 8 && i < wr; i += 1 {
				print('${w[i]:.4f} ')
			}
			println('\ncos nogain=$c1 withw=$c2 raw=$cr')
		}
	}
	println('over $nr rows: nogain mean=${mm1 / f64(nr)} min=${mn1:.6f} | withw mean=${mm2 / f64(nr)} min=${mn2:.6f} | raw mean=${mraw / f64(nr)}')
}
