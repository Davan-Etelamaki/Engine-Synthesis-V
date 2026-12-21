module cognition

// Reference O(W^2) brute-force detector for the exact specification of
// detect_arg_repetition_loop: returns true iff the tail of `s` ends with
// any substring of length p in 16..128 repeated >= 4 consecutive times.
fn brute_force_arg_repetition_loop(s string) bool {
	n := s.len
	if n < 64 {
		return false
	}
	w := if n < 512 { n } else { 512 }
	max_p := if w / 4 < 128 { w / 4 } else { 128 }
	for p := 16; p <= max_p; p++ {
		mut ok := true
		for j := 0; j < 3 * p; j++ {
			if s[n - 1 - j] != s[n - 1 - (p + j)] {
				ok = false
				break
			}
		}
		if ok {
			return true
		}
	}
	return false
}

fn test_z_array_equivalence_periodic_aperiodic_and_boundaries() {
	// 1. Boundary lengths around 64 (min 4*16) and 512 (window cap).
	short_pat := '0123456789abcdef' // len = 16
	assert !detect_arg_repetition_loop('')
	assert !detect_arg_repetition_loop(short_pat.repeat(3))
	assert !detect_arg_repetition_loop(short_pat.repeat(3) + '0123456789abcde') // 63 bytes
	assert detect_arg_repetition_loop(short_pat.repeat(4)) // exact 64 bytes

	// 2. Period boundaries: p=15 (too short unless 4*p' matches), p=16, p=17, p=64, p=128, p=129.
	for p in [15, 16, 17, 31, 32, 64, 127, 128, 129] {
		mut pat := []u8{len: p}
		for i := 0; i < p; i++ {
			pat[i] = u8(`a` + (i * 7 + 3) % 26)
		}
		// Make pattern primitive (break accidental sub-periodicity).
		pat[p - 1] = `!`
		unit := pat.bytestr()

		// 3 copies -> must be false for both.
		s3 := 'prefix_noise_' + unit.repeat(3)
		assert detect_arg_repetition_loop(s3) == brute_force_arg_repetition_loop(s3)
		assert !detect_arg_repetition_loop(s3)

		// 4 copies -> true iff 16 <= p <= 128.
		s4 := 'prefix_noise_' + unit.repeat(4)
		got4 := detect_arg_repetition_loop(s4)
		want4 := brute_force_arg_repetition_loop(s4)
		assert got4 == want4, 'mismatch at p=${p}: got=${got4} want=${want4}'
		if p >= 16 && p <= 128 {
			assert got4
		} else {
			assert !got4
		}

		// Trailing 1-byte perturbation breaks the 4x tail repetition.
		s4_broken := s4 + '?'
		assert detect_arg_repetition_loop(s4_broken) == brute_force_arg_repetition_loop(s4_broken)
	}

	// 3. Deterministic pseudo-random aperiodic + partially periodic corpus.
	mut state := u64(0x9e3779b97f4a7c15)
	for trial := 0; trial < 80; trial++ {
		length := 60 + (trial * 13) % 600
		mut buf := []u8{len: length}
		for i := 0; i < length; i++ {
			state = state * 6364136223846793005 + 1442695040888963407
			buf[i] = u8(`a` + int((state >> 56) % 4))
		}
		s := buf.bytestr()
		assert detect_arg_repetition_loop(s) == brute_force_arg_repetition_loop(s)
	}
}
