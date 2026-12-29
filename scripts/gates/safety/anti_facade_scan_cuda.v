// anti_facade_scan_cuda.v — CUDA-call argument parsing and classification for anti_facade_scan.v.
module main

import strings

fn extract_call_args(s string) string {
	mut out := strings.new_builder(s.len)
	mut pd := 1
	mut in_str := false
	mut q := u8(0)
	mut esc := false
	mut raw_str := false
	mut i := 0
	for i < s.len {
		ch := s[i]
		if in_str {
			out.write_u8(ch)
			if !raw_str {
				if esc {
					esc = false
					i++
					continue
				}
				if ch == 92 {
					esc = true
					i++
					continue
				}
			}
			if ch == q {
				in_str = false
				raw_str = false
			}
			i++
			continue
		}
		if is_quote(ch) {
			in_str = true
			q = ch
			raw_str = is_raw_quote_at(s, i)
			esc = false
			out.write_u8(ch)
			i++
			continue
		}
		if ch == 40 {
			pd++
		} else if ch == 41 {
			pd--
			if pd == 0 {
				return out.str()
			}
		}
		out.write_u8(ch)
		i++
	}
	return out.str()
}

fn split_top_args(s string) []string {
	mut out := []string{}
	mut pd := 0
	mut bd := 0
	mut sd := 0
	mut start := 0
	mut in_str := false
	mut q := u8(0)
	mut esc := false
	mut raw_str := false
	mut i := 0
	for i < s.len {
		ch := s[i]
		if in_str {
			if !raw_str {
				if esc {
					esc = false
					i++
					continue
				}
				if ch == 92 {
					esc = true
					i++
					continue
				}
			}
			if ch == q {
				in_str = false
				raw_str = false
			}
			i++
			continue
		}
		if is_quote(ch) {
			in_str = true
			q = ch
			raw_str = is_raw_quote_at(s, i)
			esc = false
			i++
			continue
		}
		if ch == 40 {
			pd++
		} else if ch == 41 {
			pd--
		} else if ch == 123 {
			bd++
		} else if ch == 125 {
			bd--
		} else if ch == 91 {
			sd++
		} else if ch == 93 {
			sd--
		} else if ch == 44 && pd == 0 && bd == 0 && sd == 0 {
			out << trim_ws(s[start..i])
			start = i + 1
		}
		i++
	}
	if start <= s.len {
		out << trim_ws(s[start..s.len])
	}
	return out
}

fn match_nil_at(s string, start int) int {
	if !starts_with_at(s, start, 'unsafe') {
		return -1
	}
	mut i := start + 6
	i = skip_spaces(s, i)
	if i >= s.len || s[i] != 123 {
		return -1
	}
	i++
	i = skip_spaces(s, i)
	if !starts_with_at(s, i, 'nil') {
		return -1
	}
	i += 3
	i = skip_spaces(s, i)
	if i >= s.len || s[i] != 125 {
		return -1
	}
	return i + 1
}

fn has_nil_pattern(s string) bool {
	mut i := 0
	for i < s.len {
		if match_nil_at(s, i) > 0 {
			return true
		}
		i++
	}
	return false
}

fn count_nil_pattern(s string) int {
	mut i := 0
	mut n := 0
	for i < s.len {
		end := match_nil_at(s, i)
		if end > 0 {
			n++
			i = end
			continue
		}
		i++
	}
	return n
}

fn has_literal_zero_arg(s string) bool {
	mut i := 0
	n := s.len
	for i < n {
		mut j := i
		if s[i] == 44 {
			j = i + 1
		} else if i == 0 {
			j = 0
		} else {
			i++
			continue
		}
		j = skip_spaces(s, j)
		if j < n && s[j] == 48 {
			j++
			j = skip_spaces(s, j)
			if j == n || s[j] == 44 {
				return true
			}
		}
		i++
	}
	return false
}

fn nth_arg(args []string, pos int) string {
	if pos < 1 || pos > args.len {
		return ''
	}
	return args[pos - 1]
}

fn nil_arg_at(args []string, pos int) bool {
	return has_nil_pattern(nth_arg(args, pos))
}

fn nil_positions_allowed(args []string, allowed []int) bool {
	upper := args.len + 1
	for i in 1 .. upper {
		if nil_arg_at(args, i) {
			mut ok := false
			for a in allowed {
				if a == i {
					ok = true
				}
			}
			if !ok {
				return false
			}
		}
	}
	return true
}

fn is_optional_null_call(fn_name string, args_s string, is_discarded bool) bool {
	if is_discarded {
		return false
	}
	args := split_top_args(args_s)
	argc := args.len
	if fn_name == 'sample_top_k_p' {
		if argc != 16 {
			return false
		}
		if !nil_positions_allowed(args, [2, 3, 5]) {
			return false
		}
		if (nil_arg_at(args, 2) || nil_arg_at(args, 3)) && nth_arg(args, 8) != '0' {
			return false
		}
		return true
	}
	if fn_name == 'diff_rmsnorm_bf16' {
		if argc != 10 {
			return false
		}
		if !nil_positions_allowed(args, [2, 3, 4]) {
			return false
		}
		if (nil_arg_at(args, 3) || nil_arg_at(args, 4)) && nth_arg(args, 9) != '0' {
			return false
		}
		return true
	}
	if fn_name == 'nc_dsa_kv_append_batched_dpos_fp8' {
		if argc != 17 {
			return false
		}
		if nth_arg(args, 12) == '0' && nth_arg(args, 13) == '0' && nth_arg(args, 14) == '0' && nth_arg(args, 15) == '1' && nth_arg(args, 16) == '0' {
			mut ok := true
			for i in 4 .. 12 {
				if !has_substr(nth_arg(args, i), 'nil') {
					ok = false
				}
			}
			if ok {
				return true
			}
		}
		if !nil_positions_allowed(args, [3, 8, 9]) {
			return false
		}
		return true
	}
	if fn_name == 'nc_dsa_kv_append_batched_dpos_f16' {
		if argc != 13 {
			return false
		}
		if !nil_positions_allowed(args, [3, 6]) {
			return false
		}
		return true
	}
	if fn_name == 'nc_dsa_kv_quant_append_fp8' {
		if argc != 16 {
			return false
		}
		if !nil_positions_allowed(args, [3, 8, 9]) {
			return false
		}
		return true
	}
	mut expected := 0
	mut staged_idx := 0
	if fn_name == 'gdn_step_v2' || fn_name == 'gdn_step_v2_f16state' {
		expected = 25
		staged_idx = 24
	} else if fn_name == 'gdn_step_v2_ckpt' || fn_name == 'gdn_step_v2_f16state_ckpt' {
		expected = 27
		staged_idx = 24
	} else if fn_name == 'gdn_step_v2_f16state_fused_norm_had' {
		expected = 31
		staged_idx = 30
	} else if fn_name == 'gdn_step_v2_f16state_ckpt_fused_norm_had' {
		expected = 33
		staged_idx = 30
	} else if fn_name == 'gdn_step_v2_int8state' {
		expected = 27
		staged_idx = 26
	} else if fn_name == 'gdn_step_v2_int8state_fused_norm_had' {
		expected = 35
		staged_idx = 34
	} else if fn_name == 'gdn_step_v2_fp8s_state' {
		expected = 29
		staged_idx = 26
	} else if fn_name == 'gdn_step_v2_fp8s_state_fused_norm_had' {
		expected = 35
		staged_idx = 32
	} else {
		return false
	}
	if argc != expected {
		return false
	}
	return nth_arg(args, staged_idx) == '3'
}

fn find_cuda_call(s string, from int) CudaMatch {
	mut i := from
	n := s.len
	for i + 5 <= n {
		if s[i] == 99 && s[i + 1] == 117 && s[i + 2] == 100 && s[i + 3] == 97 && s[i + 4] == 46 && (i == from || !is_ident_char(s[i - 1])) {
			mut j := i + 5
			if j < n && is_ident_start(s[j]) {
				name_start := j
				j++
				for j < n && is_ident_char(s[j]) {
					j++
				}
				name := s[name_start..j]
				for j < n && is_space(s[j]) {
					j++
				}
				if j < n && s[j] == 40 {
					return CudaMatch{
						found:      true
						fn_name:    name
						open_paren: j
					}
				}
			}
		}
		i++
	}
	return CudaMatch{}
}

fn starts_with_discarded_cuda(s string) bool {
	mut i := skip_spaces(s, 0)
	if i >= s.len || s[i] != 95 {
		return false
	}
	i++
	i = skip_spaces(s, i)
	if i >= s.len || s[i] != 61 {
		return false
	}
	i++
	i = skip_spaces(s, i)
	if !starts_with_at(s, i, 'cuda.') {
		return false
	}
	i += 5
	if i >= s.len || !is_ident_start(s[i]) {
		return false
	}
	i++
	for i < s.len && is_ident_char(s[i]) {
		i++
	}
	i = skip_spaces(s, i)
	return i < s.len && s[i] == 40
}

fn starts_with_discarded_density(s string) bool {
	mut i := skip_spaces(s, 0)
	if i >= s.len || s[i] != 95 {
		return false
	}
	i++
	i = skip_spaces(s, i)
	if i >= s.len || s[i] != 61 {
		return false
	}
	i++
	i = skip_spaces(s, i)
	if i >= s.len || !is_ident_start(s[i]) {
		return false
	}
	i++
	for i < s.len && (is_ident_char(s[i]) || s[i] == 46) {
		i++
	}
	i = skip_spaces(s, i)
	return i < s.len && s[i] == 40
}

fn process_stmt_one(seg string, rel string, line_no int, mut hits []string) {
	ms := mask_strings(seg)
	mut is_discarded := starts_with_discarded_cuda(ms)
	mut from := 0
	for {
		m := find_cuda_call(ms, from)
		if !m.found {
			break
		}
		mut args_s := ''
		if m.open_paren + 1 <= seg.len {
			args_s = seg[m.open_paren + 1..seg.len]
		}
		args := extract_call_args(args_s)
		masked_args := mask_strings(args)
		nil_cnt := count_nil_pattern(masked_args)
		has_zero := has_literal_zero_arg(masked_args)
		is_allowed := is_optional_null_call(m.fn_name, args, is_discarded)
		if !is_allowed && nil_cnt >= 2 && (is_discarded || has_zero) {
			reason := if is_discarded { 'discarded `_ = cuda.`' } else { 'literal 0 dimension arg' }
			hits << '${rel}:${line_no}: cuda.* call with ${nil_cnt} unsafe { nil } args (${reason})'
		}
		from = m.open_paren + 1
		is_discarded = false
	}
}
