module security

import contracts
import crypto.sha256
import os
import strings
import sync

// Policy directory SHA-256 integrity manifest with bounded traversal and
// TOCTOU-resistant file reading. `main_bootstrap.v` wires
// `sys.read_regular_relative_nofollow` unconditionally in `run_serve_mode` for
// race-free openat(O_DIRECTORY|O_NOFOLLOW) FD walks; when unset (e.g., isolated
// unit tests), the fallback verifies relative segments with lstat, opens via
// mode 'rbn' with no_follow=true (O_NONBLOCK prevents FIFO hangs), checks
// f.stat() regular + size cap, and detects concurrent growth/shrinkage.

const policy_dir_max_depth = 16
const policy_dir_max_dirs = 1024
const policy_dir_max_files = 4096
const policy_dir_max_file_bytes = u64(16 * 1024 * 1024)
const policy_dir_max_total_bytes = u64(64 * 1024 * 1024)
const policy_dir_read_chunk_bytes = 64 * 1024

struct SafePolicyReaderState {
mut:
	mu     sync.Mutex
	reader contracts.SafePolicyFileReaderFn = unsafe { nil }
}

const safe_policy_reader_state = &SafePolicyReaderState{}

fn safe_policy_reader_state_ref() &SafePolicyReaderState {
	return unsafe { safe_policy_reader_state }
}

// set_safe_policy_file_reader registers the FD-walking symlink-safe reader
// used by compute_dir_sha256_manifest and hash_policy_file_bounded.
pub fn set_safe_policy_file_reader(reader contracts.SafePolicyFileReaderFn) {
	mut st := safe_policy_reader_state_ref()
	st.mu.@lock()
	st.reader = reader
	st.mu.unlock()
}

fn get_safe_policy_file_reader() contracts.SafePolicyFileReaderFn {
	st := safe_policy_reader_state_ref()
	st.mu.@lock()
	r := st.reader
	st.mu.unlock()
	return r
}

fn validate_policy_rel_segments(base_dir string, rel string) ![]string {
	if base_dir.len == 0 || base_dir.contains('\x00') {
		return error('policy directory base path is invalid')
	}
	if base_dir.len > 1 && base_dir.ends_with('/') {
		return error('policy directory root must not end with trailing slash: ${base_dir}')
	}
	if rel.len == 0 || rel.contains('\x00') || rel.starts_with('/') || rel.ends_with('/')
		|| rel.contains('\\') {
		return error('policy relative path is invalid: ${rel}')
	}
	parts := rel.split('/')
	for seg in parts {
		if seg.len == 0 || seg == '.' || seg == '..' {
			return error('policy relative path contains forbidden segment: ${rel}')
		}
	}
	return parts
}

fn collect_policy_dir_files_with_limits(base string, rel string, depth int, max_depth int, mut dir_count &int, max_dirs int, max_files int, max_file_bytes u64, mut out []string) ! {
	if depth > max_depth {
		return error('policy directory exceeds max depth ${max_depth}')
	}
	cur := if rel.len == 0 { base } else { os.join_path(base, rel) }
	entries := os.ls(cur)!
	for name in entries {
		child_rel := if rel.len == 0 { name } else { '${rel}/${name}' }
		full := os.join_path(base, child_rel)
		st := os.lstat(full)!
		ftype := st.mode & 0o170000
		if ftype == 0o120000 {
			return error('policy directory rejects symlink: ${child_rel}')
		}
		if ftype == 0o040000 {
			if *dir_count >= max_dirs {
				return error('policy directory exceeds max directory count ${max_dirs}')
			}
			unsafe {
				*dir_count += 1
			}
			collect_policy_dir_files_with_limits(base, child_rel, depth + 1, max_depth,
				mut dir_count, max_dirs, max_files, max_file_bytes, mut out)!
		} else if ftype == 0o100000 {
			if out.len >= max_files {
				return error('policy directory exceeds max file count ${max_files}')
			}
			if st.size > max_file_bytes {
				return error('policy file exceeds max size ${max_file_bytes}: ${child_rel}')
			}
			out << child_rel
		} else {
			return error('policy directory rejects non-regular entry: ${child_rel}')
		}
	}
}

fn collect_policy_dir_files(base string, rel string, mut out []string) ! {
	mut dir_count := 0
	collect_policy_dir_files_with_limits(base, rel, 0, policy_dir_max_depth, mut &dir_count,
		policy_dir_max_dirs, policy_dir_max_files, policy_dir_max_file_bytes, mut out)!
}

fn read_regular_file_bounded_fallback(path string, max_bytes u64, label string) ![]u8 {
	if path.len == 0 || path.contains('\x00') {
		return error('${label}: invalid path')
	}
	if path.len > 1 && path.ends_with('/') {
		return error('${label}: path must not end with trailing slash: ${path}')
	}
	mut f := os.open_file_opts(path, mode: 'rbn', no_follow: true)!
	defer {
		f.close()
	}
	fst := f.stat()!
	if (fst.mode & 0o170000) != 0o100000 {
		return error('${label}: target is not a regular file: ${path}')
	}
	if fst.size > max_bytes {
		return error('${label}: file exceeds max size ${max_bytes}: ${path}')
	}
	mut out := []u8{cap: int(fst.size)}
	mut buf := []u8{len: policy_dir_read_chunk_bytes}
	mut read_bytes := u64(0)
	for {
		n := f.read(mut buf) or {
			if err is os.Eof {
				break
			}
			return error('${label}: read failed: ${path}')
		}
		if n <= 0 {
			break
		}
		got := u64(n)
		if got > max_bytes || read_bytes > max_bytes - got {
			return error('${label}: file exceeds max size ${max_bytes}: ${path}')
		}
		if got > fst.size || read_bytes > fst.size - got {
			return error('${label}: file grew concurrently during read: ${path}')
		}
		read_bytes += got
		out << buf[..n]
	}
	if read_bytes != fst.size {
		return error('${label}: file changed size during read: ${path}')
	}
	return out
}

fn hash_policy_file_fallback_nofollow(base_dir string, rel string, parts []string, eff_cap u64) !(u64, string) {
	mut cur := base_dir
	root_st := os.lstat(cur)!
	if (root_st.mode & 0o170000) != 0o040000 {
		return error('policy directory root is not a real directory: ${base_dir}')
	}
	for i := 0; i < parts.len - 1; i++ {
		cur = os.join_path(cur, parts[i])
		dst := os.lstat(cur)!
		if (dst.mode & 0o170000) != 0o040000 {
			return error('policy directory component is symlink or non-directory: ${rel}')
		}
	}
	full := os.join_path(cur, parts[parts.len - 1])
	mut f := os.open_file_opts(full, mode: 'rbn', no_follow: true)!
	defer {
		f.close()
	}
	fst := f.stat()!
	if (fst.mode & 0o170000) != 0o100000 {
		return error('policy file changed to non-regular entry: ${rel}')
	}
	if fst.size > eff_cap {
		return error('policy file exceeds max size ${eff_cap}: ${rel}')
	}
	mut h := sha256.new()
	mut buf := []u8{len: policy_dir_read_chunk_bytes}
	mut read_bytes := u64(0)
	for {
		n := f.read(mut buf) or {
			if err is os.Eof {
				break
			}
			return error('policy file read failed: ${rel}')
		}
		if n <= 0 {
			break
		}
		got := u64(n)
		if got > eff_cap || read_bytes > eff_cap - got {
			return error('policy file exceeds max size ${eff_cap}: ${rel}')
		}
		if got > fst.size || read_bytes > fst.size - got {
			return error('policy file grew concurrently during read: ${rel}')
		}
		read_bytes += got
		h.write(buf[..n])!
	}
	if read_bytes != fst.size {
		return error('policy file changed size during read: ${rel}')
	}
	return read_bytes, h.sum([]).hex()
}

fn hash_policy_file_bounded(base_dir string, rel string, max_file_bytes u64, mut total_bytes &u64, max_total_bytes u64) !(u64, string) {
	parts := validate_policy_rel_segments(base_dir, rel)!
	if *total_bytes > max_total_bytes {
		return error('policy directory exceeds max total size ${max_total_bytes}')
	}
	remaining := max_total_bytes - *total_bytes
	eff_cap := if max_file_bytes < remaining { max_file_bytes } else { remaining }
	reader := get_safe_policy_file_reader()
	if reader != unsafe { nil } {
		data := reader(base_dir, rel, eff_cap, 'policy_manifest')!
		flen := u64(data.len)
		if flen > eff_cap {
			return error('policy file exceeds max size ${eff_cap}: ${rel}')
		}
		unsafe {
			*total_bytes += flen
		}
		return flen, sha256.sum256(data).hex()
	}
	flen, digest := hash_policy_file_fallback_nofollow(base_dir, rel, parts, eff_cap)!
	unsafe {
		*total_bytes += flen
	}
	return flen, digest
}

// compute_dir_sha256_manifest hashes every regular file under dir_path in sorted
// relative path order, rejecting symlinks, special files, trailing slashes, and
// oversized trees fail-closed.
pub fn compute_dir_sha256_manifest(dir_path string) !string {
	if dir_path.trim_space().len == 0 {
		return error('policy directory does not exist: ${dir_path}')
	}
	if dir_path.len > 1 && dir_path.ends_with('/') {
		return error('policy directory root must not end with trailing slash: ${dir_path}')
	}
	root_st := os.lstat(dir_path) or {
		return error('policy directory does not exist: ${dir_path}')
	}
	root_type := root_st.mode & 0o170000
	if root_type == 0o120000 {
		return error('policy directory root must not be a symlink: ${dir_path}')
	}
	if root_type != 0o040000 {
		return error('policy directory does not exist: ${dir_path}')
	}
	mut files := []string{}
	collect_policy_dir_files(dir_path, '', mut files)!
	files.sort()
	mut agg := sha256.new()
	mut total_bytes := u64(0)
	for rel in files {
		flen, fh := hash_policy_file_bounded(dir_path, rel, policy_dir_max_file_bytes,
			mut &total_bytes, policy_dir_max_total_bytes)!
		rec := '${rel}\x00${flen}\x00${fh}\n'
		agg.write(rec.bytes())!
	}
	return agg.sum([]).hex()
}

pub fn verify_dir_sha256_manifest(dir_path string, expected_hex string) ! {
	exp := expected_hex.trim_space().to_lower()
	if exp.len != 64 {
		return error('expected policy manifest SHA-256 must be 64 hex chars')
	}
	actual := compute_dir_sha256_manifest(dir_path)!
	if !constant_time_eq(actual, exp) {
		return error('policy directory integrity check failed')
	}
}

// Diagnostic escaping and stripping helpers for C0/DEL/C1, Cf, Cs, Zl/Zp,
// Default_Ignorable_Code_Point, lone surrogates, and invalid UTF-8 bytes.
fn is_unsafe_diagnostic_cp(cp u32) bool {
	if cp <= 0x1f || (cp >= 0x7f && cp <= 0x9f) || cp == 0x2028 || cp == 0x2029
		|| (cp >= 0xd800 && cp <= 0xdfff) {
		return true
	}
	return cp in [u32(0x00ad), 0x034f, 0x061c, 0x06dd, 0x070f, 0x08e2, 0x3164, 0xfeff,
		0xffa0, 0x110bd, 0x110cd] || (cp >= 0x0600 && cp <= 0x0605)
		|| (cp >= 0x0890 && cp <= 0x0891) || (cp >= 0x115f && cp <= 0x1160)
		|| (cp >= 0x17b4 && cp <= 0x17b5) || (cp >= 0x180b && cp <= 0x180f)
		|| (cp >= 0x200b && cp <= 0x200f) || (cp >= 0x202a && cp <= 0x202e)
		|| (cp >= 0x2060 && cp <= 0x206f) || (cp >= 0xfe00 && cp <= 0xfe0f)
		|| (cp >= 0xfff0 && cp <= 0xfffb) || (cp >= 0x13430 && cp <= 0x1343f)
		|| (cp >= 0x1bca0 && cp <= 0x1bca3) || (cp >= 0x1d173 && cp <= 0x1d17a)
		|| (cp >= 0xe0000 && cp <= 0xe0fff)
}

fn decode_diag_utf8(raw string, i int) (u32, int) {
	b0 := raw[i]
	if (b0 & 0xe0) == 0xc0 && b0 >= 0xc2 && i + 1 < raw.len && (raw[i + 1] & 0xc0) == 0x80 {
		return (u32(b0 & 0x1f) << 6) | u32(raw[i + 1] & 0x3f), 2
	}
	if (b0 & 0xf0) == 0xe0 && i + 2 < raw.len && (raw[i + 1] & 0xc0) == 0x80
		&& (raw[i + 2] & 0xc0) == 0x80 {
		cp := (u32(b0 & 0x0f) << 12) | (u32(raw[i + 1] & 0x3f) << 6) | u32(raw[i + 2] & 0x3f)
		return if cp >= 0x0800 { cp, 3 } else { u32(0), 0 }
	}
	if (b0 & 0xf8) == 0xf0 && b0 <= 0xf4 && i + 3 < raw.len && (raw[i + 1] & 0xc0) == 0x80
		&& (raw[i + 2] & 0xc0) == 0x80 && (raw[i + 3] & 0xc0) == 0x80 {
		cp := (u32(b0 & 0x07) << 18) | (u32(raw[i + 1] & 0x3f) << 12) |
			(u32(raw[i + 2] & 0x3f) << 6) | u32(raw[i + 3] & 0x3f)
		return if cp >= 0x10000 && cp <= 0x10ffff { cp, 4 } else { u32(0), 0 }
	}
	return 0, 0
}

// strip_unsafe_control_runes strips C0/DEL/C1, Cf, Cs, Zl/Zp, Default_Ignorable,
// lone surrogates, and invalid UTF-8 bytes using decode_diag_utf8 + is_unsafe_diagnostic_cp.
pub fn strip_unsafe_control_runes(raw string) string {
	if raw.len == 0 {
		return raw
	}
	mut sb := strings.new_builder(raw.len)
	mut i := 0
	for i < raw.len {
		b0 := raw[i]
		if b0 < 0x80 {
			if !is_unsafe_diagnostic_cp(u32(b0)) {
				sb.write_u8(b0)
			}
			i++
			continue
		}
		cp, n := decode_diag_utf8(raw, i)
		if n == 0 {
			i++
			continue
		}
		if !is_unsafe_diagnostic_cp(cp) {
			sb.write_string(raw[i..i + n])
		}
		i += n
	}
	return sb.str()
}

fn escape_unsafe_diagnostic_runes(raw string, max_chars int, keep_ws bool) string {
	if raw.len == 0 {
		return raw
	}
	mut sb := strings.new_builder(raw.len)
	mut i := 0
	mut emitted := 0
	mut truncated := false
	for i < raw.len {
		b0 := raw[i]
		mut tok := ''
		mut chars := 1
		if b0 < 0x80 {
			tok = if is_unsafe_diagnostic_cp(u32(b0)) && !(keep_ws && b0 in [`\n`, `\t`]) {
				'\\u${u32(b0):04x}'
			} else {
				raw[i..i + 1]
			}
			chars = tok.len
			i++
		} else {
			cp, n := decode_diag_utf8(raw, i)
			if n == 0 {
				tok = '\\x${b0:02x}'
				chars = 4
				i++
			} else if is_unsafe_diagnostic_cp(cp) {
				tok = if cp <= 0xffff { '\\u${cp:04x}' } else { '\\u{${cp:x}}' }
				chars = tok.len
				i += n
			} else {
				tok = raw[i..i + n]
				i += n
			}
		}
		if max_chars > 0 && emitted + chars > max_chars {
			truncated = true
			break
		}
		sb.write_string(tok)
		emitted += chars
	}
	if truncated {
		sb.write_string('...')
	}
	return sb.str()
}
