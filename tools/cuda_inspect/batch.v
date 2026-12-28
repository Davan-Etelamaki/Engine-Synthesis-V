// Parallel batch inspection, fast raw-byte combined cuobjdump streaming,
// LPT worker scheduling, and atomic v3 fatbin-keyed spill/warning receipts
// for es-cuda-inspect.
module main

import crypto.sha256
import os
import runtime
import strings

#include <fcntl.h>
#include <stdio.h>
#include <unistd.h>

fn C.fread(ptr voidptr, size uint, nmemb uint, stream voidptr) uint
fn C.rename(old_path &char, new_path &char) int
fn C.fsync(fd int) int
fn C.open(pathname &char, flags int) int
fn C.close(fd int) int

fn fsync_parent_dir_ci(file_path string) ! {
	dir_path := if os.dir(file_path).len > 0 { os.dir(file_path) } else { '.' }
	dfd := C.open(dir_path.str, C.O_RDONLY | C.O_DIRECTORY)
	if dfd < 0 {
		return error('failed to open parent dir ${dir_path} for fsync')
	}
	sync_rc := C.fsync(dfd)
	close_rc := C.close(dfd)
	if sync_rc != 0 {
		return error('parent dir fsync failed for ${dir_path} (rc=${sync_rc})')
	}
	if close_rc != 0 {
		return error('parent dir close failed for ${dir_path} (rc=${close_rc})')
	}
}

fn atomic_write_durable_ci(path string, payload string, worker_id int) ! {
	tmp_path := '${path}.tmp.${os.getpid()}.${worker_id}'
	mut tf := os.create(tmp_path)!
	tf.write_string(payload) or {
		tf.close()
		os.rm(tmp_path) or {
			eprintln('[es-cuda-inspect] WARN: rm ${tmp_path} failed: ${err}')
		}
		return err
	}
	tf.flush()
	if C.fsync(tf.fd) != 0 {
		tf.close()
		os.rm(tmp_path) or {
			eprintln('[es-cuda-inspect] WARN: rm ${tmp_path} failed: ${err}')
		}
		return error('fsync failed for ${tmp_path}')
	}
	tf.close()
	if C.rename(tmp_path.str, path.str) != 0 {
		os.rm(tmp_path) or {
			eprintln('[es-cuda-inspect] WARN: rm ${tmp_path} failed: ${err}')
		}
		return error('atomic rename failed for ${path}')
	}
	fsync_parent_dir_ci(path)!
}

// Fast 64 KiB raw-byte line streamer that skips blank, comment, and hex
// continuation lines (/* 0x... */) without allocating V strings.
fn stream_cmd_lines_fast(cmd string, on_line fn (string)) ! {
	stream_cmd_lines_with_mode(cmd, false, on_line)!
}

fn stream_cmd_lines_with_mode(cmd string, nvdisasm_mode bool, on_line fn (string)) ! {
	fp := C.popen(cmd.str, c'r')
	if fp == unsafe { nil } {
		return error('failed to spawn command: ${cmd}')
	}
	mut buf := []u8{len: 65536}
	mut carry := []u8{}
	for {
		n := C.fread(buf.data, 1, uint(buf.len), fp)
		if n == 0 {
			break
		}
		mut start := 0
		chunk_len := int(n)
		for i := 0; i < chunk_len; i++ {
			if buf[i] != `\n` {
				continue
			}
			if carry.len > 0 {
				carry << buf[start..i]
				s_line := if nvdisasm_mode {
					skip_or_slice_nvdisasm_line(carry, 0, carry.len)
				} else {
					skip_or_slice_line(carry, 0, carry.len)
				}
				if s_line.len > 0 {
					on_line(s_line)
				}
				carry.clear()
			} else {
				s_line := if nvdisasm_mode {
					skip_or_slice_nvdisasm_line(buf, start, i)
				} else {
					skip_or_slice_line(buf, start, i)
				}
				if s_line.len > 0 {
					on_line(s_line)
				}
			}
			start = i + 1
		}
		if start < chunk_len {
			carry << buf[start..chunk_len]
		}
	}
	if carry.len > 0 {
		s_line := if nvdisasm_mode {
			skip_or_slice_nvdisasm_line(carry, 0, carry.len)
		} else {
			skip_or_slice_line(carry, 0, carry.len)
		}
		if s_line.len > 0 {
			on_line(s_line)
		}
	}
	rc := C.pclose(fp)
	if rc != 0 {
		return error('command exited non-zero (${rc}): ${cmd}')
	}
}

fn find_nvdisasm_bin(cuobjdump_bin string) string {
	dir := os.dir(cuobjdump_bin)
	if dir.len == 0 {
		return ''
	}
	cand := os.join_path(dir, 'nvdisasm')
	if os.is_file(cand) && os.is_executable(cand) {
		return cand
	}
	return ''
}

@[inline]
fn skip_or_slice_nvdisasm_line(buf []u8, raw_start int, raw_end int) string {
	mut s := raw_start
	mut e := raw_end
	for s < e && (buf[s] == ` ` || buf[s] == `\t` || buf[s] == `\r`) {
		s++
	}
	for e > s && (buf[e - 1] == ` ` || buf[e - 1] == `\t` || buf[e - 1] == `\r`) {
		e--
	}
	if s >= e {
		return ''
	}
	c0 := buf[s]
	if c0 == `/` && s + 1 < e {
		c1 := buf[s + 1]
		if c1 == `/` {
			return ''
		}
		if c1 == `*` && s + 4 < e && buf[s + 2] == ` ` {
			return ''
		}
	}
	if c0 == `.` {
		n := e - s
		// Preserve .target and .section .text.<sym> markers from nvdisasm -ndf -c.
		if n > 7 && buf[s + 1] == `t` && buf[s + 2] == `a` && buf[s + 3] == `r`
			&& buf[s + 4] == `g` && buf[s + 5] == `e` && buf[s + 6] == `t`
			&& (buf[s + 7] == `\t` || buf[s + 7] == ` `) {
			arch_s := buf[s + 8..e].bytestr().trim_space()
			if arch_s.len > 0 {
				return 'arch = ${arch_s}'
			}
		} else if n > 14 && buf[s + 1] == `s` && buf[s + 2] == `e` && buf[s + 3] == `c`
			&& buf[s + 4] == `t` && buf[s + 5] == `i` && buf[s + 6] == `o`
			&& buf[s + 7] == `n` && (buf[s + 8] == `\t` || buf[s + 8] == ` `) {
			rest := buf[s + 9..e].bytestr().trim_space()
			if rest.starts_with('.text.') {
				mut sym := rest[6..]
				if comma := sym.index(',') {
					sym = sym[..comma]
				}
				sym = sym.trim_space()
				if sym.len > 0 {
					return 'Function : ${sym}'
				}
			}
		}
		return ''
	}
	if buf[e - 1] == `:` {
		return ''
	}
	return buf[s..e].bytestr()
}

fn run_nvdisasm_sass_stream(nvdisasm_bin string, cubin_path string, fallback_arch string, mut sass SassParseState) ! {
	cmd := '${shell_quote(nvdisasm_bin)} --no-dataflow --print-code ${shell_quote(cubin_path)} 2>/dev/null'
	mut sass_ref := &sass
	arch := canonical_arch_name(fallback_arch)
	sass_ref.cur_arch = arch
	sass_ref.cur_fn = ''
	sass_ref.cur_key = ''
	stream_cmd_lines_with_mode(cmd, true, fn [mut sass_ref, arch] (line string) {
		sass_ref.feed_line(line, arch)
	}) or {
		sass.flush_current()
		return error('nvdisasm --no-dataflow --print-code failed for ${cubin_path}: ${err}')
	}
	sass.flush_current()
}

fn inspect_extracted_cubin_sass(cuobjdump_bin string, cubin_path string, c_arch string, mut res_state ResParseState, mut sass SassParseState) ! {
	nvdisasm_bin := find_nvdisasm_bin(cuobjdump_bin)
	if nvdisasm_bin != '' {
		run_nvdisasm_sass_stream(nvdisasm_bin, cubin_path, c_arch, mut sass)!
		return
	}
	run_combined_res_sass_stream(cuobjdump_bin, cubin_path, c_arch, false, mut res_state, mut sass)!
}

fn stream_cubin_sass(cuobjdump_bin string, cubin_path string, arch string, mut sass SassParseState) ! {
	nvdisasm_bin := find_nvdisasm_bin(cuobjdump_bin)
	if nvdisasm_bin != '' {
		run_nvdisasm_sass_stream(nvdisasm_bin, cubin_path, arch, mut sass)!
		return
	}
	mut sass_ref := &sass
	sass_ref.cur_arch = arch
	sass_ref.cur_fn = ''
	sass_ref.cur_key = ''
	cmd_sass := '${shell_quote(cuobjdump_bin)} --dump-sass ${shell_quote(cubin_path)} 2>/dev/null'
	stream_cmd_lines(cmd_sass, fn [mut sass_ref, arch] (line string) {
		sass_ref.feed_line(line, arch)
	}) or {
		sass.flush_current()
		return error('cuobjdump --dump-sass failed for ${cubin_path}: ${err}')
	}
	sass.flush_current()
}

@[inline]
fn skip_or_slice_line(buf []u8, raw_start int, raw_end int) string {
	mut s := raw_start
	mut e := raw_end
	for s < e && (buf[s] == ` ` || buf[s] == `\t` || buf[s] == `\r`) {
		s++
	}
	for e > s && (buf[e - 1] == ` ` || buf[e - 1] == `\t` || buf[e - 1] == `\r`) {
		e--
	}
	if s >= e {
		return ''
	}
	c0 := buf[s]
	if c0 == `.` {
		return ''
	}
	// Skip pure comment lines like "// ..." and hex continuation lines "/* 0x... */".
	if c0 == `/` && s + 1 < e {
		c1 := buf[s + 1]
		if c1 == `/` {
			return ''
		}
		if c1 == `*` && s + 4 < e && buf[s + 2] == ` ` {
			return ''
		}
	}
	return buf[s..e].bytestr()
}

// Single-subprocess combined cuobjdump --dump-resource-usage --dump-sass.
// When need_res is false (metadata already parsed natively), still cross-checks
// STACK/LOCAL > 0 from cuobjdump Resource usage so no spill can escape.
struct CombinedStreamState {
mut:
	in_sass  bool
	cur_arch string
	cur_fn   string
}

fn run_combined_res_sass_stream(cuobjdump_bin string, path string, target_arch string, need_res bool, mut res ResParseState, mut sass SassParseState) ! {
	arch_flag := if target_arch != '' && !path.ends_with('.cubin') { '-arch ${shell_quote(target_arch)} ' } else { '' }
	cmd := '${shell_quote(cuobjdump_bin)} --dump-resource-usage --dump-sass ${arch_flag}${shell_quote(path)} 2>/dev/null'
	mut res_ref := &res
	mut sass_ref := &sass
	mut cs := CombinedStreamState{
		cur_arch: canonical_arch_name(target_arch)
	}
	mut cs_ref := &cs
	sass_ref.cur_arch = cs.cur_arch
	stream_cmd_lines_fast(cmd, fn [need_res, target_arch, mut res_ref, mut sass_ref, mut cs_ref] (line string) {
		if line.starts_with('arch = ') {
			cs_ref.in_sass = false
			cs_ref.cur_arch = canonical_arch_name(line[7..].trim_space())
			if need_res {
				res_ref.feed_line(line, target_arch)
			} else {
				res_ref.arches[cs_ref.cur_arch] = true
			}
			sass_ref.feed_line(line, target_arch)
			return
		}
		if line.starts_with('code for ') {
			cs_ref.in_sass = true
			sass_ref.flush_current()
			a := canonical_arch_name(line[9..].trim_space())
			if a != '' {
				cs_ref.cur_arch = a
				sass_ref.cur_arch = a
				sass_ref.cur_fn = ''
				sass_ref.cur_key = ''
			}
			return
		}
		if line.starts_with('Function :') {
			cs_ref.in_sass = true
			sass_ref.cur_arch = cs_ref.cur_arch
			sass_ref.feed_line(line, cs_ref.cur_arch)
			return
		}
		if cs_ref.in_sass {
			sass_ref.feed_line(line, cs_ref.cur_arch)
			return
		}
		if need_res {
			res_ref.feed_line(line, cs_ref.cur_arch)
			return
		}
		if line.starts_with('Function ') {
			cs_ref.cur_fn = line[9..].trim_space().trim_right(':')
			return
		}
		if cs_ref.cur_fn != '' && (line.contains('STACK:') || line.contains('LOCAL:')) {
			key := kernel_key(cs_ref.cur_arch, cs_ref.cur_fn)
			if mut kr := res_ref.kernels[key] {
				for p in line.split_any(' \t') {
					if p.starts_with('STACK:') {
						st := p[6..].int()
						if st > kr.stack_bytes {
							kr.stack_bytes = st
						}
					} else if p.starts_with('LOCAL:') {
						loc := p[6..].int()
						if loc > kr.local_bytes {
							kr.local_bytes = loc
						}
					}
				}
				res_ref.kernels[key] = kr
			}
		}
	})!
	sass.flush_current()
}

fn sha256_bytes_hex(data []u8) string {
	return digest_bytes_to_hex(sha256.sum(data))
}

fn batch_receipt_key_v3(content_mode string, content_sha string, bin_sha string, target_arch string) string {
	return sha256_bytes_hex('v3:${content_mode}:${content_sha}:${bin_sha}:${target_arch}'.bytes())
}

struct SpillRow {
	arch        string
	fn_name     string
	stack_bytes int
	local_bytes int
	regs        int
}

struct BatchReceiptV3 {
	kernels     int
	err         int
	warn        int
	bc          int
	arch        string
	max_reg     int
	max_stack   int
	max_local   int
	w_isa       int
	w_stack     int
	w_smem      int
	w_narrow    int
	w_fp16      int
	w_ef        int
	w_extern    int
	w_lmem      int
	spill_rows  []SpillRow
}

fn parse_int_kv_strict(tok string, expected_key string) ?int {
	eq := tok.index('=') or { return none }
	if tok[..eq] != expected_key {
		return none
	}
	val_s := tok[eq + 1..]
	v := val_s.int()
	if v < 0 || v.str() != val_s {
		return none
	}
	return v
}

fn parse_batch_receipt_v3(content string) ?BatchReceiptV3 {
	lines := content.split_into_lines()
	if lines.len == 0 {
		return none
	}
	hdr := lines[0].trim_space().split(' ')
	if hdr.len != 17 || hdr[0] != 'v=3' {
		return none
	}
	k := parse_int_kv_strict(hdr[1], 'kernels')?
	e := parse_int_kv_strict(hdr[2], 'err')?
	w := parse_int_kv_strict(hdr[3], 'warn')?
	bc := parse_int_kv_strict(hdr[4], 'bc')?
	if !hdr[5].starts_with('arch=') {
		return none
	}
	arch := hdr[5][5..]
	max_reg := parse_int_kv_strict(hdr[6], 'max_reg')?
	max_stack := parse_int_kv_strict(hdr[7], 'max_stack')?
	max_local := parse_int_kv_strict(hdr[8], 'max_local')?
	w_isa := parse_int_kv_strict(hdr[9], 'w_isa')?
	w_stack := parse_int_kv_strict(hdr[10], 'w_stack')?
	w_smem := parse_int_kv_strict(hdr[11], 'w_smem')?
	w_narrow := parse_int_kv_strict(hdr[12], 'w_narrow')?
	w_fp16 := parse_int_kv_strict(hdr[13], 'w_fp16')?
	w_ef := parse_int_kv_strict(hdr[14], 'w_ef')?
	w_extern := parse_int_kv_strict(hdr[15], 'w_extern')?
	w_lmem := parse_int_kv_strict(hdr[16], 'w_lmem')?
	mut spills := []SpillRow{}
	for i in 1 .. lines.len {
		ln := lines[i].trim_space()
		if ln.len == 0 {
			continue
		}
		cols := ln.split('\t')
		if cols.len != 6 || cols[0] != 'SPILL' {
			return none
		}
		spills << SpillRow{
			arch:        cols[1]
			fn_name:     cols[2]
			stack_bytes: cols[3].int()
			local_bytes: cols[4].int()
			regs:        cols[5].int()
		}
	}
	return BatchReceiptV3{
		kernels:    k
		err:        e
		warn:       w
		bc:         bc
		arch:       arch
		max_reg:    max_reg
		max_stack:  max_stack
		max_local:  max_local
		w_isa:      w_isa
		w_stack:    w_stack
		w_smem:     w_smem
		w_narrow:   w_narrow
		w_fp16:     w_fp16
		w_ef:       w_ef
		w_extern:   w_extern
		w_lmem:     w_lmem
		spill_rows: spills
	}
}

fn format_batch_receipt_v3(r BatchReceiptV3) string {
	mut sb := strings.new_builder(256)
	sb.write_string('v=3 kernels=${r.kernels} err=${r.err} warn=${r.warn} bc=${r.bc} arch=${r.arch} max_reg=${r.max_reg} max_stack=${r.max_stack} max_local=${r.max_local} w_isa=${r.w_isa} w_stack=${r.w_stack} w_smem=${r.w_smem} w_narrow=${r.w_narrow} w_fp16=${r.w_fp16} w_ef=${r.w_ef} w_extern=${r.w_extern} w_lmem=${r.w_lmem}\n')
	for sp in r.spill_rows {
		sb.write_string('SPILL\t${sp.arch}\t${sp.fn_name}\t${sp.stack_bytes}\t${sp.local_bytes}\t${sp.regs}\n')
	}
	return sb.str()
}

fn build_receipt_v3_from_report(rep InspectReport, tot_e int, target_arch string) BatchReceiptV3 {
	mut max_reg := 0
	mut max_stack := 0
	mut max_local := 0
	mut spills := []SpillRow{}
	for k in rep.kernels {
		if k.regs > max_reg {
			max_reg = k.regs
		}
		if k.stack_bytes > max_stack {
			max_stack = k.stack_bytes
		}
		if k.local_bytes > max_local {
			max_local = k.local_bytes
		}
		if k.stack_bytes > 0 || k.local_bytes > 0 {
			spills << SpillRow{
				arch:        k.arch
				fn_name:     k.name
				stack_bytes: k.stack_bytes
				local_bytes: k.local_bytes
				regs:        k.regs
			}
		}
	}
	arch_lbl := if target_arch != '' { target_arch } else if rep.elf.found_arches.len > 0 { rep.elf.found_arches[0] } else { 'unknown' }
	return BatchReceiptV3{
		kernels:    rep.total_kernels
		err:        tot_e
		warn:       rep.warn_count
		bc:         rep.barrier_capped_count
		arch:       arch_lbl
		max_reg:    max_reg
		max_stack:  max_stack
		max_local:  max_local
		w_isa:      rep.illegal_isa_count
		w_stack:    rep.hidden_stack_count
		w_smem:     rep.unguarded_smem_count
		w_narrow:   rep.narrow_load_count
		w_fp16:     rep.sw_fp16_count
		w_ef:       rep.missing_ef_count
		w_extern:   rep.extern_warn_count
		w_lmem:     rep.active_lmem_warn_count
		spill_rows: spills
	}
}

struct HashLookupItem {
	idx      int
	obj_path string
}

struct HashLookupResult {
	idx        int
	obj_path   string
	cache_path string
	file_size  u64
	hit        bool
	rcpt       BatchReceiptV3
	err_msg    string
}

fn hash_and_lookup_worker(items []HashLookupItem, bin_sha string, target_arch string, cache_dir string) []HashLookupResult {
	mut out := []HashLookupResult{cap: items.len}
	for it in items {
		data := os.read_bytes(it.obj_path) or {
			out << HashLookupResult{
				idx:      it.idx
				obj_path: it.obj_path
				err_msg:  'FAIL [es-cuda-inspect]: failed to hash ${it.obj_path}: ${err}'
			}
			continue
		}
		content_mode, content_sha := object_cache_content_sha256(data)
		key := batch_receipt_key_v3(content_mode, content_sha, bin_sha, target_arch)
		cache_path := os.join_path(cache_dir, 'spills_ci_v3_obj_${key}.ok')
		if os.is_file(cache_path) {
			raw := os.read_file(cache_path) or { '' }
			if rcpt := parse_batch_receipt_v3(raw) {
				if rcpt.err == 0 && rcpt.bc == 0 {
					out << HashLookupResult{
						idx:        it.idx
						obj_path:   it.obj_path
						cache_path: cache_path
						file_size:  u64(data.len)
						hit:        true
						rcpt:       rcpt
					}
					continue
				}
			}
		}
		out << HashLookupResult{
			idx:        it.idx
			obj_path:   it.obj_path
			cache_path: cache_path
			file_size:  u64(data.len)
			hit:        false
		}
	}
	return out
}

struct BatchMissItem {
	idx        int
	obj_path   string
	cache_path string
	file_size  u64
}

struct BatchItemResult {
	idx    int
	obj    string
	rcpt   BatchReceiptV3
	rc     int
	detail string
}

fn clamp_batch_jobs(requested int) int {
	n_cpus := runtime.nr_cpus()
	mut cap := if n_cpus > 2 { (n_cpus - 1) / 2 } else { 1 }
	if cap > 6 {
		cap = 6
	}
	if cap < 1 {
		cap = 1
	}
	mut jobs := if requested > 0 { requested } else { cap }
	if jobs > cap {
		jobs = cap
	}
	if jobs < 1 {
		jobs = 1
	}
	return jobs
}

struct SharedMissQueue {
mut:
	next int
}

fn (shared q SharedMissQueue) pop_next(total int) int {
	lock q {
		if q.next >= total {
			return -1
		}
		idx := q.next
		q.next++
		return idx
	}
}

fn batch_inspect_item(worker_id int, item BatchMissItem, target_arch string, cuobjdump_bin string) BatchItemResult {
	rep := run_cuobjdump_inspect(item.obj_path, target_arch, cuobjdump_bin) or {
		return BatchItemResult{
			idx:    item.idx
			obj:    item.obj_path
			rc:     1
			detail: 'FAIL [es-cuda-inspect]: ${item.obj_path} [${target_arch}]: ${err}'
		}
	}
	if target_arch != '' && !rep.elf.target_arch_matched {
		return BatchItemResult{
			idx:    item.idx
			obj:    item.obj_path
			rc:     1
			detail: 'FAIL [es-cuda-inspect]: ${item.obj_path} [${target_arch}]: target arch absent (found=[${rep.elf.found_arches.join(',')}])'
		}
	}
	mut bounds_errors := 0
	mut msgs := []string{}
	for k in rep.kernels {
		for bf in check_symbolic_bounds(k) {
			msgs << 'ERROR [${bf.code}] [${k.arch}] ${k.name}: ${bf.detail}'
			bounds_errors++
		}
		for f in k.findings {
			if f.severity == 'ERROR' {
				msgs << '  [ERROR] ${f.code} [${k.arch}] ${k.name}: ${f.detail}'
			}
		}
	}
	tot_e := rep.error_count + bounds_errors
	rcpt := build_receipt_v3_from_report(rep, tot_e, target_arch)
	mut rc := 0
	if tot_e > 0 {
		rc = 1
		msgs << 'FAIL [es-cuda-inspect]: ${item.obj_path} [${target_arch}] reported hard errors (errors=${tot_e})'
	} else if rcpt.bc > 0 {
		rc = 1
		msgs << 'FAIL [barrier-capped]: ${item.obj_path} [${target_arch}] barrier_capped=${rcpt.bc} (must be 0)'
	} else {
		atomic_write_durable_ci(item.cache_path, format_batch_receipt_v3(rcpt), worker_id) or {
			rc = 1
			msgs << 'FAIL [es-cuda-inspect]: failed to write cache receipt ${item.cache_path}: ${err}'
		}
	}
	return BatchItemResult{
		idx:    item.idx
		obj:    item.obj_path
		rcpt:   rcpt
		rc:     rc
		detail: msgs.join('\n')
	}
}

fn batch_inspect_worker_q(worker_id int, items []BatchMissItem, shared q SharedMissQueue, target_arch string, cuobjdump_bin string) []BatchItemResult {
	mut out := []BatchItemResult{}
	for {
		pos := q.pop_next(items.len)
		if pos < 0 {
			break
		}
		out << batch_inspect_item(worker_id, items[pos], target_arch, cuobjdump_bin)
	}
	return out
}

fn run_batch_mode(objs []string, target_arch string, cache_dir string, jobs_req int, label string, emit_res_stream string, cuobjdump_bin string) int {
	if objs.len == 0 {
		eprintln('FATAL: --batch requires at least one object path')
		return 2
	}
	if cache_dir == '' {
		eprintln('FATAL: --batch requires --cache-dir <dir>')
		return 2
	}
	os.mkdir_all(cache_dir) or {
		eprintln('FATAL: failed to create cache dir ${cache_dir}: ${err}')
		return 1
	}
	exe_bytes := os.read_bytes(os.real_path(os.executable())) or {
		eprintln('FATAL: failed to hash executable: ${err}')
		return 1
	}
	bin_sha := sha256_bytes_hex(exe_bytes)
	max_jobs := clamp_batch_jobs(jobs_req)
	n_hash_w := if objs.len < max_jobs { objs.len } else { max_jobs }
	mut h_buckets := [][]HashLookupItem{len: n_hash_w}
	for idx, obj in objs {
		h_buckets[idx % n_hash_w] << HashLookupItem{
			idx:      idx
			obj_path: obj
		}
	}
	mut h_handles := []thread []HashLookupResult{cap: n_hash_w}
	for w := 0; w < n_hash_w; w++ {
		h_handles << spawn hash_and_lookup_worker(h_buckets[w], bin_sha, target_arch, cache_dir)
	}
	mut lookups := []HashLookupResult{cap: objs.len}
	for h in h_handles {
		lookups << h.wait()
	}
	lookups.sort(a.idx < b.idx)

	mut hits := 0
	mut agg := BatchReceiptV3{
		arch: target_arch
	}
	mut all_spills := []SpillRow{}
	mut misses := []BatchMissItem{}
	for l in lookups {
		if l.err_msg != '' {
			eprintln(l.err_msg)
			return 1
		}
		if l.hit {
			hits++
			agg = merge_receipt_agg(agg, l.rcpt, mut all_spills)
		} else {
			misses << BatchMissItem{
				idx:        l.idx
				obj_path:   l.obj_path
				cache_path: l.cache_path
				file_size:  l.file_size
			}
		}
	}

	mut failed := false
	if misses.len > 0 {
		// Dynamic LPT work-stealing: sort largest .o first so workers stay balanced.
		misses.sort(a.file_size > b.file_size)
		n_workers := if misses.len < max_jobs { misses.len } else { max_jobs }
		shared q := SharedMissQueue{}
		mut handles := []thread []BatchItemResult{cap: n_workers}
		for w := 0; w < n_workers; w++ {
			handles << spawn batch_inspect_worker_q(w, misses, shared q, target_arch, cuobjdump_bin)
		}
		mut results := []BatchItemResult{cap: misses.len}
		for h in handles {
			results << h.wait()
		}
		results.sort(a.idx < b.idx)
		for r in results {
			agg = merge_receipt_agg(agg, r.rcpt, mut all_spills)
			if r.rc != 0 {
				failed = true
				if r.detail.len > 0 {
					eprintln(r.detail)
				}
			}
		}
	}

	if emit_res_stream != '' && !failed {
		mut sb := strings.new_builder(256)
		for sp in all_spills {
			sb.write_string('SPILL\t${sp.arch}\t${sp.fn_name}\t${sp.stack_bytes}\t${sp.local_bytes}\t${sp.regs}\n')
		}
		arch_out := if target_arch != '' { target_arch } else { agg.arch }
		sb.write_string('ARCH\t${arch_out}\t${agg.kernels}\t${agg.max_reg}\t${agg.max_stack}/${agg.max_local}\n')
		atomic_write_durable_ci(emit_res_stream, sb.str(), 0) or {
			eprintln('FATAL: failed to write resource stream ${emit_res_stream}: ${err}')
			return 1
		}
	}

	disp_label := if label != '' { label } else { 'batch' }
	println('=== es-cuda-inspect per-obj summary ===')
	println('Binary: ${disp_label} (target=${target_arch}, objs=${objs.len}, cache_hit=${hits}, scanned=${misses.len})')
	println('Kernels: ${agg.kernels} | Errors: ${agg.err} | Warnings: ${agg.warn} | Occupancy: barrier_capped=${agg.bc}')
	println('Breakdown: ILLEGAL_ARCH_ISA=${agg.w_isa} HIDDEN_STACK_FRAME_LMEM_RISK=${agg.w_stack} UNGUARDED_SMEM_HAZARD=${agg.w_smem} NARROW_VECTOR_LOAD_WARNING=${agg.w_narrow} SW_FP16_BIT_LOOP=${agg.w_fp16} MISSING_L2_EVICT_FIRST=${agg.w_ef} UNRESOLVED_EXTERN_STACK=${agg.w_extern} ACTIVE_LOCAL_MEM_SASS=${agg.w_lmem}')
	return if failed { 1 } else { 0 }
}

fn merge_receipt_agg(cur BatchReceiptV3, add BatchReceiptV3, mut all_spills []SpillRow) BatchReceiptV3 {
	for sp in add.spill_rows {
		all_spills << sp
	}
	return BatchReceiptV3{
		kernels:   cur.kernels + add.kernels
		err:       cur.err + add.err
		warn:      cur.warn + add.warn
		bc:        cur.bc + add.bc
		arch:      if cur.arch != '' { cur.arch } else { add.arch }
		max_reg:   if add.max_reg > cur.max_reg { add.max_reg } else { cur.max_reg }
		max_stack: if add.max_stack > cur.max_stack { add.max_stack } else { cur.max_stack }
		max_local: if add.max_local > cur.max_local { add.max_local } else { cur.max_local }
		w_isa:     cur.w_isa + add.w_isa
		w_stack:   cur.w_stack + add.w_stack
		w_smem:    cur.w_smem + add.w_smem
		w_narrow:  cur.w_narrow + add.w_narrow
		w_fp16:    cur.w_fp16 + add.w_fp16
		w_ef:      cur.w_ef + add.w_ef
		w_extern:  cur.w_extern + add.w_extern
		w_lmem:    cur.w_lmem + add.w_lmem
	}
}
