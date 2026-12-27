module substrate

import os
import sync
import time

#include <fcntl.h>

fn C.posix_fadvise(fd int, offset i64, len i64, advice int) int

const es_fadv_dontneed = 4 // POSIX_FADV_DONTNEED on Linux

pub struct RequestLogEntry {
pub:
	ts_unix_ms        i64
	request_id        string
	method            string
	path              string
	status            int
	prompt_tokens     int
	completion_tokens int
	cached_tokens     int
	latency_ms        f64
	ttft_ms           f64
	error_msg         string
}

pub struct RequestLogStats {
pub:
	enabled        bool
	path           string
	current_bytes  i64
	max_bytes      i64
	max_backups    int
	written_count  u64
	rotation_count u64
}

@[heap]
pub struct RotatingRequestLogger {
mut:
	mu             sync.Mutex
	path           string
	max_bytes      i64 = 64 * 1024 * 1024
	max_backups    int = 5
	current_bytes  i64
	written_count  u64
	rotation_count u64
}

fn req_jstr(s string) string {
	clean := s.replace('\\', '\\\\').replace('"', '\\"').replace('\n', '\\n').replace('\r', '\\r').replace('\t', '\\t')
	return '"${clean}"'
}

pub fn (e RequestLogEntry) to_json_line() string {
	ts := if e.ts_unix_ms > 0 { e.ts_unix_ms } else { time.now().unix_milli() }
	return '{"ts_unix_ms":${ts},"request_id":${req_jstr(e.request_id)},"method":${req_jstr(e.method)},"path":${req_jstr(e.path)},"status":${e.status},"prompt_tokens":${e.prompt_tokens},"completion_tokens":${e.completion_tokens},"cached_tokens":${e.cached_tokens},"latency_ms":${e.latency_ms:.3f},"ttft_ms":${e.ttft_ms:.3f},"error":${req_jstr(e.error_msg)}}'
}

pub fn new_request_logger(path string, max_bytes i64, max_backups int) &RotatingRequestLogger {
	eff_max := if max_bytes > 0 { max_bytes } else { i64(64) * 1024 * 1024 }
	eff_backups := if max_backups > 0 { max_backups } else { 5 }
	mut cur := i64(0)
	if path.len > 0 && os.is_file(path) {
		cur = i64(os.file_size(path))
	}
	return &RotatingRequestLogger{
		path:          path
		max_bytes:     eff_max
		max_backups:   eff_backups
		current_bytes: cur
	}
}

pub fn (mut l RotatingRequestLogger) enabled() bool {
	l.mu.@lock()
	defer {
		l.mu.unlock()
	}
	return l.path.len > 0
}

fn (mut l RotatingRequestLogger) rotate_locked() ! {
	if l.max_backups <= 0 {
		os.write_file(l.path, '')!
		l.current_bytes = 0
		l.rotation_count++
		return
	}
	oldest := '${l.path}.${l.max_backups}'
	if os.exists(oldest) {
		os.rm(oldest) or {
			eprintln('[engine-synthesis] request_log rotate: failed to remove ${oldest}: ${err}')
		}
	}
	for i := l.max_backups - 1; i >= 1; i-- {
		src := '${l.path}.${i}'
		dst := '${l.path}.${i + 1}'
		if os.exists(src) {
			os.mv(src, dst) or {
				eprintln('[engine-synthesis] request_log rotate: failed to move ${src} -> ${dst}: ${err}')
			}
		}
	}
	if os.exists(l.path) {
		os.mv(l.path, '${l.path}.1')!
	}
	l.current_bytes = 0
	l.rotation_count++
}

pub fn (mut l RotatingRequestLogger) log_entry(entry RequestLogEntry) ! {
	l.mu.@lock()
	defer {
		l.mu.unlock()
	}
	if l.path.len == 0 {
		return
	}
	parent := os.dir(l.path)
	if parent.len > 0 && parent != '.' && !os.is_dir(parent) {
		os.mkdir_all(parent)!
	}
	line := entry.to_json_line() + '\n'
	// copytruncate-safe: re-stat before writing so external truncation or unlink
	// resets current_bytes instead of producing sparse holes or miscounted sizes.
	if os.is_file(l.path) {
		actual := i64(os.file_size(l.path))
		if actual != l.current_bytes {
			l.current_bytes = actual
		}
	} else {
		l.current_bytes = 0
	}
	if l.current_bytes > 0 && l.current_bytes + i64(line.len) > l.max_bytes {
		l.rotate_locked()!
	}
	mut f := os.open_append(l.path)!
	defer {
		f.close()
	}
	f.write_string(line)!
	l.current_bytes += i64(line.len)
	l.written_count++
}

pub fn (mut l RotatingRequestLogger) stats() RequestLogStats {
	l.mu.@lock()
	defer {
		l.mu.unlock()
	}
	return RequestLogStats{
		enabled:        l.path.len > 0
		path:           l.path
		current_bytes:  l.current_bytes
		max_bytes:      l.max_bytes
		max_backups:    l.max_backups
		written_count:  l.written_count
		rotation_count: l.rotation_count
	}
}

// --- OS Page-Cache Drop on Exit (D11-04) ---

pub struct PageCacheDropReport {
pub mut:
	files_dropped int
	bytes_dropped i64
	errors        int
}

pub fn drop_file_page_cache(path string) !i64 {
	if path.len == 0 || !os.is_file(path) {
		return error('file not found: ${path}')
	}
	sz := i64(os.file_size(path))
	mut f := os.open(path)!
	defer {
		f.close()
	}
	rc := C.posix_fadvise(f.fd, 0, sz, es_fadv_dontneed)
	if rc != 0 {
		return error('posix_fadvise(POSIX_FADV_DONTNEED) failed on ${path}: rc=${rc}')
	}
	return sz
}

pub fn drop_model_dir_page_cache(model_dir string) PageCacheDropReport {
	mut rep := PageCacheDropReport{}
	if model_dir.len == 0 || !os.is_dir(model_dir) {
		return rep
	}
	entries := os.ls(model_dir) or {
		rep.errors++
		return rep
	}
	for name in entries {
		low := name.to_lower()
		if !(low.ends_with('.safetensors') || low.ends_with('.bin') || low.ends_with('.gguf')
			|| low.ends_with('.fitq') || low.ends_with('.mmap')) {
			continue
		}
		full := os.join_path(model_dir, name)
		if !os.is_file(full) {
			continue
		}
		bytes := drop_file_page_cache(full) or {
			rep.errors++
			continue
		}
		rep.files_dropped++
		rep.bytes_dropped += bytes
	}
	return rep
}

// --- Pluggable RequestExtension White-Label Seam (D11-05) ---

pub struct RequestContext {
pub mut:
	request_id    string
	path          string
	model         string
	headers       map[string]string
	metadata      map[string]string
	reject_status int
	reject_reason string
}

pub interface RequestExtension {
	name() string
	on_request_start(mut ctx RequestContext) bool
	on_request_complete(ctx RequestContext, status int, latency_ms f64)
}

pub struct NoopRequestExtension {}

pub fn (_ NoopRequestExtension) name() string {
	return 'noop'
}

pub fn (_ NoopRequestExtension) on_request_start(mut ctx RequestContext) bool {
	_ = ctx
	return true
}

pub fn (_ NoopRequestExtension) on_request_complete(ctx RequestContext, status int, latency_ms f64) {
	_ = ctx
	_ = status
	_ = latency_ms
}

pub struct RequestExtensionChain {
pub mut:
	extensions []RequestExtension
}

pub fn new_request_extension_chain() RequestExtensionChain {
	return RequestExtensionChain{
		extensions: [RequestExtension(NoopRequestExtension{})]
	}
}

const max_request_extensions = 64

pub fn (mut c RequestExtensionChain) register(ext RequestExtension) {
	if c.extensions.len >= max_request_extensions {
		c.extensions.delete(0)
	}
	c.extensions << ext
}

pub fn (c &RequestExtensionChain) run_start(mut ctx RequestContext) bool {
	for ext in c.extensions {
		if !ext.on_request_start(mut ctx) {
			if ctx.reject_status == 0 {
				ctx.reject_status = 403
			}
			if ctx.reject_reason.len == 0 {
				ctx.reject_reason = 'rejected by extension ${ext.name()}'
			}
			return false
		}
	}
	return true
}

pub fn (c &RequestExtensionChain) run_complete(ctx RequestContext, status int, latency_ms f64) {
	for ext in c.extensions {
		ext.on_request_complete(ctx, status, latency_ms)
	}
}
