module config

import os

#include <stdlib.h>
#include <sys/stat.h>

fn C.mkdtemp(template &char) &char
fn C.chmod(path &char, mode u32) int
fn C.geteuid() u32

pub fn private_runtime_base_dir() string {
	xdg := os.getenv('XDG_RUNTIME_DIR').trim_space()
	if xdg.len > 0 && os.is_abs_path(xdg) && os.is_dir(xdg) {
		return os.join_path(xdg, 'engine-synthesis')
	}
	return os.join_path(os.temp_dir(), 'engine-synthesis-${C.geteuid()}')
}

pub fn ensure_private_dir(path string) !string {
	if path.len == 0 {
		return error('empty private dir path')
	}
	os.mkdir_all(path)!
	if os.is_link(path) {
		return error('refusing symlink runtime directory: ${path}')
	}
	C.chmod(path.str, 0o700)
	return path
}

pub fn create_private_temp_dir(prefix string) !string {
	safe_pfx := prefix.replace('/', '_').replace('..', '_')
	tmpl := os.join_path(os.temp_dir(), '${safe_pfx}-XXXXXX').bytes()
	mut buf := tmpl.clone()
	buf << 0
	res := C.mkdtemp(&char(buf.data))
	if res == unsafe { nil } {
		return error('mkdtemp failed for prefix ${safe_pfx}')
	}
	dir := unsafe { cstring_to_vstring(res) }
	C.chmod(dir.str, 0o700)
	return dir
}
