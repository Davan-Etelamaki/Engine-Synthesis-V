module main

// Canonical SHA-256 file hashing backed by a settled-stat sidecar cache.
// Guarantees identical dependency and compiler digests regardless of file age
// (eliminating the <=2s hash vs >2s stat mismatch), follows symlinks via stat(2)
// so symlink-target edits always invalidate, and uses before/after stat matching
// to close TOCTOU races when populating the cache.

import crypto.sha256
import os
import strings
import sync
import time

struct StatHashEntry {
	stat_sig   string
	sha256_hex string
}

struct StatHashCache {
	path string
mut:
	mu        &sync.Mutex
	entries   map[string]StatHashEntry
	dirty_gen u64
}

const stat_hash_max_entries = 24000

fn load_stat_hash_cache(cache_dir string) &StatHashCache {
	path := if cache_dir != '' { os.join_path(cache_dir, 'stat_sha256.tsv') } else { '' }
	mut entries := map[string]StatHashEntry{}
	if path != '' && os.is_file(path) {
		raw := os.read_file(path) or { '' }
		for line in raw.split_into_lines() {
			if line.len == 0 {
				continue
			}
			t1 := line.index('\t') or { continue }
			t2 := line.index_after('\t', t1 + 1) or { continue }
			hex := line[..t1]
			sig := line[t1 + 1..t2]
			fpath := line[t2 + 1..]
			if hex.len == 64 && sig.len > 0 && fpath.len > 0 {
				entries[fpath] = StatHashEntry{
					stat_sig:   sig
					sha256_hex: hex
				}
			}
		}
	}
	return &StatHashCache{
		path:      path
		mu:        sync.new_mutex()
		entries:   entries
		dirty_gen: 0
	}
}

fn (mut c StatHashCache) hash_file(path string) !string {
	now_ns := time.now().unix_nano()
	stat_before := pcc_settled_stat_sig_2s(path, now_ns)
	if stat_before.len > 0 {
		c.mu.lock()
		if entry := c.entries[path] {
			if entry.stat_sig == stat_before && entry.sha256_hex.len == 64 {
				c.mu.unlock()
				return entry.sha256_hex
			}
		}
		c.mu.unlock()
	}
	data := os.read_bytes(path) or { return error('missing file ${path}') }
	hex := sha256.sum(data).hex()
	// Re-stat after reading to prevent TOCTOU caching of a concurrently modified file.
	if stat_before.len > 0 {
		stat_after := pcc_settled_stat_sig_2s(path, time.now().unix_nano())
		if stat_after == stat_before {
			c.mu.lock()
			c.entries[path] = StatHashEntry{
				stat_sig:   stat_after
				sha256_hex: hex
			}
			c.dirty_gen++
			c.mu.unlock()
		}
	}
	return hex
}

fn (mut c StatHashCache) save() {
	c.save_with_after_snap(fn () {})
}

fn (mut c StatHashCache) save_with_after_snap(after_snap fn ()) {
	if c.path == '' {
		return
	}
	c.mu.lock()
	if c.dirty_gen == 0 {
		c.mu.unlock()
		return
	}
	save_gen := c.dirty_gen
	snap := c.entries.clone()
	c.mu.unlock()
	after_snap()

	lock_path := '${c.path}.lock'
	mut saved_ok := false
	with_pcc_lock(lock_path, fn [c, snap] () ! {
		mut merged := map[string]StatHashEntry{}
		if os.is_file(c.path) {
			raw := os.read_file(c.path) or { '' }
			for line in raw.split_into_lines() {
				if line.len == 0 {
					continue
				}
				t1 := line.index('\t') or { continue }
				t2 := line.index_after('\t', t1 + 1) or { continue }
				hex := line[..t1]
				sig := line[t1 + 1..t2]
				fpath := line[t2 + 1..]
				if hex.len == 64 && sig.len > 0 && fpath.len > 0 {
					merged[fpath] = StatHashEntry{
						stat_sig:   sig
						sha256_hex: hex
					}
				}
			}
		}
		for k, v in snap {
			merged[k] = v
		}
		// Bound cache size while preserving all current entries plus sibling entries.
		if merged.len > stat_hash_max_entries {
			mut trimmed := snap.clone()
			mut sib_keys := merged.keys()
			sib_keys.sort()
			for k in sib_keys {
				if trimmed.len >= stat_hash_max_entries {
					break
				}
				if k !in trimmed {
					trimmed[k] = merged[k]
				}
			}
			merged = trimmed.clone()
		}
		mut keys := merged.keys()
		keys.sort()
		mut sb := strings.new_builder(keys.len * 128)
		for k in keys {
			e := merged[k]
			sb.writeln('${e.sha256_hex}\t${e.stat_sig}\t${k}')
		}
		atomic_write_file(c.path, sb.str())!
	}) or {
		eprintln('WARN [prod-pcc] save stat hash cache ${c.path}: ${err}')
		return
	}
	saved_ok = true
	if saved_ok {
		c.mu.lock()
		if c.dirty_gen == save_gen {
			c.dirty_gen = 0
		}
		c.mu.unlock()
	}
}

fn compute_deps_sig_cached(dep_path string, mut shc StatHashCache, skip_path string) !string {
	dep_text := os.read_file(dep_path) or { return error('missing depfile ${dep_path}') }
	raw_paths := parse_depfile_paths(dep_text)
	if raw_paths.len == 0 {
		return error('empty depfile ${dep_path}')
	}
	mut seen := map[string]bool{}
	mut paths := []string{cap: raw_paths.len}
	for p in raw_paths {
		if p !in seen {
			seen[p] = true
			paths << p
		}
	}
	paths.sort()
	skip_real := if skip_path != '' { os.real_path(skip_path) } else { '' }
	mut sb := strings.new_builder(paths.len * 96)
	for p in paths {
		if skip_path != '' && (p == skip_path || os.real_path(p) == skip_real) {
			continue
		}
		hex := shc.hash_file(p) or { return error('missing dep ${p}') }
		sb.writeln('H\t${p}\t${hex}')
	}
	return sha256.hexhash(sb.str())
}

fn compiler_signature_cached(cc_path string, mut shc StatHashCache) string {
	hex := shc.hash_file(cc_path) or { return cc_path }
	return '${cc_path}:H:${hex}'
}

fn component_compiler_signature_cached(cc_path string, mut shc StatHashCache) string {
	mut sb := strings.new_builder(256)
	sb.writeln('cc:${compiler_signature_cached(cc_path, mut shc)}')
	for prog in ['cc1', 'cc1plus', 'as', 'ld', 'ld.lld'] {
		rc, out := run_exec(cc_path, ['-print-prog-name=${prog}'])
		if rc == 0 {
			p := out.trim_space()
			if p.len > 0 && p != prog && os.is_file(p) {
				sb.writeln('${prog}:${compiler_signature_cached(os.real_path(p), mut shc)}')
			}
		}
	}
	rc_crt, out_crt := run_exec(cc_path, ['-print-file-name=crt1.o'])
	if rc_crt == 0 {
		p := out_crt.trim_space()
		if p.len > 0 && p != 'crt1.o' && os.is_file(p) {
			sb.writeln('crt1:${compiler_signature_cached(os.real_path(p), mut shc)}')
		}
	}
	return sha256.hexhash(sb.str())
}
