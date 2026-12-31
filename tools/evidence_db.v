// evidence_db.v — V-native evidence datastore (task:2082ad98, data-governance migration).
// Human ruling 2026-12-09 08:2x+08: agent-logged evidence/census/"proof scan" DATA does not
// belong in source control — only a small summary may live in git; the data itself belongs in
// a DATABASE. This tool is the V-native backend: an SQLite database (vendored amalgamation,
// zero-Python law) holding runs, artifact hashes, aggregates, and pointers to raw on-host files.
//
// Schema:
//   runs(run_key PK, gate, slug, created_utc, host, raw_root, summary, meta_json, ingested_utc)
//   artifacts(run_key, rel_path, sha256, size, kind  PK(run_key,rel_path))
//   aggregates(run_key, key, value  PK(run_key,key))
//
// Usage:
//   evidence_db init     --db PATH
//   evidence_db ingest   --db PATH --root DIR [--host HOST] [--strip N]
//   evidence_db verify   --db PATH --root DIR
//   evidence_db summary  --db PATH [--json]
//   evidence_db runs     --db PATH
//   evidence_db artifacts --db PATH --run RUNKEY
//   evidence_db --selftest
// Exit codes: 0 ok | 1 verify mismatch/tamper | 2 usage/error.
module main

import os
import io
import time
import db.sqlite
import crypto.sha256

#flag linux -D_GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

fn C.open(pathname &char, flags int, mode u32) int
fn C.fstat(fd int, buf &C.stat) int
fn C.read(fd int, buf voidptr, count u64) i64
fn C.close(fd int) int
fn C.mkfifo(pathname &char, mode u32) int

fn to_hex(b []u8) string {
	mut out := ''
	for x in b {
		out += '${x:02x}'
	}
	return out
}

fn run_ddl(mut db sqlite.DB) {
	for stmt in schema_ddl.split(';') {
		st := stmt.trim(' ')
		if st.len == 0 || st.starts_with('--') {
			continue
		}
		db.exec(st) or { die('schema: ${err}') }
	}
}

const wal_valve_base_limit_bytes = u64(16 * 1024 * 1024)
const wal_valve_pause_mult = u64(2)
const wal_valve_truncate_mult = u64(4)
const wal_valve_abort_tag = 'WAL_VALVE_ABORT'

fn sat_mul_u64(a u64, b u64) u64 {
	if a == 0 || b == 0 {
		return 0
	}
	if a > ~u64(0) / b {
		return ~u64(0)
	}
	return a * b
}

fn wal_file_size_checked(db_path string) !u64 {
	wal_path := db_path + '-wal'
	if !os.exists(wal_path) && !os.is_link(wal_path) {
		return 0
	}
	if os.is_link(wal_path) {
		return error('${wal_valve_abort_tag}: refusing symlink WAL file ${wal_path}')
	}
	if !os.is_file(wal_path) {
		return error('${wal_valve_abort_tag}: WAL path is not a regular file ${wal_path}')
	}
	sz := os.file_size(wal_path)
	if sz < 0 {
		return error('${wal_valve_abort_tag}: invalid WAL size for ${wal_path}')
	}
	return u64(sz)
}

// enforce_wal_valve_guard mirrors WalCompactionValve: pauses writers at 2x
// base_bytes for a PASSIVE checkpoint, escalates to PRAGMA wal_checkpoint(TRUNCATE)
// at 4x base_bytes, and fails closed with WAL_VALVE_ABORT if WAL remains >= 4x
// or checkpointing is blocked/disabled.
fn enforce_wal_valve_guard(mut db sqlite.DB, db_path string, base_bytes u64, allow_checkpoint bool) !string {
	eff_base := if base_bytes > 0 { base_bytes } else { wal_valve_base_limit_bytes }
	pause_limit := sat_mul_u64(eff_base, wal_valve_pause_mult)
	trunc_limit := sat_mul_u64(eff_base, wal_valve_truncate_mult)
	mut wal_bytes := wal_file_size_checked(db_path)!
	if wal_bytes < pause_limit {
		return 'ok'
	}
	if wal_bytes < trunc_limit {
		eprintln('evidence_db: WARN: WAL size ${wal_bytes} B >= 2x pause limit ${pause_limit} B; pausing writers for PASSIVE checkpoint')
		if !allow_checkpoint {
			return 'paused'
		}
		_ = db.exec_map('PRAGMA wal_checkpoint(PASSIVE)') or {
			return error('${wal_valve_abort_tag}: PASSIVE checkpoint failed: ${err}')
		}
		wal_bytes = wal_file_size_checked(db_path)!
		if wal_bytes < trunc_limit {
			return 'paused_checkpointed'
		}
	}
	eprintln('evidence_db: WARN: WAL size ${wal_bytes} B >= 4x truncate limit ${trunc_limit} B; escalating to TRUNCATE checkpoint')
	if !allow_checkpoint {
		return error('${wal_valve_abort_tag}: WAL size ${wal_bytes} B >= 4x truncate limit ${trunc_limit} B with checkpoint disabled')
	}
	rows := db.exec_map('PRAGMA wal_checkpoint(TRUNCATE)') or {
		return error('${wal_valve_abort_tag}: TRUNCATE checkpoint failed: ${err}')
	}
	mut busy := '0'
	if rows.len > 0 {
		busy = rows[0]['busy'] or { '0' }
	}
	after_bytes := wal_file_size_checked(db_path)!
	if busy != '0' || after_bytes >= trunc_limit {
		return error('${wal_valve_abort_tag}: WAL remained >= ${trunc_limit} B or busy after TRUNCATE (after=${after_bytes} B, busy=${busy})')
	}
	return 'truncated'
}

fn connect_or_die(path string) sqlite.DB {
	mut db := sqlite.connect(path) or {
		eprintln('evidence_db: connect ${path}: ${err}')
		exit(2)
	}
	return db
}

@[noreturn]
fn die(msg string) {
	eprintln('evidence_db: ERROR: ${msg}')
	exit(2)
}

fn esc(s string) string {
	// SQL string-literal escaping for SQLite: double single quotes. No other magic.
	return s.replace("'", "''")
}

const schema_ddl = '
CREATE TABLE IF NOT EXISTS runs(
	run_key   TEXT PRIMARY KEY,
	gate      TEXT,
	slug      TEXT,
	created_utc TEXT,
	host      TEXT,
	raw_root  TEXT,
	summary   TEXT,
	meta_json TEXT,
	ingested_utc TEXT
);
CREATE TABLE IF NOT EXISTS artifacts(
	run_key TEXT,
	rel_path TEXT,
	sha256 TEXT,
	size INTEGER,
	kind TEXT,
	PRIMARY KEY(run_key, rel_path)
);
CREATE TABLE IF NOT EXISTS aggregates(
	run_key TEXT,
	key TEXT,
	value TEXT,
	PRIMARY KEY(run_key, key)
);
CREATE TABLE IF NOT EXISTS config_ns(
	ns TEXT,
	key TEXT,
	value_type TEXT,
	value TEXT,
	updated_utc TEXT,
	updated_by TEXT,
	PRIMARY KEY(ns, key)
);
CREATE TABLE IF NOT EXISTS config_audit(
	ns TEXT,
	key TEXT,
	old_value TEXT,
	new_value TEXT,
	who TEXT,
	utc TEXT
);
'

fn sha256_reader(path string, expected_size u64, mut r io.Reader) !string {
	mut h := sha256.new()
	mut buf := []u8{len: 262144}
	mut total := u64(0)
	for {
		n := r.read(mut buf) or {
			if err is os.Eof || err is io.Eof {
				break
			}
			return error('read ${path}: ${err}')
		}
		if n < 0 || n > buf.len {
			return error('invalid read length ${n} for ${path}')
		}
		if n == 0 {
			return error('unexpected zero-byte read without EOF: ${path}')
		}
		got := u64(n)
		if got > expected_size || total > expected_size - got {
			return error('size mismatch reading ${path}: grew beyond ${expected_size} bytes')
		}
		written := h.write(buf[..n]) or { return error('hash write ${path}: ${err}') }
		if written != n {
			return error('short hash write ${path}: wrote ${written} of ${n}')
		}
		total += got
	}
	if total != expected_size {
		return error('size mismatch reading ${path}: read ${total}, expected ${expected_size}')
	}
	mut out := []u8{len: 32}
	h.checksum_into(mut out)
	return to_hex(out)
}

struct FdReader {
	fd int
}

fn (mut r FdReader) read(mut buf []u8) !int {
	for {
		n := C.read(r.fd, buf.data, u64(buf.len))
		if n == 0 {
			return io.Eof{}
		}
		if n < 0 {
			e := C.errno
			if e == C.EINTR {
				continue
			}
			return error('fd read failed (errno=${e}: ${os.posix_get_error_msg(e)})')
		}
		return int(n)
	}
	return io.Eof{}
}

fn sha256_file(path string) !string {
	// Chunked hash opened without following symlinks and without blocking on FIFOs/devices.
	fd := C.open(&char(path.str), C.O_RDONLY | C.O_NOFOLLOW | C.O_NONBLOCK | C.O_CLOEXEC,
		u32(0))
	if fd < 0 {
		e := C.errno
		return error('open ${path} failed (errno=${e}: ${os.posix_get_error_msg(e)})')
	}
	defer {
		C.close(fd)
	}
	mut st := C.stat{}
	if C.fstat(fd, &st) != 0 {
		e := C.errno
		return error('fstat ${path} failed (errno=${e}: ${os.posix_get_error_msg(e)})')
	}
	if (u32(st.st_mode) & u32(0o170000)) != u32(0o100000) || st.st_size < 0 {
		return error('not a regular file ${path}')
	}
	mut r := FdReader{
		fd: fd
	}
	return sha256_reader(path, u64(st.st_size), mut r)
}

fn kind_of(path string) string {
	base := path.all_after_last('/')
	mut ext := ''
	parts := base.split('.')
	if parts.len > 1 {
		ext = ('.' + parts[parts.len - 1]).to_lower()
	}
	match ext {
		'.json' { return 'manifest' }
		'.jsonl' { return 'jsonl' }
		'.tsv' { return 'tsv' }
		'.csv' { return 'csv' }
		'.txt', '.log', '.md' { return 'text' }
		'.bin', '.f16', '.f32' { return 'binary' }
		'.rep', '.sqlite' { return 'trace' }
		else { return 'other' }
	}
}

// run_key_for maps a repo-relative path to its run grouping:
// two leading path components (evidence/<gate>/<slug>) when present, else "<root>".
fn run_key_for(rel string) string {
	if !rel.contains('/') {
		return '<root>'
	}
	mut parts := rel.split('/')
	// drop filename: grouping is over directories
	parts.delete_last()
	if parts.len == 0 {
		return '<root>'
	}
	mut key := parts[0]
	if parts.len >= 2 {
		key = parts[0] + '/' + parts[1]
	}
	return key
}

fn cmd_init(db_path string) {
	mut db := connect_or_die(db_path)
	run_ddl(mut db)
	db.close() or {}
	println('initialized ${db_path}')
}

struct FileRec {
	rel  string
	size int
}

fn cmd_ingest(db_path string, root string, host string) {
	mut db := connect_or_die(db_path)
	run_ddl(mut db)
	_ = enforce_wal_valve_guard(mut db, db_path, wal_valve_base_limit_bytes, true) or {
		die('${err}')
	}
	mut abs_root := abs_path(root)
	if abs_root.ends_with('/') {
		abs_root = abs_root.trim_right('/')
	}
	mut files := os.walk_ext(abs_root, '', os.WalkParams{ hidden: true })
	files.sort()
	if files.len == 0 {
		println('ingest: no files under ${abs_root}')
		db.close() or {}
		return
	}
	mut recs := []FileRec{}
	for f in files {
		if os.is_file(f) {
			rec := FileRec{ rel: f.all_after(abs_root).trim_left('/'), size: os.file_size(f) }
			recs << rec
		}
	}
	db.exec('BEGIN TRANSACTION') or { die('begin: ${err}') }
	now := time.utc().format_rfc3339()
	// group
	mut run_meta := map[string]string{} // run_key -> manifest text
	for r in recs {
		// rel_path stored WITH root prefix so pointers survive relocation: root itself names the tree
		key := run_key_for(r.rel)
		base := r.rel.all_after_last('/')
		if base == 'manifest.json' || base == 'MANIFEST.json' {
			if key !in run_meta {
				txt := os.read_file(os.join_path(abs_root, r.rel)) or { '' }
				run_meta[key] = txt
			}
		}
		sum := sha256_file(os.join_path(abs_root, r.rel)) or { die('hash ${r.rel}: ${err}') }
		db.exec("INSERT OR REPLACE INTO artifacts(run_key, rel_path, sha256, size, kind) VALUES ('${esc(key)}', '${esc(r.rel)}', '${sum}', ${r.size}, '${kind_of(r.rel)}')") or {
			die('ins artifact: ${err}')
		}
	}
	for key, meta in run_meta {
		slug := key.all_after('/')
		gate := key.all_before('/')
		db.exec("INSERT OR REPLACE INTO runs(run_key, gate, slug, created_utc, host, raw_root, summary, meta_json, ingested_utc) VALUES ('${esc(key)}', '${esc(gate)}', '${esc(slug)}', NULL, '${esc(host)}', '${esc(abs_root)}', NULL, '${esc(meta)}', '${now}')") or {
			die('ins run: ${err}')
		}
	}
	// per-run aggregates
	runs := db.exec_map('SELECT DISTINCT run_key FROM artifacts') or { die('agg: ${err}') }
	for rmap in runs {
		key := rmap['run_key']
		nf := db.q_int("SELECT count(*) FROM artifacts WHERE run_key='${esc(key)}'") or { -1 }
		nb := db.q_int("SELECT COALESCE(sum(size),0) FROM artifacts WHERE run_key='${esc(key)}'") or { -1 }
		digest := digest_hex(hash_pairs(db, key))
		db.exec("INSERT OR REPLACE INTO aggregates(run_key, key, value) VALUES ('${esc(key)}', 'files', '${nf}')") or {}
		db.exec("INSERT OR REPLACE INTO aggregates(run_key, key, value) VALUES ('${esc(key)}', 'bytes', '${nb}')") or {}
		db.exec("INSERT OR REPLACE INTO aggregates(run_key, key, value) VALUES ('${esc(key)}', 'corpus_digest', '${digest}')") or {}
		println('run ${key} files=${nf} bytes=${nb} digest=${digest[..16]}')
	}
	db.exec('COMMIT') or { die('commit: ${err}') }
	_ = enforce_wal_valve_guard(mut db, db_path, wal_valve_base_limit_bytes, true) or {
		die('${err}')
	}
	tf := db.q_int('SELECT count(*) FROM artifacts') or { -1 }
	tb := db.q_int('SELECT COALESCE(sum(size),0) FROM artifacts') or { -1 }
	println('INGEST_DONE artifacts=${tf} bytes=${tb}')
	db.close() or {}
}

fn hash_pairs(db &sqlite.DB, key string) []u8 {
	rows := db.exec_map("SELECT rel_path, sha256 FROM artifacts WHERE run_key='${esc(key)}' ORDER BY rel_path") or {
		return []u8{}
	}
	mut acc := []u8{}
	for r in rows {
		line := '${r['rel_path']}\t${r['sha256']}\n'
		for b in line.bytes() {
			acc << b
		}
	}
	return acc
}

fn abs_path(p string) string {
	if p.len > 0 && p[0] == u8(47) {
		return p
	}
	return os.join_path(os.getwd(), p)
}

fn digest_hex(data []u8) string {
	return to_hex(sha256.sum(data))
}

fn cmd_verify(db_path string, root string) {
	mut db := connect_or_die(db_path)
	mut abs_root := abs_path(root)
	if abs_root.ends_with('/') {
		abs_root = abs_root.trim_right('/')
	}
	rows := db.exec_map('SELECT run_key, rel_path, sha256 FROM artifacts ORDER BY rel_path') or {
		die('query: ${err}')
	}
	mut bad := 0
	mut ok := 0
	for r in rows {
		p := os.join_path(abs_root, r['rel_path'])
		if !os.exists(p) {
			eprintln('MISSING ${r['rel_path']}')
			bad++
			continue
		}
		cur := sha256_file(p) or {
			eprintln('READFAIL ${r['rel_path']}')
			bad++
			continue
		}
		if cur != r['sha256'] {
			eprintln('TAMPER  ${r['rel_path']} db=${r['sha256'][..16]} now=${cur[..16]}')
			bad++
		} else {
			ok++
		}
	}
	println('VERIFY total=${rows.len} ok=${ok} bad=${bad}')
	db.close() or {}
	if bad > 0 {
		exit(1)
	}
}

fn cmd_summary(db_path string, as_json bool) {
	mut db := connect_or_die(db_path)
	nr := db.q_int('SELECT count(*) FROM runs') or { -1 }
	na := db.q_int('SELECT count(*) FROM artifacts') or { -1 }
	nb := db.q_int('SELECT COALESCE(sum(size),0) FROM artifacts') or { -1 }
	runs := db.exec_map("SELECT run_key, value FROM aggregates WHERE key='files' ORDER BY run_key") or {
		die('agg: ${err}')
	}
	digests := db.exec_map("SELECT run_key, value FROM aggregates WHERE key='corpus_digest' ORDER BY run_key") or {
		die('agg2: ${err}')
	}
	mut dmap := map[string]string{}
	for d in digests {
		dmap[d['run_key']] = d['value']
	}
	if as_json {
		mut out := '{"runs":${nr},"artifacts":${na},"bytes":${nb},"per_run":['
		mut first := true
		for r in runs {
			if !first {
				out += ','
			}
			first = false
			dg := dmap[r['run_key']] or { '' }
			out += '{"run_key":"${esc(r['run_key'])}","files":${r['value']},"corpus_digest":"${dg}"}'
		}
		out += ']}'
		println(out)
	} else {
		println('runs=${nr} artifacts=${na} bytes=${nb}')
		for r in runs {
			dg := dmap[r['run_key']] or { '' }
			println('${r['run_key']} files=${r['value']} digest=${dg}')
		}
	}
	db.close() or {}
}

fn cmd_runs(db_path string) {
	mut db := connect_or_die(db_path)
	rows := db.exec_map('SELECT run_key, gate, slug, host, ingested_utc FROM runs ORDER BY run_key') or {
		die('query: ${err}')
	}
	for r in rows {
		println('${r['run_key']}\thost=${r['host']}\tingested=${r['ingested_utc']}')
	}
	db.close() or {}
}

fn cmd_artifacts(db_path string, key string) {
	mut db := connect_or_die(db_path)
	rows := db.exec_map("SELECT rel_path, sha256, size, kind FROM artifacts WHERE run_key='${esc(key)}' ORDER BY rel_path") or {
		die('query: ${err}')
	}
	for r in rows {
		println('${r['sha256']}  ${r['size']}  ${r['kind']}  ${r['rel_path']}')
	}
	db.close() or {}
}

struct FaultyChunkReader {
	data             []u8
	err_after        bool
	err_msg          string
	use_os_eof       bool
	zero_no_eof      bool
	has_override_len bool
	override_len     int
mut:
	pos    int
	failed bool
}

fn (mut r FaultyChunkReader) read(mut buf []u8) !int {
	if r.has_override_len {
		return r.override_len
	}
	if r.zero_no_eof {
		return 0
	}
	if r.pos < r.data.len {
		mut take := r.data.len - r.pos
		if take > buf.len {
			take = buf.len
		}
		if r.err_after && take > 2 && r.pos == 0 {
			take = 2
		}
		copy(mut buf[..take], r.data[r.pos..r.pos + take])
		r.pos += take
		return take
	}
	if r.err_after && !r.failed {
		r.failed = true
		return error(r.err_msg)
	}
	if r.use_os_eof {
		return os.Eof{}
	}
	return io.Eof{}
}

fn selftest() {
	root := '/tmp/esv_evidb_selftest'
	os.rmdir_all(root) or {}
	db_path := os.join_path(root, 'evidence.sqlite')
	corpus := os.join_path(root, 'evidence')
	dir := os.join_path(corpus, 'gateX/20260101T0000Z_demo/payload')
	os.mkdir_all(dir) or { die('mkdir') }
	os.write_file(os.join_path(corpus, 'gateX/20260101T0000Z_demo/payload/a.txt'), 'hello\n') or {}
	os.write_file(os.join_path(corpus, 'gateX/20260101T0000Z_demo/payload/b.bin'), '\x00\x01\x02') or {}
	os.write_file(os.join_path(corpus, 'gateX/20260101T0000Z_demo/manifest.json'), '{"ok": true}\n') or {}
	os.write_file(os.join_path(corpus, 'gateX/20260101T0000Z_demo2.txt'), 'loose\n') or {}
	mut ok := 0
	let_checks := 28
	cmd_init(db_path)
	ok++ // init survivable = check 1 (file exists)
	if !os.is_file(db_path) {
		ok--
	}
	cmd_ingest(db_path, corpus, 'testhost')
	mut db := connect_or_die(db_path)
	nr_files := db.q_int('SELECT count(*) FROM artifacts') or { -1 }
	if nr_files == 4 {
		ok++
	} // check 2: all 4 files recorded
	nr_runs := db.q_int("SELECT count(*) FROM runs WHERE run_key='gateX/20260101T0000Z_demo'") or { -1 }
	if nr_runs == 1 {
		ok++
	} // check 3: run grouping keyed by gate/slug
	has_meta := db.q_int('SELECT count(*) FROM runs WHERE meta_json LIKE \'%"ok": true%\'') or { -1 }
	if has_meta == 1 {
		ok++
	} // check 4: manifest captured as run metadata
	agg := db.q_int("SELECT count(*) FROM aggregates WHERE key='corpus_digest'") or { -1 }
	if agg == 2 {
		ok++
	} // check 5: per-run digests (incl. <root> group for loose file)
	db.close() or {}
	cmd_verify(db_path, corpus) // exits nonzero on failure; survival = checks 6
	ok++
	// tamper -> verify must fail with rc 1
	target := os.join_path(corpus, 'gateX/20260101T0000Z_demo/payload/a.txt')
	os.rm(target) or {}
	os.write_file(target, 'hello!\n') or {}
	rc := spawn_verify(db_path, corpus)
	if rc == 1 {
		ok++
	} // check 7: tamper detected with exit code 1
	os.write_file(target, 'hello\n') or {}
	rc2 := spawn_verify(db_path, corpus)
	if rc2 == 0 {
		ok++
	} // check 8: restored file verifies clean
	// idempotence: re-ingest must not duplicate
	cmd_ingest(db_path, corpus, 'testhost')
	mut db2 := connect_or_die(db_path)
	nr2 := db2.q_int('SELECT count(*) FROM artifacts') or { -1 }
	if nr2 == 4 {
		ok++
	} // check 9: idempotent re-ingest
	db2.close() or {}
	// config layer: upsert + audit chain + type inference
	cmd_config_set(db_path, 'knobs', 'k1', '42', 'st')
	cmd_config_set(db_path, 'knobs', 'k1', 'abc', 'st')
	mut db3 := connect_or_die(db_path)
	row := db3.exec_map("SELECT value_type,value FROM config_ns WHERE ns='knobs' AND key='k1'") or { []map[string]string{} }
	if row.len == 1 && row[0]['value'] == 'abc' && row[0]['value_type'] == 'string' {
		ok++
	} // check 10: config upsert keeps one row, value replaced
	aud := db3.q_int("SELECT count(*) FROM config_audit WHERE ns='knobs' AND key='k1'") or { -1 }
	aud_old := db3.exec_map("SELECT old_value,new_value FROM config_audit WHERE ns='knobs' AND key='k1' ORDER BY utc LIMIT 2") or { []map[string]string{} }
	chain_ok := aud == 2 && aud_old.len == 2 && aud_old[0]['old_value'] == '' && aud_old[0]['new_value'] == '42' && aud_old[1]['old_value'] == '42' && aud_old[1]['new_value'] == 'abc'
	if chain_ok {
		ok++
	} // check 11: audit chain records first-null then 42->abc
	db3.close() or {}
	if infer_type('42') == 'int' && infer_type('-1.5') == 'float' && infer_type('true') == 'bool' && infer_type('nope') == 'string' {
		ok++
	} // check 12: value-type inference int/float/bool/string
	// checks 13-15: WAL valve guard (4x WAL_VALVE_ABORT, real WAL TRUNCATE, symlink rejection)
	wal_db_path := os.join_path(root, 'wal_valve.sqlite')
	mut wdb := connect_or_die(wal_db_path)
	_ = wdb.exec_map('PRAGMA journal_mode=WAL') or { die('wal mode: ${err}') }
	run_ddl(mut wdb)
	os.write_file_array(wal_db_path + '-wal', []u8{len: 5000, init: u8(0x41)}) or {
		die('write fake wal: ${err}')
	}
	mut abort_hit := false
	_ = enforce_wal_valve_guard(mut wdb, wal_db_path, 1024, false) or {
		abort_hit = err.msg().starts_with(wal_valve_abort_tag)
		''
	}
	if abort_hit {
		ok++
	} // check 13: 4x WAL with checkpoint disabled fails closed with WAL_VALVE_ABORT
	wdb.close() or {}
	// Re-open clean WAL-mode DB and exercise real PRAGMA wal_checkpoint(TRUNCATE).
	trunc_db_path := os.join_path(root, 'wal_trunc.sqlite')
	mut tdb := connect_or_die(trunc_db_path)
	_ = tdb.exec_map('PRAGMA journal_mode=WAL') or { die('wal mode2: ${err}') }
	run_ddl(mut tdb)
	tdb.exec("INSERT INTO runs(run_key,gate,slug) VALUES('wal_k','g','s')") or {
		die('wal insert: ${err}')
	}
	pre_wal := wal_file_size_checked(trunc_db_path) or { 0 }
	trunc_res := enforce_wal_valve_guard(mut tdb, trunc_db_path, 512, true) or { '' }
	post_wal := wal_file_size_checked(trunc_db_path) or { ~u64(0) }
	if pre_wal >= 2048 && trunc_res == 'truncated' && post_wal < 2048 {
		ok++
	} // check 14: real SQLite WAL >= 4x triggers TRUNCATE and drops below threshold
	tdb.close() or {}
	sym_db_path := os.join_path(root, 'wal_sym.sqlite')
	mut sdb := connect_or_die(sym_db_path)
	sym_target := os.join_path(root, 'sym_target.bin')
	os.write_file(sym_target, 'x') or { die('sym target: ${err}') }
	os.symlink(sym_target, sym_db_path + '-wal') or { die('symlink wal: ${err}') }
	mut sym_abort := false
	_ = enforce_wal_valve_guard(mut sdb, sym_db_path, 1024, true) or {
		sym_abort = err.msg().starts_with(wal_valve_abort_tag)
		''
	}
	if sym_abort {
		ok++
	} // check 15: symlinked -wal file rejected fail-closed with WAL_VALVE_ABORT
	sdb.close() or {}
	// checks 16-24: sha256_file / sha256_reader known vectors & fail-closed error handling
	empty_path := os.join_path(root, 'empty.bin')
	os.write_file(empty_path, '') or { die('write empty: ${err}') }
	empty_sum := sha256_file(empty_path) or { '' }
	if empty_sum == 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855' {
		ok++
	} // check 16: empty file SHA-256 exact known vector
	abc_path := os.join_path(root, 'abc.txt')
	os.write_file(abc_path, 'abc') or { die('write abc: ${err}') }
	abc_sum := sha256_file(abc_path) or { '' }
	if abc_sum == 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad' {
		ok++
	} // check 17: "abc" SHA-256 exact known vector
	mut multi_buf := []u8{len: 300000}
	for idx := 0; idx < multi_buf.len; idx++ {
		multi_buf[idx] = u8((idx * 37 + 13) & 0xff)
	}
	multi_path := os.join_path(root, 'multi.bin')
	os.write_file_array(multi_path, multi_buf) or { die('write multi: ${err}') }
	multi_sum := sha256_file(multi_path) or { '' }
	if multi_sum == digest_hex(multi_buf) {
		ok++
	} // check 18: multi-chunk (>262144B) file SHA-256 matches single-shot digest
	mut dir_failed := false
	_ = sha256_file(dir) or {
		dir_failed = true
		''
	}
	if dir_failed {
		ok++
	} // check 19: directory path rejected fail-closed (never returns empty hash)
	mut miss_failed := false
	_ = sha256_file(os.join_path(root, 'does_not_exist.bin')) or {
		miss_failed = true
		''
	}
	if miss_failed {
		ok++
	} // check 20: missing path rejected fail-closed
	mut io_eof_r := FaultyChunkReader{
		data: 'abc'.bytes()
	}
	io_eof_sum := sha256_reader('mem_io_eof', 3, mut io_eof_r) or { '' }
	if io_eof_sum == 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad' {
		ok++
	} // check 21: io.Eof cleanly terminates exact-size read
	mut os_eof_r := FaultyChunkReader{
		data:       'abc'.bytes()
		use_os_eof: true
	}
	os_eof_sum := sha256_reader('mem_os_eof', 3, mut os_eof_r) or { '' }
	if os_eof_sum == 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad' {
		ok++
	} // check 22: os.Eof cleanly terminates exact-size read
	mut part_err_r := FaultyChunkReader{
		data:      'abcdef'.bytes()
		err_after: true
		err_msg:   'simulated EIO'
	}
	mut part_err_caught := false
	_ = sha256_reader('mem_eio', 6, mut part_err_r) or {
		part_err_caught = err.msg().contains('simulated EIO')
		''
	}
	if part_err_caught {
		ok++
	} // check 23: non-EOF read error propagates instead of returning truncated hash
	mut short_r := FaultyChunkReader{
		data: 'ab'.bytes()
	}
	mut short_caught := false
	_ = sha256_reader('mem_short', 6, mut short_r) or {
		short_caught = err.msg().contains('size mismatch')
		''
	}
	mut zero_r := FaultyChunkReader{
		zero_no_eof: true
	}
	mut zero_caught := false
	_ = sha256_reader('mem_zero', 0, mut zero_r) or {
		zero_caught = err.msg().contains('zero-byte')
		''
	}
	if short_caught && zero_caught {
		ok++
	} // check 24: truncated EOF and zero-byte non-EOF read rejected fail-closed
	// checks 25-28: O_NOFOLLOW symlink, non-blocking FIFO, grew-beyond, invalid read length
	sym_file := os.join_path(root, 'abc_link.txt')
	os.symlink(abc_path, sym_file) or { die('symlink file: ${err}') }
	mut sym_file_failed := false
	_ = sha256_file(sym_file) or {
		sym_file_failed = true
		''
	}
	if sym_file_failed {
		ok++
	} // check 25: symlink to regular file rejected fail-closed by O_NOFOLLOW
	fifo_path := os.join_path(root, 'test.fifo')
	if C.mkfifo(&char(fifo_path.str), u32(0o600)) != 0 {
		die('mkfifo failed (errno=${C.errno})')
	}
	mut fifo_failed := false
	_ = sha256_file(fifo_path) or {
		fifo_failed = err.msg().contains('not a regular file')
		''
	}
	if fifo_failed {
		ok++
	} // check 26: FIFO rejected fail-closed without blocking via O_NONBLOCK + fstat
	mut grow_r := FaultyChunkReader{
		data: 'abcdef'.bytes()
	}
	mut grow_caught := false
	_ = sha256_reader('mem_grow', 3, mut grow_r) or {
		grow_caught = err.msg().contains('grew beyond')
		''
	}
	if grow_caught {
		ok++
	} // check 27: read exceeding expected_size rejected with 'grew beyond'
	mut neg_len_r := FaultyChunkReader{
		has_override_len: true
		override_len:     -1
	}
	mut neg_len_caught := false
	_ = sha256_reader('mem_neg_len', 4, mut neg_len_r) or {
		neg_len_caught = err.msg().contains('invalid read length')
		''
	}
	mut over_len_r := FaultyChunkReader{
		has_override_len: true
		override_len:     262145
	}
	mut over_len_caught := false
	_ = sha256_reader('mem_over_len', 4, mut over_len_r) or {
		over_len_caught = err.msg().contains('invalid read length')
		''
	}
	if neg_len_caught && over_len_caught {
		ok++
	} // check 28: invalid read lengths (< 0 and > buf.len) rejected fail-closed
	println('SELFTEST_RESULT ok=${ok}/${let_checks} ' + (if ok == let_checks {
		'PASS'
	} else {
		'FAIL'
	}))
	if ok != let_checks {
		exit(1)
	}
}

fn spawn_verify(db_path string, root string) int {
	// run verify in-process without exiting: replicate core check
	mut db := connect_or_die(db_path)
	mut abs_root := abs_path(root)
	rows := db.exec_map('SELECT rel_path, sha256 FROM artifacts') or { return 2 }
	mut bad := 0
	for r in rows {
		p := os.join_path(abs_root, r['rel_path'])
		cur := sha256_file(p) or {
			bad++
			continue
		}
		if cur != r['sha256'] {
			bad++
		}
	}
	db.close() or {}
	if bad > 0 {
		return 1
	}
	return 0
}

fn usage() {
	println('usage: evidence_db (--selftest | init --db P | ingest --db P --root DIR [--host H] | verify --db P --root DIR | summary --db P [--json] | runs --db P | artifacts --db P --run KEY | config-set --db P [--ns NS] [--who W] K V | config-get --db P [--ns NS] K | config-dump --db P [--ns NS])')
	exit(2)
}

fn infer_type(v string) string {
	if v == 'true' || v == 'false' {
		return 'bool'
	}
	mut all_digit := v.len > 0
	mut has_dot := false
	for c in v.bytes() {
		if !(c >= u8(48) && c <= u8(57)) && c != u8(46) && c != u8(45) {
			all_digit = false
			break
		}
		if c == u8(46) {
			has_dot = true
		}
	}
	if all_digit {
		if has_dot {
			return 'float'
		}
		return 'int'
	}
	return 'string'
}

fn json_val(v string) string {
	t := infer_type(v)
	if t == 'int' || t == 'float' || t == 'bool' {
		return v
	}
	return '"' + v.replace('\\', '\\\\').replace('"', '\\"') + '"'
}

fn cmd_config_set(db_path string, ns string, key string, val string, who string) {
	mut db := connect_or_die(db_path)
	run_ddl(mut db)
	_ = enforce_wal_valve_guard(mut db, db_path, wal_valve_base_limit_bytes, true) or {
		die('${err}')
	}
	rows := db.exec_map("SELECT value FROM config_ns WHERE ns='${esc(ns)}' AND key='${esc(key)}'") or {
		die('config-get: ${err}')
	}
	old := if rows.len > 0 { rows[0]['value'] } else { '' }
	now := time.utc().format_rfc3339()
	w := if who.len > 0 { who } else { 'cli' }
	vt := infer_type(val)
	db.exec("INSERT INTO config_ns(ns,key,value_type,value,updated_utc,updated_by) VALUES('${esc(ns)}','${esc(key)}','${vt}','${esc(val)}','${now}','${esc(w)}') ON CONFLICT(ns,key) DO UPDATE SET value_type='${vt}', value='${esc(val)}', updated_utc='${now}', updated_by='${esc(w)}'") or {
		die('config upsert: ${err}')
	}
	audit_old := if old.len > 0 { "'${esc(old)}'" } else { 'NULL' }
	db.exec("INSERT INTO config_audit(ns,key,old_value,new_value,who,utc) VALUES('${esc(ns)}','${esc(key)}',${audit_old},'${esc(val)}','${esc(w)}','${now}')") or {
		die('config audit: ${err}')
	}
	db.close() or {}
	println('CONFIG_SET ns=${ns} ${key}=${val} type=${vt} who=${w}')
}

fn cmd_config_get(db_path string, ns string, key string) {
	mut db := connect_or_die(db_path)
	run_ddl(mut db)
	rows := db.exec_map("SELECT value FROM config_ns WHERE ns='${esc(ns)}' AND key='${esc(key)}'") or {
		die('config-get: ${err}')
	}
	if rows.len == 0 {
		die('no such key: ${ns}/${key}')
	}
	println(rows[0]['value'])
	db.close() or {}
}

fn cmd_config_del(db_path string, ns string, key string, who string) {
	mut db := connect_or_die(db_path)
	run_ddl(mut db)
	_ = enforce_wal_valve_guard(mut db, db_path, wal_valve_base_limit_bytes, true) or {
		die('${err}')
	}
	rows := db.exec_map("SELECT value FROM config_ns WHERE ns='${esc(ns)}' AND key='${esc(key)}'") or {
		die('config-del: ${err}')
	}
	if rows.len == 0 {
		db.close() or {}
		println('CONFIG_DEL ns=${ns} ${key}: absent')
		return
	}
	now := time.utc().format_rfc3339()
	w := if who.len > 0 { who } else { 'cli' }
	db.exec("DELETE FROM config_ns WHERE ns='${esc(ns)}' AND key='${esc(key)}'") or {
		die('config del: ${err}')
	}
	db.exec("INSERT INTO config_audit(ns,key,old_value,new_value,who,utc) VALUES('${esc(ns)}','${esc(key)}','${esc(rows[0]['value'])}',NULL,'${esc(w)}','${now}')") or {
		die('config audit: ${err}')
	}
	db.close() or {}
	println('CONFIG_DEL ns=${ns} ${key} (audited)')
}

fn cmd_config_dump(db_path string, ns string) {
	mut db := connect_or_die(db_path)
	run_ddl(mut db)
	rows := db.exec_map("SELECT key,value_type,value FROM config_ns WHERE ns='${esc(ns)}' ORDER BY key") or {
		die('config-dump: ${err}')
	}
	mut out := '{'
	mut first := true
	for r in rows {
		if !first {
			out += ','
		}
		first = false
		out += '"${r['key']}":${json_val(r['value'])}'
	}
	out += '}'
	println(out)
	db.close() or {}
}

fn main() {
	args := os.args[1..]
	mut cmd := ''
	mut db_p := ''
	mut root := ''
	mut host := ''
	mut key := ''
	mut json := false
	mut who := ''
	mut ns := 'knobs'
	mut pos := []string{}
	mut i := 0
	for i < args.len {
		a := args[i]
		match a {
			'--selftest' {
				selftest()
				return
			}
			'--db' {
				i++
				if i >= args.len {
					usage()
				}
				db_p = args[i]
			}
			'--root' {
				i++
				if i >= args.len {
					usage()
				}
				root = args[i]
			}
			'--host' {
				i++
				if i >= args.len {
					usage()
				}
				host = args[i]
			}
			'--run' {
				i++
				if i >= args.len {
					usage()
				}
				key = args[i]
			}
			'--json' { json = true }
			'--who' {
				i++
				if i >= args.len {
					usage()
				}
				who = args[i]
			}
			'--ns' {
				i++
				if i >= args.len {
					usage()
				}
				ns = args[i]
			}
			'init', 'ingest', 'verify', 'summary', 'runs', 'artifacts', 'config-set', 'config-get',
			'config-del', 'config-dump' {
				cmd = a
			}
			else {
				if a.len > 0 && a[0] != u8(45) {
					pos << a
				} else {
					usage()
				}
			}
		}
		i++
	}
	if cmd.len == 0 || db_p.len == 0 {
		usage()
	}
	if cmd.starts_with('config') {
		match cmd {
			'config-set' {
				if pos.len != 2 {
					usage()
				}
				cmd_config_set(db_p, ns, pos[0], pos[1], who)
				return
			}
			'config-get' {
				if pos.len != 1 {
					usage()
				}
				cmd_config_get(db_p, ns, pos[0])
				return
			}
			'config-del' {
				if pos.len != 1 {
					usage()
				}
				cmd_config_del(db_p, ns, pos[0], who)
				return
			}
			'config-dump' {
				cmd_config_dump(db_p, ns)
				return
			}
		}
	}
	match cmd {
		'init' { cmd_init(db_p) }
		'ingest' {
			if root.len == 0 {
				usage()
			}
			cmd_ingest(db_p, root, host)
		}
		'verify' {
			if root.len == 0 {
				usage()
			}
			cmd_verify(db_p, root)
		}
		'summary' { cmd_summary(db_p, json) }
		'runs' { cmd_runs(db_p) }
		'artifacts' {
			if key.len == 0 {
				usage()
			}
			cmd_artifacts(db_p, key)
		}
		else { usage() }
	}
}
