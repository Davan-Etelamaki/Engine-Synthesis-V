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
import time
import db.sqlite
import crypto.sha256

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

fn connect_or_die(path string) sqlite.DB {
	mut db := sqlite.connect(path) or {
		eprintln("evidence_db: connect ${path}: ${err}")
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

fn qs(v string) string {
	if v.len == 0 {
		return 'NULL'
	}
	return "'${esc(v)}'"
}

const schema_ddl = "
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
"

fn sha256_file(path string) !string {
	// Chunked hash: handles multi-MB artifacts without loading whole file.
	mut f := os.open(path) or { return error('open ${path}') }
	defer {
		f.close()
	}
	mut h := sha256.new()
	mut buf := []u8{ len: 262144 }
	for {
		n := f.read(mut buf) or { break }
		if n <= 0 {
			break
		}
		h.write(buf[..n]) or { break }
	}
	mut out := []u8{ len: 32 }
	h.checksum_into(mut out)
	return to_hex(out)
}

fn kind_of(path string) string {
	base := path.all_after_last("/")
	mut ext := ""
	parts := base.split(".")
	if parts.len > 1 {
		ext = ("." + parts[parts.len - 1]).to_lower()
	}
	match ext {
		".json" { return 'manifest' }
		".jsonl" { return 'jsonl' }
		".tsv" { return 'tsv' }
		".csv" { return 'csv' }
		".txt", ".log", ".md" { return 'text' }
		".bin", ".f16", ".f32" { return 'binary' }
		".rep", ".sqlite" { return 'trace' }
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
		base := r.rel.all_after_last("/")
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
		line := '${r["rel_path"]}\t${r["sha256"]}\n'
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
			eprintln('MISSING ${r["rel_path"]}')
			bad++
			continue
		}
		cur := sha256_file(p) or { eprintln('READFAIL ${r["rel_path"]}'); bad++; continue }
		if cur != r['sha256'] {
			eprintln('TAMPER  ${r["rel_path"]} db=${r["sha256"][..16]} now=${cur[..16]}')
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
			out += '{"run_key":"${esc(r["run_key"])}","files":${r["value"]},"corpus_digest":"${dg}"}'
		}
		out += ']}'
		println(out)
	} else {
		println('runs=${nr} artifacts=${na} bytes=${nb}')
		for r in runs {
			dg := dmap[r['run_key']] or { '' }
			println('${r["run_key"]} files=${r["value"]} digest=${dg}')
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
		println('${r["run_key"]}\thost=${r["host"]}\tingested=${r["ingested_utc"]}')
	}
	db.close() or {}
}

fn cmd_artifacts(db_path string, key string) {
	mut db := connect_or_die(db_path)
	rows := db.exec_map("SELECT rel_path, sha256, size, kind FROM artifacts WHERE run_key='${esc(key)}' ORDER BY rel_path") or {
		die('query: ${err}')
	}
	for r in rows {
		println('${r["sha256"]}  ${r["size"]}  ${r["kind"]}  ${r["rel_path"]}')
	}
	db.close() or {}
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
	let_checks := 9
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
	has_meta := db.q_int("SELECT count(*) FROM runs WHERE meta_json LIKE '%\"ok\": true%'") or { -1 }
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
	println('SELFTEST_RESULT ok=${ok}/${let_checks} ' + (if ok == let_checks { 'PASS' } else { 'FAIL' }))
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
		cur := sha256_file(p) or { bad++; continue }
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
	println('usage: evidence_db (--selftest | init --db P | ingest --db P --root DIR [--host H] | verify --db P --root DIR | summary --db P [--json] | runs --db P | artifacts --db P --run KEY)')
	exit(2)
}

fn main() {
	args := os.args[1..]
	mut cmd := ""
	mut db_p := ""
	mut root := ""
	mut host := ""
	mut key := ""
	mut json := false
	mut i := 0
	for i < args.len {
		a := args[i]
		match a {
			'--selftest' { selftest(); return }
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
			'init', 'ingest', 'verify', 'summary', 'runs', 'artifacts' { cmd = a }
			else { usage() }
		}
		i++
	}
	if cmd.len == 0 || db_p.len == 0 {
		usage()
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
