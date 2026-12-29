// Scope: Unit tests for gate_scan/corpus mmap, newline counter, corpus walk,
// binary detection, and ASCII identifier/digit character predicates.
module corpus

import os

fn test_corpus_predicates_and_buffers() {
	assert is_ident_char(`a`)
	assert is_ident_char(`Z`)
	assert is_ident_char(`_`)
	assert is_ident_char(`7`)
	assert !is_ident_char(`-`)
	assert is_digit(`0`)
	assert is_digit(`9`)
	assert !is_digit(`a`)
	assert count_newlines_fast([]u8{}) == 0
	assert count_newlines_fast('a\nb\nc\n'.bytes()) == 3
	assert count_newlines_fast('a\nb'.bytes()) == 2
	assert !is_binary_buffer('hello'.bytes())
	assert is_binary_buffer([u8(`a`), 0, `b`])
	assert default_skip_dirs().contains('.git')
}

fn test_open_mapped_file_and_walk_corpus() {
	dir := os.join_path(os.vtmp_dir(), 'es_gate_scan_corpus_test_${os.getpid()}')
	os.mkdir_all(os.join_path(dir, '.git')) or { assert false }
	defer {
		os.rmdir_all(dir) or {}
	}
	sample := os.join_path(dir, 'sample.txt')
	os.write_file(sample, 'line1\nline2\n') or { assert false }
	os.write_file(os.join_path(dir, '.git', 'skip.txt'), 'skip') or { assert false }
	files := walk_corpus(dir, default_skip_dirs())
	assert files.len == 1
	assert files[0] == sample
	mut mf := open_mapped_file(sample) or {
		assert false, 'open_mapped_file failed: ${err}'
		return
	}
	defer {
		mf.close()
	}
	assert mf.bytes().bytestr() == 'line1\nline2\n'
	assert worker_count(1) == 1
	res := parallel_map[int](files, fn (chunk []string) int {
		return chunk.len
	})
	assert res.len >= 1
}
