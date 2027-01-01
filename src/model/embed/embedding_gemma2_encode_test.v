// Verifies EmbeddingGemma-2 retrieval templates against independent literal
// expectations (not only the tokenizer helpers), tests explicit query/document
// task encoding, and proves pooling is independent from task formatting on CPU.
module embed

import loader.manifest as loader_manifest
import math
import os
import tokenizer

const eg2_expected_query_hello = 'task: search result | query: hello'
const eg2_expected_doc_hello = 'title: none | text: hello'
const eg2_expected_doc_title = 'title: Doc Title | text: hello'
const eg2_expected_doc_prefixed = 'title: none | text: task: search result | query: hello'

fn eg2_expected_test_tokenizer() tokenizer.UnigramTokenizer {
	mut pieces := []tokenizer.UnigramPiece{cap: 48}
	pieces << tokenizer.UnigramPiece{
		token: '<pad>'
		score: 0.0
	}
	pieces << tokenizer.UnigramPiece{
		token: '<eos>'
		score: 0.0
	}
	pieces << tokenizer.UnigramPiece{
		token: '<bos>'
		score: 0.0
	}
	pieces << tokenizer.UnigramPiece{
		token: '<unk>'
		score: 0.0
	}
	for i := 4; i < 48; i++ {
		pieces << tokenizer.UnigramPiece{
			token: 'p${i}'
			score: -1.0
		}
	}
	mut tok := tokenizer.new_unigram_tokenizer_from_pieces(pieces)
	tok.added_tokens[eg2_expected_query_hello] = u32(40)
	tok.added_tokens[eg2_expected_doc_hello] = u32(41)
	tok.added_tokens[eg2_expected_doc_title] = u32(42)
	tok.added_tokens[eg2_expected_doc_prefixed] = u32(43)
	for added in [eg2_expected_query_hello, eg2_expected_doc_hello, eg2_expected_doc_title,
		eg2_expected_doc_prefixed] {
		mut bucket := tok.added_by_first[u8(added[0])] or { []string{} }
		bucket << added
		tok.added_by_first[u8(added[0])] = bucket
	}
	return tok
}

fn eg2_expected_test_engine(tok tokenizer.UnigramTokenizer) EmbeddingGemma2Engine {
	mut emb := []f32{len: 48 * eg2_hidden_size}
	for r := 0; r < 48; r++ {
		for c := 0; c < eg2_hidden_size; c++ {
			emb[r * eg2_hidden_size + c] = f32((r + 1) * (c + 1)) * 0.001
		}
	}
	return EmbeddingGemma2Engine{
		tok:          tok
		embed_tokens: emb
	}
}

// Minimal layer-0 attention block whose zero Q/K makes attention uniform over
// all sequence positions and whose identity V/O wiring mixes the whole token
// context into every output position. This makes last-token pooling genuinely
// depend on the task prefix tokens instead of only on the shared trailing EOS.
fn eg2_context_mixing_toy_layer() Eg2LayerWeights {
	mut lw := Eg2LayerWeights{}
	lw.input_layernorm = []f32{len: eg2_hidden_size}
	lw.post_attention_layernorm = []f32{len: eg2_hidden_size}
	lw.pre_feedforward_layernorm = []f32{len: eg2_hidden_size}
	lw.post_feedforward_layernorm = []f32{len: eg2_hidden_size}
	lw.q_norm = []f32{len: 256}
	lw.k_norm = []f32{len: 256}
	lw.q_proj = []f32{len: 1024 * eg2_hidden_size}
	lw.k_proj = []f32{len: 512 * eg2_hidden_size}
	lw.v_proj = []f32{len: 512 * eg2_hidden_size}
	for i := 0; i < eg2_hidden_size; i++ {
		lw.v_proj[i * eg2_hidden_size + i] = f32(1.0)
	}
	lw.o_proj = []f32{len: eg2_hidden_size * 1024}
	for i := 0; i < 256; i++ {
		lw.o_proj[i * 1024 + i] = f32(1.0)
		lw.o_proj[(i + 256) * 1024 + 512 + i] = f32(1.0)
	}
	lw.gate_proj = []f32{len: eg2_intermediate * eg2_hidden_size}
	lw.up_proj = []f32{len: eg2_intermediate * eg2_hidden_size}
	lw.down_proj = []f32{len: eg2_hidden_size * eg2_intermediate}
	lw.layer_scalar = f32(1.0)
	return lw
}

fn test_eg2_prefix_constants_match_independent_literals() {
	assert eg2_prefix_query == 'task: search result | query: '
	assert eg2_prefix_passage == 'title: none | text: '
	assert tokenizer.eg2_format_query('hello') == eg2_expected_query_hello
	assert tokenizer.eg2_format_document('', 'hello') == eg2_expected_doc_hello
	assert tokenizer.eg2_format_document('Doc Title', 'hello') == eg2_expected_doc_title
}

fn test_eg2_expected_template_token_ids_are_literal() {
	tok := eg2_expected_test_tokenizer()
	assert tok.encode_with_special(eg2_expected_query_hello) == [u32(2), u32(40), u32(1)]
	assert tok.encode_with_special(eg2_expected_doc_hello) == [u32(2), u32(41), u32(1)]
	assert tok.encode_with_special(eg2_expected_doc_title) == [u32(2), u32(42), u32(1)]
	assert tok.encode_with_special(eg2_expected_doc_prefixed) == [u32(2), u32(43), u32(1)]
}

fn test_eg2_encode_queries_and_documents() {
	tok := eg2_expected_test_tokenizer()
	eng := eg2_expected_test_engine(tok)

	q_vecs := eng.encode_queries(['hello'], 128) or { panic(err) }
	q_direct := eng.encode_embeddings([eg2_expected_query_hello], 128) or { panic(err) }
	assert q_vecs.len == 1
	assert q_vecs[0] == q_direct[0]

	d_vecs := eng.encode_documents(['', 'Doc Title'], ['hello', 'hello'], 128) or { panic(err) }
	d_direct := eng.encode_embeddings([eg2_expected_doc_hello, eg2_expected_doc_title], 128) or {
		panic(err)
	}
	assert d_vecs.len == 2
	assert d_vecs[0] == d_direct[0]
	assert d_vecs[1] == d_direct[1]
	assert d_vecs[0] != d_vecs[1]

	if _ := eng.encode_documents(['only_one'], ['a', 'b'], 128) {
		assert false, 'expected error for mismatched titles/contents length'
	}

	// Explicit task API: query/document formatting is chosen by task only.
	q_task := eng.encode_embeddings_task(['hello'], 128, .query) or { panic(err) }
	assert q_task.len == 1
	assert q_task[0] == q_direct[0]
	d_task := eng.encode_embeddings_task(['hello'], 128, .document) or { panic(err) }
	assert d_task.len == 1
	assert d_task[0] == d_direct[0]
	assert q_task[0] != d_task[0]

	// A user string that already begins with the query template cannot opt out of
	// document formatting; it is wrapped in the document template exactly once.
	user_prefixed := eg2_prefix_query + 'hello'
	d_prefixed := eng.encode_embeddings_task([user_prefixed], 128, .document) or { panic(err) }
	d_prefixed_direct := eng.encode_embeddings([eg2_expected_doc_prefixed], 128) or { panic(err) }
	assert d_prefixed[0] == d_prefixed_direct[0]
	assert d_prefixed[0] != q_task[0]

	// Pooling is independent of task: mean vs last changes the pooled vector while
	// keeping query/document template selection fixed.
	mut eng_last := eng
	eng_last.pooling_mode = 'last'
	eng_last.layers = [eg2_context_mixing_toy_layer()]
	last_doc_task := eng_last.encode_embeddings_task(['hello'], 128, .document) or { panic(err) }
	last_doc_direct := eng_last.encode_embeddings([eg2_expected_doc_hello], 128) or { panic(err) }
	assert last_doc_task[0] == last_doc_direct[0]
	last_q_task := eng_last.encode_embeddings_task(['hello'], 128, .query) or { panic(err) }
	last_q_direct := eng_last.encode_embeddings([eg2_expected_query_hello], 128) or { panic(err) }
	assert last_q_task[0] == last_q_direct[0]
	assert last_q_task[0] != last_doc_task[0]
	assert last_doc_task[0] != d_task[0]

	// Public pooling accessors and decode_token_ids round-trip
	mut eng_pool := eng
	assert eng_pool.get_pooling_mode() == 'mean'
	eng_pool.set_pooling_mode('last')
	assert eng_pool.get_pooling_mode() == 'last'
	eng_pool.set_pooling_mode('mean')
	assert eng_pool.get_pooling_mode() == 'mean'
	decoded := eng_pool.decode_token_ids([]u32{})
	assert decoded == ''
}

fn test_eg2_bf16_bytes_to_f32_and_embed_load_fallbacks() {
	assert eg2_bf16_bytes_to_f32([]u8{}).len == 0
	// Little-endian BF16 values: 0.0 (0x0000), 1.0 (0x3F80), -1.0 (0xBF80), 1.5 (0x3FC0), 2.5 (0x4020), plus trailing odd byte.
	bf_raw := [u8(0x00), 0x00, 0x80, 0x3F, 0x80, 0xBF, 0xC0, 0x3F, 0x20, 0x40, 0xFF]
	got := eg2_bf16_bytes_to_f32(bf_raw)
	expected := [f32(0.0), 1.0, -1.0, 1.5, 2.5]
	assert got == expected, 'expected ${expected}, got ${got}'

	// Decode helper parity for F32 and F16 (1.0 = 0x3C00, -2.0 = 0xC000).
	mut f32_raw := []u8{len: 8}
	b0 := math.f32_bits(f32(1.5))
	b1 := math.f32_bits(f32(-3.25))
	for k := 0; k < 4; k++ {
		f32_raw[k] = u8((b0 >> (u32(k) * 8)) & 0xFF)
		f32_raw[4 + k] = u8((b1 >> (u32(k) * 8)) & 0xFF)
	}
	assert (eg2_decode_tensor_bytes_f32(f32_raw, 'F32') or { panic(err) }) == [f32(1.5), -3.25]
	f16_raw := [u8(0x00), 0x3C, 0x00, 0xC0]
	assert (eg2_decode_tensor_bytes_f32(f16_raw, 'F16') or { panic(err) }) == [f32(1.0), -2.0]
	assert (eg2_decode_tensor_bytes_f32(bf_raw, 'BF16') or { panic(err) }) == expected
	mut bad_dtype_err := ''
	if _ := eg2_decode_tensor_bytes_f32(bf_raw, 'Q99') {
		assert false, 'expected unknown dtype Q99 to fail closed'
	} else {
		bad_dtype_err = err.msg()
	}
	assert bad_dtype_err.contains('unsupported embedding_gemma2 tensor dtype: Q99'), 'got: ${bad_dtype_err}'

	// Verify eg2_load_embed_bf16 for BF16, F32, and F16 single-read conversion.
	dir := os.join_path(os.temp_dir(), 'es_eg2_embed_test_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { panic(err) }
	defer {
		os.rmdir_all(dir) or {}
	}
	shard := os.join_path(dir, 'model.safetensors')
	mut blob := []u8{}
	bf_pair := [u8(0x80), 0x3F, 0x80, 0xBF] // BF16 1.0, -1.0
	bf_off := u64(blob.len)
	blob << bf_pair
	f32_off := u64(blob.len)
	blob << f32_raw
	f16_off := u64(blob.len)
	blob << f16_raw
	os.write_file_array(shard, blob) or { panic(err) }

	key := eg2_text_namespace + 'embed_tokens.weight'
	m_bf16 := loader_manifest.ModelManifest{
		tensor_index: {
			key: loader_manifest.TensorLoc{
				shard_path: shard
				meta:       loader_manifest.TensorMeta{
					name:   key
					dtype:  'BF16'
					offset: bf_off
					length: u64(bf_pair.len)
				}
			}
		}
	}
	assert (eg2_load_embed_bf16(&m_bf16) or { panic(err) }) == [u16(0x3F80), 0xBF80]

	m_f32 := loader_manifest.ModelManifest{
		tensor_index: {
			key: loader_manifest.TensorLoc{
				shard_path: shard
				meta:       loader_manifest.TensorMeta{
					name:   key
					dtype:  'F32'
					offset: f32_off
					length: u64(f32_raw.len)
				}
			}
		}
	}
	assert (eg2_load_embed_bf16(&m_f32) or { panic(err) }) == [
		u16(b0 >> 16),
		u16(b1 >> 16),
	]

	m_f16 := loader_manifest.ModelManifest{
		tensor_index: {
			key: loader_manifest.TensorLoc{
				shard_path: shard
				meta:       loader_manifest.TensorMeta{
					name:   key
					dtype:  'F16'
					offset: f16_off
					length: u64(f16_raw.len)
				}
			}
		}
	}
	assert (eg2_load_embed_bf16(&m_f16) or { panic(err) }) == [u16(0x3F80), 0xC000]

	m_bad := loader_manifest.ModelManifest{
		tensor_index: {
			key: loader_manifest.TensorLoc{
				shard_path: shard
				meta:       loader_manifest.TensorMeta{
					name:   key
					dtype:  'Q99'
					offset: bf_off
					length: u64(bf_pair.len)
				}
			}
		}
	}
	mut embed_bad_err := ''
	if _ := eg2_load_embed_bf16(&m_bad) {
		assert false, 'expected eg2_load_embed_bf16 with dtype Q99 to fail closed'
	} else {
		embed_bad_err = err.msg()
	}
	assert embed_bad_err.contains('unsupported embedding_gemma2 tensor dtype: Q99'), 'got: ${embed_bad_err}'
}

fn test_eg2_slab_within_budget_bounds() {
	assert eg2_slab_within_budget(u64(0), u64(0))
	assert eg2_slab_within_budget(u64(255), u64(256))
	assert eg2_slab_within_budget(u64(256), u64(256))
	assert !eg2_slab_within_budget(u64(257), u64(256))
}
