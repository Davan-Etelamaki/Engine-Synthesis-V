module ple

import loader.fitq

// FITQ-backed PLE metadata and table-row loading (split from ple_table.v).

// Return the PLE tensor prefix in a FITQ container (e.g. "ple.ple_embedding"),
// or '' when the container carries no PLE table metadata.
pub fn fitq_ple_prefix(f &fitq.FitqFile) string {
	for name in f.tensor_names {
		if name.ends_with('.head_offsets') {
			return name[..name.len - '.head_offsets'.len]
		}
		if name.ends_with('.ngram_heads_offsets') {
			return name[..name.len - '.ngram_heads_offsets'.len]
		}
	}
	return ''
}

fn ple_fitq_exact_bytes(f &fitq.FitqFile, name string, allowed_dtypes []string) ![]u8 {
	info := fitq.fitq_tensor(f, name) or { return error('FITQ PLE: tensor ${name} not found') }
	if info.kind != .exact {
		return error('FITQ PLE: metadata tensor ${name} must be exact (got ${info.kind_name})')
	}
	if allowed_dtypes.len > 0 && info.dtype !in allowed_dtypes {
		return error('FITQ PLE: metadata tensor ${name} has dtype ${info.dtype}, expected ${allowed_dtypes}')
	}
	return fitq.fitq_read_part(f, name, 'data')!
}

// load_ple_metadata_fitq loads the PLE metadata + decoded table rows directly
// from a FITQ container. Shard rows are decoded with the FITQ core (all storage
// kinds/codes/rotations) and kept in memory; no safetensors sidecar is needed.
pub fn (mut p PleTable) load_ple_metadata_fitq(f &fitq.FitqFile, ngram_size int, heads_per_ngram int, ple_embed_dim int, eos_token_id int) ! {
	p.vram_hot_mu.lock()
	p.vram_hot_ptrs.clear()
	p.vram_hot_order.clear()
	p.vram_hot_mu.unlock()
	prefix := fitq_ple_prefix(f)
	if prefix.len == 0 {
		return error('FITQ PLE: no .head_offsets/.ngram_heads_offsets metadata in ${f.path}')
	}
	p.ple_prefix = prefix
	if ngram_size < 2 {
		return error('FITQ PLE: ngram_size ${ngram_size} is missing/invalid (must be >= 2); refusing hardcoded default')
	}
	if heads_per_ngram <= 0 {
		return error('FITQ PLE: heads_per_ngram ${heads_per_ngram} is missing/invalid (must be > 0); refusing hardcoded default')
	}
	if ple_embed_dim <= 0 {
		return error('FITQ PLE: ple_embed_dim ${ple_embed_dim} is missing/invalid (must be > 0); refusing hardcoded default')
	}
	num_heads := (ngram_size - 1) * heads_per_ngram
	if num_heads <= 0 {
		return error('FITQ PLE: computed num_heads ${num_heads} is invalid')
	}
	if ple_embed_dim % num_heads != 0 {
		return error('FITQ PLE: ple_embed_dim ${ple_embed_dim} is not divisible by num_heads ${num_heads}')
	}
	head_dim := ple_embed_dim / num_heads
	if head_dim <= 0 {
		return error('FITQ PLE: computed head_dim ${head_dim} is invalid')
	}
	p.ngram_size = ngram_size
	p.heads_per_ngram = heads_per_ngram
	p.num_heads = num_heads
	p.head_dim = head_dim
	p.eos_token_id = i64(eos_token_id)
	// file_path/data_offset are constructor-owned identity fields; FITQ-backed
	// tables address rows through fitq_rows/fitq_shard_offsets instead of the
	// file mmap/pread path, so no immutable-field assignment is needed here.
	p.fitq_backed = true

	off_name := if '${p.ple_prefix}.head_offsets' in f.tensors {
		'${p.ple_prefix}.head_offsets'
	} else if '${p.ple_prefix}.ngram_heads_offsets' in f.tensors {
		'${p.ple_prefix}.ngram_heads_offsets'
	} else {
		return error('FITQ PLE: missing ${p.ple_prefix}.head_offsets')
	}
	sz_name := if '${p.ple_prefix}.head_vocab_sizes' in f.tensors {
		'${p.ple_prefix}.head_vocab_sizes'
	} else if '${p.ple_prefix}.ngram_heads_vocab_sizes' in f.tensors {
		'${p.ple_prefix}.ngram_heads_vocab_sizes'
	} else {
		return error('FITQ PLE: missing ${p.ple_prefix}.head_vocab_sizes')
	}
	mul_name := '${p.ple_prefix}.layer_multipliers'
	if mul_name !in f.tensors {
		return error('FITQ PLE: missing ${mul_name}')
	}
	p.head_offsets = read_le_i64_array(ple_fitq_exact_bytes(f, off_name, ['I64'])!)
	p.head_vocab_sizes = read_le_i64_array(ple_fitq_exact_bytes(f, sz_name, ['I64'])!)
	p.layer_multipliers = read_le_i64_array(ple_fitq_exact_bytes(f, mul_name, ['I64'])!)
	if p.layer_multipliers.len < p.ngram_size {
		return error('FITQ PLE layer_multipliers len ${p.layer_multipliers.len} < ngram_size ${p.ngram_size}')
	}
	if p.head_offsets.len < p.num_heads || p.head_vocab_sizes.len < p.num_heads {
		return error('FITQ PLE head_offsets/head_vocab_sizes lengths ${p.head_offsets.len}/${p.head_vocab_sizes.len} < num_heads ${p.num_heads}')
	}
	if p.head_offsets.len != p.head_vocab_sizes.len {
		return error('FITQ PLE head_offsets len ${p.head_offsets.len} != head_vocab_sizes len ${p.head_vocab_sizes.len}')
	}
	bias_name := '${p.ple_prefix}.head_bias'
	if bias_name in f.tensors {
		p.head_bias_f16 = read_le_u16_array(ple_fitq_exact_bytes(f, bias_name, ['F16', 'U16'])!)
	}

	mut shards := []PleShardLoc{}
	mut rows_buf := []u8{}
	mut shard_offsets := []u64{}
	mut total := i64(0)
	mut idx := 0
	for {
		mut sname := ''
		for cand in ['${prefix}.shard_${idx}.trellis',
			'${prefix}.ngram_embedding.shard_${idx}.weight',
			'${prefix}.shard_${idx}.weight'] {
			if cand in f.tensors {
				sname = cand
				break
			}
		}
		if sname == '' {
			if idx == 0 {
				for cand in ['${prefix}.ngram_embedding.weight', '${prefix}.trellis'] {
					if cand in f.tensors {
						sname = cand
						break
					}
				}
			}
			if sname == '' {
				break
			}
		}
		info := fitq.fitq_tensor(f, sname) or { return error('FITQ PLE: tensor ${sname} missing') }
		if info.shape.len < 2 {
			return error('FITQ PLE: shard ${sname} must be 2D')
		}
		nr := info.shape[0]
		if nr <= 0 || info.shape[1] <= 0 {
			return error('FITQ PLE: shard ${sname} has non-positive shape ${info.shape}')
		}
		if info.shape[1] > i64(0x7fffffff) {
			return error('FITQ PLE: shard ${sname} row width ${info.shape[1]} exceeds INT_MAX')
		}
		rw := int(info.shape[1])
		if shards.len > 0 {
			if nr != shards[0].num_rows {
				return error('FITQ PLE: shard ${sname} has ${nr} rows, first shard has ${shards[0].num_rows}; uniform geometry required')
			}
			if rw != shards[0].row_words {
				return error('FITQ PLE: shard ${sname} row width ${rw} != first shard ${shards[0].row_words}; uniform geometry required')
			}
		}
		if i64(nr) > i64(0x7fffffff) / (i64(rw) * 2) {
			return error('FITQ PLE: shard ${sname} byte length overflows int')
		}
		mut row_data := []u8{}
		if info.kind == .exact {
			if info.dtype == 'BF16' {
				p.raw_bf16 = true
			} else if info.dtype == 'F16' {
				p.raw_f16 = true
			} else {
				return error('FITQ PLE: exact shard ${sname} has non-16-bit dtype ${info.dtype}')
			}
			row_data = fitq.fitq_read_part(f, sname, 'data')!
		} else if info.kind == .signs {
			return error('FITQ PLE: signs shard ${sname} has no 16-bit row representation')
		} else {
			p.raw_f16 = true
			bits := fitq.fitq_decode_tensor_f16_bits(f, sname)!
			row_data = []u8{len: bits.len * 2}
			for i, b in bits {
				row_data[i * 2] = u8(b & 0xff)
				row_data[i * 2 + 1] = u8(b >> 8)
			}
		}
		if p.raw_bf16 && p.raw_f16 {
			return error('FITQ PLE: shard ${sname} mixes BF16 and F16 shard dtypes')
		}
		if row_data.len != int(nr) * rw * 2 {
			return error('FITQ PLE: shard ${sname} byte length ${row_data.len} != ${nr} * ${rw} * 2')
		}
		if u64(rows_buf.len) > u64(0x7fffffff) - u64(row_data.len) {
			return error('FITQ PLE: concatenated shard rows exceed 2 GiB int limit')
		}
		shard_offsets << u64(rows_buf.len)
		rows_buf << row_data
		shards << PleShardLoc{
			name:      sname
			offset:    u64(rows_buf.len - row_data.len)
			length:    u64(row_data.len)
			num_rows:  nr
			row_words: rw
		}
		total += nr
		idx++
	}
	if shards.len == 0 {
		return error('FITQ PLE: no shard_N.weight/trellis tensors found under ${prefix}')
	}
	for h in 0 .. p.head_offsets.len {
		off := p.head_offsets[h]
		sz := p.head_vocab_sizes[h]
		if off < 0 || sz < 0 {
			return error('FITQ PLE: head ${h} has negative offset/size ${off}/${sz}')
		}
		if off > total || sz > total - off {
			return error('FITQ PLE: head ${h} range [${off}, ${off + sz}) exceeds total_rows ${total}')
		}
	}
	p.shards = shards
	p.fitq_rows = rows_buf
	p.fitq_shard_offsets = shard_offsets
	p.rows_per_shard = shards[0].num_rows
	p.total_rows = total
	p.row_words = shards[0].row_words
	p.row_bytes = p.row_words * 2
	if p.head_dim <= 0 {
		return error('FITQ PLE: invalid head_dim ${p.head_dim}')
	}
	p.trellis_k = (p.row_words - 1) * 16 / p.head_dim
	if p.trellis_k <= 0 {
		return error('FITQ PLE: invalid trellis_k ${p.trellis_k} for row_words ${p.row_words} head_dim ${p.head_dim}')
	}
	p.metadata_loaded = true
}
