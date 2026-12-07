module main

import config
import draft
import kv
import loader
import model
import planner
import server
import tokenizer
import truth
import os

fn main() {
	args := os.args[1..]
	mut cfg := config.RuntimeConfig{}
	mut mode := 'serve'

	for i := 0; i < args.len; i++ {
		match args[i] {
			'--plan' {
				mode = 'plan'
			}
			'--inspect' {
				mode = 'inspect'
			}
			'--trace-layers' {
				mode = 'trace_layers'
			}
			'--conformance' {
				mode = 'conformance'
			}
			'--serve' {
				mode = 'serve'
			}
			'--model-dir' {
				if i + 1 < args.len {
					i++
					cfg.model_dir = args[i]
				}
			}
			'--port' {
				if i + 1 < args.len {
					i++
					cfg.port = args[i].int()
				}
			}
			else {}
		}
	}

	mut store := config.new_config_store(cfg)
	match mode {
		'plan' {
			rep := planner.compute_plan(store.snapshot(), 95.6, 1792.0)
			planner.print_plan(rep, store.snapshot())
		}
		'trace_layers' {
			if cfg.model_dir.len == 0 {
				eprintln('[engine-synthesis] --trace-layers requires --model-dir <path>')
				exit(2)
			}
			m := loader.load_model_manifest(cfg.model_dir) or {
				eprintln('[engine-synthesis] manifest error: ${err}')
				exit(1)
			}
			q := model.build_qwen4_exp(store.snapshot(), m, 95.6) or {
				eprintln('[engine-synthesis] model build error: ${err}')
				exit(1)
			}
			q.trace_layers()
		}
		'inspect' {
			if cfg.model_dir.len == 0 {
				eprintln('[engine-synthesis] --inspect requires --model-dir <path>')
				exit(2)
			}
			m := loader.load_model_manifest(cfg.model_dir) or {
				eprintln('[engine-synthesis] inspect error: ${err}')
				exit(1)
			}
			mut total_tensors := 0
			mut ple_off := u64(0)
			for s in m.shards {
				total_tensors += s.tensors.len
				if s.path == m.ple_path {
					ple_off = s.data_offset
				}
			}
			total_gib := f64(m.total_bytes) / f64(u64(1) << 30)
			println('[inspect] arch=${m.cfg.arch} type=${m.cfg.model_type} layers=${m.cfg.num_hidden_layers} kv_heads=${m.cfg.num_key_value_heads} head_dim=${m.cfg.head_dim} max_pos=${m.cfg.max_position_embeddings}')
			println('[inspect] shards=${m.shards.len} tensors=${total_tensors} total=${total_gib:.2f} GiB')
			if m.ple_path.len > 0 {
				mut ple := loader.new_ple_table(m.ple_path, ple_off, cfg.ple_hot_rows, cfg.ple_markov_pref)
				row := ple.read_row_bytes(0, 64) or {
					eprintln('[engine-synthesis] ple pread error: ${err}')
					exit(1)
				}
				ple.close()
				println('[inspect] ple=${os.file_name(m.ple_path)} data_offset=${ple_off} pread_64B_ok=${row.len == 64} reads=${ple.disk_reads}')
			}
			// Exercise real POSIX mmap store persistence on /tmp
			mmap_tmp := '/tmp/es_inspect_store.mmap'
			mut ms := draft.open_mmap_file(mmap_tmp, 1024) or {
				eprintln('[engine-synthesis] mmap error: ${err}')
				exit(1)
			}
			ms.insert(0xdeadbeef, 4242)
			got := ms.lookup(0xdeadbeef) or { u32(0) }
			ms.close()
			os.rm(mmap_tmp) or {}
			println('[inspect] posix_mmap_roundtrip=${got == 4242}')
		}
		'conformance' {
			vec_dir := os.join_path(os.dir(os.executable()), '..', 'tests', 'conformance')
			fallback_dir := 'tests/conformance'
			dir := if os.is_dir(fallback_dir) { fallback_dir } else { vec_dir }
			results := truth.run_all_conformance(dir) or {
				eprintln('[engine-synthesis] conformance error: ${err}')
				exit(1)
			}
			mut all_ok := true
			for r in results {
				status := if r.passed { 'PASS' } else { 'FAIL' }
				println('[conformance] ${status} ${r.vector_name} (max_err=${r.max_abs_err}, ${r.detail})')
				if !r.passed {
					all_ok = false
				}
			}
			if cfg.model_dir.len > 0 {
				tok_path := os.join_path(cfg.model_dir, 'tokenizer.json')
				if os.is_file(tok_path) {
					tok := tokenizer.load_bpe_tokenizer(tok_path) or {
						eprintln('[engine-synthesis] tokenizer error: ${err}')
						exit(1)
					}
					sample := '<|im_start|>user\nhi<|im_end|>'
					ids := tok.encode(sample)
					dec := tok.decode(ids)
					println('[conformance] PASS tokenizer_bpe (vocab=${tok.vocab.len}, merges=${tok.merges.len}, roundtrip=${dec == sample})')
					if dec != sample {
						exit(1)
					}
				}
			}
			if !all_ok {
				exit(1)
			}
		}
		else {
			mut pt := kv.new_page_table(1024, store.snapshot().page_size, store.snapshot().sealkv_enabled, store.snapshot().xpool_reclaim)
			server.start_server(mut store, mut pt) or {
				eprintln('[engine-synthesis] server error: ${err}')
				exit(1)
			}
		}
	}
}
