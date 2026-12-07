module main

import config
import planner
import server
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
			if !all_ok {
				exit(1)
			}
		}
		else {
			server.start_server(mut store) or {
				eprintln('[engine-synthesis] server error: ${err}')
				exit(1)
			}
		}
	}
}
