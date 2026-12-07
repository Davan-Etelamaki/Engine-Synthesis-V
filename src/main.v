module main

import config
import planner
import server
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
			println('[engine-synthesis] conformance harness scaffolded (see tests/conformance/README.md)')
		}
		else {
			server.start_server(mut store) or {
				eprintln('[engine-synthesis] server error: ${err}')
				exit(1)
			}
		}
	}
}
