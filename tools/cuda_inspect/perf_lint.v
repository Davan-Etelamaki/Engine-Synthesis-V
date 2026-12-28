// Comment/string-aware static CUDA performance lint scanner for
// es-cuda-inspect: detects null-stream launches/copies, unchecked
// cudaGraphLaunch calls, silent graphs_enabled_=false disables without
// telemetry/logging, and cublasLtMatmulAlgoGetHeuristic usage.
module main

import os
import strings

struct PerfLintFinding {
	file     string
	line     int
	code     string
	severity string
	detail   string
}

fn strip_c_comments_and_strings_keep_lines(src string) string {
	mut sb := strings.new_builder(src.len)
	mut i := 0
	mut in_line_comment := false
	mut in_block_comment := false
	mut in_str := false
	mut in_chr := false
	for i < src.len {
		c := src[i]
		nxt := if i + 1 < src.len { src[i + 1] } else { u8(0) }
		if in_line_comment {
			if c == `\n` {
				in_line_comment = false
				sb.write_u8(`\n`)
			}
			i++
			continue
		}
		if in_block_comment {
			if c == `*` && nxt == `/` {
				in_block_comment = false
				i += 2
				sb.write_u8(` `)
				continue
			}
			if c == `\n` {
				sb.write_u8(`\n`)
			}
			i++
			continue
		}
		if in_str {
			if c == `\\` && i + 1 < src.len {
				if nxt == `\n` {
					sb.write_u8(`\n`)
				}
				i += 2
				continue
			}
			if c == `"` {
				in_str = false
				sb.write_u8(`"`)
			} else if c == `\n` {
				sb.write_u8(`\n`)
			}
			i++
			continue
		}
		if in_chr {
			if c == `\\` && i + 1 < src.len {
				i += 2
				continue
			}
			if c == `'` {
				in_chr = false
				sb.write_u8(`'`)
			}
			i++
			continue
		}
		if c == `/` && nxt == `/` {
			in_line_comment = true
			i += 2
			continue
		}
		if c == `/` && nxt == `*` {
			in_block_comment = true
			i += 2
			continue
		}
		if c == `"` {
			in_str = true
			sb.write_u8(`"`)
			i++
			continue
		}
		if c == `'` {
			in_chr = true
			sb.write_u8(`'`)
			i++
			continue
		}
		sb.write_u8(c)
		i++
	}
	return sb.str()
}

fn split_top_level_args(arg_str string) []string {
	mut args := []string{}
	mut depth := 0
	mut start := 0
	for i := 0; i < arg_str.len; i++ {
		c := arg_str[i]
		if c == `(` || c == `[` || c == `{` {
			depth++
		} else if c == `)` || c == `]` || c == `}` {
			if depth > 0 {
				depth--
			}
		} else if c == `,` && depth == 0 {
			args << arg_str[start..i].trim_space()
			start = i + 1
		}
	}
	tail := arg_str[start..].trim_space()
	if tail.len > 0 || args.len > 0 {
		args << tail
	}
	return args
}

fn extract_balanced_paren_arg(line string, call_token string) ?(int, string) {
	pos := line.index(call_token) or { return none }
	open_pos := pos + call_token.len - 1
	mut depth := 0
	for i := open_pos; i < line.len; i++ {
		if line[i] == `(` {
			depth++
		} else if line[i] == `)` {
			depth--
			if depth == 0 {
				return pos, line[open_pos + 1..i]
			}
		}
	}
	return none
}

fn is_null_stream_expr(raw string) bool {
	s := raw.trim_space()
	return s == '0' || s == 'NULL' || s == 'nullptr' || s == '(cudaStream_t)0'
		|| s == 'static_cast<cudaStream_t>(0)'
}

fn is_graph_launch_checked(line string, pos int) bool {
	prefix := line[..pos].trim_space()
	if prefix.len == 0 {
		return false
	}
	if prefix.ends_with('=') || prefix.ends_with('return') || prefix.ends_with('!')
		|| prefix.ends_with('(') || prefix.ends_with('?') || prefix.ends_with(':') {
		return true
	}
	return prefix.contains('CHECK(') || prefix.contains('if (') || prefix.contains('if(')
}

fn scan_cuda_perf_lint_source(file_path string, src string) []PerfLintFinding {
	cleaned := strip_c_comments_and_strings_keep_lines(src)
	lines := cleaned.split_into_lines()
	mut findings := []PerfLintFinding{}

	for idx, line in lines {
		ln := idx + 1
		// 1. Null-stream kernel launches: <<<grid, block, smem, 0>>>
		if start_k := line.index('<<<') {
			if end_k := line.index_after('>>>', start_k + 3) {
				cfg_args := split_top_level_args(line[start_k + 3..end_k])
				if cfg_args.len >= 4 && is_null_stream_expr(cfg_args[3]) {
					findings << PerfLintFinding{
						file:     file_path
						line:     ln
						code:     'PERF_LINT_NULL_STREAM'
						severity: 'WARN'
						detail:   'kernel launch uses null/default stream (${cfg_args[3]})'
					}
				}
			}
		}
		// Null-stream async runtime API calls.
		for spec_call, spec_idx in {
			'cudaMemcpyAsync(':     4
			'cudaMemsetAsync(':     3
			'cudaStreamWaitEvent(': 0
		} {
			if _, args_raw := extract_balanced_paren_arg(line, spec_call) {
				args := split_top_level_args(args_raw)
				if args.len > spec_idx && is_null_stream_expr(args[spec_idx]) {
					findings << PerfLintFinding{
						file:     file_path
						line:     ln
						code:     'PERF_LINT_NULL_STREAM'
						severity: 'WARN'
						detail:   '${spec_call} passes null/default stream (${args[spec_idx]})'
					}
				}
			}
		}
		// 2. Unchecked cudaGraphLaunch return value.
		if pos, _ := extract_balanced_paren_arg(line, 'cudaGraphLaunch(') {
			if !is_graph_launch_checked(line, pos) {
				findings << PerfLintFinding{
					file:     file_path
					line:     ln
					code:     'PERF_LINT_UNCHECKED_GRAPH_LAUNCH'
					severity: 'ERROR'
					detail:   'cudaGraphLaunch return status is unchecked'
				}
			}
		}
		// 3. Silent graphs_enabled_ = false / graphs_enabled = false without telemetry/log.
		if line.contains('graphs_enabled_ = false') || line.contains('graphs_enabled_=false')
			|| line.contains('graphs_enabled = false') || line.contains('graphs_enabled=false') {
			lo := if idx >= 4 { idx - 4 } else { 0 }
			hi := if idx + 4 < lines.len { idx + 4 } else { lines.len - 1 }
			mut has_telem := false
			for j := lo; j <= hi; j++ {
				ctx := lines[j].to_lower()
				if ctx.contains('log') || ctx.contains('warn') || ctx.contains('err')
					|| ctx.contains('fprintf') || ctx.contains('telemetry')
					|| ctx.contains('alarm') || ctx.contains('metric')
					|| ctx.contains('counter') || ctx.contains('fallback') {
					has_telem = true
					break
				}
			}
			if !has_telem {
				findings << PerfLintFinding{
					file:     file_path
					line:     ln
					code:     'PERF_LINT_SILENT_GRAPH_DISABLE'
					severity: 'ERROR'
					detail:   'graphs_enabled disabled without nearby telemetry/log/error emission'
				}
			}
		}
		// 4. cublasLtMatmulAlgoGetHeuristic advisory warning.
		if line.contains('cublasLtMatmulAlgoGetHeuristic(') {
			findings << PerfLintFinding{
				file:     file_path
				line:     ln
				code:     'PERF_LINT_CUBLASLT_HEURISTIC'
				severity: 'WARN'
				detail:   'cublasLtMatmulAlgoGetHeuristic used; cache/benchmark selected algo explicitly'
			}
		}
	}
	return findings
}

fn run_perf_lint_paths(paths []string) int {
	if paths.len == 0 {
		eprintln('FATAL: --perf-lint requires at least one file or directory')
		return 2
	}
	mut files := []string{}
	for p in paths {
		if os.is_file(p) {
			files << p
		} else if os.is_dir(p) {
			os.walk(p, fn [mut files] (fp string) {
				if fp.ends_with('.cu') || fp.ends_with('.cuh') || fp.ends_with('.c') || fp.ends_with('.h') {
					files << fp
				}
			})
		} else {
			eprintln('FATAL: perf-lint path not found: ${p}')
			return 2
		}
	}
	files.sort()
	mut err_count := 0
	mut warn_count := 0
	for fp in files {
		raw := os.read_file(fp) or {
			eprintln('FAIL [perf-lint]: cannot read ${fp}: ${err}')
			return 1
		}
		for f in scan_cuda_perf_lint_source(fp, raw) {
			println('[${f.severity}] ${f.code} ${f.file}:${f.line}: ${f.detail}')
			if f.severity == 'ERROR' {
				err_count++
			} else {
				warn_count++
			}
		}
	}
	println('perf_lint: files=${files.len} errors=${err_count} warnings=${warn_count}')
	return if err_count > 0 { 1 } else { 0 }
}
