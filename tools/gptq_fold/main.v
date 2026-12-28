module main

// Offline zero-g_idx static natural-group GPTQ act_order permutation and
// post-norm final-state fold helper CLI (A1-#49).
// Operates strictly on caller-supplied numeric JSON files; zero model downloads.
import x.json2
import math
import os

pub struct GptqFoldPlan {
pub:
	in_features  int
	group_size   int
	num_groups   int
	perm         []int
	inv_perm     []int
	group_scales []f64
}

pub struct GptqFoldInput {
pub:
	act_norms []f64
	weights   []f64
	gamma     []f64
}

pub struct GptqFoldOutput {
pub:
	num_groups     int
	perm           []int
	inv_perm       []int
	group_scales   []f64
	folded_weights []f64
}

pub fn build_static_natural_group_perm(act_norms []f64, group_size int) !GptqFoldPlan {
	if act_norms.len == 0 || group_size <= 0 || act_norms.len % group_size != 0 {
		return error('build_static_natural_group_perm: invalid shape (n=${act_norms.len}, group=${group_size})')
	}
	for i, v in act_norms {
		if math.is_nan(v) || math.is_inf(v, 0) || v < 0.0 {
			return error('build_static_natural_group_perm: invalid activation norm at ${i}: ${v}')
		}
	}
	n := act_norms.len
	num_groups := n / group_size
	mut perm := []int{len: n}
	mut inv_perm := []int{len: n}
	mut scales := []f64{len: num_groups}

	for g := 0; g < num_groups; g++ {
		base := g * group_size
		mut local_idx := []int{len: group_size}
		mut max_norm := f64(0.0)
		for j := 0; j < group_size; j++ {
			local_idx[j] = base + j
			if act_norms[base + j] > max_norm {
				max_norm = act_norms[base + j]
			}
		}
		scales[g] = max_norm
		for i := 1; i < group_size; i++ {
			key := local_idx[i]
			kv := act_norms[key]
			mut k := i - 1
			for k >= 0 && (act_norms[local_idx[k]] < kv
				|| (act_norms[local_idx[k]] == kv && local_idx[k] > key)) {
				local_idx[k + 1] = local_idx[k]
				k--
			}
			local_idx[k + 1] = key
		}
		for j := 0; j < group_size; j++ {
			perm[base + j] = local_idx[j]
			inv_perm[local_idx[j]] = base + j
		}
	}
	return GptqFoldPlan{
		in_features:  n
		group_size:   group_size
		num_groups:   num_groups
		perm:         perm
		inv_perm:     inv_perm
		group_scales: scales
	}
}

pub fn fold_post_norm_into_weights(w []f64, gamma []f64) ![]f64 {
	if w.len == 0 || w.len != gamma.len {
		return error('fold_post_norm_into_weights: mismatched lens (${w.len} vs ${gamma.len})')
	}
	mut out := []f64{len: w.len}
	for i := 0; i < w.len; i++ {
		if math.is_nan(w[i]) || math.is_inf(w[i], 0) || math.is_nan(gamma[i])
			|| math.is_inf(gamma[i], 0) {
			return error('fold_post_norm_into_weights: non-finite input at ${i}')
		}
		out[i] = w[i] * gamma[i]
	}
	return out
}

pub fn run_gptq_fold_file(in_path string, out_path string, group_size int) !GptqFoldOutput {
	raw := os.read_file(in_path)!
	inp := json2.decode[GptqFoldInput](raw)!
	plan := build_static_natural_group_perm(inp.act_norms, group_size)!
	folded := fold_post_norm_into_weights(inp.weights, inp.gamma)!
	out := GptqFoldOutput{
		num_groups:     plan.num_groups
		perm:           plan.perm
		inv_perm:       plan.inv_perm
		group_scales:   plan.group_scales
		folded_weights: folded
	}
	tmp := '${out_path}.tmp.${os.getpid()}'
	os.write_file(tmp, json2.encode(out))!
	os.mv(tmp, out_path) or {
		os.rm(tmp) or {
			eprintln('[es-gptq-fold] WARN: failed to remove ${tmp}: ${err}')
		}
		return error('run_gptq_fold_file: atomic rename failed: ${err}')
	}
	return out
}

fn main() {
	args := os.args[1..]
	if args.len == 0 || args[0] == '--help' || args[0] == '-h' {
		println('Usage: es-gptq-fold [--verify | --in <input.json> --out <output.json> --group-size <G>]')
		return
	}
	if args[0] == '--verify' {
		plan := build_static_natural_group_perm([f64(0.5), 2.0, 1.0, 3.0], 2) or {
			eprintln('[es-gptq-fold] ERROR: ${err}')
			exit(1)
		}
		folded := fold_post_norm_into_weights([f64(1.0), -2.0, 3.0, 4.0], [f64(0.5), 1.5, 2.0, -1.0]) or {
			eprintln('[es-gptq-fold] ERROR: ${err}')
			exit(1)
		}
		println('GPTQ_FOLD_OK groups=${plan.num_groups} perm=${plan.perm} folded=${folded}')
		return
	}
	mut in_path := ''
	mut out_path := ''
	mut group_size := 0
	mut i := 0
	for i < args.len {
		match args[i] {
			'--in' {
				if i + 1 >= args.len {
					eprintln('[es-gptq-fold] ERROR: --in requires a path')
					exit(2)
				}
				in_path = args[i + 1]
				i += 2
			}
			'--out' {
				if i + 1 >= args.len {
					eprintln('[es-gptq-fold] ERROR: --out requires a path')
					exit(2)
				}
				out_path = args[i + 1]
				i += 2
			}
			'--group-size' {
				if i + 1 >= args.len {
					eprintln('[es-gptq-fold] ERROR: --group-size requires an integer')
					exit(2)
				}
				group_size = args[i + 1].int()
				i += 2
			}
			else {
				eprintln('[es-gptq-fold] ERROR: unknown argument: ${args[i]}')
				exit(2)
			}
		}
	}
	if in_path.len == 0 || out_path.len == 0 || group_size <= 0 {
		eprintln('[es-gptq-fold] ERROR: --in, --out, and positive --group-size are required')
		exit(2)
	}
	out := run_gptq_fold_file(in_path, out_path, group_size) or {
		eprintln('[es-gptq-fold] ERROR: ${err}')
		exit(1)
	}
	println('GPTQ_FOLD_FILE_OK groups=${out.num_groups} out=${out_path}')
}
