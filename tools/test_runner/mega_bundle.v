// Scope: Isolated symlink-farm cross-package mega-bundler for es_test_runner.
// Packs conflict-free *_test.v files across tier-grouped packages into minimal
// temporary compile units inside a per-job symlink farm (zero writes to repo
// src/), preserving private module access, @FILE fixtures, and env isolation.
module main

import crypto.sha256
import os
import strings
import time

struct TestFnDecl {
	name           string
	returns_result bool
}

struct MegaEmittedFile {
	filename string
	content  string
}

struct MegaBundleSpec {
	label      string
	pkg_shards []GpuBundleSpec
	all_files  []string
	excl_gpu   bool
	est_ms     i64
}

// mega_tier_for_pkg isolates each package into its own bundle across ccov,
// cpu, and gpu modes so editing one subsystem never busts or recompiles
// unrelated packages in a giant cross-package monolith.
fn mega_tier_for_pkg(mode string, pkg string) string {
	_ = mode
	return pkg
}

// mega_tier_for_unit partitions src/integration into subsystem-isolated tiers and
// separates pure own-package tests from tests importing external local src/* modules
// so cross-package edits (e.g. draft.*) never bust pure leaf tests (e.g. src/contracts).
fn mega_tier_for_unit(mode string, unit &GpuBundleUnit, local_src_mods map[string]bool) string {
	if mode == 'cpu' && unit.pkg == 'src/integration' {
		mut has_server := false
		mut has_diff := false
		mut has_model := false
		mut has_kv_io := false
		for _, mod_path in unit.import_path_by_alias {
			if mod_path == 'server' || mod_path.starts_with('server.') {
				has_server = true
			} else if mod_path == 'diffusion' || mod_path.starts_with('diffusion.')
				|| mod_path == 'multimodal' {
				has_diff = true
			} else if mod_path == 'model' || mod_path.starts_with('model.')
				|| mod_path == 'scheduler' || mod_path.starts_with('scheduler.')
				|| mod_path == 'planner' {
				has_model = true
			} else if mod_path == 'kv' || mod_path.starts_with('kv.') || mod_path == 'storage'
				|| mod_path.starts_with('storage.') || mod_path == 'loader'
				|| mod_path.starts_with('loader.') || mod_path == 'weight_reader' {
				has_kv_io = true
			}
		}
		if has_server {
			return 'src/integration:server'
		}
		if has_diff {
			return 'src/integration:diff'
		}
		if has_model {
			return 'src/integration:model'
		}
		if has_kv_io {
			return 'src/integration:kv_io'
		}
		return 'src/integration:leaf'
	}
	if mode == 'cpu' && unit.pkg != 'src' && local_src_mods.len > 0 {
		for _, mod_path in unit.import_path_by_alias {
			top := mod_path.all_before('.')
			if local_src_mods[top] {
				return '${unit.pkg}:ext'
			}
		}
	}
	return mega_tier_for_pkg(mode, unit.pkg)
}

// legacy_mega_tier_for_pkg reproduces the pre-upgrade coarse tier grouping
// strictly for zero-bust pass-receipt promotion from existing .ok receipts.
fn legacy_mega_tier_for_pkg(mode string, pkg string) string {
	if mode == 'ccov' {
		return pkg
	}
	if mode == 'gpu' {
		if pkg == 'src/cuda' || pkg == 'src/loader' || pkg.starts_with('src/loader/')
			|| pkg == 'src/config' {
			return 'gpu_leaf'
		}
		if pkg == 'src/model' || pkg.starts_with('src/model/')
			|| pkg == 'src/diffusion' || pkg.starts_with('src/diffusion/')
			|| pkg == 'src/multimodal' || pkg == 'src/integration'
			|| pkg == 'src/integration/truth' {
			return 'gpu_modeldiff'
		}
		return 'gpu_leaf'
	}
	if pkg == 'src' {
		return 'root'
	}
	if pkg == 'src/integration' {
		return 'integration'
	}
	if pkg == 'src/server' || pkg.starts_with('src/server/')
		|| pkg == 'src/integration/truth' {
		return 'server'
	}
	if pkg == 'src/model' || pkg.starts_with('src/model/') || pkg == 'src/kv'
		|| pkg.starts_with('src/kv/') || pkg == 'src/scheduler'
		|| pkg.starts_with('src/scheduler/') || pkg == 'src/planner' {
		return 'model'
	}
	if pkg == 'src/diffusion' || pkg.starts_with('src/diffusion/') || pkg == 'src/multimodal' {
		return 'diff'
	}
	if pkg == 'src/loader' || pkg.starts_with('src/loader/') || pkg == 'src/storage'
		|| pkg == 'src/weight_reader' || pkg == 'src/config' || pkg == 'src/sys' {
		return 'leaf_io'
	}
	if pkg == 'src/tokenizer' || pkg == 'src/cognition' || pkg.starts_with('src/cognition/')
		|| pkg == 'src/draft' || pkg.starts_with('src/draft/') || pkg == 'src/audio' {
		return 'leaf_tok'
	}
	return 'leaf_ops'
}

fn pack_unit_shards(units_in []GpuBundleUnit, target_shards int, multi_file bool, max_units_per_shard int) [][]GpuBundleUnit {
	units := units_in.clone()
	if units.len <= 1 {
		return if units.len == 0 { [][]GpuBundleUnit{} } else { [units] }
	}
	mut deg := []int{len: units.len}
	for i := 0; i < units.len; i++ {
		for j := i + 1; j < units.len; j++ {
			has_conflict := if multi_file {
				mega_units_conflict(&units[i], &units[j])
			} else {
				gpu_units_conflict(&units[i], &units[j])
			}
			if has_conflict {
				deg[i]++
				deg[j]++
			}
		}
	}
	mut order := []int{len: units.len, init: index}
	order.sort_with_compare(fn [units, deg] (a &int, b &int) int {
		ai := *a
		bi := *b
		if deg[ai] != deg[bi] {
			return if deg[ai] > deg[bi] { -1 } else { 1 }
		}
		if units[ai].est_ms != units[bi].est_ms {
			return if units[ai].est_ms > units[bi].est_ms { -1 } else { 1 }
		}
		if units[ai].rel < units[bi].rel {
			return -1
		}
		if units[ai].rel > units[bi].rel {
			return 1
		}
		return 0
	})
	mut sorted_units := []GpuBundleUnit{cap: units.len}
	for idx in order {
		sorted_units << units[idx]
	}
	tshards := if target_shards < 1 { 1 } else { target_shards }
	mut shards := []ShardAccum{len: tshards}
	for u in sorted_units {
		mut best_idx := -1
		for si := 0; si < shards.len; si++ {
			sh_conflict := if multi_file {
				shards[si].conflicts_with_mega(&u)
			} else {
				shards[si].conflicts_with(&u)
			}
			if sh_conflict {
				continue
			}
			if best_idx < 0 || shards[si].est_ms < shards[best_idx].est_ms
				|| (shards[si].est_ms == shards[best_idx].est_ms
					&& shards[si].units.len < shards[best_idx].units.len) {
				best_idx = si
			}
		}
		if best_idx < 0 {
			shards << ShardAccum{}
			best_idx = shards.len - 1
		}
		shards[best_idx].add(u)
	}
	mut out := [][]GpuBundleUnit{}
	for sh in shards {
		if sh.units.len == 0 {
			continue
		}
		if max_units_per_shard > 0 && sh.units.len > max_units_per_shard {
			parts := (sh.units.len + max_units_per_shard - 1) / max_units_per_shard
			mut subs := [][]GpuBundleUnit{len: parts}
			mut sub_ms := []i64{len: parts}
			mut by_ms := sh.units.clone()
			by_ms.sort_with_compare(fn (a &GpuBundleUnit, b &GpuBundleUnit) int {
				if a.est_ms != b.est_ms {
					return if a.est_ms > b.est_ms { -1 } else { 1 }
				}
				if a.rel < b.rel {
					return -1
				}
				if a.rel > b.rel {
					return 1
				}
				return 0
			})
			for u in by_ms {
				mut bi := -1
				for pi := 0; pi < parts; pi++ {
					if subs[pi].len >= max_units_per_shard {
						continue
					}
					if bi < 0 || sub_ms[pi] < sub_ms[bi]
						|| (sub_ms[pi] == sub_ms[bi] && subs[pi].len < subs[bi].len) {
						bi = pi
					}
				}
				if bi < 0 {
					bi = 0
				}
				subs[bi] << u
				sub_ms[bi] += u.est_ms
			}
			for sub in subs {
				if sub.len > 0 {
					out << sub
				}
			}
		} else {
			out << sh.units
		}
	}
	return out
}

fn make_pkg_shard_spec(pkg string, mod_name string, excl bool, units []GpuBundleUnit, mode string, layer int) GpuBundleSpec {
	mut files := []string{cap: units.len}
	mut est := i64(0)
	for u in units {
		files << u.rel
		est += u.est_ms
	}
	files.sort()
	tag := if mode == 'gpu' {
		if excl { 'excl' } else { 'par' }
	} else {
		mode
	}
	return GpuBundleSpec{
		label:    '${pkg}:${tag}:l${layer}(${files.len})'
		pkg:      pkg
		mod_name: mod_name
		excl_gpu: excl
		files:    files
		est_ms:   est
	}
}

fn finalize_mega_layer(mode string, tier string, layer int, excl bool, shards []GpuBundleSpec) MegaBundleSpec {
	mut sorted_shards := shards.clone()
	sorted_shards.sort_with_compare(fn (a &GpuBundleSpec, b &GpuBundleSpec) int {
		if a.pkg < b.pkg {
			return -1
		}
		if a.pkg > b.pkg {
			return 1
		}
		if a.mod_name < b.mod_name {
			return -1
		}
		if a.mod_name > b.mod_name {
			return 1
		}
		return if a.label < b.label { -1 } else if a.label > b.label { 1 } else { 0 }
	})
	mut all_files := []string{}
	mut est := i64(0)
	for sh in sorted_shards {
		for f in sh.files {
			all_files << f
		}
		est += sh.est_ms
	}
	all_files.sort()
	if all_files.len == 1 && mode != 'ccov' {
		return MegaBundleSpec{
			label:      all_files[0]
			pkg_shards: []GpuBundleSpec{}
			all_files:  all_files
			excl_gpu:   excl
			est_ms:     est
		}
	}
	excl_tag := if mode == 'gpu' && excl { ':excl' } else { '' }
	return MegaBundleSpec{
		label:      'mega:${mode}:${tier}${excl_tag}:l${layer}(${all_files.len})'
		pkg_shards: sorted_shards
		all_files:  all_files
		excl_gpu:   excl
		est_ms:     est
	}
}

fn find_matching_rparen(s string, open_idx int) int {
	mut depth := 0
	for i := open_idx; i < s.len; i++ {
		if s[i] == `(` {
			depth++
		} else if s[i] == `)` {
			depth--
			if depth == 0 {
				return i
			}
		}
	}
	return -1
}

// has_option_test_prop_src returns true only when a top-level fn test_*
// declaration returns an Option (?) or contains unquoted, uncommented )?
// option propagation inside its own body (so upgrade_test_fns_to_result
// cannot safely rewrite it to return Result !).
fn has_option_test_prop_src(content string) bool {
	mut depth := 0
	mut bc := 0
	mut quote := u8(0)
	mut raw_quote := false
	mut interp_quotes := []u8{}
	mut interp_raw := []bool{}
	mut interp_depths := []int{}
	mut in_test_fn := false
	mut seen_test_body := false
	mut last_code_ch := u8(0)
	for line in content.split_into_lines() {
		mut start_col := 0
		if depth == 0 && bc == 0 && quote == 0 && interp_depths.len == 0 {
			trimmed := line.trim_space()
			if trimmed.starts_with('fn ') || trimmed.starts_with('pub fn ') {
				mut pos := if trimmed.starts_with('pub fn ') { 7 } else { 3 }
				pos = skip_ws(trimmed, pos)
				if pos < trimmed.len && trimmed[pos] != `(` {
					fname := read_ident(trimmed, pos)
					if fname.starts_with('test_') {
						p := skip_ws(trimmed, pos + fname.len)
						if p < trimmed.len && trimmed[p] == `(` {
							rp := find_matching_rparen(trimmed, p)
							if rp > p {
								mut after := trimmed[rp + 1..].trim_space()
								for after.starts_with('/*') {
									mut abc := 1
									mut ai := 2
									for ai < after.len && abc > 0 {
										if after[ai] == `/` && ai + 1 < after.len
											&& after[ai + 1] == `*` {
											abc++
											ai += 2
											continue
										}
										if after[ai] == `*` && ai + 1 < after.len
											&& after[ai + 1] == `/` {
											abc--
											ai += 2
											continue
										}
										ai++
									}
									if abc > 0 {
										break
									}
									after = after[ai..].trim_space()
								}
								if after.starts_with('?') {
									return true
								}
								in_test_fn = true
								seen_test_body = false
								last_code_ch = 0
								if open_idx := line.index_after('(', (line.index(fname) or { 0 }) + fname.len) {
									orig_rp := find_matching_rparen(line, open_idx)
									if orig_rp > open_idx {
										start_col = orig_rp + 1
									}
								}
							}
						}
					}
				}
			}
		}
		n := line.len
		mut i := start_col
		for i < n {
			c := line[i]
			if quote != 0 {
				if !raw_quote && c == `\\` && i + 1 < n {
					i += 2
					continue
				}
				if !raw_quote && quote != `\`` && c == `$` && i + 1 < n && line[i + 1] == `{` {
					interp_quotes << quote
					interp_raw << raw_quote
					interp_depths << 0
					quote = 0
					raw_quote = false
					last_code_ch = 0
					i += 2
					continue
				}
				if c == quote {
					quote = 0
					raw_quote = false
				}
				i++
				continue
			}
			if bc > 0 {
				if c == `/` && i + 1 < n && line[i + 1] == `*` {
					bc++
					i += 2
					continue
				}
				if c == `*` && i + 1 < n && line[i + 1] == `/` {
					bc--
					i += 2
					continue
				}
				i++
				continue
			}
			if c == `/` && i + 1 < n && line[i + 1] == `/` {
				break
			}
			if c == `/` && i + 1 < n && line[i + 1] == `*` {
				bc++
				i += 2
				continue
			}
			if c == `'` || c == `"` || c == `\`` {
				raw_quote = (c == `'` || c == `"`) && i > 0 && line[i - 1] == `r`
					&& (i == 1 || !is_ident_char(line[i - 2]))
				quote = c
				last_code_ch = 0
				i++
				continue
			}
			if c == `{` {
				if interp_depths.len > 0 {
					interp_depths[interp_depths.len - 1]++
				} else {
					depth++
					if in_test_fn {
						seen_test_body = true
					}
				}
				last_code_ch = c
				i++
				continue
			}
			if c == `}` {
				if interp_depths.len > 0 {
					top := interp_depths.len - 1
					if interp_depths[top] == 0 {
						quote = interp_quotes.pop()
						raw_quote = interp_raw.pop()
						_ = interp_depths.pop()
						last_code_ch = 0
						i++
						continue
					}
					interp_depths[top]--
				} else if depth > 0 {
					depth--
					if in_test_fn && seen_test_body && depth == 0 {
						in_test_fn = false
						seen_test_body = false
					}
				}
				last_code_ch = c
				i++
				continue
			}
			if in_test_fn && c == `?` && last_code_ch == `)` {
				return true
			}
			if c != ` ` && c != `\t` && c != `\r` {
				last_code_ch = c
			}
			i++
		}
	}
	return false
}

fn has_option_test_prop(repo string, rel string) bool {
	content := os.read_file(os.join_path(repo, rel)) or { return false }
	return has_option_test_prop_src(content)
}

fn is_transient_bundle_file(rel string) bool {
	base := os.base(rel)
	if base.starts_with('_es_mega_') && (base.ends_with('_tests.v')
		|| base.ends_with('_dispatch.v') || base.ends_with('_test.v')) {
		return true
	}
	return base.ends_with('_test.v') && (base.starts_with('_es_bundle_')
		|| base.starts_with('_es_vcov_bundle_') || base.starts_with('_es_gpu_bundle_'))
}

fn plan_mega_bundles(repo string, test_files []string, mode string, excl_map map[string]bool, timings map[string]TimingRecord) []MegaBundleSpec {
	return plan_mega_bundles_impl(repo, test_files, mode, excl_map, timings, false)
}

fn plan_legacy_mega_bundles(repo string, test_files []string, mode string, excl_map map[string]bool, timings map[string]TimingRecord) []MegaBundleSpec {
	return plan_mega_bundles_impl(repo, test_files, mode, excl_map, timings, true)
}

fn plan_mega_bundles_impl(repo string, test_files []string, mode string, excl_map map[string]bool, timings map[string]TimingRecord, use_legacy_tiers bool) []MegaBundleSpec {
	mut standalone := []MegaBundleSpec{}
	mut local_src_mods := map[string]bool{}
	if !use_legacy_tiers && mode == 'cpu' {
		src_root := os.join_path(repo, 'src')
		for name in (os.ls(src_root) or { []string{} }) {
			if !name.starts_with('.') && os.is_dir(os.join_path(src_root, name)) {
				local_src_mods[name] = true
			}
		}
	}
	// Key: tier|excl|pkg|mod
	mut tier_pkgs := map[string]map[string][]GpuBundleUnit{}

	for rel in test_files {
		if is_transient_bundle_file(rel) {
			continue
		}
		excl := if mode == 'gpu' { excl_map[rel] or { false } } else { false }
		tkey := '${mode}:${rel}'
		raw_est := if rec := timings[tkey] { rec.run_ms } else { i64(600) }
		est_ms := if raw_est > 225 { raw_est - 200 } else { i64(25) }
		if !rel.starts_with('src/') || rel.ends_with('_gpu_integration_test.v')
			|| rel == 'src/cuda/ffi_nemochonk_moe_mxfp4_gpu_test.v'
			|| (mode == 'gpu' && os.dir(rel) == 'src')
			|| has_option_test_prop(repo, rel) {
			standalone << MegaBundleSpec{
				label:      rel
				pkg_shards: []GpuBundleSpec{}
				all_files:  [rel]
				excl_gpu:   excl
				est_ms:     est_ms
			}
			continue
		}
		unit, _ := parse_gpu_bundle_unit(repo, rel, excl, est_ms, false) or {
			standalone << MegaBundleSpec{
				label:      rel
				pkg_shards: []GpuBundleSpec{}
				all_files:  [rel]
				excl_gpu:   excl
				est_ms:     est_ms
			}
			continue
		}
		if !unit.bundleable {
			standalone << MegaBundleSpec{
				label:      rel
				pkg_shards: []GpuBundleSpec{}
				all_files:  [rel]
				excl_gpu:   excl
				est_ms:     est_ms
			}
			continue
		}
		tier := if use_legacy_tiers {
			legacy_mega_tier_for_pkg(mode, unit.pkg)
		} else {
			mega_tier_for_unit(mode, &unit, local_src_mods)
		}
		tgroup := '${tier}|${if excl { 'excl' } else { 'par' }}'
		pkey := '${unit.pkg}|${unit.mod_name}'
		if tgroup !in tier_pkgs {
			tier_pkgs[tgroup] = map[string][]GpuBundleUnit{}
		}
		mut pmap := tier_pkgs[tgroup].clone()
		pmap[pkey] << unit
		tier_pkgs[tgroup] = pmap.clone()
	}

	mut specs := []MegaBundleSpec{cap: standalone.len + 16}
	for s in standalone {
		specs << s
	}

	mut tgroups := tier_pkgs.keys()
	tgroups.sort()
	for tg in tgroups {
		parts := tg.split('|')
		tier := parts[0]
		excl := parts[1] == 'excl'
		pmap := tier_pkgs[tg]
		mut pkeys := pmap.keys()
		pkeys.sort()

		mut layers := [][]GpuBundleSpec{}
		if use_legacy_tiers && mode == 'cpu' && tier == 'server' {
			// Pack src/server (and src/server/*) into 1 shard first, then attach src/integration/truth.
			mut ordered := []string{}
			mut rest := []string{}
			for pk in pkeys {
				if pk.starts_with('src/server|') || pk.starts_with('src/server/') {
					ordered << pk
				} else {
					rest << pk
				}
			}
			for pk in rest {
				ordered << pk
			}
			for pk in ordered {
				units := pmap[pk]
				pp := pk.split('|')
				pkg := pp[0]
				mod_name := pp[1]
				tshards := 1
				sh_list := pack_unit_shards(units, tshards, false, 0)
				for li, sh in sh_list {
					for layers.len <= li {
						layers << []GpuBundleSpec{}
					}
					layers[li] << make_pkg_shard_spec(pkg, mod_name, excl, sh, mode, li)
				}
			}
		} else {
			for pk in pkeys {
				units := pmap[pk]
				pp := pk.split('|')
				pkg := pp[0]
				mod_name := pp[1]
				tshards := if mode == 'gpu' && !excl && (tier == 'gpu_leaf' || pkg == 'src/cuda')
					&& units.len >= 6 {
					6
				} else if mode == 'gpu' && !excl && (tier == 'gpu_modeldiff'
					|| pkg == 'src/model' || pkg.starts_with('src/model/')
					|| pkg == 'src/diffusion' || pkg.starts_with('src/diffusion/'))
					&& units.len >= 6 {
					2
				} else {
					1
				}
				max_per_shard := if mode == 'cpu' && !use_legacy_tiers { 48 } else { 0 }
				sh_list := pack_unit_shards(units, tshards, !use_legacy_tiers, max_per_shard)
				for li, sh in sh_list {
					for layers.len <= li {
						layers << []GpuBundleSpec{}
					}
					layers[li] << make_pkg_shard_spec(pkg, mod_name, excl, sh, mode, li)
				}
			}
		}
		for li, sh_list in layers {
			if sh_list.len > 0 {
				specs << finalize_mega_layer(mode, tier, li, excl, sh_list)
			}
		}
	}

	if mode == 'ccov' {
		specs.sort_with_compare(fn (a &MegaBundleSpec, b &MegaBundleSpec) int {
			pa := if a.label.contains('src/server') || a.label.contains('src__server') { 3 } else if a.label.contains('src/model') || a.label.contains('src__model') { 2 } else { 1 }
			pb := if b.label.contains('src/server') || b.label.contains('src__server') { 3 } else if b.label.contains('src/model') || b.label.contains('src__model') { 2 } else { 1 }
			if pa != pb {
				return if pa > pb { -1 } else { 1 }
			}
			if a.est_ms != b.est_ms {
				return if a.est_ms > b.est_ms { -1 } else { 1 }
			}
			return if a.label < b.label { -1 } else if a.label > b.label { 1 } else { 0 }
		})
		return specs
	}
	specs.sort_with_compare(fn (a &MegaBundleSpec, b &MegaBundleSpec) int {
		if a.excl_gpu != b.excl_gpu {
			return if a.excl_gpu { 1 } else { -1 }
		}
		if a.est_ms != b.est_ms {
			return if a.est_ms > b.est_ms { -1 } else { 1 }
		}
		return if a.label < b.label { -1 } else if a.label > b.label { 1 } else { 0 }
	})
	return specs
}

fn upgrade_test_fns_to_result(body string) (string, []TestFnDecl) {
	mut out_decls := []TestFnDecl{}
	mut out_lines := []string{}
	mut depth := 0
	mut bc := 0
	for line in body.split_into_lines() {
		mut new_line := line
		trimmed := line.trim_space()
		if depth == 0 && bc == 0 && trimmed.len > 0 && !trimmed.starts_with('//')
			&& !trimmed.starts_with('/*') {
			mut pos := -1
			if trimmed.starts_with('fn ') {
				pos = skip_ws(trimmed, 3)
			} else if trimmed.starts_with('pub fn ') {
				pos = skip_ws(trimmed, 7)
			}
			if pos >= 0 && pos < trimmed.len && trimmed[pos] != `(` {
				fname := read_ident(trimmed, pos)
				if fname.starts_with('test_') {
					mut p := skip_ws(trimmed, pos + fname.len)
					if p < trimmed.len && trimmed[p] == `(` {
						if rp := trimmed.index_after(')', p + 1) {
							after := trimmed[rp + 1..].trim_space()
							if after.starts_with('!') {
								out_decls << TestFnDecl{
									name:           fname
									returns_result: true
								}
							} else if brace_rel := after.index('{') {
								if after[..brace_rel].trim_space().len == 0 {
									// Insert ` !` before `{` in the original line.
									if l_brace := line.index_after('{', rp) {
										prefix := line[..l_brace].trim_right(' \t')
										new_line = '${prefix} ! ${line[l_brace..]}'
									}
									out_decls << TestFnDecl{
										name:           fname
										returns_result: true
									}
								}
							}
						}
					}
				}
			}
		}
		out_lines << new_line
		depth, bc = update_brace_depth(new_line, depth, bc)
	}
	return out_lines.join('\n') + '\n', out_decls
}

fn mega_mod_ident(pkg string) string {
	mut sb := strings.new_builder(pkg.len)
	for ch in pkg {
		if is_ident_char(ch) {
			sb.write_u8(ch)
		} else {
			sb.write_u8(`_`)
		}
	}
	return sb.str()
}

fn mega_import_path(pkg string) string {
	if pkg == 'src' {
		return ''
	}
	if pkg.starts_with('src/') {
		return pkg[4..].replace('/', '.')
	}
	return pkg.replace('/', '.')
}

fn rewrite_at_file_token(body string, real_abs_path string, repo_root string) string {
	if !body.contains('@FILE') && !body.contains('@VMODROOT') {
		return body
	}
	escaped := real_abs_path.replace('\\', '\\\\').replace("'", "\\'")
	repl := "'${escaped}'"
	root_escaped := repo_root.replace('\\', '\\\\').replace("'", "\\'")
	root_repl := "'${root_escaped}'"
	mut sb := strings.new_builder(body.len + 64)
	mut i := 0
	n := body.len
	mut quote := u8(0)
	mut bc := 0
	mut line_comment := false
	mut at_line_start := true
	for i < n {
		c := body[i]
		if line_comment {
			sb.write_u8(c)
			if c == `\n` {
				line_comment = false
				at_line_start = true
			}
			i++
			continue
		}
		if quote != 0 {
			sb.write_u8(c)
			if c == `\\` && quote != `\`` && i + 1 < n {
				sb.write_u8(body[i + 1])
				i += 2
				continue
			}
			if c == quote {
				quote = 0
			}
			if c == `\n` {
				at_line_start = true
			}
			i++
			continue
		}
		if bc > 0 {
			sb.write_u8(c)
			if c == `/` && i + 1 < n && body[i + 1] == `*` {
				sb.write_u8(body[i + 1])
				bc++
				i += 2
				continue
			}
			if c == `*` && i + 1 < n && body[i + 1] == `/` {
				sb.write_u8(body[i + 1])
				bc--
				i += 2
				continue
			}
			if c == `\n` {
				at_line_start = true
			}
			i++
			continue
		}
		if at_line_start && c == `#` && i + 5 <= n && body[i..i + 5] == '#flag' {
			for i < n {
				fc := body[i]
				sb.write_u8(fc)
				i++
				if fc == `\n` {
					at_line_start = true
					break
				}
			}
			continue
		}
		if c == `/` && i + 1 < n && body[i + 1] == `/` {
			line_comment = true
			at_line_start = false
			sb.write_u8(c)
			sb.write_u8(body[i + 1])
			i += 2
			continue
		}
		if c == `/` && i + 1 < n && body[i + 1] == `*` {
			bc++
			at_line_start = false
			sb.write_u8(c)
			sb.write_u8(body[i + 1])
			i += 2
			continue
		}
		if c == `'` || c == `"` || c == `\`` {
			quote = c
			at_line_start = false
			sb.write_u8(c)
			i++
			continue
		}
		if c == `@` && i + 5 <= n && body[i..i + 5] == '@FILE' {
			prev_ok := i == 0 || !is_ident_char(body[i - 1])
			next_ok := i + 5 == n || !is_ident_char(body[i + 5])
			if prev_ok && next_ok {
				sb.write_string(repl)
				at_line_start = false
				i += 5
				continue
			}
		}
		if repo_root.len > 0 && c == `@` && i + 9 <= n && body[i..i + 9] == '@VMODROOT' {
			prev_ok := i == 0 || !is_ident_char(body[i - 1])
			next_ok := i + 9 == n || !is_ident_char(body[i + 9])
			if prev_ok && next_ok {
				sb.write_string(root_repl)
				at_line_start = false
				i += 9
				continue
			}
		}
		sb.write_u8(c)
		if c == `\n` {
			at_line_start = true
		} else if c != ` ` && c != `\t` {
			at_line_start = false
		}
		i++
	}
	return sb.str()
}

fn assemble_mega_pkg_files(repo string, pkg_spec GpuBundleSpec, is_main_pkg bool) ![]MegaEmittedFile {
	mod_decl := if is_main_pkg { 'main' } else { pkg_spec.mod_name }
	mod_tag := if is_main_pkg { 'main' } else { mega_mod_ident(pkg_spec.mod_name) }
	mut seen_dir := map[string]bool{}
	mut seen_c := map[string]bool{}
	mut all_c := []string{}
	mut all_fn_syms := map[string]bool{}
	mut shard_alias_to_path := map[string]string{}
	mut emitted := []MegaEmittedFile{cap: pkg_spec.files.len + 1}
	mut file_tests := [][]TestFnDecl{cap: pkg_spec.files.len}
	mut has_env := []bool{cap: pkg_spec.files.len}
	mut any_env_mut := false

	mut units := []GpuBundleUnit{cap: pkg_spec.files.len}
	mut bodies := []string{cap: pkg_spec.files.len}
	mut shard_syms := map[string]bool{}
	for rel in pkg_spec.files {
		unit, body := parse_gpu_bundle_unit(repo, rel, false, 0, true)!
		for sym in unit.symbols {
			if cidx := sym.index(':') {
				shard_syms[sym[cidx + 1..]] = true
			}
		}
		for imp_sym in unit.import_syms {
			shard_syms[imp_sym] = true
		}
		units << unit
		bodies << body
	}

	for fi, rel in pkg_spec.files {
		unit := units[fi]
		body := bodies[fi]
		mut file_dirs := []string{}
		for d in unit.directives {
			if !seen_dir[d] {
				seen_dir[d] = true
				file_dirs << d
			}
		}
		mut ckeys := unit.c_decls.keys()
		ckeys.sort()
		for ck in ckeys {
			decl := unit.c_decls[ck]
			if !seen_c[ck] {
				seen_c[ck] = true
				all_c << decl
			}
		}
		for sym in unit.symbols {
			if sym.starts_with('fn:') {
				all_fn_syms[sym[3..]] = true
			}
		}
		has_env << unit.has_env_mutator
		if unit.has_env_mutator {
			any_env_mut = true
		}
		mut emitted_imps := []string{cap: unit.imports.len}
		mut alias_renames := map[string]string{}
		for imp in unit.imports {
			ok_imp, _, mod_path, alias := parse_simple_import_line(imp)
			if !ok_imp {
				emitted_imps << imp
				continue
			}
			if existing := shard_alias_to_path[alias] {
				if existing != mod_path {
					mut new_alias := 'es_imp_${mod_path.replace('.', '_')}'
					mut suffix_i := 0
					for ((new_alias in shard_alias_to_path) && shard_alias_to_path[new_alias] != mod_path)
						|| (new_alias in unit.import_path_by_alias)
						|| (new_alias in unit.local_decls)
						|| (new_alias in shard_syms) {
						suffix_i++
						new_alias = 'es_imp_${mod_path.replace('.', '_')}_${suffix_i}'
					}
					alias_renames[alias] = new_alias
					shard_alias_to_path[new_alias] = mod_path
					emitted_imps << 'import ${mod_path} as ${new_alias}'
				} else {
					emitted_imps << imp
				}
			} else {
				shard_alias_to_path[alias] = mod_path
				emitted_imps << imp
			}
		}
		upgraded, decls := upgrade_test_fns_to_result(body)
		file_tests << decls
		mut rewritten := rewrite_at_file_token(upgraded, os.join_path(repo, rel), repo)
		if alias_renames.len > 0 {
			rewritten = rewrite_import_alias_qualifiers(rewritten, alias_renames)
		}

		mut fsb := strings.new_builder(rewritten.len + 512)
		fsb.write_string('// Auto-generated isolated mega-bundle test file (source: ${rel}).\n')
		fsb.write_string('module ${mod_decl}\n\n')
		for imp in emitted_imps {
			fsb.write_string(imp)
			fsb.write_u8(`\n`)
		}
		if emitted_imps.len > 0 {
			fsb.write_u8(`\n`)
		}
		for d in file_dirs {
			fsb.write_string(d)
			fsb.write_u8(`\n`)
		}
		if file_dirs.len > 0 {
			fsb.write_u8(`\n`)
		}
		fsb.write_string('// === SOURCE: ${rel} ===\n')
		fsb.write_string(rewritten)
		emitted << MegaEmittedFile{
			filename: '_es_mega_${mod_tag}_${fi}_tests.v'
			content:  fsb.str()
		}
	}

	tag := sha256.sum(pkg_spec.files.join('\n').bytes()).hex()[..8]
	mut sfx := ''
	if any_env_mut {
		mut needs_sfx := 'es_benv_path' in all_fn_syms || 'es_benv_hex_enc' in all_fn_syms
			|| 'es_benv_hex_dec' in all_fn_syms || 'es_benv_snap' in all_fn_syms
			|| 'es_benv_clean' in all_fn_syms
		for idx := 0; idx < pkg_spec.files.len && !needs_sfx; idx++ {
			if has_env[idx] && 'es_benv_restore_${idx}' in all_fn_syms {
				needs_sfx = true
			}
		}
		if needs_sfx {
			sfx = '_${tag}'
		}
	}

	mut sb := strings.new_builder(4096)
	sb.write_string('// Auto-generated isolated mega-bundle module dispatcher (temporary symlink-farm unit).\n')
	sb.write_string('module ${mod_decl}\n\n')
	if any_env_mut {
		sb.write_string('import os\n\n')
	}
	for cd in all_c {
		sb.write_string(cd)
		sb.write_u8(`\n`)
	}
	if all_c.len > 0 {
		sb.write_u8(`\n`)
	}
	if any_env_mut {
		p_fn := 'es_benv_path${sfx}'
		enc_fn := 'es_benv_hex_enc${sfx}'
		dec_fn := 'es_benv_hex_dec${sfx}'
		sb.write_string('fn ${p_fn}() string {\n')
		sb.write_string("\treturn os.join_path(os.temp_dir(), 'es_benv_\${os.getpid()}_${tag}.dat')\n")
		sb.write_string('}\n\n')
		sb.write_string('fn ${enc_fn}(s string) string {\n')
		sb.write_string('\treturn s.bytes().hex()\n')
		sb.write_string('}\n\n')
		sb.write_string('fn ${dec_fn}(h string) string {\n')
		sb.write_string('\tif h.len == 0 || (h.len % 2) != 0 {\n\t\treturn \'\'\n\t}\n')
		sb.write_string('\tmut out := []u8{cap: h.len / 2}\n')
		sb.write_string('\tfor i := 0; i < h.len; i += 2 {\n')
		sb.write_string('\t\tmut hi := u8(0)\n\t\tc1 := h[i]\n')
		sb.write_string('\t\tif c1 >= `0` && c1 <= `9` {\n\t\t\thi = c1 - `0`\n')
		sb.write_string('\t\t} else if c1 >= `a` && c1 <= `f` {\n\t\t\thi = c1 - `a` + 10\n')
		sb.write_string('\t\t} else if c1 >= `A` && c1 <= `F` {\n\t\t\thi = c1 - `A` + 10\n\t\t}\n')
		sb.write_string('\t\tmut lo := u8(0)\n\t\tc2 := h[i + 1]\n')
		sb.write_string('\t\tif c2 >= `0` && c2 <= `9` {\n\t\t\tlo = c2 - `0`\n')
		sb.write_string('\t\t} else if c2 >= `a` && c2 <= `f` {\n\t\t\tlo = c2 - `a` + 10\n')
		sb.write_string('\t\t} else if c2 >= `A` && c2 <= `F` {\n\t\t\tlo = c2 - `A` + 10\n\t\t}\n')
		sb.write_string('\t\tout << (hi << 4) | lo\n\t}\n')
		sb.write_string('\treturn out.bytestr()\n}\n\n')
		sb.write_string('fn es_benv_snap${sfx}() {\n')
		sb.write_string('\tmut lines := []string{}\n')
		sb.write_string('\tfor k, v in os.environ() {\n')
		sb.write_string("\t\tlines << '\${${enc_fn}(k)}=\${${enc_fn}(v)}'\n\t}\n")
		sb.write_string("\tos.write_file(${p_fn}(), lines.join('\\n')) or {}\n}\n\n")
		for idx := 0; idx < pkg_spec.files.len; idx++ {
			if !has_env[idx] {
				continue
			}
			sb.write_string('fn es_benv_restore_${idx}${sfx}() {\n')
			sb.write_string('\traw := os.read_file(${p_fn}()) or { return }\n')
			sb.write_string('\tmut snap := map[string]string{}\n')
			sb.write_string('\tfor ln in raw.split_into_lines() {\n')
			sb.write_string("\t\tif eq := ln.index('=') {\n")
			sb.write_string('\t\t\tsnap[${dec_fn}(ln[..eq])] = ${dec_fn}(ln[eq + 1..])\n\t\t}\n\t}\n')
			sb.write_string('\tcur := os.environ()\n')
			sb.write_string('\tfor k, _ in cur {\n\t\tif k !in snap {\n\t\t\tos.unsetenv(k)\n\t\t}\n\t}\n')
			sb.write_string('\tfor k, v in snap {\n')
			sb.write_string('\t\tcur_v := cur[k] or { os.unsetenv(k); os.setenv(k, v, true); continue }\n')
			sb.write_string('\t\tif cur_v != v {\n\t\t\tos.setenv(k, v, true)\n\t\t}\n\t}\n}\n\n')
		}
		sb.write_string('fn es_benv_clean${sfx}() {\n')
		sb.write_string('\tos.rm(es_benv_path${sfx}()) or {}\n}\n\n')
	}

	runner_name := if is_main_pkg {
		'fn es_mega_run_main()'
	} else {
		'pub fn es_mega_run_${mega_mod_ident(pkg_spec.pkg)}()'
	}
	sb.write_string('${runner_name} {\n')
	if any_env_mut {
		sb.write_string('\tes_benv_snap${sfx}()\n')
	}
	for idx, rel in pkg_spec.files {
		for decl in file_tests[idx] {
			if decl.returns_result {
				sb.write_string('\t${decl.name}() or {\n')
				sb.write_string("\t\teprintln('FAIL ${rel}:${decl.name}: \${err}')\n")
				sb.write_string('\t\texit(1)\n\t}\n')
			} else {
				sb.write_string('\t${decl.name}()\n')
			}
		}
		if any_env_mut && has_env[idx] {
			sb.write_string('\tes_benv_restore_${idx}${sfx}()\n')
		}
	}
	if any_env_mut {
		sb.write_string('\tes_benv_clean${sfx}()\n')
	}
	sb.write_string('}\n')
	emitted << MegaEmittedFile{
		filename: '_es_mega_${mod_tag}_dispatch.v'
		content:  sb.str()
	}
	return emitted
}

fn dir_contains_v_files(dir string) bool {
	entries := os.ls(dir) or { return false }
	for name in entries {
		if name.starts_with('.') {
			continue
		}
		full := os.join_path(dir, name)
		if os.is_link(full) {
			if name.ends_with('.v') {
				return true
			}
			continue
		}
		if os.is_dir(full) {
			if dir_contains_v_files(full) {
				return true
			}
		} else if name.ends_with('.v') {
			return true
		}
	}
	return false
}

fn mirror_src_tree(src_dir string, dst_dir string) ! {
	os.mkdir_all(dst_dir)!
	entries := os.ls(src_dir)!
	for name in entries {
		if name.starts_with('_es_') {
			continue
		}
		src_path := os.join_path(src_dir, name)
		dst_path := os.join_path(dst_dir, name)
		if os.is_link(src_path) {
			if name.ends_with('_test.v') {
				continue
			}
			os.symlink(src_path, dst_path)!
		} else if os.is_dir(src_path) {
			if !dir_contains_v_files(src_path) {
				os.symlink(src_path, dst_path)!
			} else {
				mirror_src_tree(src_path, dst_path)!
			}
		} else if os.is_file(src_path) {
			if name.ends_with('_test.v') {
				continue
			}
			os.symlink(src_path, dst_path)!
		}
	}
}

fn mirror_src_tree_scoped(src_dir string, dst_dir string, rel_prefix string, expand_dirs map[string]bool) ! {
	os.mkdir_all(dst_dir)!
	entries := os.ls(src_dir)!
	for name in entries {
		if name.starts_with('_es_') {
			continue
		}
		src_path := os.join_path(src_dir, name)
		dst_path := os.join_path(dst_dir, name)
		child_rel := '${rel_prefix}/${name}'
		if os.is_link(src_path) {
			if name.ends_with('_test.v') {
				continue
			}
			os.symlink(src_path, dst_path)!
		} else if os.is_dir(src_path) {
			if child_rel in expand_dirs {
				mirror_src_tree_scoped(src_path, dst_path, child_rel, expand_dirs)!
			} else {
				os.symlink(src_path, dst_path)!
			}
		} else if os.is_file(src_path) {
			if name.ends_with('_test.v') {
				continue
			}
			os.symlink(src_path, dst_path)!
		}
	}
}

fn create_mega_symlink_farm(repo string, farm_dir string) ! {
	abs_repo := os.abs_path(repo)
	os.mkdir_all(farm_dir)!
	entries := os.ls(abs_repo)!
	for name in entries {
		if name == 'src' || name == '.git' || name == '.v3cache' {
			continue
		}
		os.symlink(os.join_path(abs_repo, name), os.join_path(farm_dir, name))!
	}
	repo_src := os.join_path(abs_repo, 'src')
	if os.is_dir(repo_src) {
		mirror_src_tree(repo_src, os.join_path(farm_dir, 'src'))!
	} else {
		os.mkdir_all(os.join_path(farm_dir, 'src'))!
	}
}

fn create_mega_symlink_farm_scoped(repo string, farm_dir string, mega_shards []GpuBundleSpec) ! {
	abs_repo := os.abs_path(repo)
	os.mkdir_all(farm_dir)!
	entries := os.ls(abs_repo)!
	for name in entries {
		if name == 'src' || name == '.git' || name == '.v3cache' {
			continue
		}
		os.symlink(os.join_path(abs_repo, name), os.join_path(farm_dir, name))!
	}
	repo_src := os.join_path(abs_repo, 'src')
	if !os.is_dir(repo_src) {
		os.mkdir_all(os.join_path(farm_dir, 'src'))!
		return
	}
	mut expand_dirs := map[string]bool{}
	expand_dirs['src'] = true
	for ps in mega_shards {
		mut cur := ps.pkg
		for cur.len > 0 && cur != '.' && cur != '/' {
			expand_dirs[cur] = true
			if cur == 'src' {
				break
			}
			cur = os.dir(cur)
		}
	}
	mirror_src_tree_scoped(repo_src, os.join_path(farm_dir, 'src'), 'src', expand_dirs)!
}

fn build_mega_entry_source(mega_shards []GpuBundleSpec) (string, bool) {
	mut has_main_pkg := false
	mut entry_imports := []string{}
	mut entry_calls := []string{}
	for ps in mega_shards {
		if ps.pkg == 'src' {
			has_main_pkg = true
			entry_calls << 'es_mega_run_main()'
		} else {
			imp_path := mega_import_path(ps.pkg)
			imp_alias := mega_mod_ident(ps.pkg)
			imp_line := 'import ${imp_path} as ${imp_alias}'
			if imp_line !in entry_imports {
				entry_imports << imp_line
			}
			entry_calls << '${imp_alias}.es_mega_run_${imp_alias}()'
		}
	}
	mut entry_sb := strings.new_builder(1024)
	entry_sb.write_string('// Auto-generated mega-bundle test entrypoint.\n')
	entry_sb.write_string('module main\n\n')
	for imp in entry_imports {
		entry_sb.write_string(imp)
		entry_sb.write_u8(`\n`)
	}
	if entry_imports.len > 0 {
		entry_sb.write_u8(`\n`)
	}
	entry_sb.write_string('fn test_es_mega_run() {\n')
	for call in entry_calls {
		entry_sb.write_string('\t${call}\n')
	}
	entry_sb.write_string('}\n')
	return entry_sb.str(), has_main_pkg
}

fn (mut st RunnerState) compile_mega_test(job TestJob, worker_id int) (bool, i64, string) {
	sw := time.new_stopwatch()
	slug := job.tfile.replace('/', '__').replace(':', '_').replace('(', '_').replace(')', '')
	vtmp := os.join_path(st.cfg.work_tmp, 'vt_mega_${st.cfg.mode}_${os.getpid()}_${worker_id}_${job.idx}')
	farm := os.join_path(vtmp, 'farm')
	os.rmdir_all(vtmp) or {}
	os.mkdir_all(vtmp) or {
		return false, sw.elapsed().milliseconds(), 'mkdir vtmp failed: ${err}'
	}
	defer {
		os.rmdir_all(vtmp) or {}
	}
	if st.cfg.mode == 'ccov' {
		create_mega_symlink_farm(st.cfg.repo, farm) or {
			return false, sw.elapsed().milliseconds(), 'mega symlink farm failed: ${err}'
		}
	} else {
		create_mega_symlink_farm_scoped(st.cfg.repo, farm, job.mega_shards) or {
			return false, sw.elapsed().milliseconds(), 'mega symlink farm failed: ${err}'
		}
	}

	for ps in job.mega_shards {
		is_main := ps.pkg == 'src'
		emitted_files := assemble_mega_pkg_files(st.cfg.repo, ps, is_main) or {
			return false, sw.elapsed().milliseconds(), 'mega assemble failed (${ps.label}): ${err}'
		}
		target_dir := os.join_path(farm, ps.pkg)
		os.mkdir_all(target_dir) or {
			return false, sw.elapsed().milliseconds(), 'mkdir farm pkg failed: ${err}'
		}
		for ef in emitted_files {
			mod_file := os.join_path(target_dir, ef.filename)
			os.write_file(mod_file, ef.content) or {
				return false, sw.elapsed().milliseconds(), 'write mega module failed (${ef.filename}): ${err}'
			}
		}
	}
	if st.cfg.mode == 'ccov' {
		ccov_targets := load_ccov_target_map(st.cfg.cov_target_map) or {
			return false, sw.elapsed().milliseconds(), 'ccov target map failed: ${err}'
		}
		patch_farm_for_ccov(farm, ccov_targets) or {
			return false, sw.elapsed().milliseconds(), 'ccov farm patch failed: ${err}'
		}
	}

	entry_src, has_main_pkg := build_mega_entry_source(job.mega_shards)

	entry_abs := if has_main_pkg {
		os.join_path(farm, 'src', '_es_mega_entry_test.v')
	} else {
		entry_dir := os.join_path(farm, 'src', '_es_mega_entry')
		os.mkdir_all(entry_dir) or {
			return false, sw.elapsed().milliseconds(), 'mkdir entry dir failed: ${err}'
		}
		os.join_path(entry_dir, '_es_mega_entry_test.v')
	}
	os.write_file(entry_abs, entry_src) or {
		return false, sw.elapsed().milliseconds(), 'write mega entry failed: ${err}'
	}

	tmp_bin := os.join_path(st.cfg.cache_dir, '.tmp.${slug}.${os.getpid()}.${job.idx}')
	if st.cfg.vcache.len > 0 && !os.is_dir(st.cfg.vcache) {
		os.mkdir_all(st.cfg.vcache) or {
			eprintln('[test_runner] WARN: mkdir_all(${st.cfg.vcache}) failed: ${err}')
		}
	}
	vtmp_env := shared_vtmp_dir(st.cfg.vcache, st.cfg.mode, vtmp)
	env := if st.cfg.mode == 'ccov' {
		build_ccov_env(st.base_env, st.cfg, vtmp_env, st.cfg.vcache)
	} else {
		build_gpu_env(st.base_env, if st.cfg.mode == 'gpu' {
			st.cfg.local_cuda_dir
		} else {
			''
		}, vtmp_env, st.cfg.vcache)
	}

	mut cc_modes := []string{}
	if st.cfg.mode == 'ccov' {
		cc_modes << 'ccov'
	} else if job.cc_tier == 'gcc_o2' {
		cc_modes << 'gcc_o2'
	} else if job.cc_tier == 'tcc' {
		cc_modes << 'tcc'
		if st.cfg.mode == 'cpu' {
			cc_modes << 'gcc_o0'
		}
	} else {
		cc_modes << 'gcc_o0'
	}

	mut last_rc := 1
	mut last_out := ''
	for attempt_idx, ccm in cc_modes {
		if st.is_failed() {
			os.rm(tmp_bin) or {}
			return false, sw.elapsed().milliseconds(), 'aborted'
		}
		mut args := []string{}
		if ccm == 'ccov' {
			append_ccov_v_args(env['ES_COV_LINK_CC'], mut args)
		} else if ccm == 'gcc_o2' && st.cfg.mode == 'gpu' {
			append_gpu_o2_cc_args(mut args)
		} else {
			append_preferred_cc_args(ccm, mut args)
		}
		args << '-enable-globals'
		if st.cfg.mode == 'gpu' && st.cfg.local_cuda_dir.len > 0 {
			args << '-d'
			args << 'cuda'
			args << '-ldflags'
			args << '-L${st.cfg.local_cuda_dir} -Wl,-rpath,${st.cfg.local_cuda_dir}'
		}
		args << '-path'
		args << '${farm}/src:${st.cfg.repo}/tools:@vlib:@vmodules'
		args << '-o'
		args << tmp_bin
		args << entry_abs

		rc, out := run_proc_capture_abortable(st.cfg.v_bin, args, farm, env, fn [mut st] () bool {
			return st.is_failed()
		})
		last_rc = rc
		last_out = out
		if rc == 0 && os.is_file(tmp_bin) {
			break
		}
		if attempt_idx == 0 && cc_modes.len > 1 {
			if !out.contains('tcc') && !out.contains('.c:') && !out.contains('C error') {
				break
			}
		}
	}
	if last_rc != 0 || !os.is_file(tmp_bin) {
		os.rm(tmp_bin) or {}
		return false, sw.elapsed().milliseconds(), last_out
	}
	if st.cfg.mode == 'ccov' {
		verify_and_mark_ccov_linked(tmp_bin, st.cfg.cov_target_map, st.cfg.cov_linked_dir) or {
			os.rm(tmp_bin) or {}
			return false, sw.elapsed().milliseconds(), 'ccov link verification failed: ${err}'
		}
	}
	os.chmod(tmp_bin, 0o755) or {}
	if C.rename(&char(tmp_bin.str), &char(job.bin_path.str)) != 0 {
		os.rm(tmp_bin) or {}
		if !os.is_executable(job.bin_path) {
			return false, sw.elapsed().milliseconds(), 'atomic rename failed for ${job.bin_path}'
		}
	}
	return true, sw.elapsed().milliseconds(), ''
}
