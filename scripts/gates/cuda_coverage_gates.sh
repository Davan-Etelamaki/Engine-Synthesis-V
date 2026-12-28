# Scope: CUDA kernel liveness and GPU test coverage gates (Gates 8-10).
# Covers zero dead __global__ kernels, model CUDA GPU test coverage, and zero dead __device__ helpers.
# Pure bash/awk/grep implementation (zero dynamic scripting interpreters).
# Sourced by scripts/check_gpu_contracts.sh.

# Gate 8: Zero Dead / Unreferenced __global__ CUDA Kernels
set -o pipefail
check_gate_8_zero_dead_global_kernels() {
    local kernels_dir="$1"
    if [[ ! -d "${kernels_dir}" ]]; then
        echo "  [FAIL] Gate 8: missing ${kernels_dir}" >&2
        return 1
    fi

    local all_files=()
    local cu_files=()
    local f
    while IFS= read -r f; do
        [[ -n "${f}" ]] || continue
        all_files+=("${f}")
        [[ "${f}" == *.cu ]] && cu_files+=("${f}")
    done < <(find "${kernels_dir}" -type f \( -name '*.cu' -o -name '*.cuh' \) | sort)

    if [[ "${#cu_files[@]}" -eq 0 ]]; then
        return 0
    fi

    local dead=""
    dead="$(awk -v root="${kernels_dir}" '
        function strip_comments_line(s,    out, rest, ps, pl, p) {
            out = ""
            rest = s
            while (length(rest) > 0) {
                if (in_block) {
                    p = index(rest, "*/")
                    if (p == 0) { rest = ""; break }
                    rest = substr(rest, p + 2)
                    in_block = 0
                } else {
                    ps = index(rest, "/*")
                    pl = index(rest, "//")
                    if (pl > 0 && (ps == 0 || pl < ps)) {
                        out = out substr(rest, 1, pl - 1)
                        rest = ""
                    } else if (ps > 0) {
                        out = out substr(rest, 1, ps - 1)
                        rest = substr(rest, ps + 2)
                        in_block = 1
                    } else {
                        out = out rest
                        rest = ""
                    }
                }
            }
            return out
        }
        FNR == 1 {
            in_block = 0
            pending = ""
            cur_rel = FILENAME
            if (index(cur_rel, root "/") == 1) cur_rel = substr(cur_rel, length(root) + 2)
            is_cu = (FILENAME ~ /\.cu$/) ? 1 : 0
        }
        {
            raw = $0
            sub(/\r$/, "", raw)
            # Count identifier occurrences on raw text (matches previous regex counter behavior).
            rest = raw
            while (match(rest, /[A-Za-z_][A-Za-z0-9_]*/)) {
                tok = substr(rest, RSTART, RLENGTH)
                cnt[tok]++
                rest = substr(rest, RSTART + RLENGTH)
            }
            if (!is_cu) next
            clean = strip_comments_line(raw)
            if (pending != "") {
                clean = pending " " clean
                pending = ""
            }
            # Accumulate incomplete __global__ header declarations spanning lines
            if (clean ~ /(^|[^A-Za-z0-9_])__global__([^A-Za-z0-9_]|$)/ && clean !~ /\([ \t]*[^)]*$/ && clean !~ /void[ \t]+[A-Za-z_][A-Za-z0-9_]*[ \t]*(<[^>]*>)?[ \t]*\(/) {
                pending = clean
                next
            }
            s = clean
            while (match(s, /__global__[ \t]+(__launch_bounds__[ \t]*\([^)]*\)[ \t]+)?void[ \t]+[A-Za-z_][A-Za-z0-9_]*[ \t]*(<[^>]*>)?[ \t]*\(/)) {
                m = substr(s, RSTART, RLENGTH)
                s = substr(s, RSTART + RLENGTH)
                sub(/^__global__[ \t]+(__launch_bounds__[ \t]*\([^)]*\)[ \t]+)?void[ \t]+/, "", m)
                sub(/[ \t]*(<[^>]*>)?[ \t]*\($/, "", m)
                n_decls++
                decl_rel[n_decls] = cur_rel
                decl_name[n_decls] = m
            }
        }
        END {
            bad = 0
            for (i = 1; i <= n_decls; i++) {
                nm = decl_name[i]
                if (cnt[nm] <= 1) {
                    printf "    - %s: %s\n", decl_rel[i], nm
                    bad++
                }
            }
            if (bad > 0) exit 1
        }
    ' "${all_files[@]}" 2>&1)" || {
        echo "  [FAIL] Gate 8 (Zero dead __global__ kernels):" >&2
        printf '%s\n' "${dead}" >&2
        return 1
    }
    return 0
}

# Gate 9: 100% GPU Test Coverage of Model-Invoked CUDA Kernels
check_gate_9_model_cuda_gpu_test_coverage() {
    local root="$1"
    local model_dir="${root}/src/model"
    if [[ ! -d "${model_dir}" ]]; then
        echo "  [FAIL] Gate 9: missing ${model_dir}" >&2
        return 1
    fi

    local test_files=()
    local model_files=()
    local f
    for f in "${root}"/src/cuda/*_gpu_test.v "${root}"/src/model/*_gpu_test.v "${root}"/src/model/*_gpu_integration_test.v; do
        [[ -f "${f}" ]] && test_files+=("${f}")
    done
    while IFS= read -r f; do
        [[ -n "${f}" ]] && model_files+=("${f}")
    done < <(find "${model_dir}" -maxdepth 1 -type f -name '*.v' ! -name '*_test.v' | sort)

    if [[ "${#model_files[@]}" -eq 0 ]]; then
        return 0
    fi

    local missing=""
    missing="$(awk -v root="${root}" -v n_tests="${#test_files[@]}" '
        BEGIN {
            skip_list = "malloc_device free_device memcpy_h2d memcpy_d2h memcpy_d2d " \
                "memcpy_h2d_async memcpy_d2h_async memcpy_d2d_async memset_async " \
                "malloc_host_pinned free_host_pinned stream_create stream_create_non_blocking " \
                "stream_destroy stream_synchronize stream_wait_event event_create " \
                "event_create_disable_timing event_destroy event_record event_synchronize " \
                "event_elapsed_ms device_synchronize device_count device_cc_major " \
                "device_cc_minor device_name device_sm_count device_mem_info " \
                "is_cuda_enabled graph_begin_capture graph_end_capture graph_instantiate " \
                "graph_launch graph_upload graph_destroy graph_exec_destroy " \
                "graph_update set_pdl_enabled get_pdl_enabled nvtx_range_push " \
                "nvtx_range_pop last_error_string clear_last_error set_device " \
                "mem_get_info mem_prefetch_async host_register host_unregister " \
                "set_l2_persist_window reset_l2_persist_window set_pdl_runtime_enabled " \
                "set_exl3_mma_mode set_moe_mode set_gdn_mode set_gr_mix_mode"
            n = split(skip_list, sk, " ")
            for (i = 1; i <= n; i++) skip[sk[i]] = 1
            file_idx = 0
        }
        FNR == 1 {
            file_idx++
            in_test = (file_idx <= n_tests) ? 1 : 0
            cur_rel = FILENAME
            if (index(cur_rel, root "/") == 1) cur_rel = substr(cur_rel, length(root) + 2)
        }
        in_test {
            s = $0
            while (match(s, /(^|[^A-Za-z0-9_])[a-z][a-z0-9_]+[ \t]*\(/)) {
                tok = substr(s, RSTART, RLENGTH)
                s = substr(s, RSTART + RLENGTH)
                sub(/^[^a-z]+/, "", tok)
                sub(/[ \t]*\($/, "", tok)
                tested[tok] = 1
            }
            next
        }
        {
            s = $0
            while (match(s, /(^|[^A-Za-z0-9_])cuda\.[a-z][a-z0-9_]+[ \t]*\(/)) {
                tok = substr(s, RSTART, RLENGTH)
                s = substr(s, RSTART + RLENGTH)
                sub(/^.*cuda\./, "", tok)
                sub(/[ \t]*\($/, "", tok)
                if (tok in skip) continue
                if (tok ~ /^(set_|get_|is_|stream_|event_|graph_|malloc|free|memcpy|memset|device_|nvtx_)/) continue
                if (!(tok in tested)) {
                    key = tok "\034" cur_rel
                    if (!(key in miss_seen)) {
                        miss_seen[key] = 1
                        miss_fns[tok] = 1
                        if (miss_files[tok] == "") miss_files[tok] = cur_rel
                        else miss_files[tok] = miss_files[tok] ", " cur_rel
                    }
                }
            }
        }
        END {
            n_miss = 0
            for (fn in miss_fns) {
                n_miss++
                arr[n_miss] = fn
            }
            if (n_miss > 0) {
                # Deterministic insertion sort
                for (i = 2; i <= n_miss; i++) {
                    k = arr[i]; j = i - 1
                    while (j >= 1 && arr[j] > k) { arr[j + 1] = arr[j]; j-- }
                    arr[j + 1] = k
                }
                printf "  [FAIL] Gate 9 (Model CUDA GPU test coverage: %d untested):\n", n_miss
                for (i = 1; i <= n_miss; i++) {
                    fn = arr[i]
                    printf "    - cuda.%s() <- %s\n", fn, miss_files[fn]
                }
                exit 1
            }
        }
    ' "${test_files[@]}" "${model_files[@]}" 2>&1)" || {
        printf '%s\n' "${missing}" >&2
        return 1
    }
    return 0
}

# Gate 10: Zero Dead / Unreferenced __device__ CUDA Helpers
check_gate_10_zero_dead_device_helpers() {
    local kernels_dir="$1"
    if [[ ! -d "${kernels_dir}" ]]; then
        echo "  [FAIL] Gate 10: missing ${kernels_dir}" >&2
        return 1
    fi

    local all_files=()
    local has_cu=0
    local f
    while IFS= read -r f; do
        [[ -n "${f}" ]] || continue
        all_files+=("${f}")
        [[ "${f}" == *.cu ]] && has_cu=1
    done < <(find "${kernels_dir}" -type f \( -name '*.cu' -o -name '*.cuh' \) | sort)

    if [[ "${has_cu}" -eq 0 ]]; then
        return 0
    fi

    local dead=""
    dead="$(awk -v root="${kernels_dir}" '
        function strip_comments_line(s,    out, rest, ps, pl, p) {
            out = ""
            rest = s
            while (length(rest) > 0) {
                if (in_block) {
                    p = index(rest, "*/")
                    if (p == 0) { rest = ""; break }
                    rest = substr(rest, p + 2)
                    in_block = 0
                } else {
                    ps = index(rest, "/*")
                    pl = index(rest, "//")
                    if (pl > 0 && (ps == 0 || pl < ps)) {
                        out = out substr(rest, 1, pl - 1)
                        rest = ""
                    } else if (ps > 0) {
                        out = out substr(rest, 1, ps - 1)
                        rest = substr(rest, ps + 2)
                        in_block = 1
                    } else {
                        out = out rest
                        rest = ""
                    }
                }
            }
            return out
        }
        FNR == 1 {
            in_block = 0
            pending = ""
            cur_rel = FILENAME
            if (index(cur_rel, root "/") == 1) cur_rel = substr(cur_rel, length(root) + 2)
            is_cu = (FILENAME ~ /\.cu$/) ? 1 : 0
        }
        {
            raw = $0
            sub(/\r$/, "", raw)
            rest = raw
            while (match(rest, /[A-Za-z_][A-Za-z0-9_]*/)) {
                tok = substr(rest, RSTART, RLENGTH)
                cnt[tok]++
                rest = substr(rest, RSTART + RLENGTH)
            }
            if (!is_cu) next
            clean = strip_comments_line(raw)
            if (clean ~ /^[ \t]*$/) next
            if (pending != "") {
                clean = pending " " clean
                pending = ""
            }
            if (clean ~ /(^|[^A-Za-z0-9_])__device__([^A-Za-z0-9_]|$)/ && clean !~ /[;(]/) {
                pending = clean
                next
            }
            if (clean !~ /(^|[^A-Za-z0-9_])__device__([^A-Za-z0-9_]|$)/) next
            # Match __device__ [quals]* [const] [unsigned|signed] Type[*& ]+ Name[<...>](
            s = clean
            while (match(s, /(^|[^A-Za-z0-9_])__device__[ \t]+((__forceinline__|__noinline__|inline|static|__host__|constexpr)[ \t]+)*(const[ \t]+)?(unsigned[ \t]+|signed[ \t]+)?[A-Za-z_][A-Za-z0-9_:<>]*[ \t*&]+[A-Za-z_][A-Za-z0-9_]*[ \t]*(<[^>]*>)?[ \t]*\(/)) {
                m = substr(s, RSTART, RLENGTH)
                s = substr(s, RSTART + RLENGTH)
                sub(/[ \t]*(<[^>]*>)?[ \t]*\($/, "", m)
                n_toks = split(m, toks, /[ \t*&]+/)
                nm = toks[n_toks]
                key = cur_rel "\034" nm
                if (nm != "" && !(key in seen_decl)) {
                    seen_decl[key] = 1
                    n_decls++
                    decl_rel[n_decls] = cur_rel
                    decl_name[n_decls] = nm
                }
            }
        }
        END {
            bad = 0
            for (i = 1; i <= n_decls; i++) {
                nm = decl_name[i]
                if (cnt[nm] <= 1) {
                    printf "    - %s: %s\n", decl_rel[i], nm
                    bad++
                }
            }
            if (bad > 0) exit 1
        }
    ' "${all_files[@]}" 2>&1)" || {
        echo "  [FAIL] Gate 10 (Zero dead __device__ helpers):" >&2
        printf '%s\n' "${dead}" >&2
        return 1
    }
    return 0
}
