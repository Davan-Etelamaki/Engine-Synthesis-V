#!/usr/bin/env bash
# check_kernel_spills.sh — Static CUDA binary gate for register spills and PDL prefetching.
# Inspects build/lib/*/libes_kernels.so and build/obj/*/diffusion/*.o with cuobjdump:
#   1. Reports any kernel with STACK > 0 or LOCAL > 0.
#   2. Enforces STACK == 0 and LOCAL == 0 across hot decode/verify/prefill/MoE/EXL3/GDN/KV/HC/DFlash2
#      and ALL diffusion kernels (attn_fa3_sage2, sota_ops, conv_vae, dit_ops, graph_ops, sampler_ops, preproc)
#      across sm_87, sm_89, and sm_120a.
#   3. Verifies pre-ACQBULK LDG > 0 on sm_120a PDL kernels (gemv_exl3_wide, moe_exl3_gu_decode, moe_exl3_dn_decode).
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

TMP_DIRS=()
cleanup_tmp_dirs() {
    local rc=$?
    local d
    for d in ${TMP_DIRS[@]+"${TMP_DIRS[@]}"}; do
        if [[ -n "${d}" && -d "${d}" ]]; then
            rm -rf "${d}"
        fi
    done
    return "${rc}"
}
trap cleanup_tmp_dirs EXIT

drain_parallel_logs() {
    local tmp_dir="$1"
    shift
    local rc=0 idx=0 job_rc pid
    for pid in "$@"; do
        job_rc=0
        wait "${pid}" || job_rc=$?
        [[ -s "${tmp_dir}/${idx}.out" ]] && cat "${tmp_dir}/${idx}.out"
        [[ -s "${tmp_dir}/${idx}.err" ]] && cat "${tmp_dir}/${idx}.err" >&2
        [[ "${job_rc}" -ne 0 ]] && rc=1
        idx=$((idx + 1))
    done
    rm -rf "${tmp_dir}"
    return "${rc}"
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

find_cuobjdump() {
    if command -v cuobjdump >/dev/null 2>&1; then
        command -v cuobjdump
        return 0
    fi
    local p
    for p in /usr/local/cuda-13.5/bin/cuobjdump /usr/local/cuda-13.4/bin/cuobjdump /usr/local/cuda-13.0/bin/cuobjdump /usr/local/cuda/bin/cuobjdump; do
        if [[ -x "${p}" ]]; then
            echo "${p}"
            return 0
        fi
    done
    return 1
}

HOT_KERNEL_REGEX='(exl3_|moe_|had128|gdn_|kv_|sealkv|hc_|dflash|decode|verify|prefill|lmhead_|rmsnorm|fa3_|sage_attn|svdquant_|quant_act_fp8|linear_fp8_|conv2d_|im2col_|groupnorm_|channel_norm_|upsample2d_|adaln_modulate|gated_residual|mrope_|gqa_mmdit|gqa_sdpa|lora_stage|layernorm_|swiglu_bf16|act_bf16|add_bias_|sinusoidal_embed|embed_lookup_|cast_bf16_|linear_bf16_fallback|check_finite_bf16|preproc_|cfg_combine_|flow_euler_|dpmpp_2m_|heun_step_|linear_philox_)'
PROBE_EXCLUDE_REGEX='^(\(anonymous namespace\)::)?es_zero_stack_spill_probe_kernel(\(|$)'
PROBE_MANGLED_REGEX='^(es_zero_stack_spill_probe_kernel|_Z32es_zero_stack_spill_probe_kernel([vP][A-Za-z0-9_]*))$'
ALL_ARCH_KEYS=("sm_87" "sm_89" "sm_120a")
DIFFUSION_MODULES=("attn_fa3_sage2" "sota_ops" "conv_vae" "dit_ops" "graph_ops" "sampler_ops" "preproc")

# Map an arch key (e.g. sm_120a, sm_120, sm_89, sm_87) to the build directory name.
arch_key_to_dir() {
    case "$1" in
        sm_120a|sm_120) printf 'sm_120' ;;
        sm_89) printf 'sm_89' ;;
        sm_87) printf 'sm_87' ;;
        *) printf '%s' "$1" ;;
    esac
}

arch_dir_to_key() {
    case "$1" in
        sm_120|sm_120a) printf 'sm_120a' ;;
        sm_89) printf 'sm_89' ;;
        sm_87) printf 'sm_87' ;;
        *) printf '%s' "$1" ;;
    esac
}

# Return 0 if a build obj dir name (e.g. sm_120 or sm_87_sm_89_sm_120) contains arch token for ak.
arch_dir_covers_key() {
    local adir="$1"
    local ak="$2"
    local token
    token="$(arch_key_to_dir "${ak}")"
    [[ "${adir}" == "${token}" || "${adir}" =~ ^(.+_)?${token}(_.+)?$ ]]
}

# Find a combined multi-arch diffusion obj dir covering ak (prefers sm_87_sm_89_sm_120).
find_multi_arch_diffusion_dir() {
    local ak="$1"
    local candidate="${REPO_ROOT}/build/obj/sm_87_sm_89_sm_120/diffusion"
    if [[ -d "${candidate}" ]] && arch_dir_covers_key "sm_87_sm_89_sm_120" "${ak}"; then
        printf '%s' "sm_87_sm_89_sm_120"
        return 0
    fi
    local d base
    shopt -s nullglob
    for d in "${REPO_ROOT}"/build/obj/*/diffusion; do
        [[ -d "${d}" ]] || continue
        base="$(basename "$(dirname "${d}")")"
        [[ "${base}" == "$(arch_key_to_dir "${ak}")" ]] && continue
        if [[ "${base}" == *_* ]] && arch_dir_covers_key "${base}" "${ak}"; then
            shopt -u nullglob
            printf '%s' "${base}"
            return 0
        fi
    done
    shopt -u nullglob
    return 1
}

check_resource_stream() {
    local label="$1"
    local default_arch="${2:-unknown}"
    local force_all_hot="${3:-0}"
    local fail_hot=0
    local total_spills=0
    local saw_arch=0
    local rec_type f1 f2 f3 f4 demangled arch fn stack local_bytes fns max_reg max_stack max_local

    while IFS=$'\t' read -r rec_type f1 f2 f3 f4; do
        [[ -n "${rec_type}" ]] || continue
        if [[ "${rec_type}" == "SPILL" ]]; then
            arch="${f1}"
            fn="${f2}"
            stack="${f3}"
            local_bytes="${f4}"
            if command -v c++filt >/dev/null 2>&1; then
                demangled="$(c++filt "${fn}")"
            else
                demangled="${fn}"
            fi
            if [[ "${demangled}" =~ ${PROBE_EXCLUDE_REGEX} ]]; then
                continue
            fi
            total_spills=$((total_spills + 1))
            if [[ "${force_all_hot}" -eq 1 || "${demangled}" =~ ${HOT_KERNEL_REGEX} ]]; then
                printf 'FAIL [hot-spill] %s [%s]: %s STACK:%s LOCAL:%s\n' "${label}" "${arch}" "${demangled}" "${stack}" "${local_bytes}" >&2
                fail_hot=$((fail_hot + 1))
            else
                printf 'WARN [cold-spill] %s [%s]: %s STACK:%s LOCAL:%s\n' "${label}" "${arch}" "${demangled}" "${stack}" "${local_bytes}" >&2
            fi
        elif [[ "${rec_type}" == "ARCH" ]]; then
            saw_arch=1
            arch="${f1}"
            fns="${f2}"
            max_reg="${f3}"
            max_stack="${f4%%/*}"
            max_local="${f4#*/}"
            printf '[ARCH] %s [%s]: %s kernel(s) max_reg=%s STACK:%s LOCAL:%s\n' "${label}" "${arch}" "${fns}" "${max_reg}" "${max_stack}" "${max_local}"
        fi
    done < <(awk -v def_arch="${default_arch}" -v probe_re="${PROBE_MANGLED_REGEX}" '
        /^arch = / {
            cur_arch = $3
            sub(/\r$/, "", cur_arch)
            if (!(cur_arch in seen_arch)) {
                seen_arch[cur_arch] = 1
                arch_order[++n_arch] = cur_arch
            }
            next
        }
        /Function / {
            fn = $2
            sub(/:$/, "", fn)
            if (cur_arch == "") {
                cur_arch = def_arch
                if (!(cur_arch in seen_arch)) {
                    seen_arch[cur_arch] = 1
                    arch_order[++n_arch] = cur_arch
                }
            }
            next
        }
        /(STACK|LOCAL):/ {
            if (cur_arch == "") {
                cur_arch = def_arch
                if (!(cur_arch in seen_arch)) {
                    seen_arch[cur_arch] = 1
                    arch_order[++n_arch] = cur_arch
                }
            }
            st = 0; loc = 0; reg = 0
            for (i = 1; i <= NF; i++) {
                if ($i ~ /^STACK:/) { split($i, a, ":"); st = a[2] + 0 }
                else if ($i ~ /^LOCAL:/) { split($i, a, ":"); loc = a[2] + 0 }
                else if ($i ~ /^REG:/) { split($i, a, ":"); reg = a[2] + 0 }
            }
            if (fn ~ probe_re) next
            arch_fns[cur_arch]++
            if (reg > arch_max_reg[cur_arch]) arch_max_reg[cur_arch] = reg
            if (st > arch_max_stack[cur_arch]) arch_max_stack[cur_arch] = st
            if (loc > arch_max_local[cur_arch]) arch_max_local[cur_arch] = loc
            if (st > 0 || loc > 0) {
                print "SPILL\t" cur_arch "\t" fn "\t" st "\t" loc
            }
        }
        END {
            for (ai = 1; ai <= n_arch; ai++) {
                arch_name = arch_order[ai]
                if (arch_fns[arch_name] + 0 > 0) {
                    print "ARCH\t" arch_name "\t" (arch_fns[arch_name] + 0) "\t" (arch_max_reg[arch_name] + 0) "\t" (arch_max_stack[arch_name] + 0) "/" (arch_max_local[arch_name] + 0)
                }
            }
        }
    ')

    if [[ "${saw_arch}" -eq 0 ]]; then
        echo "FAIL [${label}]: parsed 0 CUDA kernel resource entries" >&2
        return 1
    fi
    if [[ "${fail_hot}" -gt 0 ]]; then
        echo "FAIL [${label}]: ${fail_hot} hot/diffusion kernel(s) with STACK > 0 or LOCAL > 0 (total spills: ${total_spills})" >&2
        return 1
    fi
    echo "[PASS] ${label}: 0 hot/diffusion kernel spills (STACK:0 LOCAL:0, total non-hot spills: ${total_spills})"
    return 0
}

PDL_OBJ_SPECS=(
    "gemv_exl3_wide:gemv/gemv_exl3_wide.o:exl3_gemv_fast_wide:"
    "gemv_exl3_dual:gemv/gemv_exl3_dual.o:exl3_gemv_fast_wide_dual:"
    "moe_exl3_gu_decode:moe/moe_exl3_gu_decode.o:moe_exl3_gate_up_(splitk|swiglu)_kernel:"
    "moe_exl3_dn_decode:moe/moe_exl3_dn_decode.o:moe_exl3_down_accum_kernel:"
)

check_pdl_sass_multi_stream() {
    local label="$1"
    local specs="$2"
    local is_single="${3:-0}"
    local res=""
    res="$(LC_ALL=C awk -v specs="${specs}" '
        BEGIN {
            n_raw = split(specs, raw_specs, "\n")
            for (si = 1; si <= n_raw; si++) {
                if (raw_specs[si] == "") continue
                t1 = index(raw_specs[si], "\t")
                rest = substr(raw_specs[si], t1 + 1)
                t2 = index(rest, "\t")
                ns++
                spec_name[ns] = substr(raw_specs[si], 1, t1 - 1)
                if (t2 > 0) {
                    spec_pat[ns] = substr(rest, 1, t2 - 1)
                    spec_excl[ns] = substr(rest, t2 + 1)
                } else {
                    spec_pat[ns] = rest
                    spec_excl[ns] = ""
                }
                spec_matched[ns] = 0
                spec_fails[ns] = 0
            }
        }
        function hex_to_num(s,    n, i, c, v, out) {
            s = tolower(s)
            sub(/^0x/, "", s)
            n = length(s)
            out = 0
            for (i = 1; i <= n; i++) {
                c = substr(s, i, 1)
                v = index("0123456789abcdef", c) - 1
                if (v >= 0) out = out * 16 + v
            }
            return out
        }
        function find_target_idx(tgt,    lo, hi, mid, ans, i) {
            if (addrs_sorted) {
                lo = 1
                hi = n_inst
                ans = 0
                while (lo <= hi) {
                    mid = int((lo + hi) / 2)
                    if (inst_addr[mid] >= tgt) {
                        ans = mid
                        hi = mid - 1
                    } else {
                        lo = mid + 1
                    }
                }
                return ans
            }
            for (i = 1; i <= n_inst; i++) {
                if (inst_addr[i] == tgt) return i
            }
            return 0
        }
        function push_q(nxt, qt) {
            if (nxt > 0 && nxt <= n_inst && !visited[nxt]) {
                visited[nxt] = 1
                q[++qt] = nxt
            }
            return qt
        }
        function eval_fn_cfg(    qh, qt, idx, is_false_pred, is_uncond, pred, txt, op_t, tgt_n, seen_acq, pre_ldg, k, si) {
            if (n_inst == 0) return
            delete visited
            delete q
            qh = 1
            qt = 1
            q[qt] = 1
            visited[1] = 1
            seen_acq = 0
            pre_ldg = 0
            while (qh <= qt) {
                idx = q[qh++]
                txt = inst_text[idx]
                pred = inst_pred[idx]
                is_false_pred = (pred == "@!PT") ? 1 : 0
                is_uncond = (pred == "" || pred == "@PT") ? 1 : 0
                if (is_false_pred) {
                    qt = push_q(idx + 1, qt)
                    continue
                }
                if (txt ~ /(^|[ \t;])ACQBULK([.; \t]|$)/) {
                    seen_acq = 1
                    if (pre_ldg > 0) break
                    if (is_uncond) continue
                } else if (txt ~ /(^|[ \t;])LDG(\.|[ \t])/) {
                    pre_ldg++
                    if (seen_acq) break
                }
                if (txt ~ /(^|[ \t;])(EXIT|RET|TRAP|BRK)([.; \t]|$)/ && is_uncond) continue
                if (match(txt, /(^|[ \t;])BRA([.A-Za-z0-9_]*)[ \t]+0x[0-9a-fA-F]+/)) {
                    op_t = substr(txt, RSTART, RLENGTH)
                    match(op_t, /0x[0-9a-fA-F]+/)
                    tgt_n = hex_to_num(substr(op_t, RSTART, RLENGTH))
                    qt = push_q(find_target_idx(tgt_n), qt)
                    if (!is_uncond) qt = push_q(idx + 1, qt)
                    continue
                }
                qt = push_q(idx + 1, qt)
            }
            if (seen_acq) {
                for (k = 1; k <= n_match_specs; k++) {
                    si = fn_specs[k]
                    spec_matched[si]++
                    if (pre_ldg == 0) {
                        print "FAIL\t" spec_name[si] "\t" cur_fn "\tpre_acqbulk_ldg=0"
                        spec_fails[si]++
                    }
                }
            }
        }
        function reset_fn(fn_name,    si) {
            cur_fn = fn_name
            n_match_specs = 0
            delete fn_specs
            for (si = 1; si <= ns; si++) {
                if (cur_fn ~ spec_pat[si] && (spec_excl[si] == "" || cur_fn !~ spec_excl[si])) {
                    fn_specs[++n_match_specs] = si
                }
            }
            in_fn = (n_match_specs > 0) ? 1 : 0
            n_inst = 0
            addrs_sorted = 1
            delete inst_text
            delete inst_pred
            delete inst_addr
        }
        /Function :/ {
            if (in_fn) eval_fn_cfg()
            reset_fn($3)
            next
        }
        in_fn {
            if (!index($0, "ACQBULK") && !index($0, "LDG") && !index($0, "BRA") && !index($0, "EXIT") && !index($0, "RET") && !index($0, "TRAP") && !index($0, "BRK")) next
            line = $0
            sub(/\r$/, "", line)
            addr_n = -1
            if (match(line, /\/\*[0-9a-fA-F]+\*\//)) {
                addr_n = hex_to_num(substr(line, RSTART + 2, RLENGTH - 4))
                line = substr(line, RSTART + RLENGTH)
            }
            gsub(/^[ \t]+|[ \t]+$/, "", line)
            if (line == "" || line ~ /^\/\// || line ~ /^\./) next
            pred = ""
            if (match(line, /^@!?[A-Za-z0-9_]+/)) {
                pred = substr(line, RSTART, RLENGTH)
                line = substr(line, RSTART + RLENGTH)
                gsub(/^[ \t]+/, "", line)
            }
            n_inst++
            inst_text[n_inst] = line
            inst_pred[n_inst] = pred
            inst_addr[n_inst] = addr_n
            if (addr_n < 0 || (n_inst > 1 && addr_n <= inst_addr[n_inst - 1])) {
                addrs_sorted = 0
            }
        }
        END {
            if (in_fn) eval_fn_cfg()
            for (si = 1; si <= ns; si++) {
                print "SUMMARY\t" spec_name[si] "\t" (spec_matched[si] + 0) "\t" (spec_fails[si] + 0)
            }
        }
    ')"

    local rc=0 rec sname matched fails tag fn reason
    while IFS=$'\t' read -r rec sname matched fails; do
        [[ "${rec}" == "SUMMARY" ]] || continue
        if [[ "${is_single}" -eq 1 ]]; then
            tag="${label}"
        else
            tag="${label}:${sname}"
        fi
        if [[ "${matched}" -eq 0 ]]; then
            echo "FAIL [${tag}]: no sm_120a ACQBULK functions matched" >&2
            rc=1
        elif [[ "${fails}" -gt 0 ]]; then
            while IFS=$'\t' read -r _ f_spec fn reason; do
                [[ "${f_spec}" == "${sname}" ]] || continue
                echo "FAIL [pdl-prefetch] ${tag} ${fn} (${reason})" >&2
            done < <(printf '%s\n' "${res}" | awk -F'\t' '$1 == "FAIL" {print $0}')
            rc=1
        else
            echo "[PASS] ${tag}: ${matched} sm_120a PDL kernel instance(s) verified pre-ACQBULK LDG > 0"
        fi
    done <<< "${res}"
    return "${rc}"
}

check_pdl_sass_stream() {
    local label="$1"
    local target_regex="$2"
    check_pdl_sass_multi_stream "${label}" "${label}"$'\t'"${target_regex}"$'\t'"" 1
}

CUDA_XRAY_BIN="${CUDA_XRAY_BIN:-$(command -v cuda-xray 2>/dev/null || true)}"
DEFAULT_HOT_CU_FILES=(
    "kernels/cuda/gemv/gemv_exl3_fast_wk8_small.cu"
    "kernels/cuda/gemv/gemv_exl3_wide.cu"
    "kernels/cuda/gemv/gemv_exl3_dual.cu"
    "kernels/cuda/gemv/gemv_exl3_qkv.cu"
    "kernels/cuda/gemv/gemv_exl3_had_dispatch.cu"
    "kernels/cuda/gemv/gemv_had128_exl3_unembed.cu"
)
DEFAULT_DIFFUSION_CU_FILES=(
    "kernels/cuda/diffusion/attn_fa3_sage2.cu"
    "kernels/cuda/diffusion/sota_ops.cu"
    "kernels/cuda/diffusion/conv_vae.cu"
    "kernels/cuda/diffusion/dit_ops.cu"
    "kernels/cuda/diffusion/graph_ops.cu"
    "kernels/cuda/diffusion/sampler_ops.cu"
    "kernels/cuda/diffusion/preproc.cu"
)

check_cu_xray() {
    local cu_path="$1"
    local arch_key="${2:-sm_120a}"
    local full_path="${cu_path}"
    if [[ "${full_path}" != /* ]]; then
        full_path="${REPO_ROOT}/${cu_path}"
    fi
    if [[ ! -f "${full_path}" ]]; then
        echo "FAIL [cuda-xray]: file not found: ${cu_path}" >&2
        return 1
    fi
    if [[ ! -x "${CUDA_XRAY_BIN}" ]]; then
        echo "FATAL: cuda-xray not found at ${CUDA_XRAY_BIN}" >&2
        return 2
    fi
    if ! command -v jq >/dev/null 2>&1; then
        echo "FATAL: jq not found in PATH" >&2
        return 2
    fi

    local tmp_json
    tmp_json="$(mktemp /tmp/cuda_xray_check_XXXXXX.json)"
    if ! CUDA_VISIBLE_DEVICES="" "${CUDA_XRAY_BIN}" analyze "${full_path}" \
        --arch "${arch_key}" \
        --block-threads 128 \
        -I "${REPO_ROOT}/kernels/include" \
        -I "${REPO_ROOT}/kernels/cuda" \
        --nvcc-flag=-std=c++20 \
        --out "${tmp_json}" >/dev/null; then
        rm -f "${tmp_json}"
        echo "FAIL [cuda-xray]: analyze failed on ${cu_path} [${arch_key}]" >&2
        return 1
    fi

    local total_kernels spill_count
    total_kernels="$(jq '.kernels | length' "${tmp_json}")"
    spill_count="$(jq '[.kernels[] | select((.spill_stores // 0) > 0 or (.spill_loads // 0) > 0)] | length' "${tmp_json}")"

    if [[ "${spill_count}" -gt 0 ]]; then
        jq -r --arg ak "${arch_key}" '.kernels[] | select((.spill_stores // 0) > 0 or (.spill_loads // 0) > 0) | "FAIL [cuda-xray-spill] [\($ak)] \(.kernel) regs=\(.registers) spill_stores=\(.spill_stores) spill_loads=\(.spill_loads) occ=\(.occupancy.theoretical_occupancy_pct)%"' "${tmp_json}" >&2
        rm -f "${tmp_json}"
        echo "FAIL [${cu_path}] [${arch_key}]: ${spill_count}/${total_kernels} kernel(s) with register spills" >&2
        return 1
    fi

    local max_regs
    max_regs="$(jq '[.kernels[].registers // 0] | max // 0' "${tmp_json}")"
    rm -f "${tmp_json}"
    echo "[PASS] ${cu_path} [${arch_key}]: 0/${total_kernels} kernel spills (max_regs=${max_regs}, STACK:0 LOCAL:0)"
    return 0
}

SELF_TEST=0
REPORT_ONLY=0
XRAY_MODE=0
DIFFUSION_ONLY=0
ARCH_KEYS=()
TARGETS=()
CU_TARGETS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --self-test) SELF_TEST=1; shift ;;
        --report-only) REPORT_ONLY=1; shift ;;
        --cuda-xray) XRAY_MODE=1; shift ;;
        --diffusion|--diffusion-only) DIFFUSION_ONLY=1; shift ;;
        --arch-key)
            [[ -n "${2:-}" ]] || { echo "FATAL: --arch-key requires a value (sm_87|sm_89|sm_120a)" >&2; exit 2; }
            IFS=',' read -r -a _split_ak <<< "$2"
            for _ak in "${_split_ak[@]}"; do
                [[ -n "${_ak}" ]] && ARCH_KEYS+=("${_ak}")
            done
            shift 2
            ;;
        -h|--help)
            echo "Usage: check_kernel_spills.sh [--self-test] [--report-only] [--cuda-xray] [--diffusion] [--arch-key <sm_87|sm_89|sm_120a>] [path/to/libes_kernels.so | path/to/*.o | path/to/kernel.cu ...]"
            exit 0
            ;;
        *.cu)
            XRAY_MODE=1
            CU_TARGETS+=("$1")
            shift
            ;;
        *) TARGETS+=("$1"); shift ;;
    esac
done

if [[ "${SELF_TEST}" -eq 1 ]]; then
    clean_res=$'arch = sm_120a\nFunction _Z20moe_exl3_down_accumv:\n  REG:64 STACK:0 SHARED:1024 LOCAL:0\n'
    bad_stack=$'arch = sm_120a\nFunction _Z20moe_exl3_down_accumv:\n  REG:64 STACK:16 SHARED:1024 LOCAL:0\n'
    bad_local=$'arch = sm_89\nFunction _Z24conv2d_3x3_s1_bf16_kernv:\n  REG:48 STACK:0 SHARED:1024 LOCAL:32\n'
    bad_diff=$'arch = sm_87\nFunction _Z22fa3_bf16_3stage_kernelv:\n  REG:96 STACK:8 SHARED:4096 LOCAL:0\n'
    multi_arch=$'arch = sm_87\nFunction _Z22fa3_bf16_3stage_kernelv:\n  REG:80 STACK:0 SHARED:4096 LOCAL:0\narch = sm_89\nFunction _Z25sage_attn2_3stage_kernelv:\n  REG:88 STACK:0 SHARED:4096 LOCAL:0\narch = sm_120a\nFunction _Z25svdquant_w4a4_dp4a_kernelv:\n  REG:72 STACK:0 SHARED:4096 LOCAL:0\n'
    clean_sass=$'\t\tFunction : _Z26moe_exl3_down_accum_kernelv\n        /*0040*/ LDG.E.NA.LTC256B.128 R4, desc[UR4][R2.64] ;\n        /*0080*/ ACQBULK ;\n'
    bad_sass=$'\t\tFunction : _Z26moe_exl3_down_accum_kernelv\n        /*0040*/ MOV R4, RZ ;\n        /*0080*/ ACQBULK ;\n'

    printf '%s' "${clean_res}" | check_resource_stream "self-test-clean" >/dev/null
    if printf '%s' "${bad_stack}" | check_resource_stream "self-test-stack-spill" >/dev/null 2>&1; then
        echo "FAIL: self-test RED STACK spill sabotage arm did not trigger" >&2
        exit 1
    fi
    if printf '%s' "${bad_local}" | check_resource_stream "self-test-local-spill" >/dev/null 2>&1; then
        echo "FAIL: self-test RED LOCAL spill sabotage arm did not trigger" >&2
        exit 1
    fi
    if printf '%s' "${bad_diff}" | check_resource_stream "self-test-diff-spill" >/dev/null 2>&1; then
        echo "FAIL: self-test RED diffusion (fa3_bf16_3stage_kernel) spill sabotage arm did not trigger" >&2
        exit 1
    fi
    multi_out="$(printf '%s' "${multi_arch}" | check_resource_stream "self-test-multi-arch")"
    for ak in sm_87 sm_89 sm_120a; do
        if ! printf '%s\n' "${multi_out}" | grep -q "\[${ak}\].*STACK:0 LOCAL:0"; then
            echo "FAIL: self-test multi-arch output missing STACK:0 LOCAL:0 for ${ak}" >&2
            printf '%s\n' "${multi_out}" >&2
            exit 1
        fi
    done
    bad_unlisted_diff=$'arch = sm_89\nFunction _Z19custom_diff_mysteryv:\n  REG:64 STACK:8 SHARED:0 LOCAL:0\n'
    if printf '%s' "${bad_unlisted_diff}" | check_resource_stream "self-test-unlisted-diff" "sm_89" 1 >/dev/null 2>&1; then
        echo "FAIL: self-test RED unlisted diffusion kernel spill (force_all_hot=1) did not trigger" >&2
        exit 1
    fi
    printf '%s' "${clean_sass}" | check_pdl_sass_stream "self-test-pdl-clean" "moe_exl3_down_accum_kernel" >/dev/null
    if printf '%s' "${bad_sass}" | check_pdl_sass_stream "self-test-pdl-bad" "moe_exl3_down_accum_kernel" >/dev/null 2>&1; then
        echo "FAIL: self-test RED PDL sabotage arm did not trigger" >&2
        exit 1
    fi
    # Exact anchored probe exemption tests
    exact_probe=$'arch = sm_120a\nFunction _Z32es_zero_stack_spill_probe_kernelPii:\n  REG:64 STACK:8 SHARED:0 LOCAL:0\nFunction _Z20moe_exl3_down_accumv:\n  REG:64 STACK:0 SHARED:0 LOCAL:0\n'
    spoof_probe_suf=$'arch = sm_120a\nFunction _Z37es_zero_stack_spill_probe_kernel_evilPii:\n  REG:64 STACK:8 SHARED:0 LOCAL:0\n'
    spoof_probe_pre=$'arch = sm_120a\nFunction fake_es_zero_stack_spill_probe_kernel:\n  REG:64 STACK:0 SHARED:0 LOCAL:8\n'
    printf '%s' "${exact_probe}" | check_resource_stream "self-test-exact-probe" "sm_120a" 1 >/dev/null
    if printf '%s' "${spoof_probe_suf}" | check_resource_stream "self-test-spoof-probe-suf" "sm_120a" 1 >/dev/null 2>&1; then
        echo "FAIL: self-test RED spoofed suffix probe name was wrongly exempted" >&2
        exit 1
    fi
    if printf '%s' "${spoof_probe_pre}" | check_resource_stream "self-test-spoof-probe-pre" "sm_120a" 1 >/dev/null 2>&1; then
        echo "FAIL: self-test RED spoofed prefix probe name was wrongly exempted" >&2
        exit 1
    fi
    # PDL CFG reachability sabotage tests (unreachable LDG after BRA/EXIT or @!PT)
    pdl_bra_skip=$'\t\tFunction : _Z26moe_exl3_down_accum_kernelv\n        /*0020*/ BRA 0x0080 ;\n        /*0040*/ LDG.E.NA.LTC256B.128 R4, desc[UR4][R2.64] ;\n        /*0080*/ ACQBULK ;\n'
    pdl_false_pred=$'\t\tFunction : _Z26moe_exl3_down_accum_kernelv\n        /*0040*/ @!PT LDG.E.NA.LTC256B.128 R4, desc[UR4][R2.64] ;\n        /*0080*/ ACQBULK ;\n'
    pdl_after_exit=$'\t\tFunction : _Z26moe_exl3_down_accum_kernelv\n        /*0020*/ EXIT ;\n        /*0040*/ LDG.E.NA.LTC256B.128 R4, desc[UR4][R2.64] ;\n        /*0080*/ ACQBULK ;\n'
    pdl_cond_bra_ok=$'\t\tFunction : _Z26moe_exl3_down_accum_kernelv\n        /*0020*/ @P0 BRA 0x00c0 ;\n        /*0040*/ LDG.E.NA.LTC256B.128 R4, desc[UR4][R2.64] ;\n        /*0080*/ ACQBULK ;\n        /*00c0*/ EXIT ;\n'
    if printf '%s' "${pdl_bra_skip}" | check_pdl_sass_stream "self-test-pdl-bra-skip" "moe_exl3_down_accum_kernel" >/dev/null 2>&1; then
        echo "FAIL: self-test RED PDL BRA-skipped unreachable LDG did not trigger" >&2
        exit 1
    fi
    if printf '%s' "${pdl_false_pred}" | check_pdl_sass_stream "self-test-pdl-false-pred" "moe_exl3_down_accum_kernel" >/dev/null 2>&1; then
        echo "FAIL: self-test RED PDL @!PT LDG did not trigger" >&2
        exit 1
    fi
    if printf '%s' "${pdl_after_exit}" | check_pdl_sass_stream "self-test-pdl-after-exit" "moe_exl3_down_accum_kernel" >/dev/null 2>&1; then
        echo "FAIL: self-test RED PDL post-EXIT unreachable LDG did not trigger" >&2
        exit 1
    fi
    printf '%s' "${pdl_cond_bra_ok}" | check_pdl_sass_stream "self-test-pdl-cond-bra-ok" "moe_exl3_down_accum_kernel" >/dev/null
    # Multi-arch directory matching checks (positive + sabotage RED)
    for ak in sm_87 sm_89 sm_120a; do
        if ! arch_dir_covers_key "sm_87_sm_89_sm_120" "${ak}"; then
            echo "FAIL: self-test multi-arch dir sm_87_sm_89_sm_120 should cover ${ak}" >&2
            exit 1
        fi
        if ! arch_dir_covers_key "$(arch_key_to_dir "${ak}")" "${ak}"; then
            echo "FAIL: self-test single-arch dir should cover ${ak}" >&2
            exit 1
        fi
    done
    if arch_dir_covers_key "sm_87_sm_89" "sm_120a"; then
        echo "FAIL: self-test RED sm_87_sm_89 wrongly matched sm_120a" >&2
        exit 1
    fi
    if arch_dir_covers_key "sm_1200" "sm_120a"; then
        echo "FAIL: self-test RED sm_1200 wrongly matched sm_120a" >&2
        exit 1
    fi
    # Multi-stream single-pass PDL check (positive + sabotage RED ensuring wide excludes dual)
    multi_pdl_ok=$'\t\tFunction : _Z26exl3_gemv_fast_wide_kernelv\n        /*0040*/ LDG.E.128 R4, [R2] ;\n        /*0080*/ ACQBULK ;\n\t\tFunction : _Z31exl3_gemv_fast_wide_dual_kernelv\n        /*0040*/ LDG.E.128 R4, [R2] ;\n        /*0080*/ ACQBULK ;\n'
    multi_pdl_dual_bad=$'\t\tFunction : _Z26exl3_gemv_fast_wide_kernelv\n        /*0040*/ LDG.E.128 R4, [R2] ;\n        /*0080*/ ACQBULK ;\n\t\tFunction : _Z31exl3_gemv_fast_wide_dual_kernelv\n        /*0040*/ MOV R4, RZ ;\n        /*0080*/ ACQBULK ;\n'
    multi_pdl_specs=$'gemv_exl3_wide\texl3_gemv_fast_wide\texl3_gemv_fast_wide_dual\ngemv_exl3_dual\texl3_gemv_fast_wide_dual\t'
    multi_pdl_out="$(printf '%s' "${multi_pdl_ok}" | check_pdl_sass_multi_stream "self-test-multi-pdl" "${multi_pdl_specs}")"
    if ! printf '%s\n' "${multi_pdl_out}" | grep -q "\[PASS\] self-test-multi-pdl:gemv_exl3_wide: 1 "; then
        echo "FAIL: self-test multi-stream PDL wide count mismatch" >&2
        printf '%s\n' "${multi_pdl_out}" >&2
        exit 1
    fi
    if printf '%s' "${multi_pdl_dual_bad}" | check_pdl_sass_multi_stream "self-test-multi-pdl-bad" "${multi_pdl_specs}" >/dev/null 2>&1; then
        echo "FAIL: self-test RED multi-stream PDL dual sabotage arm did not trigger" >&2
        exit 1
    fi
    echo "[PASS] check_kernel_spills.sh --self-test (7 GREEN incl. sm_87/sm_89/sm_120a + multi-arch dir + exact probe + cond BRA + multi-pdl + 13 RED sabotage arms)"
    exit 0
fi

if [[ "${XRAY_MODE}" -eq 1 ]]; then
    if [[ "${#CU_TARGETS[@]}" -eq 0 ]]; then
        if [[ "${DIFFUSION_ONLY}" -eq 1 ]]; then
            CU_TARGETS=("${DEFAULT_DIFFUSION_CU_FILES[@]}")
        else
            CU_TARGETS=("${DEFAULT_HOT_CU_FILES[@]}" "${DEFAULT_DIFFUSION_CU_FILES[@]}")
        fi
    fi
    if [[ "${#ARCH_KEYS[@]}" -eq 0 ]]; then
        ARCH_KEYS=("${ALL_ARCH_KEYS[@]}")
    fi
    overall_rc=0
    for ak in "${ARCH_KEYS[@]}"; do
        for cu in "${CU_TARGETS[@]}"; do
            if ! check_cu_xray "${cu}" "${ak}"; then
                overall_rc=1
            fi
        done
    done
    exit "${overall_rc}"
fi

CUOBJDUMP="$(find_cuobjdump)" || {
    echo "FATAL: cuobjdump not found in PATH or standard CUDA install directories" >&2
    exit 2
}

overall_rc=0
diffusion_cu_has_global() {
    local base="$1"
    local cu_file="${REPO_ROOT}/kernels/cuda/diffusion/${base}.cu"
    # Fail closed if the matching .cu source file is absent.
    if [[ ! -f "${cu_file}" ]]; then
        return 0
    fi
    if [[ ! -r "${cu_file}" ]]; then
        echo "FAIL [diffusion_cu_has_global]: cannot read ${cu_file}" >&2
        return 2
    fi
    local awk_rc=0
    LC_ALL=C awk '
        BEGIN {
            in_block = 0
        }
        {
            line = $0
            if (in_block) {
                end_pos = index(line, "*/")
                if (end_pos == 0) next
                line = substr(line, end_pos + 2)
                in_block = 0
            }
            while ((start_pos = index(line, "/*")) > 0) {
                rest = substr(line, start_pos + 2)
                end_pos = index(rest, "*/")
                if (end_pos == 0) {
                    line = substr(line, 1, start_pos - 1)
                    in_block = 1
                    break
                }
                line = substr(line, 1, start_pos - 1) " " substr(rest, end_pos + 2)
            }
            sub(/\/\/.*/, "", line)
            if (line ~ /(^|[^A-Za-z0-9_])__global__([^A-Za-z0-9_]|$)/) {
                found = 1
                exit 0
            }
        }
        END {
            exit (found ? 0 : 1)
        }
    ' "${cu_file}" || awk_rc=$?
    if [[ "${awk_rc}" -eq 0 ]]; then
        return 0
    elif [[ "${awk_rc}" -eq 1 ]]; then
        return 1
    fi
    echo "FAIL [diffusion_cu_has_global]: awk parse/read error (rc=${awk_rc}) on ${cu_file}" >&2
    return 2
}

check_one_diffusion_obj() {
    local obj="$1"
    local rel_obj="$2"
    local ak="$3"
    local require_arches="$4"
    local out="" req_ak
    local -a req_list=()
    if [[ -n "${require_arches}" ]]; then
        read -r -a req_list <<< "${require_arches}"
    fi
    if ! out="$("${CUOBJDUMP}" --dump-resource-usage "${obj}" | check_resource_stream "${rel_obj}" "${ak}" 1)"; then
        if [[ -n "${out}" ]]; then
            printf '%s\n' "${out}"
        fi
        return 1
    fi
    printf '%s\n' "${out}"
    if [[ "${#req_list[@]}" -gt 0 ]]; then
        for req_ak in "${req_list[@]}"; do
            if ! printf '%s\n' "${out}" | grep -q "\[${req_ak}\]"; then
                echo "FAIL [${rel_obj}]: missing expected arch [${req_ak}] in fatbin" >&2
                return 1
            fi
        done
    fi
    return 0
}

check_diffusion_obj_dir() {
    local adir="$1"
    local ak="$2"
    local strict_missing="$3"
    local fallback_adir="${4:-}"
    local require_arches="${5:-}"
    local diff_obj_dir="${REPO_ROOT}/build/obj/${adir}/diffusion"
    if [[ ! -d "${diff_obj_dir}" ]]; then
        echo "MISSING [${ak}]: diffusion obj dir not built: build/obj/${adir}/diffusion"
        [[ "${strict_missing}" -eq 1 ]] && return 1
        return 0
    fi
    local mod obj rc=0 extra_obj extra_base listed
    local -a work_objs=()
    local -a work_rels=()
    for mod in "${DIFFUSION_MODULES[@]}"; do
        obj="${diff_obj_dir}/${mod}.o"
        if [[ ! -f "${obj}" ]]; then
            [[ -n "${fallback_adir}" && -f "${REPO_ROOT}/build/obj/${fallback_adir}/diffusion/${mod}.o" ]] && continue
            echo "MISSING [${ak}]: diffusion module object not built: build/obj/${adir}/diffusion/${mod}.o"
            [[ "${strict_missing}" -eq 1 ]] && rc=1
            continue
        fi
        work_objs+=("${obj}")
        work_rels+=("build/obj/${adir}/diffusion/${mod}.o")
    done
    # Also enforce EVERY other .o with __global__ kernels in build/obj/${adir}/diffusion/ as hot.
    shopt -s nullglob
    for extra_obj in "${diff_obj_dir}"/*.o; do
        extra_base="$(basename "${extra_obj}" .o)"
        [[ " ${DIFFUSION_MODULES[*]} " == *" ${extra_base} "* ]] && continue
        local g_rc=0
        diffusion_cu_has_global "${extra_base}" || g_rc=$?
        if [[ "${g_rc}" -eq 1 ]]; then
            echo "[INFO] build/obj/${adir}/diffusion/${extra_base}.o: host-only (0 __global__ in kernels/cuda/diffusion/${extra_base}.cu)"
            continue
        elif [[ "${g_rc}" -ne 0 ]]; then
            echo "FAIL [${ak}]: failed to scan kernels/cuda/diffusion/${extra_base}.cu (rc=${g_rc})" >&2
            rc=1
            continue
        fi
        work_objs+=("${extra_obj}")
        work_rels+=("build/obj/${adir}/diffusion/${extra_base}.o")
    done
    shopt -u nullglob
    [[ "${#work_objs[@]}" -eq 0 ]] && return "${rc}"
    local tmp_dir idx
    tmp_dir="$(mktemp -d /tmp/es_spills_diff_XXXXXX)"
    TMP_DIRS+=("${tmp_dir}")
    local -a pids=()
    for idx in "${!work_objs[@]}"; do
        (check_one_diffusion_obj "${work_objs[${idx}]}" "${work_rels[${idx}]}" "${ak}" "${require_arches}") >"${tmp_dir}/${idx}.out" 2>"${tmp_dir}/${idx}.err" &
        pids+=("$!")
    done
    drain_parallel_logs "${tmp_dir}" "${pids[@]}" || rc=1
    return "${rc}"
}

if [[ "${DIFFUSION_ONLY}" -eq 1 ]]; then
    [[ "${#ARCH_KEYS[@]}" -eq 0 ]] && ARCH_KEYS=("${ALL_ARCH_KEYS[@]}")
    strict_miss=1
    [[ "${REPORT_ONLY}" -eq 1 ]] && strict_miss=0
    found_any=0
    checked_multi_dirs="|"
    for ak in "${ARCH_KEYS[@]}"; do
        adir="$(arch_key_to_dir "${ak}")"
        multi_adir="$(find_multi_arch_diffusion_dir "${ak}" || true)"
        if [[ -d "${REPO_ROOT}/build/obj/${adir}/diffusion" ]]; then
            found_any=1
            check_diffusion_obj_dir "${adir}" "${ak}" "${strict_miss}" "${multi_adir}" || overall_rc=1
            if [[ -n "${multi_adir}" && "${checked_multi_dirs}" != *"|${multi_adir}|"* ]]; then
                checked_multi_dirs+="${multi_adir}|"
                check_diffusion_obj_dir "${multi_adir}" "${ak}" "${strict_miss}" "" "${ak}" || overall_rc=1
            fi
        elif [[ -n "${multi_adir}" ]]; then
            found_any=1
            if [[ "${checked_multi_dirs}" != *"|${multi_adir}|"* ]]; then
                checked_multi_dirs+="${multi_adir}|"
                check_diffusion_obj_dir "${multi_adir}" "${ak}" "${strict_miss}" "" "${ak}" || overall_rc=1
            fi
        elif [[ -f "${REPO_ROOT}/build/lib/${adir}/libes_kernels.so" ]]; then
            found_any=1
            "${CUOBJDUMP}" --dump-resource-usage "${REPO_ROOT}/build/lib/${adir}/libes_kernels.so" | check_resource_stream "build/lib/${adir}/libes_kernels.so" "${ak}" 1 || overall_rc=1
            echo "MISSING [${ak}]: build/obj/${adir}/diffusion directory absent (only libes_kernels.so checked)" >&2
            [[ "${strict_miss}" -eq 1 ]] && overall_rc=1
        else
            echo "MISSING [${ak}]: no build/obj/${adir}/diffusion/*.o or build/lib/${adir}/libes_kernels.so found" >&2
            [[ "${strict_miss}" -eq 1 ]] && overall_rc=1
        fi
    done
    if [[ "${found_any}" -eq 0 && "${REPORT_ONLY}" -eq 0 ]]; then
        echo "FATAL: no diffusion kernel artifacts found for requested arch key(s): ${ARCH_KEYS[*]}" >&2
        exit 2
    fi
    exit "${overall_rc}"
fi

if [[ "${#TARGETS[@]}" -eq 0 ]]; then
    strict_miss=1
    [[ "${REPORT_ONLY}" -eq 1 ]] && strict_miss=0
    checked_multi_dirs="|"
    if [[ "${#ARCH_KEYS[@]}" -gt 0 ]]; then
        for ak in "${ARCH_KEYS[@]}"; do
            adir="$(arch_key_to_dir "${ak}")"
            lib="${REPO_ROOT}/build/lib/${adir}/libes_kernels.so"
            multi_adir="$(find_multi_arch_diffusion_dir "${ak}" || true)"
            if [[ -f "${lib}" ]]; then
                TARGETS+=("${lib}")
            elif [[ -n "${multi_adir}" && -f "${REPO_ROOT}/build/lib/${multi_adir}/libes_kernels.so" ]]; then
                multi_lib="${REPO_ROOT}/build/lib/${multi_adir}/libes_kernels.so"
                [[ " ${TARGETS[*]} " != *" ${multi_lib} "* ]] && TARGETS+=("${multi_lib}")
            fi
            if [[ -d "${REPO_ROOT}/build/obj/${adir}/diffusion" ]]; then
                check_diffusion_obj_dir "${adir}" "${ak}" "${strict_miss}" "${multi_adir}" || overall_rc=1
            elif [[ -n "${multi_adir}" ]]; then
                if [[ "${checked_multi_dirs}" != *"|${multi_adir}|"* ]]; then
                    checked_multi_dirs+="${multi_adir}|"
                    check_diffusion_obj_dir "${multi_adir}" "${ak}" "${strict_miss}" "" "${ak}" || overall_rc=1
                fi
            else
                echo "MISSING [${ak}]: build/obj/${adir}/diffusion not built on disk" >&2
                [[ "${strict_miss}" -eq 1 ]] && overall_rc=1
            fi
            if [[ ! -f "${lib}" && ! -d "${REPO_ROOT}/build/obj/${adir}/diffusion" && -z "${multi_adir}" ]]; then
                echo "FAIL [${ak}]: no build/lib/${adir}/libes_kernels.so or build/obj/${adir}/diffusion/*.o found" >&2
                [[ "${strict_miss}" -eq 1 ]] && overall_rc=1
            fi
        done
    else
        shopt -s nullglob
        TARGETS=("${REPO_ROOT}"/build/lib/*/libes_kernels.so)
        shopt -u nullglob
        multi_combined="${REPO_ROOT}/build/obj/sm_87_sm_89_sm_120/diffusion"
        combined_ok=0
        if [[ -d "${multi_combined}" ]]; then
            combined_ok=1
            check_diffusion_obj_dir "sm_87_sm_89_sm_120" "sm_87" "${strict_miss}" "" "${ALL_ARCH_KEYS[*]}" || overall_rc=1
        fi
        for ak in "${ALL_ARCH_KEYS[@]}"; do
            adir="$(arch_key_to_dir "${ak}")"
            if [[ "${combined_ok}" -eq 1 ]]; then
                multi_adir="sm_87_sm_89_sm_120"
            else
                multi_adir="$(find_multi_arch_diffusion_dir "${ak}" || true)"
            fi
            if [[ -d "${REPO_ROOT}/build/obj/${adir}/diffusion" ]]; then
                check_diffusion_obj_dir "${adir}" "${ak}" "${strict_miss}" "${multi_adir}" || overall_rc=1
            elif [[ -n "${multi_adir}" ]]; then
                if [[ "${combined_ok}" -eq 0 && "${checked_multi_dirs}" != *"|${multi_adir}|"* ]]; then
                    checked_multi_dirs+="${multi_adir}|"
                    check_diffusion_obj_dir "${multi_adir}" "${ak}" "${strict_miss}" "" "${ak}" || overall_rc=1
                fi
            else
                echo "MISSING [arch-coverage] ${ak}: build/obj/${adir}/diffusion not built on disk" >&2
                [[ "${strict_miss}" -eq 1 ]] && overall_rc=1
            fi
        done
    fi
fi

if [[ "${#TARGETS[@]}" -eq 0 && "${overall_rc}" -eq 0 ]]; then
    echo "FATAL: no build/lib/*/libes_kernels.so artifacts found" >&2
    exit 2
fi

check_one_target() {
    local bin="$1"
    local rc=0
    if [[ ! -f "${bin}" ]]; then
        echo "FAIL: target artifact not found: ${bin}" >&2
        return 1
    fi
    local abs_bin rel res_out="" obj_dir="" all_objs_present=1 spec sname srel spat sexcl sobj
    abs_bin="$(cd "$(dirname "${bin}")" && pwd)/$(basename "${bin}")"
    rel="${bin#"${REPO_ROOT}/"}"
    if ! res_out="$("${CUOBJDUMP}" --dump-resource-usage "${bin}" | check_resource_stream "${rel}")"; then
        if [[ -n "${res_out}" ]]; then
            printf '%s\n' "${res_out}"
        fi
        rc=1
    else
        printf '%s\n' "${res_out}"
    fi
    # Check pre-ACQBULK LDG > 0 on sm_120a PDL kernels if this binary contains sm_120a code.
    # Reuse the parsed resource-usage output instead of invoking a separate cuobjdump --list-elf pass.
    if [[ "${res_out}" != *"[sm_120a]"* ]]; then
        return "${rc}"
    fi
    if [[ "${abs_bin}" == "${REPO_ROOT}/build/lib/"*/libes_kernels.so ]]; then
        obj_dir="${REPO_ROOT}/build/obj/$(basename "$(dirname "${abs_bin}")")"
        for spec in "${PDL_OBJ_SPECS[@]}"; do
            IFS=':' read -r sname srel spat sexcl <<< "${spec}"
            if [[ ! -f "${obj_dir}/${srel}" ]]; then
                all_objs_present=0
                break
            fi
        done
    else
        all_objs_present=0
    fi
    if [[ "${all_objs_present}" -eq 1 ]]; then
        local pdl_tmp idx
        pdl_tmp="$(mktemp -d /tmp/es_spills_pdl_XXXXXX)"
        TMP_DIRS+=("${pdl_tmp}")
        local -a pdl_pids=()
        idx=0
        for spec in "${PDL_OBJ_SPECS[@]}"; do
            IFS=':' read -r sname srel spat sexcl <<< "${spec}"
            sobj="${obj_dir}/${srel}"
            (
                "${CUOBJDUMP}" --dump-sass -arch sm_120a "${sobj}" | check_pdl_sass_stream "${rel}:${sname}" "${spat}"
            ) >"${pdl_tmp}/${idx}.out" 2>"${pdl_tmp}/${idx}.err" &
            pdl_pids+=("$!")
            idx=$((idx + 1))
        done
        if ! drain_parallel_logs "${pdl_tmp}" "${pdl_pids[@]}"; then
            rc=1
        fi
    else
        local so_specs=""
        for spec in "${PDL_OBJ_SPECS[@]}"; do
            IFS=':' read -r sname srel spat sexcl <<< "${spec}"
            if [[ "${sname}" == "gemv_exl3_wide" ]]; then
                sexcl="exl3_gemv_fast_wide_dual"
            fi
            [[ -n "${so_specs}" ]] && so_specs+=$'\n'
            so_specs+="${sname}"$'\t'"${spat}"$'\t'"${sexcl}"
        done
        if ! "${CUOBJDUMP}" --dump-sass -arch sm_120a "${bin}" | check_pdl_sass_multi_stream "${rel}" "${so_specs}"; then
            rc=1
        fi
    fi
    return "${rc}"
}

if [[ "${#TARGETS[@]}" -eq 1 ]]; then
    if ! check_one_target "${TARGETS[0]}"; then
        overall_rc=1
    fi
elif [[ "${#TARGETS[@]}" -gt 1 ]]; then
    tgt_tmp="$(mktemp -d /tmp/es_spills_tgt_XXXXXX)"
    TMP_DIRS+=("${tgt_tmp}")
    tgt_pids=()
    for idx in "${!TARGETS[@]}"; do
        (
            check_one_target "${TARGETS[${idx}]}"
        ) >"${tgt_tmp}/${idx}.out" 2>"${tgt_tmp}/${idx}.err" &
        tgt_pids+=("$!")
    done
    if ! drain_parallel_logs "${tgt_tmp}" "${tgt_pids[@]}"; then
        overall_rc=1
    fi
fi

exit "${overall_rc}"
