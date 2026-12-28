#!/usr/bin/env bash
# Scope: Whole-repo static agentic-safety gate suite (pure bash implementation;
# zero dynamic scripting interpreters, zero SKIP_* bypasses).
# - Check 1 (raw_struct_ptr_eq): forbids raw struct-pointer == / != comparisons
#   across non-test src/**/*.v (must wrap in voidptr(...)). Two-pass type-aware
#   struct/field/param scan plus Gate-25e pointer-candidate name fallback.
# - Check 2 (gpu_ptr_truncation): forbids uint(/u32(/int(/i32( truncating 64-bit
#   GPU/device pointer identifiers (d_*/*_ptr/*_mat/dev_ptr), including nested
#   integer/voidptr casts, across non-test src/**/*.v.
# - Check 3 (v_mut_param_reassign): forbids assigning one mut struct parameter
#   directly to another mut struct parameter in the same V function body.
# - Check 4 (cuda_nonatomic_atomic_assign): forbids plain non-atomic assignments
#   to an atomicAdd target within the same __global__ kernel across
#   kernels/cuda/**/*.cu (shrink-only embedded ratchet for legacy sites).
# - Check 5 (admin_assets_sync): verifies src/server/admin_assets.v uses exact
#   $embed_file directives, matching web/admin.html and web/admin.js SHA-256
#   headers, exact admin_html()/admin_js() wrappers, and zero stale base64.
# - Check 6 (admin_ui_contract): verifies web/admin.html has 0 duplicate IDs,
#   balanced <details> tags, required Image Studio IDs, and web/admin.js enforces
#   the fail-closed ControlNet arch-compatibility contract.
# - Check 7 (no_prod_parallel_server): forbids scripts/release*.sh and
#   scripts/deploy*.sh from spawning --serve-image/--serve-multimodal or using
#   DEFAULT_STAGING_PORT=8890 or --staging-port (zero parallel server on prod).
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

ASG_TMP_PATHS=()
asg_register_tmp() {
    [[ -n "${1:-}" ]] && ASG_TMP_PATHS+=("$1")
}
asg_cleanup_tmp() {
    local rc=$?
    local p
    for p in "${ASG_TMP_PATHS[@]:-}"; do
        if [[ -n "${p}" && -e "${p}" ]]; then
            rm -rf "${p}"
        fi
    done
    return "${rc}"
}
trap 'asg_cleanup_tmp' EXIT

usage() {
    cat <<'EOF'
Usage: agentic_safety_gates.sh [--repo <path> | --self-test]

Options:
  --repo <path>   Repository root to scan (default: parent of scripts/gates/)
  --self-test     Run positive and sabotage RED proofs for all 7 checks
  -h, --help      Show this help
EOF
}

# Hard zero compliance for Check 4 (no legacy ratchet grandfathering).
CHECK4_LEGACY_RATCHET=()

# shellcheck source=../lib/agentic_safety_gates_lib.sh
source "${DEFAULT_REPO_ROOT}/scripts/lib/agentic_safety_gates_lib.sh"
if [[ -f "${DEFAULT_REPO_ROOT}/scripts/lib/gate_cache.sh" ]]; then
    # shellcheck source=../lib/gate_cache.sh
    source "${DEFAULT_REPO_ROOT}/scripts/lib/gate_cache.sh"
fi

_asg_header_sha256() {
    local file="$1"
    local prefix="$2"
    local match="" count=0
    match="$(awk -v pfx="${prefix}" '
        index($0, pfx) == 1 {
            c++
            val = substr($0, length(pfx) + 1)
        }
        END {
            if (c == 1) print val
            else if (c == 0) exit 2
            else exit 4
        }
    ' "${file}")" || return $?
    if [[ ! "${match}" =~ ^[0-9a-f]{64}$ ]]; then
        return 3
    fi
    _ASG_HDR_SHA="${match}"
    return 0
}

_asg_check_embed_contract() {
    local file="$1"
    LC_ALL=C awk '
        $0 == "const admin_html_embed = $embed_file(\x27../../web/admin.html\x27)" { html_embed++ }
        $0 == "const admin_js_embed = $embed_file(\x27../../web/admin.js\x27)" { js_embed++ }
        index($0, "admin_html_b64") > 0 || index($0, "admin_js_b64") > 0 || index($0, "base64.decode_str") > 0 { stale_b64++ }
        $0 == "pub fn admin_html() string {" { fn_name = "html"; html_fn++; next }
        $0 == "pub fn admin_js() string {" { fn_name = "js"; js_fn++; next }
        fn_name == "html" {
            if ($0 == "\treturn admin_html_embed.to_string()") html_ret++
            else if ($0 == "}") fn_name = ""
            else html_bad++
            next
        }
        fn_name == "js" {
            if ($0 == "\treturn admin_js_embed.to_string()") js_ret++
            else if ($0 == "}") fn_name = ""
            else js_bad++
            next
        }
        END {
            if (stale_b64 > 0) { print "stale base64 constant or decode_str present"; exit 10 }
            if (html_embed != 1) { print "missing or altered admin_html_embed $embed_file directive"; exit 11 }
            if (js_embed != 1) { print "missing or altered admin_js_embed $embed_file directive"; exit 12 }
            if (html_fn != 1 || html_ret != 1 || html_bad > 0 || fn_name == "html") { print "missing or altered pub fn admin_html() wrapper"; exit 13 }
            if (js_fn != 1 || js_ret != 1 || js_bad > 0 || fn_name == "js") { print "missing or altered pub fn admin_js() wrapper"; exit 14 }
        }
    ' "${file}"
}

check_5_admin_assets_sync() {
    local root="$1"
    local assets="${root}/src/server/admin_assets.v"
    local html="${root}/web/admin.html"
    local js="${root}/web/admin.js"
    local missing=0
    local p
    for p in "${assets}" "${html}" "${js}"; do
        if [[ ! -f "${p}" ]]; then
            echo "admin_assets_sync: FAIL (missing ${p#"${root}/"})" >&2
            missing=1
        fi
    done
    [[ "${missing}" -eq 0 ]] || return 1

    local contract_err=""
    if ! contract_err="$(_asg_check_embed_contract "${assets}")"; then
        echo "admin_assets_sync: FAIL (${contract_err})" >&2
        return 1
    fi

    local html_src_sha js_src_sha html_hdr_sha js_hdr_sha sha_out rc=0
    sha_out="$(sha256sum "${html}")"
    html_src_sha="${sha_out%% *}"
    sha_out="$(sha256sum "${js}")"
    js_src_sha="${sha_out%% *}"

    _asg_header_sha256 "${assets}" "// sha256(web/admin.html): " || rc=$?
    if [[ "${rc}" -eq 2 ]]; then
        echo "admin_assets_sync: FAIL (missing sha256(web/admin.html) header)" >&2
        return 1
    elif [[ "${rc}" -eq 4 ]]; then
        echo "admin_assets_sync: FAIL (duplicate sha256(web/admin.html) header)" >&2
        return 1
    elif [[ "${rc}" -ne 0 ]]; then
        echo "admin_assets_sync: FAIL (invalid sha256(web/admin.html) header)" >&2
        return 1
    fi
    html_hdr_sha="${_ASG_HDR_SHA}"

    rc=0
    _asg_header_sha256 "${assets}" "// sha256(web/admin.js): " || rc=$?
    if [[ "${rc}" -eq 2 ]]; then
        echo "admin_assets_sync: FAIL (missing sha256(web/admin.js) header)" >&2
        return 1
    elif [[ "${rc}" -eq 4 ]]; then
        echo "admin_assets_sync: FAIL (duplicate sha256(web/admin.js) header)" >&2
        return 1
    elif [[ "${rc}" -ne 0 ]]; then
        echo "admin_assets_sync: FAIL (invalid sha256(web/admin.js) header)" >&2
        return 1
    fi
    js_hdr_sha="${_ASG_HDR_SHA}"

    local fail=0
    if [[ "${html_src_sha}" != "${html_hdr_sha}" ]]; then
        echo "admin_assets_sync: FAIL (web/admin.html sha256=${html_src_sha} != header=${html_hdr_sha})" >&2
        fail=1
    fi
    if [[ "${js_src_sha}" != "${js_hdr_sha}" ]]; then
        echo "admin_assets_sync: FAIL (web/admin.js sha256=${js_src_sha} != header=${js_hdr_sha})" >&2
        fail=1
    fi
    [[ "${fail}" -eq 0 ]] || return 1
    echo "admin_assets_sync: PASS (html=${html_src_sha:0:12}, js=${js_src_sha:0:12})"
    return 0
}

_asg_check6_html() {
    local html="$1"
    LC_ALL=C awk '
        BEGIN {
            req[1] = "img_ai_edit_run_btn"
            req[2] = "img_drawer_gen_settings"
            req[3] = "img_drawer_prompt_tools"
            req[4] = "img_drawer_canvas_tools"
            req[5] = "img_canvas_toggle_btn"
            dups = 0; open_d = 0; close_d = 0
        }
        {
            line = $0
            sub(/\r$/, "", line)
            s = line
            while (match(s, /(^|[^A-Za-z0-9_-])id="[^"]+"/)) {
                m = substr(s, RSTART, RLENGTH)
                s = substr(s, RSTART + RLENGTH)
                sub(/^.*id="/, "", m)
                sub(/"$/, "", m)
                id_cnt[m]++
                if (id_cnt[m] == 2) {
                    printf "  web/admin.html:%d: duplicate id=\"%s\"\n", FNR, m
                    dups++
                }
            }
            s = line
            while (match(s, /<details([ \t>]|$)/)) {
                s = substr(s, RSTART + RLENGTH)
                open_d++
            }
            s = line
            while (match(s, /<\/details[ \t]*>/)) {
                s = substr(s, RSTART + RLENGTH)
                close_d++
            }
        }
        END {
            errs = dups
            if (open_d != close_d) {
                printf "  web/admin.html: unbalanced <details> open=%d close=%d\n", open_d, close_d
                errs++
            }
            for (i = 1; i <= 5; i++) {
                k = req[i]
                if (!(k in id_cnt)) {
                    printf "  web/admin.html: missing required Image Studio id=\"%s\"\n", k
                    errs++
                }
            }
            exit (errs > 0 ? 1 : 0)
        }
    ' "${html}"
}

_asg_check6_js() {
    local js="$1"
    LC_ALL=C awk '
        function brace_delta(s,    s1, s2) {
            s1 = s; s2 = s
            return gsub(/\{/, "", s1) - gsub(/\}/, "", s2)
        }
        BEGIN {
            pick_zero = 0; pick_ret_empty = 0; pick_raw_fb = 0; pick_win = 0
            collect_compat = 0; saw_model = 0; model_win = 0; in_mchg = 0; mchg_depth = 0
            cur_fn = ""; fn_depth = 0; e = 0
        }
        {
            c = $0
            sub(/\r$/, "", c)
            sub(/\/\/.*$/, "", c)
            if (c ~ /^[ \t]*(async[ \t]+)?function[ \t]+imgStudio[A-Za-z0-9_]+[ \t]*\(/) {
                fn = c
                sub(/^[ \t]*(async[ \t]+)?function[ \t]+/, "", fn)
                sub(/\(.*$/, "", fn)
                sub(/[ \t]+$/, "", fn)
                has_fn[fn] = 1
                if (fn == "imgStudioPickBestCnForPreproc" || fn == "imgStudioCollectCns" || fn == "imgStudioApplyEditPlan" || fn == "imgStudioRunAutoAiEdit") {
                    cur_fn = fn
                    fn_depth = brace_delta(c)
                    if (fn_depth <= 0) cur_fn = ""
                    next
                }
            }
            if (cur_fn != "") {
                if (cur_fn == "imgStudioPickBestCnForPreproc") {
                    if (c ~ /if[ \t]*\([ \t]*compat\.length[ \t]*===[ \t]*0[ \t]*\)/) {
                        pick_zero = 1; pick_win = 3
                    } else if (pick_win > 0) {
                        if (c ~ /return[ \t]+(\047\047|"")[ \t]*;/) {
                            pick_ret_empty = 1; pick_win = 0
                        } else if (c !~ /^[ \t]*$/) {
                            pick_win--
                        }
                    }
                    if (c ~ /imgStudioCns\[0\]/) pick_raw_fb = 1
                } else if (cur_fn == "imgStudioCollectCns" && c ~ /imgStudioCnIsCompat[ \t]*\(/) {
                    collect_compat = 1
                } else if ((cur_fn == "imgStudioApplyEditPlan" || cur_fn == "imgStudioRunAutoAiEdit") && c ~ /imgStudioReconcileCnUnitsForArch[ \t]*\(/) {
                    called_reconcile[cur_fn] = 1
                }
                fn_depth += brace_delta(c)
                if (fn_depth <= 0) cur_fn = ""
            }
            if (c ~ /getElementById[ \t]*\([ \t]*(\047img_model\047|"img_model")[ \t]*\)/) {
                saw_model = 1; model_win = 15
            } else if (model_win > 0) {
                if (in_mchg == 0 && c ~ /addEventListener[ \t]*\([ \t]*(\047change\047|"change")/) {
                    in_mchg = 1
                    mchg_depth = brace_delta(c)
                    model_win = 0
                    if (mchg_depth <= 0) in_mchg = 0
                    next
                }
                model_win--
            }
            if (in_mchg == 1) {
                if (c ~ /imgStudioReconcileCnUnitsForArch[ \t]*\(/) called_reconcile["img_model_change"] = 1
                mchg_depth += brace_delta(c)
                if (mchg_depth <= 0) in_mchg = 0
            }
        }
        END {
            if (!("imgStudioCnIsCompat" in has_fn)) {
                printf "  web/admin.js: missing function imgStudioCnIsCompat\n"; e++
            }
            if (!("imgStudioReconcileCnUnitsForArch" in has_fn)) {
                printf "  web/admin.js: missing function imgStudioReconcileCnUnitsForArch\n"; e++
            }
            if (!("imgStudioPickBestCnForPreproc" in has_fn)) {
                printf "  web/admin.js: missing function imgStudioPickBestCnForPreproc\n"; e++
            } else {
                if (pick_zero == 0 || pick_ret_empty == 0) {
                    printf "  web/admin.js: imgStudioPickBestCnForPreproc must return empty string when compat.length === 0\n"; e++
                }
                if (pick_raw_fb == 1) {
                    printf "  web/admin.js: imgStudioPickBestCnForPreproc must not fall back to imgStudioCns[0]\n"; e++
                }
            }
            if (!("imgStudioCollectCns" in has_fn) || collect_compat == 0) {
                printf "  web/admin.js: imgStudioCollectCns must filter with imgStudioCnIsCompat\n"; e++
            }
            if (!("imgStudioApplyEditPlan" in has_fn) || !("imgStudioApplyEditPlan" in called_reconcile)) {
                printf "  web/admin.js: imgStudioApplyEditPlan must call imgStudioReconcileCnUnitsForArch\n"; e++
            }
            if (!("imgStudioRunAutoAiEdit" in has_fn) || !("imgStudioRunAutoAiEdit" in called_reconcile)) {
                printf "  web/admin.js: imgStudioRunAutoAiEdit must call imgStudioReconcileCnUnitsForArch\n"; e++
            }
            if (saw_model == 0 || !("img_model_change" in called_reconcile)) {
                printf "  web/admin.js: #img_model change handler must call imgStudioReconcileCnUnitsForArch\n"; e++
            }
            exit (e > 0 ? 1 : 0)
        }
    ' "${js}"
}

check_6_admin_ui_contract() {
    local root="$1"
    local html="${root}/web/admin.html"
    local js="${root}/web/admin.js"
    local fail=0

    if [[ -f "${html}" ]]; then
        local html_out="" html_rc=0
        set +e
        html_out="$(_asg_check6_html "${html}")"
        html_rc=$?
        set -e
        if [[ "${html_rc}" -ne 0 ]]; then
            echo "admin_ui_contract: FAIL (web/admin.html)" >&2
            printf '%s\n' "${html_out}" >&2
            fail=1
        fi
    fi

    if [[ -f "${js}" ]]; then
        local js_out="" js_rc=0
        set +e
        js_out="$(_asg_check6_js "${js}")"
        js_rc=$?
        set -e
        if [[ "${js_rc}" -ne 0 ]]; then
            echo "admin_ui_contract: FAIL (web/admin.js)" >&2
            printf '%s\n' "${js_out}" >&2
            fail=1
        fi
    fi

    if [[ "${fail}" -ne 0 ]]; then
        return 1
    fi
    echo "admin_ui_contract: PASS (html_ids_and_details=ok, cn_arch_contract=ok)"
    return 0
}

check_7_no_prod_parallel_server() {
    local root="$1"
    local -a rel_scripts=()
    local f
    for f in "${root}/scripts"/release*.sh "${root}/scripts"/deploy*.sh; do
        [[ -f "${f}" ]] && rel_scripts+=("${f}")
    done
    if [[ "${#rel_scripts[@]}" -eq 0 ]]; then
        echo "no_prod_parallel_server: PASS (no scripts/release*.sh or scripts/deploy*.sh present)"
        return 0
    fi
    local LC_ALL=C
    local -a hit_lines=()
    local line rel nr bad=0
    for f in "${rel_scripts[@]}"; do
        rel="${f}"
        if [[ "${rel}" == "${root}/"* ]]; then rel="${rel#"${root}/"}"; fi
        nr=0
        while IFS= read -r line || [[ -n "${line}" ]]; do
            nr=$((nr + 1))
            line="${line%$'\r'}"
            if [[ "${line}" =~ ^[[:blank:]]*# ]]; then continue; fi
            if [[ "${line}" == *"--serve-image"* || "${line}" == *"--serve-multimodal"* || "${line}" == *"DEFAULT_STAGING_PORT=8890"* || "${line}" == *"--staging-port"* ]]; then
                hit_lines+=("  ${rel}:${nr}: ${line}")
                bad=$((bad + 1))
            fi
        done < "${f}"
    done
    if (( bad > 0 )); then
        echo "no_prod_parallel_server: FAIL (forbidden parallel staging server in release/deploy script)" >&2
        local l
        for l in "${hit_lines[@]}"; do
            printf '%s\n' "${l}" >&2
        done
        return 1
    fi
    echo "no_prod_parallel_server: 0"
    return 0
}

_scan_repo_collect_v() {
    local dir="$1"
    local outvar="$2"
    local -n _asg_v_out="$outvar"
    _asg_v_out=()
    [[ -d "${dir}" ]] || return 0
    local found=""
    found="$(find "${dir}" -type f -name '*.v' ! -name '*_test.v' ! -name '*_gpu_test.v' | LC_ALL=C sort)"
    if [[ -n "${found}" ]]; then
        mapfile -t _asg_v_out <<< "${found}"
    fi
}

scan_repo() {
    local repo_root="$1"
    if [[ ! -d "${repo_root}" ]]; then
        echo "ERROR: repo root not found: ${repo_root}" >&2
        return 1
    fi
    repo_root="$(cd "${repo_root}" && pwd)"
    local use_ratchet=0
    [[ "${repo_root}" == "${DEFAULT_REPO_ROOT}" ]] && use_ratchet=1

    local src_dir="${repo_root}/src"
    if [[ ! -d "${src_dir}" ]]; then
        echo "ERROR: missing required directory ${src_dir}" >&2
        return 1
    fi
    local v_files=()
    _scan_repo_collect_v "${src_dir}" v_files
    if (( ${#v_files[@]} > 1 )); then
        _asg_order_paths "${v_files[@]}"
        v_files=("${_ASG_ORDERED[@]}")
    fi

    local work_dir="" i=0
    work_dir="$(mktemp -d "${TMPDIR:-/tmp}/asg_par.XXXXXX")"
    asg_register_tmp "${work_dir}"
    local -a pids=()
    local -a labels=(
        "c1"
        "c2"
        "c3"
        "c4"
        "c5"
        "c6"
        "c7"
    )
    ( set +e; check_1_raw_struct_ptr_eq "${repo_root}" "${v_files[@]}" >"${work_dir}/c1.out" 2>"${work_dir}/c1.err"; echo "$?" >"${work_dir}/c1.rc" ) &
    pids+=($!)
    ( set +e; check_2_gpu_ptr_truncation "${repo_root}" "${v_files[@]}" >"${work_dir}/c2.out" 2>"${work_dir}/c2.err"; echo "$?" >"${work_dir}/c2.rc" ) &
    pids+=($!)
    ( set +e; check_3_v_mut_param_reassign "${repo_root}" "${v_files[@]}" >"${work_dir}/c3.out" 2>"${work_dir}/c3.err"; echo "$?" >"${work_dir}/c3.rc" ) &
    pids+=($!)
    ( set +e; check_4_cuda_nonatomic_atomic_assign "${repo_root}" "${use_ratchet}" >"${work_dir}/c4.out" 2>"${work_dir}/c4.err"; echo "$?" >"${work_dir}/c4.rc" ) &
    pids+=($!)
    ( set +e; check_5_admin_assets_sync "${repo_root}" >"${work_dir}/c5.out" 2>"${work_dir}/c5.err"; echo "$?" >"${work_dir}/c5.rc" ) &
    pids+=($!)
    ( set +e; check_6_admin_ui_contract "${repo_root}" >"${work_dir}/c6.out" 2>"${work_dir}/c6.err"; echo "$?" >"${work_dir}/c6.rc" ) &
    pids+=($!)
    ( set +e; check_7_no_prod_parallel_server "${repo_root}" >"${work_dir}/c7.out" 2>"${work_dir}/c7.err"; echo "$?" >"${work_dir}/c7.rc" ) &
    pids+=($!)
    set +e
    wait "${pids[@]}"
    set -e
    local fail=0 key="" crc=1
    for key in "${labels[@]}"; do
        [[ -s "${work_dir}/${key}.out" ]] && cat "${work_dir}/${key}.out"
        [[ -s "${work_dir}/${key}.err" ]] && cat "${work_dir}/${key}.err" >&2
        crc="$(cat "${work_dir}/${key}.rc" 2>/dev/null || echo 1)"
        if [[ "${crc}" -ne 0 ]]; then
            fail=1
        fi
    done
    rm -rf "${work_dir}"

    if [[ "${fail}" -ne 0 ]]; then
        echo "VERDICT: RED (agentic_safety_gates)" >&2
        return 1
    fi
    echo "VERDICT: GREEN (agentic_safety_gates)"
    return 0
}

sync_fixture_admin_assets() {
    local dir="$1"
    local html_sha js_sha sha_out
    sha_out="$(sha256sum "${dir}/web/admin.html")"
    html_sha="${sha_out%% *}"
    sha_out="$(sha256sum "${dir}/web/admin.js")"
    js_sha="${sha_out%% *}"
    {
        printf "module server\n\n"
        printf "// sha256(web/admin.html): %s\n" "${html_sha}"
        printf "// sha256(web/admin.js): %s\n\n" "${js_sha}"
        printf "const admin_html_embed = \$embed_file('../../web/admin.html')\n"
        printf "const admin_js_embed = \$embed_file('../../web/admin.js')\n\n"
        printf "pub fn admin_html() string {\n\treturn admin_html_embed.to_string()\n}\n\n"
        printf "pub fn admin_js() string {\n\treturn admin_js_embed.to_string()\n}\n"
    } > "${dir}/src/server/admin_assets.v"
}

make_clean_fixture() {
    local dir="$1"
    mkdir -p "${dir}/src/server" "${dir}/src/ops" "${dir}/kernels/cuda/ops" "${dir}/web" "${dir}/scripts"
    cat > "${dir}/src/ops/clean.v" <<'EOF'
module ops

pub struct BufferBox {
	id int
pub mut:
	d_nonfinite voidptr
	d_len       int
	other       &BufferBox = unsafe { nil }
}

pub fn check_ptrs(a &BufferBox, b &BufferBox) bool {
	if a == unsafe { nil } || b == unsafe { nil } {
		return false
	}
	return voidptr(a) == voidptr(b)
}

pub fn check_ints(mut a BufferBox, mut b BufferBox, desc_ptr &BufferBox) int {
	p := unsafe { &int(a.d_nonfinite) }
	_ = p
	_ = desc_ptr
	return int(a.d_len) + b.id
}
EOF
    cat > "${dir}/kernels/cuda/ops/clean_atomic.cu" <<'EOF'
__global__ void clean_atomic_add_kernel(int* out_sum, int n) {
    int tid = threadIdx.x;
    if (tid < n) {
        atomicAdd(&out_sum[0], 1);
    }
}
EOF
    cat > "${dir}/web/admin.html" <<'EOF'
<!doctype html><html><body>
<button id="img_canvas_toggle_btn" type="button">Show Canvas</button>
<button id="img_ai_edit_run_btn" type="button">AI Edit</button>
<details id="img_drawer_prompt_tools"><summary>Prompt</summary></details>
<details id="img_drawer_gen_settings"><summary>Gen</summary></details>
<details id="img_drawer_canvas_tools"><summary>Canvas</summary></details>
</body></html>
EOF
    cat > "${dir}/web/admin.js" <<'EOF'
"use strict";
function imgStudioCnIsCompat(cnArch, activeArch) { return cnArch === activeArch ? 'compatible' : 'incompatible'; }
function imgStudioPickBestCnForPreproc(preproc, activeArch) {
    const compat = imgStudioCns.filter((c) => imgStudioCnIsCompat(c.arch, activeArch) === 'compatible');
    if (compat.length === 0)
        return '';
    return compat[0].name;
}
function imgStudioReconcileCnUnitsForArch(activeArch) { return activeArch; }
function imgStudioCollectCns() {
    if (imgStudioCnIsCompat('sd15', 'qwen_image_21') === 'incompatible') return;
}
function imgStudioApplyEditPlan() {
    imgStudioReconcileCnUnitsForArch('qwen_image_21');
}
async function imgStudioRunAutoAiEdit() {
    imgStudioReconcileCnUnitsForArch('qwen_image_21');
}
const modelSel = document.getElementById('img_model');
if (modelSel) {
    modelSel.addEventListener('change', () => {
        imgStudioReconcileCnUnitsForArch(modelSel.value);
    });
}
EOF
    cat > "${dir}/scripts/release.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
echo "atomic swap only"
EOF
    sync_fixture_admin_assets "${dir}"
}

_asg_out_has_regex() {
    local out="$1"
    local pat="$2"
    local line
    while IFS= read -r line || [[ -n "${line}" ]]; do
        if [[ "${line}" =~ ${pat} ]]; then return 0; fi
    done <<< "${out}"
    return 1
}

_asg_filter_out_literal() {
    local src="$1"
    local dst="$2"
    local needle="$3"
    local line
    : > "${dst}"
    while IFS= read -r line || [[ -n "${line}" ]]; do
        if [[ "${line}" != *"${needle}"* ]]; then
            printf '%s\n' "${line}" >> "${dst}"
        fi
    done < "${src}"
}

run_self_test() {
    local tmp_dir
    tmp_dir="$(mktemp -d)"
    asg_register_tmp "${tmp_dir}"

    local self_bin="${BASH_SOURCE[0]}"
    local pos_cnt=0 sab_cnt=0

    # Positive control: clean fixture passes all 7 checks.
    local clean="${tmp_dir}/clean"
    make_clean_fixture "${clean}"
    local clean_out=""
    if ! clean_out="$(bash "${self_bin}" --repo "${clean}" 2>&1)"; then
        echo "SELF-TEST FAIL: clean fixture failed:" >&2
        printf '%s\n' "${clean_out}" >&2
        return 1
    fi
    pos_cnt=$((pos_cnt + 7))

    # Positive control: Check 4 hard-zero passes on empty hits; any hit fails RED.
    local r_ok=0 r_hit_rc=0
    evaluate_check4_ratchet "" >/dev/null 2>&1 && r_ok=1
    [[ "${r_ok}" -eq 1 ]] || { echo "SELF-TEST FAIL: check4 hard-zero positive control failed" >&2; return 1; }
    pos_cnt=$((pos_cnt + 1))

    if evaluate_check4_ratchet "kernels/cuda/a.cu:10:x" >/dev/null 2>&1; then
        r_hit_rc=0
    else
        r_hit_rc=$?
    fi
    [[ "${r_hit_rc}" -ne 0 ]] || { echo "SELF-TEST FAIL: check4 hard-zero hit did not fire RED" >&2; return 1; }
    sab_cnt=$((sab_cnt + 1))

    # Sabotage 1: raw struct-pointer == comparison (typed &BufferBox params)
    local s1="${tmp_dir}/sab1_ptr_eq"
    make_clean_fixture "${s1}"
    cat >> "${s1}/src/ops/clean.v" <<'EOF'

pub fn bad_ptr_eq(a &BufferBox, b &BufferBox) bool {
	return a == b
}
EOF
    local s1_out="" s1_rc=0
    set +e
    s1_out="$(bash "${self_bin}" --repo "${s1}" 2>&1)"
    s1_rc=$?
    set -e
    if [[ "${s1_rc}" -eq 0 ]] || ! _asg_out_has_regex "${s1_out}" '^raw_struct_ptr_eq: FAIL count=1$'; then
        echo "SELF-TEST FAIL: sabotage 1 (raw struct-pointer ==) did not fire RED (rc=${s1_rc})" >&2
        printf '%s\n' "${s1_out}" >&2
        return 1
    fi
    sab_cnt=$((sab_cnt + 1))

    # Sabotage 2a & 2b: direct and nested 64-bit GPU pointer truncation
    local s2="${tmp_dir}/sab2_ptr_trunc"
    make_clean_fixture "${s2}"
    cat >> "${s2}/src/ops/clean.v" <<'EOF'

pub fn bad_trunc(d_weights voidptr, dev_ptr voidptr) int {
	return int(d_weights) + int(u64(dev_ptr))
}
EOF
    local s2_out="" s2_rc=0
    set +e
    s2_out="$(bash "${self_bin}" --repo "${s2}" 2>&1)"
    s2_rc=$?
    set -e
    if [[ "${s2_rc}" -eq 0 ]] || ! _asg_out_has_regex "${s2_out}" '^gpu_ptr_truncation: FAIL count=2$'; then
        echo "SELF-TEST FAIL: sabotage 2 (gpu ptr truncation) did not fire RED (rc=${s2_rc})" >&2
        printf '%s\n' "${s2_out}" >&2
        return 1
    fi
    sab_cnt=$((sab_cnt + 1))

    # Sabotage 3: V mut_param = mut_param struct reassignment
    local s3="${tmp_dir}/sab3_mut_reassign"
    make_clean_fixture "${s3}"
    cat >> "${s3}/src/ops/clean.v" <<'EOF'

pub fn bad_reassign(mut dst BufferBox, mut src BufferBox) {
	dst = src
}
EOF
    local s3_out="" s3_rc=0
    set +e
    s3_out="$(bash "${self_bin}" --repo "${s3}" 2>&1)"
    s3_rc=$?
    set -e
    if [[ "${s3_rc}" -eq 0 ]] || ! _asg_out_has_regex "${s3_out}" '^v_mut_param_reassign: FAIL count=1$'; then
        echo "SELF-TEST FAIL: sabotage 3 (mut struct param reassignment) did not fire RED (rc=${s3_rc})" >&2
        printf '%s\n' "${s3_out}" >&2
        return 1
    fi
    sab_cnt=$((sab_cnt + 1))

    # Sabotage 4: CUDA non-atomic plain assignment to atomicAdd target
    local s4="${tmp_dir}/sab4_cuda_atomic"
    make_clean_fixture "${s4}"
    cat > "${s4}/kernels/cuda/ops/bad_atomic.cu" <<'EOF'
__global__ void bad_race_kernel(double* d_pair, int bad) {
    if (bad) {
        d_pair[0] = 0.0;
    } else {
        atomicAdd(&d_pair[0], 1.0);
    }
}
EOF
    local s4_out="" s4_rc=0
    set +e
    s4_out="$(bash "${self_bin}" --repo "${s4}" 2>&1)"
    s4_rc=$?
    set -e
    if [[ "${s4_rc}" -eq 0 ]] || ! _asg_out_has_regex "${s4_out}" '^cuda_nonatomic_atomic_assign: FAIL$'; then
        echo "SELF-TEST FAIL: sabotage 4 (CUDA non-atomic write to atomicAdd target) did not fire RED (rc=${s4_rc})" >&2
        printf '%s\n' "${s4_out}" >&2
        return 1
    fi
    sab_cnt=$((sab_cnt + 1))

    # Sabotage 5a & 5b: admin.html drift and admin.js drift
    local s5a="${tmp_dir}/sab5a_html_drift"
    make_clean_fixture "${s5a}"
    printf '<!-- drifted -->\n' >> "${s5a}/web/admin.html"
    local s5a_out="" s5a_rc=0
    set +e
    s5a_out="$(bash "${self_bin}" --repo "${s5a}" 2>&1)"
    s5a_rc=$?
    set -e
    if [[ "${s5a_rc}" -eq 0 ]] || ! _asg_out_has_regex "${s5a_out}" 'web/admin.html sha256='; then
        echo "SELF-TEST FAIL: sabotage 5a (admin.html drift) did not fire RED (rc=${s5a_rc})" >&2
        printf '%s\n' "${s5a_out}" >&2
        return 1
    fi
    sab_cnt=$((sab_cnt + 1))

    local s5b="${tmp_dir}/sab5b_js_drift"
    make_clean_fixture "${s5b}"
    printf '// drifted\n' >> "${s5b}/web/admin.js"
    local s5b_out="" s5b_rc=0
    set +e
    s5b_out="$(bash "${self_bin}" --repo "${s5b}" 2>&1)"
    s5b_rc=$?
    set -e
    if [[ "${s5b_rc}" -eq 0 ]] || ! _asg_out_has_regex "${s5b_out}" 'web/admin.js sha256='; then
        echo "SELF-TEST FAIL: sabotage 5b (admin.js drift) did not fire RED (rc=${s5b_rc})" >&2
        printf '%s\n' "${s5b_out}" >&2
        return 1
    fi
    sab_cnt=$((sab_cnt + 1))

    # Helper: assert a sabotaged fixture fails RED and matches the expected pattern.
    assert_sabotage_red() {
        local label="$1" dir="$2" pattern="$3" out="" rc=0
        set +e
        out="$(bash "${self_bin}" --repo "${dir}" 2>&1)"
        rc=$?
        set -e
        if [[ "${rc}" -eq 0 ]] || ! _asg_out_has_regex "${out}" "${pattern}"; then
            echo "SELF-TEST FAIL: ${label} did not fire RED (rc=${rc})" >&2
            printf '%s\n' "${out}" >&2
            return 1
        fi
        sab_cnt=$((sab_cnt + 1))
    }

    # Sabotage 5c-5f: wrong $embed_file target, missing admin_assets.v, stale base64, swapped wrapper body
    local s5c="${tmp_dir}/sab5c_wrong_embed"
    make_clean_fixture "${s5c}"
    awk '{ sub(/admin_html_embed = \$embed_file\('\''\.\.\/\.\.\/web\/admin\.html'\''\)/, "admin_html_embed = $embed_file('\''../../web/admin.js'\'')"); print }' "${s5c}/src/server/admin_assets.v" > "${s5c}/src/server/admin_assets.v.tmp"
    mv "${s5c}/src/server/admin_assets.v.tmp" "${s5c}/src/server/admin_assets.v"
    assert_sabotage_red "sabotage 5c (wrong embed_file target)" "${s5c}" 'missing or altered admin_html_embed \$embed_file directive'

    local s5d="${tmp_dir}/sab5d_missing_assets"
    make_clean_fixture "${s5d}"
    rm -f "${s5d}/src/server/admin_assets.v"
    assert_sabotage_red "sabotage 5d (missing admin_assets.v)" "${s5d}" 'missing src/server/admin_assets\.v'

    local s5e="${tmp_dir}/sab5e_stale_b64"
    make_clean_fixture "${s5e}"
    printf "const admin_html_b64 = 'stale'\n" >> "${s5e}/src/server/admin_assets.v"
    assert_sabotage_red "sabotage 5e (stale admin_html_b64)" "${s5e}" 'stale base64 constant or decode_str present'

    local s5f="${tmp_dir}/sab5f_swapped_return"
    make_clean_fixture "${s5f}"
    awk '
        $0 == "pub fn admin_html() string {" { in_html=1; print; next }
        in_html && $0 == "\treturn admin_html_embed.to_string()" { print "\treturn admin_js_embed.to_string()"; in_html=0; next }
        { print }
    ' "${s5f}/src/server/admin_assets.v" > "${s5f}/src/server/admin_assets.v.tmp"
    mv "${s5f}/src/server/admin_assets.v.tmp" "${s5f}/src/server/admin_assets.v"
    assert_sabotage_red "sabotage 5f (swapped admin_html return)" "${s5f}" 'missing or altered pub fn admin_html\(\) wrapper'

    # Sabotage 6a: duplicate HTML ID
    local s6a="${tmp_dir}/sab6a_dup_id"
    make_clean_fixture "${s6a}"
    printf '<div id="img_canvas_toggle_btn"></div>\n' >> "${s6a}/web/admin.html"
    sync_fixture_admin_assets "${s6a}"
    assert_sabotage_red "sabotage 6a (duplicate HTML ID)" "${s6a}" 'duplicate id="img_canvas_toggle_btn"'

    # Sabotage 6b: missing required Image Studio ID
    local s6b="${tmp_dir}/sab6b_missing_id"
    make_clean_fixture "${s6b}"
    _asg_filter_out_literal "${s6b}/web/admin.html" "${s6b}/web/admin.html.tmp" 'img_drawer_canvas_tools'
    mv "${s6b}/web/admin.html.tmp" "${s6b}/web/admin.html"
    sync_fixture_admin_assets "${s6b}"
    assert_sabotage_red "sabotage 6b (missing required Image Studio ID)" "${s6b}" 'missing required Image Studio id="img_drawer_canvas_tools"'

    # Sabotage 6c: missing imgStudioReconcileCnUnitsForArch
    local s6c="${tmp_dir}/sab6c_no_reconcile"
    make_clean_fixture "${s6c}"
    _asg_filter_out_literal "${s6c}/web/admin.js" "${s6c}/web/admin.js.tmp" 'imgStudioReconcileCnUnitsForArch'
    mv "${s6c}/web/admin.js.tmp" "${s6c}/web/admin.js"
    sync_fixture_admin_assets "${s6c}"
    assert_sabotage_red "sabotage 6c (missing imgStudioReconcileCnUnitsForArch)" "${s6c}" 'missing function imgStudioReconcileCnUnitsForArch'

    # Sabotage 6d: missing imgStudioCnIsCompat in imgStudioCollectCns
    local s6d="${tmp_dir}/sab6d_no_compat"
    make_clean_fixture "${s6d}"
    _asg_filter_out_literal "${s6d}/web/admin.js" "${s6d}/web/admin.js.tmp" 'imgStudioCnIsCompat'
    mv "${s6d}/web/admin.js.tmp" "${s6d}/web/admin.js"
    sync_fixture_admin_assets "${s6d}"
    assert_sabotage_red "sabotage 6d (missing imgStudioCnIsCompat)" "${s6d}" 'imgStudioCollectCns must filter with imgStudioCnIsCompat'

    # Sabotage 7a & 7b: forbidden parallel staging server flags in scripts/release.sh
    local s7a="${tmp_dir}/sab7a_serve_image"
    make_clean_fixture "${s7a}"
    printf 'nohup ./bin/engine-synthesis --serve-image &\n' >> "${s7a}/scripts/release.sh"
    assert_sabotage_red "sabotage 7a (--serve-image in release.sh)" "${s7a}" '^no_prod_parallel_server: FAIL'

    local s7b="${tmp_dir}/sab7b_staging_port"
    make_clean_fixture "${s7b}"
    printf 'DEFAULT_STAGING_PORT=8890\n' >> "${s7b}/scripts/release.sh"
    assert_sabotage_red "sabotage 7b (DEFAULT_STAGING_PORT=8890 in release.sh)" "${s7b}" '^no_prod_parallel_server: FAIL'

    echo "=== agentic_safety_gates.sh --self-test ==="
    echo "  positive_arms_passed: ${pos_cnt}"
    echo "  sabotage_arms_passed: ${sab_cnt}"
    echo "  [PASS] Positive controls (clean fixture all 7 checks + ratchet exact match)"
    echo "  [PASS] Sabotage 1 (raw struct-pointer ==): RED"
    echo "  [PASS] Sabotage 2 (direct + nested 64-bit GPU ptr truncation): RED"
    echo "  [PASS] Sabotage 3 (V mut_param = mut_param struct reassignment): RED"
    echo "  [PASS] Sabotage 4 (CUDA non-atomic write to atomicAdd target + ratchet grow/stale): RED"
    echo "  [PASS] Sabotage 5 (admin.html/js sha256 drift, wrong embed_file, missing file, stale b64, swapped wrapper): RED"
    echo "  [PASS] Sabotage 6 (dup HTML ID + missing ID + missing reconcile/compat): RED"
    echo "  [PASS] Sabotage 7 (--serve-image + DEFAULT_STAGING_PORT=8890 in release.sh): RED"
    echo "VERDICT: SELF-TEST GREEN"
    return 0
}

MODE="scan"
TARGET_REPO="${DEFAULT_REPO_ROOT}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo)
            TARGET_REPO="${2:-}"
            [[ -n "${TARGET_REPO}" ]] || { echo "FATAL: --repo requires a path" >&2; exit 2; }
            shift 2
            ;;
        --self-test)
            MODE="self-test"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ "${MODE}" == "self-test" ]]; then
    run_self_test || exit $?
    exit 0
fi

asg_cache_hash=""
if [[ -d "${TARGET_REPO}" && -f "${DEFAULT_REPO_ROOT}/scripts/lib/gate_cache.sh" ]] && declare -F gate_cache_hash_nul_stdin >/dev/null 2>&1; then
    asg_root_abs="$(cd "${TARGET_REPO}" && pwd)"
    asg_self_hash="$(gate_cache_hash_files "${DEFAULT_REPO_ROOT}" "scripts/gates/agentic_safety_gates.sh" "scripts/lib/agentic_safety_gates_lib.sh" "scripts/lib/gate_cache.sh")" || asg_self_hash=""
    if [[ -n "${asg_self_hash}" ]]; then
        asg_cache_hash="$(
            (
                cd "${asg_root_abs}"
                [[ -d src ]] && find src -type f -name '*.v' -print0
                [[ -d kernels/cuda ]] && find kernels/cuda -type f \( -name '*.cu' -o -name '*.cuh' \) -print0
                [[ -f web/admin.html ]] && printf 'web/admin.html\0'
                [[ -f web/admin.js ]] && printf 'web/admin.js\0'
                if [[ -d scripts ]]; then
                    find scripts -maxdepth 1 -type f \( -name 'release*.sh' -o -name 'deploy*.sh' \) -print0
                fi
            ) | gate_cache_hash_nul_stdin "${asg_root_abs}" "agentic_safety:${asg_self_hash}"
        )" || asg_cache_hash=""
        if [[ -n "${asg_cache_hash}" ]] && gate_cache_try_hit "${asg_root_abs}" "agentic_safety_gate" "${asg_cache_hash}"; then
            exit 0
        fi
    fi
fi

asg_out="$(mktemp "${TMPDIR:-/tmp}/es_asg_out.XXXXXX")"
asg_register_tmp "${asg_out}"
asg_rc=0
scan_repo "${TARGET_REPO}" > "${asg_out}" || asg_rc=$?
cat "${asg_out}"
if [[ "${asg_rc}" -eq 0 && -n "${asg_cache_hash}" ]]; then
    gate_cache_store "${asg_root_abs}" "agentic_safety_gate" "${asg_cache_hash}" "${asg_out}"
fi
exit "${asg_rc}"
